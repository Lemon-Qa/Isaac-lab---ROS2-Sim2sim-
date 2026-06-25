#!/usr/bin/env python3

import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Imu, JointState
from scipy.spatial.transform import Rotation as R

# ── 1. 严格对齐 YAML 中的 joint_sdk_names 顺序 ──
# ── 1. 严格对齐 Isaac Lab 训练时的 joint_names 顺序 ──
# 顺序为：4个Hip -> 4个Thigh -> 4个Calf (FL, FR, RL, RR)
POLICY_NAMES = [
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint"
]

# ── 2. 严格对齐 init_state 中的默认角度 ──
# 必须与上面的 POLICY_NAMES 顺序一一对应！
# Hip:  FL(0.1), FR(-0.1), RL(0.1), RR(-0.1)
# Thigh: FL(0.8), FR(0.8), RL(1.0), RR(1.0)
# Calf:  FL(-1.5), FR(-1.5), RL(-1.5), RR(-1.5)
DEFAULT_JOINT_POS = np.array([
     0.1, -0.1,  0.1, -0.1,   # 4个 Hip
     0.8,  0.8,  1.0,  1.0,   # 4个 Thigh
    -1.5, -1.5, -1.5, -1.5    # 4个 Calf
], dtype=np.float32)

class Go2LocomotionController(Node):
    def __init__(self):
        super().__init__("go2_locomotion_controller")
         # ── 滤波缓存 ──
        self._last_dq = np.zeros(12, dtype=np.float32)
        self._last_ang_vel = np.zeros(3, dtype=np.float32)
        self.alpha_vel = 0.7   # 关节速度滤波系数
        self.alpha_ang = 0.7   # 角速度滤波系数
        # 兼容 Jazzy 的参数设置
        self.set_parameters([
            Parameter("use_sim_time", Parameter.Type.BOOL, True)
        ])
        
        # ── 3. 载入缩放参数 (来自 deploy.yaml) ──
        self.action_scale = 0.25
        self.ang_vel_scale = 0.2
        self.joint_vel_scale = 0.05
        self.cmd_vel_scale = 1.0 

        # ── 4. 状态缓存 ──
        self._latest_imu = None
        self._latest_joints = None
        self._last_action = np.zeros(12, dtype=np.float32)
        self._cmd_vel = Twist()
        self._tick = 0

        # 加载 ONNX 模型 (请确保路径正确，建议使用绝对路径)
        self.declare_parameter("policy_path", "/root/unitree_rl_lab/logs/rsl_rl/unitree_go2_velocity/2026-03-28_11-55-55/exported/policy.onnx")
        policy_path = self.get_parameter("policy_path").value
        self._load_policy(policy_path)

        # ── 5. ROS2 通信配置 ──
        qos = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.VOLATILE,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST,
            depth=1
        )
        
        self.create_subscription(Imu, "imu", self._imu_cb, qos)
        self.create_subscription(JointState, "joint_states", self._joints_cb, qos)
        self.create_subscription(Twist, "cmd_vel", self._cmd_vel_cb, 10)
        
        self._pub = self.create_publisher(JointState, "joint_command", qos)
        
        # 严格 50Hz 控制循环 (0.02s)
        self.create_timer(0.02, self._policy_tick)
        self.get_logger().info(f"Go2 Controller Ready. Policy: {policy_path}")

    def _imu_cb(self, msg): self._latest_imu = msg
    def _joints_cb(self, msg): self._latest_joints = msg
    def _cmd_vel_cb(self, msg): self._cmd_vel = msg

    def _projected_gravity(self, imu):
        """ 将世界重力向量投影到机器人本体坐标系 """
        # ROS2 四元数顺序是 [x, y, z, w]
        q_xyzw = [imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w]
        rot = R.from_quat(q_xyzw)
        gravity_world = np.array([0.0, 0.0, -1.0])
        # 旋转世界重力向量到机身系
        return rot.inv().apply(gravity_world).astype(np.float32)

    def _build_obs(self, joints, imu):
        """ 组装 45 维观测向量 """
        # 1. 关节映射 (处理可能出现的顺序紊乱)
        name_to_pos = {n: p for n, p in zip(joints.name, joints.position)}
        name_to_vel = {n: v for n, v in zip(joints.name, joints.velocity)}
        
        q = np.array([name_to_pos[n] for n in POLICY_NAMES], dtype=np.float32)
        dq_raw = np.array([name_to_vel[n] for n in POLICY_NAMES], dtype=np.float32)
         # ── 【新增：低通滤波处理】 ──
        # 对关节速度进行滤波
        dq = self.alpha_vel * dq_raw + (1 - self.alpha_vel) * self._last_dq
        self._last_dq = dq
        # 对机身角速度进行滤波
        ang_vel_raw = np.array([imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z])
        ang_vel = self.alpha_ang * ang_vel_raw + (1 - self.alpha_ang) * self._last_ang_vel
        self._last_ang_vel = ang_vel
        # 在 _build_obs 第一次运行时 (self._tick == 1)
        if self._tick == 1:
            self._last_dq = dq_raw
            self._last_ang_vel = ang_vel_raw

        # 2. 拼接向量 (必须严格遵循训练时的顺序)
        obs = np.concatenate([
            # [0:3] 缩放后的机身角速度
            np.array([imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z]) * self.ang_vel_scale,
            # [3:6] 重力投影 (站立时应接近 [0, 0, -1])
            self._projected_gravity(imu),
            # [6:9] 速度指令 [vx, vy, wz]
            np.array([self._cmd_vel.linear.x, self._cmd_vel.linear.y, self._cmd_vel.angular.z]) * self.cmd_vel_scale,
            # [9:21] 相对关节位置 (当前 - 默认)
            (q - DEFAULT_JOINT_POS),
            # [21:33] 缩放后的关节速度
            dq * self.joint_vel_scale,
            # [33:45] 上一时刻的原始网络输出 (Memory)
            self._last_action
        ]).astype(np.float32)
        
        return obs

    def _policy_tick(self):
        """ 50Hz 主循环 """
        if self._latest_imu is None or self._latest_joints is None:
            return

        self._tick += 1
        
        # 1. 建立观测
        obs = self._build_obs(self._latest_joints, self._latest_imu)
        
        # 2. 神经网络推理
        # 输入 reshape 为 (1, 45)
        raw_action = self._session.run(None, {self._input_name: obs.reshape(1, -1)})[0].flatten()
        
        # 3. 🚨 强制限幅：防止网络输出异常导致电机撕裂 (通常 -2 到 2 是正常范围)
        raw_action = np.clip(raw_action, -2.0, 2.0)

        # 4. 更新记忆 (存储本次输出，供下一次 build_obs 使用)
        self._last_action = raw_action.copy()

        # 5. 动作解码: 绝对角度 = 默认角度 + (网络输出 * 0.25)
        target_q = DEFAULT_JOINT_POS + raw_action * self.action_scale

        # 6. 发布指令
        self._publish(target_q)

        # 每隔 1 秒打印一次调试信息
        # if self._tick % 50 == 0:
        #     pg = obs[3:6]
        #     self.get_logger().info(f"Grav: {pg[0]:.2f},{pg[1]:.2f},{pg[2]:.2f} | ActionMax: {np.abs(raw_action).max():.2f}")

    def _publish(self, target_q):
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = POLICY_NAMES
        msg.position = target_q.tolist()
        # 显式清除速度和力矩，避免干扰底层的 Articulation Controller
        msg.velocity = []
        msg.effort = []
        self._pub.publish(msg)

    def _load_policy(self, path):
        # 优化 ONNX 运行设置
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(path, sess_options=opts)
        self._input_name = self._session.get_inputs()[0].name

def main(args=None):
    rclpy.init(args=args)
    node = Go2LocomotionController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()