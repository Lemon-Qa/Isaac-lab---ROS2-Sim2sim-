# Go2 RL Locomotion

基于强化学习的宇树 Go2 四足机器人运动控制项目。

本仓库整合了两部分工作：

1. **`ros2_control/`** —— ROS2 运动控制节点设计。加载训练好的 RL 策略（ONNX），实时订阅传感器数据、推理并发布关节指令，实现对 Go2 的速度控制。
2. **`rl_training/`** —— 基于 [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) / Isaac Lab 的策略训练自定义代码，包含运动控制策略训练配置以及一个抗扰动研究（MOB，Momentum-based Observer）的实验代码。

> 说明：`rl_training/` 中的代码是叠加在宇树官方 `unitree_rl_lab` 框架之上的自定义部分，并非完整框架副本。具体叠加方式见 `rl_training/README.md`。

---

## 系统架构

```
                ┌─────────────────────────┐
                │   Isaac Sim / 实物 Go2   │
                │  (发布 imu, joint_states)│
                └────────────┬────────────┘
                             │ ROS2 topics
                             ▼
        ┌────────────────────────────────────────┐
        │      go2_locomotion_controller (节点)    │
        │  1. 组装 45 维观测向量                    │
        │  2. ONNX 策略推理 (50 Hz)                 │
        │  3. 动作解码 → 目标关节角                  │
        └────────────┬───────────────────────────┘
                     │ /joint_command
                     ▼
              Articulation Controller → 电机
```

控制频率 **50 Hz**，观测维度 **45**，动作维度 **12**（关节位置增量，缩放系数 0.25）。

---

## 目录结构

```
go2_rl_locomotion/
├── README.md
├── ros2_control/
│   └── go2_locomotion_controller/        # ROS2 控制功能包
│       ├── go2_locomotion_controller/
│       │   ├── go2_controller.py         # 主控制节点 (观测组装 + ONNX 推理)
│       │   └── go2_keyboard_teleop.py    # 键盘遥控节点
│       ├── launch/                        # 启动文件
│       ├── policy/policy.onnx             # 训练导出的策略模型
│       ├── package.xml / setup.py / setup.cfg
│       └── resource/
└── rl_training/
    ├── README.md                          # 训练代码叠加 / 复现说明
    ├── scripts/                           # 评测与可视化脚本
    ├── source/                            # 叠加到 unitree_rl_lab 的自定义代码
    ├── results/                           # 抗扰评测结果 (CSV)
    └── changes_against_unitree_rl_lab.patch  # 对官方框架修改的 diff
```

---

## 快速使用（ROS2 控制）

环境要求：ROS2 Humble、`onnxruntime`、`numpy`、`scipy`。

```bash
# 1. 将控制包放入你的 ROS2 工作区 src/ 下并编译
cd <your_ros2_ws>
colcon build --packages-select go2_locomotion_controller
source install/setup.bash

# 2. 同时启动控制器 + 键盘遥控
ros2 launch go2_locomotion_controller go2_teleop_bringup.launch.py

# 或单独启动控制器，并指定策略路径
ros2 launch go2_locomotion_controller go2_controller.launch.py \
    policy_path:=/abs/path/to/policy.onnx
```

### 话题接口

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `imu` | `sensor_msgs/Imu` | 机身姿态与角速度 |
| 订阅 | `joint_states` | `sensor_msgs/JointState` | 关节位置 / 速度 |
| 订阅 | `cmd_vel` | `geometry_msgs/Twist` | 速度指令 [vx, vy, wz] |
| 发布 | `joint_command` | `sensor_msgs/JointState` | 目标关节角 |

---

## 关键实现细节

- **关节顺序对齐**：观测向量严格按照 Isaac Lab 训练时的关节顺序（4×Hip → 4×Thigh → 4×Calf）组装，节点内通过名称映射兼容传感器可能的乱序。
- **低通滤波**：对关节速度和机身角速度做一阶低通滤波（系数 0.7），降低 sim-to-real 噪声影响。
- **动作限幅**：网络输出在送电机前 clip 到 [-2, 2]，防止异常值损坏硬件。

---

## 许可证

ROS2 控制包遵循 Apache-2.0。`rl_training/` 部分依赖宇树 `unitree_rl_lab`（BSD-3-Clause）与 Isaac Lab，请遵循其各自许可证。
