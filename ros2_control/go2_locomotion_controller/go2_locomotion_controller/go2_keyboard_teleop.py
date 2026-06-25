#!/usr/bin/env python3
"""Keyboard teleop for Go2 velocity locomotion. Publishes Twist to /cmd_vel."""

import os
import select
import sys

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import QoSProfile

if os.name == "nt":
    import msvcrt
else:
    import termios
    import tty

# 与 unitree_rl_lab Go2 velocity 训练指令范围一致
MAX_LIN_VEL_X = 1.0
MAX_LIN_VEL_Y = 0.4
MAX_ANG_VEL_Z = 1.0

LIN_VEL_X_STEP = 0.05
LIN_VEL_Y_STEP = 0.02
ANG_VEL_Z_STEP = 0.1

HELP_MSG = """
Go2 键盘控制
---------------------------
移动:
        w
   a    s    d
   j         l

  w/s : 前进 / 后退        (linear.x)
  a/d : 左移 / 右移        (linear.y)
  j/l : 左转 / 右转        (angular.z)
  空格 : 急停
  Ctrl+C : 退出
"""


def get_key(settings):
    if os.name == "nt":
        return msvcrt.getch().decode("utf-8")
    tty.setraw(sys.stdin.fileno())
    rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
    key = sys.stdin.read(1) if rlist else ""
    termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
    return key


def clamp(value, low, high):
    return max(low, min(high, value))


def smooth_profile(current, target, slop):
    if target > current:
        return min(target, current + slop)
    if target < current:
        return max(target, current - slop)
    return target


class Go2KeyboardTeleop(Node):
    def __init__(self):
        super().__init__("go2_keyboard_teleop")
        self.declare_parameter("cmd_vel_topic", "cmd_vel")
        self.declare_parameter("max_lin_vel_x", MAX_LIN_VEL_X)
        self.declare_parameter("max_lin_vel_y", MAX_LIN_VEL_Y)
        self.declare_parameter("max_ang_vel_z", MAX_ANG_VEL_Z)
        self.declare_parameter("publish_rate_hz", 20.0)

        topic = self.get_parameter("cmd_vel_topic").value
        self._max_vx = float(self.get_parameter("max_lin_vel_x").value)
        self._max_vy = float(self.get_parameter("max_lin_vel_y").value)
        self._max_wz = float(self.get_parameter("max_ang_vel_z").value)
        rate_hz = float(self.get_parameter("publish_rate_hz").value)

        qos = QoSProfile(depth=10)
        self._pub = self.create_publisher(Twist, topic, qos)

        self._target_vx = 0.0
        self._target_vy = 0.0
        self._target_wz = 0.0
        self._ctrl_vx = 0.0
        self._ctrl_vy = 0.0
        self._ctrl_wz = 0.0
        self._status = 0

        period = 1.0 / rate_hz if rate_hz > 0.0 else 0.05
        self.create_timer(period, self._publish_cmd)

        self.get_logger().info(f"Publishing to '{topic}'")

    def handle_key(self, key):
        if key == "w":
            self._target_vx = clamp(
                self._target_vx + LIN_VEL_X_STEP, -self._max_vx, self._max_vx
            )
        elif key == "s":
            self._target_vx = clamp(
                self._target_vx - LIN_VEL_X_STEP, -self._max_vx, self._max_vx
            )
        elif key == "a":
            self._target_vy = clamp(
                self._target_vy + LIN_VEL_Y_STEP, -self._max_vy, self._max_vy
            )
        elif key == "d":
            self._target_vy = clamp(
                self._target_vy - LIN_VEL_Y_STEP, -self._max_vy, self._max_vy
            )
        elif key in ("j", "q"):
            self._target_wz = clamp(
                self._target_wz + ANG_VEL_Z_STEP, -self._max_wz, self._max_wz
            )
        elif key in ("l", "e"):
            self._target_wz = clamp(
                self._target_wz - ANG_VEL_Z_STEP, -self._max_wz, self._max_wz
            )
        elif key == " ":
            self._target_vx = 0.0
            self._target_vy = 0.0
            self._target_wz = 0.0
            self._ctrl_vx = 0.0
            self._ctrl_vy = 0.0
            self._ctrl_wz = 0.0
        else:
            return False

        self._status += 1
        self._print_vels()
        return True

    def _print_vels(self):
        print(
            f"cmd: vx={self._target_vx:.2f}  vy={self._target_vy:.2f}  wz={self._target_wz:.2f}"
        )

    def _publish_cmd(self):
        self._ctrl_vx = smooth_profile(
            self._ctrl_vx, self._target_vx, LIN_VEL_X_STEP / 2.0
        )
        self._ctrl_vy = smooth_profile(
            self._ctrl_vy, self._target_vy, LIN_VEL_Y_STEP / 2.0
        )
        self._ctrl_wz = smooth_profile(
            self._ctrl_wz, self._target_wz, ANG_VEL_Z_STEP / 2.0
        )

        msg = Twist()
        msg.linear.x = self._ctrl_vx
        msg.linear.y = self._ctrl_vy
        msg.angular.z = self._ctrl_wz
        self._pub.publish(msg)

    def publish_stop(self):
        self._target_vx = 0.0
        self._target_vy = 0.0
        self._target_wz = 0.0
        self._ctrl_vx = 0.0
        self._ctrl_vy = 0.0
        self._ctrl_wz = 0.0
        self._publish_cmd()


def main(args=None):
    settings = None
    if os.name != "nt":
        settings = termios.tcgetattr(sys.stdin)

    rclpy.init(args=args)
    node = Go2KeyboardTeleop()

    print(HELP_MSG)

    try:
        while rclpy.ok():
            key = get_key(settings)
            if key == "\x03":
                break
            if key:
                node.handle_key(key)
                if node._status >= 20:
                    print(HELP_MSG)
                    node._status = 0
            rclpy.spin_once(node, timeout_sec=0.0)
    finally:
        node.publish_stop()
        node.destroy_node()
        rclpy.shutdown()
        if os.name != "nt" and settings is not None:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)


if __name__ == "__main__":
    main()
