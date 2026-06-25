from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("cmd_vel_topic", default_value="cmd_vel"),
        DeclareLaunchArgument("max_lin_vel_x", default_value="1.0"),
        DeclareLaunchArgument("max_lin_vel_y", default_value="0.4"),
        DeclareLaunchArgument("max_ang_vel_z", default_value="1.0"),
        Node(
            package="go2_locomotion_controller",
            executable="go2_keyboard_teleop",
            name="go2_keyboard_teleop",
            output="screen",
            parameters=[{
                "cmd_vel_topic": LaunchConfiguration("cmd_vel_topic"),
                "max_lin_vel_x": LaunchConfiguration("max_lin_vel_x"),
                "max_lin_vel_y": LaunchConfiguration("max_lin_vel_y"),
                "max_ang_vel_z": LaunchConfiguration("max_ang_vel_z"),
            }],
        ),
    ])
