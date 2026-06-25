"""Launch Go2 locomotion controller and keyboard teleop together."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg_share = FindPackageShare("go2_locomotion_controller")

    policy_path_arg = DeclareLaunchArgument(
        "policy_path",
        default_value=PathJoinSubstitution([pkg_share, "policy", "policy.onnx"]),
        description="Path to the ONNX policy file",
    )

    controller_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_share, "launch", "go2_controller.launch.py"]),
        ]),
        launch_arguments={"policy_path": LaunchConfiguration("policy_path")}.items(),
    )

    teleop_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([pkg_share, "launch", "go2_keyboard_teleop.launch.py"]),
        ]),
    )

    return LaunchDescription([
        policy_path_arg,
        controller_launch,
        teleop_launch,
    ])
