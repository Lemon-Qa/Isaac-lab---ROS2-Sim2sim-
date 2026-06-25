from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    policy_path_arg = DeclareLaunchArgument(
        "policy_path",
        default_value=PathJoinSubstitution([
            FindPackageShare("go2_locomotion_controller"),
            "policy",
            "policy.onnx",
        ]),
        description="Path to the ONNX policy file",
    )

    controller_node = Node(
        package="go2_locomotion_controller",
        executable="go2_controller",
        name="go2_locomotion_controller",
        parameters=[{
            "use_sim_time": True,
            "policy_path": LaunchConfiguration("policy_path"),
            "publish_period_ms": 20,
        }],
        output="screen",
    )

    return LaunchDescription([
        policy_path_arg,
        controller_node,
    ])
