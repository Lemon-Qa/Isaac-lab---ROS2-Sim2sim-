from setuptools import find_packages, setup
import os
from glob import glob

package_name = "go2_locomotion_controller"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
        (f"share/{package_name}/launch", glob("launch/*.py")),
        (f"share/{package_name}/policy", glob("policy/*.onnx")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="user",
    maintainer_email="user@example.com",
    description="Go2 quadruped locomotion controller using trained RL policy (ONNX)",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "go2_controller = go2_locomotion_controller.go2_controller:main",
            "go2_keyboard_teleop = go2_locomotion_controller.go2_keyboard_teleop:main",
        ],
    },
)
