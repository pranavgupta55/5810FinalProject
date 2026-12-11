import os
from glob import glob

from generate_parameter_library_py.setup_helper import generate_parameter_module
from setuptools import find_packages, setup

package_name = "uav"

generate_parameter_module(
    "uav_mission_parameters",
    "config/uav_mission_parameters.yaml",
)

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (
            os.path.join("share", package_name, "launch"),
            [os.path.join("launch", "uav_hardware.launch.py")],
        ),
        (
            os.path.join("share", package_name, "config", "camera_calibrations"),
            glob(os.path.join("config", "camera_calibrations", "*.yaml")),
        ),
        (
            os.path.join("share", package_name, "config"),
            [os.path.join("config", "zenoh_bridge.json5")],
        ),
        (
            os.path.join("share", package_name, "missions"),
            glob(os.path.join("missions", "*.yaml")),
        ),
        (
            "share/uav/scripts",
            ["scripts/mavlink_ulog_streaming.py", "scripts/px4_dds_params.py"],
        ),
    ],
    install_requires=["setuptools", "pydantic>=2,<3"],
    zip_safe=True,
    maintainer="ubuntu",
    maintainer_email="ubuntu@todo.todo",
    description="TODO: Package description",
    license="TODO: License declaration",
    entry_points={
        "console_scripts": [
            "uav_mission = uav.uav_mission:main",
            "detection_projector = uav.detection_projector:main",
        ],
    },
)
