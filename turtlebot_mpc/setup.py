import os
from glob import glob

from setuptools import setup

package_name = "turtlebot_mpc"

setup(
    name=package_name,
    version="1.0.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
        (os.path.join("share", package_name, "config"), glob("config/*.yaml")),
        (os.path.join("share", package_name, "worlds"), glob("worlds/*.world")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="turtlebot_mpc developers",
    maintainer_email="turtlebot-mpc@users.noreply.github.com",
    description="Model predictive trajectory tracking for the TurtleBot 3 / 4",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "mpc_tracker = turtlebot_mpc.tracker_node:main",
        ],
    },
)
