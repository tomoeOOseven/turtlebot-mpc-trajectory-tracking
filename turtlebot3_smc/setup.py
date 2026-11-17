import os
from glob import glob

from setuptools import setup

package_name = "turtlebot3_smc"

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
    maintainer="turtlebot3_smc developers",
    maintainer_email="turtlebot3-smc@users.noreply.github.com",
    description="Sliding-mode trajectory tracking for the TurtleBot3",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "smc_tracker = turtlebot3_smc.tracker_node:main",
        ],
    },
)
