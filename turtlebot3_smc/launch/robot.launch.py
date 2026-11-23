"""Physical TurtleBot3: run on the remote PC (or on the robot's Raspberry Pi) after
`ros2 launch turtlebot3_bringup robot.launch.py` is up on the robot.

ros2 launch turtlebot3_smc robot.launch.py trajectory:=figure8
ros2 launch turtlebot3_smc robot.launch.py trajectory:=goal goal_x:=2.0 goal_y:=0.5
ros2 launch turtlebot3_smc robot.launch.py trajectory:=circle radius:=0.8 cy:=0.8
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("turtlebot3_smc")
    L = LaunchConfiguration
    args = [
        DeclareLaunchArgument("trajectory", default_value="figure8"),
        DeclareLaunchArgument("controller", default_value="smc"),
        DeclareLaunchArgument("avoidance", default_value="true"),
        DeclareLaunchArgument("goal_x", default_value="1.5"),
        DeclareLaunchArgument("goal_y", default_value="0.5"),
        DeclareLaunchArgument("goal_yaw", default_value="0.0"),
        DeclareLaunchArgument("seed", default_value="0"),
        DeclareLaunchArgument("cx", default_value="0.0"),
        DeclareLaunchArgument("cy", default_value="0.0"),
        DeclareLaunchArgument("radius", default_value="0.8"),
        DeclareLaunchArgument("size", default_value="1.0"),
        DeclareLaunchArgument("cruise_speed", default_value="0.12"),
        DeclareLaunchArgument("autostart", default_value="false",
                              description="false: call ~/start when the area is clear"),
        DeclareLaunchArgument("run_name", default_value=""),
        DeclareLaunchArgument("rviz", default_value="false"),
        DeclareLaunchArgument("robot", default_value="turtlebot3",
                              description="turtlebot3 | turtlebot4 (loads config/turtlebot4.yaml)"),
        DeclareLaunchArgument("extra_params", default_value=os.path.join(pkg, "config", "hardware.yaml")),
    ]
    hw = os.path.join(pkg, "config", "hardware.yaml")
    tb4 = os.path.join(pkg, "config", "turtlebot4.yaml")
    robot_params = PythonExpression(
        ["'", tb4, "' if '", L("robot"), "'.startswith('turtlebot4') else '", hw, "'"])
    tracker = Node(
        package="turtlebot3_smc", executable="smc_tracker", name="smc_tracker", output="screen",
        parameters=[os.path.join(pkg, "config", "smc.yaml"),
                    hw, robot_params,
                    L("extra_params"), {
                        "trajectory": L("trajectory"),
                        "controller": L("controller"),
                        "avoidance": PythonExpression(["'", L("avoidance"), "' == 'true'"]),
                        "goal_x": PythonExpression(["float(", L("goal_x"), ")"]),
                        "goal_y": PythonExpression(["float(", L("goal_y"), ")"]),
                        "goal_yaw": PythonExpression(["float(", L("goal_yaw"), ")"]),
                        "seed": PythonExpression(["int(", L("seed"), ")"]),
                        "cx": PythonExpression(["float(", L("cx"), ")"]),
                        "cy": PythonExpression(["float(", L("cy"), ")"]),
                        "radius": PythonExpression(["float(", L("radius"), ")"]),
                        "size": PythonExpression(["float(", L("size"), ")"]),
                        "cruise_speed": PythonExpression(["float(", L("cruise_speed"), ")"]),
                        "autostart": PythonExpression(["'", L("autostart"), "' == 'true'"]),
                        "run_name": L("run_name"),
                    }])
    # 'world' is the trajectory frame; with relative_to_start it coincides with the
    # robot's start pose, which is odom's origin right after bringup.
    tf = Node(package="tf2_ros", executable="static_transform_publisher",
              arguments=["--frame-id", "world", "--child-frame-id", "odom"])
    rviz = Node(package="rviz2", executable="rviz2", condition=IfCondition(L("rviz")),
                arguments=["-f", "world"])
    return LaunchDescription(args + [tracker, tf, rviz])
