"""Gazebo Classic simulation: world + TurtleBot3 + SMC tracker.

ros2 launch turtlebot3_smc sim.launch.py world:=arena trajectory:=figure8 x:=-0.5 y:=-1.4 yaw:=0.3
Extra tracker parameters can be passed with params_file:=<yaml>.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, IncludeLaunchDescription,
                            RegisterEventHandler, SetEnvironmentVariable)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node


def generate_launch_description():
    pkg = get_package_share_directory("turtlebot3_smc")
    tb3 = get_package_share_directory("turtlebot3_gazebo")
    gz = get_package_share_directory("gazebo_ros")
    model = os.environ.get("TURTLEBOT3_MODEL", "burger")
    sdf = os.path.join(tb3, "models", f"turtlebot3_{model}", "model.sdf")

    L = LaunchConfiguration
    args = [
        DeclareLaunchArgument("world", default_value="arena", description="arena | empty"),
        DeclareLaunchArgument("gui", default_value="false"),
        DeclareLaunchArgument("x", default_value="0.0"),
        DeclareLaunchArgument("y", default_value="0.0"),
        DeclareLaunchArgument("yaw", default_value="0.0"),
        DeclareLaunchArgument("trajectory", default_value="figure8"),
        DeclareLaunchArgument("controller", default_value="smc"),
        DeclareLaunchArgument("avoidance", default_value="true"),
        DeclareLaunchArgument("use_connector", default_value="true"),
        DeclareLaunchArgument("run_name", default_value=""),
        DeclareLaunchArgument("log_dir", default_value=os.path.expanduser("~/smc_logs")),
        DeclareLaunchArgument("params_file", default_value=os.path.join(pkg, "config", "smc.yaml")),
        DeclareLaunchArgument("extra_params", default_value=os.path.join(pkg, "config", "smc.yaml")),
        DeclareLaunchArgument("exit_on_done", default_value="true"),
    ]
    world = PythonExpression([
        "'", os.path.join(pkg, "worlds", "smc_arena.world"), "' if '", L("world"),
        "' == 'arena' else '", os.path.join(tb3, "worlds", "empty_world.world"), "'"])

    gzserver = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(gz, "launch", "gzserver.launch.py")),
        launch_arguments={"world": world,
                          "params_file": os.path.join(pkg, "config", "gazebo.yaml")}.items())
    gzclient = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(gz, "launch", "gzclient.launch.py")),
        condition=IfCondition(L("gui")))
    rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(tb3, "launch", "robot_state_publisher.launch.py")),
        launch_arguments={"use_sim_time": "true"}.items())
    spawn = Node(package="gazebo_ros", executable="spawn_entity.py", output="screen",
                 arguments=["-entity", model, "-file", sdf, "-x", L("x"), "-y", L("y"),
                            "-z", "0.01", "-Y", L("yaw")])
    tracker = Node(
        package="turtlebot3_smc", executable="smc_tracker", name="smc_tracker", output="screen",
        parameters=[L("params_file"), L("extra_params"), {
            "use_sim_time": True,
            "trajectory": L("trajectory"),
            "controller": L("controller"),
            "avoidance": PythonExpression(["'", L("avoidance"), "' == 'true'"]),
            "use_connector": PythonExpression(["'", L("use_connector"), "' == 'true'"]),
            "run_name": L("run_name"),
            "log_dir": L("log_dir"),
            "exit_on_done": PythonExpression(["'", L("exit_on_done"), "' == 'true'"]),
            "cmd_vel_type": "twist",
        }])
    stop_all = RegisterEventHandler(OnProcessExit(target_action=tracker,
                                                  on_exit=[EmitEvent(event=Shutdown())]))
    return LaunchDescription(args + [
        SetEnvironmentVariable("TURTLEBOT3_MODEL", model),
        gzserver, gzclient, rsp, spawn, tracker, stop_all])
