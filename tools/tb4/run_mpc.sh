#!/bin/bash
# Run the MPC tracker on this TurtleBot 4 (namespace /robot1). Extra args go to the launch file:
#   ~/mpc_ws/run_mpc.sh trajectory:=figure8 size:=0.8 cruise_speed:=0.08 avoidance:=false
source /etc/turtlebot4/setup.bash
source ~/mpc_ws/install/setup.bash
export ROS_SUPER_CLIENT=True
exec ros2 launch turtlebot_mpc robot.launch.py robot:=turtlebot4 extra_params:=$HOME/mpc_ws/robot1.yaml "$@"
