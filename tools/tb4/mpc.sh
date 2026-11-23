#!/bin/bash
# ~/mpc_ws/mpc.sh start | stop
source /etc/turtlebot4/setup.bash; export ROS_SUPER_CLIENT=True
ros2 service call /mpc_tracker/${1:-stop} std_srvs/srv/Trigger
