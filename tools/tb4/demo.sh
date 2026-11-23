#!/bin/bash
# Demo commands for the TurtleBot 4 Lite (namespace /robot1). Run ON THE ROBOT:
#
#   ssh ubuntu@<robot-ip>            (password: turtlebot4 on the stock image)
#   ~/mpc_ws/demo.sh check           battery, dock, odometry and LiDAR
#   ~/mpc_ws/demo.sh fix-lidar       restart the robot's ROS service (LiDAR stuck in standby,
#                                    or odometry missing); asks for the sudo password
#   ~/mpc_ws/demo.sh o1              one box ~1.2-1.6 m ahead on the line, goal 3.0 m ahead
#   ~/mpc_ws/demo.sh fig8            figure eight, 0.12 m/s, no obstacles (1.3 m clear all round)
#   ~/mpc_ws/demo.sh o2              two boxes (A on the line, B 2.4 m ahead 0.45 m left), goal 3.4 m
#   ~/mpc_ws/demo.sh stop            stop the robot now (from a second ssh window)
#   ~/mpc_ws/demo.sh install         (once) copy hw_run.py and the wrappers into ~/mpc_ws
#
# Every run first checks odometry and LiDAR and that the planned path is clear (the boxes
# placed on purpose excepted); it refuses to start otherwise and stops on its own if the
# tracking error exceeds 15 cm. Take the robot off the dock BY HAND (never the
# dock/undock actions), wait a minute, then run "check".

set -u
source /etc/turtlebot4/setup.bash
export ROS_SUPER_CLIENT=True
WS=$HOME/mpc_ws
STAMP=$(date +%H%M%S)

case "${1:-}" in
  check)
    printf "battery   "; timeout 15 ros2 topic echo --once /robot1/battery_state --field percentage 2>/dev/null | head -1
    printf "docked    "; timeout 10 ros2 topic echo --once /robot1/dock_status --field is_docked 2>/dev/null | head -1
    printf "odometry  "; timeout 8 ros2 topic hz /robot1/odom 2>/dev/null | grep -m1 average || echo "MISSING -> demo.sh fix-lidar"
    printf "lidar     "; timeout 8 ros2 topic hz /robot1/scan 2>/dev/null | grep -m1 average || echo "MISSING -> demo.sh fix-lidar"
    pgrep -f mpc_tracker >/dev/null && echo "WARNING: a tracker is still running -> demo.sh stop"
    ;;
  fix-lidar)
    sudo systemctl restart turtlebot4 && echo "restarted, waiting 35 s ..." && sleep 35 && "$0" check
    ;;
  o1)
    EXPECT_OBST="1.6,0.0,0.6" python3 "$WS/hw_run.py" demo_o1_$STAMP trajectory:=goal \
      goal_x:=3.0 goal_y:=0.0 goal_yaw:=0.0 cruise_speed:=0.12 avoidance:=true
    ;;
  o2)
    EXPECT_OBST="1.6,0.0,0.6;2.6,0.45,0.6" python3 "$WS/hw_run.py" demo_o2_$STAMP trajectory:=goal \
      goal_x:=3.4 goal_y:=0.0 goal_yaw:=0.0 cruise_speed:=0.12 avoidance:=true
    ;;
  fig8)
    python3 "$WS/hw_run.py" demo_fig8_$STAMP trajectory:=figure8 size:=0.8 cruise_speed:=0.12 \
      avoidance:=true
    ;;
  stop)
    "$WS/mpc.sh" stop >/dev/null 2>&1
    pkill -TERM -f "turtlebot_mpc robot.launch" ; pkill -TERM -f "lib/turtlebot_mpc/mpc_tracker"
    sleep 2; pkill -f "world --child-frame-id odom"
    pgrep -f mpc_tracker >/dev/null && echo "still running" || echo "stopped"
    ;;
  install)
    SRC=$WS/src/tools
    cp "$SRC/hw_run.py" "$WS/hw_run.py"
    cp "$SRC/tb4/run_mpc.sh" "$SRC/tb4/mpc.sh" "$SRC/tb4/robot1.yaml" "$SRC/tb4/demo.sh" "$WS/"
    chmod +x "$WS"/*.sh
    echo "installed into $WS"
    ;;
  *)
    sed -n '2,17p' "$0"
    ;;
esac
