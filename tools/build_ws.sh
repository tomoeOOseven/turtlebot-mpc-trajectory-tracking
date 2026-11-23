#!/usr/bin/env bash
# Copy the package into a colcon workspace and build it (used for the WSL/Gazebo runs).
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WS="${MPC_WS:-$HOME/mpc_ws}"
mkdir -p "$WS/src"
rsync -a --delete --exclude __pycache__ "$REPO/turtlebot_mpc/" "$WS/src/turtlebot_mpc/"
source /opt/ros/humble/setup.bash
cd "$WS" && colcon build --packages-select turtlebot_mpc 2>&1 | tail -3
