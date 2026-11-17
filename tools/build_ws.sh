#!/usr/bin/env bash
# Copy the package into a colcon workspace and build it (used for the WSL/Gazebo runs).
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
WS="${SMC_WS:-$HOME/smc_ws}"
mkdir -p "$WS/src"
rsync -a --delete --exclude __pycache__ "$REPO/turtlebot3_smc/" "$WS/src/turtlebot3_smc/"
source /opt/ros/humble/setup.bash
cd "$WS" && colcon build --packages-select turtlebot3_smc 2>&1 | tail -3
