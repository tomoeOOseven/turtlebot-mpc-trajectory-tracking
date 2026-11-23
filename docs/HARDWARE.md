# Running the MPC tracker on a physical TurtleBot

This guide takes the package from the simulator to a real robot: a TurtleBot 4 / 4 Lite (the
lab robot, section below) or a TurtleBot3 Burger (sections 0-8; Waffle / Waffle Pi work the same
way with `TURTLEBOT3_MODEL` set accordingly).

## TurtleBot 4 / 4 Lite (Create 3 base)

The same node runs on a TurtleBot 4 or 4 Lite. `robot:=turtlebot4` loads
`config/turtlebot4.yaml`, which sets the Create 3 kinematics (0.233 m wheel separation,
0.306 m/s top speed, 0.175 m radius), the RPLIDAR mounting (turned +90 deg), a 0.22 m self filter
for the standoffs around the LiDAR, and larger safety distances. Everything else in this guide
applies; the differences are:

1. **Bringup is already running.** The robot's Raspberry Pi starts the TurtleBot 4 nodes at boot,
   so skip `turtlebot3_bringup` and `TURTLEBOT3_MODEL`. On the laptop use the robot's
   `ROS_DOMAIN_ID` and `RMW_IMPLEMENTATION` (see `turtlebot4-setup` on the Pi; the defaults are
   domain 0 and Fast DDS), then check:
   ```bash
   ros2 topic list | grep -E "odom|scan|cmd_vel"   # a /robotN/ prefix means a namespace (step 4)
   ros2 topic hz /odom ; ros2 topic hz /scan
   ```
2. **Take it off the dock by hand**, and put it back by hand to charge. On the lab robot
   (TurtleBot 4 Humble image) a dock/undock action sent through the `/robotN` namespace crashed
   `create3_republisher`, after which odometry, battery and dock topics disappear until
   `sudo systemctl restart turtlebot4`.
3. **Check the LiDAR orientation once.** `ros2 run tf2_ros tf2_echo base_link rplidar_link` should
   show a yaw of about +90 deg (1.57 rad). If it differs, pass the measured pose:
   `-p lidar_pose:="[x, y, yaw]"` via an `extra_params` file. Sanity test: hold a box 0.5 m in
   front of the robot, start a goal run straight ahead with avoidance on, and the robot must
   slow and stop (`stop_distance` 0.30 m) rather than drive into it.
4. **Namespaced robots:** set `odom_topic`, `scan_topic` and `cmd_vel_topic` (for example
   `/robot1/odom`) in an `extra_params` file.
5. **Run it on the robot's Raspberry Pi.** The TurtleBot 4 image uses a Fast DDS discovery
   server; the tracker runs on the Pi itself (it needs only `rclpy` and `numpy`; the QP solver
   is plain numpy, about 8 ms per step on a Pi 4), which also keeps Wi-Fi out of the loop.
   Copy the package to `~/mpc_ws/src`, build it, and use a wrapper such as:
   ```bash
   source /etc/turtlebot4/setup.bash && source ~/mpc_ws/install/setup.bash
   export ROS_SUPER_CLIENT=True        # see every endpoint through the discovery server
   ros2 launch turtlebot_mpc robot.launch.py robot:=turtlebot4 extra_params:=$HOME/mpc_ws/robot1.yaml        trajectory:=figure8 size:=0.8 cruise_speed:=0.08 avoidance:=false
   ros2 service call /mpc_tracker/start std_srvs/srv/Trigger      # second terminal
   ```
   (`robot1.yaml` sets the three `/robot1/...` topics.) The startup line must read
   `model=turtlebot4 ... delay_steps=4 ... lidar=(-0.040, 0.000, 90 deg)`. All trajectory and
   obstacle commands below work the same with `robot:=turtlebot4` added. Stop a background launch
   with `kill` (SIGTERM); the node publishes zero velocity on SIGINT and SIGTERM.
6. **Create 3 specifics:** the base applies `/cmd_vel` about 0.2 s late (4 control periods,
   measured from the logs), so `config/turtlebot4.yaml` sets `mpc.delay_steps: 4`; it refuses to
   drive backwards more than a few centimetres, so `mpc.v_min: 0.0`; it stops on bumper or cliff
   events. Obstacles must reach the RPLIDAR scan plane (about 0.2 m above the floor on the Lite).

## 0. What you need

* TurtleBot3 with ROS 2 Humble on the Raspberry Pi (`turtlebot3_bringup`, LDS-01 or LDS-02 LiDAR).
* A remote PC with Ubuntu 22.04 + ROS 2 Humble on the same network (or run the tracker on the Pi;
  it only needs `rclpy` and `numpy`).
* Free floor of about 3 m x 3 m for the default shapes, a few obstacles that are at least as tall
  as the LiDAR (about 0.2 m above the floor): bins, boxes, cones, cylinders.
* A tape measure and floor tape to mark the start pose and the goal.

## 1. Network and bringup

On **both** machines:

```bash
export ROS_DOMAIN_ID=30            # any value, but the same on both machines
export TURTLEBOT3_MODEL=burger
```

On the robot:

```bash
ros2 launch turtlebot3_bringup robot.launch.py
```

On the remote PC, check the data flow:

```bash
ros2 topic hz /odom                 # ~ 20-30 Hz
ros2 topic hz /scan                 # ~ 5 Hz
ros2 topic info /cmd_vel -v         # note the message type of the subscriber
```

`/cmd_vel` type: recent Humble releases of `turtlebot3_bringup` set
`enable_stamped_cmd_vel: true` and expect `geometry_msgs/TwistStamped`; older ones expect
`geometry_msgs/Twist`. The node detects the type automatically (`cmd_vel_type: auto`). If the
robot does not move, force it with `-p cmd_vel_type:=twist_stamped` or `twist`.

## 2. Build the package

```bash
mkdir -p ~/mpc_ws/src && cd ~/mpc_ws/src
git clone <this repository> turtlebot-mpc     # colcon finds the package inside it
cd ~/mpc_ws && colcon build --packages-select turtlebot_mpc
source install/setup.bash
```

## 3. First motion: no obstacles, low speed

Put the robot on a marked start pose with free space around it. The hardware configuration
(`config/hardware.yaml`) uses `relative_to_start: true`, so every shape is defined in the robot's
start frame (x forward, y left) and the figure eight starts at the robot heading forward.

```bash
ros2 launch turtlebot_mpc robot.launch.py trajectory:=figure8 size:=0.8 cruise_speed:=0.08 avoidance:=false
ros2 service call /mpc_tracker/start std_srvs/srv/Trigger
```

Stop at any time with `ros2 service call /mpc_tracker/stop std_srvs/srv/Trigger` (or Ctrl-C,
which publishes a zero command on shutdown). Keep the TurtleBot3 power switch within reach.

What to check:

* the robot moves forward first (if it turns the wrong way, check the odometry sign conventions
  and that only one node publishes `/cmd_vel`);
* the log line `publishing TwistStamped|Twist on /cmd_vel` matches step 1;
* the log CSV appears in `~/mpc_logs/`.

Then raise `cruise_speed` to 0.12-0.15 m/s.

## 4. Desired, random and goal trajectories

```bash
# circle of radius 0.8 m that starts at the robot (centre 0.8 m to its left)
ros2 launch turtlebot_mpc robot.launch.py trajectory:=circle radius:=0.8 cy:=0.8
# goal 2 m ahead and 0.5 m to the left, arriving with heading 0
ros2 launch turtlebot_mpc robot.launch.py trajectory:=goal goal_x:=2.0 goal_y:=0.5 goal_yaw:=0.0
# random smooth trajectory inside [-1.2, 1.2]^2 m around the start (change the seed for another)
ros2 launch turtlebot_mpc robot.launch.py trajectory:=random seed:=7
```

Varying initial poses: start the robot anywhere. To place the shapes in a fixed floor frame
instead of the start frame, write a small YAML file and pass it with `extra_params:=floor.yaml`:

```yaml
mpc_tracker:
  ros__parameters:
    relative_to_start: false
    odom_to_world: [0.40, -0.25, 1.57]   # robot pose in the floor frame at bringup (x, y, yaw)
```

The connector, or the in-place turn when the trajectory starts behind the robot, then takes the
robot onto the trajectory from wherever it starts. (Restart the bringup, or measure the pose
again, before each run: odometry starts at zero when the bringup starts.)

## 5. Obstacles

Enable avoidance (default) and place obstacles on or next to the path:

```bash
ros2 launch turtlebot_mpc robot.launch.py trajectory:=goal goal_x:=2.5 goal_y:=0.0
ros2 service call /mpc_tracker/start std_srvs/srv/Trigger
```

A good first test is a single box 1.2 m ahead on the straight line to the goal, then a second one
offset 0.3 m to the side further on. The reference keeps `avoid.r_safe` = 0.30 m from every
LiDAR point; the robot (radius 0.105 m) then passes about 0.2 m from the obstacle surface.

Notes for the real LiDAR:

* Points closer than the sensor's minimum range (0.12 m for LDS-01, 0.16 m for LDS-02) are
  invisible; the 4 s point memory (`scan_memory`) covers that dead zone, which is why moving
  obstacles leave a short-lived "ghost".
* Obstacles lower than the scan plane (about 0.17-0.19 m on the Burger) are not seen at all.
* Black or very shiny surfaces return few points; prefer matte, light-coloured obstacles.
* If the robot stops in front of a gap that looks wide enough, reduce `avoid.r_safe` to 0.25.

## 6. Measuring performance

The log contains the commanded and measured quantities at the control rate:

```bash
python3 tools/analyze_logs.py ~/mpc_logs/*.csv --figures hw_figures --prefix hw_
```

The tracking error in the log is measured against odometry, so it does not include odometry drift.
For the absolute error, mark the final pose of the robot on the floor and measure it against the
goal (or against the start pose for closed shapes such as the circle and the figure eight).
Repeat each run 3-5 times and report mean and spread.

## 7. Parameters worth knowing

| Parameter | Default | Effect |
|---|---|---|
| `cruise_speed` | 0.12 (hardware) | top speed along the trajectory |
| `margin` | 0.75 | fraction of the wheel limit the trajectory may use; the rest is control authority |
| `mpc.horizon`, `mpc.dt` | 15, 0.1 s | prediction horizon (1.5 s); longer = smoother, slower to solve |
| `mpc.q_lat`, `mpc.q_long`, `mpc.q_th` | 200, 80, 3 | cross-track, along-track and heading error weights |
| `mpc.rd_v`, `mpc.rd_w` | 20, 0.6 | input-rate weights; larger = smoother commands |
| `mpc.delay_steps` | 1 (TurtleBot 4: 4) | command latency the MPC predicts through |
| `mpc.dist_gain` | 0.04 | offset-free disturbance observer (0 disables) |
| `mpc.v_min` | -max_linear (TurtleBot 4: 0) | lowest forward speed the MPC may plan |
| `avoid.r_safe` | 0.30 | clearance of the reference from obstacle points |
| `stop_distance` / `slow_distance` | 0.22 / 0.45 | forward safety corridor |
| `e_replan` | 0.40 | tracking error that triggers re-planning back onto the path |
| `max_linear`, `max_angular` | model limits | lower them for cautious tests |

## 8. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| Robot does not move, no errors | `/cmd_vel` type mismatch; set `cmd_vel_type` explicitly |
| `odometry stale, holding` | network latency or clock skew; check `ros2 topic hz /odom`, use NTP/chrony on both machines |
| `scan stale, holding` | LiDAR driver not running, or `scan_timeout` too strict for the network |
| Robot weaves or oscillates | command latency larger than `mpc.delay_steps`: estimate it from the log (lag between `w` and `w_odom`) and set it; or raise `mpc.rd_w` |
| Steady sideways offset | disturbance observer off or too slow; check `d_v`, `d_w` in the log, raise `mpc.dist_gain` to 0.08 |
| Robot stops in front of every obstacle | `avoid.r_safe` too large for the space, or obstacles closer together than 2 r_safe |
| Final position off by several cm | odometry drift; measure on the floor (section 6) and reduce speed |
