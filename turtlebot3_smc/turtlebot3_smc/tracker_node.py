"""ROS 2 node: sliding-mode trajectory tracking with LiDAR obstacle avoidance.

Subscribes : /odom (nav_msgs/Odometry), /scan (sensor_msgs/LaserScan)
Publishes  : /cmd_vel (geometry_msgs/Twist or TwistStamped, detected automatically),
             ~/reference_path, ~/actual_path (nav_msgs/Path),
             ~/reference_pose (geometry_msgs/PoseStamped)
Services   : ~/start, ~/stop (std_srvs/Trigger)

The same node runs in Gazebo and on the physical TurtleBot3; only parameters
differ (see config/ and launch/).
"""
import csv
import math
import os
import signal
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist, TwistStamped
from nav_msgs.msg import Odometry, Path
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_srvs.srv import Trigger

from .avoidance import AvoidanceParams, ObstacleMemory, scan_to_points
from .controllers import KanayamaController, KanayamaGains, SMCGains, SlidingModeController
from .robot import limits_for, wrap_angle
from .tracker import Tracker, TrackerParams
from .trajectory import build_trajectory


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def compose(a, b):
    """Pose composition a * b for planar poses (x, y, yaw)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return (a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], wrap_angle(a[2] + b[2]))


def invert(a):
    c, s = math.cos(a[2]), math.sin(a[2])
    return (-c * a[0] - s * a[1], s * a[0] - c * a[1], -a[2])


class SMCTrackerNode(Node):
    def __init__(self):
        super().__init__("smc_tracker")
        P = self.declare_parameter
        P("robot_model", os.environ.get("TURTLEBOT3_MODEL", "burger"))
        P("max_linear", 0.0)              # 0 keeps the model's limit
        P("max_angular", 0.0)
        P("lidar_pose", [0.0, 0.0, 0.0, 0.0])   # [x, y, yaw]; any other length = model default
        P("self_filter_radius", 0.0)      # drop scan points closer than this to the base centre
        P("odom_topic", "/odom")
        P("scan_topic", "/scan")
        P("control_rate", 20.0)
        P("trajectory", "figure8")        # circle | figure8 | random | goal | waypoints
        P("cruise_speed", 0.15)
        P("margin", 0.75)
        P("accel", 0.25)
        P("cx", 0.0)
        P("cy", 0.0)
        P("radius", 1.0)
        P("size", 1.5)
        P("rotation", 0.0)
        P("laps", 1.0)
        P("ccw", True)
        P("seed", 0)
        P("segments", 6)
        P("bounds", [-2.0, 2.0, -2.0, 2.0])
        P("goal_x", 1.5)
        P("goal_y", 1.0)
        P("goal_yaw", 0.0)
        P("waypoints", [1.0, 0.0, 1.0, 1.0])
        P("use_connector", True)
        P("relative_to_start", False)     # interpret the shape in the robot's start frame
        P("odom_to_world", [0.0, 0.0, 0.0])
        P("controller", "smc")            # smc | kanayama
        for k, v in vars(SMCGains()).items():
            P("smc." + k, v)
        for k, v in vars(KanayamaGains()).items():
            P("kanayama." + k, v)
        P("avoidance", True)
        for k, v in vars(AvoidanceParams()).items():
            P("avoid." + k, v)
        P("stop_distance", 0.22)
        P("slow_distance", 0.45)
        P("goal_tolerance", 0.05)
        P("e_replan", 0.40)
        P("align_threshold", 0.5)
        P("scan_max_range", 3.0)
        P("scan_memory", 4.0)
        P("odom_timeout", 0.5)
        P("scan_timeout", 1.0)
        P("cmd_vel_topic", "/cmd_vel")
        P("cmd_vel_type", "auto")         # auto | twist | twist_stamped
        P("autostart", True)
        P("start_delay", 1.0)
        P("exit_on_done", False)
        P("log_dir", os.path.expanduser("~/smc_logs"))
        P("run_name", "")

        g = self.get_parameter
        overrides = {}
        if g("max_linear").value > 0:
            overrides.update(max_linear=g("max_linear").value,
                             max_wheel_speed=g("max_linear").value)
        if g("max_angular").value > 0:
            overrides["max_angular"] = g("max_angular").value
        # LiDAR mounting [x, y, yaw] in the base frame; empty keeps the model's value
        lidar_pose = list(g("lidar_pose").value)
        if len(lidar_pose) == 3:
            overrides.update(lidar_x=float(lidar_pose[0]), lidar_y=float(lidar_pose[1]),
                             lidar_yaw=float(lidar_pose[2]))
        self.lim = limits_for(g("robot_model").value, **overrides)
        self.rate = float(g("control_rate").value)

        self.odom_pose = None
        self.odom_stamp = None
        self.odom_twist = (0.0, 0.0)
        self.scan_stamp = None
        self.mem = ObstacleMemory(horizon=float(g("scan_memory").value))
        self.tracker = None
        self.active = False
        self.finished = False
        self.t_start = None
        self.last_t = None
        self.world_from_odom = tuple(g("odom_to_world").value)
        self.cmd_pub = None
        self.cmd_stamped = False
        self.t_created = time.monotonic()
        self.log_file = None
        self.log_writer = None
        self.actual_path = Path()
        self.actual_path.header.frame_id = "world"

        self.create_subscription(Odometry, g("odom_topic").value, self.on_odom, 20)
        self.create_subscription(LaserScan, g("scan_topic").value, self.on_scan,
                                 qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.ref_path_pub = self.create_publisher(Path, "~/reference_path", latched)
        self.act_path_pub = self.create_publisher(Path, "~/actual_path", 10)
        self.ref_pose_pub = self.create_publisher(PoseStamped, "~/reference_pose", 10)
        self.create_service(Trigger, "~/start", self.srv_start)
        self.create_service(Trigger, "~/stop", self.srv_stop)
        self.timer = self.create_timer(1.0 / self.rate, self.on_timer)
        self.get_logger().info(
            f"SMC tracker ready: model={g('robot_model').value} trajectory={g('trajectory').value} "
            f"controller={g('controller').value} avoidance={g('avoidance').value} "
            f"lidar=({self.lim.lidar_x:.3f}, {self.lim.lidar_y:.3f}, "
            f"{math.degrees(self.lim.lidar_yaw):.0f} deg) "
            f"self_filter={g('self_filter_radius').value:.2f} m "
            f"topics={g('odom_topic').value},{g('scan_topic').value}")

    # ------------------------------------------------------------------ sensors
    def on_odom(self, msg: Odometry):
        p = msg.pose.pose
        self.odom_pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))
        self.odom_twist = (msg.twist.twist.linear.x, msg.twist.twist.angular.z)
        self.odom_stamp = self.now()

    def on_scan(self, msg: LaserScan):
        if self.odom_pose is None:
            return
        pose = self.world_pose()
        lid = (self.lim.lidar_x, self.lim.lidar_y, self.lim.lidar_yaw)
        pts = scan_to_points(msg.ranges, msg.angle_min, msg.angle_increment, msg.range_min,
                             msg.range_max, pose, lid,
                             max_use_range=float(self.get_parameter("scan_max_range").value),
                             self_radius=float(self.get_parameter("self_filter_radius").value))
        self.scan_stamp = self.now()
        self.mem.add(pts, self.scan_stamp)

    # ------------------------------------------------------------------ helpers
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def world_pose(self):
        return compose(self.world_from_odom, self.odom_pose)

    def ensure_publisher(self) -> bool:
        if self.cmd_pub is not None:
            return True
        topic = self.get_parameter("cmd_vel_topic").value
        mode = self.get_parameter("cmd_vel_type").value
        if mode == "auto":
            infos = self.get_subscriptions_info_by_topic(topic)
            types = {i.topic_type for i in infos}
            if "geometry_msgs/msg/TwistStamped" in types:
                mode = "twist_stamped"
            elif "geometry_msgs/msg/Twist" in types:
                mode = "twist"
            elif time.monotonic() - self.t_created < 5.0:
                return False      # wait for the base driver to appear
            else:
                self.get_logger().warn(f"no subscriber on {topic}; assuming geometry_msgs/Twist")
                mode = "twist"
        self.cmd_stamped = mode == "twist_stamped"
        self.cmd_pub = self.create_publisher(TwistStamped if self.cmd_stamped else Twist, topic, 10)
        self.get_logger().info(f"publishing {'TwistStamped' if self.cmd_stamped else 'Twist'} on {topic}")
        return True

    def publish_cmd(self, v: float, w: float):
        if self.cmd_pub is None:
            return
        if self.cmd_stamped:
            msg = TwistStamped()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = "base_footprint"
            msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        else:
            msg = Twist()
            msg.linear.x, msg.angular.z = float(v), float(w)
        self.cmd_pub.publish(msg)

    def make_pose(self, x, y, th, stamp):
        ps = PoseStamped()
        ps.header.frame_id = "world"
        ps.header.stamp = stamp
        ps.pose.position.x, ps.pose.position.y = float(x), float(y)
        ps.pose.orientation.z, ps.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        return ps

    # ------------------------------------------------------------------ set-up
    def build(self):
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        if g("relative_to_start"):
            # world frame := robot pose at start
            self.world_from_odom = invert(self.odom_pose)
        start = self.world_pose()
        kind = g("trajectory")
        wp = list(g("waypoints"))
        params = {k: g(k) for k in ("cruise_speed", "margin", "accel", "cx", "cy", "radius", "size",
                                    "rotation", "laps", "ccw", "seed", "segments", "goal_x",
                                    "goal_y", "goal_yaw")}
        params["bounds"] = tuple(g("bounds"))
        params["points"] = np.array(wp, float).reshape(-1, 2) if len(wp) >= 2 else [[1.0, 0.0]]
        traj = build_trajectory(kind, start, self.lim, params, connector=g("use_connector"))

        if g("controller") == "kanayama":
            ctrl = KanayamaController(KanayamaGains(**{k: g("kanayama." + k)
                                                       for k in vars(KanayamaGains())}))
        else:
            ctrl = SlidingModeController(SMCGains(**{k: g("smc." + k) for k in vars(SMCGains())}))
        tp = TrackerParams(stop_distance=g("stop_distance"), slow_distance=g("slow_distance"),
                           goal_tolerance=g("goal_tolerance"), avoidance=g("avoidance"),
                           e_replan=g("e_replan"), align_threshold=g("align_threshold"),
                           avoid=AvoidanceParams(**{k: g("avoid." + k)
                                                    for k in vars(AvoidanceParams())}))
        self.tracker = Tracker(traj, self.lim, ctrl, tp)
        self.get_logger().info(
            f"trajectory '{kind}': length {traj.length:.2f} m, duration {traj.duration:.1f} s, "
            f"start pose ({start[0]:.2f}, {start[1]:.2f}, {math.degrees(start[2]):.0f} deg)")

        stamp = self.get_clock().now().to_msg()
        path = Path()
        path.header.frame_id = "world"
        path.header.stamp = stamp
        for i in range(0, len(traj.path_xy), 5):
            x, y = traj.path_xy[i]
            path.poses.append(self.make_pose(x, y, traj.path_th[i], stamp))
        self.ref_path_pub.publish(path)
        self.open_log(kind)

    def open_log(self, kind):
        d = os.path.expanduser(self.get_parameter("log_dir").value)
        os.makedirs(d, exist_ok=True)
        name = self.get_parameter("run_name").value or time.strftime(f"{kind}_%Y%m%d_%H%M%S")
        path = os.path.join(d, name + ".csv")
        self.log_file = open(path, "w", newline="")
        self.log_writer = None
        self.log_path = path
        # the reference path itself, for plotting
        np.savetxt(os.path.join(d, name + "_path.csv"), self.tracker.traj.path_xy,
                   delimiter=",", header="x,y", comments="")
        self.get_logger().info(f"logging to {path}")

    # ------------------------------------------------------------------ services
    def srv_start(self, req, res):
        if self.odom_pose is None:
            res.success, res.message = False, "no odometry yet"
            return res
        self.finished = False
        self.build()
        self.active = True
        self.last_t = None
        res.success, res.message = True, "tracking started"
        return res

    def srv_stop(self, req, res):
        self.active = False
        self.publish_cmd(0.0, 0.0)
        res.success, res.message = True, "stopped"
        return res

    # ------------------------------------------------------------------ control loop
    def on_timer(self):
        if not self.ensure_publisher():
            return
        t = self.now()
        g = lambda n: self.get_parameter(n).value  # noqa: E731
        if self.odom_pose is None:
            return
        if not self.active and not self.finished and g("autostart"):
            if g("avoidance") and self.scan_stamp is None:
                return
            if self.t_start is None:
                self.t_start = t
            if t - self.t_start >= g("start_delay"):
                self.build()
                self.active = True
                self.last_t = None
        if not self.active:
            return

        # sensor watchdog
        if t - self.odom_stamp > g("odom_timeout"):
            self.publish_cmd(0.0, 0.0)
            self.get_logger().warn("odometry stale, holding", throttle_duration_sec=1.0)
            self.last_t = t
            return
        scan_ok = (not g("avoidance")) or (self.scan_stamp is not None and
                                           t - self.scan_stamp <= g("scan_timeout"))
        if not scan_ok:
            self.publish_cmd(0.0, 0.0)
            self.get_logger().warn("scan stale, holding", throttle_duration_sec=1.0)
            self.last_t = t
            return

        if self.last_t is not None and t - self.last_t < 0.5 / self.rate:
            return          # clock has not advanced (simulation clock granularity)
        dt = 1.0 / self.rate if self.last_t is None else min(t - self.last_t, 0.2)
        self.last_t = t
        pose = self.world_pose()
        v, w, log = self.tracker.step(pose, dt, self.mem.points())
        self.publish_cmd(v, w)

        log["t"] = t
        log["v_odom"], log["w_odom"] = self.odom_twist
        if self.log_writer is None:
            self.log_writer = csv.DictWriter(self.log_file, fieldnames=list(log.keys()))
            self.log_writer.writeheader()
        self.log_writer.writerow({k: (f"{x:.5f}" if isinstance(x, float) else x)
                                  for k, x in log.items()})

        stamp = self.get_clock().now().to_msg()
        self.ref_pose_pub.publish(self.make_pose(log["xr"], log["yr"], log["thr"], stamp))
        if int(t * 2) != int((t - dt) * 2):
            self.actual_path.header.stamp = stamp
            self.actual_path.poses.append(self.make_pose(pose[0], pose[1], pose[2], stamp))
            self.act_path_pub.publish(self.actual_path)

        if self.tracker.done:
            self.finish()

    def finish(self):
        self.active = False
        self.finished = True
        for _ in range(3):
            self.publish_cmd(0.0, 0.0)
        if self.log_file:
            self.log_file.close()
            self.log_file = None
        self.get_logger().info(f"trajectory complete; log written to {self.log_path}")
        if self.get_parameter("exit_on_done").value:
            raise SystemExit(0)

    def destroy_node(self):
        try:
            self.publish_cmd(0.0, 0.0)
        except Exception:  # noqa: BLE001
            pass
        if self.log_file:
            self.log_file.close()
            self.log_file = None
        try:
            super().destroy_node()
        except Exception:  # noqa: BLE001  (context already gone; nothing left to clean up)
            pass


def main(args=None):
    # Handle Ctrl-C ourselves: rclpy's default handler shuts the context down first,
    # after which the final zero command in destroy_node() can no longer be published.
    try:
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    except (ImportError, TypeError):
        rclpy.init(args=args)
    # SIGINT may arrive ignored (background start, some launchers); SIGTERM comes from kill
    # and launch escalation. Both must stop the robot through the cleanup path below.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    node = SMCTrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            for _ in range(3):              # a few copies in case one is dropped on Wi-Fi
                node.publish_cmd(0.0, 0.0)
                time.sleep(0.02)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
