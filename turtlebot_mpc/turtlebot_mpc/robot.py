"""Differential-drive (unicycle) model of the TurtleBot3 and its actuator limits.

Everything here is plain numpy so the same code runs inside the ROS 2 node,
the stand-alone simulator and the unit tests.
"""
from dataclasses import dataclass, replace
import math


@dataclass(frozen=True)
class RobotLimits:
    """Kinematic parameters and actuator limits of one TurtleBot3 model."""

    wheel_separation: float = 0.160   # [m]   distance between wheel contact points
    wheel_radius: float = 0.033       # [m]
    max_wheel_speed: float = 0.22     # [m/s] rim speed of one wheel (Dynamixel XL430 limit)
    max_linear: float = 0.22          # [m/s] body linear speed
    max_angular: float = 2.84         # [rad/s] body yaw rate
    max_linear_accel: float = 0.6     # [m/s^2] applied by the command rate limiter
    max_angular_accel: float = 4.0    # [rad/s^2]
    radius: float = 0.105             # [m] circumscribed footprint radius
    lidar_x: float = -0.032           # [m] base_scan position in base_footprint
    lidar_y: float = 0.0
    lidar_yaw: float = 0.0


PRESETS = {
    "burger": RobotLimits(),
    "waffle": RobotLimits(wheel_separation=0.287, max_wheel_speed=0.26, max_linear=0.26,
                          max_angular=1.82, radius=0.22, lidar_x=-0.064),
    "waffle_pi": RobotLimits(wheel_separation=0.287, max_wheel_speed=0.26, max_linear=0.26,
                             max_angular=1.82, radius=0.22, lidar_x=-0.064),
    # TurtleBot 4 / 4 Lite: iRobot Create 3 base (0.306 m/s top speed, 0.342 m diameter).
    # The RPLIDAR is mounted turned by +90 deg (scan angle 0 points to the robot's left);
    # verify with `ros2 run tf2_ros tf2_echo base_link rplidar_link` and override
    # lidar_x / lidar_yaw if your unit differs.
    "turtlebot4": RobotLimits(wheel_separation=0.233, wheel_radius=0.0357, max_wheel_speed=0.306,
                              max_linear=0.306, max_angular=1.9, max_linear_accel=0.5,
                              max_angular_accel=3.0, radius=0.175, lidar_x=-0.04,
                              lidar_yaw=math.pi / 2),
}
PRESETS["turtlebot4_lite"] = PRESETS["turtlebot4"]


def limits_for(model: str, **overrides) -> RobotLimits:
    base = PRESETS.get(model.lower(), PRESETS["burger"])
    return replace(base, **overrides) if overrides else base


def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def body_to_wheels(v: float, w: float, lim: RobotLimits):
    half = 0.5 * lim.wheel_separation
    return v - half * w, v + half * w


def wheels_to_body(vl: float, vr: float, lim: RobotLimits):
    return 0.5 * (vl + vr), (vr - vl) / lim.wheel_separation


def saturate(v: float, w: float, lim: RobotLimits):
    """Scale (v, w) uniformly so that every wheel and body limit holds.

    Uniform scaling keeps the commanded curvature w / v, so the robot slows
    down along the same arc instead of being pushed off it.
    Returns (v, w, scale) with scale >= 1 meaning the command was reduced.
    """
    vl, vr = body_to_wheels(v, w, lim)
    scale = max(1.0,
                abs(vl) / lim.max_wheel_speed,
                abs(vr) / lim.max_wheel_speed,
                abs(v) / lim.max_linear,
                abs(w) / lim.max_angular)
    return v / scale, w / scale, scale


class CommandShaper:
    """Wheel-speed saturation followed by an acceleration (slew-rate) limit."""

    def __init__(self, lim: RobotLimits):
        self.lim = lim
        self.v = 0.0
        self.w = 0.0

    def reset(self, v: float = 0.0, w: float = 0.0):
        self.v, self.w = v, w

    def __call__(self, v: float, w: float, dt: float):
        lim = self.lim
        v, w, scale = saturate(v, w, lim)
        dv = lim.max_linear_accel * dt
        dw = lim.max_angular_accel * dt
        v = min(max(v, self.v - dv), self.v + dv)
        w = min(max(w, self.w - dw), self.w + dw)
        v, w, _ = saturate(v, w, lim)
        self.v, self.w = v, w
        return v, w, scale


def unicycle_step(pose, v: float, w: float, dt: float):
    """Exact integration of the unicycle over dt for constant (v, w)."""
    x, y, th = pose
    if abs(w) < 1e-9:
        return (x + v * dt * math.cos(th), y + v * dt * math.sin(th), th)
    th2 = th + w * dt
    r = v / w
    return (x + r * (math.sin(th2) - math.sin(th)),
            y - r * (math.cos(th2) - math.cos(th)),
            th2)
