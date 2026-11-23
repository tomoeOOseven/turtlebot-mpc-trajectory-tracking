"""Stand-alone closed-loop simulator for the TurtleBot3 tracking stack.

Plant: unicycle driven through the wheels, with
  * first-order wheel-speed lag and wheel-speed saturation,
  * per-wheel slip (gain loss) and additive body-velocity disturbances,
  * a one-period command latency (as on the robot, where /cmd_vel is applied
    after the next OpenCR cycle),
Sensors:
  * pose feedback at the control rate with Gaussian noise,
  * a 360-beam LiDAR at 5 Hz (range 0.12-3.5 m, 1 cm noise) ray-cast against
    circular obstacles and wall segments, mounted at the burger's base_scan
    offset.
The controller side is the unchanged package code (Tracker).
"""
import math
from collections import deque
import os
import sys
from dataclasses import dataclass, field

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "turtlebot_mpc"))

from turtlebot_mpc.avoidance import ObstacleMemory, scan_to_points  # noqa: E402
from turtlebot_mpc.robot import RobotLimits, unicycle_step, limits_for  # noqa: E402
from turtlebot_mpc.tracker import Tracker  # noqa: E402


@dataclass
class World:
    circles: list = field(default_factory=list)    # (cx, cy, r)
    segments: list = field(default_factory=list)   # (x1, y1, x2, y2)

    def distance(self, xy):
        """Distance from a point to the nearest obstacle surface."""
        d = math.inf
        for cx, cy, r in self.circles:
            d = min(d, math.hypot(xy[0] - cx, xy[1] - cy) - r)
        for x1, y1, x2, y2 in self.segments:
            ax, ay = x2 - x1, y2 - y1
            t = ((xy[0] - x1) * ax + (xy[1] - y1) * ay) / max(ax * ax + ay * ay, 1e-12)
            t = min(1.0, max(0.0, t))
            d = min(d, math.hypot(xy[0] - x1 - t * ax, xy[1] - y1 - t * ay))
        return d

    def raycast(self, ox, oy, angles, rmax):
        """Vectorised ray casting; returns the range along each world angle."""
        dx, dy = np.cos(angles), np.sin(angles)
        r = np.full(len(angles), np.inf)
        for cx, cy, rad in self.circles:
            fx, fy = ox - cx, oy - cy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - rad * rad
            disc = b * b - c
            ok = disc >= 0
            t = -b - np.sqrt(np.where(ok, disc, 0.0))
            ok &= t > 0
            r = np.where(ok, np.minimum(r, t), r)
        for x1, y1, x2, y2 in self.segments:
            ex, ey = x2 - x1, y2 - y1
            den = dx * ey - dy * ex
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((x1 - ox) * ey - (y1 - oy) * ex) / den
                u = ((x1 - ox) * dy - (y1 - oy) * dx) / den
            ok = (np.abs(den) > 1e-12) & (t > 0) & (u >= 0) & (u <= 1)
            r = np.where(ok, np.minimum(r, t), r)
        r[r > rmax] = np.inf
        return r


def arena(half_x=3.0, half_y=2.5):
    return [(-half_x, -half_y, half_x, -half_y), (half_x, -half_y, half_x, half_y),
            (half_x, half_y, -half_x, half_y), (-half_x, half_y, -half_x, -half_y)]


@dataclass
class Disturbance:
    slip_left: float = 0.0       # fraction of left wheel speed lost
    slip_right: float = 0.0
    v_bias: float = 0.0          # additive body velocity while the wheels turn [m/s]
    w_bias: float = 0.0          # additive yaw rate while the wheels turn [rad/s]
    w_amp: float = 0.0           # sinusoidal yaw-rate disturbance amplitude
    w_freq: float = 0.5          # its frequency [Hz]
    lag: float = 0.08            # wheel-speed time constant [s]
    pose_noise: tuple = (0.003, 0.003, 0.005)
    lidar_noise: float = 0.01
    delay: int = 1               # command latency in control periods (Create 3: about 4)
    w_gain: float = 1.0          # yaw-rate gain of the base (Create 3 turned about 12 % more)


def simulate(traj, start_pose, controller, tracker_params=None, world: World = None,
             dist: Disturbance = None, limits: RobotLimits = None, rate=20.0,
             t_max=None, seed=0, avoidance=None):
    lim = limits or limits_for("burger")
    dist = dist or Disturbance()
    world = world or World()
    rng = np.random.default_rng(seed)
    trk = Tracker(traj, lim, controller, tracker_params)
    if avoidance is not None:
        trk.p.avoidance = avoidance
    mem = ObstacleMemory(horizon=4.0)

    dt = 1.0 / rate
    sub = 10
    h = dt / sub
    t_max = t_max or traj.duration * 2.5 + 20.0
    pose = tuple(start_pose)
    wl = wr = 0.0
    queue = deque([(0.0, 0.0)] * max(1, dist.delay))   # commands in flight (latency >= 1)
    rows = []
    collided = False
    min_clear = math.inf
    beams = np.linspace(0, 2 * math.pi, 360, endpoint=False)
    next_scan = 0.0
    t = 0.0
    half = 0.5 * lim.wheel_separation
    while t < t_max:
        # ---- sensors
        if t >= next_scan - 1e-9:
            lx = pose[0] + lim.lidar_x * math.cos(pose[2])
            ly = pose[1] + lim.lidar_x * math.sin(pose[2])
            r = world.raycast(lx, ly, beams + pose[2], 3.5)
            r = r + rng.normal(0, dist.lidar_noise, len(r))
            r[r < 0.12] = np.inf
            pts = scan_to_points(r, 0.0, 2 * math.pi / 360, 0.12, 3.5, pose,
                                 (lim.lidar_x, 0.0, 0.0))
            mem.add(pts, t)
            next_scan += 0.2
        meas = (pose[0] + rng.normal(0, dist.pose_noise[0]),
                pose[1] + rng.normal(0, dist.pose_noise[1]),
                pose[2] + rng.normal(0, dist.pose_noise[2]))
        # ---- controller
        v, w, log = trk.step(meas, dt, mem.points())
        log["t"] = t
        log["x_true"], log["y_true"], log["th_true"] = pose
        clear = world.distance(pose[:2]) - lim.radius
        log["true_clearance"] = clear
        min_clear = min(min_clear, clear)
        if clear < 0.0:
            collided = True
        rows.append(log)
        if trk.done:
            break
        queue.append((v, w))
        applied = queue.popleft()
        # ---- plant
        wl_cmd = applied[0] - half * applied[1]
        wr_cmd = applied[0] + half * applied[1]
        for _ in range(sub):
            a = h / max(dist.lag, 1e-6)
            wl += min(1.0, a) * (wl_cmd - wl)
            wr += min(1.0, a) * (wr_cmd - wr)
            wl = max(-lim.max_wheel_speed, min(lim.max_wheel_speed, wl))
            wr = max(-lim.max_wheel_speed, min(lim.max_wheel_speed, wr))
            gl, gr = wl * (1 - dist.slip_left), wr * (1 - dist.slip_right)
            # bias and oscillating disturbances act through the wheels: they fade out
            # when both wheels stand still (a stopped robot does not creep), full
            # strength above 2 cm/s of wheel speed
            moving = min(1.0, max(abs(wl), abs(wr)) / 0.02)
            vb = 0.5 * (gl + gr) + moving * dist.v_bias
            wb = dist.w_gain * (gr - gl) / lim.wheel_separation + moving * (
                dist.w_bias + dist.w_amp * math.sin(2 * math.pi * dist.w_freq * t))
            pose = unicycle_step(pose, vb, wb, h)
            t += h
    keys = rows[0].keys()
    data = {k: np.array([r[k] for r in rows], dtype=float) for k in keys}
    return data, {"collided": collided, "min_clearance": min_clear, "done": trk.done,
                  "t_end": t}


def metrics(data, skip_time=0.0):
    """Tracking metrics over the tracking phase only (no align / final regulation)."""
    m = (data["t"] >= skip_time) & (data["phase"] == 1)
    if m.sum() < 2:
        nan = float("nan")
        return {"rms_pos": nan, "max_pos": nan, "rms_head_deg": nan, "tv_w": nan}
    ex = data["xr"][m] - data["x_true"][m]
    ey = data["yr"][m] - data["y_true"][m]
    e = np.hypot(ex, ey)
    eth = np.arctan2(np.sin(data["thr"][m] - data["th_true"][m]),
                     np.cos(data["thr"][m] - data["th_true"][m]))
    dw = np.abs(np.diff(data["w"][m]))
    return {
        "rms_pos": float(np.sqrt(np.mean(e ** 2))),
        "max_pos": float(np.max(e)),
        "rms_head_deg": float(np.degrees(np.sqrt(np.mean(eth ** 2)))),
        "tv_w": float(np.sum(dw) / max(data["t"][m][-1] - data["t"][m][0], 1e-9)),
    }
