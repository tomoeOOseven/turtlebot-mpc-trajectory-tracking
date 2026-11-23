"""Reference trajectories for the tracking controller.

Every trajectory is built in two steps:

1. a geometric path, a dense planar curve (circle, figure eight, random spline,
   start-to-goal curve, user waypoints), optionally preceded by a connector
   curve from the robot's actual start pose;
2. a time law along that path that respects the wheel-speed limits:
   v(s) <= margin * v_wheel / (1 + L/2 |kappa(s)|), together with the body
   limits and a tangential acceleration limit (forward/backward pass).

The result is a time table (x, y, theta, v, omega, a, s) that can be sampled at
any time and a path table indexed by arc length (used by obstacle avoidance).
"""
import math
import numpy as np

from .robot import RobotLimits, wrap_angle

DS = 0.01          # arc-length spacing of the path table [m]
DT_TABLE = 0.01    # time spacing of the time table [s]


# --------------------------------------------------------------------------
# geometric helpers
# --------------------------------------------------------------------------
def resample_by_arclength(xy: np.ndarray, ds: float = DS) -> np.ndarray:
    xy = np.asarray(xy, dtype=float)
    seg = np.hypot(*np.diff(xy, axis=0).T)
    keep = np.concatenate(([True], seg > 1e-9))
    xy = xy[keep]
    seg = np.hypot(*np.diff(xy, axis=0).T)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    n = max(2, int(math.ceil(s[-1] / ds)) + 1)
    sq = np.linspace(0.0, s[-1], n)
    return np.column_stack((np.interp(sq, s, xy[:, 0]), np.interp(sq, s, xy[:, 1])))


def _smooth(a: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(a) < k:
        return a
    pad = k // 2
    ap = np.pad(a, pad, mode="edge")
    return np.convolve(ap, np.ones(k) / k, mode="valid")


def hermite(p0, th0, p1, th1, n=400, tangent_scale=1.0, min_tangent=0.3):
    """Cubic Hermite curve leaving p0 along th0 and arriving at p1 along th1."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    d = float(np.linalg.norm(p1 - p0))
    m = max(min_tangent, tangent_scale * d)
    m0 = m * np.array([math.cos(th0), math.sin(th0)])
    m1 = m * np.array([math.cos(th1), math.sin(th1)])
    u = np.linspace(0.0, 1.0, n)[:, None]
    h00 = 2 * u**3 - 3 * u**2 + 1
    h10 = u**3 - 2 * u**2 + u
    h01 = -2 * u**3 + 3 * u**2
    h11 = u**3 - u**2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def catmull_rom(points, n_per_segment=200, alpha=0.5):
    """Centripetal Catmull-Rom spline through the given points."""
    p = np.asarray(points, float)
    if len(p) < 2:
        raise ValueError("need at least two points")
    ext = np.vstack((2 * p[0] - p[1], p, 2 * p[-1] - p[-2]))
    out = []
    for i in range(1, len(ext) - 2):
        P0, P1, P2, P3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]

        def tj(ti, a, b):
            return ti + max(np.linalg.norm(b - a), 1e-6) ** alpha

        t0 = 0.0
        t1 = tj(t0, P0, P1)
        t2 = tj(t1, P1, P2)
        t3 = tj(t2, P2, P3)
        t = np.linspace(t1, t2, n_per_segment, endpoint=False)[:, None]
        A1 = (t1 - t) / (t1 - t0) * P0 + (t - t0) / (t1 - t0) * P1
        A2 = (t2 - t) / (t2 - t1) * P1 + (t - t1) / (t2 - t1) * P2
        A3 = (t3 - t) / (t3 - t2) * P2 + (t - t2) / (t3 - t2) * P3
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
        B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    out.append(p[-1][None, :])
    return np.vstack(out)


# --------------------------------------------------------------------------
# geometric paths
# --------------------------------------------------------------------------
def circle_path(center=(0.0, 0.0), radius=1.0, laps=1.0, ccw=True, start_angle=-math.pi / 2):
    u = np.linspace(0.0, 2 * math.pi * laps, int(4000 * laps) + 1)
    sgn = 1.0 if ccw else -1.0
    a = start_angle + sgn * u
    return np.column_stack((center[0] + radius * np.cos(a), center[1] + radius * np.sin(a)))


def figure_eight_path(center=(0.0, 0.0), size=1.5, laps=1.0, rotation=0.0):
    """Lemniscate of Gerono: x = A sin u, y = A sin u cos u, starting at the crossing."""
    u = np.linspace(0.0, 2 * math.pi * laps, int(6000 * laps) + 1)
    x = size * np.sin(u)
    y = size * np.sin(u) * np.cos(u)
    c, s = math.cos(rotation), math.sin(rotation)
    return np.column_stack((center[0] + c * x - s * y, center[1] + s * x + c * y))


def random_waypoints(start_pose, n=6, seed=0, bounds=(-2.0, 2.0, -2.0, 2.0),
                     step=(0.7, 1.1), max_turn=math.radians(70)):
    """Random walk with bounded turning, kept inside an axis-aligned box."""
    rng = np.random.default_rng(seed)
    x, y, th = start_pose
    pts = [(x, y)]
    # a short first segment along the start heading keeps the start smooth
    x, y = x + 0.3 * math.cos(th), y + 0.3 * math.sin(th)
    pts.append((x, y))
    xmin, xmax, ymin, ymax = bounds
    for _ in range(n):
        for _attempt in range(50):
            dth = rng.uniform(-max_turn, max_turn)
            L = rng.uniform(*step)
            nth = th + dth
            nx, ny = x + L * math.cos(nth), y + L * math.sin(nth)
            if xmin <= nx <= xmax and ymin <= ny <= ymax:
                break
        else:  # no admissible step: turn toward the box centre by at most max_turn
            to_c = math.atan2(0.5 * (ymin + ymax) - y, 0.5 * (xmin + xmax) - x)
            nth = th + max(-max_turn, min(max_turn, wrap_angle(to_c - th)))
            L = step[0]
            nx, ny = x + L * math.cos(nth), y + L * math.sin(nth)
        pts.append((nx, ny))
        x, y, th = nx, ny, nth
    return np.array(pts)


def random_path(start_pose, n=6, seed=0, bounds=(-2.0, 2.0, -2.0, 2.0)):
    return catmull_rom(random_waypoints(start_pose, n=n, seed=seed, bounds=bounds))


def departure_heading(start_pose, target_xy):
    """Heading with which a curve should leave start_pose toward target_xy.

    Leaving along the robot's heading when the target is behind it produces a
    tight hairpin; in that case the curve leaves along the bearing to the target
    and the tracker first turns the robot in place (align phase)."""
    bearing = math.atan2(target_xy[1] - start_pose[1], target_xy[0] - start_pose[0])
    return start_pose[2] if abs(wrap_angle(bearing - start_pose[2])) <= math.pi / 2 else bearing


def goal_path(start_pose, goal_pose):
    th0 = departure_heading(start_pose, goal_pose[:2])
    return hermite(start_pose[:2], th0, goal_pose[:2], goal_pose[2],
                   tangent_scale=1.0, min_tangent=0.4)


def waypoint_path(points):
    return catmull_rom(points)


def _path_start_heading(xy):
    xy = resample_by_arclength(xy, DS)
    k = min(5, len(xy) - 1)
    d = xy[k] - xy[0]
    return math.atan2(d[1], d[0])


def with_connector(start_pose, xy, min_dist=0.05, min_angle=0.3):
    """Prepend a smooth curve from the robot's pose to the start of the path."""
    xy = np.asarray(xy, float)
    p0 = np.array(start_pose[:2], float)
    th_s = _path_start_heading(xy)
    dist = float(np.linalg.norm(xy[0] - p0))
    if dist < min_dist and abs(wrap_angle(th_s - start_pose[2])) < min_angle:
        return xy, 0.0
    th0 = departure_heading(start_pose, xy[0]) if dist > 0.3 else start_pose[2]
    con = hermite(p0, th0, xy[0], th_s, tangent_scale=0.8, min_tangent=0.3)
    con_len = float(np.sum(np.hypot(*np.diff(con, axis=0).T)))
    return np.vstack((con[:-1], xy)), con_len


# --------------------------------------------------------------------------
# time-parameterised trajectory
# --------------------------------------------------------------------------
class Trajectory:
    """Path plus time law; sample(t) returns the reference state at time t."""

    def __init__(self, xy, limits: RobotLimits, cruise_speed=0.15, margin=0.75,
                 accel=0.25, v_start=0.0, v_end=0.0, name="trajectory", connector_length=0.0):
        self.name = name
        self.limits = limits
        self.cruise_speed, self.margin, self.accel = cruise_speed, margin, accel
        self.connector_length = connector_length
        p = resample_by_arclength(xy, DS)
        d = np.gradient(p, axis=0)
        th = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        th = _smooth(th, 5)
        kappa = _smooth(np.gradient(th) / DS, 9)
        n = len(p)
        s = np.arange(n) * DS
        self.path_s, self.path_xy, self.path_th, self.path_kappa = s, p, th, kappa
        self.length = float(s[-1])

        # speed limit along the path from wheel and body limits
        half = 0.5 * limits.wheel_separation
        ak = np.abs(kappa)
        vmax = np.minimum(cruise_speed, margin * limits.max_wheel_speed / (1.0 + half * ak))
        with np.errstate(divide="ignore"):
            vmax = np.minimum(vmax, np.where(ak > 1e-6, margin * limits.max_angular / ak, np.inf))
        vmax = np.maximum(vmax, 0.02)
        v = vmax.copy()
        v[0] = min(v[0], v_start)
        for i in range(n - 1):
            v[i + 1] = min(v[i + 1], math.sqrt(v[i] ** 2 + 2 * accel * DS))
        v[-1] = min(v[-1], v_end)
        for i in range(n - 2, -1, -1):
            v[i] = min(v[i], math.sqrt(v[i + 1] ** 2 + 2 * accel * DS))
        self.path_v = v
        vm = 0.5 * (v[1:] + v[:-1])
        dt = DS / np.maximum(vm, 1e-4)
        t = np.concatenate(([0.0], np.cumsum(dt)))
        self.path_t = t
        self.duration = float(t[-1])

        tg = np.arange(0.0, self.duration + DT_TABLE, DT_TABLE)
        sg = np.interp(tg, t, s)
        vg = np.interp(tg, t, v)
        kg = np.interp(sg, s, kappa)
        self.tab = {
            "x": np.interp(sg, s, p[:, 0]),
            "y": np.interp(sg, s, p[:, 1]),
            "th": np.interp(sg, s, th),
            "v": vg,
            "w": kg * vg,
            "a": np.gradient(vg, DT_TABLE),
            "kappa": kg,
            "s": sg,
        }
        self._n = len(tg)

    # ------------------------------------------------------------------
    def sample(self, t: float) -> dict:
        """Reference state at time t (held at the final pose after the end)."""
        if t >= self.duration:
            i, f = self._n - 1, 0.0
            out = {k: float(a[i]) for k, a in self.tab.items()}
            out["v"] = out["w"] = out["a"] = 0.0
            return out
        u = max(t, 0.0) / DT_TABLE
        i = min(int(u), self._n - 2)
        f = u - i
        return {k: float(a[i] + f * (a[i + 1] - a[i])) for k, a in self.tab.items()}

    def at_s(self, s: float):
        """Path point, heading and curvature at arc length s."""
        s = min(max(s, 0.0), self.length)
        u = s / DS
        i = min(int(u), len(self.path_s) - 2)
        f = u - i
        xy = self.path_xy[i] + f * (self.path_xy[i + 1] - self.path_xy[i])
        th = self.path_th[i] + f * (self.path_th[i + 1] - self.path_th[i])
        k = self.path_kappa[i] + f * (self.path_kappa[i + 1] - self.path_kappa[i])
        return xy, th, k

    def window(self, s0: float, s1: float, step: float = 0.02):
        """Path samples between arc lengths s0 and s1 (clipped to the path)."""
        s0 = max(0.0, s0)
        s1 = min(self.length, s1)
        if s1 <= s0:
            s1 = min(self.length, s0 + step)
        i0 = int(s0 / DS)
        i1 = min(len(self.path_s) - 1, int(math.ceil(s1 / DS)))
        stride = max(1, int(round(step / DS)))
        idx = np.arange(i0, i1 + 1, stride)
        return self.path_s[idx], self.path_xy[idx], self.path_th[idx]

    def rejoin(self, pose, s_join: float):
        """New trajectory: connector from pose onto this path at arc length s_join,
        followed by the rest of the path (used to recover from large errors)."""
        i = min(int(s_join / DS), len(self.path_s) - 2)
        rest = self.path_xy[i:]
        con = hermite(pose[:2], departure_heading(pose, rest[0]), rest[0], float(self.path_th[i]),
                      tangent_scale=0.8, min_tangent=0.25)
        xy = np.vstack((con[:-1], rest))
        return Trajectory(xy, self.limits, cruise_speed=self.cruise_speed, margin=self.margin,
                          accel=self.accel, name=self.name)

    def kappa_range(self, s0: float, s1: float):
        """(min, max) path curvature between arc lengths s0 and s1."""
        i0 = int(max(0.0, s0) / DS)
        i1 = max(i0 + 1, min(len(self.path_s), int(math.ceil(min(self.length, s1) / DS)) + 1))
        k = self.path_kappa[i0:i1]
        return float(k.min()), float(k.max())

    def time_table(self):
        t = np.arange(self._n) * DT_TABLE
        return t, self.tab


# --------------------------------------------------------------------------
def build_trajectory(kind: str, start_pose, limits: RobotLimits, params: dict = None,
                     connector: bool = True) -> Trajectory:
    """Factory used by the ROS node and the simulator.

    kind: circle | figure8 | random | goal | waypoints
    params: shape parameters (see README for the full list)
    """
    p = dict(params or {})
    cruise = float(p.get("cruise_speed", 0.15))
    if kind == "circle":
        xy = circle_path(center=(p.get("cx", 0.0), p.get("cy", 0.0)), radius=p.get("radius", 1.0),
                         laps=p.get("laps", 1.0), ccw=p.get("ccw", True),
                         start_angle=p.get("start_angle", -math.pi / 2))
    elif kind in ("figure8", "figure_eight", "eight"):
        xy = figure_eight_path(center=(p.get("cx", 0.0), p.get("cy", 0.0)), size=p.get("size", 1.5),
                               laps=p.get("laps", 1.0), rotation=p.get("rotation", 0.0))
    elif kind == "random":
        b = p.get("bounds", (-2.0, 2.0, -2.0, 2.0))
        xy = random_path(start_pose, n=int(p.get("segments", 6)), seed=int(p.get("seed", 0)),
                         bounds=tuple(b))
    elif kind == "goal":
        goal = (p.get("goal_x", 1.5), p.get("goal_y", 1.0), p.get("goal_yaw", 0.0))
        xy = goal_path(start_pose, goal)
    elif kind == "waypoints":
        pts = np.asarray(p["points"], float).reshape(-1, 2)
        xy = waypoint_path(np.vstack((np.array(start_pose[:2])[None, :], pts)))
    else:
        raise ValueError(f"unknown trajectory kind '{kind}'")

    con_len = 0.0
    if connector and kind in ("circle", "figure8", "figure_eight", "eight"):
        xy, con_len = with_connector(start_pose, xy)
    return Trajectory(xy, limits, cruise_speed=cruise, margin=float(p.get("margin", 0.75)),
                      accel=float(p.get("accel", 0.25)), name=kind, connector_length=con_len)
