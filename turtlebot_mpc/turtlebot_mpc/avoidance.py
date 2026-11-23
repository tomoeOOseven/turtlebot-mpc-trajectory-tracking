"""LiDAR processing and reactive obstacle avoidance by reference deformation.

The MPC controller is never modified.  Instead the reference that it
tracks is shifted sideways, along the path normal n(s), by a scalar offset d:

    p_r(t) = p_d(tau) + d(t) n(tau)

d is chosen from the LiDAR points near the path ahead: each point at lateral
coordinate l blocks the interval (l - r_safe, l + r_safe) of offsets, and the
target d* is the free offset closest to zero (with hysteresis on the side).
d follows d* through a second-order profile whose slope |d'| and acceleration
|d''| are bounded in proportion to the tangential reference speed u and u^2.
Hence the offset curve never turns more steeply than atan(max_slope) relative to
the path and its extra curvature stays below max_curvature: the deformed
reference remains a smooth, feasible unicycle trajectory, and d freezes when the
reference stops.  If no free offset
exists the path is blocked and the reference clock stops.
"""
import math
from collections import deque
from dataclasses import dataclass

import numpy as np


# --------------------------------------------------------------------------
# sensor processing
# --------------------------------------------------------------------------
def scan_to_points(ranges, angle_min, angle_increment, range_min, range_max,
                   robot_pose, lidar_xy_yaw=(-0.032, 0.0, 0.0), max_use_range=None,
                   self_radius=0.0):
    """LaserScan ranges -> obstacle points in the world frame (N x 2).

    Points closer than `self_radius` to the base centre are the robot's own body
    (standoffs, cables) and are dropped.
    """
    r = np.asarray(ranges, dtype=float)
    ang = angle_min + angle_increment * np.arange(len(r))
    hi = range_max if max_use_range is None else min(range_max, max_use_range)
    ok = np.isfinite(r) & (r > max(range_min, 1e-3)) & (r < hi)
    r, ang = r[ok], ang[ok]
    lx, ly, lyaw = lidar_xy_yaw
    # sensor frame -> base frame
    bx = lx + r * np.cos(ang + lyaw)
    by = ly + r * np.sin(ang + lyaw)
    if self_radius > 0.0:
        keep = bx * bx + by * by > self_radius * self_radius
        bx, by = bx[keep], by[keep]
    x, y, th = robot_pose
    c, s = math.cos(th), math.sin(th)
    return np.column_stack((x + c * bx - s * by, y + s * bx + c * by))


def voxel_downsample(points: np.ndarray, cell: float = 0.04) -> np.ndarray:
    if len(points) == 0:
        return points
    keys = np.floor(points / cell).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)]


class ObstacleMemory:
    """World-frame points from the last few scans (covers the LiDAR dead zone)."""

    def __init__(self, horizon: float = 4.0, cell: float = 0.04):
        self.horizon = horizon
        self.cell = cell
        self.buf = deque()

    def add(self, points: np.ndarray, stamp: float):
        self.buf.append((stamp, voxel_downsample(points, self.cell)))
        while self.buf and stamp - self.buf[0][0] > self.horizon:
            self.buf.popleft()

    def points(self) -> np.ndarray:
        if not self.buf:
            return np.zeros((0, 2))
        return voxel_downsample(np.vstack([p for _, p in self.buf]), self.cell)


def front_clearance(points: np.ndarray, pose, half_width: float, lookahead: float = 1.0):
    """Distance from the robot centre to the nearest point in its forward corridor."""
    if len(points) == 0:
        return math.inf
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    dx, dy = points[:, 0] - x, points[:, 1] - y
    fx = c * dx + s * dy
    fy = -s * dx + c * dy
    m = (fx > 0.0) & (fx < lookahead) & (np.abs(fy) < half_width)
    return float(fx[m].min()) if np.any(m) else math.inf


def min_distance(points: np.ndarray, xy) -> float:
    if len(points) == 0:
        return math.inf
    return float(np.min(np.hypot(points[:, 0] - xy[0], points[:, 1] - xy[1])))


# --------------------------------------------------------------------------
# lateral-offset reference governor
# --------------------------------------------------------------------------
@dataclass
class AvoidanceParams:
    r_safe: float = 0.30          # required clearance of the reference from any point [m]
    r_hard: float = 0.16          # never move the offset across a point closer than this [m]
    d_max: float = 0.9            # largest lateral offset [m]
    lookahead: float = 1.5        # path length checked ahead of the reference [m]
    lookbehind: float = 0.35      # and behind it [m]
    gain: float = 2.0             # approach gain of d toward d* [1/s]
    max_slope: float = 0.5        # |d'| <= max_slope * u (about 27 deg) [-]
    max_curvature: float = 3.0    # |d''| <= max_curvature * u^2 [1/m]
    funnel: float = 0.3           # interval shrink per metre ahead (< max_slope) [-]
    switch_penalty: float = 0.4   # cost of passing on the other side [m]
    inner_curvature: float = 0.7  # keep d * kappa below this on the inner side


class LateralOffsetGovernor:
    def __init__(self, params: AvoidanceParams = None):
        self.p = params or AvoidanceParams()
        self.d = 0.0
        self.d_dot = 0.0
        self.d_target = 0.0
        self.side = 0
        self.blocked = False

    def reset(self):
        self.d = self.d_dot = self.d_target = 0.0
        self.side = 0
        self.blocked = False

    def _point_coords(self, traj, s_now, points):
        """Path coordinates (lateral l, longitudinal t) of points near the window.

        Each point is referred to its nearest window sample; t is its offset along
        that sample's tangent (|t| <= half the sample spacing except at sharp turns)."""
        p = self.p
        empty = np.zeros((0, 3))
        s_w, xy_w, th_w = traj.window(s_now - p.lookbehind, s_now + p.lookahead)
        if len(points) == 0 or len(s_w) < 3:
            return empty
        reach = p.d_max + p.r_safe
        lo, hi = xy_w.min(axis=0) - reach, xy_w.max(axis=0) + reach
        q = points[np.all((points >= lo) & (points <= hi), axis=1)]
        if len(q) == 0:
            return empty
        diff = q[:, None, :] - xy_w[None, :, :]
        dist = np.hypot(diff[..., 0], diff[..., 1])
        k = np.argmin(dist, axis=1)
        dmin = dist[np.arange(len(q)), k]
        keep = (dmin < reach) & (k > 0) & (k < len(s_w) - 1)
        if not np.any(keep):
            return empty
        k = k[keep]
        dq = diff[keep, k]
        c, s = np.cos(th_w[k]), np.sin(th_w[k])
        ahead = np.maximum(s_w[k] - s_now, 0.0)
        return np.column_stack((-s * dq[:, 0] + c * dq[:, 1], c * dq[:, 0] + s * dq[:, 1], ahead))

    def _intervals(self, lt, r, funnel):
        """Offsets d (applied now) that are unsafe with respect to each point.

        A point at lateral l and tangential offset t from path sample k is closer
        than r to p_k + d n_k for |d - l| < sqrt(r^2 - t^2).  If the sample lies a
        distance a ahead of the reference, the offset can still change by up to
        funnel * a before the robot gets there, so the interval that constrains the
        *current* offset shrinks by that amount (a funnel that closes as the point
        approaches)."""
        if len(lt) == 0:
            return np.zeros((0, 2))
        m = np.abs(lt[:, 1]) < r
        half = np.sqrt(r * r - lt[m, 1] ** 2) - funnel * lt[m, 2]
        keep = half > 0
        l = lt[m, 0][keep]
        return np.column_stack((l - half[keep], l + half[keep]))

    @staticmethod
    def _merge(iv):
        if len(iv) == 0:
            return []
        iv = iv[np.argsort(iv[:, 0])]
        out = [list(iv[0])]
        for a, b in iv[1:]:
            if a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    @staticmethod
    def _gap(merged, d, eps=1e-3):
        g_lo = max([b for a, b in merged if b <= d], default=-np.inf) + eps
        g_hi = min([a for a, b in merged if a >= d], default=np.inf) - eps
        return g_lo, g_hi

    def _select(self, soft, hard, lo, hi, hard_lo, hard_hi):
        """Target offset.

        Homotopy rule: the offset never crosses the lateral position of an obstacle
        (the 'hard' intervals, radius = robot radius + margin), so the reference is
        never swept through an obstacle by a change of side.  While the current offset
        is clear of every 'soft' interval (radius r_safe) the target is the value
        closest to zero inside that free gap; when a new obstacle makes the current
        offset unsafe, the nearest safe exit within the same hard gap is taken."""
        p = self.p
        eps = 1e-3
        d = self.d
        sm, hm = self._merge(soft), self._merge(hard)
        if any(a < d < b for a, b in hm):
            h_lo, h_hi = -np.inf, np.inf       # already too close: any exit will do
        else:
            h_lo, h_hi = self._gap(hm, d, 0.0)
        b_lo, b_hi = max(lo, hard_lo, h_lo), min(hi, hard_hi, h_hi)
        if not sm:
            return min(max(0.0, b_lo), b_hi) if b_lo <= b_hi else d, False
        if not any(a < d < b for a, b in sm):
            g_lo, g_hi = self._gap(sm, d, eps)
            r_lo, r_hi = max(g_lo, b_lo), min(g_hi, b_hi)
            if r_lo > r_hi:          # curvature bound excludes the gap: stay in the gap
                r_lo, r_hi = max(g_lo, hard_lo), min(g_hi, hard_hi)
            if r_lo > r_hi:
                return d, True
            return min(max(0.0, r_lo), r_hi), False
        cands = np.array([c for a, b in sm for c in (a - eps, b + eps)])
        ok = (cands >= b_lo) & (cands <= b_hi)
        ok &= ~np.array([any(a < c < b for a, b in sm) for c in cands])
        if not np.any(ok):
            return d, True
        cands = cands[ok]
        cost = np.abs(cands - d) + 0.3 * np.abs(cands)
        if self.side != 0:
            cost = cost + p.switch_penalty * (np.sign(cands) != self.side)
        return float(cands[np.argmin(cost)]), False

    def update(self, traj, s_now: float, points: np.ndarray, v_ref: float, dt: float):
        p = self.p
        lt = self._point_coords(traj, s_now, points)
        # first with the full intervals (decides the side as soon as a point is seen);
        # only if that finds no free offset, retry with the funnel-shrunk intervals
        soft = self._intervals(lt, p.r_safe, 0.0)
        hard = self._intervals(lt, p.r_hard, 0.0)
        # offsets toward the centre of curvature must stay well inside the radius;
        # the bound uses the whole window so it does not jump as curvature changes
        kmin, kmax = traj.kappa_range(s_now - p.lookbehind, s_now + p.lookahead)
        lo, hi = -p.d_max, p.d_max
        if kmax > 1e-3:
            hi = min(hi, p.inner_curvature / kmax)
        if kmin < -1e-3:
            lo = max(lo, p.inner_curvature / kmin)
        # hard limit (rarely active): keep the offset point ahead of the centre
        _, _, kap = traj.at_s(s_now)
        hard_lo, hard_hi = -p.d_max, p.d_max
        if kap > 1e-3:
            hard_hi = min(hard_hi, 0.95 / kap)
        elif kap < -1e-3:
            hard_lo = max(hard_lo, 0.95 / kap)

        target, blocked = self._select(soft, hard, lo, hi, hard_lo, hard_hi)
        if blocked and p.funnel > 0:
            soft = self._intervals(lt, p.r_safe, p.funnel)
            hard = self._intervals(lt, p.r_hard, p.funnel)
            target, blocked = self._select(soft, hard, lo, hi, hard_lo, hard_hi)
        if abs(target) > 0.05:
            self.side = int(np.sign(target))
        elif len(soft) == 0 and abs(self.d) < 0.02:
            self.side = 0

        d_new, d_dot = self._profile_step(self.d, self.d_dot, target, abs(v_ref), dt)
        if d_new > hard_hi or d_new < hard_lo:
            d_new = min(hard_hi, max(hard_lo, d_new))
            d_dot = 0.0
        self.d = d_new
        self.d_dot = d_dot
        self.d_target = target
        self.blocked = blocked
        self._hard = (hard_lo, hard_hi)
        return self.d, self.d_dot, blocked

    def _profile_step(self, d, d_dot, target, u, dt):
        """One step of the offset profile: slope <= max_slope u, acceleration
        <= max_curvature u^2, and a velocity that can still stop at the target."""
        p = self.p
        rate = p.max_slope * u + 1e-3
        acc = p.max_curvature * u * u + 1e-3
        err = target - d
        v_des = math.copysign(min(rate, math.sqrt(2.0 * acc * abs(err)), p.gain * abs(err)), err)
        dv = max(-acc * dt, min(acc * dt, v_des - d_dot))
        d_dot = max(-rate, min(rate, d_dot + dv))
        return d + d_dot * dt, d_dot

    def predict(self, times, speeds, dt):
        """Offset and its rate at future times (s after now), assuming the current
        target holds: the same profile the governor will follow, for the MPC preview."""
        lo, hi = getattr(self, "_hard", (-self.p.d_max, self.p.d_max))
        d, d_dot, t = self.d, self.d_dot, 0.0
        out_d, out_r = np.empty(len(times)), np.empty(len(times))
        for i, (ti, ui) in enumerate(zip(times, speeds)):
            while t < ti - 1e-9:
                step = min(dt, ti - t)
                d, d_dot = self._profile_step(d, d_dot, self.d_target, abs(ui), step)
                if d > hi or d < lo:
                    d, d_dot = min(hi, max(lo, d)), 0.0
                t += step
            out_d[i], out_r[i] = d, d_dot
        return out_d, out_r
