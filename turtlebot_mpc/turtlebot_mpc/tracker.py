"""Tracking supervisor: reference clock, avoidance, MPC and actuator shaping.

One `Tracker.step()` is one control period.  The ROS 2 node and the
stand-alone simulator both call exactly this function, so what is evaluated in
simulation is the code that drives the robot.

Reference clock.  The desired trajectory is indexed by tau, not by wall time:
    tau' = sigma,   sigma in [0, 1]
sigma drops when the tracking error grows (so the reference waits for the robot
instead of running away under saturation) and goes to zero when the path is
blocked (no free lateral offset).  An obstacle directly in front of the robot
only caps the forward speed: the reference keeps creeping at sigma_min so that
the governor can steer it, and the robot after it, around the obstacle.  Feed-forward terms
are scaled consistently (v_r = sigma v_d, w_r = sigma w_d).
"""
import math
from dataclasses import dataclass, field

import numpy as np

from .avoidance import AvoidanceParams, LateralOffsetGovernor, front_clearance, min_distance
from .mpc import MPCController
from .robot import CommandShaper, RobotLimits, body_to_wheels, wrap_angle


@dataclass
class TrackerParams:
    e0: float = 0.12            # position error with no slow-down [m]
    e1: float = 0.35            # extra error at which sigma reaches sigma_min [m]
    sigma_min: float = 0.25
    sigma_rate: float = 1.0     # |sigma'| limit [1/s]
    stop_distance: float = 0.22 # obstacle in the forward corridor closer than this -> v <= 0 [m]
    slow_distance: float = 0.45 # start slowing down inside this corridor distance [m]
    e_replan: float = 0.40      # tracking error that triggers a re-plan [m]
    replan_ahead: float = 0.5   # re-join the path this far beyond the reference [m]
    replan_interval: float = 3.0
    blocked_replan: float = 4.0  # re-plan after the reference has been blocked this long [s]
    blocked_skip: float = 0.8   # ... re-joining the path this far beyond the blocked point [m]
    align_threshold: float = 0.5  # turn in place first if the start heading is this far off [rad]
    k_turn: float = 1.5         # rotate-toward-reference gain while the corridor is blocked
    w_turn_min: float = 0.3     # minimum in-place turn rate (a yaw bias must not stall the turn) [rad/s]
    feasibility: float = 0.75  # fraction of wheel speed the reference may use
    goal_tolerance: float = 0.05
    heading_tolerance: float = 0.15  # final heading tolerance [rad]
    k_rho: float = 0.6          # final regulation gains (point stabilisation)
    k_alpha: float = 1.8
    settle_timeout: float = 20.0
    avoidance: bool = True
    avoid: AvoidanceParams = field(default_factory=AvoidanceParams)


class Tracker:
    def __init__(self, traj, limits: RobotLimits, controller=None, params: TrackerParams = None):
        self.traj = traj
        self.lim = limits
        self.ctrl = controller or MPCController(limits=limits)
        self.p = params or TrackerParams()
        self.gov = LateralOffsetGovernor(self.p.avoid)
        self.shaper = CommandShaper(limits)
        self.tau = 0.0
        self.sigma = 1.0
        self.done = False
        self._prev_psi = None
        self._wr_extra = 0.0
        self._last_scale = 1.0
        self._since_replan = 1e9
        self._blocked_time = 0.0
        self.replans = 0
        self.aligning = None      # decided on the first step

    # ------------------------------------------------------------------
    def reference(self, dt: float, points: np.ndarray):
        """Deformed reference at the current clock value."""
        rd = self.traj.sample(self.tau)
        v_d, w_d = self.sigma * rd["v"], self.sigma * rd["w"]
        if self.p.avoidance:
            d, d_dot, blocked = self.gov.update(self.traj, rd["s"], points,
                                                v_d - self.gov.d * w_d, dt)
        else:
            d, d_dot, blocked = 0.0, 0.0, False
        nx, ny = -math.sin(rd["th"]), math.cos(rd["th"])
        u = v_d - d * w_d          # tangential speed of the offset point
        psi = math.atan2(d_dot, u) if (abs(u) > 1e-4 or abs(d_dot) > 1e-4) else 0.0
        if self._prev_psi is not None and dt > 0:
            raw = wrap_angle(psi - self._prev_psi) / dt
            self._wr_extra += min(1.0, 5.0 * dt) * (raw - self._wr_extra)
        self._prev_psi = psi
        ref = {
            "x": rd["x"] + d * nx,
            "y": rd["y"] + d * ny,
            "th": rd["th"] + psi,
            "v": math.hypot(u, d_dot),
            "w": w_d + self._wr_extra,
            "a": self.sigma * self.sigma * rd["a"],
            "xd": rd["x"], "yd": rd["y"], "s": rd["s"],
            "d": d, "blocked": blocked,
            "v_nom": rd["v"], "w_nom": rd["w"], "kappa": rd["kappa"],
        }
        if getattr(self.ctrl, "needs_preview", False):
            ref["preview"] = self.preview(dt, d)
        return ref

    def preview(self, dt: float, d: float):
        """Reference over the controller's horizon (for MPC): the offset path, with the
        lateral offset following the governor's own profile toward its current target,
        advanced by the current clock rate sigma."""
        c = self.ctrl
        n, h = c.preview_n, c.preview_dt
        lead = c.preview_offset * dt + h * np.arange(n)           # seconds from now
        t = self.tau + self.sigma * lead
        rs = [self.traj.sample(float(ti)) for ti in t]
        v_d = np.array([self.sigma * r["v"] for r in rs])
        if self.p.avoidance and (abs(self.gov.d) > 1e-4 or abs(self.gov.d_target) > 1e-4
                                 or abs(self.gov.d_dot) > 1e-4):
            dk, rk = self.gov.predict(lead, v_d, dt)
        else:
            dk, rk = np.full(n, d), np.zeros(n)
        out = {k: np.empty(n) for k in ("x", "y", "th", "v", "w")}
        for i, r in enumerate(rs):
            u = v_d[i] * (1.0 - dk[i] * r["kappa"])       # tangential speed of the offset point
            psi = math.atan2(rk[i], u) if (abs(u) > 1e-4 or abs(rk[i]) > 1e-4) else 0.0
            out["x"][i] = r["x"] - dk[i] * math.sin(r["th"])
            out["y"][i] = r["y"] + dk[i] * math.cos(r["th"])
            out["th"][i] = r["th"] + psi
            out["v"][i] = math.hypot(u, rk[i])
            out["w"][i] = self.sigma * r["w"]
        # yaw rate of the offset path: path rotation plus the change of psi
        th = np.unwrap(out["th"])
        if n > 1:
            out["w"][:-1] = np.diff(th) / h
            out["w"][-1] = out["w"][-2]
        return out

    def _applied(self, v: float, w: float):
        if hasattr(self.ctrl, "applied"):
            self.ctrl.applied(v, w)

    # ------------------------------------------------------------------
    def step(self, pose, dt: float, points: np.ndarray = None):
        if points is None:
            points = np.zeros((0, 2))
        p = self.p
        r0 = self.traj.sample(self.tau)
        if self.aligning is None:
            self.aligning = abs(wrap_angle(r0["th"] - pose[2])) > p.align_threshold
        if self.aligning:
            # align phase: rotate in place toward the departure heading, clock stopped
            eth = wrap_angle(r0["th"] - pose[2])
            if abs(eth) < 0.08:
                self.aligning = False
                self.shaper.reset(0.0, self.shaper.w)
            else:
                w_turn = math.copysign(max(p.k_turn * abs(eth), p.w_turn_min), eth)
                v, w, _ = self.shaper(0.0, w_turn, dt)
                self._applied(v, w)
                return v, w, self._log(pose, None, None, v, w, 1.0, dt, points, phase="align")
        ref = self.reference(dt, points)
        e_pos = math.hypot(ref["x"] - pose[0], ref["y"] - pose[1])
        finished_clock = self.tau >= self.traj.duration
        self._since_replan += dt
        replanned = False
        pinned = front_clearance(points, pose, half_width=self.lim.radius + 0.03,
                                 lookahead=p.stop_distance + 0.05) < p.stop_distance + 0.05
        self._blocked_time = self._blocked_time + dt if ref["blocked"] else 0.0
        # far off the reference (pushed or stalled), or the path ahead blocked for a
        # while (a precise controller waits behind a blocked reference with a small
        # error, so the error test alone never fires): re-plan a connector from the
        # current pose back onto the remaining path, beyond the blocked stretch
        stuck = self._blocked_time > p.blocked_replan
        ahead = p.blocked_skip if stuck else p.replan_ahead
        if (not finished_clock and (e_pos > p.e_replan or stuck)
                and self._since_replan > p.replan_interval
                and not pinned and ref["s"] + ahead < self.traj.length - 0.2):
            self.traj = self.traj.rejoin(pose, ref["s"] + ahead)
            self._blocked_time = 0.0
            self.tau, self.sigma = 0.0, 0.0
            self.gov.reset()
            self.ctrl.reset()
            self._prev_psi, self._wr_extra = None, 0.0
            self._since_replan = 0.0
            self.replans += 1
            replanned = True
            ref = self.reference(dt, points)
            e_pos = math.hypot(ref["x"] - pose[0], ref["y"] - pose[1])

        v_raw, w_raw, info = self.ctrl.compute(pose, ref, dt)
        v_cmd = v_raw

        phase = "track"
        if finished_clock and not self.done:
            # The reference has stopped (v_r = 0), so the tracking law can no longer
            # remove a lateral error.  Regulate to the final pose instead: drive to
            # the point (forwards or backwards), then turn to the final heading.
            phase = "regulate"
            dx, dy = ref["x"] - pose[0], ref["y"] - pose[1]
            if e_pos > p.goal_tolerance:
                alpha = wrap_angle(math.atan2(dy, dx) - pose[2])
                steer = alpha if abs(alpha) <= math.pi / 2 else wrap_angle(alpha + math.pi)
                v_cmd = p.k_rho * e_pos * math.cos(alpha)
                w_raw = p.k_alpha * steer
            else:
                eth = wrap_angle(ref["th"] - pose[2])
                v_cmd, w_raw = 0.0, p.k_alpha * eth
                if abs(eth) < p.heading_tolerance:
                    self.done = True
            if self.tau >= self.traj.duration + p.settle_timeout:
                self.done = True

        # forward safety corridor, applied last and independent of the governor
        clear = front_clearance(points, pose, half_width=self.lim.radius + 0.03,
                                lookahead=p.slow_distance + 0.5)
        emergency = clear < p.stop_distance
        cap = math.inf
        if clear < p.slow_distance:
            frac = max(0.0, (clear - p.stop_distance) / (p.slow_distance - p.stop_distance))
            cap = frac * self.lim.max_linear
            if v_cmd > 0.0:
                v_cmd = min(v_cmd, cap)
        if ref["blocked"] and (emergency or cap < 0.03 or abs(v_cmd) < 0.02):
            # path closed and the robot (almost) stopped: hold still until a re-plan.
            # Turning on the spot here only rocks the robot (the command latency makes the
            # in-place turn oscillate), and with unequal wheel slip the rocking walks it
            # into the obstacle it is stopped in front of.
            v_cmd, w_raw = 0.0, 0.0
        elif emergency or cap < 0.03:
            # (almost) stopped by the corridor: turn toward the obstacle-free reference
            bearing = wrap_angle(math.atan2(ref["y"] - pose[1], ref["x"] - pose[0]) - pose[2])
            if abs(bearing) > 0.35:
                w_raw = p.k_turn * bearing
        if self.done:
            v_cmd, w_raw = 0.0, 0.0

        v, w, scale = self.shaper(v_cmd, w_raw, dt)
        self._last_scale = scale
        self._applied(v, w)

        # reference clock
        target = 1.0 - max(0.0, e_pos - p.e0) / p.e1
        target = max(p.sigma_min, min(1.0, target))
        # the offset reference moves faster than the nominal one on the outside of a
        # curve; slow the clock so that it stays within the wheel-speed limits
        need = (math.hypot(ref["v_nom"] * (1.0 - ref["d"] * ref["kappa"]),
                           self.p.avoid.max_slope * ref["v_nom"] * (abs(ref["d"]) > 0.01))
                + 0.5 * self.lim.wheel_separation * abs(ref["w_nom"]))
        if need > 1e-6:
            target = min(target, p.feasibility * self.lim.max_wheel_speed / need)
        if ref["blocked"]:
            target = 0.0
        ds = p.sigma_rate * dt
        self.sigma = min(max(target, self.sigma - ds), self.sigma + ds)
        if not finished_clock:
            self.tau += self.sigma * dt
        else:
            self.tau += dt

        return v, w, self._log(pose, ref, info, v, w, scale, dt, points, phase=phase,
                               v_raw=v_raw, w_raw=w_raw, clear=clear, emergency=emergency,
                               e_pos=e_pos, replanned=replanned)

    def _log(self, pose, ref, info, v, w, scale, dt, points, phase="track", v_raw=0.0,
             w_raw=0.0, clear=math.inf, emergency=False, e_pos=None, replanned=False):
        """One log row; identical keys in every phase (the ROS node writes CSV)."""
        nan = float("nan")
        if ref is None:
            r0 = self.traj.sample(self.tau)
            ref = {"x": r0["x"], "y": r0["y"], "th": r0["th"], "v": 0.0, "w": 0.0,
                   "xd": r0["x"], "yd": r0["y"], "d": 0.0, "blocked": False}
        if info is None:
            info = {"xe": nan, "ye": nan, "the": nan}
        if e_pos is None:
            e_pos = math.hypot(ref["x"] - pose[0], ref["y"] - pose[1])
        vl, vr = body_to_wheels(v, w, self.lim)
        return {
            "tau": self.tau, "sigma": self.sigma,
            "x": pose[0], "y": pose[1], "th": pose[2],
            "xr": ref["x"], "yr": ref["y"], "thr": ref["th"], "vr": ref["v"], "wr": ref["w"],
            "xd": ref["xd"], "yd": ref["yd"], "d": ref["d"], "blocked": int(ref["blocked"]),
            "xe": info["xe"], "ye": info["ye"], "the": info["the"],
            "qp_iter": info.get("qp_iter", nan), "qp_ms": info.get("qp_ms", nan),
            "d_v": info.get("d_v", nan), "d_w": info.get("d_w", nan),
            "v_raw": v_raw, "w_raw": w_raw, "v": v, "w": w, "vl": vl, "vr_wheel": vr,
            "sat": scale, "front": clear if math.isfinite(clear) else -1.0,
            "emergency": int(emergency),
            "clearance": min_distance(points, pose[:2]),
            "e_pos": e_pos, "done": int(self.done),
            "phase": {"align": 0, "track": 1, "regulate": 2}[phase],
            "regulating": int(phase == "regulate"),
            "replanned": int(replanned), "replans": self.replans,
        }
