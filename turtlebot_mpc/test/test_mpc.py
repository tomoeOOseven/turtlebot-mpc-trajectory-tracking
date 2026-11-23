"""Unit and closed-loop tests for the MPC controller (pytest, no ROS needed)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "simulation"))

from turtlebot_mpc.mpc import DenseADMM, MPCController, MPCParams  # noqa: E402
from turtlebot_mpc.robot import body_to_wheels, limits_for, saturate, unicycle_step  # noqa: E402
from turtlebot_mpc.tracker import Tracker, TrackerParams  # noqa: E402
from turtlebot_mpc.trajectory import build_trajectory  # noqa: E402

BURGER = limits_for("burger")
TB4 = limits_for("turtlebot4")


# ---------------------------------------------------------------- QP solver
def test_admm_unconstrained_matches_closed_form():
    rng = np.random.default_rng(0)
    M = rng.normal(size=(6, 6))
    P = M @ M.T + 6 * np.eye(6)
    q = rng.normal(size=6)
    A = np.eye(6)
    z, _, _ = DenseADMM(max_iter=500, tol=1e-8).solve(P, q, A, -1e6 * np.ones(6), 1e6 * np.ones(6))
    assert np.allclose(z, -np.linalg.solve(P, q), atol=1e-5)


def test_admm_box_constraints_match_projection_for_diagonal_qp():
    # diagonal P: the constrained optimum is the clipped unconstrained one
    P = np.diag([2.0, 1.0, 4.0])
    q = np.array([-4.0, 3.0, -1.0])           # unconstrained optimum (2, -3, 0.25)
    lo, hi = np.array([-1.0, -1.0, -1.0]), np.array([1.0, 1.0, 1.0])
    z, _, _ = DenseADMM(max_iter=1000, tol=1e-9).solve(P, q, np.eye(3), lo, hi)
    assert np.allclose(z, [1.0, -1.0, 0.25], atol=1e-4)


def test_admm_general_inequality():
    # min (x-2)^2 + (y-2)^2  s.t.  x + y <= 1  ->  (0.5, 0.5)
    P = 2 * np.eye(2)
    q = np.array([-4.0, -4.0])
    A = np.array([[1.0, 1.0]])
    z, _, _ = DenseADMM(max_iter=2000, tol=1e-9).solve(P, q, A, np.array([-1e6]), np.array([1.0]))
    assert np.allclose(z, [0.5, 0.5], atol=1e-4)


# ---------------------------------------------------------------- controller
def _preview(n, h, v=0.15, w=0.0, x0=0.0, y0=0.0, th0=0.0):
    pose = (x0, y0, th0)
    out = {k: np.empty(n) for k in ("x", "y", "th", "v", "w")}
    for i in range(n):
        out["x"][i], out["y"][i], out["th"][i] = pose
        out["v"][i], out["w"][i] = v, w
        pose = unicycle_step(pose, v, w, h)
    return out


def _ref(pv):
    return {"x": pv["x"][0], "y": pv["y"][0], "th": pv["th"][0], "v": pv["v"][0],
            "w": pv["w"][0], "preview": pv}


def test_on_reference_returns_feedforward():
    p = MPCParams()
    ctrl = MPCController(p, BURGER)
    ctrl.applied(0.12, 0.4)                      # steady state: last command = reference
    # the reference preview starts where the command in flight takes the robot
    x1 = unicycle_step((0.0, 0.0, 0.0), 0.12, 0.4, 0.05)
    pv = _preview(p.horizon + 1, p.dt, v=0.12, w=0.4, x0=x1[0], y0=x1[1], th0=x1[2])
    v, w, _ = ctrl.compute((0.0, 0.0, 0.0), _ref(pv))
    assert v == pytest.approx(0.12, abs=2e-3)
    assert w == pytest.approx(0.4, abs=2e-2)


def test_lateral_error_steers_back_toward_path():
    p = MPCParams()
    ctrl = MPCController(p, BURGER)
    ctrl.applied(0.15, 0.0)
    pv = _preview(p.horizon + 1, p.dt)
    _, w_left, _ = ctrl.compute((0.0, 0.10, 0.0), _ref(pv))     # robot left of the path
    ctrl = MPCController(p, BURGER)
    ctrl.applied(0.15, 0.0)
    _, w_right, _ = ctrl.compute((0.0, -0.10, 0.0), _ref(pv))   # robot right of the path
    assert w_left < -0.05 and w_right > 0.05


@pytest.mark.parametrize("lim", [BURGER, TB4], ids=["burger", "turtlebot4"])
def test_constraints_hold_for_large_errors(lim):
    p = MPCParams()
    rng = np.random.default_rng(1)
    for _ in range(30):
        ctrl = MPCController(p, lim)
        # the previous command is always one the shaper let through, i.e. feasible
        u_prev = saturate(rng.uniform(0, lim.max_linear), rng.uniform(-1, 1), lim)[:2]
        ctrl.applied(*u_prev)
        pv = _preview(p.horizon + 1, p.dt, v=0.6 * lim.max_linear, w=rng.uniform(-1, 1))
        pose = (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), rng.uniform(-2, 2))
        v, w, _ = ctrl.compute(pose, _ref(pv))
        vl, vr = body_to_wheels(v, w, lim)
        tol = 2e-3
        assert max(abs(vl), abs(vr)) <= lim.max_wheel_speed + tol
        assert abs(w) <= lim.max_angular + tol
        assert abs(v - u_prev[0]) <= lim.max_linear_accel * 0.05 + tol
        assert abs(w - u_prev[1]) <= lim.max_angular_accel * 0.05 + tol


def test_v_min_forbids_reversing():
    p = MPCParams(v_min=0.0)
    ctrl = MPCController(p, TB4)
    ctrl.applied(0.0, 0.0)
    pv = _preview(p.horizon + 1, p.dt, v=0.05)
    v, _, _ = ctrl.compute((0.4, 0.0, 0.0), _ref(pv))   # robot far ahead of the reference
    assert v >= -1e-3


def test_delay_prediction_uses_commands_in_flight():
    p = MPCParams(delay_steps=4)
    ctrl = MPCController(p, BURGER)
    for _ in range(6):
        ctrl.applied(0.1, 0.0)
    assert len(ctrl.pending) == 4                 # sent at k, acting from k + 4
    ctrl.reset()                                  # a re-plan keeps the commands in flight
    assert len(ctrl.pending) == 4


def test_tracker_preview_follows_offset_path():
    tr = build_trajectory("circle", (0.0, 0.0, 0.0), BURGER,
                          {"radius": 1.0, "cy": 1.0, "start_angle": -math.pi / 2}, connector=False)
    ctrl = MPCController(MPCParams(), BURGER)
    trk = Tracker(tr, BURGER, ctrl, TrackerParams(avoidance=False))
    trk.tau, trk.sigma = 5.0, 1.0
    pv = trk.preview(0.05, 0.1)                   # 0.1 m to the left = toward the centre
    assert len(pv["x"]) == ctrl.preview_n
    r = np.hypot(pv["x"] - 0.0, pv["y"] - 1.0)
    assert np.allclose(r, 0.9, atol=1e-3)
    assert np.all(np.diff(np.unwrap(pv["th"])) > 0)    # counter-clockwise
    assert np.allclose(pv["v"][1:-1], pv["v"][1] , atol=0.02)


# ---------------------------------------------------------------- closed loop
def _closed_loop(ctrl, lim, pose, seconds=25.0, delay=1):
    tr = build_trajectory("circle", (0.0, 0.0, 0.0), lim,
                          {"radius": 1.0, "cy": 1.0, "start_angle": -math.pi / 2}, connector=False)
    trk = Tracker(tr, lim, ctrl, TrackerParams(avoidance=False))
    dt = 0.05
    queue = [(0.0, 0.0)] * delay
    errs = []
    for _ in range(int(seconds / dt)):
        v, w, log = trk.step(pose, dt)
        queue.append((v, w))
        va, wa = queue.pop(0)
        for _ in range(5):
            pose = unicycle_step(pose, va, wa, dt / 5)
        errs.append(log["e_pos"])
    return np.array(errs)


def test_closed_loop_converges_from_offset():
    errs = _closed_loop(MPCController(MPCParams(), BURGER), BURGER, (0.0, -0.3, 0.6))
    assert errs[0] > 0.25
    assert errs[-100:].max() < 0.01


def test_delay_model_improves_tracking_under_latency():
    pose = (0.0, -0.1, 0.2)
    e_model = _closed_loop(MPCController(MPCParams(delay_steps=6), TB4), TB4, pose, delay=6)
    e_naive = _closed_loop(MPCController(MPCParams(delay_steps=1), TB4), TB4, pose, delay=6)
    assert e_model[-200:].max() < 0.02
    assert e_naive[-200:].max() > 2 * e_model[-200:].max()


def test_solver_iterations_stay_bounded_in_closed_loop():
    tr = build_trajectory("figure8", (0.0, 0.0, 0.0), TB4,
                          {"size": 0.8, "rotation": -0.785398, "cruise_speed": 0.12})
    ctrl = MPCController(MPCParams(delay_steps=4, v_min=0.0), TB4)
    trk = Tracker(tr, TB4, ctrl, TrackerParams(avoidance=False))
    pose, dt, its = (0.0, 0.0, 0.0), 0.05, []
    while not trk.done and len(its) < 2000:
        v, w, log = trk.step(pose, dt)
        pose = unicycle_step(pose, v, w, dt)
        if log["phase"] == 1:
            its.append(ctrl.last["iter"])
    assert trk.done
    assert np.median(its) <= 30 and max(its) <= ctrl.p.max_iter


# ---------------------------------------------------------------- supervisor fixes
def test_align_turn_completes_against_yaw_bias():
    """A proportional in-place turn stalls at w_bias / k_turn; the minimum rate must not."""
    tr = build_trajectory("goal", (0.0, 0.0, 0.0), BURGER, {"goal_x": -1.5, "goal_y": 0.0,
                                                           "goal_yaw": math.pi})
    trk = Tracker(tr, BURGER, MPCController(MPCParams(), BURGER), TrackerParams(avoidance=False))
    pose, dt = (0.0, 0.0, 0.0), 0.05
    for i in range(int(20 / dt)):
        v, w, log = trk.step(pose, dt)
        pose = unicycle_step(pose, v, w - 0.15, dt)        # constant yaw bias against the turn
        if log["phase"] != 0:
            break
    assert log["phase"] != 0, "still turning in place after 20 s"


def test_blocked_reference_triggers_replan():
    """A precise controller waiting behind a blocked path must eventually re-plan."""
    tr = build_trajectory("goal", (0.0, 0.0, 0.0), BURGER, {"goal_x": 3.0, "goal_y": 0.0,
                                                           "goal_yaw": 0.0})
    trk = Tracker(tr, BURGER, MPCController(MPCParams(), BURGER), TrackerParams())
    ys = np.linspace(-1.5, 1.5, 120)
    wall = np.column_stack((np.full_like(ys, 0.9), ys))  # wall across the path
    pose, dt = (0.0, 0.0, 0.0), 0.05
    for _ in range(int(25 / dt)):
        v, w, log = trk.step(pose, dt, wall)
        pose = unicycle_step(pose, v, w, dt)
    assert trk.replans >= 1
    assert pose[0] < 0.9 - BURGER.radius                 # and it never drove through the wall


def test_disturbance_observer_learns_yaw_bias_and_removes_offset():
    tr = build_trajectory("circle", (0.0, 0.0, 0.0), BURGER,
                          {"radius": 1.0, "cy": 1.0, "start_angle": -math.pi / 2}, connector=False)

    def run(gain):
        ctrl = MPCController(MPCParams(dist_gain=gain), BURGER)
        trk = Tracker(tr, BURGER, ctrl, TrackerParams(avoidance=False))
        pose, dt, queue, errs = (0.0, 0.0, 0.0), 0.05, [(0.0, 0.0)], []
        for _ in range(int(30 / dt)):
            v, w, log = trk.step(pose, dt)
            queue.append((v, w))
            va, wa = queue.pop(0)
            pose = unicycle_step(pose, va, wa + 0.2, dt)      # constant yaw-rate bias
            errs.append(log["e_pos"])
        return ctrl, np.array(errs)

    ctrl, e_obs = run(0.04)
    _, e_none = run(0.0)
    assert ctrl.d_hat[1] == pytest.approx(0.2, abs=0.03)
    assert e_obs[-200:].max() < 0.005
    assert e_none[-200:].max() > 3 * e_obs[-200:].max()
