"""Unit tests for the ROS-independent core: model, trajectories, sensing, avoidance (pytest)."""
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from turtlebot_mpc.avoidance import AvoidanceParams, LateralOffsetGovernor, scan_to_points  # noqa: E402
from turtlebot_mpc.mpc import MPCController, tracking_error  # noqa: E402
from turtlebot_mpc.robot import body_to_wheels, limits_for, saturate, unicycle_step  # noqa: E402
from turtlebot_mpc.tracker import Tracker, TrackerParams  # noqa: E402
from turtlebot_mpc.trajectory import build_trajectory, departure_heading  # noqa: E402

LIM = limits_for("burger")


def test_saturation_keeps_curvature_and_limits():
    v, w, scale = saturate(0.5, 3.0, LIM)
    vl, vr = body_to_wheels(v, w, LIM)
    assert scale > 1
    assert max(abs(vl), abs(vr)) <= LIM.max_wheel_speed + 1e-12
    assert math.isclose(w / v, 3.0 / 0.5)


@pytest.mark.parametrize("kind,params", [
    ("circle", {}), ("figure8", {}), ("random", {"seed": 5}),
    ("goal", {"goal_x": 1.0, "goal_y": 2.0, "goal_yaw": 2.0}),
    ("waypoints", {"points": [[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]}),
])
def test_trajectory_respects_wheel_limits(kind, params):
    tr = build_trajectory(kind, (0.3, -0.2, 0.4), LIM, params)
    t, tab = tr.time_table()
    vl, vr = body_to_wheels(tab["v"], tab["w"], LIM)
    assert np.max(np.abs(vl)) <= 0.8 * LIM.max_wheel_speed
    assert np.max(np.abs(vr)) <= 0.8 * LIM.max_wheel_speed
    assert tab["v"][0] == pytest.approx(0.0, abs=1e-6)
    assert tab["v"][-1] == pytest.approx(0.0, abs=0.05)


def test_trajectory_starts_at_robot_with_connector():
    start = (-1.0, -1.0, 2.0)
    tr = build_trajectory("circle", start, LIM, {"radius": 1.0})
    r0 = tr.sample(0.0)
    assert math.hypot(r0["x"] - start[0], r0["y"] - start[1]) < 0.02
    # the connector leaves along the robot heading, or along the bearing to the path
    # start when that lies behind the robot (the tracker then turns in place first)
    p0 = tr.path_xy[int(tr.connector_length / 0.01)]
    expected = departure_heading(start, p0)
    assert abs(math.atan2(math.sin(r0["th"] - expected), math.cos(r0["th"] - expected))) < 0.15


def test_align_phase_turns_in_place_first():
    start = (0.0, 0.0, math.pi)
    tr = build_trajectory("goal", start, LIM, {"goal_x": 2.0, "goal_y": 0.0, "goal_yaw": 0.0})
    trk = Tracker(tr, LIM, MPCController(limits=LIM), TrackerParams(avoidance=False))
    v, w, log = trk.step(start, 0.05)
    assert log["phase"] == 0 and v == 0.0 and abs(w) > 0.0


def test_error_frame():
    xe, ye, the = tracking_error((0.0, 0.0, math.pi / 2), {"x": 0.0, "y": 1.0, "th": math.pi / 2})
    assert xe == pytest.approx(1.0) and ye == pytest.approx(0.0, abs=1e-12)


def test_scan_to_points_geometry():
    pts = scan_to_points([1.0, np.inf, 0.0], 0.0, math.pi / 2, 0.12, 3.5, (1.0, 1.0, math.pi / 2),
                         (0.0, 0.0, 0.0))
    assert pts.shape == (1, 2)
    assert pts[0] == pytest.approx([1.0, 2.0])


def test_governor_moves_reference_off_obstacle():
    tr = build_trajectory("goal", (0.0, 0.0, 0.0), LIM, {"goal_x": 4.0, "goal_y": 0.0, "goal_yaw": 0.0})
    gov = LateralOffsetGovernor(AvoidanceParams())
    ang = np.linspace(0, 2 * math.pi, 40)
    obstacle = np.column_stack((1.5 + 0.1 * np.cos(ang), 0.05 + 0.1 * np.sin(ang)))
    for _ in range(200):
        d, _, blocked = gov.update(tr, 0.8, obstacle, 0.15, 0.05)
    assert not blocked
    # obstacle sits slightly left, so the free offset closest to zero is to the right
    assert d < -(0.30 + 0.1 - 0.05) + 0.02


def test_turtlebot4_lidar_mounting_and_self_filter():
    tb4 = limits_for("turtlebot4")
    lid = (tb4.lidar_x, tb4.lidar_y, tb4.lidar_yaw)
    # LiDAR turned +90 deg: a hit at scan angle -pi/2 lies straight ahead of the robot
    pts = scan_to_points([1.0], -math.pi / 2, 0.0, 0.1, 10.0, (0.0, 0.0, 0.0), lid)
    assert np.allclose(pts, [[tb4.lidar_x + 1.0, 0.0]], atol=1e-9)
    # a standoff 0.12 m from the base centre is removed, a real obstacle is kept
    pts = scan_to_points([0.16, 1.0], -math.pi / 2, 0.0, 0.1, 10.0, (0.0, 0.0, 0.0), lid,
                         self_radius=0.22)
    assert len(pts) == 1 and math.isclose(pts[0, 0], tb4.lidar_x + 1.0)


@pytest.mark.parametrize("kind,params", [
    ("circle", {}), ("figure8", {}), ("random", {"seed": 5}),
    ("goal", {"goal_x": 1.0, "goal_y": 2.0, "goal_yaw": 2.0}),
])
def test_trajectory_respects_turtlebot4_limits(kind, params):
    tb4 = limits_for("turtlebot4")
    tr = build_trajectory(kind, (0.3, -0.2, 0.4), tb4, params)
    t, tab = tr.time_table()
    vl, vr = body_to_wheels(tab["v"], tab["w"], tb4)
    assert np.max(np.abs(vl)) <= 0.8 * tb4.max_wheel_speed
    assert np.max(np.abs(vr)) <= 0.8 * tb4.max_wheel_speed
