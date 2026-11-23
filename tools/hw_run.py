#!/usr/bin/env python3
"""One supervised hardware run of the MPC tracker on the TurtleBot 4 (robot1).

    python3 ~/mpc_ws/hw_run.py RUN_NAME trajectory:=figure8 size:=0.8 cruise_speed:=0.08 avoidance:=false

1. odometry must be live;
2. the planned path (same builder and defaults as the node, in the robot's start
   frame) must keep every LiDAR point at least CLEAR m away, over 3 scans;
3. launch, start, monitor: abort on tracking error > ABORT_E, emergency stop or
   stale data, or timeout;
4. stop the node (SIGTERM -> zero command), print the summary line.
Exit code: 0 done, 2 not clear / no odometry (robot did not move), 3 aborted.
"""
import csv
import math
import os
import signal
import subprocess
import sys
import time

sys.path.insert(0, os.path.expanduser("~/mpc_ws/install/turtlebot_mpc/lib/python3.10/site-packages"))
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import LaserScan  # noqa: E402

from turtlebot_mpc.robot import limits_for  # noqa: E402
from turtlebot_mpc.trajectory import build_trajectory  # noqa: E402

CLEAR = 0.35       # robot radius 0.175 + 0.175 margin [m]
ABORT_E = 0.15     # abort if the logged tracking error exceeds this [m]
LOG_DIR = os.path.expanduser("~/mpc_logs")

# defaults of config/mpc.yaml + hardware.yaml + turtlebot4.yaml
DEFAULTS = {"trajectory": "figure8", "cruise_speed": 0.12, "margin": 0.75, "accel": 0.25,
            "cx": 0.0, "cy": 0.0, "radius": 0.8, "size": 1.0, "rotation": -0.785398,
            "laps": 1.0, "ccw": True, "seed": 0, "segments": 6, "goal_x": 1.5, "goal_y": 0.5,
            "goal_yaw": 0.0, "bounds": (-1.2, 1.2, -1.2, 1.2), "use_connector": True}


def parse(args):
    p, extra = dict(DEFAULTS), []
    for a in args:
        k, v = a.split(":=", 1)
        extra.append(a)
        if k in p:
            if isinstance(p[k], bool):
                p[k] = v.lower() == "true"
            elif isinstance(p[k], (int, float)) and not isinstance(p[k], bool):
                p[k] = type(p[k])(float(v)) if isinstance(p[k], float) else int(float(v))
            else:
                p[k] = v
    return p, extra


def sensors(n_scans=3, timeout=15.0):
    rclpy.init(args=[])
    node = rclpy.create_node("mpc_hw_check")
    box = {"scans": [], "odom": 0}
    node.create_subscription(LaserScan, "/robot1/scan", lambda m: box["scans"].append(m),
                             qos_profile_sensor_data)
    node.create_subscription(Odometry, "/robot1/odom",
                             lambda m: box.__setitem__("odom", box["odom"] + 1), 20)
    t0 = time.time()
    while (len(box["scans"]) < n_scans or box["odom"] < 10) and time.time() - t0 < timeout:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    return box["scans"][:n_scans], box["odom"]


def scan_points(scans, lim):
    pts = []
    for m in scans:
        r = np.array(m.ranges)
        a = m.angle_min + m.angle_increment * np.arange(len(r)) + lim.lidar_yaw
        ok = np.isfinite(r) & (r > m.range_min)
        bx, by = lim.lidar_x + r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
        keep = np.hypot(bx, by) > 0.22            # self filter (standoffs)
        pts.append(np.column_stack((bx[keep], by[keep])))
    return np.vstack(pts) if pts else np.zeros((0, 2))


def path_clearance(p, lim, pts):
    params = {k: p[k] for k in ("cruise_speed", "margin", "accel", "cx", "cy", "radius", "size",
                                "rotation", "laps", "ccw", "seed", "segments", "goal_x", "goal_y",
                                "goal_yaw")}
    params["bounds"] = tuple(p["bounds"])
    tr = build_trajectory(p["trajectory"], (0.0, 0.0, 0.0), lim, params, connector=p["use_connector"])
    path = tr.path_xy
    if len(pts) == 0:
        return math.inf, path, tr.duration
    d = np.full(len(pts), np.inf)
    for i in range(0, len(path), 200):
        seg = path[i:i + 200]
        d = np.minimum(d, np.min(np.hypot(pts[:, None, 0] - seg[None, :, 0],
                                          pts[:, None, 1] - seg[None, :, 1]), axis=1))
    j = int(np.argmin(d))
    return float(d[j]), path, tr.duration, pts[j]


def tail_rows(path, n):
    try:
        with open(path) as f:
            rows = f.read().strip().splitlines()
        if len(rows) < 2:
            return []
        keys = rows[0].split(",")
        out = []
        for line in rows[1:][-n:]:
            vals = line.split(",")
            if len(vals) == len(keys):
                out.append(dict(zip(keys, vals)))
        return out
    except OSError:
        return []


def tail_row(path):
    try:
        with open(path) as f:
            rows = f.read().strip().splitlines()
        if len(rows) < 2:
            return None
        keys = rows[0].split(",")
        return dict(zip(keys, rows[-1].split(",")))
    except OSError:
        return None


def main():
    name, args = sys.argv[1], sys.argv[2:]
    p, extra = parse(args)
    lim = limits_for("turtlebot4")
    scans, n_odom = sensors()
    if n_odom < 10:
        print(f"[{name}] NOT STARTED: no odometry ({n_odom} msgs)")
        return 2
    if len(scans) < 3:
        print(f"[{name}] NOT STARTED: only {len(scans)} LiDAR scans received (LiDAR off?)")
        return 2
    pts = scan_points(scans, lim)
    # obstacle runs: EXPECT_OBST="x,y,r;..." -- the boxes placed on purpose. Each must be
    # seen (at least 10 points within r of (x, y)); those points are then left out of
    # the path-clearance check, every other point still counts.
    for spec in filter(None, os.environ.get("EXPECT_OBST", "").split(";")):
        ox, oy, orad = (float(x) for x in spec.split(","))
        near = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy) < orad
        if near.sum() < 10:
            print(f"[{name}] NOT STARTED: expected obstacle at ({ox}, {oy}) not seen")
            return 2
        print(f"[{name}] expected obstacle seen at ({pts[near, 0].mean():.2f}, "
              f"{pts[near, 1].mean():.2f}), {near.sum()} points")
        pts = pts[~near]
    if len(pts) < 50:
        print(f"[{name}] NOT STARTED: only {len(pts)} LiDAR points")
        return 2
    res = path_clearance(p, lim, pts)
    clear, path, duration = res[0], res[1], res[2]
    ext = (path[:, 0].min(), path[:, 0].max(), path[:, 1].min(), path[:, 1].max())
    print(f"[{name}] path x {ext[0]:.2f}..{ext[1]:.2f} y {ext[2]:.2f}..{ext[3]:.2f} m, "
          f"nominal {duration:.0f} s, closest LiDAR point to path {clear:.2f} m"
          + (f" at ({res[3][0]:.2f}, {res[3][1]:.2f})" if len(res) > 3 else ""))
    if clear < CLEAR:
        print(f"[{name}] NOT STARTED: path passes {clear:.2f} m from an obstacle (< {CLEAR} m)")
        return 2
    if os.environ.get("CHECK_ONLY"):
        print(f"[{name}] clear (check only, not started)")
        return 0

    log = os.path.join(LOG_DIR, name + ".csv")
    for f in (log, log[:-4] + "_path.csv"):
        if os.path.exists(f):
            os.remove(f)
    out = open(f"/tmp/{name}.launch.txt", "w")
    proc = subprocess.Popen([os.path.expanduser("~/mpc_ws/run_mpc.sh"), *extra,
                             f"run_name:={name}", "autostart:=false"],
                            stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    time.sleep(10)
    r = subprocess.run([os.path.expanduser("~/mpc_ws/mpc.sh"), "start"], capture_output=True, text=True)
    if "success=True" not in r.stdout:
        print(f"[{name}] start refused: {r.stdout.strip()[-200:]}")
        os.killpg(proc.pid, signal.SIGTERM)
        return 2
    t0, status, e_max = time.time(), "timeout", 0.0
    mismatch_since = None
    while time.time() - t0 < 2.0 * duration + 40:
        time.sleep(0.1)
        row = tail_row(log)
        try:
            e = float(row["e_pos"]) if row else None
            int(float(row["phase"])), int(float(row["emergency"])), int(float(row["done"]))
        except (KeyError, ValueError, TypeError):
            row = None                     # partially written line
        if row:
            if int(float(row["phase"])) == 1:
                e_max = max(e_max, e)
            if int(float(row["emergency"])):
                status = "emergency stop"
            if e > ABORT_E and int(float(row["phase"])) == 1:
                status = f"aborted: tracking error {e:.2f} m"
                break
            if int(float(row["done"])):
                status = "done"
                break
        txt = open(f"/tmp/{name}.launch.txt").read()
        if "trajectory complete" in txt:
            status = "done"
            break
        if "Traceback" in txt or "process has died" in txt:
            status = "node died"
            break
    if status != "done":
        subprocess.run([os.path.expanduser("~/mpc_ws/mpc.sh"), "stop"], capture_output=True)
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
    time.sleep(1)
    left = subprocess.run("pgrep -f 'lib/turtlebot_mpc/mpc_tracker|world --child-frame-id odom'",
                          shell=True, capture_output=True, text=True).stdout.split()
    for pid in left:
        try:
            os.kill(int(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
    print(f"[{name}] {status} in {time.time() - t0:.0f} s, max tracking error {100 * e_max:.1f} cm,"
          f" leftover processes killed: {len(left)}")
    return 0 if status == "done" else 3


if __name__ == "__main__":
    sys.exit(main())
