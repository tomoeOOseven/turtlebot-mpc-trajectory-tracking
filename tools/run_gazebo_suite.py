#!/usr/bin/env python3
"""Run the shared scenarios in headless Gazebo Classic and collect the CSV logs.

Run inside the ROS 2 environment (WSL / Ubuntu 22.04, Humble):
    bash tools/build_ws.sh
    source ~/smc_ws/install/setup.bash
    python3 tools/run_gazebo_suite.py [scenario ...]
Logs land in results/gazebo/<scenario>.csv (+ _path.csv).
"""
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(REPO, "simulation"))
from scenarios import SCENARIOS  # noqa: E402

OUT = os.path.join(REPO, "results", "gazebo")
LOG_TMP = os.path.expanduser("~/smc_logs/suite")


def yaml_for(params):
    lines = ["smc_tracker:", "  ros__parameters:"]
    for k, v in params.items():
        if k == "connector":
            k, v = "use_connector", v
        if isinstance(v, bool):
            v = "true" if v else "false"
        elif isinstance(v, (list, tuple)):
            v = "[" + ", ".join(f"{float(x)}" for x in v) + "]"
        elif isinstance(v, float):
            v = repr(v)
        lines.append(f"    {k}: {v}")
    return "\n".join(lines) + "\n"


def cleanup():
    subprocess.run("pkill -9 -f gzserver; pkill -9 -f gzclient; pkill -9 -f smc_tracker; "
                   "pkill -9 -f robot_state_publisher", shell=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)


def run(name, controller="smc", avoidance=True, suffix=""):
    kind, params, start, world = SCENARIOS[name]
    run_name = name + suffix
    os.makedirs(LOG_TMP, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        f.write(yaml_for(params))
        extra = f.name
    cmd = ["ros2", "launch", "turtlebot3_smc", "sim.launch.py",
           f"world:={world}", f"trajectory:={kind}", f"x:={start[0]}", f"y:={start[1]}",
           f"yaw:={start[2]}", f"controller:={controller}",
           f"avoidance:={'true' if avoidance else 'false'}",
           f"use_connector:={'true' if params.get('connector', True) else 'false'}",
           f"run_name:={run_name}", f"log_dir:={LOG_TMP}", f"extra_params:={extra}"]
    print(">>", " ".join(cmd), flush=True)
    cleanup()
    t0 = time.time()
    with open(os.path.join(LOG_TMP, run_name + ".launch.log"), "w") as lf:
        try:
            subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=420)
        except subprocess.TimeoutExpired:
            print("   timeout", flush=True)
    cleanup()
    for ext in (".csv", "_path.csv", ".launch.log"):
        src = os.path.join(LOG_TMP, run_name + ext)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(OUT, run_name + ext))
    print(f"   finished in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TURTLEBOT3_MODEL", "burger")
    names = sys.argv[1:] or list(SCENARIOS) + ["fig8_obstacles_noavoid", "fig8_offset_kanayama"]
    for n in names:
        if n == "fig8_obstacles_noavoid":
            run("fig8_obstacles", avoidance=False, suffix="_noavoid")
        elif n.endswith("_kanayama"):
            run(n[: -len("_kanayama")], controller="kanayama", suffix="_kanayama")
        else:
            run(n)
