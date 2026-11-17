"""Metrics and figures from tracker CSV logs (Gazebo or the physical robot).

    python tools/analyze_logs.py results/gazebo            # summary of every log in a folder
    python tools/analyze_logs.py ~/smc_logs/figure8_*.csv  # any set of logs
    python tools/analyze_logs.py results/gazebo --figures docs/figures --prefix gz_

Metrics are computed against the reference the controller was asked to track
(the deformed reference when avoidance moved it).  Note that on hardware the
logged pose is odometry, so the tracking error does not include odometry drift;
measure the final pose with a tape/marker for the absolute error.
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "simulation"))


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}


def summarize(d):
    t = d["t"] - d["t"][0]
    e = np.hypot(d["xr"] - d["x"], d["yr"] - d["y"])
    the = np.arctan2(np.sin(d["thr"] - d["th"]), np.cos(d["thr"] - d["th"]))
    after = t > 5.0
    track = after & (d["phase"] == 1) if "phase" in d else after
    clear = d["clearance"][np.isfinite(d["clearance"]) & (d["clearance"] < 1e3)]
    return {
        "duration": float(t[-1]),
        "rms_pos": float(np.sqrt(np.mean(e[track] ** 2))) if track.any() else float("nan"),
        "max_pos": float(np.max(e[track])) if track.any() else float("nan"),
        "rms_head_deg": float(np.degrees(np.sqrt(np.mean(the[track] ** 2)))) if track.any() else float("nan"),
        "final_pos_err": float(e[-1]),
        "max_offset": float(np.max(np.abs(d["d"]))),
        "min_lidar_clearance": float(clear.min()) if len(clear) else float("nan"),
        "saturated_frac": float(np.mean(d["sat"] > 1.001)),
        "max_wheel": float(max(np.max(np.abs(d["vl"])), np.max(np.abs(d["vr_wheel"])))),
        "blocked_frac": float(np.mean(d["blocked"] > 0)),
        "completed": bool(d["done"][-1] > 0),
    }


def figures(logs, outdir, prefix):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from run_experiments import C1, C2, INK, INK2, OBST, ARENA_HALF, OBSTACLES  # noqa: F401
    names = [n for n in ("fig8_offset", "fig8_obstacles", "random_obstacles", "goal_obstacles")
             if n in logs]
    if not names:
        return
    titles = {"fig8_offset": "figure eight, offset start", "fig8_obstacles": "figure eight",
              "random_obstacles": "random trajectory", "goal_obstacles": "start to goal"}
    fig, axs = plt.subplots(1, len(names), figsize=(7.1, 2.35))
    axs = np.atleast_1d(axs)
    for ax, n in zip(axs, names):
        d, path = logs[n]
        if n != "fig8_offset":
            for cx, cy, r in OBSTACLES:
                ax.add_patch(plt.Circle((cx, cy), r, color=OBST, zorder=1))
        if path is not None:
            ax.plot(path[:, 0], path[:, 1], "--", color=INK2, lw=0.8, label="desired")
        ax.plot(d["x"], d["y"], color=C1, lw=1.6, label="robot (Gazebo)")
        ax.plot(d["xr"], d["yr"], color=C2, lw=0.8, ls=(0, (3, 1.5)), label="deformed reference")
        ax.plot(d["x"][0], d["y"][0], "o", color=INK, ms=3)
        ax.set_aspect("equal")
        ax.set_title(titles[n], color=INK)
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-2.1, 2.1)
        ax.set_xlabel("x [m]")
    axs[0].set_ylabel("y [m]")
    axs[0].legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.1))
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(os.path.join(outdir, prefix + "trajectories.pdf"))
    plt.close(fig)

    if "fig8_offset" in logs:
        fig, ax = plt.subplots(figsize=(3.45, 1.9))
        for n, c, lab in (("fig8_offset", C1, "SMC"), ("fig8_offset_kanayama", C2, "Kanayama")):
            if n in logs:
                d, _ = logs[n]
                t = d["t"] - d["t"][0]
                m = d["phase"] == 1
                ax.plot(t[m], np.hypot(d["xr"] - d["x"], d["yr"] - d["y"])[m], color=c, label=lab)
        ax.set_yscale("log")
        ax.set_xlabel("time [s]")
        ax.set_ylabel("position error [m]")
        ax.legend(loc="upper right")
        fig.savefig(os.path.join(outdir, prefix + "error.pdf"))
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--figures", default=None)
    ap.add_argument("--prefix", default="gz_")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    files = []
    for p in a.inputs:
        files += sorted(glob.glob(os.path.join(p, "*.csv"))) if os.path.isdir(p) else glob.glob(p)
    files = [f for f in files if not f.endswith("_path.csv")]
    logs, summary = {}, {}
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        d = load(f)
        pf = f[:-4] + "_path.csv"
        path = np.loadtxt(pf, delimiter=",", skiprows=1) if os.path.exists(pf) else None
        logs[name] = (d, path)
        summary[name] = summarize(d)
    w = max(len(n) for n in summary) if summary else 10
    print(f"{'run':<{w}}  rms[cm] max[cm] head[deg] final[cm] offset[m] clear[m] sat%  done")
    for n, s in summary.items():
        print(f"{n:<{w}}  {100*s['rms_pos']:7.2f} {100*s['max_pos']:7.2f} {s['rms_head_deg']:9.2f} "
              f"{100*s['final_pos_err']:9.2f} {s['max_offset']:9.2f} {s['min_lidar_clearance']:8.2f} "
              f"{100*s['saturated_frac']:4.1f}  {s['completed']}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(summary, f, indent=1)
    if a.figures:
        figures(logs, a.figures, a.prefix)


if __name__ == "__main__":
    main()
