#!/usr/bin/env python3
"""Figures of the TurtleBot 4 Lite runs (results/hardware) for the report and slides.

    python tools/plot_hardware.py            # -> docs/figures/hw_trajectories.pdf, hw_errors.pdf

Box outlines are the PC-case boxes as placed and confirmed by the LiDAR before each run
(robot start frame: x ahead, y left); they are not logged by the tracker.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "simulation"))
from run_experiments import C1, C2, INK, INK2, OBST, plt, save  # noqa: E402

RES = os.path.join(HERE, "..", "results", "hardware")

# (x0, x1, y0, y1) of each box, robot start frame
BOXES = {
    "tb4_mpc_obst1": [(1.42, 1.82, -0.15, 0.17)],
    "tb4_mpc_obst2": [(1.42, 1.82, -0.15, 0.17), (2.40, 2.80, 0.29, 0.61)],
    "tb4_mpc_obst3_fig8": [(0.45, 0.85, -0.73, -0.41)],
}
PANELS = [
    ("tb4_mpc_fig8_012", "figure eight, 0.12 m/s"),
    ("tb4_mpc_circle", "circle"),
    ("tb4_mpc_random7", "random trajectory"),
    ("tb4_mpc_goal2_behind", "goal behind the robot"),
    ("tb4_mpc_goal3_side", "goal to the side"),
    ("tb4_mpc_obst1", "one box (O1)"),
    ("tb4_mpc_obst2", "two boxes (O2)"),
    ("tb4_mpc_obst3_fig8", "figure eight + box (O3)"),
]
TABLE = [
    ("tb4_mpc_fig8_008", "Figure eight 0.08 m/s"),
    ("tb4_mpc_fig8_012", "Figure eight 0.12 m/s"),
    ("tb4_mpc_fig8_015", "Figure eight 0.15 m/s"),
    ("tb4_mpc_circle", "Circle"),
    ("tb4_mpc_random7", "Random (seed 7)"),
    ("tb4_mpc_random3", "Random (seed 3)"),
    ("tb4_mpc_goal1", "Goal ahead-left"),
    ("tb4_mpc_goal2_behind", "Goal behind"),
    ("tb4_mpc_goal3_side", "Goal to the side"),
    ("tb4_mpc_goal4_back", "Goal behind-left"),
    ("tb4_mpc_obst1", "One box (O1)"),
    ("tb4_mpc_obst2", "Two boxes (O2)"),
    ("tb4_mpc_obst3_fig8", "Figure eight + box (O3)"),
]


def load(name):
    with open(os.path.join(RES, name + ".csv")) as f:
        rows = list(csv.DictReader(f))
    d = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    path = np.loadtxt(os.path.join(RES, name + "_path.csv"), delimiter=",", skiprows=1)
    return d, path


def trajectories():
    fig, axs = plt.subplots(2, 4, figsize=(7.1, 3.9))
    for ax, (name, title) in zip(axs.ravel(), PANELS):
        d, path = load(name)
        for x0, x1, y0, y1 in BOXES.get(name, []):
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, color=OBST, zorder=1, lw=0))
        ax.plot(path[:, 0], path[:, 1], "--", color=INK2, lw=0.8, label="desired")
        if name in BOXES:
            ax.plot(d["xr"], d["yr"], color=C2, lw=0.8, ls=(0, (3, 1.5)), label="deformed reference")
        ax.plot(d["x"], d["y"], color=C1, lw=1.5, label="robot (odometry)")
        ax.plot(d["x"][0], d["y"][0], "o", color=INK, ms=3)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(title, color=INK)
        ax.tick_params(labelsize=6)
    for ax in axs[:, 0]:
        ax.set_ylabel("y [m]")
    for ax in axs[1, :]:
        ax.set_xlabel("x [m]")
    h, lab = axs[1, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.03), frameon=False)
    fig.tight_layout()
    save(fig, "hw_trajectories")


def errors():
    import json
    s = json.load(open(os.path.join(RES, "summary.json")))
    names = [n for n, _ in TABLE][::-1]
    labels = [lab for _, lab in TABLE][::-1]
    rms = [100 * s[n]["rms_pos"] for n in names]
    mx = [100 * s[n]["max_pos"] for n in names]
    fig, ax = plt.subplots(figsize=(3.45, 3.0))
    yy = np.arange(len(names))
    for y, a, b in zip(yy, rms, mx):
        ax.plot([a, b], [y, y], color="#e4e3df", lw=2, zorder=1, solid_capstyle="round")
    ax.plot(rms, yy, "o", color=C1, ms=5, label="RMS", zorder=2)
    ax.plot(mx, yy, "o", color=C2, ms=5, label="max", zorder=2)
    ax.set_yticks(yy)
    ax.set_yticklabels(labels)
    ax.set_xlabel("position error [cm]")
    ax.set_xlim(0, 9.5)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper right")
    save(fig, "hw_errors")


if __name__ == "__main__":
    trajectories()
    errors()
    print("written docs/figures/hw_trajectories.pdf, hw_errors.pdf")
