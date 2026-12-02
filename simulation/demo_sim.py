#!/usr/bin/env python3
"""Live simulation demo (backup for the robot demo): the MPC on the TurtleBot 4 model.

    python simulation/demo_sim.py                      # start to goal through the obstacle arena
    python simulation/demo_sim.py --scenario fig8      # figure eight with obstacles
    python simulation/demo_sim.py --scenario random    # random trajectory with obstacles
    python simulation/demo_sim.py --speed 2            # replay twice as fast

The run is simulated first (a few seconds: same controller, supervisor and plant model
as the experiments, with the measured 0.2 s latency of the Create 3), then replayed.
"""
import argparse
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

SCEN = {"goal": "goal_obstacles", "fig8": "fig8_obstacles", "random": "random_obstacles"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", choices=list(SCEN), default="goal")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--save", default=None, help="write the last frame to this image instead of showing")
    a = ap.parse_args()

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import run_experiments as R               # TurtleBot 4 model, styling, scenarios
    from matplotlib.animation import FuncAnimation
    plt = R.plt
    if not a.save:
        # run_experiments selects the file-only "Agg" backend (for its PDFs), which makes
        # plt.show() a silent no-op; switch back to an on-screen backend for the replay
        for backend in ("TkAgg", "QtAgg", "Qt5Agg", "MacOSX"):
            try:
                plt.switch_backend(backend)
                break
            except Exception:  # noqa: BLE001
                continue
        else:
            sys.exit("no on-screen matplotlib backend available; use --save frame.png")

    kind, params, start, wname = R.SCENARIOS[SCEN[a.scenario]]
    tr = R.make_traj(kind, params, start)
    world = R.world_for(wname)
    print("simulating ...", flush=True)
    d, info = R.sim(tr, start, R.mpc(), R.TrackerParams(), world=world, dist=R.DIST["slip"], seed=0)
    e = np.hypot(d["xr"] - d["x_true"], d["yr"] - d["y_true"])
    print(f"done: {d['t'][-1]:.0f} s, closest approach to an obstacle "
          f"{info['min_clearance']:.2f} m, collided: {info['collided']}", flush=True)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    R.draw_world(ax, world, trail=True)
    for seg in world.segments:
        ax.plot([seg[0], seg[2]], [seg[1], seg[3]], color=R.INK2, lw=1.0)
    ax.plot(tr.path_xy[:, 0], tr.path_xy[:, 1], "--", color=R.INK2, lw=0.9, label="desired")
    ref_line, = ax.plot([], [], color=R.C2, lw=1.0, ls=(0, (3, 1.5)), label="deformed reference")
    trail, = ax.plot([], [], color=R.C1, lw=1.8, label="robot")
    body = plt.Circle((0, 0), R.LIM.radius, fc=R.C1, ec="white", lw=1.0, alpha=0.9, zorder=5)
    ax.add_patch(body)
    heading, = ax.plot([], [], color="white", lw=2.0, zorder=6)
    txt = ax.text(0.01, 0.99, "", transform=ax.transAxes, va="top", fontsize=10, color=R.INK)
    ax.set_aspect("equal")
    ax.set_xlim(-R.ARENA_HALF[0] - 0.1, R.ARENA_HALF[0] + 0.1)
    ax.set_ylim(-R.ARENA_HALF[1] - 0.1, R.ARENA_HALF[1] + 0.1)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("MPC trajectory tracking, TurtleBot 4 model (simulation)")
    ax.legend(loc="lower right")

    step = 0.05 * a.speed                   # seconds of simulation per frame (20 fps)
    frames = np.searchsorted(d["t"], np.arange(0.0, d["t"][-1], step))

    def draw(k):
        x, y, th = d["x_true"][k], d["y_true"][k], d["th_true"][k]
        body.center = (x, y)
        heading.set_data([x, x + R.LIM.radius * math.cos(th)], [y, y + R.LIM.radius * math.sin(th)])
        trail.set_data(d["x_true"][:k + 1], d["y_true"][:k + 1])
        ref_line.set_data(d["xr"][:k + 1], d["yr"][:k + 1])
        txt.set_text(f"t = {d['t'][k]:5.1f} s   v = {d['v'][k]:.2f} m/s   "
                     f"tracking error = {100 * e[k]:4.1f} cm   avoidance offset = {d['d'][k]:+.2f} m")
        return body, heading, trail, ref_line, txt

    if a.save:
        draw(len(d["t"]) - 1)
        fig.savefig(a.save, dpi=90)
        print("saved", a.save)
        return
    _anim = FuncAnimation(fig, draw, frames=frames, interval=50, blit=False, repeat=False)  # noqa: F841
    plt.show()


if __name__ == "__main__":
    main()
