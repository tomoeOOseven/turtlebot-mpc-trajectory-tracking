"""Reproduce every simulation figure and table of the report.

    python simulation/run_experiments.py            # all experiments
    python simulation/run_experiments.py --quick    # fewer Monte-Carlo trials

Figures -> docs/figures/*.pdf, numbers -> results/sim/metrics.json
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from simulator import Disturbance, World, arena, metrics, simulate  # noqa: E402
from scenarios import ARENA_HALF, OBSTACLES, SCENARIOS  # noqa: E402
from turtlebot3_smc.controllers import (KanayamaController, SMCGains,  # noqa: E402
                                        SlidingModeController)
from turtlebot3_smc.robot import limits_for  # noqa: E402
from turtlebot3_smc.tracker import TrackerParams  # noqa: E402
from turtlebot3_smc.trajectory import build_trajectory  # noqa: E402

FIG = os.path.join(HERE, "..", "docs", "figures")
RES = os.path.join(HERE, "..", "results", "sim")
LIM = limits_for("burger")

# palette (validated categorical order) and inks
C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, INK2, GRID, OBST = "#0b0b0b", "#52514e", "#e4e3df", "#9a9993"

plt.rcParams.update({
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.4, "legend.frameon": False, "pdf.fonttype": 42,
    "font.family": "DejaVu Sans", "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def world_for(name):
    return World(circles=list(OBSTACLES), segments=arena(*ARENA_HALF)) if name == "arena" else World()


TRACKER_KEYS = ("e_replan", "align_threshold")


def make_traj(kind, params, start):
    p = {k: v for k, v in params.items() if k not in TRACKER_KEYS}
    con = p.pop("connector", True)
    return build_trajectory(kind, start, LIM, p, connector=con)


def tracker_params(params, **kw):
    kw.update({k: v for k, v in params.items() if k in TRACKER_KEYS})
    return TrackerParams(**kw)


def draw_world(ax, world, trail=None):
    for cx, cy, r in world.circles:
        ax.add_patch(plt.Circle((cx, cy), r, color=OBST, zorder=1))
        if trail:
            ax.add_patch(plt.Circle((cx, cy), r + LIM.radius, fill=False, ls=":", lw=0.6,
                                    color=INK2, zorder=1))


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name + ".pdf"))
    plt.close(fig)


SMC_NO_I = SMCGains(lam1=0.0, lam2=0.0)
DIST = {
    "none": Disturbance(),
    "slip": Disturbance(slip_left=0.20),
    "bias": Disturbance(v_bias=0.02, w_bias=0.25),
    "combined": Disturbance(slip_left=0.15, slip_right=0.05, v_bias=0.02, w_bias=0.2,
                            w_amp=0.3, w_freq=0.3),
}


def controllers():
    return {"Kanayama": lambda: KanayamaController(),
            "SMC (no integral)": lambda: SlidingModeController(SMC_NO_I),
            "SMC": lambda: SlidingModeController()}


# --------------------------------------------------------------------------
def exp_initial_error(out):
    kind, params, start, wname = SCENARIOS["fig8_offset"]
    tr = make_traj(kind, params, start)
    runs = {}
    for name, mk in controllers().items():
        d, info = simulate(tr, start, mk(), tracker_params(params), dist=DIST["none"])
        runs[name] = d
    out["initial_error"] = {n: {**metrics(d, 10.0), "t_settle_5cm": settle_time(d, 0.05)}
                            for n, d in runs.items()}

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    ax.plot(tr.path_xy[:, 0], tr.path_xy[:, 1], "--", color=INK2, lw=0.9, label="desired")
    ax.plot(runs["Kanayama"]["x_true"], runs["Kanayama"]["y_true"], color=C2, label="Kanayama")
    ax.plot(runs["SMC"]["x_true"], runs["SMC"]["y_true"], color=C1, label="SMC")
    ax.plot(*start[:2], "o", color=INK, ms=4)
    ax.annotate("start", start[:2], xytext=(4, -9), textcoords="offset points", color=INK2, fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.15))
    ax = axs[1]
    for n, c, ls in (("Kanayama", C2, "-"), ("SMC (no integral)", C3, "--"), ("SMC", C1, "-")):
        d = runs[n]
        m = d["phase"] == 1
        e = np.hypot(d["xr"] - d["x_true"], d["yr"] - d["y_true"])
        ax.plot(d["t"][m], e[m], color=c, ls=ls, label=n)
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 2)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.legend(loc="upper right")
    save(fig, "initial_error")

    # sliding variables and wheel speeds for the SMC run
    d = runs["SMC"]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1))
    ax = axs[0]
    ax.plot(d["t"], d["s1"], color=C1, label=r"$s_1 = x_e$ [m]")
    ax.plot(d["t"], d["s2"], color=C2, ls="--", label=r"$s_2$ [rad]")
    ax.axhspan(-0.03, 0.03, color=C1, alpha=0.08, lw=0)
    ax.set_xlim(0, 15)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("sliding variable")
    ax.legend(loc="upper right")
    ax = axs[1]
    ax.plot(d["t"], d["vl"], color=C1, label="left wheel")
    ax.plot(d["t"], d["vr_wheel"], color=C2, ls="--", label="right wheel")
    for s in (-1, 1):
        ax.axhline(s * LIM.max_wheel_speed, color=INK2, lw=0.8, ls=":")
    ax.text(0.5, LIM.max_wheel_speed + 0.01, "wheel limit", color=INK2, fontsize=7)
    ax.set_ylim(-0.26, 0.28)
    ax.set_xlim(0, 15)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("wheel rim speed [m/s]")
    ax.legend(loc="lower right")
    save(fig, "sliding_wheels")


def settle_time(d, tol):
    m = d["phase"] == 1
    d = {k: v[m] for k, v in d.items()}
    e = np.hypot(d["xr"] - d["x_true"], d["yr"] - d["y_true"])
    above = np.where(e > tol)[0]
    return float(d["t"][above[-1]]) if len(above) else 0.0


# --------------------------------------------------------------------------
def exp_robustness(out, seeds):
    tr = make_traj("figure8", {"size": 1.5}, (0.0, 0.0, math.pi / 4))
    table = {}
    for dn, dist in DIST.items():
        table[dn] = {}
        for cn, mk in controllers().items():
            ms = []
            for sd in range(seeds):
                d, _ = simulate(tr, (0.0, 0.0, math.pi / 4), mk(), TrackerParams(), dist=dist, seed=sd)
                ms.append(metrics(d, 5.0))
            table[dn][cn] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    out["robustness"] = table

    # time history under the combined disturbance
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1))
    for cn, c, ls in (("Kanayama", C2, "-"), ("SMC (no integral)", C3, "--"), ("SMC", C1, "-")):
        d, _ = simulate(tr, (0.0, 0.0, math.pi / 4), controllers()[cn](), TrackerParams(),
                        dist=DIST["combined"], seed=1)
        m = d["phase"] == 1
        axs[0].plot(d["t"][m], 100 * d["ye"][m], color=c, ls=ls, label=cn)
        axs[1].plot(d["t"][m], np.degrees(d["the"][m]), color=c, ls=ls, label=cn)
    axs[0].set_ylabel(r"lateral error $y_e$ [cm]")
    axs[1].set_ylabel(r"heading error $\theta_e$ [deg]")
    for ax in axs:
        ax.set_xlabel("time [s]")
    axs[0].legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.0))
    save(fig, "robustness")


# --------------------------------------------------------------------------
def exp_chattering(out):
    tr = make_traj("figure8", {"size": 1.5}, (0.0, 0.0, math.pi / 4))
    res, traces = {}, {}
    for mode in ("sign", "sat", "tanh"):
        g = SMCGains(mode=mode)
        d, _ = simulate(tr, (0.0, 0.0, math.pi / 4), SlidingModeController(g), TrackerParams(),
                        dist=DIST["combined"], seed=2)
        res[mode] = metrics(d, 5.0)
        traces[mode] = d
    out["chattering"] = res
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    for mode, c, ls, lab in (("sign", C2, "-", "sign (no boundary layer)"),
                             ("sat", C1, "-", "sat (boundary layer)")):
        d = traces[mode]
        m = (d["t"] > 20) & (d["t"] < 26)
        ax.plot(d["t"][m], d["w"][m], color=c, ls=ls, lw=1.0, label=lab)
    ax.set_xlabel("time [s]")
    ax.set_ylabel(r"$\omega$ command [rad/s]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    save(fig, "chattering")


# --------------------------------------------------------------------------
def exp_obstacles(out):
    names = ["fig8_obstacles", "random_obstacles", "goal_obstacles"]
    titles = ["figure eight", "random trajectory", "start to goal"]
    res = {}
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.45))
    for ax, n, ttl in zip(axs, names, titles):
        kind, params, start, wname = SCENARIOS[n]
        tr = make_traj(kind, params, start)
        w = world_for(wname)
        d, info = simulate(tr, start, SlidingModeController(), TrackerParams(), world=w,
                           dist=DIST["slip"], seed=0)
        res[n] = {"collided": info["collided"], "min_clearance": info["min_clearance"],
                  "done": info["done"], "time": info["t_end"], "nominal_time": tr.duration,
                  "max_offset": float(np.max(np.abs(d["d"]))),
                  "final_error": float(d["e_pos"][-1])}
        draw_world(ax, w, trail=True)
        ax.plot(tr.path_xy[:, 0], tr.path_xy[:, 1], "--", color=INK2, lw=0.8, label="desired")
        ax.plot(d["x_true"], d["y_true"], color=C1, lw=1.6, label="robot")
        ax.plot(d["xr"], d["yr"], color=C2, lw=0.8, ls=(0, (3, 1.5)), label="deformed reference")
        ax.plot(*start[:2], "o", color=INK, ms=3)
        ax.set_aspect("equal")
        ax.set_title(ttl, color=INK)
        ax.set_xlim(-ARENA_HALF[0] + 0.4, ARENA_HALF[0] - 0.4)
        ax.set_ylim(-ARENA_HALF[1] + 0.4, ARENA_HALF[1] - 0.4)
        ax.set_xlabel("x [m]")
    axs[0].set_ylabel("y [m]")
    axs[0].legend(loc="lower left", ncol=3, bbox_to_anchor=(0, 1.1))

    # the same figure eight without avoidance
    kind, params, start, wname = SCENARIOS["fig8_obstacles"]
    tr = make_traj(kind, params, start)
    d, info = simulate(tr, start, SlidingModeController(), TrackerParams(avoidance=False),
                       world=world_for(wname), dist=DIST["slip"], seed=0)
    res["fig8_obstacles_noavoid"] = {"collided": info["collided"], "done": info["done"],
                                     "min_clearance": info["min_clearance"],
                                     "time": info["t_end"], "nominal_time": tr.duration}
    out["obstacles"] = res
    save(fig, "obstacles_sim")


# --------------------------------------------------------------------------
def random_world(rng, start, goal_like):
    circles = []
    n = rng.integers(3, 7)
    tries = 0
    while len(circles) < n and tries < 500:
        tries += 1
        r = rng.uniform(0.08, 0.2)
        c = rng.uniform([-2.4, -2.0], [2.4, 2.0])
        if np.hypot(*(c - start[:2])) < r + 0.6:
            continue
        if goal_like is not None and np.hypot(*(c - goal_like)) < r + 0.6:
            continue
        if any(np.hypot(c[0] - x, c[1] - y) < r + rr + 0.75 for x, y, rr in circles):
            continue
        circles.append((float(c[0]), float(c[1]), float(r)))
    return World(circles=circles, segments=arena(*ARENA_HALF))


def exp_monte_carlo(out, trials):
    rng = np.random.default_rng(2024)
    rows = []
    for i in range(trials):
        kind = "goal" if i % 2 == 0 else "random"
        start = (rng.uniform(-2.3, -1.2), rng.uniform(-1.8, 1.8), rng.uniform(-math.pi, math.pi))
        if kind == "goal":
            goal = (rng.uniform(1.2, 2.3), rng.uniform(-1.8, 1.8), rng.uniform(-math.pi, math.pi))
            params = {"goal_x": goal[0], "goal_y": goal[1], "goal_yaw": goal[2]}
            g2 = np.array(goal[:2])
        else:
            params = {"seed": int(rng.integers(1_000_000)), "segments": 6,
                      "bounds": (-2.0, 2.0, -1.6, 1.6)}
            g2 = None
        tr = make_traj(kind, params, start)
        if g2 is None:
            g2 = tr.path_xy[-1]
        w = random_world(rng, np.array(start), g2)
        dist = Disturbance(slip_left=rng.uniform(0, 0.15), slip_right=rng.uniform(0, 0.15),
                           w_bias=rng.uniform(-0.15, 0.15), v_bias=rng.uniform(-0.01, 0.01))
        d, info = simulate(tr, start, SlidingModeController(), TrackerParams(), world=w, dist=dist,
                           seed=i, t_max=tr.duration * 2.5 + 30)
        fin = float(np.hypot(d["x_true"][-1] - tr.path_xy[-1, 0], d["y_true"][-1] - tr.path_xy[-1, 1]))
        rows.append({"kind": kind, "collided": info["collided"], "done": info["done"],
                     "min_clearance": info["min_clearance"], "final_error": fin,
                     "time_ratio": info["t_end"] / tr.duration,
                     "path_blocked": bool(np.any(d["blocked"] > 0)),
                     "rms_pos": metrics(d)["rms_pos"]})
    n = len(rows)
    for r in rows:   # success = reached the end of the trajectory, without collision
        r["success"] = bool(r["done"] and not r["collided"] and r["final_error"] < 0.10)
    ok = [r for r in rows if r["success"]]
    out["monte_carlo"] = {
        "trials": n,
        "success": len(ok),
        "collisions": sum(r["collided"] for r in rows),
        "not_finished": sum(not r["success"] and not r["collided"] for r in rows),
        "stopped_blocked": sum((not r["success"]) and r["path_blocked"] for r in rows),
        "with_blocked_episode": sum(r["path_blocked"] for r in rows),
        "min_clearance_min": float(min(r["min_clearance"] for r in rows)),
        "min_clearance_median": float(np.median([r["min_clearance"] for r in rows])),
        "final_error_median": float(np.median([r["final_error"] for r in ok])) if ok else None,
        "final_error_p95": float(np.percentile([r["final_error"] for r in ok], 95)) if ok else None,
        "time_ratio_median": float(np.median([r["time_ratio"] for r in ok])) if ok else None,
        "rows": rows,
    }
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 1.9))
    axs[0].hist([r["min_clearance"] for r in rows], bins=20, color=C1, edgecolor="white", lw=0.8)
    axs[0].axvline(0, color=INK2, ls=":", lw=0.8)
    axs[0].set_xlabel("minimum body clearance to obstacles/walls [m]")
    axs[0].set_ylabel("trials")
    axs[1].hist([100 * r["final_error"] for r in ok], bins=20, color=C1, edgecolor="white", lw=0.8)
    axs[1].set_xlabel("final position error [cm]")
    axs[1].set_ylabel("trials")
    for ax in axs:
        ax.grid(axis="x", visible=False)
    save(fig, "monte_carlo")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    out = {}
    exp_initial_error(out)
    print("initial error done", flush=True)
    exp_robustness(out, seeds=3 if a.quick else 10)
    print("robustness done", flush=True)
    exp_chattering(out)
    exp_obstacles(out)
    print("obstacles done", flush=True)
    exp_monte_carlo(out, trials=20 if a.quick else 100)
    with open(os.path.join(RES, "metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    mc = dict(out["monte_carlo"])
    mc.pop("rows")
    print(json.dumps({k: v for k, v in out.items() if k != "monte_carlo"}, indent=1))
    print(json.dumps(mc, indent=1))
