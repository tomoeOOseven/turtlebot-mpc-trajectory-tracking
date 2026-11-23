"""Simulation evaluation of the MPC trajectory tracker.

    python simulation/run_experiments.py            # all experiments
    python simulation/run_experiments.py --quick    # fewer seeds / trials

Figures -> docs/figures/*.pdf, numbers -> results/sim/metrics.json

Experiments
  1. initial error   offset start on the figure eight: convergence, inputs vs limits
  2. disturbances    wheel slip, velocity/yaw bias, combined; with and without the
                     offset-free disturbance observer
  3. command delay   1..6 control periods of latency (TurtleBot 4 limits; the Create 3
                     measured about 4), with and without the delay model
  4. constraints     aggressive reference: actuator limits hold in the raw MPC output
  5. horizon         prediction horizon N vs tracking error and solve time
  6. obstacles       the three arena scenarios (MPC + lateral-offset governor)
  7. Monte Carlo     random start/goal/trajectory, random obstacles and disturbances
  8. computation     QP solve time and iterations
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
sys.path.insert(0, os.path.join(HERE, "..", "turtlebot_mpc"))
from simulator import Disturbance, World, arena, metrics, simulate  # noqa: E402
from scenarios import ARENA_HALF, OBSTACLES, SCENARIOS  # noqa: E402
from turtlebot_mpc.mpc import MPCController, MPCParams  # noqa: E402
from turtlebot_mpc.robot import body_to_wheels, limits_for  # noqa: E402
from turtlebot_mpc.avoidance import AvoidanceParams  # noqa: E402
from turtlebot_mpc.tracker import TrackerParams as _TrackerParams  # noqa: E402
from turtlebot_mpc.trajectory import build_trajectory  # noqa: E402

FIG = os.path.join(HERE, "..", "docs", "figures")
RES = os.path.join(HERE, "..", "results", "sim")
LIM = TB4 = limits_for("turtlebot4")   # the robot of the experiments (TurtleBot 4 Lite)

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

PLANT = {"delay": 4, "w_gain": 1.12}   # Create 3 as measured on the robot


def plant(**kw):
    """Disturbance model on top of the nominal TurtleBot 4 plant."""
    return Disturbance(**{**PLANT, **kw})


def TrackerParams(**kw):
    """Supervisor settings of config/turtlebot4.yaml (larger footprint, safety distances)."""
    kw.setdefault("stop_distance", 0.30)
    kw.setdefault("slow_distance", 0.55)
    kw.setdefault("avoid", AvoidanceParams(r_safe=0.38))
    return _TrackerParams(**kw)


def sim(*a, **kw):
    kw.setdefault("limits", LIM)
    return simulate(*a, **kw)


DIST = {
    "none": plant(),
    "slip": plant(slip_left=0.20),
    "bias": plant(v_bias=0.02, w_bias=0.25),
    "combined": plant(slip_left=0.15, slip_right=0.05, v_bias=0.02, w_bias=0.2,
                            w_amp=0.3, w_freq=0.3),
}
TRACKER_KEYS = ("e_replan", "align_threshold")


def mpc(lim=LIM, **kw):
    kw.setdefault("delay_steps", 4)
    kw.setdefault("v_min", 0.0)
    return MPCController(MPCParams(**kw), lim)


def world_for(name):
    return World(circles=list(OBSTACLES), segments=arena(*ARENA_HALF)) if name == "arena" else World()


def make_traj(kind, params, start, lim=LIM):
    p = {k: v for k, v in params.items() if k not in TRACKER_KEYS}
    con = p.pop("connector", True)
    return build_trajectory(kind, start, lim, p, connector=con)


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


def settle_time(d, tol):
    m = d["phase"] == 1
    d = {k: v[m] for k, v in d.items()}
    e = np.hypot(d["xr"] - d["x_true"], d["yr"] - d["y_true"])
    above = np.where(e > tol)[0]
    return float(d["t"][above[-1]]) if len(above) else 0.0


def limit_stats(d, lim):
    """Raw MPC output against the actuator limits, over the tracking phase."""
    m = d["phase"] == 1
    vl, vr = body_to_wheels(d["v_raw"][m], d["w_raw"][m], lim)
    wheel = np.maximum(np.abs(vl), np.abs(vr))
    return {"raw_violation": float(np.mean((wheel > lim.max_wheel_speed + 1e-4)
                                           | (np.abs(d["w_raw"][m]) > lim.max_angular + 1e-4))),
            "wheel_at_limit": float(np.mean(wheel > 0.98 * lim.max_wheel_speed)),
            "max_wheel": float(wheel.max()), "shaper_scaled": float(np.mean(d["sat"][m] > 1 + 1e-6))}


# --------------------------------------------------------------------------
def exp_initial_error(out):
    kind, params, start, _ = SCENARIOS["fig8_offset"]
    tr = make_traj(kind, params, start)
    d, info = sim(tr, start, mpc(), tracker_params(params), dist=DIST["none"])
    out["initial_error"] = {**metrics(d, 10.0), "t_settle_5cm": settle_time(d, 0.05),
                            "t_settle_1cm": settle_time(d, 0.01), **limit_stats(d, LIM)}

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    ax.plot(tr.path_xy[:, 0], tr.path_xy[:, 1], "--", color=INK2, lw=0.9, label="desired")
    ax.plot(d["x_true"], d["y_true"], color=C1, label="robot (MPC)")
    ax.plot(*start[:2], "o", color=INK, ms=4)
    ax.annotate("start", start[:2], xytext=(4, -9), textcoords="offset points", color=INK2, fontsize=7)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper left", ncol=2, bbox_to_anchor=(0, 1.15))
    ax = axs[1]
    m = d["phase"] == 1
    ax.plot(d["t"][m], np.hypot(d["xr"] - d["x_true"], d["yr"] - d["y_true"])[m], color=C1)
    ax.axhline(0.01, color=INK2, lw=0.8, ls=":")
    ax.text(d["t"][m][-1], 0.012, "1 cm", color=INK2, fontsize=7, ha="right")
    ax.set_yscale("log")
    ax.set_ylim(5e-4, 2)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    save(fig, "initial_error")

    fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.1))
    axs[0].plot(d["t"], d["vl"], color=C1, label="left wheel")
    axs[0].plot(d["t"], d["vr_wheel"], color=C2, ls="--", label="right wheel")
    for s in (-1, 1):
        axs[0].axhline(s * LIM.max_wheel_speed, color=INK2, lw=0.8, ls=":")
    axs[0].text(0.5, LIM.max_wheel_speed + 0.01, "wheel limit", color=INK2, fontsize=7)
    axs[0].set_ylim(-0.26, 0.28)
    axs[0].set_xlim(0, 15)
    axs[0].set_xlabel("time [s]")
    axs[0].set_ylabel("wheel rim speed [m/s]")
    axs[0].legend(loc="lower right")
    axs[1].plot(d["t"][m], d["w_raw"][m], color=C1, lw=1.0)
    for s in (-1, 1):
        axs[1].axhline(s * LIM.max_angular, color=INK2, lw=0.8, ls=":")
    axs[1].set_xlim(0, 15)
    axs[1].set_xlabel("time [s]")
    axs[1].set_ylabel(r"$\omega$ from the MPC [rad/s]")
    save(fig, "inputs")


# --------------------------------------------------------------------------
def exp_disturbances(out, seeds):
    tr = make_traj("figure8", {"size": 1.5}, (0.0, 0.0, math.pi / 4))
    variants = {"MPC": lambda: mpc(), "MPC without observer": lambda: mpc(dist_gain=0.0)}
    table = {}
    for dn, dist in DIST.items():
        table[dn] = {}
        for vn, mk in variants.items():
            ms = [metrics(sim(tr, (0.0, 0.0, math.pi / 4), mk(), TrackerParams(), dist=dist,
                                   seed=sd)[0], 5.0) for sd in range(seeds)]
            table[dn][vn] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
    out["disturbances"] = table
    plot_disturbances(tr, variants)


def plot_disturbances(tr, variants):
    fig, axs = plt.subplots(1, 3, figsize=(7.1, 2.2))
    for vn, c, ls in (("MPC without observer", C2, "--"), ("MPC", C1, "-")):
        d, _ = sim(tr, (0.0, 0.0, math.pi / 4), variants[vn](), TrackerParams(),
                        dist=DIST["bias"], seed=1)
        m = d["phase"] == 1
        axs[0].plot(d["t"][m], 100 * d["ye"][m], color=c, ls=ls, lw=1.0, label=vn)
        axs[1].plot(d["t"][m], np.degrees(d["the"][m]), color=c, ls=ls, lw=1.0, label=vn)
        if vn == "MPC":
            axs[2].plot(d["t"][m], d["d_w"][m], color=C1, lw=1.2)
            axs[2].axhline(DIST["bias"].w_bias, color=INK2, ls=":", lw=0.8)
            axs[2].text(62, DIST["bias"].w_bias - 0.02, "true yaw bias", color=INK2, fontsize=7,
                        ha="right", va="top")
    axs[0].set_ylabel(r"lateral error $y_e$ [cm]")
    axs[1].set_ylabel(r"heading error $\theta_e$ [deg]")
    axs[2].set_ylabel(r"estimate $\hat d_\omega$ [rad/s]")
    for ax in axs:
        ax.set_xlabel("time [s]")
    axs[0].legend(loc="lower left", ncol=2, bbox_to_anchor=(0, 1.0))
    fig.subplots_adjust(wspace=0.55)
    save(fig, "disturbances")


# --------------------------------------------------------------------------
def exp_delay(out, seeds):
    """TurtleBot 4 figure eight (hardware run settings) under growing command latency."""
    tr = build_trajectory("figure8", (0, 0, 0), TB4,
                          {"size": 0.8, "rotation": -0.785398, "cruise_speed": 0.12})
    variants = {"MPC without delay model": lambda dl: mpc(TB4, delay_steps=1),
                "MPC": lambda dl: mpc(TB4, delay_steps=dl)}
    delays = [1, 2, 3, 4, 5, 6]
    table = {n: {} for n in variants}
    for n, mk in variants.items():
        for dl in delays:
            ms = [metrics(sim(tr, (0, 0, 0), mk(dl), TrackerParams(avoidance=False),
                                   dist=plant(delay=dl), limits=TB4,
                                   seed=sd)[0], 0.0) for sd in range(seeds)]
            table[n][dl] = {"rms_pos": float(np.mean([m["rms_pos"] for m in ms])),
                            "max_pos": float(np.mean([m["max_pos"] for m in ms]))}
    out["delay"] = table
    fig, ax = plt.subplots(figsize=(3.45, 2.2))
    for n, c, ls in (("MPC without delay model", C2, "--"), ("MPC", C1, "-")):
        ax.plot([0.05 * dl for dl in delays], [100 * table[n][dl]["rms_pos"] for dl in delays],
                "o", ms=3, color=c, ls=ls, label=n)
    ax.axvline(0.20, color=INK2, lw=0.8, ls=":")
    ax.text(0.205, 0.25, "Create 3", color=INK2, fontsize=7, rotation=90, va="bottom")
    ax.set_yscale("log")
    ax.set_xlabel("command latency [s]")
    ax.set_ylabel("RMS position error [cm]")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
    save(fig, "delay")


# --------------------------------------------------------------------------
def exp_constraints(out):
    """Reference at 90 % of the wheel limit from an offset start: limits must hold."""
    tr = build_trajectory("figure8", (0.0, 0.0, math.pi / 4), LIM,
                          {"size": 1.5, "margin": 0.9, "cruise_speed": 0.28})
    d, info = sim(tr, (-0.3, 0.2, math.pi / 4 + 0.5), mpc(), TrackerParams(),
                       dist=DIST["slip"], seed=0)
    out["constraints"] = {**metrics(d, 5.0), **limit_stats(d, LIM), "done": info["done"]}


# --------------------------------------------------------------------------
def exp_horizon(out):
    kind, params, start, _ = SCENARIOS["fig8_offset"]
    tr = make_traj(kind, params, start)
    res = {}
    for n in (5, 10, 15, 20, 30):
        d, _ = sim(tr, start, mpc(horizon=n), tracker_params(params), dist=DIST["combined"],
                        seed=1)
        m = d["phase"] == 1
        res[n] = {**metrics(d, 10.0), "t_settle_5cm": settle_time(d, 0.05),
                  "ms_median": float(np.median(d["qp_ms"][m])),
                  "iter_median": float(np.median(d["qp_iter"][m]))}
    out["horizon"] = res
    plot_horizon(res)


def plot_horizon(res):
    """Tracking error and solve time against the horizon: two panels, one scale each."""
    ns = sorted(res, key=int)
    hs = [int(n) * 0.1 for n in ns]
    fig, axs = plt.subplots(1, 2, figsize=(7.0, 1.9))
    axs[0].plot(hs, [100 * res[n]["rms_pos"] for n in ns], "o-", ms=4, color=C1)
    axs[0].set_ylabel("RMS position error [cm]")
    axs[0].set_ylim(0, None)
    axs[1].plot(hs, [res[n]["ms_median"] for n in ns], "o-", ms=4, color=C1)
    axs[1].set_ylabel("median QP solve time [ms]")
    axs[1].set_ylim(0, None)
    for ax in axs:
        ax.set_xlabel("prediction horizon [s]")
    save(fig, "horizon")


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
        d, info = sim(tr, start, mpc(), TrackerParams(), world=w, dist=DIST["slip"], seed=0)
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
    kind, params, start, wname = SCENARIOS["fig8_obstacles"]
    tr = make_traj(kind, params, start)
    d, info = sim(tr, start, mpc(), TrackerParams(avoidance=False), world=world_for(wname),
                       dist=DIST["slip"], seed=0)
    res["fig8_obstacles_noavoid"] = {"collided": info["collided"], "done": info["done"],
                                     "min_clearance": info["min_clearance"]}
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
        if any(np.hypot(c[0] - x, c[1] - y) < r + rr + 0.95 for x, y, rr in circles):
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
        dist = plant(slip_left=rng.uniform(0, 0.15), slip_right=rng.uniform(0, 0.15),
                           w_bias=rng.uniform(-0.15, 0.15), v_bias=rng.uniform(-0.01, 0.01))
        d, info = sim(tr, start, mpc(), TrackerParams(), world=w, dist=dist, seed=i,
                           t_max=tr.duration * 2.5 + 30)
        fin = float(np.hypot(d["x_true"][-1] - tr.path_xy[-1, 0], d["y_true"][-1] - tr.path_xy[-1, 1]))
        rows.append({"kind": kind, "collided": info["collided"], "done": info["done"],
                     "min_clearance": info["min_clearance"], "final_error": fin,
                     "time_ratio": info["t_end"] / tr.duration,
                     "path_blocked": bool(np.any(d["blocked"] > 0)),
                     "replans": int(d["replans"][-1]), "rms_pos": metrics(d)["rms_pos"]})
    for r in rows:   # success = reached the end of the trajectory, without collision
        r["success"] = bool(r["done"] and not r["collided"] and r["final_error"] < 0.10)
    ok = [r for r in rows if r["success"]]
    out["monte_carlo"] = {
        "trials": len(rows), "success": len(ok),
        "collisions": sum(r["collided"] for r in rows),
        "not_finished": sum(not r["success"] and not r["collided"] for r in rows),
        "with_blocked_episode": sum(r["path_blocked"] for r in rows),
        "with_replan": sum(r["replans"] > 0 for r in rows),
        "min_clearance_min": float(min(r["min_clearance"] for r in rows)),
        "min_clearance_median": float(np.median([r["min_clearance"] for r in rows])),
        "final_error_median": float(np.median([r["final_error"] for r in ok])) if ok else None,
        "final_error_p95": float(np.percentile([r["final_error"] for r in ok], 95)) if ok else None,
        "rms_median": float(np.median([r["rms_pos"] for r in ok])) if ok else None,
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
def exp_computation(out):
    res = {}
    for name, lim, delay, size in (("turtlebot4", TB4, 4, 0.8),):
        tr = build_trajectory("figure8", (0, 0, 0), lim,
                              {"size": size, "rotation": -0.785398, "cruise_speed": 0.12})
        d, _ = sim(tr, (0, 0, 0), mpc(lim, delay_steps=delay), TrackerParams(avoidance=False),
                        dist=plant(delay=delay), limits=lim)
        m = d["phase"] == 1
        ms, it = d["qp_ms"][m], d["qp_iter"][m]
        res[name] = {"ms_median": float(np.median(ms)), "ms_p99": float(np.percentile(ms, 99)),
                     "ms_max": float(ms.max()), "iter_median": float(np.median(it)),
                     "iter_max": float(it.max())}
    out["computation_laptop"] = res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    os.makedirs(RES, exist_ok=True)
    out = {}
    for name, fn in (("initial error", lambda: exp_initial_error(out)),
                     ("disturbances", lambda: exp_disturbances(out, 3 if a.quick else 10)),
                     ("delay", lambda: exp_delay(out, 2 if a.quick else 5)),
                     ("constraints", lambda: exp_constraints(out)),
                     ("horizon", lambda: exp_horizon(out)),
                     ("obstacles", lambda: exp_obstacles(out)),
                     ("monte carlo", lambda: exp_monte_carlo(out, 20 if a.quick else 100)),
                     ("computation", lambda: exp_computation(out))):
        fn()
        print(name, "done", flush=True)
    with open(os.path.join(RES, "metrics.json"), "w") as f:
        json.dump(out, f, indent=1)
    mc = dict(out["monte_carlo"])
    mc.pop("rows")
    print(json.dumps({k: v for k, v in out.items() if k != "monte_carlo"}, indent=1))
    print(json.dumps(mc, indent=1))
