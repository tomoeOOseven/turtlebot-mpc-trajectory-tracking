"""Linear time-varying model predictive control (LTV-MPC) for the unicycle.

Model.  x = (x, y, theta), u = (v, w), forward-Euler with step h:
    x_{k+1} = x_k + h (v cos th, v sin th, w)
linearised along the reference (x_r,k, u_r,k):
    dx_{k+1} = A_k dx_k + B_k du_k,
    A_k = I + h [[0, 0, -v_r sin th_r], [0, 0, v_r cos th_r], [0, 0, 0]],
    B_k = h [[cos th_r, 0], [sin th_r, 0], [0, 1]].

Cost over the horizon (N steps), errors weighted in the reference frame so that
the along-track and cross-track errors get separate weights:
    sum_k  dx_k' Q_k dx_k + du_k' R du_k + (u_k - u_{k-1})' R_d (u_k - u_{k-1})
    + dx_N' (t Q_N) dx_N

Hard constraints on the absolute input u = u_r + du (the actuator limits):
    |v -+ w L/2| <= wheel limit,  |w| <= w_max,  v_min <= v <= v_max,
    |v_k - v_{k-1}| <= a_v h,  |w_k - w_{k-1}| <= a_w h.

Delay.  Commands reach the wheels `delay_steps` control periods late (1 in the
simulator and Gazebo, about 4 on the Create 3).  The controller keeps the
commands it has sent but that have not acted yet, predicts the pose forward
through them, and optimises from that predicted state against the reference at
the same future time.

The QP is condensed (decision variables: the 2N input deviations) and solved
with a dense ADMM (the OSQP iteration) in numpy, warm-started from the shifted
previous solution, so it runs on the robot's Raspberry Pi without extra packages.
"""
from collections import deque
from dataclasses import dataclass
import math
import time

import numpy as np

from .robot import RobotLimits, limits_for, unicycle_step, wrap_angle


def tracking_error(pose, ref):
    """Tracking error in the robot frame: along-track xe, cross-track ye, heading the."""
    x, y, th = pose
    dx, dy = ref["x"] - x, ref["y"] - y
    c, s = math.cos(th), math.sin(th)
    return c * dx + s * dy, -s * dx + c * dy, wrap_angle(ref["th"] - th)


@dataclass
class MPCParams:
    horizon: int = 15           # prediction steps N
    dt: float = 0.1             # prediction step h [s]
    q_long: float = 80.0        # along-track position weight [1/m^2]
    q_lat: float = 200.0        # cross-track position weight [1/m^2]
    q_th: float = 3.0           # heading weight [1/rad^2]
    terminal: float = 4.0       # terminal weight multiplier
    r_v: float = 1.0            # input deviation weights
    r_w: float = 0.05
    rd_v: float = 20.0          # input rate weights (smoothness)
    rd_w: float = 0.6
    delay_steps: int = 1        # control periods between command and effect
    v_min: float = float("nan")  # nan -> -max_linear (reverse allowed)
    wheel_margin: float = 1.0   # fraction of the wheel limit the MPC may use
    dist_gain: float = 0.04     # disturbance observer gain per period (0 disables; ~1.2 s)
    dist_max_v: float = 0.08    # clamp of the estimated velocity offset [m/s]
    dist_max_w: float = 0.5     # clamp of the estimated yaw-rate offset [rad/s]
    rho: float = 1.0            # ADMM penalty
    alpha: float = 1.6          # ADMM over-relaxation
    max_iter: int = 150
    tol: float = 1e-4


def _project_diamond(v, w, c, half):
    """Nearest point of {|v| + half |w| <= c} (both wheel speeds within c)."""
    if abs(v) + half * abs(w) <= c:
        return v, w
    best, bd = (0.0, 0.0), math.inf
    corners = [(c, 0.0), (0.0, c / half), (-c, 0.0), (0.0, -c / half)]
    for i in range(4):
        a, b = np.array(corners[i]), np.array(corners[(i + 1) % 4])
        e = b - a
        t = min(1.0, max(0.0, float(np.dot(np.array([v, w]) - a, e) / np.dot(e, e))))
        pnt = a + t * e
        dist = (pnt[0] - v) ** 2 + (pnt[1] - w) ** 2
        if dist < bd:
            best, bd = (float(pnt[0]), float(pnt[1])), dist
    return best


def project_input(v, w, box, c, half, iters=50):
    """Euclidean projection of (v, w) onto box x wheel diamond (Dykstra's algorithm)."""
    (v_lo, v_hi), (w_lo, w_hi) = box
    if v_lo > v_hi:
        v_lo = v_hi = 0.5 * (v_lo + v_hi)
    if w_lo > w_hi:
        w_lo = w_hi = 0.5 * (w_lo + w_hi)
    x = np.array([v, w], float)
    p = np.zeros(2)
    qd = np.zeros(2)
    for _ in range(iters):
        yb = np.clip(x + p, [v_lo, w_lo], [v_hi, w_hi])
        p = x + p - yb
        xd = np.array(_project_diamond(yb[0] + qd[0], yb[1] + qd[1], c, half))
        qd = yb + qd - xd
        if np.max(np.abs(xd - x)) < 1e-9:
            x = xd
            break
        x = xd
    # the box is the hard part (acceleration); finish inside it
    x = np.clip(x, [v_lo, w_lo], [v_hi, w_hi])
    return float(x[0]), float(x[1])


class DenseADMM:
    """min 0.5 x'Px + q'x  s.t.  l <= Ax <= u.

    The OSQP iteration in dense numpy: constraint rows scaled to unit norm, step
    size rho adapted to balance the primal and dual residuals (re-factorised only
    when it changes by more than 5x), over-relaxation alpha.  Problems here have
    about 30 variables and 90 rows, so the KKT matrix is inverted outright.
    """

    def __init__(self, rho=1.0, sigma=1e-6, alpha=1.6, max_iter=150, tol=1e-4):
        self.rho0, self.sigma, self.alpha = rho, sigma, alpha
        self.max_iter, self.tol = max_iter, tol

    def solve(self, P, q, A, l, u, x0=None, y0=None):
        n, m = P.shape[0], A.shape[0]
        nrm = np.linalg.norm(A, axis=1)
        nrm[nrm < 1e-12] = 1.0
        A = A / nrm[:, None]
        l, u = l / nrm, u / nrm
        sig, al = self.sigma, self.alpha
        rho = self.rho0
        x = np.zeros(n) if x0 is None else x0.copy()
        y = np.zeros(m) if y0 is None else y0.copy()
        z = np.clip(A @ x, l, u)
        AtA = A.T @ A
        Kinv = np.linalg.inv(P + sig * np.eye(n) + rho * AtA)
        it = 0
        for it in range(1, self.max_iter + 1):
            xt = Kinv @ (sig * x - q + A.T @ (rho * z - y))
            zt = A @ xt
            x = al * xt + (1.0 - al) * x
            zr = al * zt + (1.0 - al) * z
            z_new = np.clip(zr + y / rho, l, u)
            y = y + rho * (zr - z_new)
            z = z_new
            if it % 5 == 0:
                Ax, Px, Aty = A @ x, P @ x, A.T @ y
                r_prim = np.max(np.abs(Ax - z))
                r_dual = np.max(np.abs(Px + q + Aty))
                s_prim = max(np.max(np.abs(Ax)), np.max(np.abs(z)), 1e-9)
                s_dual = max(np.max(np.abs(Px)), np.max(np.abs(Aty)), np.max(np.abs(q)), 1e-9)
                if r_prim <= self.tol * (1.0 + s_prim) and r_dual <= self.tol * (1.0 + s_dual):
                    break
                new_rho = rho * math.sqrt((r_prim / s_prim) / max(r_dual / s_dual, 1e-12))
                new_rho = min(max(new_rho, 1e-4), 1e4)
                if new_rho > 5.0 * rho or new_rho < 0.2 * rho:
                    rho = new_rho
                    Kinv = np.linalg.inv(P + sig * np.eye(n) + rho * AtA)
        return x, y, it


class MPCController:
    """Tracking controller used by Tracker: compute(pose, ref, dt) -> (v, w, info)."""

    name = "MPC"
    needs_preview = True

    def __init__(self, params: MPCParams = None, limits: RobotLimits = None):
        self.p = params or MPCParams()
        self.lim = limits or limits_for("burger")
        self.solver = DenseADMM(self.p.rho, alpha=self.p.alpha, max_iter=self.p.max_iter,
                                tol=self.p.tol)
        self.pending = deque()          # commands sent but not yet acting
        self.u_prev = (0.0, 0.0)
        self.acting = None              # command that acted during the last period
        self.prev_pose = None
        self.d_hat = [0.0, 0.0]         # input disturbance estimate (v, w)
        self.reset()

    # the tracker asks for this many reference samples, spaced preview_dt apart,
    # starting preview_offset control periods ahead (the commands still in flight)
    @property
    def preview_n(self):
        return self.p.horizon + 1

    @property
    def preview_dt(self):
        return self.p.dt

    @property
    def preview_offset(self):
        return max(0, int(self.p.delay_steps))

    def reset(self):
        """New reference (re-plan): drop the warm start.  The commands in flight,
        the last command and the disturbance estimate are physical facts and are kept."""
        self.z_warm = None
        self.y_warm = None
        self.last = {"iter": 0, "ms": 0.0}

    def applied(self, v: float, w: float):
        """Called by the tracker with the command actually sent this period.

        A command sent at step k acts during [k + D, k + D + 1] (D = delay_steps), so
        the D most recent commands are still in flight when the next pose arrives; the
        one that leaves the queue is the one that acted during the coming period.
        """
        self.pending.append((v, w))
        while len(self.pending) > max(0, int(self.p.delay_steps)):
            self.acting = self.pending.popleft()
        if int(self.p.delay_steps) <= 0:
            self.acting = (v, w)
        self.u_prev = (v, w)

    def _update_disturbance(self, pose, dt):
        """Offset-free MPC: input-disturbance estimate from the one-step prediction error.

        The pose predicted from the previous measurement with the command that acted
        (plus the current estimate) is compared with the new measurement; the
        along-track and heading residuals, divided by dt, are velocity errors and are
        low-pass filtered into d = (d_v, d_w).  Slip, bias and a yaw-gain error of the
        base all appear as such an input offset."""
        p = self.p
        if self.prev_pose is not None and self.acting is not None and p.dist_gain > 0:
            v, w = self.acting
            pred = unicycle_step(self.prev_pose, v + self.d_hat[0], w + self.d_hat[1], dt)
            ex, ey = pose[0] - pred[0], pose[1] - pred[1]
            c, s = math.cos(self.prev_pose[2]), math.sin(self.prev_pose[2])
            e_long = c * ex + s * ey
            e_th = wrap_angle(pose[2] - pred[2])
            self.d_hat[0] = min(p.dist_max_v, max(-p.dist_max_v,
                                self.d_hat[0] + p.dist_gain * e_long / dt))
            self.d_hat[1] = min(p.dist_max_w, max(-p.dist_max_w,
                                self.d_hat[1] + p.dist_gain * e_th / dt))
        self.prev_pose = tuple(pose)

    # ------------------------------------------------------------------
    def compute(self, pose, ref, dt=0.05):
        p, lim = self.p, self.lim
        xe, ye, the = tracking_error(pose, ref)
        info = {"xe": xe, "ye": ye, "the": the}
        pv = ref.get("preview")
        if pv is None:
            raise ValueError("MPCController needs ref['preview'] (set by Tracker)")
        t0 = time.perf_counter()
        self._update_disturbance(pose, dt)
        dv, dw = self.d_hat
        # predict the pose through the commands that are still in flight
        x0 = tuple(pose)
        for v, w in self.pending:
            x0 = unicycle_step(x0, v + dv, w + dw, dt)

        N, h = p.horizon, p.dt
        xr, yr, thr = pv["x"], pv["y"], np.unwrap(pv["th"])
        vr, wr = pv["v"], pv["w"]
        # state error at the start of the horizon
        e0 = np.array([x0[0] - xr[0], x0[1] - yr[0], wrap_angle(x0[2] - thr[0])])

        # condensed prediction  dX = Sx e0 + Su dU   (dX stacks dx_1..dx_N)
        Sx = np.zeros((3 * N, 3))
        Su = np.zeros((3 * N, 2 * N))
        Phi = np.eye(3)
        A_list, B_list = [], []
        for k in range(N):
            c, s = math.cos(thr[k]), math.sin(thr[k])
            A = np.eye(3)
            A[0, 2] = -h * vr[k] * s
            A[1, 2] = h * vr[k] * c
            B = np.array([[h * c, 0.0], [h * s, 0.0], [0.0, h]])
            A_list.append(A)
            B_list.append(B)
        for k in range(N):
            Phi = A_list[k] @ Phi
            Sx[3 * k:3 * k + 3] = Phi          # A_k ... A_0
        for j in range(N):                     # block (k, j) = A_k ... A_{j+1} B_j

            M = B_list[j]
            Su[3 * j:3 * j + 3, 2 * j:2 * j + 2] = M
            for k in range(j + 1, N):
                M = A_list[k] @ M
                Su[3 * k:3 * k + 3, 2 * j:2 * j + 2] = M

        # weights in the reference frame of each predicted step
        Qbar = np.zeros((3 * N, 3 * N))
        for k in range(N):
            c, s = math.cos(thr[k + 1]), math.sin(thr[k + 1])
            Rk = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
            Wk = np.diag([p.q_long, p.q_lat, p.q_th]) * (p.terminal if k == N - 1 else 1.0)
            Qbar[3 * k:3 * k + 3, 3 * k:3 * k + 3] = Rk.T @ Wk @ Rk
        Rbar = np.kron(np.eye(N), np.diag([p.r_v, p.r_w]))
        # The decision variables are deviations of the *effective* input (command +
        # estimated disturbance d) from the reference: command u_k = ur_k + du_k - d.
        # Rate penalty on the commands: u_k - u_{k-1} = (du_k - du_{k-1}) + (ur_k - ur_{k-1}),
        # and for k = 0 relative to the last command sent.
        D = np.eye(2 * N) - np.eye(2 * N, k=-2)
        ur = np.column_stack((vr[:N], wr[:N])).ravel()
        ur_prev = np.concatenate(([self.u_prev[0] + dv, self.u_prev[1] + dw], ur[:-2]))
        d0 = ur - ur_prev
        Rd = np.kron(np.eye(N), np.diag([p.rd_v, p.rd_w]))

        P = Su.T @ Qbar @ Su + Rbar + D.T @ Rd @ D
        q = Su.T @ Qbar @ (Sx @ e0) + D.T @ Rd @ d0
        P = 0.5 * (P + P.T)

        # constraints on the commands u = ur + du - d, written for dU
        half = 0.5 * lim.wheel_separation
        vw = p.wheel_margin * lim.max_wheel_speed
        v_min = -lim.max_linear if math.isnan(p.v_min) else p.v_min
        rows, lo, hi = [], [], []
        I2 = np.eye(2 * N)
        for k in range(N):
            iv, iw = 2 * k, 2 * k + 1
            vk, wk = vr[k] - dv, wr[k] - dw
            # wheels
            rows.append(I2[iv] - half * I2[iw]); lo.append(-vw - (vk - half * wk)); hi.append(vw - (vk - half * wk))
            rows.append(I2[iv] + half * I2[iw]); lo.append(-vw - (vk + half * wk)); hi.append(vw - (vk + half * wk))
            # body limits
            rows.append(I2[iw]); lo.append(-lim.max_angular - wk); hi.append(lim.max_angular - wk)
            rows.append(I2[iv]); lo.append(v_min - vk); hi.append(lim.max_linear - vk)
            # acceleration (first step relative to the last command, over one control period)
            step = dt if k == 0 else h
            dv_max, dw_max = lim.max_linear_accel * step, lim.max_angular_accel * step
            rows.append(D[iv]); lo.append(-dv_max - d0[iv]); hi.append(dv_max - d0[iv])
            rows.append(D[iw]); lo.append(-dw_max - d0[iw]); hi.append(dw_max - d0[iw])
        Acon = np.array(rows)
        lo = np.array(lo)
        hi = np.array(hi)
        # keep the problem feasible if the reference itself violates a limit
        bad = lo > hi
        if bad.any():
            mid = 0.5 * (lo[bad] + hi[bad])
            lo[bad], hi[bad] = mid, mid

        z0 = None
        if self.z_warm is not None and len(self.z_warm) == 2 * N:
            z0 = np.concatenate((self.z_warm[2:], self.z_warm[-2:]))
        y0 = self.y_warm if (self.y_warm is not None and len(self.y_warm) == len(lo)) else None
        z, y, it = self.solver.solve(P, q, Acon, lo, hi, z0, y0)
        self.z_warm, self.y_warm = z, y

        # The first input is what acts; its constraints involve (v0, w0) only, so an
        # unconverged solve is made exactly feasible by projecting onto that set.
        dv0, dw0 = lim.max_linear_accel * dt, lim.max_angular_accel * dt
        box = ((max(v_min, self.u_prev[0] - dv0), min(lim.max_linear, self.u_prev[0] + dv0)),
               (max(-lim.max_angular, self.u_prev[1] - dw0),
                min(lim.max_angular, self.u_prev[1] + dw0)))
        v, w = project_input(vr[0] + z[0] - dv, wr[0] + z[1] - dw, box, vw, half)
        ms = 1000.0 * (time.perf_counter() - t0)
        self.last = {"iter": it, "ms": ms}
        info.update({"qp_iter": float(it), "qp_ms": ms, "d_v": dv, "d_w": dw})
        return v, w, info
