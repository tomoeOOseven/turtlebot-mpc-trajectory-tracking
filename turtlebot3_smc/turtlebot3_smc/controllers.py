"""Trajectory-tracking control laws for the unicycle.

Error in the robot frame (Kanayama et al.):
    xe =  cos(th) (xr - x) + sin(th) (yr - y)
    ye = -sin(th) (xr - x) + cos(th) (yr - y)
    the = wrap(thr - th)
Error dynamics:
    xe' =  w ye - v + vr cos(the)
    ye' = -w xe + vr sin(the)
    the' = wr - w

Sliding-mode controller (after Yang and Kim, 1999):
    s1 = xe
    s2 = the + atan(k0 vr ye)
Integral sliding variables  sig_i = s_i + lam_i z_i,  z_i' = s_i  (lam_i = 0 gives the
classical surfaces).  With the reaching law  sig' = -Q sig - P sat(sig / phi):
    w = [wr + alpha (vr' ye + vr^2 sin the) + lam2 s2 + Q2 sig2 + P2 sat(sig2/phi2)]
        / (1 + alpha vr xe)
    v = w ye + vr cos(the) + lam1 s1 + Q1 sig1 + P1 sat(sig1/phi1)
    alpha = k0 / (1 + (k0 vr ye)^2)
The integral term removes the steady offset that a constant (matched) disturbance
leaves inside the boundary layer; z_i is frozen while the command saturates.
On s = 0, xe = 0 and the = -atan(k0 vr ye), so ye' = -vr sin(atan(k0 vr ye)) and
V = ye^2 / 2 decreases whenever vr != 0.
"""
import math
from dataclasses import dataclass

from .robot import wrap_angle


def tracking_error(pose, ref):
    x, y, th = pose
    dx, dy = ref["x"] - x, ref["y"] - y
    c, s = math.cos(th), math.sin(th)
    return c * dx + s * dy, -s * dx + c * dy, wrap_angle(ref["th"] - th)


def switching(s: float, phi: float, mode: str) -> float:
    if mode == "sign":
        return math.copysign(1.0, s) if s != 0.0 else 0.0
    if mode == "tanh":
        return math.tanh(s / phi)
    return max(-1.0, min(1.0, s / phi))  # "sat": boundary layer of width phi


@dataclass
class SMCGains:
    k0: float = 12.0     # lateral shaping inside s2 [s/m^2]
    q1: float = 1.2      # proportional reaching gain on s1 [1/s]
    p1: float = 0.04     # switching gain on s1 [m/s]
    phi1: float = 0.03   # boundary layer on s1 [m]
    q2: float = 2.5      # proportional reaching gain on s2 [1/s]
    p2: float = 0.35     # switching gain on s2 [rad/s]
    phi2: float = 0.08   # boundary layer on s2 [rad]
    lam1: float = 0.6    # integral weight on s1 [1/s] (0 disables)
    lam2: float = 0.8    # integral weight on s2 [1/s]
    z1_max: float = 0.15 # anti-windup clamp on lam1*z1 [m]
    z2_max: float = 0.4  # anti-windup clamp on lam2*z2 [rad]
    mode: str = "sat"    # sat | tanh | sign
    min_den: float = 0.3


class SlidingModeController:
    name = "SMC"

    def __init__(self, gains: SMCGains = None):
        self.g = gains or SMCGains()
        self.z1 = 0.0
        self.z2 = 0.0
        self.freeze = False   # set by the supervisor while the actuators saturate

    def reset(self):
        self.z1 = self.z2 = 0.0

    def compute(self, pose, ref, dt=0.05):
        g = self.g
        xe, ye, the = tracking_error(pose, ref)
        vr, wr, ar = ref["v"], ref["w"], ref.get("a", 0.0)
        z = g.k0 * vr * ye
        s1 = xe
        s2 = the + math.atan(z)
        alpha = g.k0 / (1.0 + z * z)
        if not self.freeze:
            if g.lam1 > 0:
                self.z1 = max(-g.z1_max / g.lam1, min(g.z1_max / g.lam1, self.z1 + s1 * dt))
            if g.lam2 > 0:
                self.z2 = max(-g.z2_max / g.lam2, min(g.z2_max / g.lam2, self.z2 + s2 * dt))
        sig1 = s1 + g.lam1 * self.z1
        sig2 = s2 + g.lam2 * self.z2
        num = (wr + alpha * (ar * ye + vr * vr * math.sin(the)) + g.lam2 * s2
               + g.q2 * sig2 + g.p2 * switching(sig2, g.phi2, g.mode))
        den = 1.0 + alpha * vr * xe
        if abs(den) < g.min_den:
            den = math.copysign(g.min_den, den if den != 0.0 else 1.0)
        w = num / den
        v = (w * ye + vr * math.cos(the) + g.lam1 * s1
             + g.q1 * sig1 + g.p1 * switching(sig1, g.phi1, g.mode))
        return v, w, {"xe": xe, "ye": ye, "the": the, "s1": s1, "s2": s2,
                      "sig1": sig1, "sig2": sig2}


@dataclass
class KanayamaGains:
    kx: float = 1.2
    ky: float = 40.0
    kth: float = 4.0


class KanayamaController:
    """Classical Lyapunov-based tracking law, used here as a baseline."""

    name = "Kanayama"

    def __init__(self, gains: KanayamaGains = None):
        self.g = gains or KanayamaGains()

    def reset(self):
        pass

    def compute(self, pose, ref, dt=0.05):
        g = self.g
        xe, ye, the = tracking_error(pose, ref)
        vr, wr = ref["v"], ref["w"]
        v = vr * math.cos(the) + g.kx * xe
        w = wr + vr * (g.ky * ye + g.kth * math.sin(the))
        return v, w, {"xe": xe, "ye": ye, "the": the, "s1": float("nan"), "s2": float("nan"),
                      "sig1": float("nan"), "sig2": float("nan")}
