"""Joint-space and straight-line (Cartesian) paths for the gripperframe, as lists of absolute joint targets, one per
20 Hz step. Each path is time-parametrized with a trapezoidal speed profile (ramp up, cruise, ramp down): every step
stays within MAX_JOINT_STEP (the hard clamp is 0.05 rad) and MAX_FLANGE_STEP of flange travel (the protective stop
is 0.6 m/s at any 5 ms substep; policy/safety.py caps a step at 0.45 m/s), and the ramps keep the servo from
overshooting its command at the start and end of a move."""
from __future__ import annotations

import math

import numpy as np

from . import geom, ik

MAX_JOINT_STEP = 0.045    # rad per 50 ms step for planned moves (the hard clamp is 0.05)
MAX_FLANGE_STEP = 0.021   # m per step = 0.42 m/s at the flange (safety.py's cap is 0.45 m/s)
RAMP_STEPS = 3.0          # steps to reach cruise speed from rest (and to stop from it)
CART_STEP = 0.004         # m between IK waypoints on straight lines (geometry only; the timing comes from retime)
CONTACT_SPEED = 0.25      # fraction of cruise speed for the last CONTACT_ZONE of a descent (grasp / release)
CONTACT_ZONE = 0.015      # m


def _flange(q):
    return geom.tool0(q)[:3, 3]


def _profile(L: float, ramp: float = RAMP_STEPS) -> np.ndarray:
    """Progress (0..L, in full-speed step units) at each step of a trapezoidal profile with peak speed 1/step."""
    if L <= 1e-9:
        return np.array([L])
    if L >= ramp:
        T = L + ramp
        vp = 1.0
    else:
        T = 2.0 * math.sqrt(L * ramp)
        vp = math.sqrt(L / ramp)
    n = max(1, int(math.ceil(T - 1e-9)))
    t = np.arange(1, n + 1) * (T / n)
    ta = vp * ramp  # ramp duration (speed rises 1/ramp per step)

    def s(t):
        if t <= ta:
            return 0.5 * t * t / ramp
        if t <= T - ta:
            return 0.5 * ta * vp + (t - ta) * vp
        r = T - t
        return L - 0.5 * r * r / ramp
    out = np.array([s(x) for x in t])
    out[-1] = L
    return out


def retime(qs, slow_tail: float = 0.0, max_step: float = MAX_JOINT_STEP,
           max_flange: float = MAX_FLANGE_STEP) -> list[np.ndarray]:
    """Time-parametrize a dense geometric joint path qs[0]..qs[-1] (qs[0] = start, not emitted). `slow_tail` m of
    flange travel at the end run at CONTACT_SPEED of cruise."""
    qs = [np.asarray(q, float) for q in qs]
    if len(qs) < 2:
        return []
    F = np.array([_flange(q) for q in qs])
    df = np.linalg.norm(np.diff(F, axis=0), axis=1)
    dj = np.abs(np.diff(np.array(qs), axis=0)).max(axis=1)
    cost = np.maximum(df / max_flange, dj / max_step)
    if slow_tail > 0:
        tail = np.cumsum(df[::-1])[::-1]          # flange distance from each segment's start to the end
        cost = np.where(tail <= slow_tail + 1e-9, cost / CONTACT_SPEED, cost)
    u = np.r_[0.0, np.cumsum(cost)]
    if u[-1] <= 1e-9:
        return []
    if u[-1] <= 1.0:          # a hop within one cruise step (chained small segments): one step, no ramp
        return [qs[-1]]
    out = []
    for s in _profile(float(u[-1])):
        i = min(int(np.searchsorted(u, s, side="right")) - 1, len(qs) - 2)
        w = 0.0 if u[i + 1] <= u[i] else (s - u[i]) / (u[i + 1] - u[i])
        out.append(qs[i] + (qs[i + 1] - qs[i]) * min(max(w, 0.0), 1.0))
    return out


def joint_path(q_from, q_to, max_step: float = MAX_JOINT_STEP) -> list[np.ndarray]:
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    d = q_to - q_from
    travel = np.linalg.norm(_flange(q_to) - _flange(q_from))
    n = max(1, int(math.ceil(max(np.abs(d).max() / 0.01, travel / CART_STEP))))
    qs = [q_from + d * (k / n) for k in range(n + 1)]
    return retime(qs, max_step=max_step)


def cart_path(q_from, pos_to, R, step: float | None = None):
    """Straight line of the gripperframe from where q_from puts it to pos_to, holding orientation R. None if IK fails.
    A descent slows down for its last CONTACT_ZONE (the fingers meet the part / the part meets the tray). An explicit
    `step` caps the speed at `step` m of travel per 20 Hz step (slow insertions / pushes)."""
    p0 = geom.gripperframe(q_from)[:3, 3]
    pos_to = np.asarray(pos_to, float)
    n = max(1, int(math.ceil(np.linalg.norm(pos_to - p0) / min(step or CART_STEP, CART_STEP))))
    q, qs = np.asarray(q_from, float), [np.asarray(q_from, float)]
    for k in range(1, n + 1):
        q = ik.solve(p0 + (pos_to - p0) * (k / n), R, q)
        if q is None:
            return None
        qs.append(q)
    descent = pos_to[2] < p0[2] - 0.02
    return retime(qs, CONTACT_ZONE if descent else 0.0, max_flange=min(step or MAX_FLANGE_STEP, MAX_FLANGE_STEP))


def move_to(q_from, pos, R):
    """Joint-space move to the IK solution for (pos, R) from q_from. None if IK fails."""
    q = ik.solve(pos, R, q_from)
    return None if q is None else joint_path(q_from, q)
