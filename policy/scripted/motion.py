"""Joint-space and straight-line (Cartesian) paths for the gripperframe, as lists of absolute joint targets, one per
20 Hz step. Every step stays within the 0.05 rad clamp and a conservative flange speed (the protective stop is 0.6 m/s)."""
from __future__ import annotations

import math

import numpy as np

from . import geom, ik

MAX_JOINT_STEP = 0.03     # rad per 50 ms step for planned moves (the hard clamp is 0.05)
MAX_FLANGE_STEP = 0.018   # m per step = 0.36 m/s at the flange


def _flange(q):
    return geom.tool0(q)[:3, 3]


def joint_path(q_from, q_to, max_step: float = MAX_JOINT_STEP) -> list[np.ndarray]:
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    d = q_to - q_from
    n = max(1, int(math.ceil(np.abs(d).max() / max_step)))
    travel = np.linalg.norm(_flange(q_to) - _flange(q_from))
    n = max(n, int(math.ceil(travel / MAX_FLANGE_STEP)))
    path = [q_from + d * (k / n) for k in range(1, n + 1)]
    # re-check the flange speed along the (curved) joint-space path; subdivide if needed
    out, prev = [], q_from
    for q in path:
        t = np.linalg.norm(_flange(q) - _flange(prev))
        m = max(1, int(math.ceil(t / MAX_FLANGE_STEP)))
        out += [prev + (q - prev) * (j / m) for j in range(1, m + 1)]
        prev = q
    return out


def cart_path(q_from, pos_to, R, step: float = 0.008):
    """Straight line of the gripperframe from where q_from puts it to pos_to, holding orientation R. None if IK fails."""
    p0 = geom.gripperframe(q_from)[:3, 3]
    pos_to = np.asarray(pos_to, float)
    n = max(1, int(math.ceil(np.linalg.norm(pos_to - p0) / step)))
    q, out = np.asarray(q_from, float), []
    for k in range(1, n + 1):
        qn = ik.solve(p0 + (pos_to - p0) * (k / n), R, q)
        if qn is None:
            return None
        out += joint_path(q, qn)
        q = qn
    return out


def move_to(q_from, pos, R):
    """Joint-space move to the IK solution for (pos, R) from q_from. None if IK fails."""
    q = ik.solve(pos, R, q_from)
    return None if q is None else joint_path(q_from, q)
