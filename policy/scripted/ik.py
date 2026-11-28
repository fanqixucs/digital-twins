"""Numerical IK for the gripperframe (damped least squares on our exact FK) + top-down orientations."""
from __future__ import annotations

import math

import numpy as np

from . import geom


def rot_topdown(yaw: float) -> np.ndarray:
    """Gripperframe rotation: approach (z) straight down, finger-open axis (y) at heading `yaw` (same as the sim demos)."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([np.cross(y, z), y, z])


def _err(T: np.ndarray, pos: np.ndarray, R: np.ndarray) -> np.ndarray:
    dp = pos - T[:3, 3]
    Re = R @ T[:3, :3].T
    ang = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) * 0.5
    return np.r_[dp, ang]


def solve(pos, R, q0, iters: int = 100, tol: float = 1e-5, damping: float = 1e-3):
    """Joint angles putting the gripperframe at (pos, R), starting from q0 (keeps q0's IK branch). None if it fails."""
    q = np.array(q0, dtype=float)
    pos = np.asarray(pos, dtype=float)
    for _ in range(iters):
        T = geom.gripperframe(q)
        e = _err(T, pos, R)
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 10 * tol:
            return q
        J = np.zeros((6, 6)); h = 1e-6
        for j in range(6):
            dq = np.zeros(6); dq[j] = h
            Tj = geom.gripperframe(q + dq)
            J[:3, j] = (Tj[:3, 3] - T[:3, 3]) / h
            Rd = Tj[:3, :3] @ T[:3, :3].T
            J[3:, j] = np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]]) * 0.5 / h
        step = np.linalg.solve(J.T @ J + damping * np.eye(6), J.T @ e)
        n = np.abs(step).max()
        q = q + (step if n < 0.3 else step * 0.3 / n)
    return None
