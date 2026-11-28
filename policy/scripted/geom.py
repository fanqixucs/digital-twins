"""Geometry for the camera-based policy: UR12e forward kinematics with full orientation, camera models, and
pixel <-> 3D conversions, all in the robot base frame (UR base_link). Pure numpy; constants in geometry.json come
from the organisers' engine (see training/... dump scripts)."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_D = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
_A = (0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0)
_ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)
_RZ_PI = np.diag([-1.0, -1.0, 1.0])  # DH "base" -> ROS base_link


@lru_cache(maxsize=1)
def G() -> dict:
    return json.loads((HERE / "geometry.json").read_text())


def _dh(theta: float, i: int) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(_ALPHA[i]), math.sin(_ALPHA[i])
    return np.array([[ct, -st * ca, st * sa, _A[i] * ct], [st, ct * ca, -ct * sa, _A[i] * st],
                     [0.0, sa, ca, _D[i]], [0.0, 0.0, 0.0, 1.0]])


def dh_flange(q) -> np.ndarray:
    """4x4 pose of the DH flange frame in base_link."""
    T = np.eye(4)
    for i in range(6):
        T = T @ _dh(float(q[i]), i)
    B = np.eye(4); B[:3, :3] = _RZ_PI
    return B @ T


def tool0(q) -> np.ndarray:
    """4x4 pose of ROS tool0 in base_link (DH flange + the fixed correction measured on the engine)."""
    return dh_flange(q) @ np.asarray(G()["dh_flange_to_tool0"])


def gripperframe(q) -> np.ndarray:
    return tool0(q) @ np.asarray(G()["tool0_to_gripperframe"])


def wrist_camera(q) -> np.ndarray:
    return tool0(q) @ np.asarray(G()["tool0_to_wrist_cam"])


def side_camera(name: str) -> np.ndarray:
    c = G()["cameras"][name]
    T = np.eye(4); T[:3, :3] = np.asarray(c["R_cam_to_base"]); T[:3, 3] = c["pos"]
    return T


def focal(name: str) -> float:
    fovy = G()["cameras"][name]["fovy_deg"]
    return 0.5 * 360 / math.tan(math.radians(fovy) / 2)


def project(T_cam: np.ndarray, f: float, pts: np.ndarray, W: int = 640, H: int = 360):
    """Base-frame points (N,3) -> pixel (N,2) and depth (N,). MuJoCo camera: looks along -z, x right, y up."""
    R, p = T_cam[:3, :3], T_cam[:3, 3]
    c = (np.asarray(pts) - p) @ R                     # camera-frame coordinates
    depth = -c[:, 2]
    u = W / 2 + f * c[:, 0] / depth
    v = H / 2 - f * c[:, 1] / depth
    return np.stack([u, v], 1), depth


def ray(T_cam: np.ndarray, f: float, uv: np.ndarray, W: int = 640, H: int = 360):
    """Pixels (N,2) -> unit ray directions (N,3) in base, from the camera centre."""
    uv = np.atleast_2d(uv).astype(float)
    d = np.stack([(uv[:, 0] - W / 2) / f, -(uv[:, 1] - H / 2) / f, -np.ones(len(uv))], 1)
    d = d @ T_cam[:3, :3].T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def to_plane(T_cam: np.ndarray, f: float, uv: np.ndarray, z: float) -> np.ndarray:
    """Pixels -> base-frame points where their rays meet the horizontal plane z."""
    d = ray(T_cam, f, uv); o = T_cam[:3, 3]
    t = (z - o[2]) / d[:, 2]
    return o + d * t[:, None]
