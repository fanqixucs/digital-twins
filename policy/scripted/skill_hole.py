"""Bolt -> hole skill: a bolt lying on the table ends up standing head-up in its bore.

How (no digital twin; deterministic, from one survey detection + the fixture pose):
1. grasp: top-down, fingers across the bolt, the pads on its HEAD (the head end comes from the survey's head_yaw);
   pads close on the hex. The closed gripper width tells head (across-flats) from shank, so a wrong head_yaw
   (the detector is ~91% right) shows up before we carry anything: `check_grasp` says so and the caller re-plans with
   the head at the other end.
2. carry + re-orient: lift, then move above the bore while turning the gripper 90 deg about its finger axis, so the
   bolt hangs vertical with its head up and the gripper lies horizontal, pointing along the fixture's +x (the gripper
   body over the low tray, only the pad tips over the block).
3. insert: descend straight down until the pads are just above the block top (the shank is then deep in the bore),
   open, retreat straight up. The bolt drops the last ~1-2 cm and its head settles on the bore's chamfer.

Waypoints are absolute joint targets, one per 20 Hz step, as (q, gripper) with gripper 1 open / 0 closed.
"""
from __future__ import annotations

import math

import numpy as np

from . import geom, ik, motion

try:
    from ..safety import inside as _safe
except ImportError:  # pragma: no cover
    from policy.safety import inside as _safe

TABLE_Z = -0.187
GRASP_Z_M16 = -0.0473      # gripperframe height that grasps a lying M16 (head on a flat, axis 12 mm up)
CARRY_Z = 0.15
CLOSE_STEPS, OPEN_STEPS, SETTLE_STEPS = 14, 12, 6
PAD_HALF = 0.0135          # pad half width along the gripper x (vertical once the gripper is horizontal)
PAD_CLEAR = 0.006          # pad bottom above the block top at release
PRE_TIP = 0.02             # bolt tip above the block top before the vertical descent
INSERT_STEP = 0.004        # m per step on the way down into the bore (0.08 m/s)
GRASP_IN = 0.002           # grasp this far from the head's centre toward the shank

# kit bolts: shank length, head height, across flats, shank diameter (engine assets/fasteners/manifest.json)
BOLTS = {
    "bore_m16": dict(length=0.05, head=0.01, af=0.024, d=0.016),
    "bore_m24": dict(length=0.07, head=0.015, af=0.036, d=0.024),
    "bore_m30": dict(length=0.10, head=0.0187, af=0.046, d=0.030),
}
BLOCK_TOP_Z = -0.072


def bore_for(det: dict) -> str:
    """Matching bore for a detected bolt, from its top-view length (M16x50 ~60 mm, M24x70 ~85, M30x100 ~119)."""
    L = det["length"]
    return "bore_m16" if L < 0.073 else ("bore_m24" if L < 0.102 else "bore_m30")


def bore_xy(fixture, bore: str) -> np.ndarray:
    fx, fy, fyaw = fixture
    lx, ly = geom.G()["seats_in_fixture_frame"][bore]["local_xy"]
    c, s = math.cos(fyaw), math.sin(fyaw)
    return np.array([fx + c * lx - s * ly, fy + s * lx + c * ly])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tool_yaw(q) -> float:
    R = geom.gripperframe(q)[:3, :3]
    return math.atan2(R[1, 1], R[0, 1])


def _log(R) -> np.ndarray:
    c = max(-1.0, min(1.0, 0.5 * (np.trace(R) - 1.0)))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if math.pi - th < 1e-6:   # 180 deg: axis from the symmetric part
        A = 0.5 * (R + np.eye(3)); k = int(np.argmax(np.diag(A)))
        ax = A[:, k] / math.sqrt(max(A[k, k], 1e-12))
        return ax * th
    return w * th / (2 * math.sin(th))


def _exp(w) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def pose_path(q0, pos1, R1, lin_step: float = 0.01, ang_step: float = 0.04):
    """Gripperframe from where q0 puts it to (pos1, R1): position linear, orientation slerp, IK continued from the
    previous solution (no branch jumps). Every target is checked against the safety box. None if IK fails."""
    T0 = geom.gripperframe(q0)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    w = _log(R0.T @ R1)
    n = max(1, int(math.ceil(max(np.linalg.norm(np.asarray(pos1) - p0) / lin_step, np.linalg.norm(w) / ang_step))))
    q, out = np.asarray(q0, float), []
    for k in range(1, n + 1):
        t = k / n
        qn = ik.solve(p0 + (np.asarray(pos1) - p0) * t, R0 @ _exp(w * t), q)
        if qn is None or not _safe(qn):
            return None
        out += motion.joint_path(q, qn)
        q = qn
    return out


def _hold(path, q, n, g):
    path += [(np.asarray(q, float), g)] * n


def plan_grasp(q0, det: dict, bore: str | None = None, head_flip: bool = False):
    """Top-down grasp on the bolt head. Returns (waypoints, info) or None. `info` carries what plan_insert needs."""
    bore = bore or bore_for(det)
    b = BOLTS[bore]
    hd = det["head_yaw"] + (math.pi if head_flip else 0.0)
    h = np.array([math.cos(hd), math.sin(hd)])
    key = "tail_end" if head_flip else "head_end"      # flipped: the head is at the other end of the footprint
    head_end = np.asarray(det[key], float) if key in det else np.asarray(det["xy"], float) + h * 0.5 * det["length"]
    gx, gy = head_end - h * (0.5 * b["head"] + GRASP_IN)
    # fingers across the bolt; of the two symmetric headings take the one with the head along the gripper's +x
    # (sigma = +1): the re-oriented, head-up pose is then reachable for every bore and fixture yaw we tried
    yaw = next(v for v in (hd + math.pi / 2, hd - math.pi / 2) if float(ik.rot_topdown(v)[:2, 0] @ h) > 0)
    R = ik.rot_topdown(yaw)
    sigma = 1.0 if float(R[:2, 0] @ h) > 0 else -1.0          # head along +x or -x of the gripper
    axis_h = 0.5 * b["af"]                                     # head lies on a flat
    z = GRASP_Z_M16 + (axis_h - 0.012)
    a = motion.move_to(q0, [gx, gy, CARRY_Z], R)
    if a is None:
        return None
    down = motion.cart_path(a[-1], [gx, gy, z], R)
    if down is None:
        return None
    path = [(q, 1.0) for q in a + down]
    _hold(path, down[-1], SETTLE_STEPS, 1.0)
    _hold(path, down[-1], CLOSE_STEPS, 0.0)
    # no lift: the caller reads the gripper here (head / shank / nothing) and may probe along the bolt first
    # d: gripperframe -> bolt axis along the approach; grasp_u: grasp point above the bearing face (under the head)
    info = dict(bore=bore, sigma=sigma, d=float(z - (TABLE_Z + axis_h)), grasp_u=0.5 * b["head"] - GRASP_IN,
                head_yaw=hd, xy=(float(gx), float(gy)), z=float(z), R=R, probes=0)
    return path, info


PROBE_STEP = 0.012         # m toward the head per probe after a grasp that closed on the shank


def plan_probe(q0, info: dict, step: float = PROBE_STEP):
    """Closed on the shank: open, rise a little, move `step` toward the (believed) head end, close again. Closing on
    nothing then means the head is at the other end; closing on the head means the head end was just mis-measured."""
    R, z = info["R"], info["z"]
    h = np.array([math.cos(info["head_yaw"]), math.sin(info["head_yaw"])])
    gx, gy = np.asarray(info["xy"]) + h * step
    path = []
    _hold(path, q0, OPEN_STEPS, 1.0)
    up = motion.cart_path(q0, list(np.asarray(info["xy"])) + [z + 0.02], R)
    over = motion.cart_path(up[-1], [gx, gy, z + 0.02], R) if up else None
    down = motion.cart_path(over[-1], [gx, gy, z], R) if over else None
    if not down:
        return None
    path += [(q, 1.0) for q in up + over + down]
    _hold(path, down[-1], SETTLE_STEPS, 1.0)
    _hold(path, down[-1], CLOSE_STEPS, 0.0)
    info.update(xy=(float(gx), float(gy)), probes=info["probes"] + 1)
    return path


def plan_release(q0, info: dict, rise: float = 0.06):
    """Open where we are and rise (give up on this grasp)."""
    path = []
    _hold(path, q0, OPEN_STEPS, 1.0)
    up = motion.cart_path(q0, list(np.asarray(info["xy"])) + [info["z"] + rise], info["R"]) or []
    return path + [(q, 1.0) for q in up]


INSPECT_Z = 0.10           # gripperframe height for the close-up look at the bolt (survey is at 0.40)


def inspect_path(q0, xy, z: float = INSPECT_Z):
    """Joint path to a top-down pose whose wrist camera looks straight at xy from close by (sharper length, ends and
    head direction than the survey). None if IK fails."""
    R = geom.gripperframe(q0)[:3, :3]
    target = np.array([xy[0], xy[1]], float)
    g = target.copy()
    q = np.asarray(q0, float)
    for _ in range(3):              # the camera sits off the tool axis and looks back: shift until its centre ray hits xy
        qs = ik.solve([g[0], g[1], z], R, q)
        if qs is None:
            return None
        T = geom.wrist_camera(qs)
        hit = geom.to_plane(T, geom.focal("wrist"), np.array([[320.0, 200.0]]), TABLE_Z + 0.01)[0, :2]
        g = g + (target - hit)
        q = qs
    qs = ik.solve([g[0], g[1], z], R, q)
    if qs is None or not _safe(qs):
        return None
    return motion.joint_path(q0, qs)


def head_in_grip(grip: float, bore: str) -> bool | None:
    """From the closed gripper reading: did the pads close on the head (True) or the shank (False)? None = unsure."""
    b = BOLTS[bore]
    w = grip_width(grip)
    if w < 0.5 * b["d"]:
        return None
    return w > 0.5 * (b["af"] + b["d"])


# closed gripper reading -> width held (m), measured in the engine: nothing 0.073, M16 shank 0.144, M16 head
# (24 mm across flats) 0.214-0.218, M24 head (36) 0.327, M30 head (46) 0.405
_GRIP_TABLE = [(0.073, 0.0), (0.144, 0.016), (0.216, 0.024), (0.327, 0.036), (0.405, 0.046)]


def grip_width(grip: float) -> float:
    xs = [g for g, _ in _GRIP_TABLE]; ys = [w for _, w in _GRIP_TABLE]
    return float(np.interp(grip, xs, ys))


# approach headings to try, relative to the fixture's +x (gripper body back over the low tray), in order of preference
DPSI_DEG = (40, 30, 50, 20, 60, -60, -50, 10, 0, -10, -20, -30, -40)
_SEEDS = np.random.default_rng(7).uniform(-1, 1, (24, 6)) * np.array([1.0, 0.8, 0.7, 3.0, 2.0, 3.0])


def _final_qs(q, P, R, n_max: int = 4):
    """Distinct safe IK solutions for (P, R) (continued from q, then from fixed seeds around q), nearest q first.
    The wrist joints take the copy (mod 2 pi) nearest q."""
    sols = []
    for dq in [np.zeros(6)] + list(_SEEDS):
        qs = ik.solve(P, R, np.asarray(q) + dq, iters=200)
        if qs is None:
            continue
        for j in (3, 4, 5):
            qs[j] = q[j] + _wrap(qs[j] - q[j])
        if not _safe(qs) or any(np.abs(qs - o).max() < 0.05 for o in sols):
            continue
        sols.append(qs)
        if len(sols) >= n_max:
            break
    return sorted(sols, key=lambda v: float(np.abs(v - q).max()))


def _joint_move_safe(q0, q1):
    path = motion.joint_path(q0, q1)
    return path if all(_safe(p) for p in path) else None


def size_from_grip(info: dict, grip: float) -> dict:
    """The held head's width names the bolt more reliably than the top-view length: re-pick the bore (and the
    grasp geometry that depends on it) when they disagree. Returns info (updated in place)."""
    w = grip_width(grip)
    # never down to M16: a 24 mm grip is an M16 head OR an M24 shank (the length decides); 36 / 46 mm are unique
    bore = min(("bore_m24", "bore_m30"), key=lambda k: abs(BOLTS[k]["af"] - w))
    if abs(BOLTS[bore]["af"] - w) < 0.004 and bore != info["bore"]:
        b = BOLTS[bore]
        info.update(bore=bore, d=float(info["z"] - (TABLE_Z + 0.5 * b["af"])), grasp_u=0.5 * b["head"] - GRASP_IN,
                    resized=True)
    return info


def plan_insert(q0, info: dict, fixture):
    """From a closed grasp (gripper at q0, just lifted): carry, re-orient head-up, insert into the bore, release,
    retreat. Returns waypoints or None."""
    bore = info["bore"]; b = BOLTS[bore]
    cx, cy = bore_xy(fixture, bore)
    fyaw = fixture[2]
    d = info["d"]
    below = info["grasp_u"] + b["length"]                      # grasp point above the tip
    # grasp-point heights: pre-insert (tip above the top), release (pad bottom just above the top)
    z_pre = BLOCK_TOP_Z + PRE_TIP + below
    z_rel = min(BLOCK_TOP_Z + PAD_CLEAR + PAD_HALF, z_pre)
    z_high = max(CARRY_Z, z_pre)
    q = np.asarray(q0, float)
    T = geom.gripperframe(q)
    up = motion.cart_path(q, list(T[:2, 3]) + [z_high], T[:3, :3])
    if up is None:
        return None
    q = up[-1] if up else q
    for dpsi in DPSI_DEG:
        psi = fyaw + math.radians(dpsi)
        a = np.array([math.cos(psi), math.sin(psi), 0.0])      # approach (horizontal)
        x = np.array([0.0, 0.0, info["sigma"]])                # head (along sigma * x) points up
        R = np.column_stack([x, np.cross(a, x), a])
        P = lambda z: np.array([cx, cy, z]) - d * a           # gripperframe for a grasp point at (cx, cy, z)
        for qh in _final_qs(q, P(z_high), R):
            chain = _chain(q, qh, P, R, z_high, z_pre, z_rel)
            if chain is None:
                continue
            carry, down, ins, ret = chain
            info["dpsi"] = dpsi
            qr = (ins or down or carry)[-1]
            out = [(p, 0.0) for p in up + carry + down + ins]
            _hold(out, qr, SETTLE_STEPS, 0.0)
            _hold(out, qr, OPEN_STEPS, 1.0)
            out += [(p, 1.0) for p in ret]
            return out
    return None


def _chain(q, qh, P, R, z_high, z_pre, z_rel):
    """carry (joint move to qh), down to the pre-insert height, slow insert, retreat up; None if any part is unsafe."""
    ok = lambda path: path is not None and all(_safe(p) for p in path)
    carry = _joint_move_safe(q, qh)
    if carry is None:
        return None
    down = motion.cart_path(qh, P(z_pre), R) if z_pre < z_high else []
    if not ok(down):
        return None
    ins = motion.cart_path(down[-1] if down else qh, P(z_rel), R, step=INSERT_STEP)
    if not ok(ins):
        return None
    ret = motion.cart_path((ins or down or [qh])[-1], P(z_rel + 0.10), R)
    if not ok(ret):
        return None
    return carry, down, ins, ret


def plan(q0, det: dict, fixture, bore: str | None = None):
    """Both halves at once (no grasp check in between): [grasp segment, insert segment] or None."""
    g = plan_grasp(q0, det, bore)
    if g is None:
        return None
    path, info = g
    ins = plan_insert(path[-1][0], info, fixture)
    if ins is None:
        return None
    return [path, ins]
