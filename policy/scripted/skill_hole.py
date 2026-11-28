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
RELEASE_TIP_DEPTH = 0.004  # bolt tip this far below the block top (inside the 8 mm mouth chamfer) at release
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


def _lying_tilt(bore: str) -> float:
    """A lying bolt rests on a head flat and its shank tip, so its axis dips toward the tip by this much; the pads
    keep that tilt. (M16 4.2, M24 4.4, M30 4.2 deg)"""
    b = BOLTS[bore]
    return math.atan2(0.5 * (b["af"] - b["d"]), b["length"] + 0.5 * b["head"])


def _ry(t: float) -> np.ndarray:
    c, s_ = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])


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
    # release with the tip just inside the 8 mm chamfer: held rigidly, a tip a few mm off the axis catches on the
    # chamfer and the pads slide off the head; let go, the chamfer centres the falling bolt
    z_rel = max(BLOCK_TOP_Z - RELEASE_TIP_DEPTH + below, BLOCK_TOP_Z + PAD_CLEAR + PAD_HALF)
    z_rel = min(z_rel, z_pre)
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
        R = np.column_stack([x, np.cross(a, x), a]) @ _ry(-info["sigma"] * _lying_tilt(bore))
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


def tip_from_probes(info: dict, step: float = PROBE_STEP):
    """After closing on the shank at xy - step*h and on nothing at xy (h: the believed head direction), the shank's
    end lies under the trailing half of the pads between the two: return that end point (the TIP: the head is the
    other way). Pads span +-PAD_HALF along the bolt around the grasp point."""
    h = np.array([math.cos(info["head_yaw"]), math.sin(info["head_yaw"])])
    last = np.asarray(info["xy"], float)
    return last - h * (0.5 * step + PAD_HALF)


def det_from_tip(tip, head_yaw: float, bore: str, base: dict) -> dict:
    """A synthetic detection whose head end is a bolt length from `tip` along head_yaw."""
    b = BOLTS[bore]
    h = np.array([math.cos(head_yaw), math.sin(head_yaw)])
    head_end = np.asarray(tip, float) + h * (b["length"] + b["head"])
    d = dict(base)
    d.update(head_yaw=float(head_yaw), head_end=head_end.tolist(), tail_end=list(map(float, tip)),
             xy=(0.5 * (head_end + np.asarray(tip))).tolist())
    return d


# ===================================================================== policy-side runner
# run(policy, goal, obs, joints) is the SEAT_SKILLS entry for bore_m16 / bore_m24 / bore_m30. It drives the policy
# through its own little state machine: the policy only needs a generic phase "skill" that calls
# policy.skill.step(obs, joints, grip) whenever its queue is empty.

MAX_TRIES = 3
AXIS_AGREE = math.radians(25)      # close-up vs survey long axis: beyond this the close-up blob is not trusted
WIDE_SLACK = 0.006                 # closed wider than the head + this: not a clean grasp across the bolt


def _rgb(obs):
    import base64, io
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(obs["images"]["wrist"]))) as im:
        return np.asarray(im.convert("RGB"))


def _axis_diff(a: float, b: float) -> float:
    d = abs(_wrap(a - b)) % math.pi
    return min(d, math.pi - d)


NEAR_FIXTURE = 0.03     # a detected bolt centre this close to the fixture footprint is not lying free
_HALF_FOOT = (0.125, 0.115)


def fixture_gap(fixture, xy) -> float:
    """Distance from a base-frame xy point to the fixture's footprint rectangle (0 inside)."""
    fx, fy, fyaw = fixture
    c, s_ = math.cos(fyaw), math.sin(fyaw)
    dx, dy = xy[0] - fx, xy[1] - fy
    lx, ly = c * dx + s_ * dy, -s_ * dx + c * dy
    return math.hypot(max(abs(lx) - _HALF_FOOT[0], 0.0), max(abs(ly) - _HALF_FOOT[1], 0.0))


class HoleRun:
    """One bolt -> bore goal. States: look (close-up) -> grasp -> check (head / shank / nothing, probes) -> insert."""

    def __init__(self, policy, goal: dict, trust_seat: bool = True):
        self.p = policy
        self.det = dict(goal["part"])
        self.bore = goal.get("seat") or bore_for(self.det)
        self.trust_seat = trust_seat
        self.state = "start"
        self.info = None
        self.look_q = None

    def say(self, msg):
        self.p._say(f"hole skill: {msg}")

    def _tries(self) -> int:
        k = getattr(self.p, "_hole_tries", None)
        return k[1] if k and k[0] == self.p.episode else 0

    def _count_try(self):
        self.p._hole_tries = (self.p.episode, self._tries() + 1)

    def push(self, path):
        for q, g in path:
            self.p.queue.append((np.asarray(q, float), g))
        if path:
            self.p.gripper = path[-1][1]

    def _back_to_survey(self, why: str):
        from . import perception
        self.say(why)
        self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
        self.p.phase = "survey" if self._tries() < MAX_TRIES else "done"
        self.p.skill = None

    def _finish(self):
        """Bolt released over its bore: count it and go back to the survey for the next goal (if the policy plans
        several), else done."""
        if hasattr(self.p, "placed"):
            self.p.placed += 1
        self.p.phase = "survey" if getattr(self.p, "n_goals", None) else "done"
        self.p.skill = None

    def start(self, obs, joints) -> bool:
        if self._tries() >= MAX_TRIES:
            self.say("out of tries"); self.p.phase = "done"; self.p.skill = None; return True
        gap = fixture_gap(self.p.fixture, self.det["xy"])
        if gap < NEAR_FIXTURE:     # a bolt leaning on its head against the block: not a lying bolt; decline
            self.say(f"bolt {gap * 1000:.0f} mm from the fixture (leaning / standing?): not handled here")
            return False
        look = inspect_path(self.p._last_q(), self.det["xy"])
        self.p.phase = "skill"; self.p.skill = self
        if look is None:
            self._grasp(self.det); return True
        self.push([(q, 1.0) for q in look]); self.p._hold(4, 1.0)
        self.look_q = look[-1]
        self.state = "look"
        return True

    def step(self, obs, joints, grip):
        getattr(self, "_" + self.state)(obs, joints, grip)

    def _look(self, obs, joints, grip):
        from . import perception
        if np.abs(joints - self.look_q).max() > 0.01:
            self.p._hold(3); return
        t0 = self.det
        dets = perception.detect_parts(_rgb(obs), joints, local=True)
        near = [d for d in dets if math.dist(d["xy"], t0["xy"]) < 0.05 and d["length"] > 0.02]
        t = dict(max(near, key=lambda d: d["pixels"])) if near else dict(t0)
        why = "found" if near else "missed"
        # the arm's shadow falls on the close-up more than on the survey: when the two disagree on the axis, keep
        # the look that saw more of the bolt (the close-up only if clearly longer)
        if near and _axis_diff(t["axis_yaw"], t0["axis_yaw"]) > AXIS_AGREE and t["length"] < 1.1 * t0["length"]:
            t, why = dict(t0), "disagreed with the survey on the axis; using the survey"
        # shadows and the finger mask only ever cut a footprint short: the longer look is nearer the truth
        t["length"] = max(t["length"], t0.get("length", 0.0))
        self.say(f"close-up {why}: {[round(v, 3) for v in t['xy']]} len {t['length']:.3f} "
                 f"head {math.degrees(t['head_yaw']):.0f} deg (survey {math.degrees(t0['head_yaw']):.0f})")
        if not self.trust_seat:
            self.bore = bore_for(t)
        self.det = t
        self._grasp(t)

    def _grasp(self, det, head_flip: bool = False):
        g = plan_grasp(self.p._last_q(), det, self.bore, head_flip=head_flip)
        self.say(f"bolt {[round(v, 3) for v in det['xy']]} -> {self.bore}; head {math.degrees(det['head_yaw']):.0f} deg"
                 f"; grasp plan {'ok' if g else 'FAILED'}")
        if g is None:
            self._back_to_survey("no grasp plan"); self._count_try(); return
        path, self.info = g
        self._count_try()
        self.push(path)
        self.state = "check"

    def _release_and_survey(self, why):
        self.push(plan_release(self.p._last_q(), self.info))
        self._back_to_survey(why)

    def _check(self, obs, joints, grip):
        info, b = self.info, BOLTS[self.info["bore"]]
        w = grip_width(grip)
        head = head_in_grip(grip, info["bore"])
        self.say(f"gripper {grip:.3f} (~{w * 1000:.0f} mm) after closing; head in grip: {head}, probes {info['probes']}")
        widest = b["af"] if self.trust_seat else BOLTS["bore_m30"]["af"]   # untrusted size: a bigger head may come
        if w > widest + WIDE_SLACK:
            self._release_and_survey("closed wider than the head: not across the bolt; looking again"); return
        if head is False and info["probes"] < 2:
            probe = plan_probe(self.p._last_q(), info)
            if probe is not None:
                self.say("closed on the shank; probing toward the head")
                self.push(probe); return
        if head is None and info["probes"] > 0:
            # shank, then nothing one probe further: the shank ends there, so that end is the tip
            tip = tip_from_probes(info)
            hd = _wrap(info["head_yaw"] + math.pi)
            det = det_from_tip(tip, hd, info["bore"], self.det)
            self.push(plan_release(self.p._last_q(), info))
            self.say(f"the shank ends at {np.round(tip, 3).tolist()}: the head is the other way; re-grasping there")
            self.det = det
            if self._tries() < MAX_TRIES + 1:
                self._grasp(det); return
        if head is not True:
            self._release_and_survey("no head in the grip; looking again"); return
        was = info["bore"]
        size_from_grip(info, grip)
        if info["bore"] != was:
            if self.trust_seat:     # the goal asked for `was`: holding another size means the wrong bolt (a decoy?)
                new, info["bore"] = info["bore"], was
                self._release_and_survey(f"the head in the grip fits {new}, not the goal's {was}; looking again")
                return
            self.say(f"the head in the grip is a {info['bore'][-3:]} head, not {was[-3:]}: going to {info['bore']}")
        ins = plan_insert(self.p._last_q(), info, self.p.fixture)
        if ins is None:
            self._release_and_survey("insert plan failed"); return
        from . import perception
        self.push(ins)
        self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
        self.state = "done"

    def _done(self, obs, joints, grip):
        self.say(f"bolt released over {self.info['bore']}")
        self._finish()


def run(policy, goal: dict, obs, joints, trust_seat: bool = True) -> bool:
    """SEAT_SKILLS entry for bore_m16 / bore_m24 / bore_m30. goal = {part: survey detection, seat, kind, size}.
    Queues motion on `policy` and sets policy.phase = "skill" (policy.skill = the runner). Returns False, touching
    nothing, when it declines (a bolt against the fixture: leaning on its head, not lying) - fall back then."""
    return HoleRun(policy, goal, trust_seat).start(obs, joints)
