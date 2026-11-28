"""bolt_and_nut_to_fixture: the smaller bolt head-up into its bore, the nut flats-aligned into its hex pocket.
The larger bolt is a decoy and is never touched."""
from __future__ import annotations

import math

import numpy as np

from .arm import PAD_OFFSET, Arm, rot_topdown, wrap
from .tray import CARRY_Z, TABLE_PAD_CLEAR, _yaw_choice, lowest_tip_z

GRASP_TOWARD_HEAD = 0.35  # grasp point from the bolt's centre of mass toward its bearing face (0..1)
LAY_TILT = math.radians(65)
LAY_PRECLOSE = 0.3  # gripper command while reaching a standing bolt (1 = fully open, 140 mm)
TOPPLE_BELOW_TOP = 0.004  # sweep this far below the top, so a squat part tips instead of sliding
NUT_TOPPLE_BELOW_TOP = -0.042  # closed fingers reach ~4 cm below the open-pad height: aim this 'above' an on-edge nut
FIX_CARRY_Z = 0.32  # gripperframe height for transfers over the fixture block (top at ~0.115)
GRASP_PAD_CLEAR = TABLE_PAD_CLEAR + 0.014


def _pose(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def _grip_pose(arm: Arm) -> np.ndarray:
    p, R = arm.fk(arm.target)
    return _pose(R, p)


def _rot_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Smallest rotation taking unit vector a to unit vector b."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    v, c = np.cross(a, b), float(np.dot(a, b))
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def _yaw_R(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _pick_topdown(env, arm: Arm, name: str, yaw: float, xy: np.ndarray) -> bool:
    rot = rot_topdown(yaw)
    zmin = lowest_tip_z(arm, xy, rot)
    if zmin is None:
        return False
    ok = arm.cart_move(np.array([*xy, CARRY_Z]), rot, speed=0.8)
    if arm.gripper < 1.0:
        arm.hold(8, gripper=1.0)
    ok = ok and arm.recovery_miss(xy, zmin + GRASP_PAD_CLEAR, rot)
    ok = ok and arm.cart_move(np.array([*xy, zmin + GRASP_PAD_CLEAR]), rot, speed=0.3)
    if not ok:
        return False
    arm.hold(3)
    arm.close_on_part()
    if name not in env._contact_parts():
        return False
    arm.held_part = name
    carry_z = FIX_CARRY_Z
    if arm.v3:
        carry_z = max(carry_z, arm.required_transfer_z(rot, name))
    return arm.cart_move(np.array([*xy, carry_z]), rot, speed=0.3) and name in env._contact_parts()


def grasp_reachable(env, arm: Arm, name: str) -> bool:
    part = env.task.part(name).part
    p, R = env.part_pose(name)
    if part.shape == "nut":
        _, r0 = arm.fk(arm.target)
        head0 = math.atan2(r0[1, 1], r0[0, 1])
        yaw = _yaw_choice(math.atan2(R[1, 0], R[0, 0]), head0)
        rot = rot_topdown(yaw)
        zmin = lowest_tip_z(arm, p[:2], rot)
        if zmin is None:
            return False
        q = arm.ik(np.array([*p[:2], zmin + TABLE_PAD_CLEAR]), rot, arm.target)
        return (q is not None and not arm.collisions(q)
                and arm.gripper_reaches_part_surface(name))

    pts = env.bolt_points(name)
    if abs(pts["axis"][2]) > 0.5:
        up, low = (pts["tip"], pts["head"]) if pts["tip"][2] > pts["head"][2] else (pts["head"], pts["tip"])
        d = (low - up) / np.linalg.norm(low - up)
        gxy = (up + d * (0.015 / max(-d[2], 0.3)))[:2]
        pad_z = float(up[2]) - 0.015
        _, r0 = arm.fk(arm.target)
        head0 = math.atan2(r0[1, 1], r0[0, 1])
        for yaw0 in np.linspace(0, math.pi, 8, endpoint=False):
            rot = rot_topdown(_yaw_choice(head0 + yaw0, head0))
            zmin = lowest_tip_z(arm, gxy, rot)
            q = (arm.ik(np.array([*gxy, max(pad_z + PAD_OFFSET, zmin + TABLE_PAD_CLEAR)]),
                        rot, arm.target, iters=400) if zmin is not None else None)
            if q is not None and not arm.collisions(q) and arm.gripper_reaches_part_surface(name):
                return True
        return False

    axis = pts["axis"]
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    yaw = _yaw_choice(math.atan2(axis[1], axis[0]) + math.pi / 2, head0)
    com = pts["centre"] + axis * float(part.com[0])
    grasp = com + (pts["under_head"] - com) * GRASP_TOWARD_HEAD
    rot = rot_topdown(yaw)
    zmin = lowest_tip_z(arm, grasp[:2], rot)
    if zmin is None:
        return False
    q = arm.ik(np.array([*grasp[:2], zmin + TABLE_PAD_CLEAR]), rot, arm.target, iters=400)
    return (q is not None and not arm.collisions(q)
            and arm.gripper_reaches_part_surface(name))


def topple(env, arm: Arm, name: str, height: float, at: np.ndarray | None = None,
           prefer: np.ndarray | None = None, axial: bool = False, below_top: float = TOPPLE_BELOW_TOP) -> bool:
    """Knock a standing bolt or an on-edge nut flat: closed fingers sweep through its top (at `at`, default its
    centre), preferably along `prefer` (default away from the fixture), along the first heading whose start pose
    is collision-free."""
    p, _ = env.part_pose(name)
    if at is not None:
        p = np.array([at[0], at[1], p[2]])
    if prefer is None:
        block = np.mean([st.xy for k, st in env.seats.items() if k != "tray"], axis=0)
        prefer = p[:2] - block
    away = np.asarray(prefer[:2], dtype=float)
    away = away / (np.linalg.norm(away) + 1e-9)
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    z = max(height - below_top, 0.035) + PAD_OFFSET
    dirs = [np.array([math.cos(t), math.sin(t)]) for t in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
    if axial:  # an on-edge disc rolls unless pushed across its faces
        dirs = [d for d in dirs if abs(float(d @ away)) > math.cos(math.radians(31))]
    dirs.sort(key=lambda d: -float(d @ away))
    for d in dirs:
        rot = rot_topdown(_yaw_choice(math.atan2(d[1], d[0]), head0))
        start, end = p[:2] - d * 0.07, p[:2] + d * 0.06
        q = arm.ik(np.array([*start, z]), rot, arm.target, iters=400)
        if q is None or arm.collisions(q):
            continue
        q2 = arm.ik(np.array([*end, z]), rot, q, iters=400)
        if q2 is None or arm.collisions(q2):
            continue
        ok = arm.cart_move(np.array([*start, CARRY_Z]), rot, speed=0.8)
        arm.hold(6, gripper=0.0)
        ok = ok and arm.cart_move(np.array([*start, z]), rot, speed=0.3)
        ok = ok and arm.cart_move(np.array([*end, z]), rot, speed=0.15)
        ok = ok and arm.cart_move(np.array([*end, CARRY_Z]), rot, speed=0.4)
        arm.hold(15, gripper=1.0)
        return ok
    return False


def lay_down(env, arm: Arm, name: str) -> bool:
    """Lay a standing/leaning bolt flat: grasp its upper end top-down, lift, tilt it LAY_TILT about the axis the
    fingers hold rigidly, lower until its low end is ~1 cm above the table and let go."""
    pts = env.bolt_points(name)
    up, low = (pts["tip"], pts["head"]) if pts["tip"][2] > pts["head"][2] else (pts["head"], pts["tip"])
    d = (low - up) / np.linalg.norm(low - up)
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    pad_z = float(up[2]) - 0.015
    gxy = (up + d * (0.015 / max(-d[2], 0.3)))[:2]  # the shank's xy at pad height (it may lean)
    # Such bolts usually lean on the fixture block: pre-close the fingers so they fit beside it.
    if not arm.cart_move(np.array([*gxy, CARRY_Z]), rot_topdown(head0), speed=0.8):
        return False
    arm.hold(12, gripper=LAY_PRECLOSE)
    best = None
    for yaw in np.linspace(0, math.pi, 8, endpoint=False):
        r = rot_topdown(_yaw_choice(head0 + yaw, head0))
        zm = lowest_tip_z(arm, gxy, r)
        if zm is not None and (best is None or zm < best[0] - 1e-3):
            best = (zm, r)
    if best is None:
        return False
    zmin, rot = best
    z = max(pad_z + PAD_OFFSET, zmin + TABLE_PAD_CLEAR)
    ok = arm.cart_move(np.array([*gxy, CARRY_Z]), rot, speed=0.8)
    ok = ok and arm.recovery_miss(gxy, z, rot)
    ok = ok and arm.cart_move(np.array([*gxy, z]), rot, speed=0.3)
    if not ok:
        return False
    arm.close_on_part()
    if not arm.cart_move(np.array([*gxy, z + 0.08]), rot, speed=0.3) or name not in env._contact_parts():
        return False
    arm.held_part = name
    pb, Rbm = env.part_pose(name)
    G = _grip_pose(arm)
    T_gb = np.linalg.inv(G) @ _pose(Rbm, pb)
    now = env.bolt_points(name)
    ends_local = [np.linalg.inv(_pose(Rbm, pb)) @ np.array([*now[k], 1.0]) for k in ("tip", "head")]
    for sign in (1.0, -1.0):
        R_t = _axis_R(G[:3, 0], sign * LAY_TILT) @ G[:3, :3]
        Gt = _pose(R_t, G[:3, 3])
        Tb = Gt @ T_gb
        lowest = min(float((Tb @ e)[2]) for e in ends_local)
        Gt[2, 3] += 0.012 - lowest
        q = arm.ik(Gt[:3, 3], Gt[:3, :3], arm.target, iters=400)
        if q is None or arm.collisions(q):
            continue
        mid = Gt.copy()
        mid[2, 3] += 0.06
        if not (arm.cart_move(mid[:3, 3], mid[:3, :3], speed=0.4, turn=0.6)
                and arm.cart_move(Gt[:3, 3], Gt[:3, :3], speed=0.1)):
            return False
        arm.hold(10, gripper=1.0)
        arm.held_part = None
        ok = arm.cart_move(mid[:3, 3], mid[:3, :3], speed=0.3)
        ok = ok and arm.cart_move(np.array([*Gt[:2, 3], CARRY_Z]), rot, speed=0.5, turn=0.8)
        arm.hold(15)
        return ok
    return False


def _axis_R(axis: np.ndarray, ang: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K


def place_nut(env, arm: Arm, name: str, seat_id: str) -> bool:
    seat = env.seats[seat_id]
    part = next(t for t in env.task.parts if t.name == name).part
    p, R = env.part_pose(name)
    if abs(R[2, 2]) < math.cos(math.radians(20)):
        block = np.mean([st.xy for k, st in env.seats.items() if k != "tray"], axis=0)
        ax = R[:2, 2] / (np.linalg.norm(R[:2, 2]) + 1e-9)
        ax = ax if float(ax @ (p[:2] - block)) >= 0 else -ax
        if not topple(env, arm, name, float(p[2]) + 0.5 * part.across_flats, prefer=ax, axial=True,
                      below_top=NUT_TOPPLE_BELOW_TOP):
            return False
        p, R = env.part_pose(name)
        if abs(R[2, 2]) < math.cos(math.radians(20)):
            return False
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    body_yaw = math.atan2(R[1, 0], R[0, 0])  # flats face body ±x: close the fingers along it
    yaw = _yaw_choice(body_yaw, head0)
    if not _pick_topdown(env, arm, name, yaw, p[:2]):
        return False
    # Rigid in hand: carry so that the nut's pose matches the seated pose, up to the hex's 60° symmetry.
    arm.hold(3)
    pn, Rn = env.part_pose(name)
    T_gb = np.linalg.inv(_grip_pose(arm)) @ _pose(Rn, pn)
    cur = math.atan2(Rn[1, 0], Rn[0, 0])
    want = seat.flat_normal_yaw - math.pi / 2 + math.pi / 6
    d = (want - cur + math.pi / 6) % (math.pi / 3) - math.pi / 6
    Rb = _yaw_R(d) @ Rn
    Rb = _rot_between(Rb[:, 2] * np.sign(Rb[2, 2]), np.array([0, 0, 1.0])) @ Rb  # level it
    for index, (z_bottom, speed) in enumerate(
            ((seat.top_z + 0.10, 0.8), (seat.top_z + 0.012, 0.25), (seat.top_z + 0.004, 0.05))):
        Tg = _pose(Rb, np.array([seat.xy[0], seat.xy[1], z_bottom + 0.5 * part.thickness])) @ np.linalg.inv(T_gb)
        move = arm.cart_transfer if arm.v3 and index == 0 else arm.cart_move
        if not move(Tg[:3, 3], Tg[:3, :3], speed=speed):
            return False
    arm.hold(10, gripper=1.0)
    arm.held_part = None
    g = _grip_pose(arm)
    return arm.cart_move(g[:3, 3] + np.array([0, 0, 0.12]), g[:3, :3], speed=0.3)


def place_bolt(env, arm: Arm, name: str, seat_id: str) -> bool:
    """Grasp the lying bolt across its shank near the head, turn the tool so the bolt hangs head-up,
    put its tip ~1 cm into the bore and let it slide down until the head seats."""
    seat = env.seats[seat_id]
    pts = env.bolt_points(name)
    axis = pts["axis"]
    if abs(axis[2]) > 0.5:
        # Standing or leaning: push its upper end over in the direction it leans; else lift and lay it down.
        up, low = (pts["tip"], pts["head"]) if pts["tip"][2] > pts["head"][2] else (pts["head"], pts["tip"])
        lean = up[:2] - low[:2]
        if np.linalg.norm(lean) < 0.005:
            lean = None
        topple(env, arm, name, float(up[2]), at=up[:2], prefer=lean)
        pts = env.bolt_points(name)
        if abs(pts["axis"][2]) > 0.5 and not lay_down(env, arm, name):
            return False
        pts = env.bolt_points(name)
        axis = pts["axis"]
        if abs(axis[2]) > 0.5:
            return False
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    yaw = _yaw_choice(math.atan2(axis[1], axis[0]) + math.pi / 2, head0)
    com = pts["centre"] + axis * float(env.task.part(name).part.com[0])
    grasp = com + (pts["under_head"] - com) * GRASP_TOWARD_HEAD
    if not _pick_topdown(env, arm, name, yaw, grasp[:2]) or name not in env._contact_parts():
        return False
    pb, Rb0 = env.part_pose(name)
    T_gb = np.linalg.inv(_grip_pose(arm)) @ _pose(Rb0, pb)
    tip_local = np.linalg.inv(_pose(Rb0, pb)) @ np.array([*env.bolt_points(name)["tip"], 1.0])
    Rb = _rot_between(Rb0[:, 0], np.array([0, 0, 1.0])) @ Rb0  # head straight up
    best = None
    for turn in np.linspace(-math.pi, math.pi, 13)[:-1]:  # free yaw about the vertical bolt: pick a reachable one
        Rbt = _yaw_R(turn) @ Rb
        tip_off = Rbt @ tip_local[:3]
        poses = []
        for tip_z in (seat.top_z + 0.06, seat.top_z + 0.01, seat.top_z - 0.012):
            pos = np.array([seat.xy[0], seat.xy[1], tip_z]) - tip_off
            poses.append(_pose(Rbt, pos) @ np.linalg.inv(T_gb))
        q = arm.ik(poses[-1][:3, 3], poses[-1][:3, :3], arm.target, iters=400)
        if q is None or arm.collisions(q):
            continue
        cost = float(np.abs(q - arm.target).sum())
        if best is None or cost < best[0]:
            best = (cost, poses)
    if best is None:
        return False
    poses = best[1]
    high = poses[0].copy()
    high[2, 3] = max(high[2, 3], FIX_CARRY_Z)
    move = arm.cart_transfer if arm.v3 else arm.cart_move
    if not move(high[:3, 3], high[:3, :3], speed=0.5, turn=0.5):
        return False
    seat_tcp_xy = high[:2, 3].copy()
    if arm.v3:
        for _ in range(2):
            arm.hold(3)
            pb, Rbm = env.part_pose(name)
            T_gb = np.linalg.inv(_grip_pose(arm)) @ _pose(Rbm, pb)
            Rt = _rot_between(Rbm[:, 0], np.array([0, 0, 1.0])) @ Rbm
            tip = env.bolt_points(name)["tip"]
            if np.linalg.norm(tip[:2] - seat.xy) <= 0.001:
                seat_tcp_xy = arm.fk(arm.target)[0][:2]
                break
            tip_z = max(float(tip[2]), seat.top_z + 0.10)
            for _ in range(2):
                pos = np.array([seat.xy[0], seat.xy[1], tip_z]) - Rt @ tip_local[:3]
                aligned = _pose(Rt, pos) @ np.linalg.inv(T_gb)
                required_z = arm.required_transfer_z(Rt, name, 0.10)
                if aligned[2, 3] >= required_z:
                    break
                tip_z += required_z - aligned[2, 3]
            if not arm.cart_transfer(aligned[:3, 3], aligned[:3, :3], speed=0.3, turn=0.5):
                return False
            seat_tcp_xy = aligned[:2, 3].copy()
    # The bolt can pivot in the fingers while the tool turns: re-measure it (planning only) before each stage.
    for tip_z, speed in ((seat.top_z + 0.06, 0.4), (seat.top_z + 0.01, 0.15), (seat.top_z + 0.01, 0.1),
                         (seat.top_z - 0.012, 0.05)):
        arm.hold(3)
        pb, Rbm = env.part_pose(name)
        if name not in env._contact_parts() or Rbm[2, 0] < math.cos(math.radians(15)):
            return False  # dropped or pivoted too far in the fingers
        T_gb = np.linalg.inv(_grip_pose(arm)) @ _pose(Rbm, pb)
        Rt = _rot_between(Rbm[:, 0], np.array([0, 0, 1.0])) @ Rbm
        pos = np.array([seat.xy[0], seat.xy[1], tip_z]) - Rt @ tip_local[:3]
        T = _pose(Rt, pos) @ np.linalg.inv(T_gb)
        if arm.v3:
            T[:2, 3] = seat_tcp_xy
        if not arm.cart_move(T[:3, 3], T[:3, :3], speed=speed, turn=0.5):
            return False
    arm.hold(10, gripper=1.0)
    arm.held_part = None
    g = _grip_pose(arm)
    if arm.v3:
        return arm.cart_move(g[:3, 3] + np.array([0, 0, 0.15]), g[:3, :3], speed=0.3)
    back = g[:3, 3] - g[:3, 2] * 0.08 + np.array([0, 0, 0.03])
    ok = arm.cart_move(back, g[:3, :3], speed=0.2)
    return ok and arm.cart_move(back + np.array([0, 0, 0.15]), g[:3, :3], speed=0.3)


def run(env, arm: Arm) -> bool:
    goals = {g.part: g.seat for g in env.task.goals}
    bolt = next(n for n in goals if env.task.part(n).part.shape == "bolt")
    nut = next(n for n in goals if env.task.part(n).part.shape == "nut")
    home = arm.target.copy()
    placements = [(place_bolt, bolt), (place_nut, nut)]
    if arm.order == "nut_first":
        placements.reverse()
    for place, name in placements:
        if not place(env, arm, name, goals[name]):
            return False
        arm.joint_move(home)
        arm.hold(5)
        arm.checkpoint_placement()
    return True
