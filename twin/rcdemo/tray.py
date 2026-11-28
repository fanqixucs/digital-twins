"""bolt_to_tray: pick the one part on the table and leave it lying in the tray."""
from __future__ import annotations

import math

import numpy as np

from .arm import PAD_OFFSET, Arm, expmap, rot_topdown, wrap

CARRY_Z = 0.25  # gripperframe height for transfers
TABLE_PAD_CLEAR = 0.004  # open pads this far above the lowest collision-free height when grasping
STANDING_AZ = 0.5  # |bolt axis . z| above this: bolt stands/leans, otherwise it lies


def _yaw_choice(yaw: float, ref: float) -> float:
    return min((yaw, yaw + math.pi), key=lambda v: abs(wrap(v - ref)))


def lowest_tip_z(arm: Arm, xy: np.ndarray, rot: np.ndarray, top: float = 0.30) -> float | None:
    """Lowest gripperframe height above xy with open fingers clear of the table and fixture."""
    best, q = None, arm.target
    for z in np.arange(top, 0.0, -0.002):
        qi = arm.ik(np.array([xy[0], xy[1], z]), rot, q, iters=400)
        if qi is None or arm.collisions(qi):
            break
        best, q = float(z), qi
    return best


def bolt_ends(env, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """(lower end, upper end, length) of a bolt along its axis, from its collider extents."""
    p, R = env.part_pose(name)
    a = R[:, 0]
    cols = env.task.parts[[tp.name for tp in env.task.parts].index(name)].part.colliders
    lo = min(c.pos[0] - c.half for c in cols)
    hi = max(c.pos[0] + c.half for c in cols)
    e1, e2 = p + a * lo, p + a * hi
    return (e1, e2, hi - lo) if e1[2] < e2[2] else (e2, e1, hi - lo)


def grasp_parameters(env, arm: Arm, name: str | None = None) -> dict | None:
    tp = env.task.parts[0] if name is None else next(t for t in env.task.parts if t.name == name)
    name, part = tp.name, tp.part
    p, R = env.part_pose(name)
    _, r0 = arm.fk(arm.target)
    head0 = math.atan2(r0[1, 1], r0[0, 1])
    tray = env.seats["tray"]
    c = tray.world((0.0, 0.0))
    tdir = tray.world((0.0, 1.0)) - c
    tdir = tdir / np.linalg.norm(tdir)
    tray_yaw = math.atan2(tdir[1], tdir[0])
    standing = part.shape == "bolt" and abs(R[2, 0]) > STANDING_AZ

    if part.shape == "bolt" and not standing:
        axis = R[:, 0]
        yaw = _yaw_choice(math.atan2(axis[1], axis[0]) + math.pi / 2, head0)
        grasp_xy = p[:2] - 0.005 * axis[:2]
    elif standing:
        yaw = head0
        low, up, _ = bolt_ends(env, name)
        if np.linalg.norm(R[:2, 0]) > 0.1:
            yaw = _yaw_choice(math.atan2(R[1, 0], R[0, 0]) + math.pi / 2, head0)
        grasp_xy = (up - 0.02 * (up - low) / np.linalg.norm(up - low))[:2]
    else:
        yaw = head0
        grasp_xy = p[:2]
    rot = rot_topdown(yaw)

    if standing:
        grasp_pad_z = float(up[2]) - 0.022
        z_grasp = grasp_pad_z + PAD_OFFSET
        zmin = lowest_tip_z(arm, grasp_xy, rot)
        if zmin is None:
            return None
        z_grasp = max(z_grasp, zmin + TABLE_PAD_CLEAR)
    else:
        zmin = lowest_tip_z(arm, grasp_xy, rot)
        if zmin is None:
            return None
        z_grasp = zmin + TABLE_PAD_CLEAR
    return {"name": name, "part": part, "standing": standing, "yaw": yaw, "rot": rot,
            "grasp_xy": grasp_xy, "z_grasp": z_grasp, "tray": tray, "c": c,
            "tray_yaw": tray_yaw, "tdir": tdir}


def grasp_reachable(env, arm: Arm, name: str) -> bool:
    grasp = grasp_parameters(env, arm, name)
    if grasp is None:
        return False
    q = arm.ik(np.array([*grasp["grasp_xy"], grasp["z_grasp"]]), grasp["rot"], arm.target, iters=400)
    return (q is not None and not arm.collisions(q)
            and arm.gripper_reaches_part_surface(name))


def _placement_candidates(tray, centre: np.ndarray, part) -> list[np.ndarray]:
    centre_local = tray.local(centre[:2])
    fixture_local = tray.local(np.array([tray.pose.x, tray.pose.y]))
    away = -fixture_local
    primary = int(np.argmax(np.abs(away)))
    width = 0.5 * max(float(getattr(part, key, 0.0))
                      for key in ("diameter", "across_flats", "outer_diameter", "head_diameter"))
    half_extent = np.array([width, width])
    if part.shape == "bolt":
        half_extent[1] = 0.5 * float(part.length)
    bounds = np.maximum(0.0, np.asarray(tray.half) - half_extent - 0.005)
    secondary = 1 - primary
    primary_values = np.linspace(-bounds[primary], bounds[primary], 7) if bounds[primary] else [0.0]
    secondary_bound = min(0.02, bounds[secondary])
    secondary_values = (-secondary_bound, 0.0, secondary_bound) if secondary_bound else (0.0,)
    candidates = []
    for a in primary_values:
        for b in secondary_values:
            local = centre_local.copy()
            local[primary] += a
            local[secondary] += b
            candidates.append(tray.world(np.clip(local, -bounds, bounds)))
    return sorted(candidates, key=lambda xy: np.linalg.norm(xy - centre[:2]))


def _safe_release_height(arm: Arm, xy: np.ndarray, approach_z: float, release_z: float,
                         rot: np.ndarray, retreat_z: float | None = None,
                         retreat_speed: float = 0.2) -> float | None:
    steps = max(0, math.ceil((approach_z - release_z) / 0.01))
    for i in range(steps + 1):
        z = min(approach_z, release_z + i * 0.01)
        q_start = arm.target
        descent = arm.cart_waypoints(np.array([xy[0], xy[1], z]), rot, speed=0.25,
                                     check=True, q_start=q_start, clearance=0.04)
        if descent is None:
            continue
        if retreat_z is not None:
            q_release = descent[-1] if descent else q_start
            current_gripper = arm.env.data.qpos[arm.gripper_qpos_adr].copy()
            arm.env.data.qpos[arm.gripper_qpos_adr] = arm.predict_gripper_qpos(1.0, 10)
            try:
                ascent = arm.cart_waypoints(
                    np.array([xy[0], xy[1], retreat_z]), rot, speed=retreat_speed,
                    check=True, q_start=q_release, clearance=0.04
                )
            finally:
                arm.env.data.qpos[arm.gripper_qpos_adr] = current_gripper
            if ascent is None:
                continue
        return float(z)
    return None


def _release_standing(env, arm: Arm, name: str, tray, drop_xy: np.ndarray, direction: np.ndarray) -> bool:
    arm.hold(4)
    if name not in env._contact_parts():
        return False
    d = env.data
    grip_R = d.site_xmat[env.tip].reshape(3, 3).copy()
    centre, part_R = env.part_pose(name)
    offset = grip_R.T @ (centre - d.site_xpos[env.tip])
    axis = part_R[:, 0]
    for sign in (1, -1):
        want = np.append(sign * direction, 0.0)
        cross = np.cross(axis, want)
        if np.linalg.norm(cross) < 1e-6:
            continue
        align = expmap(cross / np.linalg.norm(cross) * math.acos(float(np.clip(axis @ want, -1, 1))))
        for roll in (0.0, math.pi / 4, -math.pi / 4, math.pi / 2, -math.pi / 2):
            rotation = expmap(want * roll) @ align @ grip_R
            release = np.array([*drop_xy, tray.floor_z + 0.052]) - rotation @ offset
            above = release.copy()
            above[2] = max(release[2] + 0.13, arm.required_transfer_z(rotation, name))
            q = arm.ik(above, rotation, arm.target)
            if q is None:
                continue
            waypoints = None
            for dz in (0.0, 0.03, 0.06, 0.09):
                target = release + [0.0, 0.0, dz]
                waypoints = arm.cart_waypoints(target, rotation, q_start=q, check=True, speed=0.25)
                if waypoints is not None:
                    break
            if waypoints is None:
                continue
            if not arm.cart_transfer(above, rotation, speed=0.5):
                continue
            if not arm.cart_move(target, rotation, check=True, speed=0.25):
                continue
            arm.hold(12, gripper=1.0)
            arm.held_part = None
            return arm.cart_move(above, rotation, check=True, speed=0.20)
    return False


def run(env, arm: Arm, name: str | None = None) -> bool:
    """Plan and execute one bolt_to_tray episode. Returns True if every motion was feasible."""
    home = arm.target.copy()
    grasp = grasp_parameters(env, arm, name)
    if grasp is None:
        return False
    name, part = grasp["name"], grasp["part"]
    standing, yaw, rot = grasp["standing"], grasp["yaw"], grasp["rot"]
    grasp_xy, z_grasp = grasp["grasp_xy"], grasp["z_grasp"]
    tray, c, tray_yaw, tdir = grasp["tray"], grasp["c"], grasp["tray_yaw"], grasp["tdir"]
    slot, slots = env._tray_slots().get(name, (0, 1))
    if slots > 1:
        edge = part.footprint + 0.005
        half = max(0.0, tray.half[1] - edge)
        c = np.asarray(tray.world((0.0, half * (2 * slot / (slots - 1) - 1))))

    ok = arm.cart_move(np.array([*grasp_xy, CARRY_Z]), rot, speed=0.8)
    ok = ok and arm.recovery_miss(grasp_xy, z_grasp, rot)
    ok = ok and arm.cart_move(np.array([*grasp_xy, z_grasp]), rot, speed=0.3)
    if not ok:
        return False
    arm.close_on_part()
    arm.held_part = name
    lift_z = CARRY_Z + (0.08 if standing else 0.0)
    if not arm.cart_move(np.array([*grasp_xy, lift_z]), rot, speed=0.3):
        return False

    if standing:
        ok = _release_standing(env, arm, name, tray, c, tdir)
    else:
        place_yaw = _yaw_choice(tray_yaw + math.pi / 2, yaw) if part.shape == "bolt" else yaw
        prot = rot_topdown(place_yaw)
        release_z = z_grasp + 0.03
        approach_z = max(CARRY_Z, arm.required_transfer_z(prot, name))
        retreat_z = max(approach_z, arm.fixture_top_z + 0.35)
        place_xy = None
        for candidate in _placement_candidates(tray, c, part):
            target = np.array([*candidate, approach_z])
            if not arm.cart_transfer(target, prot, speed=0.8):
                continue
            candidate_release = _safe_release_height(arm, candidate, approach_z, release_z, prot, retreat_z)
            if candidate_release is not None:
                place_xy, release_z = candidate, candidate_release
                break
        if place_xy is None or not arm.cart_move(np.array([*place_xy, release_z]), prot, speed=0.25, check=True):
            return False
        arm.hold(10, gripper=1.0)
        arm.held_part = None
        ok = arm.cart_move(np.array([*place_xy, retreat_z]), prot, speed=0.2, check=True)
    if ok:
        arm.joint_move(home)
        arm.hold(5)
    return ok
