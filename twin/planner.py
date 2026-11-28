from __future__ import annotations

import math
from dataclasses import replace
from time import monotonic

import mujoco
import numpy as np

from .rc_engine.tasks import make_env
from .rc_engine.tasks.fixture import FixturePose, lean_face, seats_for
from .rc_engine.tasks.tabletop import (
    KIT, SEATS, TASKS, Decoy, FIXTURE_SPEC, Goal, LEAN_OVER_DEG, Spawn, TableTask, TabletopEnv, TaskPart,
    lean_pose, tip_over_angle,
)
from .rcdemo import fixture as fixture_planner, tray
from .rcdemo.arm import Arm, NJ

EMPTY_GRIPPER = 0.09
_MAX_ACTIONS = 1200
_PLAN_SECONDS = 8.0
_TRAY_VARIANTS = {"bolt_m30x100": 0, "washer_m33": 1}
_FIXTURE_GOALS = {"bolt_m16x50", "nut_m30"}
_FIXTURE_DECOYS = {"bolt_m24x70", "bolt_m30x100"}
_MATCHING_SEATS = {
    "bolt_m16x50": "bore_m16",
    "bolt_m24x70": "bore_m24",
    "bolt_m30x100": "bore_m30",
    "nut_m24": "hex_m24",
    "nut_m30": "hex_m30",
    "nut_m36": "hex_m36",
}


class _StopPlan(Exception):
    pass


class _EmptyGrasp(_StopPlan):
    pass


class _TwinArm(Arm):
    def __init__(self, env, deadline: float, gripper: float) -> None:
        super().__init__(env, on_step=self._record, v3=True)
        self.deadline = deadline
        self.gripper = gripper
        self.actions: list[tuple[list[float], float]] = []
        self.placement_prefix = 0
        self.placements = 0

    def _check_budget(self) -> None:
        if len(self.actions) >= _MAX_ACTIONS or monotonic() >= self.deadline:
            raise _StopPlan

    def _record(self, action, result) -> None:
        if self.env.protective_stop is not None or any(result.limits["speed_scaled"].values()):
            raise _StopPlan
        self.actions.append((action[:NJ].tolist(), float(action[NJ])))

    def close_on_part(self) -> None:
        self.hold(12, gripper=0.0)
        if self.last.obs.gripper <= EMPTY_GRIPPER:
            raise _EmptyGrasp

    def checkpoint_placement(self) -> None:
        if self.env.last_eval.counted > self.placements:
            self.placements = self.env.last_eval.counted
            self.placement_prefix = len(self.actions)


def _numbers(values, size: int) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"expected {size} finite numbers")
    return array


def _leaning_pose(part, fixture, spec, xy, yaw):
    face, inward, (lo, hi) = lean_face(spec, fixture)
    along = lean_face(spec, fixture, 1.0)[0] - face
    if abs(inward @ [math.cos(yaw), math.sin(yaw)]) < math.cos(math.pi / 6):
        return None
    u = float((xy - face) @ along)
    if not lo <= u <= hi:
        return None
    theta = tip_over_angle(part) + math.radians(sum(LEAN_OVER_DEG) / 2)
    pos, quat = lean_pose(part, fixture, spec, u, theta)
    if np.linalg.norm(pos[:2] - xy) <= 0.025:
        return pos, quat
    return None


def _initialise(env, seed, fixture, detections, obstacles, q, gripper):
    env.reset(seed)
    d, m = env.data, env.model
    env.fixture_pose = fixture
    spec = env.task.fixture_spec or FIXTURE_SPEC
    env.seats = seats_for(spec, fixture)
    d.mocap_pos[env.fixture_mocap] = [fixture.x, fixture.y, 0.0]
    d.mocap_quat[env.fixture_mocap] = fixture.quat()
    clutter = sorted(env.clutter_pool, key=lambda tp: tp.part.footprint, reverse=True)
    if len(obstacles) > len(clutter):
        raise _StopPlan
    for tp in clutter:
        adr = env.part_qpos[tp.name]
        env._set_part(d, tp.name, m.qpos0[adr:adr + 3], m.qpos0[adr + 3:adr + 7])
    for tp, detection in (*zip(env.task.parts, detections), *zip(clutter, obstacles)):
        xy, yaw, state = detection[:3]
        if state == "seated":
            env._set_part(d, tp.name, *env.seated_pose(Goal(tp.name, detection[3])))
            continue
        if state == "unknown" and tp.part.shape == "bolt":
            leaning = _leaning_pose(tp.part, fixture, spec, xy, yaw)
            if leaning is not None:
                env._set_part(d, tp.name, *leaning)
                continue
        pose = "on_edge" if state == "standing" and tp.part.shape == "nut" else state
        pos = env._start(tp, pose, xy, yaw, fixture)
        env._set_part(d, tp.name, pos.pos, pos.quat)
    env.active_clutter = tuple(tp.name for tp in clutter[:len(obstacles)])
    env._clutter_decoys = tuple(Decoy(name, tuple(sorted({g.seat for g in env.task.goals})))
                               for name in env.active_clutter)
    env.episode = replace(env.episode, fixture=fixture)
    env.target = q.copy()
    env.q_cmd = q.copy()
    d.qpos[:NJ] = q
    d.ctrl[:NJ] = q
    grip_q = env.grip_closed_q + gripper * (env.grip_open_q - env.grip_closed_q)
    d.qpos[[env.grip_qadr, m.joint("gripper/left_driver_joint").qposadr[0]]] = grip_q
    d.ctrl[env.grip_act] = env.grip_closed_ctrl + gripper * (env.grip_open_ctrl - env.grip_closed_ctrl)
    d.qvel[:] = 0.0
    d.qacc_warmstart[:] = 0.0
    mujoco.mj_forward(m, d)
    env.flange_speed_limit = 0.45
    env._check_box(d)
    if env.protective_stop is not None:
        raise _StopPlan
    env._settle(20)
    slots = env._tray_slots()
    env._start_xy = {tp.name: env.part_pose(tp.name)[0][:2] for tp in env.task.parts}
    env._start_dist = [env._goal_distance(goal, *slots.get(goal.part, (0, 1))) for goal in env.task.goals]
    env._check_box(d)


def _goal_task(entries, goals) -> TableTask:
    available = {}
    task_parts = []
    for index, (kind, (xy, yaw, *_)) in enumerate(entries):
        name = f"part_{index}"
        available.setdefault(kind, []).append(name)
        part = KIT["nut_m24" if kind == "clutter" else kind]
        task_parts.append(TaskPart(name, part, Spawn(tuple(xy), (0.0, 0.0), yaw, 0.0)))

    placements = []
    occupied = set()
    seated = {pose[3] for _, pose in entries if pose[2] == "seated"}
    for (kind, pose), name in zip(entries, [f"part_{i}" for i in range(len(entries))]):
        if pose[2] == "seated":
            available[kind].remove(name)
    for kind, seat in goals:
        if seat in seated:
            raise ValueError("goal seat already holds a part")
        if not available.get(kind) or kind == "clutter":
            raise ValueError("missing goal part")
        if seat not in SEATS or (seat != "tray" and
                                 (_MATCHING_SEATS.get(kind) != seat or seat in occupied)):
            raise ValueError("invalid or duplicate goal seat")
        placements.append(Goal(available[kind].pop(0), seat))
        occupied.add(seat)
    if not placements:
        raise ValueError("at least one goal is required")
    seats = tuple(dict.fromkeys(goal.seat for goal in placements))
    decoys = tuple(Decoy(name, seats) for names in available.values() for name in names)
    return TableTask("twin_goals", "Place the fasteners in their goals.", tuple(task_parts),
                     tuple(placements), decoys)


def plan_in_twin(task_id, fixture_pose, parts, start_q, start_gripper, *, goals=None
                 ) -> list[tuple[list[float], float]] | None:
    """Plan legal 20 Hz actions from a settled base-frame scene, or return None.

    An empty simulated grasp returns the prefix ending at the closure (no lift).
    Explicit (part kind, seat) goals override the public task preset.
    A multi-goal plan may return a verified placement prefix.
    """
    deadline = monotonic() + _PLAN_SECONDS
    if goals is not None:
        kinds = KIT
        run = fixture_planner.run
    elif task_id == "bolt_to_tray":
        kinds = _TRAY_VARIANTS
        run = tray.run
    elif task_id == "bolt_and_nut_to_fixture":
        kinds = _FIXTURE_GOALS | _FIXTURE_DECOYS
        run = fixture_planner.run
    else:
        return None
    detections = {}
    clutter = []
    entries = []
    task = None
    try:
        fixture = FixturePose(*_numbers(fixture_pose, 3))
        q = _numbers(start_q, NJ)
        gripper = float(start_gripper)
        if not 0.0 <= gripper <= 1.0:
            return None
        for part in parts:
            if monotonic() >= deadline:
                return None
            kind, state = part["kind"], part["state"]
            xy, yaw = _numbers(part["xy"], 2), float(part["yaw"])
            if not np.isfinite(yaw) or state not in {"lying", "standing", "unknown", "seated"}:
                return None
            pose = (xy, yaw, state)
            if state == "seated":
                if goals is None or part.get("seat") != _MATCHING_SEATS.get(kind):
                    return None
                pose = (xy, yaw, state, part["seat"])
            if goals is not None:
                if kind == "clutter" or (kind in kinds and kinds[kind].shape in {"bolt", "nut", "washer"}):
                    entries.append((kind, pose))
                else:
                    return None
            elif kind == "clutter":
                clutter.append(pose)
            elif kind not in kinds or kind in detections:
                return None
            else:
                detections[kind] = pose
        if goals is not None:
            task = _goal_task(entries, goals)
    except (TypeError, ValueError, KeyError, OverflowError):
        return None
    if task is not None:
        env = TabletopEnv(task)
        env.profile = "nominal"
        poses = [pose if tp.part.shape != "washer" else (*pose[:2], "lying")
                 for tp, (_, pose) in zip(task.parts, entries)]
        seed = 0
        orders = (None, "reverse") if len(task.goals) > 1 else (None,)
    elif task_id == "bolt_to_tray":
        if len(detections) != 1:
            return None
        kind, detection = next(iter(detections.items()))
        if kind == "washer_m33":
            detection = (*detection[:2], "lying")
        poses = [detection]
        seed = _TRAY_VARIANTS[kind]
        env = make_env(task_id)
        orders = (None,)
    else:
        decoys = _FIXTURE_DECOYS & detections.keys()
        if not _FIXTURE_GOALS <= detections.keys() or len(decoys) > 1:
            return None
        if decoys:
            env = make_env(task_id, decoy_kind="bolt_m30x100" if "bolt_m30x100" in decoys else None)
        else:
            preset = TASKS[task_id]
            present = tuple(tp for tp in preset.parts if tp.part.part_id in detections)
            env = TabletopEnv(replace(preset, parts=present, decoys=(), spawn_swap=False))
        poses = [detections[tp.part.part_id] for tp in env.task.parts]
        seed = 0
        orders = (None, "reverse")
    partial = None
    empty_grasp = None
    placements = 0
    try:
        for order in orders:
            if monotonic() >= deadline:
                break
            try:
                _initialise(env, seed, fixture, poses, clutter, q, gripper)
            except _StopPlan:
                break
            if env.protective_stop is not None:
                break
            arm = _TwinArm(env, deadline, gripper)
            arm.order = order
            try:
                if gripper < 0.95:
                    arm.hold(10, gripper=1.0)
                if run(env, arm) and arm.last is not None and arm.last.success:
                    return arm.actions
            except _EmptyGrasp:
                if len(orders) == 1:
                    return arm.actions
                if empty_grasp is None:
                    empty_grasp = arm.actions
            except _StopPlan:
                pass
            if arm.placements > placements:
                placements = arm.placements
                partial = arm.actions[:arm.placement_prefix]
        return partial if partial is not None else empty_grasp
    finally:
        env.close()


def seat_positions(fixture_pose) -> dict[str, tuple[float, float]]:
    """Base-frame xy of every seat (bores, hex pockets, tray centre) for a fixture at (x, y, yaw)."""
    return {sid: seat.xy for sid, seat in seats_for(FIXTURE_SPEC, FixturePose(*_numbers(fixture_pose, 3))).items()}
