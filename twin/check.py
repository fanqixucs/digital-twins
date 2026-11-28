"""Simulate before you act: replay a skill's planned joint path in the vendored engine from a perceived scene."""
from __future__ import annotations

from time import monotonic

import mujoco
import numpy as np

from .planner import _goal_task, _initialise, _numbers, _MATCHING_SEATS, _StopPlan
from .rc_engine.tasks.fixture import FixturePose
from .rc_engine.schema import JointDelta
from .rc_engine.tasks.tabletop import TabletopEnv
from .rcdemo.arm import NJ

BUDGET_S = 3.0
SETTLE_STEPS = 10
_ENVS: dict = {}


def _env(task) -> TabletopEnv:
    """One cached engine per scene layout (part kinds + goals): building the model is the slow part."""
    key = (tuple(tp.part.part_id for tp in task.parts), tuple((g.part, g.seat) for g in task.goals))
    env = _ENVS.get(key)
    if env is None:
        for old in list(_ENVS)[:-1]:        # keep at most two engines (~RAM)
            _ENVS.pop(old).close()
        env = _ENVS[key] = TabletopEnv(task)
        env.profile = "nominal"
    return env


def _root_name(m, geom: int) -> str:
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.body_rootid[m.geom_bodyid[geom]])) or "world"


def check(plan, scene, *, budget: float = BUDGET_S) -> dict:
    """Replay `plan` ([(q (6 absolute joint targets), gripper), ...] at 20 Hz, as a skill queues it) in the twin.

    scene = {"fixture": (x, y, yaw), "q": start joints, "gripper": start opening,
             "parts": [plan_in_twin part dicts: kind, xy, yaw, state (+ seat)],
             "goals": [(kit part id, seat), ...]}   (e.g. from twin_fallback.twin_inputs)
    Returns {"ok": simulated (False: the scene could not be built), "seated": every goal met at the end,
             "goals": [{"part", "seat", "pose_ok", "met", "distance"}], "collisions": robot contacts with anything
             but the goal parts (fixture, other parts, table), "protective_stop": dict | None,
             "final_pose": {part kind: (xyz, 3x3 rotation)}, "steps", "complete": whole plan replayed, "seconds"}.
    """
    t0 = monotonic()
    out = {"ok": False, "seated": False, "goals": [], "collisions": [], "protective_stop": None, "final_pose": {},
           "steps": 0, "complete": False, "seconds": 0.0}
    try:
        fixture = FixturePose(*_numbers(scene["fixture"], 3))
        q = _numbers(scene["q"], NJ)
        gripper = float(scene.get("gripper", 1.0))
        entries = []
        for p in scene["parts"]:
            pose = (_numbers(p["xy"], 2), float(p["yaw"]), p["state"])
            if p["state"] == "seated":
                if p.get("seat") != _MATCHING_SEATS.get(p["kind"]):
                    raise ValueError("seated part not in its seat")
                pose = (*pose, p["seat"])
            entries.append((p["kind"], pose))
        task = _goal_task(entries, list(scene["goals"]))
        env = _env(task)
        poses = [pose if tp.part.shape != "washer" else (*pose[:2], "lying")
                 for tp, (_, pose) in zip(task.parts, entries)]
        _initialise(env, 0, fixture, poses, [], q, gripper)
    except (KeyError, TypeError, ValueError, OverflowError, _StopPlan):
        out["seconds"] = monotonic() - t0
        return out
    m, d = env.model, env.data
    kind_of = {tp.name: kind for tp, (kind, _) in zip(task.parts, entries)}
    goal_parts = {g.part for g in task.goals}
    goal_bodies = {env.part_body[n] for n in goal_parts}
    collisions: set[str] = set()
    plan = list(plan)
    steps = plan + [plan[-1]] * SETTLE_STEPS if plan else []
    n = 0
    for qa, g in steps:
        if monotonic() - t0 > budget:
            break
        delta = np.clip(np.asarray(qa, float) - env.target, -0.05, 0.05)
        env.step(JointDelta(values=tuple(float(v) for v in delta), gripper=float(g)))
        n += 1
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if env._robot_geom[g1] == env._robot_geom[g2]:
                continue
            other = g2 if env._robot_geom[g1] else g1
            if int(m.geom_bodyid[other]) in goal_bodies:
                continue
            name = env._geom_part.get(other)
            collisions.add(kind_of.get(name, name) if name else _root_name(m, other))
        if env.protective_stop is not None:
            break
    ev = env.last_eval or env.evaluate()
    out.update(ok=True, steps=n, complete=n == len(steps), protective_stop=env.protective_stop,
               collisions=sorted(collisions))
    out["goals"] = [{"part": kind_of[gs.goal.part], "seat": gs.goal.seat, "pose_ok": bool(gs.pose_ok),
                     "met": bool(gs.met), "distance": float(gs.distance)} for gs in ev.goals]
    out["seated"] = bool(out["complete"] and env.protective_stop is None and all(g["pose_ok"] for g in out["goals"]))
    out["final_pose"] = {kind_of[nm]: tuple(a.tolist() for a in env.part_pose(nm)) for nm in goal_parts}
    out["seconds"] = monotonic() - t0
    return out
