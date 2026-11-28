"""Execute plans in a separate simulator seeded independently of the twin."""
from __future__ import annotations

import argparse
import json
import math
from statistics import median
from time import perf_counter

import numpy as np

from . import EMPTY_GRIPPER, plan_in_twin
from .rc_engine.schema import JointDelta
from .rc_engine.tasks import make_env
from .rcdemo.arm import Arm

SURVEY_Q = (-2.907, -1.663, -1.732, -1.318, 1.571, 0.627)


def _offset(rng, radius):
    angle = rng.uniform(-math.pi, math.pi)
    return radius * np.array([math.cos(angle), math.sin(angle)])


def _perceive(env, rng, noisy):
    fixture = env.fixture_pose
    fx, fy = np.array([fixture.x, fixture.y]) + _offset(rng, 0.0036 if noisy else 0.0)
    fixture_yaw = fixture.yaw + (math.radians(rng.choice([-0.6, 0.6])) if noisy else 0.0)
    parts = []
    for name in (*[tp.name for tp in env.task.parts], *env.active_clutter):
        part = env._parts[name].part
        pos, rot = env.part_pose(name)
        kind = part.part_id if name not in env.active_clutter else "clutter"
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        state = "lying"
        if part.shape == "bolt":
            if abs(rot[2, 0]) > 0.95:
                state = "standing"
            elif abs(rot[2, 0]) > 0.5:
                state = "unknown"
            if env.task.task_id == "bolt_to_tray" and noisy and rng.integers(2):
                yaw += math.pi
        elif part.shape == "nut" and abs(rot[2, 2]) < 0.5:
            yaw = math.atan2(rot[1, 2], rot[0, 2])
            state = "standing"
        radius = 0.0 if not noisy else rng.uniform(0.01, 0.02) if part.shape == "bolt" else 0.002
        parts.append({"kind": kind, "xy": pos[:2] + _offset(rng, radius), "yaw": yaw, "state": state})
    return (fx, fy, fixture_yaw), parts


def _replay(env, actions):
    result = None
    close_run = 0
    peak = 0.0
    check_box = env._check_box

    def sample(data):
        nonlocal peak
        peak = max(peak, env._box.speed(data))
        check_box(data)

    env._check_box = sample
    for delta, grip in actions:
        assert len(delta) == 6 and np.max(np.abs(delta)) <= 0.05 and 0.0 <= grip <= 1.0
        result = env.step(JointDelta(tuple(delta), grip))
        if env.protective_stop is not None or peak > 0.45:
            return "unsafe_replay", peak
        if result.done:
            break
        close_run = close_run + 1 if grip == 0.0 and not any(delta) else 0
        if close_run == 12 and result.obs.gripper <= EMPTY_GRIPPER:
            return "empty_grasp", peak
    if result and result.success:
        return "success", peak
    if result and len(env.task.goals) > 1 and env.last_eval.counted:
        return "partial", peak
    return "incomplete", peak


def _pack_env(task):
    from pathlib import Path
    from twin.rc_engine.tasks.tabletop import TableTask, TabletopEnv
    from twin.rc_engine.tasks.variation import load_eval_profile
    pack = Path(__file__).resolve().parents[1] / "eval" / "hidden_suite"
    load_eval_profile(pack)
    return TabletopEnv(TableTask.from_pack(json.loads((pack / f"{task}.json").read_text()), pack))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="bolt_to_tray",
                        help="bolt_to_tray, bolt_and_nut_to_fixture or an eval/hidden_suite task (explicit goals)")
    parser.add_argument("--first-seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--exact", action="store_true")
    parser.add_argument("--home", action="store_true", help="Start from HOME instead of the policy's survey pose")
    parser.add_argument("--official-engine", action="store_true", help="Replay against the unmodified pack on PYTHONPATH")
    args = parser.parse_args()
    if args.official_engine:
        try:
            from rc_engine.tasks import make_env as make_real_env
        except ImportError as exc:
            parser.error(f"--official-engine requires the contestant-pack engine on PYTHONPATH: {exc}")
    else:
        make_real_env = make_env
    times = []
    counts = {}
    max_peak = 0.0
    for seed in range(args.first_seed, args.first_seed + args.seeds):
        task = args.task
        env = make_real_env(task) if task in ("bolt_to_tray", "bolt_and_nut_to_fixture") else _pack_env(task)
        env.render = False
        obs = env.reset(seed)
        if not args.home:
            arm = Arm(env)
            arm.joint_move(np.array(SURVEY_Q))
            arm.hold(20)
            obs = arm.last.obs
        fixture, parts = _perceive(env, np.random.default_rng(seed), not args.exact)
        begin = perf_counter()
        goals = None
        if task not in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
            ids = {tp.name: tp.part.part_id for tp in env.task.parts}
            goals = [(ids[g.part], g.seat) for g in env.task.goals]
        actions = plan_in_twin(task, fixture, parts, obs.joint_pos, obs.gripper, goals=goals)
        elapsed = perf_counter() - begin
        times.append(elapsed)
        assert elapsed < 10.0, elapsed
        status, peak = _replay(env, actions) if actions else ("no_plan", 0.0)
        max_peak = max(max_peak, peak)
        counts[status] = counts.get(status, 0) + 1
        p = parts[0]
        print(f"{seed:2d} {p['kind']:13s} {p['state']:8s} {status:14s} {len(actions or []):3d} steps "
              f"{elapsed:.3f}s peak={peak:.3f}m/s", flush=True)
        env.close()
    print(f"Success: {counts.get('success', 0)}/{args.seeds}; {counts}; "
          f"planning median={median(times):.3f}s max={max(times):.3f}s; replay flange max={max_peak:.3f}m/s")
    return int(not counts.get("success") or counts.get("unsafe_replay", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
