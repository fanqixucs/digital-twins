"""Dump step-0 and survey-pose observations plus engine ground truth for goal-copy offline tests.

    MUJOCO_GL=cgl PYTHONPATH=rc_sdk:. python training/scripts/goal_copy_dump.py --engine-dir ../contestant-pack/engine \
        --tasks 'h*' --seeds 0-7 --out /tmp/gc_dump

One pickle per (task, seed): {obs0, obs_survey, gt: {fixture, parts: [{name, part_id, xy, z, goal_seat, on, pose,
decoy_not_in, clutter}], seats: {id: xy}}}.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import multiprocessing as mp
import os
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SUITE = REPO / "eval" / "hidden_suite"


def dump_one(task: str, seed: int, engine: str, pack: str, out: str) -> str:
    os.environ.setdefault("MUJOCO_GL", "cgl")
    for p in (str(REPO / "rc_sdk"), str(REPO), engine):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    from rc_engine.schema import encode_obs, JointDelta
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv
    from rc_engine.tasks.variation import load_eval_profile
    from policy.scripted import perception
    pack_p = Path(pack)
    load_eval_profile(pack_p)
    entry = json.loads((pack_p / f"{task}.json").read_text())
    env = TabletopEnv(TableTask.from_pack(entry, pack_p))
    env.configure_episode("three_view", None, None)
    raw = env.reset(seed, options={"profile": "eval"})
    obs0 = encode_obs(env.spec, 0, raw, 90)
    t = env.task
    goals = {g.part: g for g in t.goals}
    decoys = {d.part: d.not_in for d in (*t.decoys, *env._clutter_decoys)}
    parts = []
    for name, tp in env._parts.items():
        if name not in env.part_body:
            continue
        pos, _ = env.part_pose(name)
        if name.startswith("clutter") and name not in env.active_clutter:
            continue
        g = goals.get(name)
        parts.append({"name": name, "part_id": tp.part.part_id, "shape": tp.part.shape, "xy": [float(pos[0]), float(pos[1])],
                      "z": float(pos[2]) - 0.187, "goal_seat": g.seat if g else None, "on": g.on if g else None,
                      "pose": g.pose if g else None, "decoy_not_in": list(decoys.get(name, ())),
                      "clutter": name.startswith("clutter")})
    seats = {k: [float(s.xy[0]), float(s.xy[1])] for k, s in env.seats.items()}
    fx = env.fixture_pose
    from policy.scripted import perception_wide

    def drive(q, target):
        for _ in range(200):
            if np.abs(target - q).max() < 1e-3:
                break
            d = np.clip(target - q, -0.03, 0.03)
            env.render = False
            env.step(JointDelta(tuple(float(v) for v in d), 1.0))
            q = q + d
        for _ in range(8):
            env.render = False
            env.step(JointDelta((0.0,) * 6, 1.0))
        env.render = True
        res = env.step(JointDelta((0.0,) * 6, 1.0))
        return q, encode_obs(env.spec, env.step_count, res.obs, 90)

    q = np.asarray(obs0["proprio"]["joint_pos"], float)
    q, obs_s = drive(q, np.asarray(perception.SURVEY_Q))
    extra = []
    for qe in perception_wide.extra_views():
        q, o = drive(q, np.asarray(qe))
        extra.append(o)
    rec = {"task": task, "seed": seed, "instruction": obs0["instruction"], "obs0": obs0, "obs_survey": obs_s, "obs_extra": extra,
           "gt": {"fixture": [float(fx.x), float(fx.y), float(fx.yaw)] if hasattr(fx, "x") else str(fx), "parts": parts, "seats": seats}}
    path = Path(out) / f"{task}__s{seed}.pkl"
    path.write_bytes(pickle.dumps(rec))
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine-dir", required=True)
    ap.add_argument("--pack", type=Path, default=SUITE)
    ap.add_argument("--tasks", default="*")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lo, hi = (int(v) for v in a.seeds.split("-"))
    tasks = [p.stem for p in sorted(a.pack.glob("*.json")) if any(fnmatch.fnmatch(p.stem, t) for t in a.tasks.split(","))]
    jobs = [(t, s, str(Path(a.engine_dir).resolve()), str(a.pack.resolve()), str(a.out)) for t in tasks for s in range(lo, hi + 1)]
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=4) as pool:
        for r in pool.starmap(dump_one, jobs):
            print(r, flush=True)


if __name__ == "__main__":
    main()
