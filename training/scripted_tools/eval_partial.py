"""Run the scripted policy in-process on public or hidden-style task files and report the engine's score.

    MUJOCO_GL=egl PYTHONPATH=.:$PACK/engine python training/scripted_tools/eval_partial.py \
        --tasks bolt_to_tray tasks/hidden_nut_pocket.json --seeds 0-3 --workers 6 --out results.jsonl

Each line of --out: task, seed, success, score, counted goals, doneness, protective stop, steps, the policy's log tail.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path


def _seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def _env(task: str):
    from rc_engine.tasks.tabletop import TASKS, TabletopEnv, load_task_file
    if task in TASKS:
        return TabletopEnv(TASKS[task])
    return TabletopEnv(load_task_file(Path(task), default_visibility="hidden"))


class _LazyImages(dict):
    """Camera images rendered only when the policy reads them (the policy reads the wrist view a few times)."""

    def __init__(self, env):
        super().__init__()
        self.env = env

    def __missing__(self, name):
        from rc_engine.schema import _jpeg_b64
        cam = next(c for c in self.env.spec.cameras if c.name == name)
        self[name] = _jpeg_b64(self.env._grab(self.env.data, name, (cam.width, cam.height)), 90)
        return self[name]


def run_one(job):
    task, seed, entry = job
    import importlib
    from rc_engine.schema import encode_proprio, parse_action

    env = _env(task)
    env.render = True
    mod, cls = entry.split(":")
    policy = getattr(importlib.import_module(mod), cls)()
    policy.load()
    buf = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(buf):
        raw = env.reset(seed, options={"profile": "public"})
        goal = env.spec.episode_goal.jpeg(90)
        env.render = False
        ep, step, last = f"{task}-{seed}", 0, None
        while last is None or not last.done:
            obs = {"schema_version": 3, "episode_id": ep, "step": step, "task_id": "1",
                   "instruction": env.spec.sentence(), "images": _LazyImages(env), "goal": goal,
                   "proprio": encode_proprio(raw)}
            for a in parse_action(policy.act(obs)):
                last = env.step(a)
                step += 1
                if last.done:
                    break
            raw = last.obs
    ev = env.evaluate()
    log = buf.getvalue().splitlines()
    stop = (last.limits or {}).get("protective_stop")
    return {"task": task, "seed": seed, "instruction": env.spec.sentence(), "success": bool(last.success),
            "score": round(float(last.score), 2), "counted": ev.counted, "goals": len(ev.goals),
            "doneness": round(float(ev.doneness), 3), "violations": ev.violations,
            "stop": stop, "steps": step, "wall_s": round(time.time() - t0, 1),
            "log": log[-12:]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", required=True)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--entry", default="policy.scripted.policy:ScriptedTray")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    jobs = [(t, s, a.entry) for t in a.tasks for s in _seeds(a.seeds)]
    rows = []
    with mp.get_context("spawn").Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        for r in pool.imap_unordered(run_one, jobs):
            rows.append(r)
            print(f"{Path(r['task']).stem:28s} seed {r['seed']:2d}  score {r['score']:6.2f}  success {r['success']!s:5s} "
                  f"counted {r['counted']}/{r['goals']}  doneness {r['doneness']:.2f}  stop {r['stop']}  "
                  f"{r['violations'] or ''}", flush=True)
            if a.out:
                with open(a.out, "a") as f:
                    f.write(json.dumps(r) + "\n")
    print("\nper task (mean score, successes, stops):")
    for t in a.tasks:
        rs = [r for r in rows if r["task"] == t]
        print(f"  {Path(t).stem:28s} {sum(r['score'] for r in rs) / len(rs):6.2f}  {sum(r['success'] for r in rs)}/{len(rs)}"
              f"  stops {sum(1 for r in rs if r['stop'])}")


if __name__ == "__main__":
    main()
