"""Run the scripted policy in-process on a render-capable engine and report, per (task, seed): success, steps,
score, quality, protective stop and the max tool0 (flange) speed over every 5 ms physics substep (the engine's
protective stop is > 0.6 m/s at any substep).

    MUJOCO_GL=egl python training/scripted_tools/eval_speed.py --engine /path/to/engine_dir \
        --tasks bolt_to_tray,h13_bolt_cluttered_to_tray --pack eval/hidden_suite --seeds 0-3

`--engine` is a directory holding a render-capable `rc_engine` (training/scripts/build_eval_engine.py on
dt/s1-hidden-suite builds one). Only the last substep of each chunk is rendered (the only image the policy sees).
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PUBLIC = ("bolt_to_tray", "bolt_and_nut_to_fixture")


def _seeds(text: str) -> list[int]:
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def run_one(job):
    engine, pack, task, seed = job
    os.environ.setdefault("MUJOCO_GL", "egl")
    sys.path[:0] = [engine, str(REPO), str(REPO / "rc_sdk")]
    log = io.StringIO()
    t0 = time.time()
    with contextlib.redirect_stdout(log):
        from rc_engine.schema import encode_obs, parse_action
        from rc_engine.tasks import make_env
        from policy.scripted.policy import ScriptedTray
        if task in PUBLIC:
            env, profile = make_env(task), "public"
        else:
            from rc_engine.tasks.tabletop import TableTask, TabletopEnv
            from rc_engine.tasks.variation import load_eval_profile
            load_eval_profile(pack)
            env = TabletopEnv(TableTask.from_pack(json.loads((Path(pack) / f"{task}.json").read_text()), Path(pack)))
            profile = "eval"
        peak = {"v": 0.0, "at": 0}
        orig = env._check_box

        def check(data):
            v = env._box.speed(data)
            if v > peak["v"]:
                peak["v"], peak["at"] = v, env.step_count
            orig(data)
        env._check_box = check
        pol = ScriptedTray()
        pol.load()
        env.configure_episode("three_view", None, None)
        obs = encode_obs(env.spec, 0, env.reset(seed, options={"profile": profile}), 90)
        phases, stop = [], None
        while True:
            action = pol.act({**obs, "episode_id": f"{task}-{seed}", "step": env.step_count})
            if not phases or phases[-1][0] != pol.phase:
                phases.append((pol.phase, env.step_count))
            acts = parse_action(action)
            for i, a in enumerate(acts):
                env.render = i == len(acts) - 1
                res = env.step(a)
                stop = stop or (res.limits or {}).get("protective_stop")
                if res.done:
                    break
            env.render = True
            if res.done:
                break
            obs = encode_obs(env.spec, env.step_count, res.obs, 90)
    return {"task": task, "seed": seed, "success": bool(res.success), "steps": env.step_count,
            "score": round(float(res.score), 2), "quality": round(float(res.quality), 3),
            "doneness": round(float(res.doneness), 3), "stop": stop, "max_tool0": round(peak["v"], 3),
            "peak_step": peak["at"], "phases": phases, "wall_s": round(time.time() - t0),
            "log": [l for l in log.getvalue().splitlines() if l.startswith("[scripted]")][-10:]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default=os.environ.get("RC_ENGINE_DIR", ""))
    ap.add_argument("--pack", default=str(REPO / "eval" / "hidden_suite"))
    ap.add_argument("--tasks", default="bolt_to_tray")
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    jobs = [(a.engine, a.pack, t, s) for t in a.tasks.split(",") for s in _seeds(a.seeds)]
    with Pool(min(a.workers, len(jobs)), maxtasksperchild=1) as pool:
        rows = pool.map(run_one, jobs, chunksize=1)
    print(f"{'task':28s} seed ok  steps  score    Q   max_tool0  stop")
    for r in rows:
        print(f"{r['task']:28s} {r['seed']:4d} {int(r['success']):2d} {r['steps']:6d} {r['score']:6.2f} {r['quality']:.3f}"
              f"  {r['max_tool0']:.3f}    {r['stop']}")
        print("   phases " + " ".join(f"{p}@{t}" for p, t in r["phases"]) + f"  peak@{r['peak_step']}  wall {r['wall_s']}s")
        if not r["success"]:
            print("   " + "\n   ".join(r["log"]) + f"\n   doneness {r['doneness']}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
