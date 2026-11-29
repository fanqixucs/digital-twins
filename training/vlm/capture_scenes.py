"""Capture a labelled goal-planning scene set: step-0 observation (instruction, JPEG cur + goal views exactly as the
policy gets them), the survey wrist view, our perception (fixture fit, survey detections) and the true goals with
each detection matched to its true part.

Needs a python with mujoco 4.0.1, opencv, pillow, scipy (the engine venv has no opencv), e.g.

    uv venv /tmp/rcv --python 3.11 && uv pip install --python /tmp/rcv/bin/python mujoco==4.0.1 numpy pillow scipy \
        opencv-contrib-python-headless
    MUJOCO_GL=cgl /tmp/rcv/bin/python training/vlm/capture_scenes.py --out training/vlm/scenes --seeds 0-5

Writes <out>/<task>__s<seed>/{scene.json, cur_<cam>.jpg, goal_<cam>.jpg, survey_wrist.jpg}.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE = Path("/Users/emilijatashevska/Documents/Reality Check/contestant-pack/engine")
PACKS = [REPO / "eval" / "hidden_suite", REPO / "eval" / "swap_pack", REPO / "training" / "vlm" / "packs"]
SURVEY_Q = (-2.907, -1.663, -1.732, -1.318, 1.571, 0.627)


def _jobs(seeds, only):
    import fnmatch
    out = []
    for pack in PACKS:
        for p in sorted(pack.glob("*.json")) if pack.is_dir() else []:
            if only and not any(fnmatch.fnmatch(p.stem, o) for o in only):
                continue
            out += [(str(pack), p.stem, s) for s in seeds]
    return out


def _run(args):
    pack, task, seeds, out, engine = args
    os.environ.setdefault("MUJOCO_GL", "cgl")
    for p in (str(REPO / "rc_sdk"), str(REPO), engine):
        if p not in sys.path:
            sys.path.insert(0, p)
    import numpy as np
    from PIL import Image
    from rc_engine.schema import JointDelta, encode_obs
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv
    from rc_engine.tasks.variation import load_eval_profile
    from policy.scripted import perception

    load_eval_profile(Path(pack))
    entry = json.loads((Path(pack) / f"{task}.json").read_text())
    try:
        env = TabletopEnv(TableTask.from_pack(entry, Path(pack)))
        env.configure_episode("three_view", None, None)
    except Exception as exc:
        print(task, "ENV FAILED", repr(exc), flush=True)
        return []
    done = []
    for seed in seeds:
        name = f"{task}__s{seed}"
        d = Path(out) / name
        if (d / "scene.json").exists():
            done.append(name); continue
        try:
            t0 = time.time()
            raw = env.reset(seed, options={"profile": "eval"})
            obs = encode_obs(env.spec, 0, raw, 90)
            d.mkdir(parents=True, exist_ok=True)
            for k, v in obs["images"].items():
                (d / f"cur_{k}.jpg").write_bytes(base64.b64decode(v))
            for k, v in obs["goal"].items():
                (d / f"goal_{k}.jpg").write_bytes(base64.b64decode(v))
            names = [tp.name for tp in env.task.parts] + list(env.active_clutter)
            q = np.asarray(raw.joint_pos, float).copy()
            q0 = q.copy()
            target = np.asarray(SURVEY_Q)
            env.render = False
            r = None
            for i in range(120):
                dq = np.clip(target - q, -0.04, 0.04)
                r = env.step(JointDelta(tuple(float(v) for v in dq), 1.0)); q = np.asarray(r.obs.joint_pos, float)
                if np.abs(target - q).max() < 0.004:
                    break
            env.render = True
            for _ in range(4):
                r = env.step(JointDelta((0.0,) * 6, 1.0))
            qs = np.asarray(r.obs.joint_pos, float)
            b = io.BytesIO(); Image.fromarray(r.obs.images["wrist"]).save(b, "JPEG", quality=90)
            (d / "survey_wrist.jpg").write_bytes(b.getvalue())
            survey = np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
            cur_w = np.asarray(Image.open(d / "cur_wrist.jpg").convert("RGB"))
            (fx, fy, fyaw), score = perception.fit_fixture(cur_w, q0)
            dets = perception.detect_parts(survey, qs)
            parts = {}
            for n in names:
                p = env.part_pose(n)[0]
                parts[n] = {"kit": env._parts[n].part.part_id, "xy": [float(p[0]), float(p[1])], "z": float(p[2]),
                            "clutter": n not in [tp.name for tp in env.task.parts]}
            for det in dets:      # nearest true part (base frame == world xy)
                best = min(parts, key=lambda n: math.dist(parts[n]["xy"], det["xy"]))
                dist = math.dist(parts[best]["xy"], det["xy"])
                det["truth"] = best if dist < 0.05 else None
                det["truth_dist"] = round(dist, 4)
            fixture_true = None
            try:
                fixture_true = [float(v) for v in env.fixture_pose()] if hasattr(env, "fixture_pose") else None
            except Exception:
                pass
            scene = {"name": name, "task_id": task, "pack": Path(pack).name, "seed": seed, "profile": "eval",
                     "instruction": obs["instruction"], "room": getattr(env.episode, "room", None),
                     "ordered": bool(env.task.ordered),
                     "goals": [{"part": g.part, "seat": g.seat, "on": g.on, "pose": g.pose} for g in env.task.goals],
                     "decoys": [{"part": x.part, "not_in": list(x.not_in)} for x in env.task.decoys],
                     "parts": parts, "joint_pos0": q0.tolist(), "survey_joint_pos": qs.tolist(),
                     "fixture_fit": [fx, fy, fyaw], "fixture_score": float(score), "fixture_true": fixture_true,
                     "survey_dets": dets, "capture_s": round(time.time() - t0, 1)}
            (d / "scene.json").write_text(json.dumps(scene, indent=1))
            done.append(name)
            print(name, f"{scene['capture_s']}s", repr(obs["instruction"]), flush=True)
        except Exception:
            print(name, "FAILED", traceback.format_exc(), flush=True)
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "training" / "vlm" / "scenes"))
    ap.add_argument("--seeds", default="0-5")
    ap.add_argument("--tasks", default="", help="comma-separated globs")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE))
    a = ap.parse_args()
    seeds = []
    for bit in a.seeds.split(","):
        lo, _, hi = bit.partition("-")
        seeds += list(range(int(lo), int(hi or lo) + 1))
    only = [t for t in a.tasks.split(",") if t]
    jobs = _jobs([0], only)
    work = [(pack, task, seeds, a.out, a.engine) for pack, task, _ in jobs]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for res in pool.imap_unordered(_run, work):
            pass


if __name__ == "__main__":
    main()
