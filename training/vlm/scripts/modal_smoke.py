"""Judged-like GPU smoke test of the whole policy with the VLM hook on: load() time, per-episode cumulative /act time
(budget 90 s per attempt) and the Qwen calls, for a few episodes where the hook matters.

Weights come from the Modal Volume rc-vlm-weights mounted at /weights (RC_WEIGHTS_DIR=/weights), i.e. the same
<root>/qwen3-vl-8b-instruct/ layout as the HF weights snapshot (stage_weights.py).

    uvx modal run --detach training/vlm/scripts/modal_smoke.py                 # default jobs, RC_VLM_MODE=fallback
    uvx modal run --detach training/vlm/scripts/modal_smoke.py --mode empty --jobs 'x04_small_nut_big_pocket:5'
    uvx modal run --detach training/vlm/scripts/modal_smoke.py --mode off --tag base   # same episodes, hook disabled
Results: printed, and written per episode to the Volume at smoke/<tag>/ (`uvx modal volume get rc-vlm-weights smoke/<tag>`).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
REPO = HERE.parents[3] if len(HERE.parents) > 3 else HERE.parent
ENGINE = Path("/Users/emilijatashevska/Documents/Reality Check/contestant-pack/engine")
IGNORE = ["**/.git", "**/.git/**", "**/.venv/**", "**/__pycache__/**", "training/vlm/scenes/**", "training/vlm/runs/**",
          "training/data/**", "eval/runs/**", "**/*.mp4", "**/*.parquet"]
DEFAULT_JOBS = ("x04_small_nut_big_pocket:5,x01_washer_over_bore:5,h05_nut_m30_to_pocket:5,h07_bolt_then_nut:1,"
                "x07_washer_on_standing_bolt:0,bolt_to_tray:0")

vol = modal.Volume.from_name("rc-vlm-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libegl1", "libgl1", "libgles2", "libegl-mesa0", "libgl1-mesa-dri", "libglib2.0-0")
    .pip_install("mujoco==4.0.1", "numpy", "pillow", "scipy", "opencv-contrib-python-headless", "torch", "torchvision",
                 "transformers>=4.57", "accelerate")
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1", "RC_WEIGHTS_DIR": "/weights", "HF_HUB_OFFLINE": "1"})
)
if modal.is_local():
    image = (image.add_local_dir(str(ENGINE / "rc_engine"), "/engine/rc_engine", ignore=IGNORE)
             .add_local_dir(str(REPO), "/repo", ignore=IGNORE))
app = modal.App("rc-vlm-smoke", image=image)


@app.function(gpu="L40S", cpu=8.0, memory=32768, volumes={"/weights": vol}, timeout=45 * 60, max_containers=3)
def episode(job: dict, mode: str, tag: str) -> dict:
    import os
    os.environ["RC_VLM_MODE"] = mode
    if mode == "off":                        # baseline: the policy exactly as without the hook
        os.environ["RC_VLM"] = "0"
    sys.path[:0] = ["/repo/training/scripts", "/repo", "/repo/rc_sdk", "/engine"]
    import scripted_eval as se
    from policy.scripted import vlm_planner
    t0 = time.time()
    ok = vlm_planner.load()                  # what ScriptedTray.load() does first time in a fresh container
    load_s = time.time() - t0
    pack = "/repo/training/vlm/packs" if job["task"].startswith("x") else "/repo/eval/hidden_suite"
    rec = se.run_episode(job, "/repo", "/engine", pack, "/tmp/out", enforce_budget=False)
    name = f"{job['task']}__s{job['seed']}"
    log = (Path("/tmp/out/journals") / f"{name}.log").read_text()
    vlm_lines = [ln for ln in log.splitlines() if "vlm" in ln][:6]
    res = {**{k: rec.get(k) for k in ("task", "seed", "success", "score", "act_s", "calls", "steps", "error",
                                         "over_act_budget", "instruction")},
            "vlm_loaded": ok, "vlm_load_s": round(load_s, 1), "vlm_log": vlm_lines,
            "plan_log": [ln for ln in log.splitlines() if "plan (" in ln][:2]}
    d = Path("/weights/smoke") / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(res, indent=1))
    (d / f"{name}.log").write_text(log)
    vol.commit()
    return res


@app.local_entrypoint()
def main(jobs: str = DEFAULT_JOBS, mode: str = "fallback", tag: str = "smoke"):
    todo = []
    for j in jobs.split(","):
        task, seed = j.rsplit(":", 1)
        todo.append({"task": task, "seed": int(seed),
                     "profile": "public" if task in ("bolt_to_tray", "bolt_and_nut_to_fixture") else "eval"})
    out = list(episode.starmap([(j, mode, tag) for j in todo]))
    for r in out:
        print(json.dumps(r))
    Path(f"/tmp/{tag}.json").write_text(json.dumps(out, indent=1))
    print("max act_s", max(r["act_s"] or 0 for r in out), "max vlm load", max(r["vlm_load_s"] for r in out))
