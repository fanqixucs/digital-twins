"""Capture scenes: step-0 images, goal images, survey wrist image, ground truth. Run with the engine venv."""
import json, sys, math
from pathlib import Path
import numpy as np
from rc_engine.tasks.tabletop import TabletopEnv, TableTask, TASKS
from rc_engine.schema import JointDelta
from rc_engine.tasks.variation import load_eval_profile
load_eval_profile(Path(sys.argv[4]))

SURVEY_Q = np.array((-2.907, -1.663, -1.732, -1.318, 1.571, 0.627))
out = Path(sys.argv[1]); out.mkdir(exist_ok=True, parents=True)
pack = json.loads(Path(sys.argv[2]).read_text())["tasks"] if len(sys.argv) > 2 and sys.argv[2] != "-" else []
seeds = [int(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2,3").split(",")]
tasks = [(t, TASKS[t]) for t in ("bolt_to_tray", "bolt_and_nut_to_fixture")] if not pack else [(t["task_id"], TableTask.from_json(t)) for t in pack]
for tid, task in tasks:
    env = TabletopEnv(task)
    for seed in seeds:
        obs = env.reset(seed, options={"profile": "eval"})
        goal = env.episode_goal.frames()
        truth = {"task_id": tid, "seed": seed, "instruction": env.spec.instruction,
                 "goals": [{"part": g.part, "seat": g.seat, "on": g.on} for g in env.task.goals],
                 "decoys": [{"part": d.part, "not_in": list(d.not_in)} for d in env.task.decoys],
                 "parts": {}, "joint_pos0": obs.joint_pos.tolist()}
        for tp in (*env.task.parts,):
            truth["parts"][tp.name] = {"kit": tp.part.part_id, "xy": env.part_pose(tp.name)[0][:2].tolist()}
        for n in env.active_clutter:
            truth["parts"][n] = {"kit": env._parts[n].part.part_id, "xy": env.part_pose(n)[0][:2].tolist()}
        # drive to the survey pose
        q = obs.joint_pos.copy()
        for _ in range(80):
            d = np.clip(SURVEY_Q - q, -0.04, 0.04)
            r = env.step(JointDelta(tuple(float(v) for v in d), 1.0)); q = r.obs.joint_pos
            if np.abs(SURVEY_Q - q).max() < 0.005:
                break
        for _ in range(5):
            r = env.step(JointDelta((0.0,) * 6, 1.0))
        truth["survey_joint_pos"] = r.obs.joint_pos.tolist()
        name = f"{tid}_s{seed}"
        np.savez_compressed(out / f"{name}.npz", **{f"cur_{k}": v for k, v in obs.images.items()},
                            **{f"goal_{k}": v for k, v in goal.items()}, survey_wrist=r.obs.images["wrist"])
        (out / f"{name}.json").write_text(json.dumps(truth, indent=1))
        print(name, truth["instruction"], {k: v["kit"] for k, v in truth["parts"].items()}, flush=True)
