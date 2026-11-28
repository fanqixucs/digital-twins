"""In-process episode runner (engine env + ScriptedTray, no HTTP, RC_SAFETY_STOP=enforce). Run from the repo root:
  MUJOCO_GL=cgl PYTHONPATH="rc_sdk:.:<contestant-pack>/engine" uv run --no-project --with numpy==2.4.6 --with opencv-python-headless \
    --with pillow --with mujoco==4.0.1 python training/scripted_tools/run_inprocess.py TASK 0,1,2 [maxsteps]
RC_PACK = task-pack dir (default: pocket_tasks/ next to this file)."""
import math
import os
import sys
import time

import numpy as np

PACK = os.environ.get("RC_PACK", str(__import__("pathlib").Path(__file__).with_name("pocket_tasks")))
from rc_engine.packs import load_packs
from rc_engine.tasks import builtin_catalog
from rc_engine.schema import JointDelta, encode_obs

from policy.scripted.policy import ScriptedTray

task = sys.argv[1]
seeds = [int(s) for s in sys.argv[2].split(",")]
maxsteps = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("-") else 1200
os.environ.setdefault("RC_SAFETY_STOP", "enforce")
cat = builtin_catalog(); load_packs(PACK, cat)
env = cat.make(task)
pol = ScriptedTray(); pol.load()
for seed in seeds:
    t0 = time.time()
    raw = env.reset(seed, options={"profile": "public"})
    step, res = 0, None
    obs = encode_obs(env.spec, 0, raw, 90)
    obs["episode_id"] = f"{task}-{seed}"
    while step < maxsteps:
        out = pol.act(obs)
        for a in out["actions"]:
            res = env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            step += 1
            if res.done:
                break
        if res.done:
            break
        if pol.phase == "done" and not pol.queue:
            # let it settle a bit then stop
            for _ in range(30):
                res = env.step(JointDelta((0.0,) * 6, pol.gripper))
                step += 1
                if res.done:
                    break
            break
        obs = encode_obs(env.spec, step, res.obs, 90); obs["episode_id"] = f"{task}-{seed}"
    ev = env.evaluate()
    lim = (res.limits or {}).get("protective_stop") if res else None
    meas = []
    for g in env.task.goals:
        ms = env.goal_measures(g)
        meas.append(None if ms is None else [(m.label, round(math.degrees(m.err) if 'align' in m.label or 'tilt' in m.label else m.err * 1000, 2),
                                              round(math.degrees(m.tol) if 'align' in m.label or 'tilt' in m.label else m.tol * 1000, 2)) for m in ms])
    pos, rot = env.part_pose("nut") if "nut" in env._parts else (None, None)
    nyaw = math.degrees(math.atan2(rot[1, 0], rot[0, 0])) if rot is not None else None
    seat = env.seats[env.task.goals[0].seat]
    print(f"RESULT {task} seed {seed}: success={res.success} goals={ev.goals_met} steps={step} stop={lim} "
          f"meas={meas} nut={None if pos is None else np.round(pos, 4).tolist()} nutyaw={nyaw and round(nyaw, 1)} "
          f"seat={np.round(seat.xy, 4).tolist()} seatflat={round(math.degrees(seat.flat_normal_yaw), 1)} ({time.time() - t0:.0f}s)", flush=True)
