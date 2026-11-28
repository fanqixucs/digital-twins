"""Offline accuracy of goal_copy.goal_targets (and planner.plan_goals for comparison) on goal_copy_dump.py pickles.

    PYTHONPATH=rc_sdk:. python training/scripts/goal_copy_offline.py ~/.cache/gc_dump [--verbose]
"""
from __future__ import annotations

import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from policy.scripted import goal_copy, perception, planner
from policy.scripted.policy import _rgb


def match_gt(xy, gt_parts, r=0.035):
    best = min(gt_parts, key=lambda p: math.dist(p["xy"], xy))
    return best if math.dist(best["xy"], xy) < r else None


def score(goals, gt_parts, seat_key):
    """(correct, wrong_seat, decoy, unknown) counts + missing goals."""
    c = ws = dec = unk = 0
    hit = set()
    for g in goals:
        p = match_gt(g["part"]["xy"], gt_parts)
        if p is None:
            unk += 1
        elif p["goal_seat"] is None and not p["on"]:
            dec += 1
        elif (p["goal_seat"] or "on") == g[seat_key]:
            c += 1; hit.add(p["name"])
        else:
            ws += 1
    n_goal = sum(1 for p in gt_parts if p["goal_seat"] or p["on"])
    return c, ws, dec, unk, n_goal - len(hit), n_goal


def main():
    root = Path(sys.argv[1]).expanduser()
    verbose = "--verbose" in sys.argv
    rows = defaultdict(lambda: np.zeros((2, 6), int))
    errs = []
    pat = next((a for a in sys.argv[2:] if not a.startswith("--")), "*")
    for f in sorted(root.glob(pat + ".pkl")):
        r = pickle.loads(f.read_bytes())
        o0, os_ = r["obs0"], r["obs_survey"]
        j0 = np.asarray(o0["proprio"]["joint_pos"], float)
        js = np.asarray(os_["proprio"]["joint_pos"], float)
        cache = f.with_suffix(".fx")
        if cache.exists():
            fx, dets = pickle.loads(cache.read_bytes())
        else:   # the fixture fit is the slow part: cache it with the survey detections
            (x, y, yaw), _ = perception.fit_fixture(_rgb(o0["images"]["wrist"]), j0)
            fx = (x, y, yaw)
            dets = perception.detect_parts(_rgb(os_["images"]["wrist"]), js)
            cache.write_bytes(pickle.dumps((fx, dets)))
        dets = [dict(d) for d in dets]
        cur = {k: _rgb(v) for k, v in o0["images"].items()}
        goal = {k: _rgb(v) for k, v in o0["goal"].items()}
        ev = planner.GoalEvidence.from_images(cur, goal, j0, fx)
        tg = goal_copy.goal_targets(o0, fx, dets, evidence=ev)
        pg = planner.plan_goals(r["instruction"], dets, fx, evidence=ev)
        gt = r["gt"]["parts"]
        a = score(tg, gt, "seat_guess")
        b = score(pg, gt, "seat")
        rows[r["task"]] += np.array([a, b])
        gfx = r["gt"]["fixture"]
        for t in tg:
            p = match_gt(t["part"]["xy"], gt)
            if p is not None:
                errs.append(math.dist(t["goal_xy"], r["gt"]["seats"].get(p["goal_seat"] or "tray", t["goal_xy"])))
        if verbose:
            print(f"{f.stem}: {r['instruction'][:70]!r}")
            print("   gt:", [(p["part_id"], p["goal_seat"] or (p["on"] and "on:" + p["on"]) or "-") for p in gt])
            print("   gc:", goal_copy.describe(tg), a)
            print("   pl:", planner.describe(pg), b)
            print("   seats:", {k: round(v, 2) for k, v in ev.seat_change.items() if v > 0.1},
                  f"fixture err {math.dist(fx[:2], gfx[:2]) * 1000:.1f} mm")
    print("| task | goals | goal-copy correct | wrong seat | decoy/clutter | unknown | missed | planner correct | wrong seat | decoy | unknown | missed |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    tot = np.zeros((2, 6), int)
    for t, m in sorted(rows.items()):
        tot += m
        print(f"| {t} | {m[0,5]} | {m[0,0]} | {m[0,1]} | {m[0,2]} | {m[0,3]} | {m[0,4]} | {m[1,0]} | {m[1,1]} | {m[1,2]} | {m[1,3]} | {m[1,4]} |")
    print(f"| **total** | {tot[0,5]} | {tot[0,0]} | {tot[0,1]} | {tot[0,2]} | {tot[0,3]} | {tot[0,4]} | {tot[1,0]} | {tot[1,1]} | {tot[1,2]} | {tot[1,3]} | {tot[1,4]} |")
    if errs:
        e = np.asarray(errs) * 1000
        print(f"goal_xy error vs true seat centre (matched parts): median {np.median(e):.1f} mm, max {e.max():.1f} mm")


if __name__ == "__main__":
    main()
