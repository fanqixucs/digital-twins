"""Detection coverage of goal / decoy parts: survey view alone vs survey + perception_wide extra views.

    PYTHONPATH=rc_sdk:. python training/scripts/coverage_offline.py ~/.cache/gc_dump_blind [--verbose]
(pickles from goal_copy_dump.py, which records the extra views too)
"""
import math
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from policy.scripted import perception, perception_wide
from policy.scripted.policy import _rgb


def found(dets, p, r=0.035):
    return any(math.dist(d["xy"], p["xy"]) < r for d in dets)


def main():
    root = Path(sys.argv[1]).expanduser()
    verbose = "--verbose" in sys.argv
    by = defaultdict(lambda: np.zeros(4, int))   # goal parts: n, seen by survey, seen merged ; xy err merged (mm sum)
    errs, errs_s = [], []
    for f in sorted(root.glob("*.pkl")):
        r = pickle.loads(f.read_bytes())
        views = [(_rgb(r["obs_survey"]["images"]["wrist"]), np.asarray(r["obs_survey"]["proprio"]["joint_pos"]))]
        views += [(_rgb(o["images"]["wrist"]), np.asarray(o["proprio"]["joint_pos"])) for o in r.get("obs_extra", [])]
        d0 = perception.detect_parts(*views[0])
        dm = perception_wide.find_parts_everywhere(views)
        for p in r["gt"]["parts"]:
            if not (p["goal_seat"] or p["on"]):
                continue
            a, b = found(d0, p), found(dm, p)
            by[r["task"]] += [1, a, b, 0]
            if b:
                errs.append(min(math.dist(d["xy"], p["xy"]) for d in dm))
            if a:
                errs_s.append(min(math.dist(d["xy"], p["xy"]) for d in d0))
            if verbose and not b:
                print("MISS", f.stem, p["part_id"], [round(v, 3) for v in p["xy"]])
    print("| task | goal parts | seen by survey | seen with extra views |\n|---|---|---|---|")
    tot = np.zeros(4, int)
    for t, v in sorted(by.items()):
        tot += v
        print(f"| {t} | {v[0]} | {v[1]} | {v[2]} |")
    print(f"| **total** | {tot[0]} | {tot[1]} | {tot[2]} |")
    if errs:
        print(f"xy error of the kept detection: median {np.median(errs) * 1000:.1f} mm (survey-only median "
              f"{np.median(errs_s) * 1000 if errs_s else float('nan'):.1f} mm)")


if __name__ == "__main__":
    main()
