"""Simulate before you act: helpers for a skill to ask the twin (twin.check) which of its candidate plans seats the
part. Without the twin (import failed) `rank` keeps the skill's own order.

How a skill would call it (e.g. skill_hole, choosing the approach heading of the insert):

    from . import twin_check
    scn = twin_check.scene(policy.fixture, policy._last_q(), policy.gripper, goal, det, dets=survey_dets)
    cands = []
    for dpsi in (40, 30, 50):                          # 2-3 candidate approaches / grasp points
        ins = plan_insert(grasp_path[-1][0], dict(info), policy.fixture, dpsis=(dpsi,))
        if ins:
            cands.append((dpsi, grasp_path + ins))
    best = twin_check.rank(cands, scn, say=policy._say)[0]   # the first one the twin seats, else the skill's first
    # execute grasp_path, then (after the grip check) the insert for `best`

(`plan_insert(..., dpsis=...)` is the one-argument change the skill needs; it loops over DPSI_DEG today.)
"""
from __future__ import annotations

import math
import time

from . import twin_fallback

try:
    from twin.check import check
except Exception:  # optional: the policy runs without the twin
    check = None

MAX_CANDIDATES = 3
BUDGET_S = 6.0          # all candidates of one decision together (one check is ~0.3-0.8 s)


def scene(fixture, q, gripper, goal: dict, det: dict, dets=()) -> dict | None:
    """The perceived scene for twin.check: the goal's part ({"seat", "kind"}) at the skill's (close-up) detection,
    every other survey detection as an obstacle, parts already seated in their seats. None if nothing to place."""
    others = [d for d in dets if math.dist(d["xy"], det["xy"]) > 0.03]
    parts, goals = twin_fallback.twin_inputs([{**goal, "part": det}], [det] + others, fixture)
    if not goals:
        return None
    if parts[0]["state"] == "unknown":      # the skill has already judged it lying (it declines leaning bolts)
        parts[0] = {**parts[0], "state": "lying"}
    return dict(fixture=tuple(fixture), q=[float(v) for v in q], gripper=float(gripper), parts=parts, goals=goals)


def rank(candidates, scn, say=print) -> list:
    """candidates: [(label, plan)] in the skill's own order, plan = [(q, gripper), ...] from the scene's q.
    Returns the labels reordered: the first one the twin seats, then the rest in the skill's order. Stops at the
    first seated verdict; logs each as `twin check: <label> -> seated <bool>`."""
    labels = [c[0] for c in candidates]
    if check is None or scn is None:
        return labels
    t0 = time.monotonic()
    for label, plan in candidates[:MAX_CANDIDATES]:
        if time.monotonic() - t0 > BUDGET_S:
            break
        v = check(plan, scn)
        say(f"twin check: {label} -> seated {v['seated']} ({v['seconds']:.2f}s, collisions {v['collisions']}"
            f"{', protective stop' if v['protective_stop'] else ''})")
        if v["seated"]:
            return [label] + [x for x in labels if x != label]
    return labels
