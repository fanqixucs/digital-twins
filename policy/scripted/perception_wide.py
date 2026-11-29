"""Whole-table part finding: the survey view plus extra wrist views over its blind spots.

The survey pose (perception.SURVEY_Q, gripperframe (0.75, 0, 0.40) top-down) sees the table from x ~0.1 to 0.95, but
the two finger pads hide two bands (x 0.33-0.55 at |y| 0.2-0.45: right where parts spawn near the robot), and
anything past x 0.95 or y < -0.6 is out of view or at the image edge (cut). Over the legal spawn region
(engine SPAWN_X 0.33-0.95, SPAWN_Y -0.56-0.28, plus part size) with the pads dilated by 15 px and a 25 px image
border, the survey covers 65%; with EXTRA_VIEWS[0] 94%, with both 99.6% (training/scripts: see goal_copy_dump.py).

The wrist camera rides on the gripper, so the gripper mask (survey_gripper_mask.npy) is the same image region in
every view and perception.detect_parts works unchanged at these poses.

Helpers:
* `extra_views()`: joint targets of the extra views (IK from the survey pose, same top-down family);
* `merge(views)`: one detection list from several (dets, q) views: the same part seen twice is kept once (the copy
  not cut by the image edge / pads, then the one nearer its image centre);
* `unexplained(ev, dets, fixture_pose)`: does the goal picture show more filled seats than the moving parts we see
  explain? Then a wider look is worth its ~5 s;
* `find_parts_everywhere(obs_by_view)`: detect + merge.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from . import geom, ik, perception

# (gripperframe x, y, z, tool yaw offset from the survey's in degrees), picked by greedy coverage of the spawn region
EXTRA_VIEW_SPECS = ((0.85, -0.35, 0.45, 0.0), (0.85, 0.20, 0.45, 90.0))
SAME_PART = 0.03
SIZE_RATIO = 1.30


@lru_cache(maxsize=1)
def extra_views() -> tuple:
    q0 = np.asarray(perception.SURVEY_Q, float)
    R0 = geom.gripperframe(q0)[:3, :3]
    yaw0 = math.atan2(R0[1, 1], R0[0, 1])
    out = []
    for x, y, z, dyaw in EXTRA_VIEW_SPECS:
        q = ik.solve([x, y, z], ik.rot_topdown(yaw0 + math.radians(dyaw)), q0)
        if q is not None:
            out.append(tuple(float(v) for v in q))
    return tuple(out)


def _centrality(d) -> float:
    u, v = d.get("uv", (320.0, 180.0))
    return -math.hypot(u - 320.0, (v - 150.0) * 1.5)


def _similar_extent(a: float, b: float) -> bool:
    return 0 < min(a, b) and max(a, b) <= SIZE_RATIO * min(a, b)


def _matches_clipped(d: dict, sample: dict, current: dict) -> bool:
    return (sample["view"] != d["view"]
            and math.dist(sample["xy"], d["xy"]) < SAME_PART
            and _similar_extent(sample["length"], current["length"])
            and _similar_extent(sample["length"], d["length"])
            and _similar_extent(sample["width"], d["width"])
            and abs(sample.get("hole", 0.0) - d.get("hole", 0.0)) < 0.12)


def merge(views: list[tuple[list[dict], object]]) -> list[dict]:
    """Merge views in survey-first order, retaining earlier uncut centres to match clipped detections."""
    out: list[dict] = []
    uncut_views: list[list[dict]] = []
    for vi, (dets, _q) in enumerate(views):
        for d in dets:
            d = dict(d, view=vi)
            i = next((j for j, o in enumerate(out) if math.dist(o["xy"], d["xy"]) < SAME_PART), None)
            if i is None and d.get("cut") and d.get("edge_cut"):
                i = next((j for j, samples in enumerate(uncut_views)
                          if any(_matches_clipped(d, s, out[j]) for s in samples)), None)
            if i is None:
                out.append(d)
                uncut_views.append([] if d.get("cut") else [d])
                continue
            if not d.get("cut"):
                uncut_views[i].append(d)
            twin = out[i]
            better = (not d.get("cut") and twin.get("cut")) or \
                     (bool(d.get("cut")) == bool(twin.get("cut")) and _centrality(d) > _centrality(twin) + 40)
            if better:
                out[i] = d
    return out


def unexplained(ev, dets: list[dict], fixture_pose, done_seats=(), goals=()) -> bool:
    """True when the goal picture shows something we cannot account for with these detections: more filled seats
    (holes / pockets / tray) than detections that leave their spot."""
    if ev is None or fixture_pose is None:
        return False
    from . import goal_copy, planner
    filled = [s for s in (*planner.BORES, *planner.POCKETS)
              if ev.seat_change.get(s, 0.0) > goal_copy.FILLED and s not in done_seats]
    tray = goal_copy.tray_change(ev, fixture_pose) > goal_copy.TRAY_FILLED and "tray" not in done_seats
    covered = set()
    for g in goals:
        seat = g.get("seat")
        part = g.get("part")
        if seat and part is not None:
            ch = ev.part_change(part)
            if not (ch < planner.STAYS):
                covered.add(seat)
    all_covered = (bool(filled or tray) and all(s in covered for s in filled)
                   and (not tray or filled or "tray" in covered)
                   and len(covered) >= len(goals))
    if all_covered:
        if len(filled) == 1 and not tray:
            return False
        return any(near_pads(g["part"]) and not g.get("reacquire") for g in goals if g.get("part") is not None)
    moving = 0
    for d in planner._clean(list(dets), fixture_pose):
        ch = ev.part_change(d)
        if ch == ch and ch > planner.MOVED and max(d["length"], d["width"]) > 0.016:
            moving += 1
            if near_pads(d):         # a goal part half under a finger pad: its size / kind are guesses
                return True
    return moving < len(filled) + (1 if tray and not filled else 0)


@lru_cache(maxsize=1)
def _pads() -> np.ndarray:
    import cv2
    return cv2.dilate(perception._robot_mask().astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)


def near_pads(d: dict) -> bool:
    """The detection touches the finger pads' image region (within ~15 px): partly hidden in this view."""
    if d.get("view", 0) != 0 or "uv" not in d or d.get("closeup_width") is not None:
        return False
    u, v = int(min(max(d["uv"][0], 0), 639)), int(min(max(d["uv"][1], 0), 359))
    return bool(d.get("cut")) and bool(_pads()[max(0, v - 25):v + 26, max(0, u - 25):u + 26].any())


def find_parts_everywhere(views: list[tuple[np.ndarray, object]]) -> list[dict]:
    """views: [(wrist RGB, joint_pos)] -> merged detections."""
    return merge([(perception.detect_parts(rgb, q), q) for rgb, q in views])
