"""Goal copy: read which parts move and where to from the goal images, independent of the instruction.

The engine renders the goal with the same cameras, lighting and jitter as step 0, the arm at home and only the goal
parts moved (decoys and clutter stay). So:

* a part whose start spot changes between the step-0 and goal views is a goal part (`GoalEvidence.part_change`);
* a seat whose spot changes is a goal seat (`GoalEvidence.seat_change`); every goal names a seat (tray, bore_*,
  hex_*) except a washer put `on` a standing bolt;
* what fills a seat is read from the goal view itself: how high above the seat's top face the change reaches (a bolt
  head stands ~1-2 cm proud of a bore; a washer 5 mm; a nut sits below the top face), seen by all three cameras.

`goal_targets` pairs the moving parts with the changing seats by kind and size (any legal fit: a smaller nut in a
bigger pocket, an M24 bolt in the M30 bore, a small washer over any bore it does not fall through) and returns them
with a confidence. Parts the goal picture shows staying are never returned (a decoy in a seat zeroes the attempt).
"""
from __future__ import annotations

import math

import numpy as np

from . import geom, planner

BORES, POCKETS = planner.BORES, planner.POCKETS
SEAT_SIZE = {"bore_m16": 16, "bore_m24": 24, "bore_m30": 30, "hex_m24": 24, "hex_m30": 30, "hex_m36": 36}
BORE_D = {"bore_m16": 0.020, "bore_m24": 0.028, "bore_m30": 0.035}
POCKET_AF = {"hex_m24": 0.041, "hex_m30": 0.051, "hex_m36": 0.060}
# kit nuts by across-flats footprint (corner-to-corner ~1.15x), washers by outer diameter, bolts by lying length
NUT_FOOT = {12: 0.020, 16: 0.026, 20: 0.032, 24: 0.039, 30: 0.050, 36: 0.062}
WASHER_OD = {12: 0.024, 16: 0.030, 20: 0.037, 33: 0.060}
BOLT_LEN = planner.BOLT_LEN
BOLT_HEAD_AF = {16: 0.024, 24: 0.036, 30: 0.046}
FILLED = 0.25            # seat_change above this: something new sits there in the goal
MOVED = planner.MOVED    # part_change above this: the part leaves its spot
STAYS = planner.STAYS
MAX_COST = 1.6


def _kind(d: dict) -> tuple[str, dict]:
    """(kind, scores) of a detection, small parts included (the planner's kind_scores ignores M12-M20 sizes)."""
    ks = dict(planner.kind_scores(d))
    L, W, hole = d["length"], d["width"], d.get("hole", 0.0)
    D = max(L, W)
    if max(ks.values()) < 0.5 and 0.016 < D < 0.045:
        if hole > 0.2 and abs(L - W) < 0.006:
            ks["washer"] = max(ks["washer"], 0.7)
        elif abs(L - W) < 0.008:
            ks["nut"] = max(ks["nut"], 0.7)
    return max(ks, key=ks.get), ks


def _nearest(table: dict, v: float) -> int:
    return min(table, key=lambda s: abs(table[s] - v))


def part_size(d: dict, kind: str) -> int:
    D = max(d["length"], d["width"])
    if kind == "bolt":
        return _nearest(BOLT_LEN, d["length"])
    if kind == "nut":
        return _nearest(NUT_FOOT, D)
    return _nearest(WASHER_OD, D)


def fit_cost(d: dict, seat: str) -> float:
    """How well a detection fits a seat as its goal: 0 perfect, >= MAX_COST impossible."""
    kind, ks = _kind(d)
    if seat == "tray":
        return 0.7                                    # anything fits the tray; a specific changed seat is preferred
    if seat in POCKETS:
        if ks["nut"] < 0.3:
            return 9.0
        s = part_size(d, "nut")
        if s > SEAT_SIZE[seat]:
            return 9.0                                # a bigger nut does not go in
        return (1.0 - ks["nut"]) + 0.12 * abs(s - SEAT_SIZE[seat]) / 6.0
    # bore: a bolt standing in it, or a washer lying over it
    best = 9.0
    if ks["bolt"] >= 0.3:
        s = part_size(d, "bolt")
        if s / 1000 * 1.0 < BORE_D[seat] and BOLT_HEAD_AF[s] > BORE_D[seat] + 0.001:
            best = (1.0 - ks["bolt"]) + 0.12 * abs(s - SEAT_SIZE[seat]) / 6.0
    if ks["washer"] >= 0.3:
        s = part_size(d, "washer")
        if WASHER_OD[s] > BORE_D[seat] + 0.003:
            # the M33 washer is the bore_m30 one; others are plausible but less likely
            best = min(best, (1.0 - ks["washer"]) + (0.0 if (s, seat) == (33, "bore_m30") else 0.3))
    return best


TRAY_FILLED = 0.2


def tray_change(ev, fixture_pose) -> float:
    """Changed fraction over the tray: the best of five spots along it (two tray parts go to its halves, so the
    centre disc alone can miss them)."""
    fx, fy, fyaw = fixture_pose
    lx, _ = geom.G()["seats_in_fixture_frame"]["tray"]["local_xy"]
    c, s = math.cos(fyaw), math.sin(fyaw)
    best = 0.0
    for v in (-0.08, -0.04, 0.0, 0.04, 0.08):
        p = (fx + c * lx - s * v, fy + s * lx + c * v, -0.183 + 0.008)
        ch = ev.change_at(p, 0.022)
        if ch == ch:
            best = max(best, ch)
    return best


def _what_fills(ev, fixture_pose, seat: str) -> dict:
    """Height profile of the goal-view change over a seat: change fraction at a few heights above its top face."""
    x, y, top = planner.seat_world(fixture_pose, seat)
    prof = {}
    for dz in (0.0, 0.01, 0.02, 0.04, 0.07):
        prof[dz] = ev.change_at((x, y, top + dz), 0.006)
    return prof


def goal_targets(obs_step0: dict | None, fixture_pose, dets: list[dict] | None = None, evidence=None,
                 images=None) -> list[dict]:
    """Targets [{part, goal_xy, goal_yaw, goal_z, upright, seat_guess, confidence, kind, size, cost}].

    obs_step0: the step-0 observation (images, goal images, proprio at home). dets: current detections (survey pose,
    perception.detect_parts); evidence: a prebuilt planner.GoalEvidence (else built from obs_step0)."""
    ev = evidence
    if ev is None:
        cur, goal = images or _decode(obs_step0)
        if not goal:
            return []
        ev = planner.GoalEvidence.from_images(cur, goal, np.asarray(obs_step0["proprio"]["joint_pos"], float),
                                              fixture_pose)
    if fixture_pose is None or not dets:
        return []
    dets = planner._clean(dets, fixture_pose)
    moving = []
    for d in dets:
        if max(d["length"], d["width"]) < 0.016 or d.get("width", 1) < 0.006:
            continue
        ch = ev.part_change(d)
        if ch == ch and ch > MOVED:
            moving.append((ch, d))
    seats = [s for s in (*BORES, *POCKETS) if ev.seat_change.get(s, 0.0) > FILLED]
    tray_ch = tray_change(ev, fixture_pose)
    tray = tray_ch > TRAY_FILLED
    # min-cost assignment of moving parts to filled seats (each seat one part); the rest to the tray if it changes
    best, best_cost = [], None
    parts = [d for _, d in moving]

    def search(i, used, acc, cost):
        nonlocal best, best_cost
        if i == len(parts):
            # every filled seat left unused costs; every part left without a seat costs (tray or nothing)
            total = cost + 0.9 * (len(seats) - len(used))
            if best_cost is None or total < best_cost:
                best, best_cost = list(acc), total
            return
        d = parts[i]
        for s in seats:
            if s in used:
                continue
            c = fit_cost(d, s)
            if c < MAX_COST:
                acc.append((d, s, c)); used.add(s)
                search(i + 1, used, acc, cost + c)
                acc.pop(); used.discard(s)
        if tray:
            acc.append((d, "tray", 0.7))
            search(i + 1, used, acc, cost + 0.7)
            acc.pop()
        acc.append((d, None, 1.2))                    # not placed (moves somewhere we can't name)
        search(i + 1, used, acc, cost + 1.2)
        acc.pop()

    if len(parts) <= 6:
        search(0, set(), [], 0.0)
    out = []
    ch_of = {id(d): c for c, d in moving}
    for d, s, c in best:
        if s is None:
            continue
        kind, ks = _kind(d)
        if s in POCKETS:
            kind = "nut"
        elif s in BORES:
            kind = "washer" if fit_cost(dict(d), s) < 9 and ks["washer"] > ks["bolt"] else "bolt"
        x, y, top = planner.seat_world(fixture_pose, s)
        upright = kind == "bolt" and s in BORES
        goal_yaw = fixture_pose[2]
        if s in POCKETS:
            sd = geom.G()["seats_in_fixture_frame"][s]
            goal_yaw = fixture_pose[2] + sd.get("flat_normal_yaw_rel", 0.0)
        sch = tray_ch if s == "tray" else ev.seat_change.get(s, 0.0)
        conf = float(min(1.0, ch_of[id(d)] / 0.4) * min(1.0, sch / 0.5) * max(0.0, 1.0 - c / MAX_COST))
        out.append({"part": d, "goal_xy": [x, y], "goal_yaw": goal_yaw, "goal_z": top, "upright": upright,
                    "seat_guess": s, "confidence": round(conf, 3), "kind": kind,
                    "size": part_size(d, kind) if kind != "washer" else 33 if part_size(d, "washer") == 33 else part_size(d, "washer"),
                    "cost": round(c, 3), "change": round(ch_of[id(d)], 3)})
    # nearest-to-robot first; pockets / holes before the tray (a placed tray part can't block a seat)
    out.sort(key=lambda t: (t["seat_guess"] == "tray", math.dist(t["part"]["xy"], (0.0, 0.0))))
    return out


def _decode(obs) -> tuple[dict, dict]:
    import base64
    import io
    from PIL import Image

    def rgb(b64):
        with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
            return np.asarray(im.convert("RGB"))
    cur = {k: rgb(v) for k, v in (obs.get("images") or {}).items()}
    goal = {k: rgb(v) for k, v in (obs.get("goal") or {}).items()}
    return cur, goal


def as_goals(targets: list[dict], min_conf: float = 0.15) -> list[dict]:
    """Targets -> planner-style goals {part, seat, kind, size} (what SEAT_SKILLS and the tray path take)."""
    return [{"part": t["part"], "seat": t["seat_guess"], "kind": t["kind"], "size": t["size"], "goal_copy": True,
             "confidence": t["confidence"]} for t in targets if t["seat_guess"] and t["confidence"] >= min_conf]


def describe(targets: list[dict]) -> str:
    return "; ".join(f"{t['kind']} M{t['size']} @({t['part']['xy'][0]:.3f},{t['part']['xy'][1]:.3f}) -> "
                     f"{t['seat_guess']} (conf {t['confidence']:.2f}, cost {t['cost']:.2f})" for t in targets) or "(none)"
