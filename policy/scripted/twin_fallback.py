"""Twin fallback: plan any instruction's part -> seat goals in the headless twin from survey detections.

Used when no direct skill applies. `plan` labels the detections by size, reads the goals from the instruction
(bolt -> its matching bore, nut -> its matching hex pocket, anything -> tray), skips goals whose seat already holds
a matching part, and asks `twin.plan_in_twin` for the actions; unassigned detections are obstacles, never stand-ins.

`head_check` re-checks a bolt's head direction right after the grasp from the close-up wrist view: the head end of
the visible footprint is wider than the tip end. A contradiction makes the caller open, retreat and re-plan with
that bolt's yaw + pi (`flip`).
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import geom, perception

try:
    from twin import plan_in_twin, seat_positions
except Exception:  # optional twin setup can fail during import
    plan_in_twin = seat_positions = None

# Lying footprints (m): bolts length + head height; nuts across corners (flats * 2/sqrt3).
BOLT_LENGTH = {"bolt_m16x50": 0.060, "bolt_m24x70": 0.085, "bolt_m30x100": 0.119}
NUT_SIZE = {"nut_m24": 0.0416, "nut_m30": 0.0531, "nut_m36": 0.0635}
SEAT_OF = {"bolt_m16x50": "bore_m16", "bolt_m24x70": "bore_m24", "bolt_m30x100": "bore_m30",
           "nut_m24": "hex_m24", "nut_m30": "hex_m30", "nut_m36": "hex_m36"}
SEATED_RADIUS = 0.022
_SMALL = ("smaller", "shorter", "smallest", "shortest", "thinner", "small ", "short ")
_LARGE = ("larger", "longer", "largest", "longest", "bigger", "biggest", "thicker", "large ", "long ", "big ")
_NUT_STANDING_HOLE = 0.03


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def label(d: dict) -> tuple[str, dict]:
    """(kind, twin part) for one survey detection; kind is a KIT id or "clutter"."""
    hole, length, width = d["hole"], d["length"], d["width"]
    if hole > 0.27 and 0.055 < length < 0.075:
        return "washer_m33", {"kind": "washer_m33", "xy": d["xy"], "yaw": d["axis_yaw"], "state": "lying"}
    if 0.03 < hole <= 0.27 and 0.036 < length < 0.075:
        kind = min(NUT_SIZE, key=lambda k: abs(NUT_SIZE[k] - length))
        return kind, {"kind": kind, "xy": d["xy"], "yaw": d["flat_yaw"], "state": "lying"}
    if hole <= 0.05 and length > 0.05 and length > 1.4 * width:
        kind = min(BOLT_LENGTH, key=lambda k: abs(BOLT_LENGTH[k] - length))
        return kind, {"kind": kind, "xy": d["xy"], "yaw": d["head_yaw"], "state": "unknown"}
    if hole < _NUT_STANDING_HOLE and 0.036 < length < 0.07 and width < 0.6 * length:  # a nut on one flat
        kind = min(NUT_SIZE, key=lambda k: abs(NUT_SIZE[k] - length))
        return kind, {"kind": kind, "xy": d["xy"], "yaw": d["axis_yaw"], "state": "standing"}
    return "clutter", {"kind": "clutter", "xy": d["xy"], "yaw": d["axis_yaw"], "state": "lying"}


def clauses(text: str) -> list[tuple[str, str, str]]:
    """(shape, destination, qualifier text) per requested placement, in instruction order.
    A shape without its own destination ("the bolt and the washer in the tray") takes the next one."""
    text = text.lower()
    out, pending = [], []
    for part in re.split(r",? then |, and |\band then\b|;|\. ", text):
        for piece in re.split(r" and (?=(?:the |a |an |put |place |set |seat |insert |drop |move )?"
                              r"(?:\w+ ){0,5}(?:bolt|screw|nut|washer))", part):
            hits = sorted({(piece.find(w), s) for w, s in (("bolt", "bolt"), ("screw", "bolt"), ("nut", "nut"),
                                                            ("washer", "washer")) if w in piece})
            if not hits:
                continue
            after = piece[hits[0][0]:]
            landmarks = ("nearer the tray", "closer to the tray", "farther from the tray", "further from the tray")
            for landmark in landmarks:
                after = after.replace(landmark, "")
            if "pocket" in after or "hex" in after.replace("hex bolt", "").replace("hex nut", ""):
                dest = "pocket"
            elif "hole" in after or "bore" in after:
                dest = "hole"
            elif "tray" in after:
                dest = "tray"
            else:
                pending += [(shape, piece) for _, shape in hits]
                continue
            for shape, qual in pending + [(shape, piece) for _, shape in hits]:
                out.append((shape, dest, qual))
            pending = []
    return out


def _pick(cands, qual: str, tray_xy):
    if not cands:
        return None
    m = re.search(r"\bm(16|24|30|33|36)\b", qual)
    if m:
        named = [c for c in cands if f"_m{m.group(1)}" in c[0]]
        if named:
            return named[0]
    size = (lambda c: BOLT_LENGTH.get(c[0], NUT_SIZE.get(c[0], 0.0)) + 1e-3 * c[2]["length"])
    if tray_xy is not None and any(w in qual for w in ("nearer", "closer", "nearest", "closest")):
        return min(cands, key=lambda c: math.dist(c[1]["xy"], tray_xy))
    if tray_xy is not None and any(w in qual for w in ("farther", "further", "farthest", "furthest")):
        return max(cands, key=lambda c: math.dist(c[1]["xy"], tray_xy))
    if any(w in qual for w in _LARGE):
        return max(cands, key=size)
    return min(cands, key=size)  # "smaller", or a lone part


def goals_for(instruction: str, dets: list[dict], fixture, flips=(), tray_xy=None):
    """(parts, goals) for plan_in_twin; goals is empty when the instruction names nothing left to place.
    `flips`: xy of bolts whose head the post-grasp check saw at the other end (their yaw is turned by pi)."""
    free, seated, seats = _seated(dets, fixture)
    labelled = [(*label(d), d) for d in free]
    goals, chosen = [], []
    for shape, dest, qual in clauses(instruction):
        cands = [c for c in labelled if c[0].startswith(shape) and c not in chosen]
        c = _pick(cands, qual, tray_xy)
        if c is None:
            # "the bolt" may already sit in its hole: done, nothing to plan
            if any(k.startswith(shape) for k in seated.values()):
                continue
            return None, []
        seat = "tray" if dest == "tray" else SEAT_OF.get(c[0])
        if seat is None or (dest != "tray" and (dest == "hole") != seat.startswith("bore")):
            return None, []
        chosen.append(c)
        if seat in seated or seat in {g[1] for g in goals if g[1] != "tray"}:
            continue
        goals.append((c[0], seat))
    first = [c[1] for c in chosen]
    parts = first + obstacles([c[2] for c in labelled if c not in chosen], first)
    parts += [{"kind": kind, "xy": list(seats[s]), "yaw": 0.0, "state": "seated", "seat": s}
              for s, kind in seated.items() if SEAT_OF.get(kind) == s]
    for xy in flips:
        flip(parts, xy)
    return parts, goals


_BOLT_KIT = {16: "bolt_m16x50", 24: "bolt_m24x70", 30: "bolt_m30x100"}


def _seated(dets, fixture):
    """(free detections, {seat: part kind}) - a detection within SEATED_RADIUS of a bore / pocket sits in it."""
    seats = seat_positions(fixture) if seat_positions is not None else {}
    free, seated = [], {}
    for d in dets:
        near = [s for s, xy in seats.items() if s != "tray" and math.dist(xy, d["xy"]) < SEATED_RADIUS]
        if near:  # seen from above, a seated part is its seat's part
            seated[near[0]] = next(k for k, s in SEAT_OF.items() if s == near[0])
        else:
            free.append(d)
    return free, seated, seats


def obstacles(dets, parts, merge: float = 0.03) -> list[dict]:
    """Twin obstacles for the detections not already in `parts`: a piece within `merge` of a listed part is a
    fragment of it (dropped); a kit kind already in the scene becomes generic clutter (the twin has one of each)."""
    out, kinds = [], {p["kind"] for p in parts}
    for d in dets:
        if any(math.dist(d["xy"], p["xy"]) < merge for p in parts + out):
            continue
        part = label(d)[1]
        if part["kind"] in kinds:
            part = {"kind": "clutter", "xy": d["xy"], "yaw": d["axis_yaw"], "state": "lying"}
        kinds.add(part["kind"])
        out.append(part)
    return out


def twin_inputs(goals: list[dict], dets: list[dict], fixture, flips=()):
    """(parts, goals) for plan_in_twin from the goal planner's goals [{"part": det, "seat": .., "kind": .., "size": ..}].
    A bore / pocket goal fixes the part's exact kind; a goal whose seat already holds its part is dropped; every
    other detection is an obstacle. Returns (None, []) when nothing is left to plan."""
    free, seated, seats = _seated(dets, fixture)
    parts, out, used = [], [], set()
    for g in goals:
        d = g["part"]
        if id(d) in used or any(s != "tray" and math.dist(xy, d["xy"]) < SEATED_RADIUS for s, xy in seats.items()):
            continue
        kind, part = label(d)
        seat = g["seat"]
        if seat != "tray":
            kind = next((k for k, s in SEAT_OF.items() if s == seat), None)
            if kind is None or seat in seated:
                continue
            if kind.startswith("bolt") and part["kind"] == "clutter":
                part = {"kind": kind, "xy": d["xy"], "yaw": d["head_yaw"], "state": "unknown"}
            elif kind.startswith("nut") and not part["kind"].startswith("nut"):
                part = {"kind": kind, "xy": d["xy"], "yaw": d["flat_yaw"] if d["hole"] > _NUT_STANDING_HOLE
                        else d["axis_yaw"], "state": "lying" if d["hole"] > _NUT_STANDING_HOLE else "standing"}
        elif kind == "clutter":
            kind = {"bolt": _BOLT_KIT.get(g.get("size") or 0, "bolt_m24x70"), "washer": "washer_m33"}.get(
                g.get("kind"), f"nut_m{g.get('size') or 24}")
            if kind not in SEAT_OF and kind != "washer_m33":
                kind = "nut_m24"
            part = {**part, "kind": kind}
        part = {**part, "kind": kind}
        if kind not in SEAT_OF and kind != "washer_m33":
            continue
        used.add(id(d))
        parts.append(part)
        out.append((kind, seat))
    if not out:
        return None, []
    parts += obstacles(free, parts)
    parts += [{"kind": kind, "xy": list(seats[s]), "yaw": 0.0, "state": "seated", "seat": s} for s, kind in seated.items()]
    for xy in flips:
        flip(parts, xy)
    return parts, out


def flip(parts: list[dict], xy, radius: float = 0.04) -> bool:
    """Turn the bolt nearest `xy` by pi (its head was seen at the other end). False if none is near."""
    bolts = [p for p in parts if p["kind"].startswith("bolt") and p["state"] != "seated"]
    if not bolts:
        return False
    b = min(bolts, key=lambda p: math.dist(p["xy"], xy))
    if math.dist(b["xy"], xy) > radius:
        return False
    b["yaw"] = _wrap(b["yaw"] + math.pi)
    return True


def wrong_head(rgb: np.ndarray, joint_pos, parts, flips, reach: float = 0.03):
    """xy of the bolt just grasped if the close-up view contradicts its planned head direction, else None.
    Each bolt is re-checked once (a flipped bolt keeps its new yaw)."""
    if not parts:
        return None
    tcp = geom.gripperframe(joint_pos)[:3, 3]
    if tcp[2] > perception.TABLE_Z + 0.08:
        return None
    bolts = [p for p in parts if p["kind"].startswith("bolt") and p["state"] != "seated"]
    near = [p for p in bolts if math.dist(p["xy"], tcp[:2]) < reach + 0.5 * BOLT_LENGTH[p["kind"]]]
    if not near:
        return None
    part = min(near, key=lambda p: math.dist(p["xy"], tcp[:2]))
    if any(math.dist(part["xy"], xy) < 0.04 for xy in flips):
        return None
    try:
        ok = head_check(rgb, joint_pos, part)
    except Exception:
        return None
    return [float(v) for v in part["xy"]] if ok is False else None


def head_check(rgb: np.ndarray, joint_pos, part: dict, z: float = perception.TABLE_Z + 0.012,
               ratio: float = 1.25) -> bool | None:
    """After closing on `part` (a lying bolt): True if the close-up wrist view agrees with its head yaw, False if
    it clearly shows the head at the other end, None if it cannot tell."""
    T, f = geom.wrist_camera(joint_pos), geom.focal("wrist")
    hsv = __import__("cv2").cvtColor(rgb, __import__("cv2").COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    ys, xs = np.where((s < 75) & (v > np.percentile(v, 50) + 45))
    if len(xs) < 60:
        return None
    P = geom.to_plane(T, f, np.stack([xs, ys], 1).astype(float), z)[:, :2]
    c = np.asarray(part["xy"], float)
    ax = np.array([math.cos(part["yaw"]), math.sin(part["yaw"])])
    rel = P - c
    along, perp = rel @ ax, rel @ np.array([-ax[1], ax[0]])
    keep = (np.abs(along) < 0.08) & (np.abs(perp) < 0.035)
    along, perp = along[keep], perp[keep]
    if len(along) < 60:
        return None
    lo, hi = np.percentile(along, 2), np.percentile(along, 98)
    band = 0.2 * (hi - lo)
    head = perp[along > hi - band]
    tip = perp[along < lo + band]
    if len(head) < 10 or len(tip) < 10:
        return None
    w_head, w_tip = np.ptp(head), np.ptp(tip)
    if w_head > ratio * w_tip:
        return True
    if w_tip > ratio * w_head:
        return False
    return None
