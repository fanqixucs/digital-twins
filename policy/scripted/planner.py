"""Goal planner: (instruction, detected parts, fixture pose, goal images) -> ordered goals [{part, seat, ...}].

Pure code, no models. Three layers:

1. `parse_instruction(text)` -> list of `Want` (which part: kind, size, comparative / position selector, how many;
   which seat: tray, the matching hole / hex pocket, an explicit sized seat; order).
2. `GoalEvidence` (optional): the step-0 images against the goal images (same cameras, same jitter, same lighting:
   the engine renders the goal with the arm at home and only the goal parts moved). Seats that change are the goal
   seats; parts whose spot changes are the goal parts. Used only to break ties the text leaves open, to resolve
   seats when the size of a part is uncertain, and as a fallback when the text is not understood.
3. `plan_goals(...)` matches wants to detections and returns goals in execution order.

Engine facts (rc_engine/tasks/fixture.py, assets/fixture/fixture_v3.json, assets/fasteners/VENDORED.md):
  bolts M16x50 / M24x70 / M30x100 -> bore_m16 / bore_m24 / bore_m30 (a bolt in the bore of its diameter);
  nuts M24 / M30 / M36 (across flats 36 / 46 / 55 mm) -> hex_m24 / hex_m30 / hex_m36;
  the M33 washer (OD 60) lies flat over bore_m30 (the 35 mm hole); a bolt may stand in that hole `on` it.
  Clutter: nuts and washers M12-M20 (18-37 mm), never bolts, never of a kind that makes the instruction ambiguous.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, replace

import numpy as np

# ------------------------------------------------------------------ kit and seats
BOLT_SIZES = (16, 24, 30)
NUT_SIZES = (24, 30, 36)
BOLT_SEAT = {16: "bore_m16", 24: "bore_m24", 30: "bore_m30"}
NUT_SEAT = {24: "hex_m24", 30: "hex_m30", 36: "hex_m36"}
WASHER_SEAT = "bore_m30"
BORES = ("bore_m16", "bore_m24", "bore_m30")           # by diameter, smallest first
POCKETS = ("hex_m24", "hex_m30", "hex_m36")
# top-down footprint of each task part in the survey view (metres, measured on captured scenes): bolt length,
# nut / washer outer size
BOLT_LEN = {16: 0.060, 24: 0.092, 30: 0.115}
NUT_D = {24: 0.039, 30: 0.050, 36: 0.062}
WASHER_D = 0.058

_NUM = {"two": 2, "three": 3, "both": 2}
_SMALL = ("smaller", "smallest", "shorter", "shortest", "small", "short", "thinner", "thinnest", "lighter", "lightest",
          "little", "littler")
_LARGE = ("larger", "largest", "longer", "longest", "bigger", "biggest", "big", "large", "long", "heavier",
          "heaviest", "thicker", "thickest", "wider", "widest")
_MIDDLE = ("middle", "medium", "mid-sized", "mid-size", "middle-sized")
_KIND_WORDS = {"bolt": "bolt", "bolts": "bolt", "screw": "bolt", "screws": "bolt", "nut": "nut", "nuts": "nut",
               "washer": "washer", "washers": "washer", "ring": "washer", "part": "any", "parts": "any",
               "piece": "any", "pieces": "any", "fastener": "any", "fasteners": "any"}


@dataclass
class Want:
    kind: str                       # bolt | nut | washer | any
    size: int | None = None         # nominal M size named in the text
    select: str | None = None       # small | large | middle | near_tray | far_tray | near_robot | far_robot
    count: int | str = 1            # 1, 2, 3 or "all"
    seat: str = "tray"              # tray | match | <seat id>
    on: str | None = None           # "washer": a bolt standing through the washer
    pose: str | None = None         # "standing": a bolt upright on its head (in the tray)
    pos: int = 0                    # character position in the text (order)

    def __repr__(self) -> str:
        bits = [self.kind] + [f"{k}={v}" for k, v in (("size", self.size), ("select", self.select), ("count", self.count),
                                                        ("seat", self.seat), ("on", self.on),
                                                        ("pose", self.pose)) if v not in (None, 1)]
        return "Want(" + ", ".join(bits) + ")"


# ------------------------------------------------------------------ 1. text
_PART_RE = re.compile(
    r"(?P<det>\b(?:the|a|an|one|both|all|each|every|two|three)\b(?:\s+(?:of\s+)?the)?\s+)?"
    r"(?:(?P<adj>[a-z\-]+)\s+(?:one\s+)?(?:of\s+the\s+(?:two|three|\w+)\s+)?)?"
    r"(?:(?P<size>m\s?\d{2})(?:\s?x\s?\d+)?\s+|(?P<mm>\d{2})\s?mm\s+)?"
    r"(?P<kind>bolts?|screws?|nuts?|washers?|rings?|parts?|pieces?|fasteners?)\b")
_SEAT_RE = re.compile(
    r"\b(?:(?P<adj>[a-z\-]+)\s+)?(?:(?P<size>m\s?\d{2})\s+|(?P<mm>\d{2})\s?mm\s+)?"
    r"(?P<seat>tray|bin|box|(?:hex(?:agonal)?\s+)?(?:pocket|recess|socket)s?|holes?|bores?|fixture)\b")
_POS_RE = re.compile(r"\b(nearer|nearest|closer|closest|farther|farthest|further|furthest)\s+(?:to\s+|from\s+)?"
                     r"(?:the\s+)?(tray|robot|arm|base|fixture|you)\b")


def _size(m: str | None, mm: str | None, kind: str) -> int | None:
    if m:
        return int(re.sub(r"\D", "", m))
    if mm:   # "the 20 mm hole" -> by diameter; parts rarely named in mm
        v = int(mm)
        return {20: 16, 28: 24, 35: 30, 41: 24, 51: 30, 60: 36}.get(v, v)
    return None


def _adj_select(adj: str | None) -> str | None:
    if not adj:
        return None
    if adj in _SMALL:
        return "small"
    if adj in _LARGE:
        return "large"
    if adj in _MIDDLE:
        return "middle"
    return None


_NEG_RE = re.compile(r"\b(?:leave|leaving|not|except|without|ignore|ignoring|avoid|avoiding|don't|do not|never|"
                     r"other than|apart from|instead of)\s+(?:(?:the|any|all|of|those|these|other|two|loose)\s+)*$")
# "all parts but the bolt", "everything but the nuts": "but" means "except" only after all / every / everything
_BUT_RE = re.compile(r"\b(?:all|every|everything|each)\b.{0,30}?\bbut\s+(?:(?:the|any|those|these)\s+)*$")


def _is_negated(t: str, start: int) -> bool:
    return bool(_NEG_RE.search(t[max(0, start - 30): start]) or _BUT_RE.search(t[max(0, start - 45): start]))


_STANDING_RE = re.compile(r"\b(?:upright|standing|stand(?:s|ing)?\b|on its head|head[- ]down|vertical(?:ly)?|"
                          r"on end|head first)")


def is_ordered(text: str) -> bool:
    """The instruction fixes an order ("X, then Y", "first X", "before Y, X"): never reorder its goals."""
    return bool(re.search(r"\b(then|first|before|after|start with|followed by|next|finally|last)\b", (text or "").lower()))


def negated_kinds(text: str) -> set[str]:
    """Kinds the instruction says to leave alone ("leave the nuts", "not the washer", "without the bolts")."""
    t = " " + (text or "").lower().replace("’", "'") + " "
    out = set()
    for m in _PART_RE.finditer(t):
        if _is_negated(t, m.start()):
            out.add(_KIND_WORDS[m.group("kind")])
    return out - {"any"}


def parse_instruction(text: str) -> list[Want]:
    """Wants in execution order. Never raises; returns [] when no part kind is named."""
    t = " " + (text or "").lower().replace("’", "'") + " "
    t = re.sub(r"[;:!?]", ",", t)
    t = re.sub(r"\bm(\d{2})\s*x\s*\d+", r"m\1", t)        # "M16x50" -> "m16"
    t = re.sub(r"\b(hex)-(pocket)", r"\1 \2", t)
    parts = []
    skip: list[tuple[int, int]] = []          # "the bolt nearer the tray": that tray is not a seat
    for m in _PART_RE.finditer(t):
        kind = _KIND_WORDS[m.group("kind")]
        if _is_negated(t, m.start()):
            continue                      # "leave the nuts", "not the washer", "without the clutter"
        det = (m.group("det") or "").strip().split()
        det = det[0] if det else ""
        plural = m.group("kind").endswith("s") and m.group("kind") not in ("parts",) or m.group("kind") == "parts"
        adj = m.group("adj")
        if adj in ("the", "a", "an", "both", "all", "each", "every", "two", "three", "of"):
            det, adj = adj, None
        if adj in ("hex", "matching", "its", "their", "own", "same", "other"):
            adj = None
        count: int | str = 1
        if plural or det in ("both", "all", "each", "every", "two", "three"):
            count = "all" if det in ("all", "each", "every", "") else _NUM.get(det, "all")
            if det in ("the",) and plural:
                count = "all"
        if re.search(r"\bof\s+the\s+\w+\s+$", t[m.start(): m.start("kind")]) and adj:
            count = 1                                  # "the smaller of the two bolts": one bolt
        w = Want(kind, _size(m.group("size"), m.group("mm"), kind), _adj_select(adj), count, pos=m.start("kind"))
        tail = t[m.end(): m.end() + 40]
        pm = _POS_RE.match(tail.lstrip(" ,").removeprefix("that is ").removeprefix("which is ").removeprefix("lying "))
        if pm:
            near = pm.group(1) in ("nearer", "nearest", "closer", "closest")
            ref = "tray" if pm.group(2) in ("tray", "fixture") else "robot"
            w.select = ("near_" if near else "far_") + ref
            ps = _POS_RE.search(t, m.end())
            if ps:
                skip.append(ps.span())
        parts.append(w)
    # drop part words that belong to a seat phrase ("the hole that matches its size" has none; "the bolt's hole" ok)
    seats = []
    for m in _SEAT_RE.finditer(t):
        word = m.group("seat")
        if word == "fixture" or any(a <= m.start("seat") < b for a, b in skip):
            continue
        if word in ("tray", "bin", "box"):
            seats.append((m.start("seat"), "tray"))
            continue
        kind = "pocket" if any(k in word for k in ("pocket", "recess", "socket")) else "hole"
        size = _size(m.group("size"), m.group("mm"), "")
        sel = _adj_select(m.group("adj"))
        seat = "match"
        if size is not None:
            seat = (BOLT_SEAT if kind == "hole" else NUT_SEAT).get(size, "match")
        elif sel is not None:
            order = BORES if kind == "hole" else POCKETS
            seat = {"small": order[0], "middle": order[1], "large": order[2]}[sel]
        seats.append((m.start("seat"), seat if seat != "match" else "match:" + kind))
    if not parts:
        return []
    # each part takes the first seat after it (before the next part's seat), else the last seat before it
    for i, w in enumerate(parts):
        after = [s for p, s in seats if w.pos < p]
        before = [s for p, s in seats if p < w.pos]
        # "Put the bolt and the washer in the tray": a part with no seat before the next part shares the next seat
        seat = after[0] if after else (before[-1] if before else ("tray" if not seats else seats[-1][1]))
        w.seat = seat
    # "through the washer": the bolt goes on the washer (a stacked goal over bore_m30)
    if re.search(r"\b(through|onto|on top of|over|on)\s+(?:the\s+)?washer", t):
        for w in parts:
            if w.kind == "bolt":
                w.on = "washer"
    # a washer mentioned only as the thing a bolt goes through still needs its own goal (first)
    for w in parts:
        if w.kind == "washer" and w.seat.startswith("match"):
            w.seat = WASHER_SEAT
    stack_bolt = next((w for w in parts if w.on == "washer"), None)
    if stack_bolt is not None:
        washer = next((w for w in parts if w.kind == "washer"), None)
        if washer is not None:
            if washer.seat in BORES:
                stack_bolt.seat = washer.seat
            elif stack_bolt.seat in BORES:
                washer.seat = stack_bolt.seat
    if _STANDING_RE.search(t):
        for w in parts:
            if w.kind in ("bolt", "any") and w.seat == "tray":
                w.pose = "standing"
    # order: text order, except "before X, Y" / "X after Y" swaps; washers go before bolts that stand on them
    parts = _ordered(t, parts)
    # merge duplicates ("the washer ... through the washer")
    out: list[Want] = []
    for w in parts:
        if any(o.kind == w.kind and o.size == w.size and o.select == w.select and w.kind != "any" and o.count == w.count
               for o in out) and w.kind == "washer":
            continue
        out.append(w)
    return out


def _ordered(t: str, parts: list[Want]) -> list[Want]:
    parts = sorted(parts, key=lambda w: w.pos)
    if len(parts) == 2:
        a, b = parts
        between = t[a.pos:b.pos]
        head = t[:a.pos]
        if re.search(r"\bbefore\b", head) or re.search(r"\bafter\b", between) and not re.search(r"\bthen\b", between):
            parts = [b, a]
        if re.search(r"\bsecond\b|\blast\b", t[: a.pos + 30]) and re.search(r"\bfirst\b", t[b.pos - 30: b.pos + 30]):
            parts = [b, a]
    washers = [w for w in parts if w.kind == "washer"]
    if washers and any(w.on == "washer" for w in parts):
        parts = washers + [w for w in parts if w.kind != "washer"]
    return parts


# ------------------------------------------------------------------ detections -> kind / size
def _on_fixture(xy, fixture_pose, margin: float = 0.01) -> bool:
    if fixture_pose is None:
        return False
    x, y, yaw = fixture_pose
    dx, dy = xy[0] - x, xy[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    return abs(lx) < 0.125 + margin and abs(ly) < 0.115 + margin


def _clean(dets: list[dict], fixture_pose=None) -> list[dict]:
    """Drop artefacts (a thin 26-px sliver far from the work area) and parts already on the fixture (placed ones),
    and merge a bolt split in two blobs."""
    out = [d for d in dets if d.get("width", 1) > 0.008 and 0.25 < d["xy"][0] < 1.15 and abs(d["xy"][1]) < 0.75
           and not _on_fixture(d["xy"], fixture_pose)]
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(out):
            for b in out[i + 1:]:
                gap = math.dist(a["xy"], b["xy"])
                small = min(a.get("pixels", 999), b.get("pixels", 999)) < 100
                if small and gap < 0.045 and a.get("hole", 0) < 0.1 and b.get("hole", 0) < 0.1 \
                        and max(a["width"], b["width"]) < 0.03:
                    pa, pb = a.get("pixels", 1), b.get("pixels", 1)
                    c = (np.asarray(a["xy"]) * pa + np.asarray(b["xy"]) * pb) / (pa + pb)
                    m = dict(a if pa >= pb else b)
                    m.update(xy=c.tolist(), length=gap + 0.5 * (a["length"] + b["length"]),
                             width=max(a["width"], b["width"]), pixels=pa + pb,
                             axis_yaw=math.atan2(b["xy"][1] - a["xy"][1], b["xy"][0] - a["xy"][0]), merged=True)
                    out = [d for d in out if d is not a and d is not b] + [m]
                    merged = True
                    break
            if merged:
                break
    return out


def footprint(d: dict) -> float:
    return max(d["length"], d["width"])


def kind_scores(d: dict) -> dict[str, float]:
    """Soft kind of one detection (task-sized parts only; clutter scores low everywhere)."""
    L, W, hole = d["length"], d["width"], d.get("hole", 0.0)
    e = L / max(W, 1e-3)
    D = footprint(d)
    # a nut standing on a flat is elongated too (M30: 53 x 28 mm): short footprints need a clearly bolt-like ratio
    # a nut standing on a flat is elongated too (M24: 52 x 24, M30: 53 x 28 mm): a short footprint needs a clearly
    # bolt-like ratio (the M16 bolt lying: 58-67 x 15-25 mm, ratio >= 2.6)
    bolt = 1.0 if (L > 0.075 and e > 1.5) or (L > 0.042 and e > 2.55) else (0.5 if L > 0.042 and e > 1.6 else 0.0)
    on_edge = 0.035 < L < 0.08 and 0.018 < W < 0.034 and 1.4 < e < 2.55 and hole < 0.1
    washer = 0.0
    if 0.052 < D < 0.066 and abs(L - W) < 0.006 and hole > 0.27:
        washer = 1.0
    elif 0.050 < D < 0.068 and abs(L - W) < 0.008:
        washer = 0.5
    elif 0.020 < D <= 0.052 and abs(L - W) < 0.005 and hole > 0.2:
        washer = 0.45                      # a small (M12-M20) washer: "both washers" / "every washer" may mean it
    nut = 0.0
    if bolt < 1.0 and washer < 1.0:
        if 0.036 <= D <= 0.080 and not (hole > 0.27 and D < 0.04):
            round_ = abs(L - W) < 0.008 or 0.12 < hole < 0.27
            nut = (1.0 if D >= 0.040 or hole < 0.25 else 0.5) * (1.0 if round_ else 0.6)
        elif 0.033 <= D < 0.036 and hole < 0.2:
            nut = 0.4
    if on_edge and bolt < 1.0:
        nut = max(nut, 0.6)
    # "any" (e.g. "all parts but the bolt"): as likely a task part as its best kind
    return {"bolt": bolt, "nut": nut, "washer": washer, "any": max(bolt, nut, washer)}


def size_of(d: dict, kind: str) -> int:
    if kind == "bolt":
        return min(BOLT_LEN, key=lambda s: abs(BOLT_LEN[s] - d["length"]))
    if kind == "nut":
        return min(NUT_D, key=lambda s: abs(NUT_D[s] - footprint(d)))
    return 33


def seat_for(kind: str, size: int) -> str:
    if kind == "bolt":
        return BOLT_SEAT.get(size, "bore_m16")
    if kind == "nut":
        return NUT_SEAT.get(size, "hex_m30")
    return WASHER_SEAT


def _metric(d: dict, kind: str) -> float:
    return d["length"] if kind == "bolt" else footprint(d)


# ------------------------------------------------------------------ 2. goal images
def seat_world(fixture_pose, seat: str) -> tuple[float, float, float]:
    from . import geom
    s = geom.G()["seats_in_fixture_frame"][seat]
    x, y, yaw = fixture_pose
    lx, ly = s["local_xy"]
    c, sn = math.cos(yaw), math.sin(yaw)
    return x + c * lx - sn * ly, y + sn * lx + c * ly, float(s["top_z"])


@dataclass
class GoalEvidence:
    """Changed-pixel masks between the step-0 images and the goal images, per camera, plus camera models."""
    masks: dict[str, np.ndarray]
    cams: dict[str, tuple[np.ndarray, float]]
    fixture_pose: tuple | None = None
    seat_change: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_images(cls, cur: dict[str, np.ndarray], goal: dict[str, np.ndarray], joint_pos, fixture_pose=None):
        import cv2
        from . import geom
        masks, cams = {}, {}
        for name in ("wrist", "left", "right"):
            if name not in cur or name not in goal or cur[name] is None or goal[name] is None:
                continue
            a = cv2.GaussianBlur(np.asarray(cur[name]).astype(np.int16), (5, 5), 0)
            b = cv2.GaussianBlur(np.asarray(goal[name]).astype(np.int16), (5, 5), 0)
            diff = np.abs(a - b).max(axis=2)
            m = (diff > 28).astype(np.uint8)
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
            masks[name] = m.astype(bool)
            T = geom.wrist_camera(joint_pos) if name == "wrist" else geom.side_camera(name)
            cams[name] = (T, geom.focal(name))
        ev = cls(masks, cams, fixture_pose)
        if fixture_pose is not None:
            ev.seat_change = {s: ev.change_at(seat_world(fixture_pose, s), 0.018 if s != "tray" else 0.04)
                              for s in (*BORES, *POCKETS, "tray")}
        return ev

    def change_at(self, p3, radius: float) -> float:
        """Changed fraction in a disc of `radius` (metres, at the point's depth) around a base-frame point; the best
        camera (wrist first: its pose is exact; side cameras jitter +-1.5 cm / 1.5 deg)."""
        from . import geom
        best = []
        for name, (T, f) in self.cams.items():
            uv, depth = geom.project(T, f, np.asarray([p3], float))
            if depth[0] <= 0:
                continue
            u, v = uv[0]
            r = max(4.0, f * radius / depth[0])
            if not (r <= u < 640 - r and r <= v < 360 - r):
                continue
            if name == "wrist" and v > 250:          # the gripper fills the bottom of the home wrist view
                continue
            m = self.masks[name]
            y0, y1, x0, x1 = int(v - r), int(v + r) + 1, int(u - r), int(u + r) + 1
            yy, xx = np.mgrid[y0:y1, x0:x1]
            disc = (yy - v) ** 2 + (xx - u) ** 2 <= r * r
            best.append((name == "wrist", float(m[y0:y1, x0:x1][disc].mean())))
        if not best:
            return float("nan")
        wrist = [s for w, s in best if w]
        # wrist first (exact pose). Taking a side camera's change when the wrist shows none was tried: it lets a decoy
        # next to a goal part "move" (side cameras jitter), so a thin washer may read as staying - count words
        # ("both", "every") keep such parts instead (plan_goals)
        return wrist[0] if wrist else max(s for _, s in best)

    def part_change(self, d: dict) -> float:
        r = 0.5 * footprint(d) + 0.004
        return self.change_at((d["xy"][0], d["xy"][1], -0.187 + 0.01), r)

    def filled(self, seats) -> list[str]:
        return [s for s in seats if self.seat_change.get(s, 0.0) > 0.25]


# ------------------------------------------------------------------ 3. plan
def _tray_xy(fixture_pose):
    if fixture_pose is None:
        return (0.52, 0.0)
    x, y, _ = seat_world(fixture_pose, "tray")
    return (x, y)


def _pick(cands: list[dict], want: Want, kind: str, fixture_pose, ev: GoalEvidence | None, n: int) -> list[dict]:
    if not cands:
        return []
    if want.size is not None and kind in ("bolt", "nut"):
        exact = [d for d in cands if size_of(d, kind) == want.size]
        cands = exact or sorted(cands, key=lambda d: abs(size_of(d, kind) - want.size))[:1]
    sel = want.select
    if sel in ("small", "large", "middle"):
        ranked = sorted(cands, key=lambda d: _metric(d, kind))
        if sel == "small":
            return ranked[:n]
        if sel == "large":
            return ranked[::-1][:n]
        return [ranked[len(ranked) // 2]]
    if sel and sel.endswith(("tray", "robot")):
        ref = _tray_xy(fixture_pose) if sel.endswith("tray") else (0.0, 0.0)
        ranked = sorted(cands, key=lambda d: math.dist(d["xy"], ref))
        return ranked[:n] if sel.startswith("near") else ranked[::-1][:n]
    if len(cands) <= n:
        return cands
    # "the bolt" with several bolt-like detections: the goal images say which one leaves the table
    if ev is not None:
        scored = [(ev.part_change(d), d) for d in cands]
        scored = [(s if s == s else -1.0, d) for s, d in scored]
        scored.sort(key=lambda sd: -sd[0])
        if scored[0][0] > 0.15:
            return [d for s, d in scored[:n]]
    # else the most kind-like, largest one (task parts are bigger than clutter)
    return sorted(cands, key=lambda d: (-kind_scores(d)[kind], -_metric(d, kind)))[:n]


def _candidates(dets: list[dict], kind: str, used: set) -> list[dict]:
    pool = [d for d in dets if id(d) not in used]
    if kind == "any":
        return [d for d in pool if max(kind_scores(d).values()) >= 0.5]
    strong = [d for d in pool if kind_scores(d)[kind] >= 1.0]
    weak = [d for d in pool if kind_scores(d)[kind] >= 0.4]
    return strong or weak


def _kind_of(d: dict) -> str:
    ks = kind_scores(d)
    return max(ks, key=ks.get)


def _resolve_seat(seat: str, d: dict, kind: str, ev: GoalEvidence | None, taken: set) -> str:
    return _resolve_seat_src(seat, d, kind, ev, taken)[0]


def _resolve_seat_src(seat: str, d: dict, kind: str, ev: GoalEvidence | None, taken: set) -> tuple[str, str]:
    """(seat, where it came from): "text" (the instruction names it), "evidence" (the goal picture shows it
    filled), "size" (the part's own size; also the tray and washer seats). Skills may put a smaller bolt into a
    larger bore only for "text" / "evidence" seats."""
    if seat == "tray":
        return seat, "size"
    if not seat.startswith("match"):
        return seat, "text"
    return _resolve_seat_inner(seat, d, kind, ev, taken)


def _resolve_seat_inner(seat: str, d: dict, kind: str, ev: GoalEvidence | None, taken: set) -> tuple[str, str]:
    if kind == "any":
        kind = _kind_of(d)
    if kind == "washer":
        return WASHER_SEAT, "size"
    want_type = "pocket" if kind == "nut" else "hole"
    if seat.endswith(":pocket") and kind == "bolt":
        want_type = "pocket"
    own = seat_for(kind, size_of(d, kind))
    if ev is not None and ev.seat_change:
        group = BORES if want_type == "hole" else POCKETS
        filled = [s for s in ev.filled(group) if s not in taken]
        if len(filled) == 1 or (filled and own not in filled):
            # the goal picture shows which seat of this type is used; trust it over a size guess from pixels
            return (own if own in filled else max(filled, key=lambda s: ev.seat_change[s])), "evidence"
    return own, "size"


def plan_goals(instruction: str, dets: list[dict], fixture_pose=None, goal_images=None, cams=None,
               joint_pos=None, evidence: GoalEvidence | None = None, done=(), track=(), *,
               refine_bores: bool = False) -> list[dict]:
    """Ordered goals [{"part": det, "seat": seat_id, "kind": .., "size": .., "on": ..}].

    goal_images / cams: {camera: RGB array} of the goal and of the step-0 view (with the arm at home, `joint_pos`
    the step-0 joints) - or pass a prebuilt `evidence`. Only parts the instruction (or, failing that, the goal
    picture) asks for are returned, so a decoy is never picked on purpose.

    done: goals already placed this episode ({"kind", "seat"} dicts, e.g. earlier results of this function). Each
    one uses up the want it satisfied (and its seat), so a re-plan after a placement never repeats a want with
    whatever part is left - e.g. the bolt as "the nut" once the nut is in its pocket.
    track: xy of parts planned earlier this episode. A missed grasp can nudge a part off its start spot, where the
    goal picture shows no change any more; a detection within TRACK_R of a tracked spot still counts as moving."""
    dets = _clean(dets or [], fixture_pose)
    ev = evidence
    if ev is None and goal_images is not None and cams is not None and joint_pos is not None:
        try:
            ev = GoalEvidence.from_images(cams, goal_images, joint_pos, fixture_pose)
        except Exception:  # pragma: no cover - evidence is optional
            ev = None
    original_evidence = ev
    if ev is not None and track:
        ev = _Tracked(ev, [tuple(xy) for xy in track])
    wants = parse_instruction(instruction)
    goals: list[dict] = []
    used: set = set()
    taken: set = {g["seat"] for g in done if g.get("seat") and g["seat"] != "tray"}
    if not wants:
        return _from_evidence(dets, ev, taken, len(done))
    wants = _remaining(wants, list(done))
    # kinds the text names to move, plus kinds it excludes ("leave the nuts"): a fallback never takes either
    named = {w.kind for w in wants} | negated_kinds(instruction)
    if "only" in (instruction or "").lower().split():          # "place only the bolt": every other kind is excluded
        named |= {"bolt", "nut", "washer"}
    slots: list[list[dict]] = [[] for _ in wants]
    nut_first = (is_ordered(instruction) and len(wants) == 2
                 and [w.kind for w in wants] == ["nut", "bolt"] and wants[0].seat != "tray")
    # pass 1: wants whose own kind has candidates; pass 2 (goal images only): the rest may take a moving part of
    # no recognised kind - never one that looks like another named kind
    for fallback in (False, True):
        for i, w in enumerate(wants):
            if slots[i] or (fallback and ev is None):
                continue
            if w.on == "washer":
                base = next((g for g in done if g.get("kind") == "washer" and g.get("seat") in BORES), None)
                if base is None:
                    continue
                w = replace(w, seat=base["seat"])
            slots[i] = _plan_want(w, dets, fixture_pose, ev, used, taken, fallback, named,
                                  prefer_compact_nut=nut_first and i == 0)
    for sl in slots:
        goals += sl
    if refine_bores and not done and len(wants) == len(goals) == 1 and original_evidence is not None:
        w, g = wants[0], goals[0]
        if (w.kind == "bolt" and w.count == 1 and w.size is None and w.select is None
                and w.seat in ("match", "match:hole") and g["seat"] in BORES and g["seat_from"] == "size"):
            source = g["part"]
            moving = [d for d in dets if footprint(d) > 0.025 and original_evidence.part_change(d) > MOVED]
            if (len(moving) == 1 and moving[0] is source
                    and all(d is source or math.dist(d["xy"], source["xy"]) >= 0.05 for d in dets)):
                g["refine_bore"] = True
    return goals


TRACK_R = 0.05


class _Tracked:
    """GoalEvidence whose part_change is 1 near the parts planned earlier (they may have been nudged)."""
    def __init__(self, ev, track):
        self.ev, self.track = ev, track
        self.seat_change = ev.seat_change

    def part_change(self, d):
        if any(math.dist(d["xy"], xy) < TRACK_R for xy in self.track):
            return 1.0
        return self.ev.part_change(d)

    def change_at(self, p3, radius):
        return self.ev.change_at(p3, radius)

    def filled(self, seats):
        return self.ev.filled(seats)


def _remaining(wants: list[Want], done: list[dict]) -> list[Want]:
    """The wants (or the rest of a multi-part want) not yet satisfied by the placed goals, in order."""
    out = []
    for w in wants:
        if w.count == "all":                      # "every washer": keep going while parts of that kind remain
            for g in [g for g in done if w.kind in ("any", g.get("kind"))]:
                done.remove(g)
            out.append(w)
            continue
        k = int(w.count)
        for g in [g for g in done if w.kind in ("any", g.get("kind")) and _seat_ok(w, g.get("seat", ""))][:k]:
            done.remove(g)
            k -= 1
        if k > 0:
            out.append(replace(w, count=k) if k != w.count else w)
    return out


def _seat_ok(w: Want, seat: str) -> bool:
    if w.seat == "tray" or seat == "tray":
        return w.seat == seat
    return not w.seat.startswith("match") and w.seat == seat or w.seat.startswith("match") and seat != "tray"


def _sure_kind(d: dict, w: Want) -> bool:
    """Only "every <kind>" may keep a certain-kind part the goal picture misses (a thin washer)."""
    return w.count == "all" and w.kind != "any" and kind_scores(d)[w.kind] >= 1.0


SIZE_SELECTORS = ("small", "large", "middle")
SIZE_MARGIN = 0.008  # require a measurable difference from other detections of this kind


def shorter_tray_bolt_want(text: str, evidence: GoalEvidence | None) -> bool:
    wants = parse_instruction(text)
    return evidence is not None and bool(evidence.filled(["tray"])) and len(wants) == 1 and (
        wants[0].kind, wants[0].select, wants[0].seat, wants[0].count) == ("bolt", "small", "tray", 1)


def recover_shorter_tray_bolt(dets, local, fixture_pose, evidence: GoalEvidence) -> list[dict]:
    """Use a shadow-tolerant view only when it reveals a shorter bolt at a uniquely moving source."""
    survey = _clean(dets, fixture_pose)
    rivals = [d for d in survey if kind_scores(d)["bolt"] == 1.0]
    if not rivals or not all(evidence.part_change(d) < STAYS for d in rivals):
        return []
    moving = [d for d in _clean(local, fixture_pose)
              if kind_scores(d)["bolt"] == 1.0 and evidence.part_change(d) > MOVED]
    if len(moving) != 1:
        return []
    d = moving[0]
    if not any(p["hole"] <= 0.05 and math.dist(p["xy"], d["xy"]) < TRACK_R for p in survey):
        return []
    if any(r["length"] - d["length"] < SIZE_MARGIN or math.dist(r["xy"], d["xy"]) < TRACK_R for r in rivals):
        return []
    return [{"part": d, "seat": "tray", "kind": "bolt", "seat_from": "size", "size": size_of(d, "bolt"),
             "shadow_recovered": True}]


def _size_selection_agrees(d: dict, w: Want, candidates: list[dict]) -> bool:
    value = _metric(d, w.kind)
    differences = [value - _metric(other, w.kind) for other in candidates if d is not other]
    if not differences or any(abs(delta) < SIZE_MARGIN for delta in differences):
        return False
    if w.select == "small":
        return all(delta < 0 for delta in differences)
    if w.select == "large":
        return all(delta > 0 for delta in differences)
    return sum(delta > 0 for delta in differences) == (len(differences) + 1) // 2


def _size_selection_confirmed(d: dict, w: Want, candidates: list[dict], ev: GoalEvidence | None,
                              seat: str, seat_from: str) -> bool:
    if _size_selection_agrees(d, w, candidates):
        return True
    own = seat_for(w.kind, size_of(d, w.kind))
    if ev is not None and w.kind == "bolt" and w.select == "small" and seat_from in ("text", "evidence") and seat in BORES \
            and BORES.index(seat) > BORES.index(own):
        # A clipped rival can disappear from the size comparison or appear shorter than the moving bolt.
        # An upsized marked bore corroborates the smaller bolt when the images show every rival staying.
        images = ev.ev if isinstance(ev, _Tracked) else ev
        if images.filled(BORES) == [seat] and images.part_change(d) > MOVED \
                and all(p is d or images.part_change(p) < STAYS for p in candidates):
            return True
    if ev is None or any(other is not d for other in candidates) or not ev.part_change(d) > MOVED:
        return False
    # A lone detection can satisfy an extreme size if the matching destination independently confirms it.
    group = BORES if w.kind == "bolt" else POCKETS
    ends = {"small": group[0], "large": group[-1]}
    return own == ends.get(w.select) and ev.filled(group) == [own]


def _plan_want(w: Want, dets, fixture_pose, ev, used: set, taken: set, fallback: bool, named: set,
               prefer_compact_nut: bool = False) -> list[dict]:
    goals: list[dict] = []
    if True:
        n = {"all": 99}.get(w.count, w.count) if isinstance(w.count, str) else int(w.count)
        cands = _candidates(dets, w.kind, used)
        if w.kind != "any":
            rivals = named - {w.kind, "any"}
            mine = [d for d in cands if all(kind_scores(d)[k] <= kind_scores(d)[w.kind] for k in rivals)]
            cands = mine or [d for d in cands if all(kind_scores(d)[k] < 1.0 for k in rivals)]
        size_comparison = w.seat != "tray" and w.select in SIZE_SELECTORS and w.kind in ("bolt", "nut")
        named_size = w.size is not None and w.kind in ("bolt", "nut")
        comparison_pool = cands
        if size_comparison:
            comparison_pool = list(cands)
            # An edge-on part can be too weak to grasp from the survey but still provide a size comparison.
            for d in dets:
                if id(d) in used or d in cands:
                    continue
                scores = kind_scores(d)
                strength = scores[w.kind]
                if 0.4 <= strength < 1.0 and all(scores[k] <= strength for k in rivals):
                    comparison_pool.append(d)
        if (w.count == "all" or (isinstance(w.count, int) and w.count > 1)) and w.kind in ("nut", "washer", "bolt"):
            pool = [d for d in dets if id(d) not in used]
            weak = [d for d in pool if kind_scores(d)[w.kind] >= 0.4]
            strong = [d for d in pool if kind_scores(d)[w.kind] >= 1.0]
            # "both washers": the second may be a small one; the goal picture (if any) confirms it moves
            cands = weak if ev is not None else (strong if len(strong) >= n else weak)
        exact = isinstance(w.count, int) and w.count > 1 and len(cands) == w.count and w.kind != "any"
        compact = []
        if prefer_compact_nut and ev is not None and w.count == 1 and w.size is None and w.select is None:
            # A bolt can split into a shank and a nut-sized blob. Prefer an isolated compact nut
            # at a changed source over this long, narrow fragment, even if its change signal is weaker.
            pockets = ev.filled(POCKETS)
            if len(pockets) == 1:
                compact = [d for d in dets if id(d) not in used and ev.part_change(d) >= STAYS
                           and seat_for("nut", size_of(d, "nut")) == pockets[0]
                           and (d["hole"] >= 0.12 or (ev.part_change(d) > MOVED and
                                d["length"] < 1.85 * d["width"] and kind_scores(d)["nut"] >= 0.6))]
        if len(compact) == 1:
            cands = compact
        elif ev is not None and not exact:
            others = [d for d in dets if any(kind_scores(d)[k] >= 1.0 for k in named - {w.kind, "any"})]
            sure = [d for d in cands if w.count == "all" and kind_scores(d)[w.kind] >= 1.0]
            cands = _by_evidence(cands, [d for d in dets if d not in others] if fallback else [], used, ev)
            cands += [d for d in sure if d not in cands]
            if not cands:
                return []         # nothing that the goal picture moves: placing a part that stays would risk a decoy
        if ev is not None and w.seat.startswith("match") and w.kind in ("bolt", "nut") and len(cands) > n \
                and w.size is None and w.select is None:
            group = POCKETS if w.kind == "nut" else BORES
            fits = [d for d in cands if seat_for(w.kind, size_of(d, w.kind)) in ev.filled(group)
                    and seat_for(w.kind, size_of(d, w.kind)) not in taken]
            if fits:
                cands = fits
        if ev is not None:
            cands = [d for d in cands if not ev.part_change(d) < STAYS or _sure_kind(d, w) or exact]
        chosen = _pick(cands, w, w.kind, fixture_pose, ev, n)
        if w.count != "all" and isinstance(w.count, int) and w.count > 1:
            chosen = chosen[: w.count]
        # several of the same kind: bigger first is not better in general; keep nearest-to-robot first (shorter moves)
        for d in sorted(chosen, key=lambda d: math.dist(d["xy"], (0.0, 0.0))) if len(chosen) > 1 else chosen:
            kind = w.kind if w.kind != "any" else _kind_of(d)
            size = size_of(d, kind) if kind != "washer" else 33
            if named_size and size != w.size:
                continue
            seat, seat_from = _resolve_seat_src(w.seat, d, kind, ev, taken)
            if (size_comparison or named_size) and seat_from == "evidence" and int(seat[-2:]) < size:
                seat, seat_from = _resolve_seat_src(w.seat, d, kind, None, taken)
            if size_comparison and not _size_selection_confirmed(d, w, comparison_pool, ev, seat, seat_from):
                continue
            if seat != "tray" and seat in taken and w.on != "washer":
                continue          # that seat is already used (placed earlier / planned above): never a second part
            used.add(id(d))
            if seat != "tray" and w.on != "washer":
                taken.add(seat)
            goals.append({"part": d, "seat": seat, "kind": kind, "seat_from": seat_from,
                          "size": size,
                          **({"matching_size_select": w.select} if size_comparison and
                             not named_size and w.seat.startswith("match") else {}),
                          **({"pose": w.pose} if w.pose else {}),
                          **({"on": "washer"} if w.on == "washer" and kind == "bolt" else {})})
    return goals


MOVED, STAYS = 0.12, 0.05


def _by_evidence(cands: list[dict], dets: list[dict], used: set, ev: GoalEvidence) -> list[dict]:
    """Goal parts leave their spot in the goal picture; decoys and clutter stay. Keep the candidates that move; if
    none of them does (the target was not recognised as its kind: a standing bolt seen as its head, a bolt broken
    in two blobs), take the unused part-sized detections that move."""
    ch = {id(d): ev.part_change(d) for d in (*dets, *cands)}
    moved = [d for d in cands if ch[id(d)] > MOVED]
    if moved:
        return moved
    unknown = [d for d in cands if not ch[id(d)] == ch[id(d)] or STAYS <= ch[id(d)] <= MOVED]   # nan: not in view
    if unknown:
        return unknown
    return [d for d in dets if id(d) not in used and ch[id(d)] > MOVED and footprint(d) > 0.025]


def _from_evidence(dets: list[dict], ev: GoalEvidence | None, taken0=(), n_done: int = 0) -> list[dict]:
    """No part named: the parts whose spot changes go to the seats that change (by kind)."""
    if ev is None:
        return []
    moving = sorted(((ev.part_change(d), d) for d in dets if footprint(d) > 0.025),
                    key=lambda sd: -(sd[0] if sd[0] == sd[0] else -1))
    moving = [(s, d) for s, d in moving if s > MOVED]
    tray = ev.seat_change.get("tray", 0) > 0.25
    holes, pockets = ev.filled(BORES), ev.filled(POCKETS)
    out, taken = [], set(taken0)
    # nut-like parts to the changed pockets first, the rest to the changed holes (by size), else the tray
    for s, d in sorted(moving, key=lambda sd: -kind_scores(sd[1])["nut"]):
        kind = _kind_of(d)
        seat_from = "evidence"
        if kind == "nut" and [p for p in pockets if p not in taken]:
            seat, seat_from = _resolve_seat_src("match:pocket", d, "nut", ev, taken)
        elif [h for h in holes if h not in taken]:
            kind = kind if kind in ("bolt", "washer") else "bolt"
            seat, seat_from = _resolve_seat_src("match:hole", d, kind, ev, taken)
        elif tray:
            seat = "tray"
        else:
            continue
        if seat != "tray":
            taken.add(seat)
        out.append({"part": d, "seat": seat, "kind": kind, "seat_from": seat_from,
                    "size": size_of(d, kind) if kind != "washer" else 33})
    return out


def describe(goals: list[dict]) -> str:
    return "; ".join(f"{g['kind']} M{g['size']} @({g['part']['xy'][0]:.3f},{g['part']['xy'][1]:.3f}) -> {g['seat']}"
                     + (" on washer" if g.get("on") else "") for g in goals) or "(none)"
