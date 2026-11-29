"""Vision-language goal planner: Qwen3-VL-8B-Instruct as a fallback / arbiter for the rule planner (planner.py).

Set-of-marks prompt: the step-0 wrist view (and the survey view) with every detected part tagged P1..Pn and every
fixture seat tagged (T, B16, B24, B30, H24, H30, H36), the goal views with the same tags, the side views, the
instruction and each part's measured footprint. Qwen answers strict JSON {"goals": [{part, kind, size, target,
through?}], "leave": [...]}; `parse_reply` validates it against the tags and the legal part / seat combinations and
returns goals in planner.plan_goals' format ({part: det, seat, kind, size[, on]}).

Runtime: weights from $RC_WEIGHTS_DIR/qwen3-vl-8b-instruct (default /weights; override the folder with
RC_VLM_WEIGHTS), CUDA only. If torch, transformers,
the weights or a GPU are missing the module reports `available() == False` and the policy behaves exactly as without
it. RC_VLM=0 disables it, RC_VLM=1 forces an attempt (still needs weights + GPU).

Everything except `QwenRunner` is pure numpy / cv2 / PIL so the request building, parsing and arbitration can be
tested and evaluated without a GPU (training/vlm/).
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SUBDIR = "qwen3-vl-8b-instruct"      # the model's folder inside the weights snapshot (training/vlm/stage_weights.py)
WEIGHT_DIRS = tuple(f"{root}/{SUBDIR}" for root in dict.fromkeys((os.environ.get("RC_WEIGHTS_DIR") or "/weights",
                                                                   "/weights")))
SEAT_TAGS = {"T": "tray", "B16": "bore_m16", "B24": "bore_m24", "B30": "bore_m30",
             "H24": "hex_m24", "H30": "hex_m30", "H36": "hex_m36"}
TAG_OF_SEAT = {v: k for k, v in SEAT_TAGS.items()}
TABLE_Z = -0.187
WRIST_ROWS = 260            # the home wrist view: rows below this are the gripper
MAX_NEW_TOKENS = 400        # greedy; a "changes" list first needs ~250 tokens
# prompt style flags (training/vlm/RESULTS.md): pose (goal pose lying/standing), changes (reason first), diff (boxes
# on the goal views where the goal picture differs), guess (our measured kind/size per part), noside, nosurvey
STYLE = frozenset(f for f in os.environ.get("RC_VLM_STYLE", "pose,guess,diff").split(",") if f)

PART_COL, SEAT_COL = (255, 230, 0), (255, 0, 200)


# ------------------------------------------------------------------ request
@dataclass
class Request:
    prompt: str
    images: list                     # PIL images in prompt order
    parts: dict                      # "P1" -> det
    image_notes: list = field(default_factory=list)
    max_new_tokens: int = 220        # a plain goals list is < 150 tokens; "changes" first needs ~400


def _pil(a):
    from PIL import Image
    return Image.fromarray(np.ascontiguousarray(a).astype(np.uint8))


def _tag(img: np.ndarray, uv, text: str, col, scale: float = 0.55, ring: float | None = None, dy: int = 0) -> None:
    import cv2
    u, v = int(round(uv[0])), int(round(uv[1]))
    if ring:
        cv2.circle(img, (u, v), int(ring), col, 1, cv2.LINE_AA)
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x0, y0 = u - w // 2 - 2, v + dy - h // 2 - 3
    x0 = min(max(x0, 0), img.shape[1] - w - 4); y0 = min(max(y0, 0), img.shape[0] - h - 6)
    cv2.rectangle(img, (x0, y0), (x0 + w + 4, y0 + h + 6), col, -1)
    cv2.putText(img, text, (x0 + 2, y0 + h + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)


def _seat_points(fixture_pose) -> dict:
    from . import geom
    x, y, yaw = fixture_pose
    c, s = math.cos(yaw), math.sin(yaw)
    out = {}
    for tag, seat in SEAT_TAGS.items():
        st = geom.G()["seats_in_fixture_frame"][seat]
        lx, ly = st["local_xy"]
        z = st["floor_z"] + 0.005 if seat == "tray" else st["top_z"]
        out[tag] = (x + c * lx - s * ly, y + s * lx + c * ly, z)
    return out


def _proj(T, f, pts):
    from . import geom
    uv, depth = geom.project(T, f, np.asarray(pts, float))
    return uv, depth


def _footprint_note(d: dict) -> str:
    from . import planner
    L, W = 1000 * d["length"], 1000 * d["width"]
    ks = planner.kind_scores(d)
    guess = max(ks, key=ks.get) if max(ks.values()) >= 0.5 else "small/unclear"
    hole = " with a hole" if d.get("hole", 0) > 0.12 else ""
    return f"{L:.0f} x {W:.0f} mm{hole} (detector guess: {guess})"


def _diff_boxes(img: np.ndarray, mask: np.ndarray, scale: int = 1, min_px: int = 30) -> None:
    """Red rectangles around the changed regions (GoalEvidence mask) of one view."""
    import cv2
    n, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)), 8)
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if a < min_px:
            continue
        cv2.rectangle(img, (int(x * scale) - 3, int(y * scale) - 3), (int((x + w) * scale) + 3, int((y + h) * scale) + 3),
                      (255, 30, 30), 2)


def _guess_note(d: dict) -> str:
    from . import planner
    ks = planner.kind_scores(d)
    kind = max(ks, key=ks.get) if max(ks.values()) >= 0.5 else None
    L, W = 1000 * d["length"], 1000 * d["width"]
    if kind is None:
        return f"small part, probably clutter ({L:.0f} x {W:.0f} mm)"
    if kind == "washer":
        return f"likely a washer, {'M33' if d['length'] > 0.045 else 'M20 or smaller'} ({L:.0f} x {W:.0f} mm)"
    size = planner.size_of(d, kind)
    pose = "standing or leaning" if kind == "bolt" and d["length"] < 0.75 * {16: 0.06, 24: 0.085, 30: 0.119}[size] \
        else "lying"
    return f"likely an M{size} {kind}, {pose} ({L:.0f} x {W:.0f} mm)"


def build_request(instruction: str, dets: list[dict], fixture_pose, cur: dict, goal: dict, joint_pos0,
                  survey=None, survey_q=None, side_views: bool = True, style=None, evidence=None) -> Request:
    """cur / goal: {camera: RGB uint8 (360, 640, 3)} at step 0 (arm at home). dets: survey detections (base
    frame xy; `uv` in the survey image). survey / survey_q: the survey wrist image and its joints (optional)."""
    from . import geom
    style = STYLE if style is None else frozenset(style)
    side_views = side_views and "noside" not in style
    if "nosurvey" in style:
        survey = None
    masks = getattr(evidence, "masks", None) or {} if "diff" in style else {}
    dets = [d for d in dets]
    tags = {f"P{i + 1}": d for i, d in enumerate(sorted(dets, key=lambda d: (round(d["xy"][1], 2), d["xy"][0])))}
    seats = _seat_points(fixture_pose) if fixture_pose is not None else {}
    T, f = geom.wrist_camera(joint_pos0), geom.focal("wrist")
    images, notes = [], []
    k = 2                              # upscale of the wrist crop
    for which, src in (("now", cur), ("goal", goal)):
        im = np.asarray(src["wrist"])[:WRIST_ROWS]
        import cv2
        im = cv2.resize(im, (im.shape[1] * k, im.shape[0] * k), interpolation=cv2.INTER_CUBIC).copy()
        if seats:
            uv, dep = _proj(T, f, list(seats.values()))
            for (tag, _), (u, v), z in zip(seats.items(), uv, dep):
                if z > 0 and 0 <= u < 640 and 0 <= v < WRIST_ROWS:
                    _tag(im, (u * k, v * k), tag, SEAT_COL, 0.5, ring=None, dy=-16 if which == "goal" else 0)
        if tags:
            uv, dep = _proj(T, f, [(d["xy"][0], d["xy"][1], TABLE_Z + 0.01) for d in tags.values()])
            for (tag, d), (u, v), z in zip(tags.items(), uv, dep):
                if z > 0 and 0 <= u < 640 and 0 <= v < WRIST_ROWS:
                    r = max(8.0, k * f * 0.5 * max(d["length"], d["width"]) / z + 6)
                    _tag(im, (u * k, v * k), tag, PART_COL, 0.5, ring=r, dy=-int(r) - 8)
        if which == "goal" and "wrist" in masks:
            _diff_boxes(im, np.asarray(masks["wrist"])[:WRIST_ROWS], k)
        images.append(_pil(im))
    notes += ["Image 1: the table NOW from the wrist camera (top of the view, enlarged x2).",
              "Image 2: the GOAL from the same camera: the finished scene, arm parked. The tags are drawn at the "
              "same places as in image 1 (a part tag on empty table means that part was moved away)."
              + (" Red boxes mark the places that differ between NOW and GOAL." if "wrist" in masks else "")]
    if survey is not None and tags:
        im = np.asarray(survey).copy()
        for tag, d in tags.items():
            if "uv" in d:
                r = 10 + 0.5 * max(d["length"], d["width"]) * 400
                _tag(im, d["uv"], tag, PART_COL, 0.45, ring=r, dy=-int(r) - 6)
        images.append(_pil(im))
        notes.append(f"Image {len(images)}: the table NOW from straight above (same part tags).")
    if side_views:
        for cam in ("left", "right"):
            if cam in cur and cam in goal:
                g_im = np.asarray(goal[cam]).copy()
                if cam in masks:
                    _diff_boxes(g_im, np.asarray(masks[cam]))
                images += [_pil(cur[cam]), _pil(g_im)]
                notes.append(f"Images {len(images) - 1}-{len(images)}: {cam} side camera, NOW then GOAL (no tags"
                             + ("; red boxes = differences" if cam in masks else "") + ").")
    lines = [f"  {t}: {_guess_note(d) if 'guess' in style else _footprint_note(d)}" for t, d in tags.items()]
    schema = SCHEMA_POSE if "pose" in style else SCHEMA
    if "changes" in style:
        schema = CHANGES + schema.replace('{{"goals"', '{{"changes": [...], "goals"', 1)
    prompt = PROMPT.format(instruction=instruction.strip(), notes="\n".join(notes),
                           parts="\n".join(lines) or "  (none detected)",
                           measured="Our detector's guess for each part (sizes can be off; trust the pictures):"
                           if "guess" in style else "Measured top-down footprint of each part:",
                           schema=schema.format())
    return Request(prompt, images, tags, notes, 400 if "changes" in style else 220)


PROMPT = """A UR robot arm must do one task on a table with a cyan fixture.
Task instruction: "{instruction}"

{notes}

Tags: yellow P1, P2, ... are the loose parts found on the table. Magenta tags are the fixture seats:
  T = the tray (long open box along one side of the fixture)
  B16, B24, B30 = round vertical holes of 20, 28, 35 mm (for M16x50, M24x70, M30x100 bolts)
  H24, H30, H36 = hexagonal pockets for M24, M30, M36 nuts (41, 51, 60 mm)
{measured}
{parts}
Kit: bolts M16x50, M24x70, M30x100 (hex head + threaded shank; may lie, lean or stand); nuts M24, M30, M36 (hexagon
with a hole); washers (thin flat rings, M33 = 60 mm, M20 = 37 mm). Small M12-M20 nuts and washers are usually
clutter. A washer may lie flat over a round hole; a bolt may stand in a hole through a washer lying over it; a washer
may be dropped over a bolt standing on the table. A part may go to a seat that is not "its" size if the instruction
or the goal picture says so.

Work out which parts the task moves and where each one ends up. The GOAL images show the true end state: compare
them with the NOW images (which parts left their place, which seats are now filled) and check it against the
instruction. Parts the instruction says to leave, decoys and clutter stay where they are.

{schema}"""

SCHEMA = """Reply with JSON only, no other text:
{{"goals": [{{"part": "P<k>", "kind": "bolt|nut|washer", "size": "M<size>", "target": "<seat tag>"}}], "leave": ["P<j>", ...]}}
target: T, B16, B24, B30, H24, H30, H36, or "on P<k>" (a washer dropped over the standing bolt P<k>).
For a bolt put through a washer into a hole add "through": "P<washer>" and list the washer's own goal first.
List goals in the order they should be done."""

SCHEMA_POSE = """Reply with JSON only, no other text:
{{"goals": [{{"part": "P<k>", "kind": "bolt|nut|washer", "size": "M<size>", "target": "<seat tag>", "pose": "lying|standing"}}], "leave": ["P<j>", ...]}}
target: T, B16, B24, B30, H24, H30, H36, or "on P<k>" (a washer dropped over the standing bolt P<k>).
pose: how the part ends up. Use "standing" for a bolt that ends upright on its head in the tray (T), otherwise "lying".
For a bolt put through a washer into a hole add "through": "P<washer>" and list the washer's own goal first.
List goals in the order they should be done."""

CHANGES = """First list what changes between NOW and GOAL for every tagged part, then the goals:
"changes": [{{"part": "P<k>", "now": "table", "goal": "<seat tag>, lying|standing / stays / gone"}}, ...].
"""


# ------------------------------------------------------------------ reply -> goals
_LEGAL = {"bolt": {"tray", "bore_m16", "bore_m24", "bore_m30"},
          "nut": {"tray", "hex_m24", "hex_m30", "hex_m36"},
          "washer": {"tray", "bore_m16", "bore_m24", "bore_m30"}}


def _json_block(text: str):
    text = re.sub(r"```(?:json)?", "", text or "")
    start = text.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def _size(s, kind):
    m = re.search(r"\d+", str(s or ""))
    if not m:
        return None
    v = int(m.group())
    return v


def parse_reply(text: str, req: Request) -> list[dict] | None:
    """Validated goals, or None if the reply is unusable (then the caller keeps the rule plan)."""
    from . import planner
    obj = _json_block(text)
    if not isinstance(obj, dict) or not isinstance(obj.get("goals"), list):
        return None
    goals, used, taken = [], set(), set()
    for g in obj["goals"]:
        if not isinstance(g, dict):
            continue
        tag = str(g.get("part", "")).strip().upper()
        det = req.parts.get(tag)
        if det is None or tag in used:
            continue
        kind = str(g.get("kind", "")).lower().rstrip("s")
        if kind not in _LEGAL:
            ks = planner.kind_scores(det)
            kind = max(ks, key=ks.get)
        target = str(g.get("target", "")).strip()
        size = _size(g.get("size"), kind)
        if kind == "bolt" and size not in planner.BOLT_SIZES:
            size = planner.size_of(det, "bolt")
        if kind == "nut" and size not in planner.NUT_SIZES:
            size = planner.size_of(det, "nut") if size is None or size > 20 else size
        if kind == "washer":
            size = size or 33
        out = {"part": det, "kind": kind, "size": size, "tag": tag}
        mon = re.match(r"(?i)on\s*(P\d+)", target)
        if mon:
            base = req.parts.get(mon.group(1).upper())
            if base is None or kind != "washer":
                continue
            out.update(seat="on_bolt", base=base)
        else:
            seat = SEAT_TAGS.get(target.upper().replace(" ", "").replace("S-", ""))
            if seat is None or seat not in _LEGAL[kind]:
                continue
            if seat != "tray" and seat in taken and not g.get("through"):
                continue
            if g.get("through"):
                if kind != "bolt" or str(g["through"]).upper() not in req.parts:
                    continue
                out["on"] = "washer"
            out["seat"] = seat
            if seat != "tray" and not out.get("on"):
                taken.add(seat)
        if str(g.get("pose", "")).lower().startswith("stand") and kind == "bolt" and out.get("seat") == "tray":
            out["pose"] = "standing"         # policy: skill_hole.run_tray_standing
        used.add(tag)
        goals.append(out)
    # a washer goes before the bolt that goes through it
    goals.sort(key=lambda g: 1 if g.get("on") == "washer" else 0)
    return goals


def refine(goals: list[dict] | None, evidence) -> list[dict] | None:
    """Keep Qwen's choice of parts and seat TYPE (tray / hole / pocket / stack) but pick the exact hole or pocket
    from the goal-image evidence (the seat that fills), else from the part's measured size: Qwen-8B picks the right
    parts but guesses sizes poorly (it says M24 for most bolts and nuts)."""
    if not goals:
        return goals
    from . import planner
    out, taken = [], set()
    filled = {}
    if evidence is not None and getattr(evidence, "seat_change", None):
        filled = {grp: [x for x in evidence.filled(grp)] for grp in (planner.BORES, planner.POCKETS)}
    washer_seat = None
    for g in goals:
        g = dict(g)
        seat = g.get("seat")
        if g.get("_rule"):                       # a rule-plan goal kept by sanitize(): already resolved
            if seat not in (None, "tray") and not g.get("on"):
                taken.add(seat)
            out.append(g)
            continue
        if seat in planner.BORES or seat in planner.POCKETS:
            grp = planner.BORES if seat in planner.BORES else planner.POCKETS
            if g.get("on") == "washer" and washer_seat:
                g["seat"] = washer_seat
            else:
                free = [x for x in filled.get(grp, []) if x not in taken]
                own = planner.seat_for(g["kind"], planner.size_of(g["part"], g["kind"])) \
                    if g["kind"] in ("bolt", "nut") else None
                if own in free and own in grp:       # measured size agrees with a seat that fills: take it
                    g["seat"] = own
                elif seat in free:
                    pass
                elif free:
                    g["seat"] = max(free, key=lambda x: evidence.seat_change[x])
                elif g["kind"] in ("bolt", "nut"):
                    own = planner.seat_for(g["kind"], planner.size_of(g["part"], g["kind"]))
                    if own not in taken:
                        g["seat"] = own
                if g["kind"] == "washer":
                    washer_seat = g["seat"]
            if g["kind"] in ("bolt", "nut"):
                g["size"] = planner.size_of(g["part"], g["kind"])
            if not g.get("on"):
                taken.add(g["seat"])
        out.append(g)
    return out


# ------------------------------------------------------------------ arbitration
def _tray_change(evidence) -> float:
    """Most-changed spot along the tray's long axis (the seat_change probe is one disc at the tray centre; a part set
    down near an end of the 22 cm tray leaves it unchanged)."""
    from . import geom
    fp = getattr(evidence, "fixture_pose", None)
    if fp is None:
        return evidence.seat_change.get("tray", float("nan"))
    st = geom.G()["seats_in_fixture_frame"]["tray"]
    (lx, ly), half = st["local_xy"], st.get("half", [0.0475, 0.111])
    x, y, yaw = fp
    c, sn = math.cos(yaw), math.sin(yaw)
    vals = []
    for t in np.linspace(-0.8, 0.8, 5):
        px, py = lx, ly + t * half[1]
        v = evidence.change_at((x + c * px - sn * py, y + sn * px + c * py, st["floor_z"] + 0.01), 0.03)
        if v == v:
            vals.append(v)
    return max(vals) if vals else float("nan")


def contradicts(rule_goals: list[dict], evidence) -> bool:
    """Rule plan vs the goal picture: a fixture seat the goal fills that no goal plans, or a planned hole / pocket
    that stays empty in the goal picture."""
    if evidence is None or not getattr(evidence, "seat_change", None):
        return False
    from . import planner
    filled = set(evidence.filled((*planner.BORES, *planner.POCKETS)))
    planned = {g["seat"] for g in rule_goals if g["seat"] != "tray"}
    standing = any(g.get("pose") == "standing" for g in rule_goals)
    if filled - planned and not standing:      # a bolt standing in the tray hides the seats next to it in the views
        return True
    for s in planned:
        v = evidence.seat_change.get(s, float("nan"))
        if v == v and v < 0.08:
            return True
    if any(g["seat"] == "tray" for g in rule_goals):
        tray = _tray_change(evidence)
        if tray == tray and tray < 0.05:
            return True
    return False


def sanitize(vlm_goals: list[dict] | None, rule_goals: list[dict], text: str = "") -> list[dict] | None:
    """Vetoes on Qwen's goals before arbitration.
    - kind: a part our detector is sure is another kind (kind_scores >= 1.0 for a kind Qwen did not say, and < 1.0
      for Qwen's kind) loses its VLM goal; the rule plan's goal for that part (same xy) is kept in its place.
    - rule kind: a part the rule plan also moves but as another kind ("the bolt" matched by elimination while Qwen
      calls it a nut) keeps the rule plan's goal.
    - negation: no goal for a part whose kind (Qwen's or the detector's sure kind) the instruction says to leave
      (planner.negated_kinds: "leave the nuts", "not the bolt")."""
    if not vlm_goals:
        return vlm_goals
    from . import planner
    try:
        neg = planner.negated_kinds(text) if text else set()
    except Exception:
        neg = set()
    out = []
    for g in vlm_goals:
        ks = planner.kind_scores(g["part"])
        sure = {k for k, v in ks.items() if v >= 1.0}
        same = [r for r in rule_goals if math.dist(r["part"]["xy"], g["part"]["xy"]) < 0.03]
        if (sure and g["kind"] not in sure and ks.get(g["kind"], 0.0) < 1.0) or \
                any(r["kind"] != g["kind"] and r["kind"] in ("bolt", "nut", "washer") for r in same):
            out += [{**r, "_rule": True} for r in same if not any(o["part"] is r["part"] for o in out)]
            continue
        if g["kind"] in neg or sure & neg:
            continue
        out.append(g)
    return out


def _same_plan(a: list[dict], b: list[dict]) -> bool:
    return len(a) == len(b) and all(math.dist(x["part"]["xy"], y["part"]["xy"]) < 0.01 and x.get("seat") == y.get("seat")
                                    and bool(x.get("on")) == bool(y.get("on")) and x.get("pose") == y.get("pose")
                                    for x, y in zip(sorted(a, key=lambda g: g["part"]["xy"]),
                                                    sorted(b, key=lambda g: g["part"]["xy"])))


def choose(rule_goals: list[dict], vlm_goals: list[dict] | None, evidence=None, mode: str = "fallback",
           text: str = "", refine_seats: bool | None = None) -> tuple:
    """(goals, source). Modes: rule | vlm | fallback (VLM when the rule plan is empty or contradicts the goal
    picture) | empty (VLM only when the rule plan is empty) | superset (fallback, or Qwen plans every rule goal and
    more)."""
    if mode == "rule" or vlm_goals is None:
        return rule_goals, "rule"
    vlm_goals = sanitize(vlm_goals, rule_goals, text)
    if REFINE if refine_seats is None else refine_seats:
        vlm_goals = refine(vlm_goals, evidence)
    if vlm_goals and _same_plan(vlm_goals, rule_goals):
        return rule_goals, "rule"      # nothing to gain; keep the rule planner's own re-planning
    if mode == "vlm":
        return (vlm_goals, "vlm") if vlm_goals else (rule_goals, "rule")
    if not rule_goals:
        return (vlm_goals, "vlm") if vlm_goals else (rule_goals, "rule")
    if mode in ("fallback", "superset") and vlm_goals and contradicts(rule_goals, evidence):
        return vlm_goals, "vlm"
    if mode == "superset" and vlm_goals and len(vlm_goals) > len(rule_goals) \
            and all(min((math.dist(g["part"]["xy"], v["part"]["xy"]) for v in vlm_goals), default=1) < 0.03
                    for g in rule_goals):
        return vlm_goals, "vlm"      # Qwen found every rule goal and more (e.g. "both washers", "each nut")
    return rule_goals, "rule"


def rematch(plan: list[dict], dets: list[dict], max_d: float = 0.06) -> list[dict]:
    """Planned goals re-attached to fresh detections (nearest within max_d of the planned part's xy)."""
    out, used = [], set()
    for g in plan:
        best = min((d for d in dets if id(d) not in used), key=lambda d: math.dist(d["xy"], g["part"]["xy"]),
                   default=None)
        if best is not None and math.dist(best["xy"], g["part"]["xy"]) < max_d:
            used.add(id(best))
            out.append({**g, "part": best})
        else:
            out.append(g)
    return out


# ------------------------------------------------------------------ model
def weights_dir() -> Path | None:
    env = os.environ.get("RC_VLM_WEIGHTS")
    for p in ([env] if env else []) + list(WEIGHT_DIRS):
        if p and (Path(p) / "config.json").is_file():
            return Path(p)
    return None


class QwenRunner:
    """Qwen3-VL-8B-Instruct, bf16 on one GPU. `generate(images, prompt)` -> (text, seconds)."""

    def __init__(self, path: str | Path, device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        t0 = time.time()
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(str(path))
        self.model = AutoModelForImageTextToText.from_pretrained(str(path), dtype=torch.bfloat16,
                                                                 attn_implementation="sdpa").to(device).eval()
        self.device = device
        self.load_s = time.time() - t0

    def generate(self, images: list, prompt: str, max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, float]:
        t0 = time.time()
        content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
        msgs = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return text, time.time() - t0


MODE = os.environ.get("RC_VLM_MODE", "fallback")   # see choose() and training/vlm/RESULTS.md
REFINE = os.environ.get("RC_VLM_REFINE", "1") != "0"     # exact hole / pocket from the goal-image evidence
_RUNNER: QwenRunner | None = None
_STATE = {"tried": False, "error": None}


def ready() -> bool:
    return _RUNNER is not None


def available() -> bool:
    if os.environ.get("RC_VLM", "") == "0":
        return False
    if weights_dir() is None:
        return False
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:
        return False


def load(log=print) -> bool:
    """Load once (policy.load()). Returns True when the planner is usable."""
    global _RUNNER
    if _RUNNER is not None:
        return True
    if _STATE["tried"]:
        return False
    _STATE["tried"] = True
    if not available():
        log("vlm planner off (no weights / GPU)")
        return False
    try:
        _RUNNER = QwenRunner(weights_dir())
        warm = _pil(np.zeros((64, 64, 3), np.uint8))
        _RUNNER.generate([warm], "Reply OK.", max_new_tokens=2)
        log(f"vlm planner loaded from {weights_dir()} in {_RUNNER.load_s:.0f}s")
        return True
    except Exception as exc:  # never break the policy
        _STATE["error"] = repr(exc)
        log(f"vlm planner failed to load: {exc!r}")
        _RUNNER = None
        return False


def plan(instruction, dets, fixture_pose, cur, goal, joint_pos0, survey=None, survey_q=None, log=print,
         evidence=None):
    """Validated VLM goals (planner format) or None. Never raises. `evidence` (GoalEvidence) draws the diff boxes."""
    if _RUNNER is None:
        return None
    try:
        req = build_request(instruction, dets, fixture_pose, cur, goal, joint_pos0, survey, survey_q, evidence=evidence)
        text, secs = _RUNNER.generate(req.images, req.prompt, max_new_tokens=req.max_new_tokens)
        goals = parse_reply(text, req)        # sanitize() + refine() happen in choose(), with the rule plan
        log(f"vlm ({secs:.1f}s): {text.strip()[:300]!r} -> {None if goals is None else len(goals)} goals")
        return goals
    except Exception as exc:
        log(f"vlm planner error: {exc!r}")
        return None
