"""Goal planner tests: an instruction table on synthetic detections, plus recorded engine scenes (step-0 and goal
images as JPEG, cached fixture fit and survey detections) in tests/planner_scenes/ - or PLANNER_SCENES=<dir>.
Scenes come from tests/planner_scenes/tools/capture.py (engine venv) then cache.py (policy deps); the hidden-style
fixture tasks used are in tools/hidden_fixture_pack.json.

Run: PYTHONPATH=rc_sdk:. uv run -q --no-project --with numpy --with opencv-python-headless --with pillow --with pytest \
       python -m pytest -q tests/test_planner.py
"""
from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

from policy.scripted import planner

FIX = (0.594, 0.009, -math.pi / 2)     # nominal fixture pose (base frame)
TRAY = planner._tray_xy(FIX)

# survey-view footprints measured on captured scenes (length, width, hole fraction)
SHAPES = {
    "bolt16": (0.060, 0.020, 0.0), "bolt24": (0.092, 0.041, 0.0), "bolt30": (0.115, 0.045, 0.0),
    "nut24": (0.039, 0.038, 0.20), "nut30": (0.051, 0.049, 0.23), "nut36": (0.064, 0.060, 0.18),
    "washer33": (0.058, 0.058, 0.31),
    "c_washer12": (0.023, 0.022, 0.0), "c_washer16": (0.029, 0.028, 0.28), "c_washer20": (0.036, 0.035, 0.28),
    "c_nut12": (0.018, 0.017, 0.0), "c_nut16": (0.024, 0.022, 0.0), "c_nut20": (0.031, 0.030, 0.0),
}
SPOTS = [(0.70, -0.15), (0.70, -0.34), (0.87, -0.07), (0.62, -0.25), (0.80, -0.22), (0.55, -0.40)]


def scene(*labels):
    dets = []
    for i, lab in enumerate(labels):
        L, W, hole = SHAPES[lab.split("@")[0]]
        xy = SPOTS[i]
        dets.append({"label": lab, "xy": list(xy), "length": L, "width": W, "hole": hole, "axis_yaw": 0.0,
                     "head_yaw": 0.0, "flat_yaw": 0.0, "pixels": 300})
    return dets


def run(instr, labels):
    return [(g["part"]["label"], g["seat"]) for g in planner.plan_goals(instr, scene(*labels), FIX)]


P2 = ("bolt16", "bolt24", "nut30")
CASES = [
    # public bolt_to_tray
    ("Pick up the bolt and place it in the tray.", ("bolt30",), [("bolt30", "tray")]),
    ("Carry the bolt over to the tray.", ("bolt30", "c_nut16", "c_nut20"), [("bolt30", "tray")]),
    ("Drop the washer into the tray.", ("washer33", "c_nut16", "c_nut20"), [("washer33", "tray")]),
    ("Set the washer down in the tray.", ("c_nut12", "washer33"), [("washer33", "tray")]),
    # public bolt_and_nut_to_fixture (every phrasing)
    ("Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
     P2, [("bolt16", "bore_m16"), ("nut30", "hex_m30")]),
    ("Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.",
     P2, [("bolt16", "bore_m16"), ("nut30", "hex_m30")]),
    ("Seat the smaller bolt in its matching hole and the nut in its matching hex pocket.", P2 + ("c_washer16",),
     [("bolt16", "bore_m16"), ("nut30", "hex_m30")]),
    ("Insert the smaller bolt into its hole and seat the nut in its hex pocket.", P2, [("bolt16", "bore_m16"), ("nut30", "hex_m30")]),
    ("Place the nut in the hex pocket that matches its size and the smaller bolt in the hole that matches its size.",
     P2, [("nut30", "hex_m30"), ("bolt16", "bore_m16")]),
    ("Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket.",
     P2 + ("c_washer12", "c_washer20"), [("bolt16", "bore_m16"), ("nut30", "hex_m30")]),
    ("Insert the shorter bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size.",
     P2, [("bolt16", "bore_m16"), ("nut30", "hex_m30")]),
    ("Seat the nut in its hex pocket and the smaller bolt in its hole.", P2, [("nut30", "hex_m30"), ("bolt16", "bore_m16")]),
    # hidden-style: sizes, comparatives, seats
    ("Put the larger bolt in the hole that matches its size.", ("bolt16", "bolt24"), [("bolt24", "bore_m24")]),
    ("Insert the longer bolt into its hole.", ("bolt16", "bolt30"), [("bolt30", "bore_m30")]),
    ("Stand the bigger bolt in its matching hole.", ("bolt24", "bolt30"), [("bolt30", "bore_m30")]),
    ("Put the smaller bolt in the tray.", ("bolt16", "bolt24", "c_nut12"), [("bolt16", "tray")]),
    ("Put the M24 bolt in its hole.", ("bolt16", "bolt24", "bolt30"), [("bolt24", "bore_m24")]),
    ("Put the M30x100 bolt into the matching hole.", ("bolt16", "bolt30"), [("bolt30", "bore_m30")]),
    ("Seat the smaller nut in the hex pocket that matches its size.", ("nut24", "nut36"), [("nut24", "hex_m24")]),
    ("Put the larger of the two nuts in its matching hex pocket.", ("nut24", "nut36", "c_washer16"), [("nut36", "hex_m36")]),
    ("Seat the M36 nut in its pocket.", ("nut24", "nut36"), [("nut36", "hex_m36")]),
    ("Seat the nut in its hex pocket.", ("nut24", "c_washer12", "c_washer16"), [("nut24", "hex_m24")]),
    ("Put the nut in the tray.", ("nut30", "c_washer12", "c_washer20"), [("nut30", "tray")]),
    ("Put the bolt in its matching hole and the nut in its matching hex pocket.", ("bolt30", "nut24", "c_washer20"),
     [("bolt30", "bore_m30"), ("nut24", "hex_m24")]),
    ("Seat the nut in the hex pocket that matches its size, then insert the bolt into its hole.", ("bolt24", "nut36"),
     [("nut36", "hex_m36"), ("bolt24", "bore_m24")]),
    ("Before seating the nut, insert the bolt into its hole.", ("bolt16", "nut30"), [("bolt16", "bore_m16"), ("nut30", "hex_m30")]),
    ("Put both nuts in their matching hex pockets.", ("nut24", "nut36", "c_washer12"),
     [("nut24", "hex_m24"), ("nut36", "hex_m36")]),
    ("Put the bolt and the washer in the tray.", ("bolt24", "washer33", "c_nut12"), [("bolt24", "tray"), ("washer33", "tray")]),
    ("Place the washer and the bolt in the tray.", ("bolt24", "washer33"), [("washer33", "tray"), ("bolt24", "tray")]),
    ("Place the washer over the hole that matches its size.", ("washer33", "nut30"), [("washer33", "bore_m30")]),
    ("Place the washer over the largest hole, then insert the bolt through the washer.", ("washer33", "bolt30"),
     [("washer33", "bore_m30"), ("bolt30", "bore_m30")]),
    ("Insert the bolt into the smallest hole.", ("bolt16",), [("bolt16", "bore_m16")]),
    ("Put the bolt nearer the tray in the tray.", ("bolt24", "bolt24@b"), None),   # position: checked below
    ("Put the nut farther from the robot in its hex pocket.", ("nut30", "nut30@b"), None),
]


@pytest.mark.parametrize("instr,labels,expected", [c for c in CASES if c[2] is not None])
def test_instruction_table(instr, labels, expected):
    assert run(instr, labels) == expected


def test_position_selectors():
    dets = scene("bolt24", "bolt24@b")
    near = min(dets, key=lambda d: math.dist(d["xy"], TRAY))["label"]
    assert [g["part"]["label"] for g in planner.plan_goals("Put the bolt nearer the tray in the tray.", dets, FIX)] == [near]
    far = max(dets, key=lambda d: math.dist(d["xy"], (0, 0)))["label"]
    got = planner.plan_goals("Put the bolt farther from the robot into its hole.", dets, FIX)
    assert [(g["part"]["label"], g["seat"]) for g in got] == [(far, "bore_m24")]


def test_no_decoy_when_unnamed():
    # "the bolt" with a big bolt and a small one and no goal images: never two goals, only one bolt
    goals = planner.plan_goals("Put the bolt in the tray.", scene("bolt16", "bolt30"), FIX)
    assert len(goals) == 1


def test_parse_shapes():
    w = planner.parse_instruction("Put the smaller of the two bolts in its matching hole, then the nut in its matching hex pocket.")
    assert [(x.kind, x.select, x.count) for x in w] == [("bolt", "small", 1), ("nut", None, 1)]
    w = planner.parse_instruction("Insert the bolt nearer the tray into the hole that matches its size.")
    assert w[0].select == "near_tray" and w[0].seat == "match:hole"
    assert planner.parse_instruction("Do something.") == []


# ------------------------------------------------------------------ recorded scenes (engine captures)
SCENES = Path(os.environ.get("PLANNER_SCENES", Path(__file__).with_name("planner_scenes")))


def _scene_files():
    return sorted(SCENES.glob("*.json")) if SCENES.is_dir() else []


@pytest.mark.parametrize("js", _scene_files(), ids=lambda p: p.stem)
def test_recorded_scene(js):
    import json
    t = json.loads(js.read_text())
    d = np.load(js.with_suffix(".npz"))
    q0 = np.array(t["joint_pos0"])
    fixture = tuple(t["fixture_fit"])
    dets = t["survey_dets"]
    def img(a):   # JPEG bytes (the checked-in scenes) or a decoded array
        if a.ndim == 1:
            import io
            from PIL import Image
            return np.asarray(Image.open(io.BytesIO(a.tobytes())).convert("RGB"))
        return a
    cur = {k: img(d[f"cur_{k}"]) for k in ("wrist", "left", "right") if f"cur_{k}" in d}
    goal = {k: img(d[f"goal_{k}"]) for k in ("wrist", "left", "right") if f"goal_{k}" in d}
    # "": goal images only (the eval-profile scenes are text-driven: a thin washer or a bolt on edge can't be
    # planned from the pictures alone)
    for instr in (t["instruction"], "") if t.get("goal_only", True) else (t["instruction"],):
        goals = planner.plan_goals(instr, dets, fixture, goal_images=goal, cams=cur, joint_pos=q0)
        got = sorted((min(t["parts"], key=lambda n: math.dist(t["parts"][n]["xy"], g["part"]["xy"])), g["seat"]) for g in goals)
        # a goal part perception never saw (no detection within 7 cm: a standing bolt projects off its base) cannot be planned; everything else must match
        seen = [g for g in t["goals"] if any(math.dist(d["xy"], t["parts"][g["part"]]["xy"]) < 0.07 for d in dets)]
        assert got == sorted((g["part"], g["seat"]) for g in seen), instr
        goal_parts = {g["part"] for g in t["goals"]}
        assert all(name in goal_parts for name, _ in got), f"decoy / clutter planned: {got}"


# ------------------------------------------------------------------ v2: hidden-suite failures (h07-h15)
def test_negation_and_only():
    assert [w.kind for w in planner.parse_instruction("Move the bolt to the tray and leave the nuts.")] == ["bolt"]
    assert run("Move the bolt to the tray and leave the nuts.", ("c_nut16", "bolt24", "c_nut20")) == [("bolt24", "tray")]
    assert run("Place only the bolt in the tray.", ("c_nut12", "bolt30")) == [("bolt30", "tray")]


def test_standing_pose():
    for instr in ("Stand the bolt upright in the tray.", "Put the bolt in the tray head down, upright.",
                  "Place the bolt in the tray standing on its head."):
        goals = planner.plan_goals(instr, scene("bolt30", "c_nut16"), FIX)
        assert [(g["part"]["label"], g["seat"], g.get("pose")) for g in goals] == [("bolt30", "tray", "standing")]
    assert "pose" not in planner.plan_goals("Put the bolt in the tray.", scene("bolt30"), FIX)[0]


SHAPES["washer20"] = (0.036, 0.035, 0.29)     # the M20 washer as a goal part ("both washers")


@pytest.mark.parametrize("instr", ["Put both washers in the tray.", "Place the two washers in the tray.",
                                   "Move every washer to the tray.", "Pick up the washers and drop them into the tray."])
def test_both_washers(instr):
    got = run(instr, ("washer33", "washer20", "c_nut12", "c_nut16"))
    assert sorted(got) == [("washer20", "tray"), ("washer33", "tray")]


def test_replan_skips_done_goals():
    # h08: the nut is in hex_m24; the re-plan must not send the remaining bolt (or anything) to hex_m24 as "the nut"
    instr = "Seat the nut in the hex pocket that matches its size, then insert the bolt into the hole that matches its size."
    first = planner.plan_goals(instr, scene("nut24", "bolt30"), FIX)
    assert [(g["part"]["label"], g["seat"]) for g in first] == [("nut24", "hex_m24"), ("bolt30", "bore_m30")]
    done = [{"kind": "nut", "seat": "hex_m24"}]
    again = planner.plan_goals(instr, scene("bolt30"), FIX, done=done)
    assert [(g["part"]["label"], g["seat"]) for g in again] == [("bolt30", "bore_m30")]
    # h07: bolt placed; the nut (standing on a flat, elongated) must not be taken as "the bolt" again
    instr = "Insert the bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size."
    again = planner.plan_goals(instr, scene("nut36"), FIX, done=[{"kind": "bolt", "seat": "bore_m24"}])
    assert [(g["part"]["label"], g["seat"]) for g in again] == [("nut36", "hex_m36")]
    # everything placed: nothing left
    assert planner.plan_goals(instr, scene("c_nut12"), FIX, done=[{"kind": "bolt", "seat": "bore_m24"},
                                                                  {"kind": "nut", "seat": "hex_m36"}]) == []


def test_every_washer_after_one_placed():
    got = planner.plan_goals("Move every washer to the tray.", scene("washer20", "c_nut12"), FIX,
                             done=[{"kind": "washer", "seat": "tray"}])
    assert [(g["part"]["label"], g["seat"]) for g in got] == [("washer20", "tray")]


@pytest.mark.parametrize("instr,labels,expected", [
    ("Move the bolt to the tray and leave the nuts.", ("c_nut16", "nut24", "bolt24"), [("bolt24", "tray")]),
    ("Place only the bolt in the tray.", ("nut30", "bolt16", "c_washer12"), [("bolt16", "tray")]),
    ("Put the bolt in the tray, not the nut.", ("nut36", "bolt30"), [("bolt30", "tray")]),
    ("Put the washer in the tray without the nuts.", ("nut24", "washer33", "c_nut12"), [("washer33", "tray")]),
    ("Leave the washer and put the nut in its hex pocket.", ("washer33", "nut30"), [("nut30", "hex_m30")]),
    ("Pick the bolt out of the clutter and place it in the tray.", ("c_nut12", "bolt24", "c_washer20"), [("bolt24", "tray")]),
    ("Put every nut except the washer in the tray.", ("nut24", "nut36", "washer33"), [("nut24", "tray"), ("nut36", "tray")]),
])
def test_negation_rows(instr, labels, expected):
    assert sorted(run(instr, labels)) == sorted(expected)
    assert planner.negated_kinds("Move the bolt to the tray and leave the nuts.") == {"nut"}


def test_fallback_never_takes_negated_kind():
    """With goal images, an unrecognised bolt falls back to a moving part - but never to one of the excluded kind."""
    class Ev:                       # every part "moves" in the goal picture: only the text can exclude the nut
        seat_change = {"tray": 0.5}
        def part_change(self, d): return 0.5
        def filled(self, seats): return [s for s in seats if self.seat_change.get(s, 0) > 0.25]
    dets = scene("nut30")
    assert planner.plan_goals("Move the bolt to the tray and leave the nuts.", dets, FIX, evidence=Ev()) == []


def test_track_nudged_part():
    """A missed grasp nudged the bolt off its start spot: the goal picture shows no change there any more, but the
    bolt is still the goal part (tracked from the earlier plan); a part far from any tracked spot is not."""
    class Ev:
        seat_change = {"tray": 0.5}
        def part_change(self, d): return 0.0
        def change_at(self, p3, r): return 0.0
        def filled(self, seats): return [s for s in seats if self.seat_change.get(s, 0) > 0.25]
    dets = scene("bolt16")
    assert planner.plan_goals("Put the bolt in the tray.", dets, FIX, evidence=Ev()) == []
    near = [dets[0]["xy"][0] + 0.03, dets[0]["xy"][1]]
    got = planner.plan_goals("Put the bolt in the tray.", dets, FIX, evidence=Ev(), track=[near])
    assert [(g["part"]["label"], g["seat"]) for g in got] == [("bolt16", "tray")]
    far = [dets[0]["xy"][0] + 0.2, dets[0]["xy"][1]]
    assert planner.plan_goals("Put the bolt in the tray.", dets, FIX, evidence=Ev(), track=[far]) == []


# ------------------------------------------------------------------ judged run #142 (public bolt_and_nut_to_fixture)
SHAPES["nut30_edge"] = (0.047, 0.021, 0.0)     # the M30 nut standing on a flat, seen from above
SHAPES["bolt16_short"] = (0.035, 0.022, 0.0)   # the M16 bolt partly seen


class FakeEv:
    """Goal-picture evidence: given seats change, given labels move."""
    def __init__(self, seats, moving):
        self.seat_change = {s: 0.8 for s in seats}
        self.moving = set(moving)
    def part_change(self, d): return 0.6 if d["label"] in self.moving else 0.0
    def change_at(self, p3, r): return 0.0
    def filled(self, seats): return [s for s in seats if self.seat_change.get(s, 0) > 0.25]


P2_TEXT = "Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex pocket that matches its size."


@pytest.mark.parametrize("bolt", ["bolt16", "bolt16_short"])
def test_run142_nut_on_edge_gets_its_goal(bolt):
    dets = scene(bolt, "bolt24", "nut30_edge")
    ev = FakeEv(("bore_m16", "hex_m30"), (bolt, "nut30_edge"))
    got = [(g["part"]["label"], g["seat"]) for g in planner.plan_goals(P2_TEXT, dets, FIX, evidence=ev)]
    assert got == [(bolt, "bore_m16"), ("nut30_edge", "hex_m30")]
    # without goal images the nut on edge is still the nut, never "the smaller bolt"
    if bolt == "bolt16":
        got = [(g["part"]["label"], g["seat"]) for g in planner.plan_goals(P2_TEXT, dets, FIX)]
        assert got == [("bolt16", "bore_m16"), ("nut30_edge", "hex_m30")]


def test_run142_replan_after_bolt_never_reuses_seat_or_takes_decoy():
    dets = scene("bolt24", "nut30_edge")              # the M16 is in bore_m16 (off the table)
    ev = FakeEv(("bore_m16", "hex_m30"), ("nut30_edge",))
    done = [{"kind": "bolt", "seat": "bore_m16"}]
    got = [(g["part"]["label"], g["seat"]) for g in planner.plan_goals(P2_TEXT, dets, FIX, evidence=ev, done=done)]
    assert got == [("nut30_edge", "hex_m30")]
    # nut not visible any more: nothing, never the decoy
    assert planner.plan_goals(P2_TEXT, scene("bolt24"), FIX, evidence=ev, done=done) == []
    # even without the done list, the decoy (static in the goal picture) is never planned
    got = planner.plan_goals(P2_TEXT, scene("bolt24"), FIX, evidence=ev)
    assert all(g["part"]["label"] != "bolt24" for g in got)


def test_seat_never_planned_twice():
    ev = FakeEv(("bore_m24",), ("bolt24", "bolt24@b"))
    got = planner.plan_goals("Put both bolts in their matching holes.", scene("bolt24", "bolt24@b"), FIX, evidence=ev)
    assert [g["seat"] for g in got] == ["bore_m24"]


# ------------------------------------------------------------------ judged run #158: the forgotten nut
SHAPES["nut30_edge_boltlike"] = (0.048, 0.017, 0.0)   # the M30 nut on a flat, measured as a thin 48 mm "bolt"
SHAPES["bolt16_measured"] = (0.058, 0.020, 0.0)
SHAPES["bolt24_far"] = (0.085, 0.040, 0.0)


@pytest.mark.parametrize("nut", ["nut30_edge", "nut30_edge_boltlike"])
@pytest.mark.parametrize("instr", [P2_TEXT, "Put the smaller bolt in the hole that matches its size and the nut in the hex pocket that matches its size.",
                                   "Seat the nut in its hex pocket and the smaller bolt in its hole."])
def test_run158_filled_pocket_gets_a_nut_goal(nut, instr):
    dets = scene(nut, "bolt16_measured", "bolt24_far")
    ev = FakeEv({"bore_m16": 0.73, "hex_m30": 0.88}, (nut, "bolt16_measured"))
    ev.seat_change = {"bore_m16": 0.73, "hex_m30": 0.88}
    got = {(g["part"]["label"], g["seat"]) for g in planner.plan_goals(instr, dets, FIX, evidence=ev)}
    assert got == {("bolt16_measured", "bore_m16"), (nut, "hex_m30")}
    # after the bolt is placed (it is off the table): the nut still gets its goal, the decoy never
    got = [(g["part"]["label"], g["seat"]) for g in planner.plan_goals(instr, scene(nut, "bolt24_far"), FIX, evidence=ev,
                                                                       done=[{"kind": "bolt", "seat": "bore_m16"}])]
    assert got == [(nut, "hex_m30")]


def test_fill_never_takes_static_or_negated():
    ev = FakeEv({"hex_m30": 0.9}, ())
    ev.seat_change = {"hex_m30": 0.9}
    assert planner.plan_goals("Put the bolt in the tray.", scene("nut30", "bolt24"), FIX, evidence=ev) == []
    ev = FakeEv({"hex_m30": 0.9}, ("nut30", "bolt24"))
    ev.seat_change = {"hex_m30": 0.9}
    got = planner.plan_goals("Put the bolt in the tray and leave the nuts.", scene("nut30", "bolt24"), FIX, evidence=ev)
    assert [(g["part"]["label"], g["seat"]) for g in got] == [("bolt24", "tray")]


# ------------------------------------------------------------------ v3: unusual wording (x01-x12 packs and more)
SHAPES["washer20"] = (0.036, 0.035, 0.29)
WORDING = [
    # sizes in mm / named seats
    ("Cover the 35 mm hole with the washer.", ("washer33", "nut30"), {("washer33", "bore_m30")}),
    ("Put the washer on top of the largest hole.", ("washer33", "nut30"), {("washer33", "bore_m30")}),
    ("Place the M20 washer on the 20 mm hole.", ("washer20", "washer33"), {("washer20", "bore_m16")}),
    ("Lay the small washer over the smallest hole.", ("washer20", "washer33"), {("washer20", "bore_m16")}),
    ("Cover the M16 bore with the little washer.", ("washer20", "washer33"), {("washer20", "bore_m16")}),
    ("Place the smaller nut in the 60 mm pocket.", ("nut24", "nut30"), {("nut24", "hex_m36")}),
    ("Seat the M24 nut in the M36 pocket.", ("nut24", "nut30"), {("nut24", "hex_m36")}),
    ("Drop the little nut into the largest hex recess.", ("nut24", "nut30"), {("nut24", "hex_m36")}),
    ("Insert the M24x70 bolt into the 35 mm hole.", ("bolt24", "bolt16"), {("bolt24", "bore_m30")}),
    ("Place the larger bolt in the hole for M30 bolts.", ("bolt24", "bolt16"), {("bolt24", "bore_m30")}),
    ("Put the bolt in the 28 mm hole.", ("bolt24",), {("bolt24", "bore_m24")}),
    ("Drop the nut into the 51 mm pocket.", ("nut30",), {("nut30", "hex_m30")}),
    # middle / smallest
    ("Put the longer bolt in the middle hole and the shorter one in the tray.", ("bolt24", "bolt16"),
     {("bolt24", "bore_m24"), ("bolt16", "tray")}),
    ("Put the nut in the middle pocket.", ("nut30",), {("nut30", "hex_m30")}),
    ("Stand the bolt in the smallest hole.", ("bolt16",), {("bolt16", "bore_m16")}),
    # its home / where it fits
    ("Return the nut to its home on the cyan block.", ("nut30", "c_washer16"), {("nut30", "hex_m30")}),
    ("The nut goes where it fits.", ("nut30", "c_washer16"), {("nut30", "hex_m30")}),
    ("Put the bolt back where it belongs.", ("bolt24",), {("bolt24", "bore_m24")}),
    ("Tidy up: the hex nut belongs in its socket on the fixture.", ("nut30",), {("nut30", "hex_m30")}),
    ("Can you pop that nut into the matching six-sided recess?", ("nut30",), {("nut30", "hex_m30")}),
    ("Put the bolt in its place on the fixture.", ("bolt16",), {("bolt16", "bore_m16")}),
    # through / over a washer
    ("Lay the washer on the 35 mm hole and stand the bolt in the hole through the washer.", ("washer33", "bolt24"),
     {("washer33", "bore_m30"), ("bolt24", "bore_m30/through")}),
    ("Place the washer over bore M30 and drop the bolt through it.", ("washer33", "bolt24"),
     {("washer33", "bore_m30"), ("bolt24", "bore_m30/through")}),
    ("Insert the bolt into the biggest hole through the washer.", ("washer33", "bolt24"),
     {("washer33", "bore_m30"), ("bolt24", "bore_m30/through")}),
    ("Put the washer over the largest hole, then insert the bolt through the washer into that hole.", ("washer33", "bolt24"),
     {("washer33", "bore_m30"), ("bolt24", "bore_m30/through")}),
    ("Put the washer over the upright bolt.", ("bolt30", "washer33"), {("washer33", "on:bolt30")}),
    ("Slide the washer onto the standing bolt.", ("bolt30", "washer33"), {("washer33", "on:bolt30")}),
    ("Drop the washer on the bolt that stands on the table.", ("bolt30", "washer33"), {("washer33", "on:bolt30")}),
    # except / everything / only
    ("Put everything except the bolt in the tray.", ("bolt24", "nut36", "washer33"), {("nut36", "tray"), ("washer33", "tray")}),
    ("Clear all parts but the bolt into the tray.", ("bolt24", "nut36", "washer33"), {("nut36", "tray"), ("washer33", "tray")}),
    ("Move the nut and the washer to the tray, not the bolt.", ("bolt24", "nut36", "washer33"), {("nut36", "tray"), ("washer33", "tray")}),
    ("Everything stays except the bolt, which goes into the tray.", ("bolt16", "nut24", "nut30"), {("bolt16", "tray")}),
    ("Move only the bolt into the tray; do not touch the nuts.", ("bolt16", "nut24", "nut30"), {("bolt16", "tray")}),
    ("Tray the bolt. Leave both nuts alone.", ("bolt16", "nut24", "nut30"), {("bolt16", "tray")}),
    ("Put the bolt in the tray and leave the nuts where they are.", ("bolt16", "nut24", "nut30"), {("bolt16", "tray")}),
    ("Put all the parts in the tray.", ("bolt16", "washer33"), {("bolt16", "tray"), ("washer33", "tray")}),
    # each / both / two seats
    ("Put each nut into the pocket that fits it.", ("nut30", "nut36", "c_washer12"), {("nut30", "hex_m30"), ("nut36", "hex_m36")}),
    ("Seat both nuts in their matching hex pockets.", ("nut30", "nut36"), {("nut30", "hex_m30"), ("nut36", "hex_m36")}),
    ("Place the two nuts in their pockets.", ("nut36", "nut30"), {("nut30", "hex_m30"), ("nut36", "hex_m36")}),
    ("Shorter bolt to the tray, longer bolt into the M24 bore.", ("bolt24", "bolt16"), {("bolt16", "tray"), ("bolt24", "bore_m24")}),
    ("Put the nut in the tray and the bolt in its matching hole.", ("bolt30", "nut24", "c_washer16"),
     {("nut24", "tray"), ("bolt30", "bore_m30")}),
    ("Bolt into the hole it fits; nut into the tray.", ("bolt30", "nut24"), {("nut24", "tray"), ("bolt30", "bore_m30")}),
]


def _targets(goals):
    out = set()
    for g in goals:
        if g.get("seat") is None and isinstance(g.get("on"), dict):
            out.add((g["part"]["label"], "on:" + g["on"]["label"]))
        elif g.get("on") == "washer":
            out.add((g["part"]["label"], g["seat"] + "/through"))
        else:
            out.add((g["part"]["label"], g["seat"]))
    return out


@pytest.mark.parametrize("instr,labels,expected", WORDING, ids=[w[0][:48] for w in WORDING])
def test_wording(instr, labels, expected):
    assert _targets(planner.plan_goals(instr, scene(*labels), FIX)) == expected


def test_wording_order():
    goals = planner.plan_goals("Put the washer over the largest hole, then insert the bolt through the washer into that hole.",
                               scene("bolt24", "washer33"), FIX)
    assert [g["kind"] for g in goals] == ["washer", "bolt"]
    goals = planner.plan_goals("Put the longer bolt in the middle hole and the shorter one in the tray.", scene("bolt16", "bolt24"), FIX)
    assert [g["seat"] for g in goals] == ["bore_m24", "tray"]


def test_washer_bolt_swap_by_height():
    """h17 s0: a half-hidden washer (60 x 37 mm, no hole) and a bolt seen end-on (49 x 35 mm) both read as nuts; the
    side cameras show which one stands taller - that is the bolt."""
    SHAPES["washer_hidden"] = (0.060, 0.037, 0.0)
    SHAPES["bolt_endon"] = (0.049, 0.035, 0.0)
    ev = FakeEv({"bore_m30": 1.0}, ("washer_hidden", "bolt_endon"))
    ev.seat_change = {"bore_m30": 1.0}
    heights = {"washer_hidden": 0.010, "bolt_endon": 0.025}
    ev.part_height = lambda d: heights[d["label"]]
    instr = "Place the washer on the M30 bore and insert the bolt through the washer."
    for order in (("washer_hidden", "bolt_endon"), ("bolt_endon", "washer_hidden")):
        got = _targets(planner.plan_goals(instr, scene(*order), FIX, evidence=ev))
        assert got == {("washer_hidden", "bore_m30"), ("bolt_endon", "bore_m30/through")}
