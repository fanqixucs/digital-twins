"""Shared helpers for the VLM goal-planner evaluation: load a captured scene, run the rule planner on it, build the
Qwen request, and score a plan against the true goals."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for p in (str(REPO), str(REPO / "rc_sdk")):
    if p not in sys.path:
        sys.path.insert(0, p)

from policy.scripted import planner, vlm_planner  # noqa: E402


def rgb(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def load_scene(d: Path) -> dict:
    s = json.loads((d / "scene.json").read_text())
    s["dir"] = d
    s["cur"] = {c: rgb(d / f"cur_{c}.jpg") for c in ("wrist", "left", "right")}
    s["goal_img"] = {c: rgb(d / f"goal_{c}.jpg") for c in ("wrist", "left", "right")}
    s["survey"] = rgb(d / "survey_wrist.jpg")
    # re-match detections to true parts: a part's pose origin is not its footprint centre (a bolt's is at its
    # head, up to 5 cm from the centroid of an M30x100), so allow 8 cm, nearest part wins
    import math
    for det in s["survey_dets"]:
        best = min(s["parts"], key=lambda n: math.dist(s["parts"][n]["xy"], det["xy"]))
        dist = math.dist(s["parts"][best]["xy"], det["xy"])
        det["truth"] = best if dist < 0.08 else None
    return s


def evidence(s: dict):
    try:
        return planner.GoalEvidence.from_images(s["cur"], s["goal_img"], np.asarray(s["joint_pos0"]),
                                                tuple(s["fixture_fit"]))
    except Exception:
        return None


def clean_dets(s: dict) -> list[dict]:
    return planner._clean([dict(d) for d in s["survey_dets"]], tuple(s["fixture_fit"]))


def rule_plan(s: dict, dets: list[dict], ev) -> list[dict]:
    """The rule plan; an exception counts as an empty plan (in the policy it ends the episode) and is recorded."""
    try:
        return planner.plan_goals(s["instruction"].lower(), dets, tuple(s["fixture_fit"]), evidence=ev)
    except Exception as exc:  # noqa: BLE001
        s["rule_error"] = repr(exc)
        return []


def request(s: dict, dets: list[dict], ev=None, **kw) -> vlm_planner.Request:
    return vlm_planner.build_request(s["instruction"], dets, tuple(s["fixture_fit"]), s["cur"], s["goal_img"],
                                     np.asarray(s["joint_pos0"]), s["survey"], np.asarray(s["survey_joint_pos"]),
                                     evidence=ev, **kw)


def truth_set(s: dict) -> list[tuple]:
    """[(part, target)] in task order; target = seat, seat+'/through' for a bolt through a washer, 'on:<part>'."""
    out = []
    for g in s["goals"]:
        if g["seat"] and g["on"]:
            out.append((g["part"], g["seat"] + "/through"))
        elif g["seat"]:
            out.append((g["part"], g["seat"] + ("/standing" if g.get("pose") == "standing" else "")))
        else:
            out.append((g["part"], "on:" + g["on"]))
    return out


def plan_set(goals: list[dict]) -> list[tuple]:
    out = []
    for g in goals:
        part = g["part"].get("truth") or "?"
        if g.get("seat") in ("on_bolt", None):     # VLM: seat on_bolt + base; rule planner: seat None + on/base
            base = g.get("base") if isinstance(g.get("base"), dict) else None
            out.append((part, "on:" + ((base or {}).get("truth") or "?")))
        elif g.get("on") == "washer":
            out.append((part, g["seat"] + "/through"))
        else:
            out.append((part, g["seat"] + ("/standing" if g.get("pose") == "standing" else "")))
    return out


def score(s: dict, goals: list[dict] | None) -> dict:
    t = truth_set(s)
    p = plan_set(goals or [])
    exact = sorted(t) == sorted(p)
    ordered = exact and (not s.get("ordered") or [x for x in p] == t)
    parts_ok = sorted(x for x, _ in t) == sorted(x for x, _ in p)
    return {"exact": exact, "ordered": ordered, "parts_ok": parts_ok, "truth": t, "plan": p,
            "detectable": all(any(d.get("truth") == part for d in s["survey_dets"]) for part, _ in t)}
