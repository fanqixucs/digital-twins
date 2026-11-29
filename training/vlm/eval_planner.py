"""Goal-planner accuracy on captured scenes: rule planner vs Qwen3-VL vs combinations.

    PY=<python with opencv>      # see capture_scenes.py
    $PY training/vlm/eval_planner.py prepare --scenes training/vlm/scenes --run training/vlm/runs/v1
    uvx modal run training/vlm/modal_qwen.py --run training/vlm/runs/v1
    $PY training/vlm/eval_planner.py score --scenes training/vlm/scenes --run training/vlm/runs/v1

A scene is correct when the planned (true part, target) set equals the true goal set (part identity via the
detection's nearest true part; target = seat, seat/through for a bolt through a washer, on:<bolt>); for ordered
tasks the order must match too.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from policy.scripted import vlm_planner as V  # noqa: E402

GROUPS = {
    "h01": "bolt->own bore", "h02": "bolt->own bore", "h03": "bolt->own bore",
    "h04": "nut->own pocket", "h05": "nut->own pocket", "h06": "nut->own pocket",
    "h07": "ordered bolt+nut", "h08": "ordered bolt+nut",
    "h09": "2 parts->tray", "h15": "2 parts->tray",
    "h10": "size selector", "h11": "size selector", "h12": "size selector",
    "h13": "1 part->tray", "h14": "1 part->tray",
    "x01": "washer over bore", "x09": "washer over bore",
    "x02": "bolt through washer", "x07": "washer on standing bolt",
    "x03": "swapped size", "x04": "swapped size",
    "x05": "negation", "x08": "negation",
    "x06": "odd wording",
    "x10": "2 seats", "x11": "2 seats", "x12": "2 seats",
}
TASK_GROUPS = {"h16_swap_bolt": "swapped size", "h17_swap_bolt_ev": "swapped size", "h_swap_nut": "swapped size",
               "h20_swap_bolt": "swapped size", "h21_swap_bolt_ev": "swapped size",
               "h14_bolt_standing_in_tray": "standing in tray", "u06_m16_standing_in_tray": "standing in tray",
               "u07_m24_standing_in_tray": "standing in tray", "u28_ordered_nut_standing": "standing in tray",
               "u02_bolt_m24_leaning_to_tray": "1 part->tray", "u12_m20_washer_over_bore_m16": "washer over bore",
               "u14_m20_washer_on_standing_m16": "washer on standing bolt",
               "h16_washer_over_bore": "washer over bore", "h17_bolt_through_washer": "bolt through washer",
               "h18_washer_on_standing_bolt": "washer on standing bolt"}
MODES = ("rule", "vlm", "empty", "fallback", "superset", "h-vlm", "h-empty", "h-fallback", "h-superset")


def _style(a):
    return V.STYLE if a.style is None else frozenset(f for f in a.style.split(",") if f)


def scenes(root: Path, only: str = ""):
    for d in sorted(root.iterdir()):
        if (d / "scene.json").exists() and (not only or only in d.name):
            yield d


def prepare(a):
    out = Path(a.run) / "requests"
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for d in scenes(Path(a.scenes), a.only):
        s = C.load_scene(d)
        req = C.request(s, C.clean_dets(s), C.evidence(s), side_views=not a.no_side, style=_style(a))
        r = out / s["name"]
        r.mkdir(exist_ok=True)
        (r / "prompt.txt").write_text(req.prompt)
        for i, im in enumerate(req.images):
            im.save(r / f"{i}.jpg", quality=92)
        n += 1
    print(f"{n} requests -> {out}")


def score(a):
    run = Path(a.run)
    run.mkdir(parents=True, exist_ok=True)
    rp = Path(a.replies) if a.replies else run / "replies.json"
    replies = json.loads(rp.read_text()) if rp.exists() else {}
    rows = []
    for d in scenes(Path(a.scenes), a.only):
        s = C.load_scene(d)
        dets = C.clean_dets(s)
        ev = C.evidence(s)
        rule = C.rule_plan(s, dets, ev)
        req = C.request(s, dets, ev, side_views=not a.no_side, style=_style(a))
        rep = replies.get(s["name"])
        vlm = V.parse_reply(rep["text"], req) if rep else None
        row = {"name": s["name"], "task": s["task_id"], "group": TASK_GROUPS.get(s["task_id"]) or GROUPS.get(s["task_id"][:3], "?"),
               "instruction": s["instruction"], "detectable": C.score(s, [])["detectable"],
               "secs": rep["secs"] if rep else None, "reply": rep["text"] if rep else None,
               "truth": C.truth_set(s), "contradicts": V.contradicts(rule, ev), "rule_error": s.get("rule_error")}
        for m in MODES:
            goals, src = V.choose(rule, vlm, ev, m.removeprefix("h-"), text=s["instruction"].lower(),
                                  refine_seats=m.startswith("h-"))
            sc = C.score(s, goals)
            row[m] = sc["ordered"]
            row[m + "_plan"] = sc["plan"]
            row[m + "_src"] = src
        row["vlm_valid"] = vlm is not None
        rows.append(row)
    (run / "scores.json").write_text(json.dumps(rows, indent=1, default=str))
    table = report(rows, replies.get("_meta"))
    (run / "table.md").write_text(table)
    print(table)


def report(rows, meta=None) -> str:
    by = defaultdict(list)
    for r in rows:
        by[r["group"]].append(r)
    lines = ["| task type | n | rule | Qwen | Qwen if rule empty | fallback | superset | Qwen+seat refine | "
             "refine, if rule empty | refine, fallback | refine, superset |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(by, key=lambda g: (g in ("washer over bore", "bolt through washer", "washer on standing bolt",
                                            "swapped size", "negation", "odd wording", "2 seats"), g))
    for g in order + ["ALL", "hidden suite (h*)", "extra packs (x*)"]:
        rs = rows if g == "ALL" else [r for r in rows if r["task"].startswith("h")] if g.startswith("hidden") else \
            [r for r in rows if r["task"][0] in "xu"] if g.startswith("extra") else by[g]
        if not rs:
            continue
        cells = [f"{sum(r[m] for r in rs)}/{len(rs)}" for m in MODES]
        name = f"**{g}**" if g in ("ALL",) else g
        lines.append(f"| {name} | {len(rs)} | " + " | ".join(cells) + " |")
    secs = sorted(r["secs"] for r in rows if r["secs"])
    if secs:
        lines.append("")
        lines.append(f"Qwen latency per call: median {secs[len(secs) // 2]:.2f}s, p90 {secs[int(len(secs) * 0.9)]:.2f}s, "
                     f"max {secs[-1]:.2f}s over {len(secs)} calls; invalid replies "
                     f"{sum(not r['vlm_valid'] for r in rows if r['reply'] is not None)}")
    if meta:
        lines.append(f"GPU {meta.get('gpu')}, model load {meta.get('load_s', 0):.0f}s (+ warm-up {meta.get('warm_s', 0):.1f}s)")
    errs = [r for r in rows if r.get("rule_error")]
    if errs:
        lines.append(f"Rule planner raised on {len(errs)} scenes (counted as empty plans): "
                     + "; ".join(sorted({f"{r['instruction']!r}: {r['rule_error']}" for r in errs})))
    lines.append(f"Scenes where every true goal part was detected: {sum(r['detectable'] for r in rows)}/{len(rows)}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "score"))
    ap.add_argument("--scenes", default=str(C.REPO / "training" / "vlm" / "scenes"),
                    help="captured scenes (shared copy: '/Users/emilijatashevska/Documents/Reality Check/runs/"
                         "vlm-scenes-v1'; or recapture with capture_scenes.py)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--no-side", action="store_true", help="leave out the side-camera views")
    ap.add_argument("--style", default=None, help="prompt style flags, comma-separated (pose,changes,diff,guess,"
                    "noside,nosurvey); default vlm_planner.STYLE; '' for the original prompt")
    ap.add_argument("--replies", default="", help="Qwen replies json (default <run>/replies.json; the committed "
                    "training/vlm/results/v1_replies.json matches the v1 scene set)")
    a = ap.parse_args()
    {"prepare": prepare, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
