"""Rule-planner exact-goal accuracy on the VLM agent's captured scenes (its scorer logic, without the VLM import).
Usage: python score_rule.py <scenes dir> <packs dir,...> [--pool] [--only x] [--out file.json]
--pool: also score every phrasing of the scene's pack pool (same scene, other wording)."""
import json, sys, math, argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
from policy.scripted import planner

ap = argparse.ArgumentParser(); ap.add_argument("scenes"); ap.add_argument("packs"); ap.add_argument("--pool", action="store_true")
ap.add_argument("--only", default=""); ap.add_argument("--out", default=""); ap.add_argument("-v", action="store_true")
a = ap.parse_args()
pools = {}
for pd in a.packs.split(","):
    for f in Path(pd).glob("*.json"):
        d = json.loads(f.read_text())
        for t in ([d] if "task_id" in d else d["tasks"]):
            pools[t["task_id"]] = [i if isinstance(i, str) else i["text"] for i in (t.get("instructions") or [t.get("instruction")]) if i]

def rgb(p):
    with Image.open(p) as im: return np.asarray(im.convert("RGB"))

def load(d):
    s = json.loads((d / "scene.json").read_text())
    for det in s["survey_dets"]:
        best = min(s["parts"], key=lambda n: math.dist(s["parts"][n]["xy"], det["xy"]))
        det["truth"] = best if math.dist(s["parts"][best]["xy"], det["xy"]) < 0.08 else None
    return s

def truth_set(s):
    out = []
    for g in s["goals"]:
        if g["seat"] and g["on"]: out.append((g["part"], g["seat"] + "/through"))
        elif g["seat"]: out.append((g["part"], g["seat"]))
        else: out.append((g["part"], "on:" + g["on"]))
    return out

def plan_set(goals):
    out = []
    for g in goals:
        part = g["part"].get("truth") or "?"
        if g.get("seat") == "on_bolt": out.append((part, "on:" + (g["base"].get("truth") or "?")))
        elif isinstance(g.get("on"), dict): out.append((part, "on:" + (g["on"].get("truth") or "?")))
        elif g.get("on") == "washer": out.append((part, g["seat"] + "/through"))
        else: out.append((part, g["seat"]))
    return out

rows = []
for d in sorted(Path(a.scenes).iterdir()):
    if not (d / "scene.json").exists() or (a.only and a.only not in d.name): continue
    s = load(d)
    fx = tuple(s["fixture_fit"])
    try:
        ev = planner.GoalEvidence.from_images({c: rgb(d / f"cur_{c}.jpg") for c in ("wrist", "left", "right")},
                                              {c: rgb(d / f"goal_{c}.jpg") for c in ("wrist", "left", "right")},
                                              np.asarray(s["joint_pos0"]), fx)
    except Exception:
        ev = None
    texts = [s["instruction"]] + ([t for t in pools.get(s["task_id"], []) if t != s["instruction"]] if a.pool else [])
    t = truth_set(s)
    detectable = all(any(x.get("truth") == p for x in s["survey_dets"]) for p, _ in t)
    for i, text in enumerate(texts):
        dets = planner._clean([dict(x) for x in s["survey_dets"]], fx)
        try:
            goals = planner.plan_goals(text.lower(), dets, fx, evidence=ev); err = None
        except Exception as exc:
            goals, err = [], repr(exc)
        p = plan_set(goals)
        ok = sorted(p) == sorted(t) and (not s.get("ordered") or p == t)
        rows.append({"scene": s["name"], "task": s["task_id"], "text": text, "own": i == 0, "ok": ok, "plan": p, "truth": t,
                     "detectable": detectable, "err": err})
by = defaultdict(lambda: [0, 0, 0, 0])
for r in rows:
    k = r["task"][:3] if r["task"][0] == "x" else "h*"
    b = by[k]; i = 0 if r["own"] else 2
    b[i] += r["ok"]; b[i + 1] += 1
for k in sorted(by):
    b = by[k]; print(f"{k:4s} own {b[0]}/{b[1]}" + (f"   pool {b[2]}/{b[3]}" if b[3] else ""))
own = [r for r in rows if r["own"]]; pool = [r for r in rows if not r["own"]]
h = [r for r in own if r["task"].startswith("h")]; x = [r for r in own if r["task"].startswith("x")]
print(f"OWN: hidden {sum(r['ok'] for r in h)}/{len(h)}  extra {sum(r['ok'] for r in x)}/{len(x)}  "
      f"(detectable-only: {sum(r['ok'] for r in own if r['detectable'])}/{sum(r['detectable'] for r in own)})")
if pool:
    print(f"POOL (other phrasings): {sum(r['ok'] for r in pool)}/{len(pool)}  x: {sum(r['ok'] for r in pool if r['task'][0]=='x')}/{sum(r['task'][0]=='x' for r in pool)}")
if a.v:
    for r in rows:
        if not r["ok"] and r["detectable"]:
            print(("OWN  " if r["own"] else "pool ") + f"{r['scene']:32s} {r['text'][:80]!r}\n      plan {r['plan']} truth {r['truth']}" + (f" ERR {r['err']}" if r["err"] else ""))
if a.out: Path(a.out).write_text(json.dumps(rows, indent=1))
