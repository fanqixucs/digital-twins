import glob, json, math, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
from policy.scripted import perception
rows, missed, extra = [], [], 0
for f in sorted(glob.glob(sys.argv[2] + "/*.npz")):
    z = np.load(f); t = json.loads(str(z["truth"]))
    dets = perception.detect_parts(z["survey_wrist"], t["survey_q"])
    used = set()
    for name, p in t["parts"].items():
        if p["pos"][2] < -0.3: continue
        d = [(math.hypot(dd["xy"][0] - p["centre"][0], dd["xy"][1] - p["centre"][1]), i) for i, dd in enumerate(dets)]
        d = [x for x in d if x[0] < 0.05]
        R = np.array(p["R"]); standing = (abs(R[2, 0]) > 0.5) if not name.startswith(("washer","nut","clutter")) else (abs(R[2, 0]) < 0.5)
        if not d: missed.append((f.split("/")[-1], name, "standing" if standing else "lying", np.round(p["pos"][:2], 3).tolist())); continue
        e, i = min(d); used.add(i); dd = dets[i]
        rows.append((name.rstrip("0123456789"), "standing" if standing else "lying", 1000 * e, dd["length"] * 1000, dd["width"] * 1000, dd["hole"]))
    extra += len(dets) - len(used)
import collections
print(f"matched {len(rows)}, missed {len(missed)}, extra detections {extra}")
for m in missed[:12]: print("  MISSED", m)
by = collections.defaultdict(list)
for r in rows: by[(r[0], r[1])].append(r[2:])
for k, v in sorted(by.items()):
    v = np.array(v); print(f"  {k[0]:11s} {k[1]:8s} n={len(v):3d} | xy err mm med {np.median(v[:,0]):5.1f} max {v[:,0].max():5.1f} | length mm {v[:,1].min():4.0f}-{v[:,1].max():4.0f} | width {v[:,2].min():3.0f}-{v[:,2].max():3.0f} | hole {v[:,3].min():.2f}-{v[:,3].max():.2f}")
