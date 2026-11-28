"""Add fixture_fit + survey_dets to each scene json and write JPEG copies (what the policy really gets) as .npz."""
import json, sys, io
from pathlib import Path
import numpy as np
from PIL import Image
from policy.scripted import perception
S = Path(sys.argv[1])
def jpeg(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=int(sys.argv[2]) if len(sys.argv) > 2 else 90)
    return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
for js in sorted(S.glob("scenes/*.json")):
    t = json.loads(js.read_text()); d = np.load(js.with_suffix(".npz"))
    if "fixture_fit" not in t:
        cur = jpeg(d["cur_wrist"])
        t["fixture_fit"], _ = perception.fit_fixture(cur, np.array(t["joint_pos0"]))
        t["survey_dets"] = perception.detect_parts(jpeg(d["survey_wrist"]), np.array(t["survey_joint_pos"]))
        js.write_text(json.dumps(t, indent=1))
    np.savez_compressed(S / "scenes" / (js.stem + ".jpg.npz"), **{k: jpeg(d[k]) for k in d.files if k != "survey_wrist"})
    print(js.stem, flush=True)
