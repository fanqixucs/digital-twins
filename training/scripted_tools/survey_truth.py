import glob, io, json, sys
import numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1])
try:
    import mujoco
    from rc_engine.tasks import make_env
    from rc_engine.embodiment import ARM_JOINTS
except ImportError as exc:
    raise SystemExit(f"This tool requires MuJoCo and the contestant-pack engine: {exc}") from exc
Q = [-2.907, -1.663, -1.732, -1.318, 1.571, 0.627]
def jpeg(a, q=90):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=q); return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
envs = {}
for f in sorted(glob.glob(sys.argv[2] + "/*.npz")):
    z = dict(np.load(f)); t = json.loads(str(z["truth"]))
    env = envs.get(t["task"]) or envs.setdefault(t["task"], make_env(t["task"]))
    env.reset(t["seed"], options={"profile": "public"}); m, d = env.model, env.data
    for j, qv in zip(ARM_JOINTS, Q): d.qpos[m.jnt_qposadr[m.joint(j).id]] = qv
    mujoco.mj_forward(m, d)
    z["survey_wrist"] = jpeg(env._obs().images["wrist"]); t["survey_q"] = Q
    z["truth"] = json.dumps(t); np.savez_compressed(f, **z)
print("ok")
