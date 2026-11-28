"""Truth set for perception: per seed, the step-0 policy images (JPEG round trip as judged) + true poses (base frame)."""
import io, json, math, sys
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0, sys.argv[1])
try:
    import mujoco
    from rc_engine.tasks import make_env
except ImportError as exc:
    raise SystemExit(f"This tool requires MuJoCo and the contestant-pack engine: {exc}") from exc
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
def jpeg(a, q=90):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=q); return np.asarray(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
for task in ("bolt_to_tray", "bolt_and_nut_to_fixture"):
    env = make_env(task)
    for seed in range(int(sys.argv[3])):
        obs = env.reset(seed, options={"profile": "public"}); m, d = env.model, env.data; base = m.body("base_link").id; mujoco.mj_forward(m, d)
        Rb, pb = d.xmat[base].reshape(3, 3).copy(), d.xpos[base].copy()
        tb = lambda p: (np.asarray(p) - pb) @ Rb
        parts = {}
        for name, b in env.part_body.items():
            R = Rb.T @ d.xmat[b].reshape(3, 3)
            gs = [g for g in range(m.ngeom) if m.geom_bodyid[g] == b]
            centre = tb(np.mean([d.geom_xpos[g] for g in gs], 0)) if gs else tb(d.xpos[b])
            parts[name] = {"pos": tb(d.xpos[b]).tolist(), "centre": centre.tolist(), "R": R.tolist(), "part_id": env._parts[name].part.part_id if name in env._parts else None}
        fx = m.body("fixture").id; pf = tb(d.xpos[fx]); Rf = Rb.T @ d.xmat[fx].reshape(3, 3)
        cams = {n: {"pos": tb(d.cam_xpos[m.camera(n).id]).tolist(), "R": (Rb.T @ d.cam_xmat[m.camera(n).id].reshape(3, 3)).tolist()} for n in ("left", "right", "wrist")}
        goals = [{"part": g.part, "seat": g.seat} for g in env.task.goals]
        truth = {"task": task, "seed": seed, "instruction": env.task.sentence() if hasattr(env.task, "sentence") else None,
                 "fixture": {"xy": pf[:2].tolist(), "yaw": math.atan2(Rf[1, 0], Rf[0, 0])}, "parts": parts, "goals": goals,
                 "cameras_true": cams, "joint_pos": list(obs.joint_pos), "room": getattr(env, "_room", None)}
        np.savez_compressed(out / f"{task}_{seed:03d}.npz", **{k: jpeg(v) for k, v in obs.images.items()}, truth=json.dumps(truth))
        print(task, seed, list(obs.images), {k: v.shape for k, v in obs.images.items()}, flush=True) if seed < 1 else None
print("done", len(list(out.glob('*.npz'))))
