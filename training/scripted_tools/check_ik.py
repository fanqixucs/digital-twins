import math, sys, time
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
try:
    import mujoco
    from rc_engine.tasks import make_env
    from rc_engine.embodiment import ARM_JOINTS, HOME_Q, GRIPPERFRAME
except ImportError as exc:
    raise SystemExit(f"This tool requires MuJoCo and the contestant-pack engine: {exc}") from exc
from policy.scripted import ik, geom
env = make_env("bolt_to_tray"); env.reset(0, options={"profile": "public"}); m, d = env.model, env.data
base = m.body("base_link").id; site = m.site(GRIPPERFRAME).id; qadr = [m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS]
rng = np.random.default_rng(0); errs = []; fails = 0; t0 = time.time()
for _ in range(100):
    pos = np.array([rng.uniform(0.40, 0.85), rng.uniform(-0.45, 0.25), rng.uniform(-0.06, 0.10)])
    R = ik.rot_topdown(rng.uniform(-math.pi, math.pi))
    q = ik.solve(pos, R, HOME_Q)
    if q is None: fails += 1; continue
    d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)
    Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
    p_eng = (d.site_xpos[site] - pb) @ Rb; R_eng = Rb.T @ d.site_xmat[site].reshape(3, 3)
    errs.append((np.linalg.norm(p_eng - pos) * 1000, np.degrees(np.arccos(np.clip((np.trace(R_eng.T @ R) - 1) / 2, -1, 1))),
                 math.degrees(q[2]), math.degrees(q[0] - HOME_Q[0])))
e = np.array(errs)
print(f"{len(e)} solved, {fails} failed, {1000*(time.time()-t0)/100:.1f} ms each | engine-checked position error max {e[:,0].max():.3f} mm, rotation error max {e[:,1].max():.4f} deg | elbow (J3) range {e[:,2].min():.0f}..{e[:,2].max():.0f} deg | J1 offset from home {e[:,3].min():.0f}..{e[:,3].max():.0f} deg")
