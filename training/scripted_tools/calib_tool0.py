import json, sys
import numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[3])
try:
    import mujoco
    from rc_engine.tasks import make_env
    from rc_engine.embodiment import ARM_JOINTS, HOME_Q
except ImportError as exc:
    raise SystemExit(f"This tool requires MuJoCo and the contestant-pack engine: {exc}") from exc
G = json.load(open(sys.argv[2]))
import policy.scripted.geom as geom
env = make_env("bolt_to_tray"); env.reset(0, options={"profile": "public"}); m, d = env.model, env.data
base = m.body("base_link").id; tool0 = m.body("tool0").id; qadr = [m.jnt_qposadr[m.joint(j).id] for j in ARM_JOINTS]
def eng(q):
    d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)
    Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
    T = np.eye(4); T[:3, :3] = Rb.T @ d.xmat[tool0].reshape(3, 3); T[:3, 3] = (d.xpos[tool0] - pb) @ Rb; return T
rng = np.random.default_rng(0); Cs = []
for _ in range(50):
    q = np.array(HOME_Q) + rng.uniform(-1, 1, 6)
    Cs.append(np.linalg.inv(geom.dh_flange(q)) @ eng(q))
Cs = np.array(Cs); C = Cs.mean(0)
print("correction spread (max abs dev):", np.abs(Cs - C).max().round(6)); print(np.round(C, 4))
G["dh_flange_to_tool0"] = C.round(9).tolist(); json.dump(G, open(sys.argv[2], "w"), indent=1)
geom.G.cache_clear()
err = max(np.abs(geom.tool0(q) - eng(q)).max() for q in np.array(HOME_Q) + rng.uniform(-1, 1, (50, 6)))
print("tool0 pose max error vs engine:", err)
# wrist camera vs the truth set's true camera at reset
import glob
for f in sorted(glob.glob(sys.argv[4] + "/*_00[0-4].npz"))[:5]:
    t = json.loads(str(np.load(f)["truth"])); Tw = geom.wrist_camera(t["joint_pos"])
    print(f.split("/")[-1], "wrist cam pos err (mm):", round(1000 * float(np.linalg.norm(Tw[:3, 3] - np.array(t["cameras_true"]["wrist"]["pos"]))), 3),
          "rot err:", round(float(np.abs(Tw[:3, :3] - np.array(t["cameras_true"]["wrist"]["R"])).max()), 6))
