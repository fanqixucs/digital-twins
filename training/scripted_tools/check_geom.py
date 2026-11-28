import json, math, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
try:
    import mujoco
    from rc_engine.tasks import make_env
except ImportError as exc:
    raise SystemExit(f"This tool requires MuJoCo and the contestant-pack engine: {exc}") from exc
G = json.load(open(sys.argv[2]))
env = make_env("bolt_and_nut_to_fixture"); m, d = env.model, env.data
base = m.body("base_link").id
seat_err, cam = 0.0, {"left": [], "right": []}
for seed in range(40):
    env.reset(seed, options={"profile": "public"}); mujoco.mj_forward(m, d)
    Rb, pb = d.xmat[base].reshape(3, 3), d.xpos[base]
    tb = lambda p: (np.asarray(p) - pb) @ Rb
    fx = m.body("fixture").id; pf = tb(d.xpos[fx]); Rf = Rb.T @ d.xmat[fx].reshape(3, 3); yaw = math.atan2(Rf[1, 0], Rf[0, 0])
    c, s = math.cos(yaw), math.sin(yaw)
    for sid, st in env.seats.items():
        lp = np.array(G["seats_in_fixture_frame"][sid]["local_xy"])
        world = pf[:2] + np.array([c * lp[0] - s * lp[1], s * lp[0] + c * lp[1]])
        seat_err = max(seat_err, np.linalg.norm(world - tb([st.xy[0], st.xy[1], 0])[:2]))
    for n in cam:
        cid = m.camera(n).id
        cam[n].append(np.r_[tb(d.cam_xpos[cid]), (Rb.T @ d.cam_xmat[cid].reshape(3, 3)).ravel()])
print(f"max seat position error over 40 seeds using the fixed local table: {1000*seat_err:.2f} mm")
for n, v in cam.items():
    v = np.array(v); p = v[:, :3]
    print(f"{n}: position spread (std) {np.round(100*p.std(0),2)} cm, max dev from mean {100*np.abs(p-p.mean(0)).max():.2f} cm")
    R = v[:, 3:].mean(0).reshape(3, 3); U, _, Vt = np.linalg.svd(R); R = U @ Vt
    G["cameras"][n]["pos"] = p.mean(0).tolist(); G["cameras"][n]["R_cam_to_base"] = R.tolist(); G["cameras"][n]["note"] += "; nominal = mean over 40 public seeds (each episode jitters +-1.5 cm, +-1.5 deg)"
json.dump(G, open(sys.argv[2], "w"), indent=1)
