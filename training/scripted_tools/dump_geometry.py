"""Export the official engine's fixed geometry (base_link frame) for a camera-based policy: camera models, table height,
tool0 -> gripperframe / wrist camera offsets, and every seat relative to the fixture pose."""
import json, math, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
try:
    import mujoco
    from rc_engine.tasks import make_env
    from rc_engine.embodiment import ARM_JOINTS, HOME_Q, GRIPPERFRAME, WRIST_CAMERA
except ImportError as exc:
    raise SystemExit(f"This tool requires MuJoCo and the contestant-pack engine: {exc}") from exc
env = make_env("bolt_to_tray"); env.reset(0, options={"profile": "public"})
m, d = env.model, env.data
mujoco.mj_forward(m, d)
base = m.body("base_link").id
Rb, pb = d.xmat[base].reshape(3, 3).copy(), d.xpos[base].copy()
def to_base(p, R=None):
    pp = (np.asarray(p) - pb) @ Rb
    return pp if R is None else (pp, Rb.T @ np.asarray(R).reshape(3, 3))
def T(R, p):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M
out = {"frame": "UR base_link (x toward the table, y left, z up), metres", "world_to_base": {"R": Rb.tolist(), "p": pb.tolist()}}
out["table_z"] = float(to_base([0, 0, 0])[2])  # world z = 0 is the table top? checked below
# cameras: left/right nominal (seed's jitter excluded: read model defaults)
cams = {}
for name in ("left", "right", WRIST_CAMERA):
    cid = m.camera(name).id
    p, R = to_base(d.cam_xpos[cid], d.cam_xmat[cid])
    cams[name] = {"pos": p.tolist(), "R_cam_to_base": R.tolist(), "fovy_deg": float(m.cam_fovy[cid]), "size": [640, 360],
                  "note": "MuJoCo camera: looks along -z, x right, y up"}
tool0 = m.body("tool0").id
T_t = T(*to_base(d.xpos[tool0], d.xmat[tool0])[::-1]) if False else None
p_t, R_t = to_base(d.xpos[tool0], d.xmat[tool0])
Tt = T(R_t, p_t); Tt_inv = np.linalg.inv(Tt)
cw = m.camera(WRIST_CAMERA).id
pw, Rw = to_base(d.cam_xpos[cw], d.cam_xmat[cw])
out["tool0_to_wrist_cam"] = (Tt_inv @ T(Rw, pw)).tolist()
sg = m.site(GRIPPERFRAME).id
ps, Rs = to_base(d.site_xpos[sg], d.site_xmat[sg])
out["tool0_to_gripperframe"] = (Tt_inv @ T(Rs, ps)).tolist()
out["cameras"] = cams
out["home_q"] = list(HOME_Q)
# fixture body + seats in the fixture frame
fx = m.body("fixture").id
pf, Rf = to_base(d.xpos[fx], d.xmat[fx])
fyaw = math.atan2(Rf[1, 0], Rf[0, 0])
out["fixture_pose_seed0"] = {"xy": pf[:2].tolist(), "z": float(pf[2]), "yaw": fyaw}
seats = {}
for sid, s in env.seats.items():
    sp = to_base([s.xy[0], s.xy[1], 0.0])
    dx, dy = sp[0] - pf[0], sp[1] - pf[1]
    c, si = math.cos(fyaw), math.sin(fyaw)
    seats[sid] = {"kind": s.kind, "local_xy": [c * dx + si * dy, -si * dx + c * dy],
                  "floor_z": float(to_base([0, 0, s.floor_z])[2]), "top_z": float(to_base([0, 0, s.top_z])[2]),
                  "diameter": s.diameter, "chamfer": s.chamfer, "across_flats": s.across_flats,
                  "flat_normal_yaw_rel": (s.flat_normal_yaw - fyaw) if s.kind == "hex_pocket" else 0.0,
                  "half": list(s.half), "intended_part": s.intended_part}
out["seats_in_fixture_frame"] = seats
print("table (world z=0) in base z:", round(out["table_z"], 4), "| cell.json says -0.187")
print("fixture seed0:", out["fixture_pose_seed0"])
print("tool0->gripperframe offset:", np.round(np.array(out["tool0_to_gripperframe"])[:3, 3], 4))
print("tool0->wrist cam offset:", np.round(np.array(out["tool0_to_wrist_cam"])[:3, 3], 4))
for k, v in seats.items(): print(f"  {k:10s} {v['kind']:13s} local {np.round(v['local_xy'],4)} floor {v['floor_z']:.4f} top {v['top_z']:.4f} diam {v['diameter']} af {v['across_flats']} half {v['half']}")
json.dump(out, open(sys.argv[2], "w"), indent=1)
