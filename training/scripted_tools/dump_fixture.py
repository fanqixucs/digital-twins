import json, math, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
try:
    import mujoco
    from rc_engine.tasks import make_env
except ImportError as exc:
    raise SystemExit(f"This tool requires MuJoCo and the contestant-pack engine: {exc}") from exc
env = make_env("bolt_to_tray"); env.reset(0, options={"profile": "public"}); m, d = env.model, env.data; mujoco.mj_forward(m, d)
fx = m.body("fixture").id
names = {mujoco.mjtGeom(i).name for i in range(9)}
boxes, other = [], {}
pf, Rf = d.xpos[fx], d.xmat[fx].reshape(3, 3)
for g in range(m.ngeom):
    b = m.geom_bodyid[g]
    if b != fx and m.body_rootid[b] != fx and m.body_parentid[b] != fx: continue
    t = mujoco.mjtGeom(m.geom_type[g]).name
    # geom pose in the fixture body frame
    p = Rf.T @ (d.geom_xpos[g] - pf); R = Rf.T @ d.geom_xmat[g].reshape(3, 3)
    rgba = m.geom_rgba[g].round(3).tolist(); vis = bool(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0)
    if t == "mjGEOM_BOX":
        boxes.append({"pos": p.tolist(), "R": R.tolist(), "half": m.geom_size[g].tolist(), "rgba": rgba, "visual_only": vis, "group": int(m.geom_group[g])})
    else:
        other[t] = other.get(t, 0) + 1
print("fixture body z (world):", round(float(pf[2]), 4), "| boxes:", len(boxes), "| other geom types:", other)
for bx in boxes[:40]: print("  box pos", np.round(bx["pos"], 4), "half", np.round(bx["half"], 4), "vis_only", bx["visual_only"], "grp", bx["group"], "rgba", bx["rgba"])
G = json.load(open(sys.argv[2])); G["fixture_boxes_in_fixture_frame"] = boxes; json.dump(G, open(sys.argv[2], "w"), indent=1)
