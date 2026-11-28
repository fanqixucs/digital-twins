import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
try:
    import mujoco
    from rc_engine.tasks import make_env
    from rc_engine.embodiment import ARM_JOINTS
except ImportError as exc:
    raise SystemExit(f"This tool requires MuJoCo and the contestant-pack engine: {exc}") from exc
Q = [-2.907, -1.663, -1.732, -1.318, 1.571, 0.627]
env = make_env("bolt_to_tray"); env.reset(0, options={"profile": "public"}); m, d = env.model, env.data
for j, qv in zip(ARM_JOINTS, Q): d.qpos[m.jnt_qposadr[m.joint(j).id]] = qv
mujoco.mj_forward(m, d)
robot_root = m.body_rootid[m.body("tool0").id]
r = mujoco.Renderer(m, 360, 640); r.enable_segmentation_rendering(); r.update_scene(d, camera="wrist")
seg = r.render()[..., 0]  # geom id per pixel (-1 = none)
robot = np.zeros(seg.shape, bool)
valid = seg >= 0
robot[valid] = m.body_rootid[m.geom_bodyid[seg[valid]]] == robot_root
import cv2
robot = cv2.dilate(robot.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
print("robot pixels in the survey view: %.1f%%, rows %d..%d" % (100 * robot.mean(), np.where(robot.any(1))[0].min(), np.where(robot.any(1))[0].max()))
np.save(sys.argv[2], robot); cv2.imwrite(sys.argv[3], robot.astype(np.uint8) * 255)
