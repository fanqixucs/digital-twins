import glob, json, math, sys, time
import numpy as np
sys.path.insert(0, sys.argv[1])
from policy.scripted import perception
errs = []
t0 = time.time()
for f in sorted(glob.glob(sys.argv[2] + "/*.npz")):
    z = np.load(f); t = json.loads(str(z["truth"]))
    (x, y, yaw), sc = perception.fit_fixture(z["wrist"], t["joint_pos"])
    tx, ty = t["fixture"]["xy"]; tyaw = t["fixture"]["yaw"]
    dyaw = (yaw - tyaw + math.pi) % (2 * math.pi) - math.pi
    errs.append((1000 * math.hypot(x - tx, y - ty), math.degrees(dyaw), sc))
e = np.array(errs)
print(f"{len(e)} scenes, {(time.time()-t0)/len(e):.2f} s each | position error mm: median {np.median(e[:,0]):.1f}, p90 {np.percentile(e[:,0],90):.1f}, max {e[:,0].max():.1f} | yaw error deg: median {np.median(np.abs(e[:,1])):.2f}, max {np.abs(e[:,1]).max():.2f} | IoU min {e[:,2].min():.3f}")
