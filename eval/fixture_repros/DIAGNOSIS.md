| Rep | Result | Score | Terminal step | Successful goal | Main failure |
|---|---|---:|---:|---|---|
| 2 | FAIL | 9.54 | 1200 | M16 in bore_m16 | M30 reaches hex_m30 still on edge; occupancy review accepts it |
| 3 | FAIL | 7.50 | 1200 | M30 in hex_m30 | Close-up reacquires the wrong object; subsequent survey rejects the visible bolt fragment |
| 4 | FAIL | 9.51 | 1200 | M16 in bore_m16 | M24 misclassification repeats, but fixed destination works; M30 remains on edge |

# Measured fixture reconstruction diagnosis

Tested unchanged policy commit `2f51e4f6287592d864ed6ccd1150ed4f7c81c6d3`, including the retry bookkeeping fix.
Three serial 1200-step episodes, workshop, public visual seed 0, MuJoCo 4.0.1, JPEG quality 90,
`RC_SAFETY_STOP=enforce`, `MUJOCO_GL=cgl`. There were no protective stops or exceptions.
Cumulative policy act time was 9.71 / 10.39 / 9.86 seconds, below the enforced 90-second limit.
The optional VLM reported unavailable because this CPU run has no weights/GPU. These are log-based
scene reconstructions with explicit unknowns, not the original judged states; see [README](README.md).

Evidence: [measured states and decisions](results/measured.json), [rep 2 log](results/rep2.log),
[rep 3 log](results/rep3.log), [rep 4 log](results/rep4.log),
[rep 3 replay visibility and detections](results/rep3_visibility.json).
All coordinates below are metres; xy is in the robot base frame. Recorded physics z is relative to
the table/world origin, not the policy's robot-base z origin.

## Rep 2: the nut is found now, but remains on edge

- Step 80: the plan includes both goals, so the original missing-nut planning signature does not repeat.
- Step 386: the M16 first satisfies the engine's released, resting, seated goal test and stays seated.
- Step 604: the nut detection has `hole=0` and `width=0.053392 m`. In `skill_pocket.run`, the standing-nut
  flag requires width below 0.040 m. It therefore remains false despite the actual nut standing on edge.
- Step 623: close-up returns M30 at IoU 0.6272. `_look_and_pick` only runs the knock-over procedure when
  that standing flag is true; a low-quality lying-template match alone does not request reorientation.
  The policy proceeds to a normal pick and insertion while the nut's axis stays horizontal.
- Step 754: the nut loses finger contact after placement with 89.84 degrees tilt. By step 769 it rests
  at 90 degrees, 10.17 mm above the required seated height. Its xy is only 1.80 mm off centre.
- Step 839: the policy counts 2/2 placed. Step 863: review marks hex_m30 filled and bore_m16 empty,
  opposite to the actual goal states. The planner sees no remaining candidate, so review does not retry.
  The attempt waits to step 1200.

The measured defect here is pose classification and verification, not seat-centre precision. The
nut centre is within tolerance, but an edge-standing nut does not count as seated.

## Rep 3: occlusion leads to an identity switch, then a size-filter rejection

- Step 131: the leaning bolt is held; the lay-down maneuver starts. It is released at step 201.
- Step 237: policy reports the laid bolt at `(0.807821, -0.220900)`. Physics puts the actual bolt at
  `(0.769877, -0.105399)`, 121.57 mm away. A replay of this exact recorded state shows **zero visible
  bolt pixels** in the wrist camera: the fixture occludes it. The nut has 699 visible pixels, and
  rerunning the unchanged detector reproduces the selected detection over that nut (`hole=0`,
  length 53.65 mm, width 46.25 mm). `_laylook` accepts hole/length/proximity and chooses the longest
  candidate; it does not establish that this is still the carried bolt.
- Step 312: the attempted bolt grasp is empty (gripper 0.073). The real bolt remains on the table;
  the nut has moved slightly near the attempted grasp.
- Step 418: the survey sees 251 bolt pixels. The detector returns a bolt fragment only 23.42 mm long;
  `_resurvey` requires length greater than 35 mm, so this candidate is discarded. The nut is now correctly
  hole-bearing (`hole=0.222`) and also excluded from bolt recovery. The log reports the laid bolt missing.
- Step 589: the nut is genuinely seated in hex_m30. Step 627: the review calls both seats empty and
  the planner reports no remaining part. Fallback attempts to grasp the nut's old table position
  (empty grasps at 687 and 774). The bolt is never reacquired and the attempt times out at 1200.

This reproduces the historical lay-down/empty-grasp/lost-bolt sequence and supplies its missing physical
explanation in this reconstruction. The bolt was not dropped off the table: at termination its centre
is still approximately `(0.773, -0.102)`. The close-up's occlusion and the recovery filter explain the loss.

## Rep 4: destination preservation works; orientation still fails

- Step 398: the M16 is seated and remains seated.
- Step 620: the nut has `hole=0`, width 48.02 mm; as in rep 2, this fails the width-below-40-mm standing gate.
- Step 647: the close-up reports `nut_m24`, IoU 0.7206, for the real M30 nut. This repeats the size error.
- Step 703: the policy still targets **hex_m30**. The fixed-goal logic prevents the historical move to
  hex_m24, so the wrong-pocket part of the original failure is not reproduced on this commit.
- Step 777: the nut is released at 89.72 degrees tilt. It settles at 90 degrees, 10.17 mm too high,
  only 1.80 mm off the correct pocket centre.
- Step 903: review marks hex_m30 filled and the genuinely seated bore_m16 empty. No candidate remains
  for a retry. The episode waits to step 1200.

## Final engine measurements

Errors are the engine's actual scoring measurements. Bolt position uses the farther of the tip and
under-head bearing face from the bore axis; nut position uses its centre. Height is an absolute error.

| Rep | Part | Goal met | Position error / tolerance (mm) | Height error / tolerance (mm) | Tilt / tolerance (deg) | Flat yaw error / tolerance (deg) |
|---|---|---|---|---|---|---|
| 2 | M16 bolt | Yes | 0.353 / 3.0 | 0.063 / 3.0 | 0.317 / 10 | — |
| 2 | M30 nut | No | 1.799 / 3.5 | **10.173 / 2.0** | **90.0 / 10** | 1.920 / 14.772 |
| 3 | M16 bolt | No | **227.243 / 3.0** | **98.980 / 3.0** | **85.442 / 10** | — |
| 3 | M30 nut | Yes | 1.316 / 3.5 | 0.027 / 2.0 | 0.000 / 10 | 0.289 / 14.772 |
| 4 | M16 bolt | Yes | 0.760 / 3.0 | 0.050 / 3.0 | 0.682 / 10 | — |
| 4 | M30 nut | No | 1.802 / 3.5 | **10.173 / 2.0** | **90.0 / 10** | 0.074 / 14.772 |

## Implications for the next policy changes (not implemented here)

1. Detect nut pose independently of the width-only standing gate, then verify that it lies flat before
   insertion. The existing knock-over skill is bypassed in both failing nut scenes.
2. Preserve bolt identity through lay-down. If the bolt is occluded, change viewpoint before committing
   to another object. Recovery must account for partial silhouettes instead of silently rejecting them.
3. Distinguish seat occupancy from successful seating. `fallback.seated` checks image change and a nearby
   detection; it cannot establish height or orientation, and it misses these correctly seated bolt heads.
4. When a required goal is unmet but no candidate is visible, request another view/search. The current
   `if n and not left` branch declines retries before reaching the corrected `done_goals` clearing branch.

The bookkeeping fix is present; these traces do not show it malfunctioning. They show that incorrect
occupancy judgments and missing candidates can prevent the retry path from being entered at all.
