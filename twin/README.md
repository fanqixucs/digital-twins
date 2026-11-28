# Reality Check digital twin

Copy the whole `twin/` package into the policy repository (including `twin/rc_engine/assets/`).
It uses Python 3.12, MuJoCo 4.0.1 and NumPy; there is no rendering, network, or dataset dependency.
The local engine comes from the contestant pack pinned in [PUBLISHED_FROM](PUBLISHED_FROM). Its
tabletop model keeps the robot, fixture, table and fastener physics; room geometry and textures
are omitted. Use the upstream pack rather than this copy for anything that needs images.

```python
from twin import EMPTY_GRIPPER, plan_in_twin

actions = plan_in_twin(
    "bolt_to_tray",
    fixture_pose=(0.594, 0.009, -1.57),
    parts=[{"kind": "bolt_m30x100", "xy": [0.70, -0.24], "yaw": 0.2, "state": "lying"}],
    start_q=obs["proprio"]["joint_pos"],
    start_gripper=obs["proprio"]["gripper"],
)
```

- All XY positions are in UR `base_link`, in metres; yaw is in radians. Positive X points
  toward the table, positive Y to the robot's left, and table Z is −0.187 m. For a lying bolt,
  yaw points toward the head if known; either end of its long axis is usable.
- For the tray task, pass one `bolt_m30x100` or `washer_m33`, plus any `clutter` detections
  (up to four). A standing bolt is initialized head-down. An unknown bolt state defaults to
  lying unless its detection fits the engine's leaning geometry near the fixture. For a
  bolt leaning against the fixture face, the planner tries to sweep it flat along the face
  and grasp across its ends with partially closed fingers. This uses the existing state
  and fixture-relative pose; no pitch estimate is required for that recovery.
- For `bolt_and_nut_to_fixture`, pass `bolt_m16x50` (target `bore_m16`), `nut_m30`
  (target `hex_m30`), the larger decoy bolt if detected, and up to three `clutter` detections. The
  decoy can be `bolt_m30x100` or `bolt_m24x70` (the decoy in the official public pack).
  Use a **signed** bolt yaw pointing toward the head for insertion. For a flat nut, use
  a flat's outward normal as yaw; for an on-edge nut, use its hole axis and state `standing`.
- Start from settled proprio. The runner adds deltas to **its commanded target**, not to
  measured joints; hold the survey or replan target until the two are close before calling.
  Actions are `(list[6], float)` at 20 Hz, with each delta at most 0.05 rad. The twin rejects
  plans that violate the engine's joint/safety box or exceed 0.45 m/s simulated flange speed.
- Fixture placement is more sensitive to perception error than a tray drop. If no full
  fixture plan succeeds but the twin verifies one seated part, the returned plan can stop
  after that placement and retreat. Planning stops starting work at an 8 s wall-clock
  deadline and returns the best verified prefix available. The input states describe table poses, not already
  seated parts; do not blindly re-stream from a partially completed fixture scene.
- `None` means no safe plan was found. If an empty grasp stops the simulation, the twin
  may try a different goal order offline and return a verified placement instead. If it
  returns the empty-grasp attempt, the actions end at the 12 zero-delta close steps, with no
  lift or transfer after that closure.
  The policy must also check **live** gripper proprio after those steps before sending a lift.
  If opening is at or below `EMPTY_GRIPPER`, discard the remainder, re-perceive and replan.

To plan on the stock fixture for an arbitrary task ID, pass the goals explicitly:

```python
actions = plan_in_twin(task_id, fixture_pose, parts, start_q, start_gripper, goals=[
    ("bolt_m24x70", "bore_m24"), ("nut_m36", "hex_m36"), ("washer_m33", "tray"),
])
```

This supports the M16/M24/M30 bolts in their matching bores, the M24/M30/M36 nuts in
their matching pockets, and kit bolts, nuts or washers in the tray. Unassigned detections
are obstacles/decoys; `clutter` without a known kind uses a generic part. When a kind
appears more than once, goals consume detections of that kind in input order. The returned
actions may complete only a subset of the goals. This does not implement stacked goals,
different fixture geometry, or instructions about which of two same-kind parts to choose.
M30 bore insertion uses a tilted pick to keep the wrist and pads clear of the fixture.
It has been verified for lying M30 bolts in nominal standalone scenes.

For a flat nut, replay with exact fixture/XY and a yaw error applied only to the detection
seated all three nut sizes at both −14° and +14°, and at +20°, in one nominal scene per size.
At +25°, only M24 seated; at +30°, none seated. These are perception-error tests, not
guaranteed limits in cluttered scenes or with an on-edge nut. The final alignment checked
by the engine is tighter: about 21.5° for M24, 14.8° for M30 and 11.9° for M36.

Insertion still needs the signed direction of a lying bolt. Reversing its head direction
can produce a valid simulated grasp and plan but fail on replay. The returned actions do
not incorporate any new camera measurements during insertion.

**Policy-side head check and regrasp.** Before streaming a bore plan, use the settled
overhead wrist image to compare the two ends of the bolt silhouette along its detected
axis. Compare widths just inside the end caps, not at the extreme endpoints. Use the
wider hex head to sign the axis only when both ends are visible and the width difference
is clear; if uncertain, take another view or defer the bore goal. The gripper opening
can detect a missed grasp, but a normal shank-width reading does not distinguish the ends.

If the live image contradicts the yaw used for a plan, discard that plan. When a lying
bolt has just been gripped and is still supported by the table, stop before lifting, open
at the current target, and use the policy's safe retreat to the survey pose. If the bolt
is already lifted, use a validated set-down before releasing, not a drop or the stale
insertion path. Re-perceive after settling, use the newly signed yaw, and replan from fresh
proprio so the new plan carries out the regrasp. If the detector still returns the
opposite sign for the **fresh** detection, flip it by π (in radians):

```python
import math

flipped = bolt["yaw"] + math.pi
bolt["yaw"] = (flipped + math.pi) % math.tau - math.pi
```

A simulated correction of a π error recovered the tested standalone M24 bore placement
and the M24 bore + M36 pocket + tray scene. The live image check and retreat are policy
responsibilities and were not exercised by that replay.

Run `python -m unittest discover -s twin` for the headless checks. For an open-loop benchmark at
the policy's survey pose, with fixture noise and 1–2 cm bolt XY error:

```sh
PYTHONPATH=/path/to/reality-check-practice/engine python -m twin.validate --official-engine --seeds 24
```

The benchmark uses Pillow only if replaying against the unmodified pack. Omit `--official-engine`
to replay in a second headless instance of the vendored engine. Use
`--task bolt_and_nut_to_fixture` for the fixture task and `--exact` to omit pose noise.
