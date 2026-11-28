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
  lying unless its detection fits the engine's leaning geometry near the fixture.
- For `bolt_and_nut_to_fixture`, pass `bolt_m16x50` (target `bore_m16`), `nut_m30`
  (target `hex_m30`), the larger decoy bolt, and up to three `clutter` detections. The
  decoy can be `bolt_m30x100` or `bolt_m24x70` (the decoy in the official public pack).
  Use a **signed** bolt yaw pointing toward the head for insertion. For a flat nut, use
  a flat's outward normal as yaw; for an on-edge nut, use its hole axis and state `standing`.
- Start from settled proprio. The runner adds deltas to **its commanded target**, not to
  measured joints; hold the survey or replan target until the two are close before calling.
  Actions are `(list[6], float)` at 20 Hz, with each delta at most 0.05 rad. The twin rejects
  plans that violate the engine's joint/safety box or exceed 0.45 m/s simulated flange speed.
- Fixture placement is more sensitive to perception error than a tray drop. If no full
  fixture plan succeeds but the twin verifies one seated part, the returned plan can stop
  after that placement and retreat. The input states describe table poses, not already
  seated parts; do not blindly re-stream from a partially completed fixture scene.
- `None` means no safe plan was found. If the twin detects an empty grasp, it
  returns only the prefix through the 12 zero-delta close steps, with no lift or transfer.
  The policy must also check **live** gripper proprio after those steps before sending a lift.
  If opening is at or below `EMPTY_GRIPPER`, discard the remainder, re-perceive and replan.

Run `python -m unittest discover -s twin` for the headless checks. For an open-loop benchmark at
the policy's survey pose, with fixture noise and 1–2 cm bolt XY error:

```sh
PYTHONPATH=/path/to/reality-check-practice/engine python -m twin.validate --official-engine --seeds 24
```

The benchmark uses Pillow only if replaying against the unmodified pack. Omit `--official-engine`
to replay in a second headless instance of the vendored engine. Use
`--task bolt_and_nut_to_fixture` for the fixture task and `--exact` to omit pose noise.
