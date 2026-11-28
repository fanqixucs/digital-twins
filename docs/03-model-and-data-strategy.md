# Model and data strategy

## The big idea
The winner is likely the team with **the most good, varied training data from the official engine**, not the fanciest
model. So the plan pairs a strong pretrained VLA with a **scripted demo generator** running in the official simulator.

## Models
### Main bet: π0.5 (`lerobot/pi05_base`, ~3B), fine-tuned with LeRobot
- **Generalisation is 75% of the score.** π0.5 is the strongest open model at following new instructions in new scenes,
  and the hidden tasks use new phrasings and possibly new parts.
- **It runs in the judging image:** LeRobot 0.7.0 is installed and includes π0, π0.5, SmolVLA and ACT. ~3B is the size the
  organisers call the "sweet spot".
- **It fits the time budget** if it returns **16-action chunks**: 75 calls per attempt, so ~0.8–1.2 s per call. Measure this.
- **Licence check required.** `pi05_base` is ungated on HF but built on PaliGemma (Gemma terms). `SUBMIT.md` warns that
  Gemma-based models "often restrict redistribution". Before relying on it, read the model card and licence files.
  - If redistribution is allowed with notice, re-upload with the licence/terms files alongside.
  - If unclear, flag it to a human so they can ask the organisers.
  - The fallback is SmolVLA (Apache-2.0).
- **Cost:** a 3B fine-tune needs an H100/A100-80GB class GPU for hours. Use bf16. Ask before launching (ground rule 2).

### Safety net: SmolVLA (`lerobot/smolvla_base`, 450M, Apache-2.0)
- It trains in about 1 h on an A10. Use it **first**, to prove the whole pipeline (data → train → `/weights` → practice →
  submission) end to end while π0.5 is being set up.
- The official pack has an adapter (`starter/examples/smolvla/smolvla.py`), but **it's a weak translation**:
  - `smolvla_base`'s 6-number action isn't a joint delta.
  - It sets gripper = 0 (= **closed**).
  - Our fine-tune should instead output our own action space directly (below).

### Not the main bet
- **FLUX 3 Action** (a sponsor): the organisers only smoke-tested it (KSI-030: loads, outputs one action), and it needs a
  video model. A side experiment at most.
- **ACT / diffusion policy from scratch:** they have no language understanding, so they can't tell "smaller bolt" from "larger bolt".
- **Dark horse, hand-coded vision + IK (no learned policy).** It's allowed ("anything that works from the cameras"), and the image
  ships `mink`, `ikpy`, `opencv`, `open3d` and the same MuJoCo robot model. It suits the tight tolerances, but it's brittle
  on hidden tasks and costs hours of perception work. Not planned unless a human asks.

## Action and observation representation for training
- **Action (7-d):** the 6 joint-target increments for that step (each within ±0.05 rad) + the absolute gripper target [0, 1].
  - This *is* the submission's `joint_delta`, so no translation is needed at inference. The model predicts chunks of up to 16.
  - At inference, clip to ±0.05 and return an `action_chunk`.
- **State:** `joint_pos` (6) + `gripper` (1), and optionally `ee_pos` + `ee_quat`.
  - Keep it identical between the dataset, the training config and the policy adapter.
- **Cameras:** `wrist`, `left`, `right`, at a resolution the model expects (e.g. resized from 640×360).
- **Goal images:** start without them. Later experiment: add the goal `left` view as an extra image slot. It shows the
  target seat, which may help on hidden tasks, but it costs inference time.
- **Instruction:** the plain-language string. **Augment it with paraphrases** in the dataset (synonyms, reordered clauses,
  size/position references), because the hidden tasks use phrasings we never see.

## Data sources
1. **The organisers' demonstration data: `w3joe/reality-check-dataset`** on Hugging Face (public, ungated). Load it with
   `LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0")`.
   - **Format:** LeRobot v3.0, 20 Hz, from the **real** UR12e cell, `robot_type: ur12e_robotiq_2f140`.
     90 episodes and 22,410 frames (~19 min) at the 12:30 check.
     - Episodes run 99–370 frames (median ~12 s).
     - 59 human demos + 31 policy rollouts.
     - The selection may change: a hand-guiding audit was still pending.
   - **Tasks (3, one instruction string each):**
     - `bolt_to_tray` (47 episodes; also includes small round parts)
     - `bolt_to_fixture` (18)
     - `nut_to_fixture` (25)
     - The last two are the two halves of `bolt_and_nut_to_fixture`.
   - **Features:**
     - `observation.state` (7) = 6 joints (rad) + gripper opening (0 closed, 1 open)
     - `observation.velocity` (6)
     - `observation.images.{left,right,wrist}` at 360×640
     - `action` (7) = **next measured *absolute* joint positions** + the gripper command
     - **No goal images**, no `ee_pos`/`ee_quat`
   - **Action conversion (required):** our policy outputs joint *deltas*. So the training target is
     `action[:6] - state[:6]` (or the difference between consecutive targets), plus `action[6]` as the gripper target.
     - We measured on file 0 (60 episodes): |delta| p99 ≈ 0.015–0.05 rad per joint. **1.5% of frames exceed 0.05 rad**
       (the max is 0.08, on the wrist joints). Clip those, or split them over two steps.
   - **Episodes start at the new `HOME_Q`**: the first-frame mean matches it to about 0.01 rad.
   - **The images come from real cameras** (real lighting and backgrounds; the card says "real lighting and backgrounds
     differ from the simulator's rooms"), but **judging renders in sim**. So this data teaches the motions, while
     **sim-rendered data is still needed** for the visuals. It's also the most relevant data for the real-arm final.
   - **Language:** just 3 fixed sentences, so **paraphrase augmentation is essential**.
   - Raw JSON/MCAP recordings are in the same repo (tag `raw-20261128`), including failures. Their `ee_pos`/`ee_quat`
     use an old palm convention: ignore them. Some early recordings have a +2π offset on wrist 3 (see the dataset card).
   - Licence: RULES.md says MIT, but the dataset card says none is specified. It's organiser-provided, so use is allowed.
2. **Scripted demos from the official engine (the big lever):**
   - **Driver:** a privileged controller that reads the true part and seat poses from MuJoCo and plans IK waypoints:
     approach above the part, descend, close, lift, carry, align (the bolt head-up over its hole; the nut's flats yawed
     to the pocket), lower, release, retreat.
   - **Execution:** it runs through the **same action interface** (joint deltas ≤ 0.05 rad, 20 Hz), so the recorded actions are legal.
   - **What to record:** the policy-visible observations only (3 camera images + proprio + instruction, optionally goal images).
     **Never record privileged state as an input.**
   - **Grading:** grade every episode with the engine's own `Evaluation`. **Keep only successes**, and prefer high-precision ones (high Q).
   - **Coverage:** randomise across all seeds/rooms/start states (lying, standing and leaning bolts; nuts on edge), the
     fixture pose and the camera jitter. Also go **beyond the public profile's ranges**, because hidden attempts vary more.
   - **Beyond the public tasks:** generate other plausible part-to-seat combinations from the same parts package (other
     bolt sizes into their holes, other nuts into their pockets, the washer/nuts to the tray, decoy-avoidance variants).
     Hidden tasks may use any part in the package.
   - **Speed:** shorter successful trajectories score better (the time bonus), but reliability matters far more.
3. **Image augmentation** during training: colour/brightness jitter and small crops/shifts (they target the lighting,
   tint and camera-jitter variation).
4. **The policy's own successful rollouts** from eval, added back into the dataset (cheap extra data later on).

## The training/eval loop
1. Train (Modal), saving checkpoints every ~1,000 steps.
2. Evaluate several checkpoints with the `practice` tool / our harness on **fixed seeds**, ≥10 attempts per task.
   Report success counts with confidence intervals.
3. **Watch the failure videos** and group them: missed grasp, dropped part, wrong part, bad seating (tilt/yaw), timeout.
4. Generate more data aimed at the biggest failure group, then retrain.
5. Choose checkpoints by **finish rate on unseen variations** (other rooms, fixture shifts, new phrasings), not by public-task score alone.
