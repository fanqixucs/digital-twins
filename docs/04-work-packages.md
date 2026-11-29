# Work packages for Devin

Do them roughly in this order. A and B can overlap. After each one, report what you ran and the numbers.

## A. Submission repo skeleton (do this first)
Copy the contestant pack's `starter/` into a fresh repo for our policy.
- Keep `manifest.json` (`contract` v0, `schema_version` 3) and add a `policy/` package with a `Policy` subclass.
- `load()` reads only from `RC_WEIGHTS_DIR` (`/weights`). It fails loudly if files are missing and never downloads.
- `act()` decodes the base64 JPEGs, builds the model input and returns an `action_chunk` (≤16 actions,
  values clipped to ±0.05, gripper in [0, 1]). It tracks the commanded joint target from `HOME_Q` (see `02-policy-contract.md`).
- Log timing per call with `print(..., flush=True)`.
- **Done when:**
  - `scripts/selftest.py --weights DIR` prints `ALL PASS`, using the SmolVLA example weights or the starter's example weights.
  - `practice run` completes on `--seeds 0-1` with a `VERDICT:` line (any score is fine at this stage).

## A2. Convert the organisers' real-arm dataset
Turn `w3joe/reality-check-dataset` (revision `v3.0`) into our training format (see `03-model-and-data-strategy.md`, "Data sources" item 1).
- action = 6 joint deltas (clipped to ±0.05) + the gripper command
- the same state/camera keys as the sim data
- instruction paraphrases per task
- Drop episodes the curation files mark as failures or rejects, if any slipped in.
- **Done when:**
  - The converted dataset loads with `LeRobotDataset`.
  - A replay of a few episodes' deltas in the official engine from `HOME_Q` moves the arm the same way
    (it won't grasp the same objects, because the scenes differ).
  - A delta-magnitude histogram is reported.

## B. Scripted demo generator in the official engine
In-process, using `rc_engine.tasks.make_env(...)` (see `03-model-and-data-strategy.md`, "Data sources" item 2).
- Start with `bolt_to_tray` (bolt and washer), then `bolt_and_nut_to_fixture`.
- Read the true poses from MuJoCo. Plan with IK, using the robot model in `engine/rc_engine/embodiment.py` (mink is in the image).
  Avoid the wrist 1 capsule–table collision noted in `docs/api.md`.
- Drive the arm only through legal joint deltas at 20 Hz. Record what the policy would see (3 images, proprio, instruction)
  plus the 7-d action.
- Grade with the engine's own evaluation. Keep the successes and record Q and steps.
- Write to a **LeRobot dataset** in the format LeRobot 0.7.0 uses (check `CODEBASE_VERSION` in the installed lerobot), with feature names and shapes documented in a README.
- **Done when:**
  - The success rate is reported over ≥50 seeds per public task, with precision (Q) stats.
  - A few sample videos are saved.
  - The dataset loads with `LeRobotDataset` and plays back.

## C. Broaden the generator (for the hidden tasks)
- Add other part→seat combinations from the parts package (every bolt size to its hole, every nut to its pocket, tray drops,
  decoy-avoidance cases).
- Add instruction paraphrases that name parts by kind, size or position.
- Widen the variation beyond the public profile (bigger fixture offsets and yaw, camera jitter, lighting, all 4 rooms,
  extra clutter), within what the engine allows.
- **Done when:** the generator takes a task spec + a variation level and produces N successful episodes. Report the success rate per combination.

## D. Training on Modal
A Modal app that fine-tunes with LeRobot 0.7.0 on our dataset(s).
- **SmolVLA first** (A10/L40S, ~1 h), **then π0.5** (H100/A100-80GB, bf16).
- Set `scheduler_decay_steps` = the total steps. Save a checkpoint every ~1,000 steps to a Modal Volume. Use `--detach`-able runs.
- Fix the saved config so it describes **our** features, not the base model's (see `05-lessons-and-gotchas.md`).
- **Ask before launching anything over ~$1** (GPU, hours, cost).
- **Done when:** a short smoke run trains, saves, and a checkpoint loads in the policy adapter (A) with selftest passing.

## E. Packaging the weights for `/weights`
A script that assembles the HF upload folder:
- the fine-tuned checkpoint
- any base/sub-model it references (e.g. SmolVLM2 for SmolVLA, PaliGemma parts for π0.5), with configs rewritten to
  `/weights/...` paths
- licence files

Keep one Hub repo per model family. For SmolVLA, `modal_eval.py::upload` tags the commit, writes
`provenance.json` in the snapshot and prints the exact `repo_id@SHA`. Pass `--eval-name <name>` to
write the publication record next to that volume eval's `run.json`; without it the publication record
has its own directory under `evals/`. The recorded policy SHA describes the checkout used for upload
selftest (or for the eval in the eval record), not proof of the training checkout. A dataset revision
is recorded as configured at training time; use a pinned dataset SHA at training time for reproducibility.
For an eval-only rerun, use `modal_eval.py::evaluate --model <org>/<model>@<full-HF-commit-sha>` from
the policy checkout with the matching `manifest.json` entry point. This downloads the snapshot without uploading it.

For manual publishing (including scripted/Qwen weights), put the known source model/dataset revisions,
policy Git SHA, run ID and checkpoint in `provenance.json` alongside the staged weights. Then:

```sh
hf upload <org>/<model> <weights-dir> --revision main --commit-message "Publish <tag>"
hf repos tag create <org>/<model> <tag> --revision <full-upload-commit-sha>
hf download <org>/<model> --revision <full-upload-commit-sha>
```

Use a tag such as `clean1-20261128T164737Z-step3000` (UTC; omit the step if unknown). Get the full
SHA from the upload commit URL, not the moving `main` ref. Selftest the pinned snapshot and test
with `practice --model ... --revision <full-upload-commit-sha>` before submission.
- **Done when:** `practice` runs the uploaded snapshot offline and reports load time, peak memory and `/act` p50/p95
  within budget (design for 60 s per attempt).

## F. Our own eval harness
A script around the engine/practice runner:
- fixed seeds per task, ≥10 attempts
- saves an mp4 per attempt
- outputs a table (success, steps, Q, the limiting measurement, `/act` seconds) and success rates with 95% confidence intervals
- an "unseen variation" mode (other rooms, wider fixture offsets, new phrasings) as a stand-in for the hidden tasks
- **Done when:** comparing two checkpoints on the same seeds is one command.

## What to hand back to the humans
For each candidate submission:
- the GitHub repo URL + commit SHA
- the HF model URL + revision SHA
- the `practice` output (VERDICT, per-attempt rows, `/act` timing, memory)
- a one-line note on what changed since the last one

A human then submits it on the event site.
