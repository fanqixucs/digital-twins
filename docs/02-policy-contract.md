# The policy contract: what we submit and how it's called

Condensed from `contestants/SUBMIT.md`, `docs/api.md` and `starter/`. Read those for the full detail.

## What gets submitted
1. **A public GitHub repo** (+ a branch, tag or commit) with **`manifest.json` at the root**:
   ```json
   {"contract": "v0", "schema_version": 3, "entry_point": "policy.example:ExamplePolicy"}
   ```
   - `entry_point` is either a `rc_sdk.policy.Policy` subclass (`"package.module:Class"`, and the image serves HTTP for
     you; **prefer this**) or your own server program (it must listen on `0.0.0.0:8080` within 10 min, *before* loading).
   - **Python source only.** Nothing is installed. Dockerfiles and requirements files are ignored. Native binaries,
     `.whl` files, archives and symlinks are rejected.
   - Limits: 200 MB total, 2,000 files, 20 MB per file.
   - Don't name a top-level package after an image package (`torch`, `lerobot`, `rc_sdk`). Rename any vendored copies.
2. **A public, ungated Hugging Face model repo** holding **everything the policy loads**: weights, config, tokenizer,
   processor files, any base model, and any sub-model. Each one goes in its own subfolder.
   - Snapshots up to 100 GiB. Formats: safetensors preferred; no archives or TensorRT engines.
   - Mounted read-only at **`/weights`** (`RC_WEIGHTS_DIR`), with folders kept. **Offline** (`HF_HUB_OFFLINE=1`):
     loading a hub id by name fails.
   - Any config field that names another hub id must point at a `/weights/...` path instead.
     Example: SmolVLA's `vlm_model_name` = `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`.
   - **LoRA:** upload the merged model, or the base and the adapter as two subfolders.
   - **Licences:** only re-upload models whose licence allows public redistribution, and keep their licence/attribution files.
     `SUBMIT.md` specifically warns that Gemma/PaliGemma-based models "often restrict redistribution: check the licence first".
     That matters for π0/π0.5 (PaliGemma backbone). See `03-model-and-data-strategy.md`.
   - Keep the repo public and **never rewrite or delete the pinned commit** until results are final
     (otherwise the run fails with `weights_unavailable`, and it's charged).

## The runtime (judging image `rc-policy-v13`)
- **Hardware:** NVIDIA RTX PRO 6000 Blackwell (96 GB), amd64, 8 CPUs. One combined CPU + GPU memory limit
  (the value will be on the dashboard). **Python 3.12, CUDA 13.**
- **Key packages** (full list: `runtime/locks/requirements.amd64.txt`):
  - torch 2.14.1
  - transformers 5.22.2
  - **lerobot 0.7.0**
  - diffusers 0.39.0
  - accelerate, peft 0.22.0, timm, safetensors, bitsandbytes
  - jax/flax
  - onnxruntime-gpu
  - mujoco 4.0.1, mink 1.4.0, ikpy, opencv, open3d
- **No FlashAttention:** use `attn_implementation="sdpa"` (KSI-003).
- **Writable:** only `/scratch` (8 GB tmpfs, `TMPDIR=/scratch/tmp`). `/dev/shm` is 1 GB. `/submission` (your repo) is read-only and is the working directory.
- **The policy restarts before each of the 6 tasks**, so load time is paid 6 times. Limits:
  - 30 min per start (load + 3 untimed warmup calls)
  - **90 min for the whole judged run** (24 attempts + model download)

## `POST /act`: what comes in (schema v3)
```json
{
  "schema_version": 3, "episode_id": "8f3a", "step": 0, "task_id": "bolt_to_tray",
  "instruction": "Pick up the bolt and place it in the tray.",
  "images": {"wrist": "<b64 JPEG>", "left": "<b64 JPEG>", "right": "<b64 JPEG>"},
  "goal":   {"wrist": "<b64 JPEG>", "left": "<b64 JPEG>", "right": "<b64 JPEG>"},
  "proprio": {
    "joint_pos": [6 rad], "joint_vel": [6 rad/s], "gripper": 0.0-1.0 (1 = open),
    "ee_pos": [x, y, z m], "ee_quat": [w, x, y, z]
  }
}
```
- **Images:** 640×360 RGB JPEG, base64.
- **`goal`** = the same three views of *this attempt's finished scene*. They're fixed for the attempt, and optional to use.
- **Joint order:** shoulder pan, shoulder lift, elbow, wrist 1, wrist 2, wrist 3.
- **`ee_pos`/`ee_quat`** are in the UR `base_link` frame; the tabletop is at z = −0.187.
- **`task_id`** is a public id or `"1"`–`"4"` for hidden tasks. **Don't branch on it**: the hidden ids tell you nothing.
- The renderer is deterministic: same seed + same actions = identical pixels.

## What goes out
```json
{"type": "joint_delta", "values": [6 floats], "gripper": 0.0-1.0}
```
or a chunk of 1–16 of those:
```json
{"type": "action_chunk", "actions": [{"type": "joint_delta", "values": [...], "gripper": 1.0}, ...]}
```
- `Policy.act(obs)` returns just this action object. The image wraps it and echoes `episode_id`/`step` for you.
- **`values` are increments to the commanded joint *target*, not to `joint_pos`.**
  - Clamped to **±0.05 rad per joint per step** (1 rad/s; KSI-022).
  - Joint limits are ±2π, except the elbow at ±160°.
  - The whole step is scaled down if the TCP or the elbow would move faster than 1.5 m/s.
- At step 0 the target is `HOME_Q = [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]`. This is the
  value in the pinned practice pack. The wrapper bases model deltas on measured `joint_pos` and separately
  estimates the engine target from the previous chunk prefix implied by the observation step counter.
  The estimate is not feedback from the engine: held, clamped or scaled actions can make it drift.
- The wrapper caps planned target flange travel at **0.45 m/s** and checks the workspace and J1/J3
  with margins. If a step would exceed the **3 cm** flange gap, the wrapper scales or drops it and
  holds the last gripper command and joint target for the rest of the chunk. If lag already exceeds 3 cm at
  a new observation, it requests one bounded step back toward the measured joints, then holds, without
  querying the model. The engine still checks actual motion every **5 ms** and
  stops above **0.6 m/s** or outside its bounds. These planned checks are not a guarantee.
- **`gripper` is an absolute target in [0, 1], 1 = open.** It isn't summed.
- A malformed response becomes a held step (zero delta, previous gripper).

## Time budget
`/act` gets **90 s cumulative per attempt** (the event page said 60 s, so **design for 60 s**), transport included.
The policy admits inference against a **60 s per-episode estimate**: reserve **16 s** for first-call warmup
plus **131 ms** per inference, charging the measured wall time instead if it was higher. When the next call
doesn't fit, return hold chunks without inference. This cannot preempt a slow in-flight call or enforce the
runner's transport deadline.
| Actions per call | Calls per attempt | Budget per call (90 s) | Budget per call (60 s) |
|---|---|---|---|
| 1 | 1,200 | 75 ms | 50 ms |
| 4 | 300 | 300 ms | 200 ms |
| 16 (max) | 75 | 1.2 s | 0.8 s |

Overhead is about 23 ms per call (provisional). **A big model must return chunks.**

## Testing locally before a human submits
1. `python3 scripts/selftest.py --weights DIR` (in the policy repo): must end with `ALL PASS`.
2. Upload the weights to HF, then test the exact snapshot:
   `hf download <org>/<model> --revision <rev> --local-dir /tmp/snapshot` and run selftest again on it.
3. The **`practice` tool** (from the contestant-pack root) runs the published image with the judged loader, mounts and
   offline settings against the public engine:
   ```sh
   cd /path/to/reality-check-practice
   test "$(cat PUBLISHED_FROM)" = a4979fcf6edbb147c6e76ac9f7c1f22112e00589 || exit 1
   (cd runner && uv sync --group practice)
   docker build -t rc-engine:dev engine/
   docker run -d --rm --name rc-engine -p 127.0.0.1:8090:8090 --gpus all -e MUJOCO_GL=egl -e NVIDIA_DRIVER_CAPABILITIES=all rc-engine:dev
   runner/.venv/bin/python -m practice run --repo /path/to/policy --model https://huggingface.co/<org>/<model> --revision <rev> --seeds 0-3
   ```
   It ends with a `VERDICT:` line and prints `/act` p50/p95 and seconds per attempt against the budget.
   Check protective-stop counts, task completion and cumulative `/act` time. A hold keeps the normal
   inference cadence but may slow task progress.
   - Without an NVIDIA GPU, the CPU runs at about 3 steps/s.
   - On macOS the engine also runs natively, at about 20–30 steps/s:
     `cd engine && uv sync && MUJOCO_GL=cgl .venv/bin/python -m rc_engine`, then drive it with `runner`'s
     `rc_runner.practice --engine http://127.0.0.1:8090 --policy http://127.0.0.1:8080 --judged`.
   - `--room real_cell` rehearses the venue room.

## The engine API (for data generation and our own eval)
- The engine serves `GET /tasks` and `POST /reset` / `POST /step` on port 8090.
- `/reset` takes options `{"profile": "public"}` (the `"eval"` profile is organiser-private) and, for practice,
  `{"room": ...}`.
- **The HTTP API doesn't expose part poses.** For a scripted (privileged) demo generator, import the engine in-process
  instead: `rc_engine.tasks.make_env(task_id)` returns a `TabletopEnv` with `.model` / `.data` (MuJoCo), and
  `tabletop.py` holds the part bodies, seats and the `Evaluation` used for grading. Verify these names in the code.
- **Robot notes for IK** (`docs/api.md`, "Robot model notes"):
  - The robot model is in `engine/rc_engine/embodiment.py`.
  - Collisions use primitive capsules, not the visual meshes.
  - On the default IK branch, holding the tool horizontal about 15 cm above the table drives the **wrist 1 capsule into the
    table**: choose another branch or heading.
  - At home, the gripper can hide parts from the left camera.
