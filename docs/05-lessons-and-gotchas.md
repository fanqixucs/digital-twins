# Lessons from our practice runs, and gotchas from the rules

Before the event we fine-tuned SmolVLA on LIBERO on Modal and built a home-made MuJoCo pick-and-place bench.
Here's what bit us, and what the official pack warns about.

## Silent format mismatches (the #1 bug)
- **Camera names:** SmolVLA expects `observation.images.camera1/2/3`; datasets use other names. A wrong or missing
  `rename_map` doesn't crash anything: **the robot just flails.** Print the dataset features next to the model's expected
  inputs before training.
- **Saved features:** fine-tuning from `smolvla_base` saved the *base model's* feature labels (6-d state, 3 cameras) into
  `config.json` and `policy_preprocessor.json`, not our data's. Eval then refused to load it. We fixed it by rewriting
  those two files after training. Check them on every checkpoint.
- **The action space:** the official SmolVLA adapter maps a 6-number base action to deltas and sets **gripper = 0 (closed)**.
  Our dataset defines the 7-d action itself, so the model outputs it directly.
- **Normalisation stats** travel with the checkpoint (pre/post-processor files). Upload them to `/weights` too.

## Training
- Set **`scheduler_decay_steps` = total steps** for short runs, or the default decay (30k) never kicks in.
- Save checkpoints often and **evaluate several**. The last one isn't automatically the best.
- Use `modal run --detach` so training survives a closed laptop. The team leaves the venue at 19:00 on Saturday.
- Reference timing: a 5k-step SmolVLA fine-tune (batch 32) took 54 min on an A10 (~$1.60).

## Evaluation
- Results are noisy: 13/30 is really anywhere from 27% to 61% (95% confidence interval). Compare on the **same seeds and
  counts**, and don't chase 1–2 attempt differences.
- **Watch the videos.** Failures cluster, and the cluster tells you what data is missing.

## Simulation and grasping (from our bench)
- **Robotiq fingers swing down ~1.3 cm as they close** (a claw-like arc). Aim where the pads will be *once closed*, and keep
  the closed fingertips a few mm above the table.
- **Tunnelling:** small, fast parts can pass through thin geometry between physics steps (our nut fell through a 5 mm tray
  floor). Release parts low and slowly. Don't trust a "success" without checking the part actually rests on the floor.
- **Wrist 1 capsule vs table:** on the default IK branch, holding the tool horizontal ~15 cm above the table hits the table
  (`docs/api.md`). Pick another branch or heading.
- **The joint step clamp:** 0.05 rad per step. Plans with bigger steps get clamped and move differently, including on the real arm.

## Submission gotchas (from the official pack)
- **The home pose changed on Sat 28 Nov** (the newer pack): use the pack's `HOME_Q`, never a value copied from older docs.
- **The real dataset's `action` is absolute joint positions**, but the policy must output deltas. Convert it.
- **Base models must be inside your HF repo.** The runner ignores a top-level `.cache/` folder, and the image's own caches don't count.
- **Offline at judging.** Any hub id loaded by name fails. Disable pretrained-backbone downloads in configs.
- **Listen before loading** (program-form servers). The class form handles this for you.
- **Only `/scratch` is writable.** Caches, compiled kernels and temp files go there.
- **No FlashAttention:** switch to SDPA, in `config.json` too.
- **Memory:** one combined CPU + GPU limit. Load once, in bf16/fp16.
- **Load time × 6:** the policy restarts before every task. Keep load + warmup short.
- **A crashed run still costs the team's hour.** Always pass selftest + practice on the *exact* HF revision first.
- **Don't branch on `task_id`.** Hidden ids are anonymous.
- **The decoy rule:** any decoy or extra part in a goal's seat zeroes the attempt, so the policy must not "tidy up" the wrong parts into seats.
- **Precision is the worst single measurement.** One crooked bolt caps the attempt's quality bonus, though completion (70 pts) matters far more.
