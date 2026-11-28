# Status: where we are (Sat 28 Nov, 13:50)

Owner of this workstream: **Emilija** (training, eval, submission pipeline). **Devin** is building sim demos (below).
Updated as things change. Newest at the top of each section.

## In one paragraph
We have a working pipeline from the organisers' dataset to a policy running in their simulator:
- the data trains on Modal
- the policy loads offline like judging
- their runner scores it

Stage 1 scored **0 on all 8 public attempts** (details below). Stage 2 (3,000 more steps on top of it) is trained, and **its sim test is running now**.
**Nothing submitted yet:** we submit once the sim shows a sensible result. The big expected jump comes from
**sim-rendered demos** (Devin), because the organisers' data is real-camera footage while judging renders in sim.

## What works (verified)
| Piece | Result |
|---|---|
| Organisers' sim engine + practice runner | Run locally on macOS and on Modal; drive a policy end to end |
| Dataset `w3joe/reality-check-dataset@v3.0` | Loads on Modal: 90 episodes, 22,410 frames, 7-d state/action, 3 cameras at 360×640 |
| Training (`training/modal_train.py`) | Smoke, stage 1 and stage 2 trained and saved; checkpoint labels auto-fixed |
| Hugging Face upload access | The Modal token can write to the team org `digital-twins-rc` (`check_hf`) |
| Our policy (`policy/rc_smolvla.py`) in their sim, offline | Loads in 4–6 s; **~170 ms per call** for 10 actions; 200 steps used 3.4 s of the `/act` budget (judging allows 60 s per attempt) |

## Training runs (SmolVLA, LeRobot 0.7.0)
| Run | What | Status |
|---|---|---|
| `stage2` | +3,000 steps continuing from stage1's last checkpoint, H100, ~20 min | Done 13:44. Checkpoints 1000 / 2000 / 3000. **Sim test running** (results ~13:55) |
| `stage1` | 1,500 steps from `lerobot/smolvla_base`, H100, ~10 min (0.4 s/step) | Done. Checkpoints 500 / 1000 / 1500. Sim test: **0.00 on 8/8** (below) |
| `smoke` | 20 steps, A10 | Done; used to test the wiring |

Checkpoints live on Emilija's Modal volume `reality-check` under `train/<run>/checkpoints/<step>/pretrained_model`.
They're **not in git**: weights go to Hugging Face, and GitHub caps files at 20 MB. The submittable copy will be uploaded to
`digital-twins-rc/smolvla` (public, as the rules require) by `training/modal_eval.py::upload`, which runs the
organisers' selftest first and uploads only on ALL PASS.

## Stage 1 in the sim (both public tasks × seeds 0–3, full 60 s attempts)
- **Score:** 0.00 on all 8 attempts, with no partial credit (no part moved toward its seat).
- **Timing is fine:** `/act` p50 194 ms, p95 207 ms; ~24 s of the budget per attempt (judging allows 60 s).
- **What the arm does** (videos): in `bolt_to_tray` it moves with purpose toward the fixture and descends next to it, but
  **ignores where the bolt actually is**. Twice it pushed into the fixture hard enough to flag the real arm's 150 N force limit
  (187 N, 193 N; flagged, not scored). In `bolt_and_nut_to_fixture` it barely moves.
- **Reading:** it learned an average motion from the real footage but can't use the **sim** images to find parts.
  That's the real-vs-sim gap, so sim-rendered demos (Devin) are the fix; more real-data training (stage 2) alone probably won't be.
- Videos are on the Modal volume under `evals/stage1-eval/videos/` (left | right | wrist).

## The plan
1. ~~Stage 1 sim test~~: done, 0 points (above).
2. **Stage 2**: trained; same sim test running now. **Submit the first time a stage scores points or clearly reaches for the right part**,
   not before. (Open question: one early submission as a pipeline test, since only a real run proves our code loads in their `rc-policy-v13` image.) One submission per hour; failed runs still use the hour.
3. **Stage 3+**: continue from the best checkpoint on **real data + Devin's sim demos**. Then repeat each hour: train → test → submit if better.
4. Later, if time allows: π0.5 (bigger, better at generalising; needs a licence check), and goal images as an extra input.

**Why the real data stays in:** the real-arm final (top 3) runs **only the public tasks** on the real arm, and the organisers' data is
exactly those tasks on that arm. Hidden tasks (75% of the sim score) decide whether we reach the final; public tasks decide the final.

## What Devin is doing
Building a **scripted demo generator inside the organisers' simulator**:
- It reads the true part positions, plans the arm's moves, keeps only the episodes the sim grades as successes, and records
  what the policy would see.
- It writes a LeRobot dataset in **exactly the same format as the organisers' dataset**, so training mixes them with no changes.
- Order of work: `bolt_to_tray` first (bolt + washer), then `bolt_and_nut_to_fixture`, then more variety (rooms, seeds, paraphrased instructions).
- First deliverable: 20+ successful episodes. **Status 13:50: still working**, nothing uploaded yet.
- **Where it lands:**
  - the dataset → Hugging Face `digital-twins-rc/rc-sim-demos`
  - the code → private repo `emilija-tashevska/rc-sim-demos` (Devin can't push here; we'll merge it in)
- The full brief is in `docs/04-work-packages.md` (packages B and C).

## Hugging Face
Team org: **[digital-twins-rc](https://huggingface.co/digital-twins-rc)**. Ask Emilija for an invite (write role if you upload).
- Models we submit: `digital-twins-rc/smolvla` (must be **public** and ungated; keep every submitted revision until results are final).
- Devin's sim dataset: `digital-twins-rc/rc-sim-demos` (private is fine).
- Check the Modal token can upload: `modal run training/modal_eval.py::check_hf`

## How to help / pick up
- **Teammates' agents:** start with `docs/00-START-HERE.md`. The whole briefing is written for coding agents.
- **Open, unowned:**
  - watching the eval videos and grouping the failures (missed grasp, wrong part, never finishes)
  - a π0.5 licence check (`lerobot/pi05_base`, Gemma terms)
  - a second pair of eyes on `policy/rc_smolvla.py`
- **Submitting:** this repo is now **public**. Ref = `main`. Model = `digital-twins-rc/smolvla` at the revision `upload` prints.
- **Don't:** commit weights or tokens; submit without a selftest ALL PASS on the exact Hugging Face revision.
