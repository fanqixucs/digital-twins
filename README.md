# digital-twins

Our team's entry for **Reality Check** (AI Engine robotics hackathon, London, 28–29 Nov 2026): a policy that drives a
UR12e + Robotiq 2F-140 arm in the organisers' MuJoCo sim from 3 cameras + an instruction, then the real arm if we make
the top 3. **Submissions close Sun 29 Nov 12:30.**

**Where we are, the plan and who's doing what: [`STATUS.md`](STATUS.md).**

Start with [`docs/`](docs/): the rules and scoring, the policy API, the model/data plan and the lessons so far.
The official contestant pack (rules, sim engine, practice tool) is https://github.com/lucasucal/reality-check-contestants.
The organisers' zip of it may be newer.

## What's here
| Path | What it is |
|---|---|
| `manifest.json` | The entry point the judging image loads: `policy.rc_smolvla:RCSmolVLA` |
| `policy/rc_smolvla.py` | Our policy: SmolVLA fine-tuned on the organisers' dataset. It predicts absolute joint angles, converts them into joint deltas (≤ 0.05 rad), and returns 10-action chunks |
| `policy/example.py` | The organisers' tiny example policy, kept for reference |
| `rc_sdk/` | The organisers' SDK. It serves `/healthz`, `/readyz`, `/act` around the class (judging uses the image's own copy) |
| `scripts/selftest.py` | The organisers' contract check: `python3 scripts/selftest.py --weights DIR` must print `ALL PASS` |
| `training/modal_train.py` | Fine-tunes `lerobot/smolvla_base` on `w3joe/reality-check-dataset` (90 real-arm episodes) on Modal, with LeRobot 0.7.0 = the judging image's version |
| `docs/` | The team briefing (also written to be handed to coding agents such as Devin) |

## Status (Sat 28 Nov, ~13:00; see STATUS.md for the latest)
- The official sim engine and practice runner work locally (macOS native, `MUJOCO_GL=cgl`).
- The dataset loads on Modal, and a 20-step smoke training run saves checkpoints.
  The checkpoint-label fix is applied automatically, because fine-tuning from `smolvla_base` saves the base model's
  6-number state / 256×256 labels.
- **Not done yet:**
  - the full training run (6k steps, A10, ~1.5 h)
  - testing `rc_smolvla.py` on a real checkpoint
  - the Hugging Face model repo (it needs `policy/` + `smolvlm2/` subfolders; see the docstring)

## Train
```sh
pip install modal && modal setup                          # once
modal secret create huggingface HF_TOKEN=...              # once; a read token is enough for training
cd training
modal run modal_train.py::inspect_data                    # no GPU: prints the dataset's features
modal run modal_train.py::train --tag smoke --steps 20 --save-freq 20
modal run --detach modal_train.py::train --tag rc-smolvla-v1 --steps 6000
```

## Submitting
The judged repo must be **public**, Python only, with `manifest.json` at the root (see `docs/02-policy-contract.md`).
This repo is private, so either make it public at submit time, or push the submitted commit to a fresh public repo:
`git push <public-remote> HEAD:main`. The weights go in a **public, ungated** Hugging Face model repo, never in git.
