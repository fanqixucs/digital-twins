# Status (Sat 28 Nov, 18:50)

## Where we are
- **Best leaderboard score: 13.00** (run #124, scripted policy).
  - `bolt_to_tray` **101.24**: 4 of 4 successes at 100% precision.
  - `bolt_and_nut_to_fixture` 0.
  - Hidden tasks 0 / 1.86 / 0 / 0.
- **Main track: the camera-based scripted policy** (`policy/scripted/`). No AI model inside: cameras → geometry → planned arm motion.
- **Everything is on `main`.** `main` = branch `emilija/scripted` + Mani's run-124 fixes (PR #5). `manifest.json` points at `policy.scripted.policy:ScriptedTray`.
- **Why 13 and not more:** hidden tasks are 75% of the score, and most of them need **holes and hex pockets**, not the tray. That's the gap we're closing now.

## Local tests on hidden-style tray tasks (we wrote 4 tasks like the hidden ones; 4 seeds each)
| Task | Result |
|---|---|
| nut → tray | **4/4** (~100 pts) |
| bolt + washer → tray | **4/4** (~90 pts) |
| larger bolt → tray (smaller one is a decoy) | 2/4 |
| smaller bolt → tray (larger one is a decoy) | **0/4**, being fixed now |

## In progress right now (in parallel)
| Stream | What | Branch |
|---|---|---|
| Bolt → hole skill | pick a lying bolt, stand it head-up, lower it into the right bore | `emilija/skill-hole` |
| Nut → pocket skill | close-up look at the nut, line up its flats with the hex pocket, drop it in | `emilija/skill-pocket` |
| Goal planner | instruction + goal images → which part goes to which seat; never touch decoys | `emilija/skill-planner` |
| Tray fixes | smaller/larger bolt choice among decoys | `emilija/scripted` |
| Devin | digital twin of the fixture task (`twin/`), used now as the fallback for holes/pockets | `rc-sim-demos` `devin/twin` |
| Organisers' policy | asked the organisers whether we may build on their Apache-2.0 policy (`w3joe/rc-qwen-visionik-policy`); a copy is being prepared for a fast switch if they say yes | not in repo yet |

Each skill gets merged into `main` once it passes locally **and** `bolt_to_tray` still scores 4/4.

## How the scripted policy works
1. **Fixture:** found with the wrist camera at the start pose (median error 3.6 mm / 0.6°).
2. **Parts:** survey pose, detect parts from above (size, holes, bolt head direction, nut flats).
3. **Pick:** the part the instruction names; top-down grasp; check the grip from the gripper reading; retry up to 3×.
4. **Place:** tray works. Holes and pockets are coming (the streams above).

All motion stays under the protective-stop limits (flange speed capped at 0.36–0.45 m/s, safety box, J1/J3 ranges).

## Submissions
| Run | What | Score |
|---|---|---|
| #40 | SmolVLA stage 2 (pipeline test) | 0.00 |
| #103 | SmolVLA clean1 | 6.88 |
| **#124** | **scripted policy** (repo `fec938e`, model `digital-twins-rc/scripted` @ `6ca52ec`) | **13.00** |

1 submission per hour; failed runs count; submissions close **Sun 12:30**.

## SmolVLA (fallback track)
Best 6.88. Trained on real + sim demos on Modal. It reaches and sometimes grasps, but hits protective stops and can't do the fixture. Kept as a fallback; no more training planned unless the scripted track stalls. Details are in the git history of this file, `training/`, and `policy/rc_smolvla.py`.

## Where things are
- **Scripted policy:** `policy/scripted/` (`policy.py` = the phases, `perception.py`, `geom.py` + `ik.py` = exact arm maths, `motion.py`, `geometry.json`)
- **Safety limits:** `policy/safety.py`
- **Digital twin (Devin):** `twin/`
- **Calibration / test tools:** `training/scripted_tools/`
- **Rules, scoring, API:** [`docs/`](docs/), starting with `docs/00-START-HERE.md`
- **HF org:** [digital-twins-rc](https://huggingface.co/digital-twins-rc)
