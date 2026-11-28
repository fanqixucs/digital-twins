# Status (Sat 28 Nov, 21:00)

## Where we are
- **Best leaderboard score: 13.00** (run #124, scripted policy).
  - `bolt_to_tray` **101.24**: 4 of 4 successes at 100% precision.
  - `bolt_and_nut_to_fixture` 0.
  - Hidden tasks 0 / 1.86 / 0 / 0.
- **Main track: the camera-based scripted policy** (`policy/scripted/`). No AI model inside: cameras → geometry → planned arm motion.
- **Everything is on `main`.** `main` = branch `emilija/scripted` + Mani's run-124 fixes (PR #5). `manifest.json` points at `policy.scripted.policy:ScriptedTray`.
- **Why 13 and not more:** hidden tasks are 75% of the score, and most of them need **holes and hex pockets**, not the tray. That's the gap we're closing now.

## 21:00: hole v3 + pocket v2 + planner v2 on `main`
Leaderboard run #142 (previous main): **26.82** (tray 101, fixture 25, hidden 0 / 3.7 / 0 / 55).
Hidden-style suite, eval profile, seeds 0-3, protective stops enforced: total **2807 → 3939 points**, 0 stops.
Bores 5/16 → 15/16, pockets 13/16 → 16/16, washers-to-tray 0/4 → 2/4, smaller bolt 3/4 → 4/4; tray unchanged.
Next: washer skills (Devin S3), swapped sizes (smaller part into a bigger seat), Qwen planner test, "never give up" retries.

## Now on `main` (Sat 19:55): planner + hole skill + pocket skill
Local judged-settings tests, 4 seeds each (`main` before this → now):
| Task | Before | Now |
|---|---|---|
| bolt → tray (public) | 3/4 | 3/4 (seed 0 = leaning bolt, known) |
| bolt + nut → fixture (public) | ~1 pt | **24 pts** (1 full success, partials) |
| nut → hex pocket, M24 / M30 / M36 | 0 | **12/12** (94–97 pts avg) |
| bolt → bore, M16 / M24 / M30, + decoy case | 0 | **12/16** (61–83 pts avg) |
| smaller / larger bolt → tray | 0/4, 2/4 | 3/4, 3/4 |
| nut → tray, bolt + washer → tray | 4/4, 4/4 | 4/4, 3/4 |

- `policy/scripted/planner.py`: instruction + goal images → goals (seat per part; parts that don't move in the goal images are decoys and are never touched).
- `skill_hole.py` (bolt head-up into its bore; checks bolt size from the grip, never inserts a decoy) and `skill_pocket.py` (close-up hex fit, flats aligned within 1°), registered per seat in `ScriptedTray.SEAT_SKILLS`.
- Bolt sizes are measured close up before "smaller/larger" choices.
- Hidden-style test suite + runner (Devin S1): `eval/hidden_suite/`, `training/scripts/scripted_eval.py` (local or Modal).
- Devin's sessions (S2 fallback, S3 standing bolts, S4 speed, S5 twin fallback) work in `emilija-tashevska/rc-sim-demos` against `dt/main` (= this `main`); Emilija merges them here after testing.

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
