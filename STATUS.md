# Status (Sat 28 Nov, 22:05)

## Where we are
- **Best leaderboard score: 26.82** (run #142). Run #158 (`90ad82b`, hole v3 + pocket v2 + planner v2): **26.79**. Hidden scores were identical in both (0 / 3.69 / 0 / ~55), so those hidden tasks are not the hole/pocket cases we improved.
- **On `main` now (22:05):**
  - Devin's washer skills (S3), speed-up (S4) and "never give up" retries (S2)
  - swapped-size nuts, plus pocket retry variants
  - a planner crash guard (an "all parts but X" instruction used to crash the episode) and "all/every … but X" negation
  - Suite (eval profile, stops enforced): 3939 → 4103 on the common tasks; new washer tasks h16-h18 0 → 4/12; 0 stops.
- **Main track:** camera-based scripted policy (`policy/scripted/`): cameras → planner → per-seat skills (tray, holes, hex pockets, washers). `manifest.json` → `policy.scripted.policy:ScriptedTray`.
- **The gap:** hidden 1 and 3 score 0 in every run. Next: rule-planner wording fixes (from the Qwen agent's 162-scene test), Qwen3-VL-8B as a backup planner (124/162 vs 112/162), "copy the goal picture" skill.

## Plan: tonight → Sun morning (submissions close Sun 12:30)
**Tonight**
- ~22:45: submit the combined version (washer skills, speed-up, "never give up" retries, swapped-size nuts) if its full test beats `main`.
- ~23:45 (optional): one more submission only if something clearly better lands.

**Overnight: cloud (runs with laptops closed)**
- Modal: detector training (YOLO on ~20k sim images, L40S, 30 epochs), with an accuracy report vs our current detection.
- Devin (via `emilija-tashevska/rc-sim-demos`, base `dt/main`):
  - S2: retry loop using `goal["attempt"]`.
  - S3: washers (bolt-through-washer, washer onto a standing bolt).
  - S4: speed-up for the hole and pocket skills.
  - S5: twin checker wired into the hole skill (simulate 2-3 approaches, run the one that works).
  - Each posts a results table in its PR by morning.

**Overnight: Emilija's laptop (only while it stays open)**
- Hole skill: swapped sizes (a smaller bolt into a larger bore) + attempt variations.
- Pocket skill: attempt variations.
- Qwen3-VL-8B planner: comparison vs our rule-based planner on ~150 scenes (accuracy, latency, cost).

**Sunday morning**
- ~08:00: merge everything that passed overnight, full test with protective stops enforced, submit at the first slot.
- 08:00 decision: if Qwen clearly beats our planner, upload it (~17 GB) to our public HF model repo.
- Every hour: merge the best tested version → submit (the leaderboard keeps our best score).
- 11:00: last risky change. ~12:00: final submission of the version with the best real hidden scores.

**Who owns what**
| Who | Owns |
|---|---|
| Emilija + Claude | merging, testing every candidate (full suite, stops enforced), reading every judged run, STATUS.md, the commit for each slot; hole/pocket skills and Qwen planner (Claude agents) |
| Devin | retry loop (S2), washers (S3), speed (S4), twin checker (S5) |
| Codex | detector code (training on Modal) |
| Mani | his digital twin (coordinate with Devin S5); review morning runs |
| Emilija | submissions; decisions on the Qwen upload and anything costing more than ~$5 |

**How we judge "better":** real leaderboard scores per hidden task. Hidden 1 and 3 have scored 0 in every run, so they're the target (washer skills, swapped sizes, Qwen). Our test suite is for catching regressions only.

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
