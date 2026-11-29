# VLM goal planner (Qwen3-VL-8B-Instruct): results

`policy/scripted/vlm_planner.py` is a fallback and arbiter for the rule planner (`planner.plan_goals`, v2 as of
90ad82b). It works as a set-of-marks prompt:

- The step-0 wrist view, cropped to the table and enlarged x2, has every survey detection tagged P1..Pn and every
  seat tagged T/B16/B24/B30/H24/H30/H36 (projected from the fixture fit).
- The goal wrist view carries the same tags.
- It also sends the tagged survey view, the left/right views (now and goal), each part's measured footprint, and
  the instruction.

Qwen answers strict JSON. `parse_reply` validates it (known tags, legal part/seat kinds, one goal per seat, and a
washer before the bolt that goes through it). `refine` keeps Qwen's parts and seat type but takes the exact hole or
pocket from the goal-image evidence, or else from the measured size. Qwen-8B picks the right parts but says "M24"
for most of them.

## v3 (current): prompt styles, measured on 234 scenes (integrate10 06be2f9 rule planner)

The scene set now has 234 scenes. It adds the hunt types u02, u06, u07, u12, u14 and u28 (in `packs/`, from the
hidden-2 hunt) and h20/h21. It drops the old h16/h17 swap scenes, which are the same tasks as h20/h21. All runs
use the 8B model on an L40S with greedy decoding. Style flags go in `RC_VLM_STYLE` or `eval_planner.py --style`.

| prompt style | Qwen alone | Qwen + seat refine | refine, fallback (hidden /126) |
|---|---|---|---|
| p0 original | 113 | 160 | 224 (118) |
| p1 pose | 112 | 159 | 224 |
| p2 pose + changes-first | 106 | 139 | 223 |
| p3 pose + diff boxes | 124 | 161 | 224 |
| p4 pose + measured guess | 146 | 179 | 224 |
| p5 pose, no side views | 110 | 145 | 222 |
| p6 pose, no survey image | 112 | 157 | 223 |
| **p7 pose + guess + diff (shipped)** | **149** | **183** | **224 (118), 0 regressions** |

The rule planner on integrate10 scores 224/234 by itself, with 118/126 on the hidden suite. Qwen in fallback mode is
now lossless, with 0 regressions and 0 gains. Of the 10 misses, 7 come from perception: a goal part that was never
detected (h01 s3, h17 s1/s3, h18 s1/s3/s5, x11 s5). The other 3 are h07 s3, h17 s5 and x10 s2, and Qwen also gets
them wrong.

What each style flag does and what it changed:

- **pose:** each goal can carry "pose": "standing" with target T. Such a goal becomes goal["pose"]="standing", so the
  policy's run_tray_standing fires. On standing-in-tray scenes, Qwen goes from 4/24 to 17/24 (20/24 with guess).
- **guess:** the prompt lists our measured kind, size and pose for each part, e.g. "likely an M30 bolt, lying
  (128 x 41 mm)". This is the largest gain, +34 for Qwen alone.
- **diff:** red boxes are drawn on the goal views around the regions where GoalEvidence sees a change. This gives
  +12 on its own and +3 on top of guess.
- **changes:** Qwen writes a reasoning list before the goals. This was worse and slower, so it is not used.
- **noside / nosurvey:** dropping the side views or the survey image lost accuracy, so both stay in.
- **Decoding:** greedy. max_new_tokens is 220, or 400 when the changes list is on. p7 latency is a median of
  2.4 s and a p90 of 3.6 s. The rare ~11 s replies were long pretty-printed JSON at the old 400-token cap.

The two arbitration fixes in `contradicts()` that keep fallback lossless:

- When the rule plan has a standing goal, a newly filled seat does not count as a contradiction. A bolt standing in
  the tray hides the seats next to it in the views.
- The "tray unchanged" test now samples 5 points along the 22 cm tray. The old single disc at the tray centre read
  0.02 when parts sat near the tray's ends.

Replies and table: `results/v3_replies_p7.json`, `results/v3_table_p7.md`.

## v2: vetoes + 198 scenes + 32B comparison

The scene set now has 198 scenes. The new ones are 6 seeds each of h16_washer_over_bore, h16_swap_bolt,
h17_bolt_through_washer, h17_swap_bolt_ev, h18_washer_on_standing_bolt and eval/swap_pack h_swap_nut. They are in
the shared copy at runs/vlm-scenes-v1.

`choose()` now works in this order:

1. `sanitize()`. A part that the detector is sure is another kind, or that the rule plan moves as another kind,
   keeps the rule plan's goal. This fixes h07 s1, where Qwen called the bolt a nut. No goal is kept for a kind
   that the instruction negates (`planner.negated_kinds`).
2. `refine()`. The exact seat is taken from the goal image, and the measured-size seat comes first when it fills.
3. If the Qwen plan equals the rule plan, the rule plan is kept, so planner v2's own re-planning and retries stay
   in charge.

| model, mode | all (198) | hidden (126) | extra (72) | hidden regressions | latency median / p90 / max | load |
|---|---|---|---|---|---|---|
| rule planner (main 12fd4c5) | 138 | 105 | 33 | - | - | - |
| **8B, fallback+refine (shipped default)** | **152** | **109** | 43 | **0** (+14 gains) | 2.2 / 3.6 / 4.9 s (L40S) | 12 s |
| 8B, empty+refine | 141 | 106 | 35 | 0 (+3) | | |
| 8B, superset+refine | 155 | 105 | 50 | 5 | | |
| 32B, fallback+refine | 146 | 106 | 40 | 1 (h06 s1) (+9) | 4.4 / 7.0 / 11.9 s (A100-80GB) | 47 s |
| 32B, empty+refine | 140 | 105 | 35 | 0 (+2) | | |

With this prompt, Qwen3-VL-32B is no better than the 8B. It is worse on washer onto a standing bolt (1/12 vs 7/12),
it is 2x slower (max 11.9 s, above the ~10 s target), and its weights are 4x larger (about 66 GB). Keep the 8B. The
full tables are in `results/v2_table_8b.md` and `results/v2_table_32b.md`, and the replies are in
`results/v2_replies_*.json`.

To evaluate another size:

    QWEN_MODEL=Qwen/Qwen3-VL-32B-Instruct QWEN_GPU=A100-80GB uvx modal run --detach training/vlm/modal_qwen.py::remote --run-name v2

Modal cost for the whole VLM work to date: $2.32 (rc-vlm-planner-eval $1.86, rc-vlm-smoke $0.46).

## v1 accuracy (162 scenes, before the vetoes; exact goals: the right true parts to the right seats, in order for ordered tasks)

There are 162 labelled step-0 scenes: 27 task packs with 6 seeds each (0-5) on the eval profile. They cover the
15 `eval/hidden_suite` packs plus 12 new hidden-style packs in `training/vlm/packs` (x01-x12): washer over a bore,
bolt through a washer, washer onto a standing bolt, swapped sizes, negations, odd wordings and two-seat plans.
A part's identity comes from the detection's nearest true part (within 8 cm). Every true goal part was detected in
160 of the 162 scenes.

| task type | n | rule (v2) | Qwen | Qwen if rule empty | Qwen+refine | **refine, if rule empty** | refine, fallback | refine, superset |
|---|---|---|---|---|---|---|---|---|
| 1 part->tray (h13,h14) | 12 | 12 | 9 | 12 | 9 | 12 | 12 | 12 |
| 2 parts->tray (h09,h15) | 12 | 10 | 6 | 10 | 6 | 10 | 10 | 10 |
| bolt->own bore (h01-03) | 18 | 15 | 8 | 15 | 12 | 15 | 15 | 12 |
| nut->own pocket (h04-06) | 18 | 17 | 10 | 17 | 18 | 18 | 18 | 18 |
| ordered bolt+nut (h07,h08) | 12 | 9 | 0 | 9 | 7 | 9 | 9 | 9 |
| size selector (h10-12) | 18 | 17 | 10 | 17 | 11 | 17 | 17 | 16 |
| 2 seats (x10-12) | 18 | 4 | 3 | 4 | 10 | 4 | 5 | 8 |
| bolt through washer (x02) | 6 | 0 | 5 | 0 | 5 | 0 | 1 | 5 |
| negation (x05,x08) | 12 | 6 | 4 | 6 | 4 | 6 | 6 | 6 |
| odd wording (x06) | 6 | 2 | 1 | 2 | 4 | 2 | 4 | 4 |
| swapped size (x03,x04) | 12 | 11 | 6 | 11 | 9 | 12 | 12 | 12 |
| washer on standing bolt (x07) | 6 | 0 | 5 | 0 | 5 | 0 | 5 | 5 |
| washer over bore (x01,x09) | 12 | 9 | 8 | 10 | 8 | 10 | 10 | 10 |
| **ALL** | 162 | 112 | 75 | 113 | 108 | **115** | 124 | 127 |
| hidden suite (h*) | 90 | 80 | 43 | 80 | 63 | **81** | 81 | 77 |
| extra packs (x*) | 72 | 32 | 32 | 33 | 45 | 34 | 43 | 50 |

What the arbitration modes do (`vlm_planner.choose`, set with `RC_VLM_MODE`; `RC_VLM_REFINE=1` is the default):

- **empty** (the default): Qwen's plan is used only when the rule plan is empty. With refine it has 0 regressions
  against the rule planner and gains 3.
- **fallback**: Qwen's plan is also used when the rule plan contradicts the goal image. That covers a hole or pocket
  that fills but is not planned, a planned seat that stays empty, and a planned tray goal while the tray stays
  unchanged. With refine it gains 13 and has 1 hidden regression (h07_bolt_then_nut s1).
- **superset**: fallback, plus Qwen's plan whenever it contains every rule goal and more. It has 6 hidden
  regressions, so it is not recommended.

Qwen alone is much worse than the rule planner on the standard tasks. It is the only one that gets the stacking
goals (bolt through washer, washer onto a standing bolt), and the rule planner scores 0/6 on both.

Rule-planner gaps found by the extra packs, with rule / Qwen+refine out of 6 seeds:

- x02 bolt through washer: 0 / 5.
- x07 washer onto a standing bolt: 0 / 5.
- x08 "everything except the bolt": 1 / 0. "Clear all parts but the bolt" raises KeyError('any') at
  planner.py:588.
- x10 "each nut into its pocket": 2 / 4. The pockets get swapped, or only one nut is planned.
- x11 explicit seats for two bolts: 0 / 4.
- x12 nut to tray + bolt to bore: 2 / 2. The tray goal is dropped.
- x06 odd wording ("Return the nut to its home on the cyan block"): 2 / 4.

## Runtime

- On a Modal L40S: Qwen takes a median of 2.3 s per call (p90 3.5 s, max 4.8 s) over 162 calls, with about 7
  images and 2.5k prompt tokens. 4 of the 162 replies were unusable and fell back to the rule plan. Load is 12 s
  from a Volume, plus a 1.5 s warm-up. The 96 GB judging GPU should be at least as fast.
- In the policy, Qwen is called once per episode, at the first survey, and only when `RC_VLM_MODE` asks for it.
  Later surveys re-attach the remaining VLM goals to fresh detections (`rematch`).
- Weights: `$RC_WEIGHTS_DIR/qwen3-vl-8b-instruct/` (default `/weights/qwen3-vl-8b-instruct/`). That is the
  unmodified HF snapshot of `Qwen/Qwen3-VL-8B-Instruct` at revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
  (Apache-2.0, about 17.5 GB): 4 safetensors shards plus config, tokenizer, processor and chat-template files.
  `training/vlm/scripts/stage_weights.py --out <hf-upload-root>` stages it. `RC_VLM_WEIGHTS` overrides the folder.
- Disabled cleanly when there is no `config.json` there, no torch/transformers, or no CUDA (as on a Mac), or when
  `RC_VLM=0` is set. The policy then behaves exactly as without the hook.
- GPU smoke test of the whole policy: see "Smoke test" below.

## Smoke test (training/vlm/modal_smoke.py, L40S, RC_WEIGHTS_DIR=/weights, HF_HUB_OFFLINE=1, contestant engine)

Timing: cold Qwen load() took 17.9 s, including the warm-up. Each Qwen call took 1.9-3.3 s. The worst cumulative
/act time per episode was 9.5 s, against 5.7 s with the hook off; the budget is 90 s. There were no errors.

| episode | hook off | fallback+refine | note |
|---|---|---|---|
| h05_nut_m30_to_pocket s5 | 0 | 83 (success) | rule plan empty, Qwen rescued it |
| h07_bolt_then_nut s1 | 9.3 | 0 | the known fallback regression (Qwen called the bolt a nut) |
| x04_small_nut_big_pocket s5 | 0 | 0 | VLM plan right (nut -> hex_m36), the pocket skill did not finish |
| x01_washer_over_bore s5 | 0 | 0 | VLM plan right (washer -> bore_m30), no washer-over-bore skill |
| x07_washer_on_standing_bolt s0 | 0 | 0 | VLM plan right (washer -> on bolt), no skill, so it holds |
| bolt_to_tray s0 (public) | 0 | 0 | fails with the hook off too on this engine, so not caused by the hook |

Fallback paths were unit-checked through `ScriptedTray._vlm_goals`:

- No runner: the rule plan is used unchanged.
- generate() raising (simulated CUDA OOM): the rule plan.
- An unparseable reply: the rule plan.
- A broken hook context: the hook's try/except returns the rule goals.

Modal cost for all of the above (download, 162+54 Qwen calls, 2 smoke runs): about $0.70 per `modal billing
report`.

## Reproduce / use from another worktree

You need a python with mujoco 4.0.1, opencv, pillow and scipy (the engine venv has no opencv):

    uv venv /tmp/rcv --python 3.11 && uv pip install --python /tmp/rcv/bin/python mujoco==4.0.1 numpy pillow scipy opencv-contrib-python-headless

Score the current checkout's rule planner (plus the committed v1 Qwen replies) on the shared scene set. This is the
one command:

    /tmp/rcv/bin/python training/vlm/eval_planner.py score \
        --scenes "/Users/emilijatashevska/Documents/Reality Check/runs/vlm-scenes-v1" \
        --run /tmp/vlm-score --replies training/vlm/results/v3_replies_p7.json --style pose,guess,diff

The table and per-scene `scores.json` go to `--run`. The per-scene rule plan is in `rule_plan`, the truth in
`truth`, and the Qwen reply in `reply`.

Recapture the scenes (about 4 min on 9 workers). The scenes are not committed because the code repo is limited to
2,000 files:

    MUJOCO_GL=cgl /tmp/rcv/bin/python training/vlm/capture_scenes.py --out training/vlm/scenes --seeds 0-5

Re-run Qwen on a new prompt or scene set. The run is detached, survives the client dying, and keeps its results
in the Volume:

    /tmp/rcv/bin/python training/vlm/eval_planner.py prepare --scenes <scenes> --run training/vlm/runs/<run>
    uvx modal volume put rc-vlm-weights training/vlm/runs/<run>/requests runs/<run>/requests
    uvx modal run --detach training/vlm/scripts/modal_qwen.py::remote --run-name <run>
    uvx modal volume get rc-vlm-weights runs/<run>/replies.json training/vlm/runs/<run>/replies.json

## Files

- `policy/scripted/vlm_planner.py`: requests, parsing, refine, arbitration, and the model runner.
- `policy/scripted/policy.py`: the hook, marked "VLM hook", in load(), the start phase, the survey and `_vlm_goals`.
- `training/vlm/make_packs.py` and `packs/`: the extra packs.
- `capture_scenes.py`, `common.py`, `eval_planner.py`: capture and scoring.
- `modal_qwen.py`: weights download into the Volume, and batch inference.
- `modal_smoke.py`: GPU smoke test of the whole policy.
- `stage_weights.py`: stages the weights for /weights.
- `results/v1_replies.json` and `results/v1_table.md`: the committed v1 replies and table.
