# Devin briefing: Reality Check robotics hackathon

Read these files in order. They're written for you (Devin) as the team's coding agent.

| File | What's in it |
|---|---|
| `00-START-HERE.md` | The goal, ground rules, and a prompt to start from |
| `01-event-and-scoring.md` | The competition, the tasks, how runs are scored, the timeline |
| `02-policy-contract.md` | Exactly what the submitted policy receives, must return, and may use |
| `03-model-and-data-strategy.md` | Which model we're training and where the training data comes from |
| `04-work-packages.md` | The jobs we want you to do, each with "done when" criteria |
| `05-lessons-and-gotchas.md` | Mistakes we already made in practice, so you don't repeat them |

## The goal in one paragraph
We're entering a 1.5-day hackathon (Sat 28 – Sun 29 Nov 2026, London; **submissions close Sun 29 Nov 12:30
London time**). We must train a policy that drives a simulated **UR12e arm + Robotiq 2F-140 gripper** in
**MuJoCo 4.0.1** to pick fasteners (bolts, nuts, washers) and place or seat them in a tray, holes and hex
pockets. It runs from 3 cameras, a goal image and a plain-language instruction. 2 tasks are public and 4 are
hidden (**75% of the score**), so the policy must generalise. The top 3 teams then run on the real arm.

## The source of truth
**The official contestant pack.** It comes in two versions:
- **`reality-check-contestant-pack.zip`** (attached by Emilija; downloaded Sat 28 Nov 12:34, `PUBLISHED_FROM` f864e36).
  **This is the newest; use it.**
- **https://github.com/lucasucal/reality-check-contestants** (public). At 12:30 it was still one version behind
  (commit 8eda78f, `PUBLISHED_FROM` d2d6c87). The zip adds the demo dataset info, a **new home pose** and a
  rotated gripper mount. Check the repo now and then for updates, and use whichever is newer.

Whenever these notes and the pack disagree, **the pack wins**. The key files:
- `contestants/RULES.md`, `SUBMIT.md`, `PRACTICE.md`, `KNOWN-ISSUES.md`
- `docs/api.md`: the HTTP contract
- `starter/`: the template policy repo, `rc_sdk`, `scripts/selftest.py`, and the SmolVLA example
- `engine/`: the actual judging simulator (MuJoCo). `engine/rc_engine/score.py` and `tasks/tabletop.py` hold the grading code
- `runner/`: the `practice` tool, which runs a policy against the public tasks the way judging does
- `runtime/locks/requirements.amd64.txt`: every package available at judging time (nothing else can be installed)

## Ground rules
1. **Never commit or print secrets.** Hugging Face and Modal tokens live in env vars or Modal secrets. No `.env` files in git.
2. **Ask before spending GPU money.** Before launching any Modal job expected to cost more than about **$1**, state the
   GPU type, the expected hours and the cost, and wait for a yes. (Reference prices: A10 ≈ $1.10/h, H100 ≈ $3.95/h.)
   Short smoke tests (a few minutes on an A10) are fine.
3. **Don't submit to the leaderboard.** Submissions happen on the event site (aiengine.exchange) and only a human
   team member does them. There's **1 per team per hour, and failed runs still use the hour**. Your job is to hand over
   something that already passed `selftest.py` and the `practice` tool.
4. **Weights never go in GitHub** (20 MB per-file cap). They go in a **public, ungated** Hugging Face model repo.
   Ask a human for the team's Hugging Face account/org name.
5. **Public GitHub repos expose every commit.** Keep the submission repo clean, Python only, no binaries.
6. **Use the official engine for all sim data.** The folder `sim/` in our notes is our own home-made practice bench.
   It's useful for learning but is **not** the official cell. Its cameras, positions and parts are approximations.
   Also, per `KNOWN-ISSUES.md` KSI-023, sim data recorded before 28 Nov comes from an old cell and must be re-recorded.
7. **Work in small, verified steps** and report numbers (success counts out of N, seeds used, `/act` timing) rather than "it works".

## A prompt to start Devin with
> Read every file in this folder. Then unzip the attached reality-check-contestant-pack.zip (the newest official pack;
> https://github.com/lucasucal/reality-check-contestants is the public copy, which may lag behind) and read
> `contestants/*.md` and `docs/api.md`. Start with work package A in `04-work-packages.md`. Follow the ground rules in
> `00-START-HERE.md`, especially: ask before any Modal job over $1, never commit secrets or weights, and don't
> submit to the leaderboard. When package A is done, report the selftest and practice output, then continue with B.
