# Devin prompts

Part 1 is what Emilija has asked her Devin, in order (latest last). Part 2 gives ready-to-paste starters for your own Devin.
Check [`STATUS.md`](../STATUS.md) first so two Devins don't build the same thing.

**What every Devin needs:**
- **Access:** this repo is **public**, so any Devin can clone `https://github.com/neomatrix369/digital-twins` without a token.
  Pushing to it is another matter: it's a personal account (neomatrix369), so a Devin can only push if the owner
  installs the Devin GitHub app. Otherwise push to your own repo, or send a `git format-patch`, and we merge.
- **Hugging Face:** a token that can write to the team org [digital-twins-rc](https://huggingface.co/digital-twins-rc).
  Put it in Devin's secrets, never in a prompt or a commit.
- **The organisers' newest pack:** `reality-check-contestant-pack.zip` (`PUBLISHED_FROM` f864e36). Ask Emilija for it.
  The GitHub copy (`lucasucal/reality-check-contestants`, commit 8eda78f) is **older**: it lacks the 7π/8 gripper/camera
  rotation, so sim data made with it has the wrist view rotated 157.5° (KSI-023). Only use GitHub if its `PUBLISHED_FROM` is newer.

---

## Part 1: Emilija's Devin (sim-demo generator)

### 1. Onboarding (with the briefing attached as one file + the zip)
```text
Read every file in this folder. Then unzip the attached reality-check-contestant-pack.zip (the newest official pack;
https://github.com/lucasucal/reality-check-contestants is the public copy, which may lag behind) and read
contestants/*.md and docs/api.md. Start with work package A in 04-work-packages.md. Follow the ground rules in
00-START-HERE.md, especially: ask before any Modal job over $1, never commit secrets or weights, and don't submit
to the leaderboard. When package A is done, report the selftest and practice output, then continue with B.
```
(Package A, the policy repo, was then done outside Devin. So Devin was moved straight to sim data, below.)

### 2. The main task: a scripted sim-demo generator
```text
New task for the Reality Check hackathon. Context: the repo neomatrix369/digital-twins (read README.md and docs/
first, especially docs/03 and docs/04). Use the newest organisers' pack (reality-check-contestant-pack.zip, or
github.com/lucasucal/reality-check-contestants if it has caught up): engine/rc_engine is the judging simulator.

GOAL: a scripted demo generator in THEIR simulator that writes a LeRobot dataset in EXACTLY the same format as the
organisers' real dataset w3joe/reality-check-dataset (revision v3.0), so we can train on both together without
changing anything.

Format (copy features from w3joe/reality-check-dataset meta/info.json):
- LeRobot v3.0, made with lerobot==0.7.0 (LeRobotDataset.create), fps 20, robot_type "ur12e_robotiq_2f140"
- observation.state float32[7] = proprio joint_pos (6, radians, order: shoulder pan, shoulder lift, elbow, wrist 1-3)
  + proprio gripper (0 closed, 1 open)
- observation.velocity float32[6] = proprio joint_vel
- action float32[7] = NEXT step's measured joint_pos (6, absolute radians) + the gripper command at this step (0 closed, 1 open)
- observation.images.left / right / wrist = video 360x640x3, decoded from the JPEGs the engine puts in the observation
  (the same images the policy sees when judged)
- task = the episode's instruction string from the engine (it varies per seed); also make extra episodes with your own
  paraphrases that name parts by kind, size or position

How:
- Drive the engine in-process (rc_engine.tasks.make_env(task_id); env.model / env.data are MuJoCo) or over its HTTP
  /reset + /step. Read the TRUE part and seat poses from MuJoCo and plan IK waypoints (approach, descend, grasp, lift,
  carry, align, lower, release, retreat).
- The arm must move only through legal joint_delta actions: |delta| <= 0.05 rad per joint per step, 20 Hz.
  Episodes start at the engine's home pose.
- Keep ONLY episodes the engine itself grades as success; log steps and quality (Q) per episode in a sidecar JSON.
- Watch out for: the wrist 1 capsule hitting the table when the tool is horizontal ~15 cm up (docs/api.md, "Robot model
  notes"); the tool mount rotated 7*pi/8 about the flange (TOOL_MOUNT_YAW in engine/rc_engine/embodiment.py); the
  Robotiq fingers swinging ~1.3 cm down as they close; parts tunnelling through thin geometry if dropped from high.
- Order: bolt_to_tray first (even seeds = M30x100 bolt, odd = M33 washer), then bolt_and_nut_to_fixture (M16 bolt into
  its hole, M30 nut flats-aligned into its pocket; never put the big bolt in a hole).

Deliverables, in this order:
1. ASAP (target ~1.5 h): 20+ successful bolt_to_tray episodes uploaded as a Hugging Face DATASET repo (tell me the name),
   plus the success rate over the seeds you tried and 2-3 sample videos.
2. Then scale up: 200+ episodes over many seeds and all 4 rooms, then the fixture task.
3. Code on a new branch devin/sim-demos with a PR. Don't edit policy/, training/ or manifest.json (someone else is
   working there).

Rules: never commit tokens or weights; ask me before any GPU job over ~$1; never submit to the leaderboard.
```

### 3. Upload location: the team org
```text
Change of upload location: put the sim dataset in the team Hugging Face org instead of my account:
digital-twins-rc/rc-sim-demos (private is fine). If your HF token can't write to that org, tell me and keep it in my
account for now.
```
(Devin uploaded `digital-twins-rc/rc-sim-demos-tray`: 33 tray episodes, 87% success. But it used the older GitHub
engine, hence prompt 4.)

### 4. Latest: regenerate with the newest engine; how to deliver code (sent with the zip attached)
```text
Great work. Two things:

1. ENGINE: please regenerate with the attached newest pack (reality-check-contestant-pack.zip, PUBLISHED_FROM f864e36),
   not the GitHub one at 8eda78f. The organisers' KSI-023 says old sim data has the "wrist image rotated 157.5°", which
   is exactly the TOOL_MOUNT_YAW = 7*pi/8 clocking of the bracket + camera + gripper in engine/rc_engine/embodiment.py.
   It also shifts the wrist_3 angles needed for a given grasp (see GOAL_ARM_Q in tasks/tabletop.py, now minus
   TOOL_MOUNT_YAW). Please:
   - switch the engine to the zip's engine/, adjust the grasp yaw for the tool mount, and check a sample wrist video
     looks like the judged view
   - upload the regenerated tray set as a NEW repo: digital-twins-rc/rc-sim-demos-tray-v2 (tag v3.0, private is fine),
     so we never mix old and new data
   - priority order: tray v2 (even 30 episodes is enough to start) → the bigger tray set → the fixture task

2. GITHUB: skip GH_DT_TOKEN. neomatrix369 is a personal account, so a fine-grained token can't target that repo. Push
   your devin/sim-demos commits to my private repo emilija-tashevska/rc-sim-demos (I'll give you a token for just that
   repo), or send them as a git patch (git format-patch) when you report. We'll merge them into digital-twins ourselves.
```

---

## Part 2: starters for your own Devin

Paste the **common opening**, then **one** task. Each task is chosen so it doesn't overlap with Emilija's Devin
(sim demos for the 2 public tasks) or with the training/eval pipeline (Emilija).

**Common opening:**
```text
We're team "Digital Twin" in the Reality Check robotics hackathon (submissions close Sun 29 Nov 12:30 London).
Clone https://github.com/neomatrix369/digital-twins (public) and read STATUS.md, then docs/00-START-HERE.md through
docs/05-lessons-and-gotchas.md. Use the attached reality-check-contestant-pack.zip (newest organisers' pack) as the
source of truth: if it and the docs disagree, the pack wins. Ground rules: never commit tokens or weights; ask me
before any GPU job over ~$1; never submit to the leaderboard; don't edit policy/, training/ or manifest.json; put your
work on your own branch/repo and report what you ran with numbers (success counts, seeds, timings).
```

**Task A: sim demos for the HIDDEN tasks** (75% of the score; they can use any part in the package)
```text
TASK: extend sim-demo generation beyond the 2 public tasks. Hidden tasks may use ANY part in the parts package (bolts
M16x50 / M24x70 / M30x100, nuts M24 / M30 / M36, the M33 washer) and name parts by kind, size or position. Build
episodes for other part→seat combinations: every bolt into its own hole, every nut flats-aligned into its own pocket,
washer/nuts/bolts into the tray, two-part tasks, and decoy-avoidance cases (a wrong part on the table that must NOT end
up in a seat). Same dataset format and success-only filtering as docs/DEVIN-PROMPTS.md prompt 2. Upload to
digital-twins-rc/rc-sim-demos-hidden (private). Coordinate with Emilija's Devin, which does the 2 public tasks.
```

**Task B: π0.5 as a second policy** (stronger generaliser; bigger)
```text
TASK: prepare lerobot/pi05_base (π0.5) as an alternative policy. 1) Licence check: it's built on PaliGemma (Gemma
terms) and the submission must be re-uploaded to a PUBLIC ungated repo with its licence files: confirm redistribution
is allowed and quote the clause. 2) If yes: a training entry like training/modal_train.py (LeRobot 0.7.0, H100,
staged with --init-from, same rename_map / feature-label fix lessons) and a policy wrapper like
policy/rc_smolvla.py (offline from /weights, action_chunk of 10-16, absolute targets → clipped deltas against a
tracked commanded target). 3) Measure /act latency: it must fit the 60 s budget per attempt. Put it in a new file
(policy/rc_pi05.py); don't change the current manifest.
```

**Task C: failure analysis on our sim tests**
```text
TASK: turn our sim-test output into decisions. Use training/modal_eval.py::evaluate on the latest checkpoint (ask
Emilija which; she owns the Modal workspace) or the videos she shares. For every attempt, classify the failure
(never reaches the part / wrong part / missed grasp / dropped / bad seating: tilt, yaw, offset / timeout / collision)
and report counts per task plus 2-3 example frames each. End with the one data or policy change you'd make next and why.
```
