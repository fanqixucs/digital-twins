# The event, the tasks and the scoring

Everything here is from the official pack (`contestants/RULES.md`, `engine/rc_engine/score.py`,
`engine/rc_engine/tasks/tabletop.py`) as of Sat 28 Nov morning. Re-check after a `git pull`.

## Timeline (London time)
| When | What |
|---|---|
| Sat 28, 12:00–19:00 | Building at the venue (team leaves at 19:00 and works remotely overnight) |
| Sun 29, 09:00 | Venue reopens |
| **Sun 29, 12:30** | **Submissions close** |
| Sun 29, 13:00–15:00 | Final simulation evaluation |
| Sun 29, 15:00–16:00 | Top 3 teams run on the real arm |

Plan backwards from that: the last submission we can still react to has to go in at about **11:30 Sunday**.

## The robot and the scene
- **Arm:** UR12e on a pedestal; its base plane is 0.187 m above a 2.5 × 1.06 m table. **Gripper:** Robotiq 2F-140.
- **Cameras:** wrist (Gemini 335Lg, 61.1° vertical FOV, fixed to the bracket), left and right (Gemini 336, 54.9°),
  all 640×360 RGB. No depth.
- **Fixture:** cyan, about 0.59 m in front of the base. It holds a **tray**, **3 chamfered holes** (one per bolt size)
  and **3 hex pockets** (one per nut size).
- **Parts:** all 3D-printed **grey PLA** (light, 9–65 g). They differ only in shape and size, never colour.
  - Bolts M16×50, M24×70, M30×100
  - Nuts M24, M30, M36
  - An M33 washer
  - Small M12–M20 nuts and washers as clutter
- **Control:** 20 Hz, **1,200 steps (60 simulated seconds)** per attempt ("repetition").

## The 2 public tasks
1. **`bolt_to_tray`:** "Put the bolt in the tray".
   - Even seeds use the **M30×100 bolt**, odd seeds the **M33 washer**.
   - The bolt may start lying down, standing on its head, or leaning on the fixture.
   - Clutter: 4 small nuts.
2. **`bolt_and_nut_to_fixture`:** "Insert the smaller bolt into its matching hole, then seat the nut in its matching hex pocket".
   - **M16 bolt → 16 mm hole** and **M30 nut → M30 pocket**, in either order.
   - The **larger bolt is a decoy**: putting it in any hole **zeroes the attempt**.
   - Clutter: 3 small washers.

The phrasing is drawn per attempt from a pool (see the end of `RULES.md`). Parts get named by **kind, size or
position** ("the smaller bolt", "the bolt nearer the tray", "the shorter bolt"). **The hidden tasks use new phrasings**
(the private eval profile has its own instruction pool) and may use **any part from the package**, including parts
no public task uses.

## What varies between attempts
- Part poses and start states
- One grey shade for parts
- Lighting
- Table and fixture tints
- The room (4 rooms, one of them the real venue)
- The side cameras (±1.5 cm, ±1.5° per axis; the wrist camera is fixed)
- The fixture pose (±4 cm, ±15°)
- Up to 2 extra small parts

**The judged (hidden) attempts can vary more than these public ranges.**

## When does a part count as placed?
A part counts as placed when it is **released** (not touching the robot), **at rest**, and **in its own seat**.
The whole task must hold that state for **6 steps (0.3 s)**.
- **Tray:** the part rests inside the tray.
- **Hole:** the bolt is **head-up**, within **10°** of vertical. Its shank is within about **3 mm** of the hole axis
  (plus 0.5 mm slack), and its head rests on the top face (within 3 mm).
- **Hex pocket:** the nut lies flat on the pocket floor (within **2 mm**). Its **flats are lined up** with the pocket
  (within the pocket's fit + 1°), and its centre is within the clearance + 1 mm.

## Score per attempt
- **Completed** (every goal placed and held, no decoy in a seat): `70 + Q × (5 + 10 × log2(1200 / t))`
  - `t` = control steps until the end of the success hold. Fewer steps means more points.
  - **Q (precision)** = the **worst single measurement** over all parts and the whole hold.
    - Each measurement scores 1 inside 25% of its tolerance, falling linearly to 0 at the tolerance.
    - So one slightly crooked bolt caps the whole attempt.
- **Not completed:** each placement made is worth 15/n points. Moving the other parts closer to their seats adds up to
  4.29/n (only movement beyond the first 1 cm counts). n = the number of placements in the task (1 or 2).
- **Zero:**
  - A part in the **wrong** seat scores 0 for that goal.
  - A **decoy or extra part in a goal's seat** zeroes the whole attempt.

## Total score
Each task runs 4 times. **Total = (public1 + public2 + 1.5 × (hidden1 + hidden2 + hidden3 + hidden4)) / 8**.
So the hidden tasks are **75%** of the score.

**What this means for priorities:** finishing reliably is worth about 70 points; being 8× faster only adds about 30.
So aim for **reliability first, then generalisation, then speed.** The leaderboard keeps each team's **best** run.

## The real-arm final runs ONLY the public tasks (RULES.md, "Real-arm final")
- Top 3 teams by sim score go to the real UR12e, with their best submission unchanged.
- It runs **once per public task** (`bolt_to_tray`, `bolt_and_nut_to_fixture`), with the fixture fixed at its nominal pose
  (no variation). The ranking is the mean real-arm score; the sim score only breaks ties.
- So the public tasks count twice: they're 25% of the sim score, and **100% of the final**.
- The organisers' real dataset covers exactly these public tasks on the real cell, so **keep it in the training mix**
  even when sim demos arrive. It's the data that matters most for the final.
- Partial credit if a task isn't finished: each placement made is worth 15/n, and each one not made adds up to 4.29/n for
  moving the part toward its seat (beyond the first 1 cm). So even reaching and carrying earns a few points.

## What a team sees after a judged run
- Each public task's score, and per-attempt rows (success, steps, precision, the **measurement that limited
  precision**, clamping notices)
- Each hidden task's score under an anonymous id `"1"`–`"4"`
- The total and the rank
- `/act` p50/p95, load time, peak memory
- The policy's stdout from loading and the public tasks (never from hidden tasks)

## Open questions (not yet answered by the organisers)
1. The `/act` time budget per attempt: `RULES.md` says **90 s** cumulative, the event page said **60 s**. **Design for 60 s.**
2. ~~The demonstration dataset~~ **Answered:** `w3joe/reality-check-dataset`, 90 real-arm episodes in LeRobot v3 (see `03-model-and-data-strategy.md`).
3. How many Modal GPU training runs each team gets. The FAQ suggests "2–3 training runs" and calls a ~3B model the "sweet spot".
