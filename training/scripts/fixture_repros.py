"""Reconstruct public fixture scenes from logged estimates; never feeds truth to the policy.

See eval/fixture_repros/README.md. These recipes are not exact judged-state replays.
Run --validate first (no renderer), then run without it in a rendering-capable terminal.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback
import zlib

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COMMIT = "2f51e4f6287592d864ed6ccd1150ed4f7c81c6d3"
ROOMS = ("workshop", "office", "industrial_bay", "real_cell")


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(jsonable(value), indent=2) + "\n")


def freeze_policy(repo, revision, destination):
    """Read committed source, excluding concurrent edits in the team's checkout."""
    sha = subprocess.check_output(["git", "-C", str(repo), "rev-parse", revision + "^{commit}"], text=True).strip()
    archive = subprocess.check_output(["git", "-C", str(repo), "archive", sha])
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(fileobj=io.BytesIO(archive)) as src:
        src.extractall(destination, filter="data")
    return sha


def make_env(recipe, room, render=False):
    from rc_engine.tasks.tabletop import TabletopEnv, Start, lean_pose, tip_over_angle
    from rc_engine.tasks.fixture import FIXTURE_SPEC, FixturePose, lean_face

    class ReconstructedEnv(TabletopEnv):
        def _draw_episode(self, seed, profile_name, room=None):
            ep, _ = super()._draw_episode(seed, profile_name, room)
            f = recipe["fixture"]
            ep.fixture = FixturePose(*f["xy"], math.radians(f["yaw_deg"]))
            ep.instruction = recipe["instruction"]
            # The judged logs omit clutter identities/poses. Do not silently draw new washers.
            ep.clutter_pose = {}
            layout = {}
            for name, cfg in recipe["parts"].items():
                tp = self.task.part(name)
                yaw = math.radians(cfg["yaw_deg"])
                xy = np.asarray(cfg["xy"], float)
                if cfg["pose"] == "leaning":
                    spec = self.task.fixture_spec or FIXTURE_SPEC
                    x0, x1 = lean_face(spec, ep.fixture)[2]
                    margin = tp.part.across_flats / math.sqrt(3) + 0.01
                    theta = tip_over_angle(tp.part) + math.radians(cfg["lean_over_deg"])
                    # The engine ignores spawn.xy for leaning bolts. Fit the legal face coordinate
                    # explicitly, using its contact-preserving construction (no intersecting mesh).
                    lo, hi = x0 + margin, x1 - margin
                    p0, _q = lean_pose(tp.part, ep.fixture, spec, lo, theta)
                    p1, _q = lean_pose(tp.part, ep.fixture, spec, hi, theta)
                    delta = p1[:2] - p0[:2]
                    t = float(np.clip(np.dot(xy - p0[:2], delta) / np.dot(delta, delta), 0, 1))
                    pos, quat = lean_pose(tp.part, ep.fixture, spec, lo + t * (hi - lo), theta)
                    layout[name] = Start("leaning", pos[:2].copy(), yaw, pos, quat)
                else:
                    layout[name] = self._start(tp, cfg["pose"], xy, yaw, ep.fixture)
            self.repro_layout = layout
            return ep, layout

    env = ReconstructedEnv(recipe["task"])
    if not env.enforce_safety_stop:
        raise RuntimeError("RC_SAFETY_STOP=enforce must be set before constructing the environment")
    if render:
        env.configure_episode("three_view", None, None)
    env.render = render
    env.reset(recipe["visual_seed"], options={"profile": "public", "room": room})
    return env


def truth(env):
    ev = env.evaluate()
    parts = {}
    for tp in env.task.parts:
        pos, rot = env.part_pose(tp.name)
        parts[tp.name] = dict(position_m=pos, rotation=rot, tilt_deg=math.degrees(env._tilt(tp.name)))
    goals = []
    for state in ev.goals:
        measures = []
        for m in env.goal_measures(state.goal) or []:
            angular = m.label.endswith(("tilt", "flat alignment"))
            factor = 180 / math.pi if angular else 1000
            measures.append(dict(label=m.label, error=m.err * factor, tolerance=m.tol * factor,
                                 unit="deg" if angular else "mm", passed=m.err <= m.tol))
        goals.append(dict(part=state.goal.part, seat=state.goal.seat, met=state.met, pose_ok=state.pose_ok,
                          released=state.released, at_rest=state.at_rest, wrong_seat=state.wrong_seat,
                          distance_mm=state.distance * 1000, measures=measures))
    return jsonable(dict(parts=parts, goals=goals, violations=ev.violations,
                         fixture=dict(x=env.fixture_pose.x, y=env.fixture_pose.y,
                                      yaw_deg=math.degrees(env.fixture_pose.yaw)),
                         safety_peaks=env.safety_peaks, protective_stop=env.protective_stop))


def state_record(env):
    import mujoco
    flag = mujoco.mjtState.mjSTATE_INTEGRATION
    values = np.empty(mujoco.mj_stateSize(env.model, flag))
    mujoco.mj_getState(env.model, env.data, values, flag)
    return dict(type="physics_state", step=env.step_count, state_spec="mjSTATE_INTEGRATION",
                state_n=len(values), state_z=base64.b64encode(zlib.compress(values.astype("<f8").tobytes())).decode(),
                target=env.target.tolist(), q_cmd=env.q_cmd.tolist(),
                first_met=list(env._first_met), hold=env.hold, truth=truth(env))


def policy_state(policy):
    return jsonable({k: getattr(policy, k, None) for k in
                     ("phase", "placed", "n_goals", "done_goals", "goal", "attempts")})


class StepLog(io.TextIOBase):
    """Tag policy stdout with the observation step, without changing policy behavior."""
    def __init__(self, stream, env, events):
        self.stream, self.env, self.events = stream, env, events
        self.pending = ""

    def write(self, text):
        self.pending += text
        while "\n" in self.pending:
            line, self.pending = self.pending.split("\n", 1)
            event = dict(type="log", step=self.env.step_count, text=line)
            self.events.append(event)
            self.stream.write(f"[step {self.env.step_count:04d}] {line}\n")
            self.stream.flush()
        return len(text)

    def flush(self):
        self.stream.flush()


def diagnose(result, events, final):
    """Terminal failure and the first observable signature, kept separate from causal claims."""
    needles = {
        2: ("plan (0/1 placed)", "plan (1/1 placed)"),
        3: ("laid bolt not found", "empty after laying", "not found near", "nothing in the grip"),
        4: ("kind': 'nut_m24'", '"kind": "nut_m24"', "close-up says nut_m24"),
    }
    matched = [e for e in events if any(n in e["text"] for n in needles[result["rep"]])]
    if result.get("error"):
        terminal = "runner/policy error"
    elif result.get("success"):
        terminal = "success"
    elif result.get("protective_stop"):
        terminal = "protective stop"
    elif result.get("over_act_budget"):
        terminal = "90 s act budget exceeded on this host"
    else:
        terminal = "1200-step episode exhausted"
    return dict(terminal=terminal, terminal_step=result.get("steps", 0),
                historical_signature_observed=bool(matched), first_signature=matched[0] if matched else None,
                unmet_goals=[g for g in final.get("goals", []) if not g["met"]],
                last_policy_events=events[-12:])


def run_one(recipe_path, policy_repo, engine, out, room, validate=False):
    recipe = json.loads(recipe_path.read_text())
    folder = out / (recipe_path.stem + "__" + room)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "recipe.json", recipe)
    for p in (str(policy_repo / "rc_sdk"), str(policy_repo), str(engine)):
        sys.path.insert(0, p)
    import mujoco
    from rc_engine.schema import encode_obs, parse_action

    env = make_env(recipe, room, render=not validate)
    initial = truth(env)
    initial["requested_layout"] = {n: dict(pose=s.pose, pos=s.pos, quat=s.quat)
                                   for n, s in env.repro_layout.items()}
    initial["unobserved_clutter_omitted"] = True
    write_json(folder / "initial.json", initial)
    if validate:
        assert all(np.isfinite(v["position_m"]).all() for v in initial["parts"].values())
        assert env._home_clear(env.fixture_pose), "fixture intersects the robot home keepout"
        return dict(rep=recipe["rep"], room=room, validated=True, initial=initial)

    events = []
    rec = dict(rep=recipe["rep"], room=room, success=False, score=0., steps=0, calls=0, act_s=0.,
               protective_stop=None, error=None, over_act_budget=False)
    t0 = time.monotonic()
    with (folder / "policy.log").open("w") as log, (folder / "states.jsonl").open("w") as states, \
            (folder / "calls.jsonl").open("w") as calls:
        tagged = StepLog(log, env, events)
        try:
            with contextlib.redirect_stdout(tagged), contextlib.redirect_stderr(tagged):
                manifest = json.loads((policy_repo / "manifest.json").read_text())
                module, cls = manifest["entry_point"].split(":")
                policy = getattr(importlib.import_module(module), cls)()
                if hasattr(policy, "load"):
                    policy.load()
                raw = env._obs()
                obs = encode_obs(env.spec, 0, raw, 90)
                for role, b64 in obs["images"].items():
                    (folder / f"initial_{role}.jpg").write_bytes(base64.b64decode(b64))
                states.write(json.dumps(state_record(env)) + "\n")
                while True:
                    before = policy_state(policy)
                    t = time.monotonic()
                    response = policy.act({**obs, "episode_id": folder.name, "step": env.step_count})
                    elapsed = time.monotonic() - t
                    rec["act_s"] += elapsed
                    rec["calls"] += 1
                    actions = parse_action(response.get("action", response))
                    if not actions or len(actions) > 16:
                        raise ValueError(f"invalid policy action chunk length {len(actions)}")
                    call = dict(step=env.step_count, before=before, after=policy_state(policy),
                                actions=jsonable(response), act_s=elapsed)
                    calls.write(json.dumps(call) + "\n")
                    calls.flush()
                    if rec["act_s"] > 90:
                        rec["over_act_budget"] = True
                        break
                    for i, action in enumerate(actions):
                        env.render = i == len(actions) - 1
                        result = env.step(action)
                        rec.update(success=bool(result.success), score=float(result.score), steps=env.step_count,
                                   quality=float(result.quality), doneness=float(result.doneness),
                                   protective_stop=env.protective_stop)
                        states.write(json.dumps(state_record(env)) + "\n")
                        if result.done:
                            break
                    states.flush()
                    env.render = True
                    if result.done:
                        break
                    obs = encode_obs(env.spec, env.step_count, result.obs, 90)
                # Render the actual terminal state, including a stop halfway through an action chunk.
                env.render = True
                final_obs = encode_obs(env.spec, env.step_count, env._obs(), 90)
                for role, b64 in final_obs["images"].items():
                    (folder / f"final_{role}.jpg").write_bytes(base64.b64decode(b64))
        except Exception:
            rec["error"] = traceback.format_exc()
            log.write(rec["error"])
    rec.update(steps=env.step_count, wall_s=time.monotonic() - t0, mujoco=mujoco.__version__)
    final = truth(env)
    write_json(folder / "final.json", final)
    write_json(folder / "events.json", events)
    rec["diagnosis"] = diagnose(rec, events, final)
    write_json(folder / "result.json", rec)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy-repo", type=Path, required=True)
    ap.add_argument("--revision", default=COMMIT)
    ap.add_argument("--engine", type=Path, required=True, help="directory containing render-capable rc_engine")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pack", type=Path, default=ROOT / "eval" / "fixture_repros")
    ap.add_argument("--reps", default="2,3,4")
    ap.add_argument("--rooms", default="workshop", help="comma separated, or all; judged rooms are unknown")
    ap.add_argument("--validate", action="store_true", help="physics-only reset checks; no GL, no policy")
    ap.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if os.environ.get("RC_SAFETY_STOP") != "enforce":
        ap.error("set RC_SAFETY_STOP=enforce")
    rooms = ROOMS if args.rooms == "all" else tuple(args.rooms.split(","))
    if set(rooms) - set(ROOMS):
        ap.error("unknown room")
    if args.worker:
        rec = run_one(args.worker, args.policy_repo, args.engine, args.out, rooms[0], args.validate)
        write_json(args.out / (args.worker.stem + "__" + rooms[0] + ".json"), rec)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    frozen = args.out / "policy-source"
    commit = freeze_policy(args.policy_repo, args.revision, frozen)
    recipes = [args.pack / f"rep{int(rep)}.json" for rep in args.reps.split(",")]
    meta = dict(policy_commit=commit, requested_revision=args.revision, engine=str(args.engine.resolve()),
                safety="enforce", jpeg_quality=90, validation_only=args.validate,
                reconstruction="approximate; logged estimates, unknown judged seeds/lighting/clutter",
                engine_hash=hashlib.sha256(b"".join(p.read_bytes() for p in sorted(
                    (args.engine / "rc_engine").rglob("*.py")))).hexdigest())
    write_json(args.out / "metadata.json", meta)
    results = []
    for recipe in recipes:
        for room in rooms:
            command = [sys.executable, str(Path(__file__).resolve()), "--worker", str(recipe.resolve()),
                       "--policy-repo", str(frozen.resolve()), "--engine", str(args.engine.resolve()),
                       "--out", str(args.out.resolve()), "--rooms", room]
            if args.validate:
                command.append("--validate")
            proc = subprocess.run(command, text=True, capture_output=True)
            path = args.out / (recipe.stem + "__" + room + ".json")
            if proc.returncode or not path.exists():
                rec = dict(rep=json.loads(recipe.read_text())["rep"], room=room, success=False,
                           error=proc.stderr or proc.stdout or f"worker exited {proc.returncode}")
                write_json(path, rec)
            else:
                rec = json.loads(path.read_text())
            results.append(rec)
            write_json(args.out / "results.json", dict(meta=meta, episodes=results))
            status = "VALIDATED" if rec.get("validated") else "ERROR" if rec.get("error") else \
                "PASS" if rec.get("success") else "FAIL"
            print(f"rep {rec['rep']} / {room}: {status}; step {rec.get('steps', '-')} "
                  f"score {rec.get('score', 0):.2f}; {rec.get('diagnosis', {}).get('terminal', '')}", flush=True)
            if rec.get("error"):
                print(rec["error"], flush=True)
    print(f"Results: {args.out / 'results.json'}", flush=True)
    if any(r.get("error") for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
