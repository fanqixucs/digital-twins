"""Run a policy checkout against the hidden-style suite (eval/hidden_suite) and the public regression.

In-process engine + policy, one fresh process per (task, seed). Prints a per-task table and writes
`<out>/results.json`, `<out>/summary.md` and one journal per episode (`<out>/journals/<task>__s<seed>.jsonl`
plus the policy's stdout `.log` and the final three views as JPEGs).

    # whole suite x 8 seeds + bolt_to_tray 0-3 regression, this checkout, 6 local workers
    python training/scripts/scripted_eval.py
    # another branch (git worktree), two tasks, seeds 0-3
    python training/scripts/scripted_eval.py --ref origin/emilija/skill-hole --tasks 'h01*,h02*' --seeds 0-3
    # only the public regression gate
    python training/scripts/scripted_eval.py --tasks regression

Tasks: `suite` (every eval/hidden_suite pack, eval-like profile), `regression` (bolt_to_tray seeds 0-3,
public profile), `public` (bolt_to_tray, bolt_and_nut_to_fixture), task ids or globs, comma-separated.
Default `suite,regression`. The same functions back training/scripts/modal_eval_scripted.py.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import fnmatch
import hashlib
import io
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
SUITE = REPO / "eval" / "hidden_suite"
PUBLIC_TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
REGRESSION = [("bolt_to_tray", s) for s in range(4)]
ACT_BUDGET_S = 90.0  # judged cumulative /act time per repetition


# ----------------------------------------------------------------------------- job list

def suite_tasks(pack: Path = SUITE) -> list[str]:
    return sorted(p.stem for p in pack.glob("*.json"))


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for bit in spec.split(","):
        if "-" in bit:
            a, b = bit.split("-")
            out += range(int(a), int(b) + 1)
        elif bit:
            out.append(int(bit))
    return out


def build_jobs(tasks: str, seeds: list[int], pack: Path = SUITE, profile: str = "") -> list[dict]:
    """[(task, seed, profile)] as dicts. Pack tasks default to the eval profile, public ones to public."""
    known = suite_tasks(pack)
    jobs: list[dict] = []
    for item in [t.strip() for t in tasks.split(",") if t.strip()]:
        if item == "regression":
            jobs += [{"task": t, "seed": s, "profile": "public", "regression": True} for t, s in REGRESSION]
            continue
        names = known if item == "suite" else list(PUBLIC_TASKS) if item == "public" else \
            [t for t in known + list(PUBLIC_TASKS) if fnmatch.fnmatch(t, item)] or [item]
        for name in names:
            if name not in known and name not in PUBLIC_TASKS:
                raise SystemExit(f"unknown task {name!r}; suite: {', '.join(known)}")
            prof = profile or ("eval" if name in known else "public")
            jobs += [{"task": name, "seed": s, "profile": prof} for s in seeds]
    seen, unique = set(), []
    for j in jobs:
        key = (j["task"], j["seed"], j["profile"])
        if key not in seen:
            seen.add(key)
            unique.append(j)
    return unique


# ----------------------------------------------------------------------------- one episode

def _load_policy(repo: Path):
    manifest = json.loads((repo / "manifest.json").read_text())
    module, cls = manifest["entry_point"].split(":")
    import importlib  # noqa: PLC0415
    policy = getattr(importlib.import_module(module), cls)()
    if hasattr(policy, "load"):
        policy.load()
    return policy


def _make_env(task: str, pack: Path):
    from rc_engine.tasks import make_env  # noqa: PLC0415
    from rc_engine.tasks.tabletop import TableTask, TabletopEnv  # noqa: PLC0415
    from rc_engine.tasks.variation import load_eval_profile  # noqa: PLC0415
    load_eval_profile(pack)
    if task in PUBLIC_TASKS:
        return make_env(task)
    entry = json.loads((pack / f"{task}.json").read_text())
    return TabletopEnv(TableTask.from_pack(entry, pack))


def run_episode(job: dict, repo: str, engine: str, pack: str, out: str, enforce_budget: bool = False,
                full_render: bool = False) -> dict:
    """Run one (task, seed) in this process. `engine` holds the render-capable `rc_engine` package."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    repo_p, pack_p, out_p = Path(repo), Path(pack), Path(out)
    for p in (str(repo_p / "rc_sdk"), str(repo_p), engine):
        if p not in sys.path:
            sys.path.insert(0, p)
    name = f"{job['task']}__s{job['seed']}" + ("" if job["profile"] in ("eval", "public") else f"__{job['profile']}")
    jdir = out_p / "journals"
    jdir.mkdir(parents=True, exist_ok=True)
    rec = {**job, "success": False, "score": 0.0, "doneness": 0.0, "quality": 0.0, "steps": 0, "calls": 0,
           "protective_stop": None, "act_s": 0.0, "over_act_budget": False, "error": None}
    t0 = time.monotonic()
    log = io.StringIO()
    journal = open(jdir / f"{name}.jsonl", "w")
    try:
        with contextlib.redirect_stdout(log):
            from rc_engine.schema import encode_obs, parse_action  # noqa: PLC0415
            env = _make_env(job["task"], pack_p)
            policy = _load_policy(repo_p)
            env.configure_episode("three_view", None, None)
            raw = env.reset(job["seed"], options={"profile": job["profile"]})
            obs = encode_obs(env.spec, 0, raw, 90)
            ep = env.episode
            rec.update(instruction=obs["instruction"], room=getattr(ep, "room", None))
            journal.write(json.dumps({"type": "start", **job, "instruction": obs["instruction"], "room": rec["room"],
                                      "policy_task_id": obs["task_id"], "repo": repo, "engine": engine}) + "\n")
            episode_id = hashlib.sha1(name.encode()).hexdigest()[:16]
            result = None
            while True:
                t = time.monotonic()
                action = policy.act({**obs, "episode_id": episode_id, "step": env.step_count})
                rec["act_s"] += time.monotonic() - t
                rec["calls"] += 1
                actions = parse_action(action.get("action", action))
                for i, a in enumerate(actions):
                    env.render = full_render or i == len(actions) - 1  # only the observation the policy sees is rendered
                    result = env.step(a)
                    if result.done:
                        break
                env.render = True
                stop = (result.limits or {}).get("protective_stop")
                journal.write(json.dumps({"type": "step", "step": env.step_count, "applied": i + 1,
                                          "gripper": round(float(actions[-1].gripper), 3),
                                          "doneness": round(float(result.doneness), 4),
                                          "score": round(float(result.score), 3), "act_s": round(rec["act_s"], 2),
                                          **({"protective_stop": stop} if stop else {})}) + "\n")
                if stop:
                    rec["protective_stop"] = stop
                if rec["act_s"] > ACT_BUDGET_S:
                    rec["over_act_budget"] = True
                    if enforce_budget:
                        break
                if result.done:
                    break
                obs = encode_obs(env.spec, env.step_count, result.obs, 90)
            rec.update(success=bool(result.success), score=float(result.score), doneness=float(result.doneness),
                       quality=float(result.quality), steps=env.step_count)
            if obs.get("images"):
                for role, b64 in obs["images"].items():
                    (jdir / f"{name}__final_{role}.jpg").write_bytes(base64.b64decode(b64))
    except Exception as exc:  # noqa: BLE001 - one bad episode must not stop the sweep
        rec["error"] = f"{exc!r}"
        log.write(traceback.format_exc())
    rec["wall_s"] = round(time.monotonic() - t0, 1)
    rec["act_s"] = round(rec["act_s"], 2)
    journal.write(json.dumps({"type": "end", **{k: v for k, v in rec.items() if k not in job}}) + "\n")
    journal.close()
    (jdir / f"{name}.log").write_text(log.getvalue())
    (jdir / f"{name}.result.json").write_text(json.dumps(rec, indent=1))
    return rec


# ----------------------------------------------------------------------------- reporting

def summarize(results: list[dict]) -> str:
    rows, by = [], {}
    for r in results:
        key = r["task"] + (" (regression)" if r.get("regression") else "")
        by.setdefault(key, []).append(r)
    lines = ["| task | succ | mean pts | partial pts | doneness | prot stops | errors | seeds failed |",
             "|---|---|---|---|---|---|---|---|"]
    for key in sorted(by, key=lambda k: (k.endswith("(regression)"), k)):
        rs = by[key]
        n = len(rs)
        succ = sum(r["success"] for r in rs)
        fails = [r for r in rs if not r["success"]]
        partial = sum(r["score"] for r in fails) / len(fails) if fails else 0.0
        stops = sum(1 for r in rs if r["protective_stop"])
        errs = sum(1 for r in rs if r["error"])
        lines.append(f"| {key} | {succ}/{n} | {sum(r['score'] for r in rs) / n:.1f} | {partial:.1f} | "
                     f"{sum(r['doneness'] for r in rs) / n:.2f} | {stops} | {errs} | "
                     f"{','.join(str(r['seed']) for r in fails) or '-'} |")
        rows.append(rs)
    suite = [r for r in results if not r.get("regression") and r["task"] not in PUBLIC_TASKS]
    if suite:
        lines.append(f"| **hidden-style mean** | {sum(r['success'] for r in suite)}/{len(suite)} | "
                     f"**{sum(r['score'] for r in suite) / len(suite):.2f}** | | | "
                     f"{sum(1 for r in suite if r['protective_stop'])} | {sum(1 for r in suite if r['error'])} | |")
    reg = [r for r in results if r.get("regression")]
    if reg:
        ok = all(r["success"] for r in reg) and not any(r["protective_stop"] for r in reg) and len(reg) == 4
        lines.append(f"\nRegression bolt_to_tray seeds 0-3: {sum(r['success'] for r in reg)}/{len(reg)}, "
                     f"{sum(1 for r in reg if r['protective_stop'])} protective stops -> {'PASS' if ok else 'FAIL'}")
    return "\n".join(lines)


def write_report(results: list[dict], out: Path, meta: dict) -> str:
    out.mkdir(parents=True, exist_ok=True)
    table = summarize(results)
    (out / "results.json").write_text(json.dumps({"meta": meta, "episodes": results}, indent=1))
    (out / "summary.md").write_text(f"{json.dumps(meta)}\n\n{table}\n")
    return table


# ----------------------------------------------------------------------------- checkout / engine

def checkout(ref: str, cache: Path) -> Path:
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", ref], check=True, capture_output=True,
                         text=True).stdout.strip()
    wt = cache / f"wt-{sha[:10]}"
    if not wt.exists():
        subprocess.run(["git", "-C", str(REPO), "worktree", "add", "--detach", str(wt), sha], check=True)
    return wt


def default_engine(repo: Path, cache: Path) -> Path:
    """Render-capable engine for `repo`'s vendored twin/rc_engine (build_eval_engine.py), cached by content."""
    sys.path.insert(0, str(HERE.parent))
    from build_eval_engine import build, OFFICIAL_GIT, OFFICIAL_REV  # noqa: PLC0415
    vendored = repo / "twin" / "rc_engine"
    digest = hashlib.sha1(b"".join(p.read_bytes() for p in sorted(vendored.rglob("*.py")))).hexdigest()[:10]
    out = cache / f"engine-{digest}"
    if not (out / "rc_engine").is_dir():
        official = cache / "official"
        if not official.exists():
            subprocess.run(["git", "clone", "-q", OFFICIAL_GIT, str(official)], check=True)
            subprocess.run(["git", "-C", str(official), "checkout", "-q", OFFICIAL_REV], check=True)
        build(official / "engine", vendored, out)
    return out


def git_desc(repo: Path) -> str:
    r = subprocess.run(["git", "-C", str(repo), "describe", "--always", "--dirty"], capture_output=True, text=True)
    return r.stdout.strip() or "?"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="suite,regression")
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--profile", default="", help="force a profile for every non-regression job (eval/public)")
    ap.add_argument("--repo", type=Path, default=REPO, help="policy checkout (manifest.json at its root)")
    ap.add_argument("--ref", default="", help="git ref of this repo to evaluate (checked out as a worktree)")
    ap.add_argument("--engine-dir", default="", help="dir holding a render-capable rc_engine (e.g. <pack>/engine)")
    ap.add_argument("--pack", type=Path, default=SUITE)
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 1)))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "rc_scripted_eval")
    ap.add_argument("--full-render", action="store_true", help="render every substep (slow; as the judged engine)")
    ap.add_argument("--enforce-act-budget", action="store_true", help="end an episode after 90 s of policy time")
    args = ap.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    repo = checkout(args.ref, args.cache) if args.ref else args.repo.resolve()
    engine = Path(args.engine_dir).resolve() if args.engine_dir else default_engine(repo, args.cache)
    jobs = build_jobs(args.tasks, parse_seeds(args.seeds), args.pack.resolve(), args.profile)
    out = args.out or REPO / "eval" / "runs" / time.strftime("%Y%m%d-%H%M%S")
    meta = {"repo": str(repo), "commit": git_desc(repo), "engine": str(engine), "jobs": len(jobs),
            "seeds": args.seeds, "tasks": args.tasks}
    print(f"[eval] {len(jobs)} episodes, {args.workers} workers, policy {meta['commit']}, out {out}", flush=True)
    os.environ.setdefault("LP_NUM_THREADS", str(max(1, (os.cpu_count() or 2) // max(1, args.workers))))
    t0 = time.monotonic()
    results = []
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers, maxtasksperchild=1) as pool:
        futs = [pool.apply_async(run_episode, (j, str(repo), str(engine), str(args.pack.resolve()), str(out),
                                               args.enforce_act_budget, args.full_render)) for j in jobs]
        for f in futs:
            r = f.get()
            results.append(r)
            print(f"[eval] {r['task']} s{r['seed']}: {'OK ' if r['success'] else 'no '} {r['score']:.1f} pts "
                  f"done {r['doneness']:.2f} steps {r['steps']} wall {r['wall_s']}s"
                  f"{' STOP ' + str(r['protective_stop']) if r['protective_stop'] else ''}"
                  f"{' ERR ' + r['error'] if r['error'] else ''}", flush=True)
    meta["wall_s"] = round(time.monotonic() - t0, 1)
    print(write_report(results, out, meta))
    print(f"[eval] {meta['wall_s']} s; journals in {out / 'journals'}")


if __name__ == "__main__":
    main()
