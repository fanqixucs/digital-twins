"""Build a render-capable copy of the vendored 60b22ac engine for evaluation.

`twin/rc_engine` is the 60b22ac engine with its rendering stripped (no rooms, sky or table textures;
`render = False`), so a camera-driven policy cannot run on it. This script copies the official contestant
pack's engine (assets incl. the four rooms), overlays every vendored 60b22ac Python file, and rebuilds
`tasks/tabletop.py` as the vendored file with only the render hunks taken back from the official one.
With the exact 60b22ac pack (organiser zip) pass `--engine-dir <pack>/engine` to the eval instead.

    python training/scripts/build_eval_engine.py --official ~/repos/rc-contestants/engine --out /tmp/rc_eval_engine
"""
from __future__ import annotations

import argparse
import difflib
import re
import shutil
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OFFICIAL_GIT = "https://github.com/lucasucal/reality-check-contestants"
OFFICIAL_REV = "8eda78f"
RENDER = re.compile(r"texture|sky|room|self\.render = True|_apply_visuals|table_mat|with_rooms|_visual_defaults")


def restore_render(official: str, vendored: str) -> str:
    off, ven = official.splitlines(True), vendored.splitlines(True)
    out: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, off, ven, autojunk=False).get_opcodes():
        o = "".join(off[i1:i2])
        out += off[i1:i2] if tag == "equal" or RENDER.search(o) else ven[j1:j2]
    return "".join(out)


def build(official: Path, vendored: Path, out: Path) -> Path:
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(official, out, ignore=shutil.ignore_patterns("__pycache__", ".venv"))
    eng = out / "rc_engine"
    for src in vendored.rglob("*"):
        if src.is_file() and "__pycache__" not in src.parts:
            dst = eng / src.relative_to(vendored)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    tab = "tasks/tabletop.py"
    (eng / tab).write_text(restore_render((official / "rc_engine" / tab).read_text(), (vendored / tab).read_text()))
    (out / "PUBLISHED_FROM").write_text((vendored.parent / "PUBLISHED_FROM").read_text().strip() + " +render\n")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", type=Path, default=None,
                    help=f"official pack engine dir (default: clone {OFFICIAL_GIT}@{OFFICIAL_REV})")
    ap.add_argument("--vendored", type=Path, default=REPO / "twin" / "rc_engine")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    official = args.official
    if official is None:
        clone = args.out.with_name(args.out.name + "_official")
        if not clone.exists():
            subprocess.run(["git", "clone", "-q", OFFICIAL_GIT, str(clone)], check=True)
            subprocess.run(["git", "-C", str(clone), "checkout", "-q", OFFICIAL_REV], check=True)
        official = clone / "engine"
    print(build(official, args.vendored, args.out))


if __name__ == "__main__":
    main()
