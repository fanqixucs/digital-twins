"""Stage Qwen/Qwen3-VL-8B-Instruct (Apache-2.0) into the layout the policy loads from /weights.

The policy (policy/scripted/vlm_planner.py) loads `$RC_WEIGHTS_DIR/qwen3-vl-8b-instruct/` (default
/weights/qwen3-vl-8b-instruct/): config.json, generation_config.json, model-0000{1..4}-of-00004.safetensors,
model.safetensors.index.json, tokenizer.json, tokenizer_config.json, vocab.json, merges.txt, chat_template.json,
preprocessor_config.json, video_preprocessor_config.json, plus README.md / LICENSE (attribution) and STAGED.json
(source repo + commit). About 17.5 GB. No config field names a hub id, so it loads offline as is.

    # into a local folder that becomes (part of) the HF weights repo root -> <out>/qwen3-vl-8b-instruct/
    uv run --with huggingface_hub python training/vlm/scripts/stage_weights.py --out /path/to/hf-upload-folder
    # into the Modal Volume used by modal_qwen.py / modal_smoke.py (mounted there at /weights)
    uvx modal run training/vlm/scripts/modal_qwen.py::download

It never uploads anything; `hf upload <repo> <out>` is a separate, human step.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
SUBDIR = "qwen3-vl-8b-instruct"
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "README.md", "LICENSE*", "NOTICE*"]


def stage(out: Path, revision: str | None = None) -> Path:
    from huggingface_hub import HfApi, snapshot_download
    dst = out / SUBDIR
    sha = HfApi().model_info(MODEL, revision=revision).sha
    snapshot_download(MODEL, revision=sha, local_dir=str(dst), allow_patterns=PATTERNS)
    (dst / "STAGED.json").write_text(json.dumps({"source": MODEL, "revision": sha, "license": "apache-2.0"}, indent=1))
    need = ["config.json", "model.safetensors.index.json", "tokenizer.json", "preprocessor_config.json"]
    missing = [n for n in need if not (dst / n).exists()]
    index = json.loads((dst / "model.safetensors.index.json").read_text())
    missing += sorted({f for f in index["weight_map"].values() if not (dst / f).exists()})
    if missing:
        raise SystemExit(f"staging incomplete, missing: {missing}")
    size = sum(p.stat().st_size for p in dst.rglob("*") if p.is_file()) / 1e9
    print(f"staged {MODEL}@{sha[:10]} -> {dst} ({size:.1f} GB)")
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="weights repo root; the model goes to <out>/qwen3-vl-8b-instruct")
    ap.add_argument("--revision", default=None)
    a = ap.parse_args()
    stage(Path(a.out), a.revision)
