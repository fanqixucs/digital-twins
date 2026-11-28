"""Run Qwen3-VL-8B-Instruct on prepared goal-planner requests on one Modal GPU (weights cached in a Volume).

    # 1. requests (prompt + images per scene), made locally by eval_planner.py prepare
    # 2. replies (detached, survives the laptop going offline; results kept in the Volume):
    uvx modal volume put rc-vlm-weights training/vlm/runs/<run>/requests runs/<run>/requests
    uvx modal run --detach training/vlm/scripts/modal_qwen.py::remote --run-name <run>
    uvx modal volume get rc-vlm-weights runs/<run>/replies.json training/vlm/runs/<run>/replies.json
    # (or attached: uvx modal run training/vlm/scripts/modal_qwen.py::main --run training/vlm/runs/<run>)
    # 3. scoring: eval_planner.py score --run ...

Reads <run>/requests/<scene>/{prompt.txt, 0.jpg, 1.jpg, ...}; writes <run>/replies.json
({scene: {text, secs}}, plus "_meta": load time, gpu). The model code is policy/scripted/vlm_planner.py:QwenRunner
(the same class the policy uses at runtime).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
REPO = HERE.parents[3] if len(HERE.parents) > 3 else HERE.parent   # in the container: /root
import os

# QWEN_MODEL=Qwen/Qwen3-VL-32B-Instruct QWEN_GPU=A100-80GB uvx modal run ... to evaluate another size
MODEL = os.environ.get("QWEN_MODEL", "Qwen/Qwen3-VL-8B-Instruct")
WEIGHTS = "/weights/" + MODEL.split("/")[-1].lower()    # same layout as the judging image's /weights snapshot
GPU = os.environ.get("QWEN_GPU", "L40S")

vol = modal.Volume.from_name("rc-vlm-weights", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("torch", "torchvision", "transformers>=4.57", "accelerate", "pillow", "numpy",
                 "opencv-python-headless", "huggingface_hub")
    .env({"QWEN_MODEL": MODEL, "QWEN_GPU": GPU})
)
if modal.is_local():
    image = image.add_local_file(str(REPO / "policy" / "scripted" / "vlm_planner.py"), "/root/vlm_planner.py")
app = modal.App("rc-vlm-planner-eval", image=image)


@app.function(volumes={"/weights": vol}, timeout=3600, cpu=8, memory=16384)
def download() -> str:
    from huggingface_hub import snapshot_download
    if not Path(WEIGHTS, "config.json").exists():
        snapshot_download(MODEL, local_dir=WEIGHTS, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja",
                                                                     "*.model", "merges.txt", "vocab.json"])
        vol.commit()
    return "\n".join(sorted(p.name for p in Path(WEIGHTS).iterdir()))


@app.cls(gpu=GPU, volumes={"/weights": vol}, timeout=3600, max_containers=1, scaledown_window=60)
class Qwen:
    @modal.enter()
    def load(self):
        import sys
        import torch
        sys.path.insert(0, "/root")
        import vlm_planner
        t0 = time.time()
        self.runner = vlm_planner.QwenRunner(WEIGHTS)
        print(f"loaded {MODEL} from {WEIGHTS} in {time.time() - t0:.0f}s", flush=True)
        self.load_s = time.time() - t0
        self.gpu = torch.cuda.get_device_name(0)
        from PIL import Image
        t0 = time.time()
        self.runner.generate([Image.new("RGB", (64, 64))], "Reply OK.", max_new_tokens=2)
        self.warm_s = time.time() - t0

    @modal.method()
    def run(self, batch: list[dict]) -> list[dict]:
        import io
        from PIL import Image
        out = []
        for item in batch:
            ims = [Image.open(io.BytesIO(b)).convert("RGB") for b in item["images"]]
            try:
                text, secs = self.runner.generate(ims, item["prompt"])
            except Exception as exc:  # noqa: BLE001
                text, secs = f"ERROR {exc!r}", 0.0
            out.append({"name": item["name"], "text": text, "secs": secs, "load_s": self.load_s,
                        "warm_s": self.warm_s, "gpu": self.gpu})
            print(item["name"], f"{secs:.2f}s", text[:160].replace("\n", " "), flush=True)
        return out


    @modal.method()
    def run_all(self, run_name: str) -> dict:
        """Every request under /weights/runs/<run_name>/requests (uploaded with `modal volume put`); replies go to
        /weights/runs/<run_name>/replies.json after every call, so a detached run survives the client and resumes."""
        import io
        from PIL import Image
        root = Path("/weights/runs") / run_name
        out_p = root / ("replies.json" if "8B" in MODEL else f"replies_{MODEL.split('/')[-1]}.json")
        vol.reload()
        replies = json.loads(out_p.read_text()) if out_p.exists() else {}
        todo = sorted(d for d in (root / "requests").iterdir() if d.is_dir() and d.name not in replies)
        print(f"{len(todo)} requests to do, {len(replies)} done", flush=True)
        for i, d in enumerate(todo):
            n = len(list(d.glob("*.jpg")))
            ims = [Image.open(d / f"{k}.jpg").convert("RGB") for k in range(n)]
            try:
                text, secs = self.runner.generate(ims, (d / "prompt.txt").read_text())
            except Exception as exc:  # noqa: BLE001
                text, secs = f"ERROR {exc!r}", 0.0
            replies[d.name] = {"name": d.name, "text": text, "secs": secs}
            print(d.name, f"{secs:.2f}s", text[:120].replace("\n", " "), flush=True)
            if i % 10 == 9 or i == len(todo) - 1:
                replies["_meta"] = {"gpu": self.gpu, "load_s": self.load_s, "warm_s": self.warm_s,
                                    "n": len([k for k in replies if not k.startswith("_")])}
                out_p.write_text(json.dumps(replies, indent=1))
                vol.commit()
        return replies.get("_meta", {})


@app.local_entrypoint()
def remote(run_name: str):
    """Detached-safe: `modal run --detach training/vlm/scripts/modal_qwen.py::remote --run-name v1` after
    `modal volume put rc-vlm-weights training/vlm/runs/v1/requests runs/v1/requests`. Downloads the model into the
    Volume first if needed."""
    print(download.remote())
    print(Qwen().run_all.remote(run_name))


@app.local_entrypoint()
def main(run: str, chunk: int = 20, only: str = ""):
    print(download.remote())
    run_p = Path(run)
    reqs = sorted(p for p in (run_p / "requests").iterdir() if p.is_dir() and (not only or only in p.name))
    batches, cur = [], []
    for d in reqs:
        n = len(list(d.glob("*.jpg")))
        cur.append({"name": d.name, "prompt": (d / "prompt.txt").read_text(),
                    "images": [(d / f"{i}.jpg").read_bytes() for i in range(n)]})
        if len(cur) == chunk:
            batches.append(cur); cur = []
    if cur:
        batches.append(cur)
    t0 = time.time()
    replies = {}
    for res in Qwen().run.map(batches):
        for r in res:
            replies[r["name"]] = r
    meta = next(iter(replies.values()), {})
    replies["_meta"] = {"wall_s": time.time() - t0, "gpu": meta.get("gpu"), "load_s": meta.get("load_s"),
                        "warm_s": meta.get("warm_s"), "n": len(reqs)}
    (run_p / "replies.json").write_text(json.dumps(replies, indent=1))
    print(json.dumps(replies["_meta"]))
