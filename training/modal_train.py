"""
Reality Check: fine-tune SmolVLA on the organisers' real-arm dataset, on a rented Modal GPU.

Run from this folder:
    modal run modal_train.py::inspect_data                       # no GPU: prints the dataset's features
    modal run modal_train.py::train --tag smoke --steps 20 --save-freq 20          # ~5 min smoke test

Staged training (each stage continues from the previous one's last checkpoint, so nothing is wasted):
    modal run --detach modal_train.py::train --tag stage1 --steps 1500 --save-freq 500
    modal run --detach modal_train.py::train --tag stage2 --steps 3000 --init-from stage1

What it trains:
    dataset  w3joe/reality-check-dataset @ v3.0 (90 real UR12e episodes, 20 Hz, cameras left/right/wrist)
    model    lerobot/smolvla_base, with LeRobot 0.7.0 (the same version as the judging image)
    action   7 numbers: the NEXT ABSOLUTE joint angles (6) + the gripper command, as the dataset stores them.
             Our policy wrapper turns them into joint deltas at inference (target minus current target, clipped
             to 0.05 rad), so the dataset doesn't need converting first.

Checkpoints land on the Modal Volume "reality-check" under train/<tag>/checkpoints/<step>/pretrained_model.
"""

import json
import os
import subprocess
from pathlib import Path

import modal

LEROBOT_VERSION = "0.7.0"      # = the judging image (runtime/locks/requirements.amd64.txt)
VOL_PATH = "/vol"
DATASET = "w3joe/reality-check-dataset"
DATASET_REVISION = "v3.0"
# Training GPU. The smoke run was GPU-bound (~0.9 s/step on an A10), so a faster chip = faster training.
# Override per run: RC_GPU=A10 modal run ...   (H100 ~$3.95/h, A10 ~$1.10/h)
GPU = os.environ.get("RC_GPU", "H100")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libgl1", "libglib2.0-0")
    .uv_pip_install(f"lerobot[smolvla,dataset,training]=={LEROBOT_VERSION}")
    .env({
        "HF_HOME": f"{VOL_PATH}/hf",              # downloads cached on the Volume, so only once
        "HF_LEROBOT_HOME": f"{VOL_PATH}/lerobot",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

app = modal.App("reality-check-train", image=image)
volume = modal.Volume.from_name("reality-check", create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface")  # holds HF_TOKEN; never printed

# smolvla_base names its three camera slots camera1..3; the dataset says left/right/wrist.
# A wrong map doesn't crash anything: the robot just flails. Keep this identical in the policy wrapper.
RENAME = {
    "observation.images.left": "observation.images.camera1",
    "observation.images.right": "observation.images.camera2",
    "observation.images.wrist": "observation.images.camera3",
}

# What the model really learns from (from the dataset's meta/info.json). Fine-tuning from smolvla_base saves
# the BASE model's labels (6-number state) into each checkpoint; _fix_features rewrites them to these.
FEATURES_IN = {
    "observation.state": {"type": "STATE", "shape": [7]},
    "observation.images.camera1": {"type": "VISUAL", "shape": [3, 360, 640]},
    "observation.images.camera2": {"type": "VISUAL", "shape": [3, 360, 640]},
    "observation.images.camera3": {"type": "VISUAL", "shape": [3, 360, 640]},
}
FEATURES_OUT = {"action": {"type": "ACTION", "shape": [7]}}


@app.function(volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=20 * 60, cpu=2.0, memory=8192)
def inspect_data():
    """No GPU. Loads the dataset the way training will and prints what the model will see."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(DATASET, revision=DATASET_REVISION)
    print(f"episodes={ds.num_episodes} frames={ds.num_frames} fps={ds.fps}")
    for k, v in ds.features.items():
        print(f"  {k}: {v.get('dtype')} {v.get('shape')}")
    s = ds[0]
    print("task:", s["task"])
    for k, v in s.items():
        if hasattr(v, "shape"):
            print(f"  sample {k}: {tuple(v.shape)}")
    volume.commit()


@app.function(
    gpu=GPU, cpu=8.0, memory=32768,
    volumes={VOL_PATH: volume}, secrets=[hf_secret], timeout=6 * 60 * 60,
)
def train(
    tag: str,
    steps: int = 6000,
    batch_size: int = 32,
    save_freq: int = 1000,
    log_freq: int = 50,
    warmup_steps: int = 200,
    augment: bool = True,
    init_from: str = "",          # tag of an earlier run: start from its last checkpoint instead of smolvla_base
):
    out_dir = f"{VOL_PATH}/train/{tag}"
    start = "lerobot/smolvla_base"
    if init_from:
        start = f"{VOL_PATH}/train/{init_from}/checkpoints/last/pretrained_model"
        if not Path(start, "config.json").is_file():
            raise FileNotFoundError(f"no checkpoint at {start}")
    print(f"Starting weights: {start}", flush=True)
    cmd = [
        "lerobot-train",
        f"--policy.path={start}",
        "--policy.push_to_hub=false",
        "--policy.device=cuda",
        f"--dataset.repo_id={DATASET}",
        f"--dataset.revision={DATASET_REVISION}",
        "--dataset.video_backend=torchcodec",
        # Colour/brightness/crop jitter: the data is real camera footage but judging renders in sim,
        # so anything that stops the model memorising exact pixels helps.
        f"--dataset.image_transforms.enable={'true' if augment else 'false'}",
        f"--rename_map={json.dumps(RENAME)}",
        f"--steps={steps}",
        f"--batch_size={batch_size}",
        f"--save_freq={save_freq}",
        f"--log_freq={log_freq}",
        f"--policy.scheduler_warmup_steps={warmup_steps}",
        f"--policy.scheduler_decay_steps={steps}",   # the default (30k) never decays on a short run
        "--num_workers=6",
        "--seed=1000",
        f"--output_dir={out_dir}",
        f"--job_name={tag}",
    ]
    print("Running:\n  " + " \\\n    ".join(cmd), flush=True)
    try:
        subprocess.run(cmd, check=True)
    finally:
        volume.commit()   # keep whatever checkpoints exist, even if the run fails
    _fix_all_checkpoints(out_dir)


def _fix_features(model_dir: Path) -> None:
    cfg_path = model_dir / "config.json"
    cfg = json.loads(cfg_path.read_text())
    print(f"  before: input={ {k: v['shape'] for k, v in cfg.get('input_features', {}).items()} } "
          f"output={ {k: v['shape'] for k, v in cfg.get('output_features', {}).items()} }")
    cfg["input_features"] = FEATURES_IN
    cfg["output_features"] = FEATURES_OUT
    cfg_path.write_text(json.dumps(cfg, indent=4))

    pre_path = model_dir / "policy_preprocessor.json"
    if pre_path.exists():
        pre = json.loads(pre_path.read_text())
        for step in pre.get("steps", []):
            if step.get("config", {}).get("features") is not None:
                step["config"]["features"] = {**FEATURES_IN, **FEATURES_OUT}
        pre_path.write_text(json.dumps(pre, indent=4))


def _fix_all_checkpoints(train_dir: str) -> None:
    ckpts = sorted(Path(train_dir, "checkpoints").glob("*/pretrained_model"))
    for model_dir in ckpts:
        _fix_features(model_dir)
        print(f"Fixed feature labels in {model_dir}")
    print(f"Checkpoints: {[p.parent.name for p in ckpts]}")
    volume.commit()


@app.function(volumes={VOL_PATH: volume}, timeout=10 * 60)
def fix_checkpoints(tag: str):
    _fix_all_checkpoints(f"{VOL_PATH}/train/{tag}")
