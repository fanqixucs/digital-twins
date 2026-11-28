"""Our policy: a SmolVLA fine-tuned on the organisers' real-arm dataset (w3joe/reality-check-dataset).

The model predicts ABSOLUTE joint angles (that's what the dataset's `action` holds: the next joint positions
+ the gripper command). The judged API wants joint DELTAS that are added to a commanded target. So each call:

    1. run the model once -> a chunk of absolute targets q_1..q_N (+ gripper)
    2. turn them into moves: delta_k = clip(q_k - target, +-0.05 rad); target += delta_k
    3. return the first ACTIONS_PER_CALL of them as one `action_chunk`

`target` is the arm's commanded joint target. It starts at the step-0 joint positions (the home pose) and we add
exactly what we send, as docs/api.md ("How actions move the arm") describes.

/weights layout (our Hugging Face model repo):
    policy/      the fine-tuned checkpoint (config.json, model.safetensors, policy_*processor*.json, stats)
    smolvlm2/    HuggingFaceTB/SmolVLM2-500M-Video-Instruct (SmolVLA's backbone config + tokenizer), because
                 judging is offline and the checkpoint's config names it by hub id
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from rc_sdk.contract import MAX_JOINT_DELTA
from rc_sdk.policy import Policy

# Must match RENAME in training/modal_train.py: dataset camera -> SmolVLA slot.
CAMERA_SLOTS = {
    "left": "observation.images.camera1",
    "right": "observation.images.camera2",
    "wrist": "observation.images.camera3",
}
ACTIONS_PER_CALL = int(os.environ.get("RC_ACTIONS_PER_CALL", "10"))  # 1..16; fewer = reacts more often, more calls


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _jpeg_chw(payload: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload))) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class RCSmolVLA(Policy):
    def load(self) -> None:
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        root = weights_dir()
        ckpt = root / "policy"
        backbone = root / "smolvlm2"
        if not (ckpt / "config.json").is_file():
            raise RuntimeError(f"{ckpt}/config.json is missing: the HF repo needs the checkpoint under policy/")
        if not (backbone / "config.json").is_file():
            raise RuntimeError(f"{backbone}/config.json is missing: the HF repo needs SmolVLM2 under smolvlm2/")

        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        t0 = time.time()
        config = PreTrainedConfig.from_pretrained(str(ckpt))
        config.device = self.device
        config.vlm_model_name = str(backbone)          # offline: point the backbone at our copy
        self.policy = SmolVLAPolicy.from_pretrained(str(ckpt), config=config)
        self.policy.to(self.device).eval()

        # The saved preprocessor tokenises the instruction with SmolVLM2's tokenizer, named by hub id.
        overrides: dict[str, dict[str, Any]] = {"device_processor": {"device": self.device}}
        pre = json.loads((ckpt / "policy_preprocessor.json").read_text())
        for step in pre.get("steps", []):
            if "tokenizer_name" in step.get("config", {}):
                overrides[step["registry_name"]] = {"tokenizer_name": str(backbone)}
        self.preprocess, self.postprocess = make_pre_post_processors(
            self.policy.config, pretrained_path=str(ckpt), preprocessor_overrides=overrides,
        )
        self._episode = None
        self._target: np.ndarray | None = None
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None
        print(f"[rc] loaded SmolVLA from {ckpt} on {self.device} in {time.time() - t0:.1f}s; "
              f"inputs={list(self.policy.config.input_features)} actions/call={ACTIONS_PER_CALL}", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id, step = obs.get("episode_id"), obs.get("step")
        if self._memo is not None and self._memo[:2] == (episode_id, step):
            return self._memo[2]                           # a repeated request gets the same answer
        if episode_id != self._episode or step == 0:
            self._episode = episode_id
            self._target = np.asarray(obs["proprio"]["joint_pos"], dtype=np.float64)
            self.policy.reset()

        t0 = time.time()
        proprio = obs["proprio"]
        frame: dict[str, Any] = {
            "observation.state": torch.tensor([*proprio["joint_pos"], proprio["gripper"]], dtype=torch.float32),
            "task": obs["instruction"],
        }
        for view, slot in CAMERA_SLOTS.items():
            frame[slot] = _jpeg_chw(obs["images"][view])
        batch = self.preprocess(frame)
        with torch.inference_mode():
            chunk = self.policy.predict_action_chunk(batch)       # [1, T, 7], normalised
            chunk = self.postprocess(chunk)                       # absolute joint angles + gripper
        chunk = chunk.detach().float().cpu().numpy().reshape(-1, chunk.shape[-1])

        actions = []
        for row in chunk[:max(1, min(16, ACTIONS_PER_CALL))]:
            delta = np.clip(row[:6] - self._target, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
            self._target = self._target + delta
            actions.append({"type": "joint_delta", "values": [float(v) for v in delta],
                            "gripper": float(np.clip(row[6], 0.0, 1.0))})
        out = {"type": "action_chunk", "actions": actions}
        if step is not None and step % 100 < len(actions):
            print(f"[rc] step {step}: {len(actions)} actions in {1000 * (time.time() - t0):.0f} ms", flush=True)
        self._memo = (episode_id, step, out)
        return out
