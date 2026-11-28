"""Our policy: a SmolVLA fine-tuned on the organisers' real-arm dataset (w3joe/reality-check-dataset).

The model predicts ABSOLUTE joint angles (that's what the dataset's `action` holds: the next joint positions
+ the gripper command). The judged API wants joint DELTAS that are added to a commanded target. So each call:

    1. run the model once -> a chunk of absolute targets q_1..q_N (+ gripper)
    2. turn them into moves: delta_k = clip(q_k - target, +-0.05 rad); target += delta_k
    3. return at most RC_ACTIONS_PER_CALL of them as one `action_chunk`

The model sees measured joints. The API applies deltas to a hidden commanded target; estimate it from the
acknowledged steps and limit how far its flange can lead the measured arm.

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

try:  # the safety layer lives next to this file; works both as a package and with policy/ on sys.path
    from .safety import cap_target_gap, flange, limit_step, recover_target
except ImportError:  # pragma: no cover
    from safety import cap_target_gap, flange, limit_step, recover_target

# Must match RENAME in training/scripts/modal_train.py: dataset camera -> SmolVLA slot.
CAMERA_SLOTS = {
    "left": "observation.images.camera1",
    "right": "observation.images.camera2",
    "wrist": "observation.images.camera3",
}
DEFAULT_ACTIONS_PER_CALL = 10
INFERENCE_BUDGET_S = 60.0
INFERENCE_P95_S = 0.131
FIRST_CALL_WARMUP_S = 16.0
JOINT_LIMITS = np.array([2 * np.pi, 2 * np.pi, np.deg2rad(160), 2 * np.pi, 2 * np.pi, 2 * np.pi])


def _actions_per_call() -> int:
    try:
        return max(1, min(16, int(os.environ.get("RC_ACTIONS_PER_CALL", DEFAULT_ACTIONS_PER_CALL))))
    except ValueError:
        return DEFAULT_ACTIONS_PER_CALL


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def _jpeg_chw(payload: str) -> torch.Tensor:
    with Image.open(io.BytesIO(base64.b64decode(payload, validate=True)), formats=["JPEG"]) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def _joint_delta(delta, gripper: float) -> dict:
    return {"type": "joint_delta", "values": [float(v) for v in delta], "gripper": gripper}


def _hold_actions(count: int, gripper: float) -> list[dict]:
    return [_joint_delta([0.0] * 6, gripper) for _ in range(count)]


def _make_chunk(predicted: np.ndarray, measured: np.ndarray, limit: int,
                commanded: np.ndarray | None = None, *, gripper: float = 0.0) -> list[dict]:
    if predicted.ndim == 3 and predicted.shape[0] == 1:
        predicted = predicted[0]
    if predicted.ndim != 2 or predicted.shape[1] != 7:
        return []
    target = measured
    commanded = measured if commanded is None else commanded
    measured_flange = flange(measured)
    actions = []
    for row in predicted[:limit]:
        if not np.isfinite(row).all():
            break
        absolute = np.clip(row[:6], -JOINT_LIMITS, JOINT_LIMITS)
        delta = np.clip(absolute - target, -MAX_JOINT_DELTA, MAX_JOINT_DELTA)
        delta, ok = limit_step(commanded, delta)
        if not ok:
            return actions + _hold_actions(limit - len(actions), gripper)
        delta, gap_limited = cap_target_gap(commanded, delta, measured_flange)
        if gap_limited and not np.any(delta):
            return actions + _hold_actions(limit - len(actions), gripper)
        target = target + delta
        commanded = commanded + delta
        gripper = float(np.clip(row[6], 0.0, 1.0))
        actions.append(_joint_delta(delta, gripper))
        if gap_limited:
            return actions + _hold_actions(limit - len(actions), gripper)
    return actions


class RCSmolVLA(Policy):
    def __init__(self) -> None:
        self.actions_per_call = _actions_per_call()
        self._episode = None
        self._gripper = 0.0
        self._memo: tuple[Any, Any, dict[str, Any]] | None = None
        self._last_chunk: tuple[int, np.ndarray, list[dict]] | None = None
        self._inference_spent_s = 0.0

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
        print(f"[rc] loaded SmolVLA from {ckpt} on {self.device} in {time.time() - t0:.1f}s; "
              f"inputs={list(self.policy.config.input_features)} actions/call={self.actions_per_call}", flush=True)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id, step = obs.get("episode_id"), obs.get("step")
        if self._memo is not None and self._memo[:2] == (episode_id, step):
            return self._memo[2]                           # a repeated request gets the same answer
        if episode_id != self._episode or step == 0:
            self._episode = episode_id
            self._gripper = 0.0
            self._last_chunk = None
            self._inference_spent_s = 0.0
            self.policy.reset()

        t0 = time.time()
        joints = self._measured_joints(obs)
        actions = []
        if joints is not None:
            commanded = self._estimated_target(step, joints)
            recovery = recover_target(joints, commanded, MAX_JOINT_DELTA)
            if recovery is not None:
                actions = [_joint_delta(recovery, self._gripper)]
                actions += _hold_actions(self.actions_per_call - 1, self._gripper)
            else:
                actions = self._predict(obs, joints, commanded)
        if not actions:
            actions = _hold_actions(1, self._gripper)
        self._last_chunk = (step, commanded, actions) if type(step) is int and joints is not None else None
        out = {"type": "action_chunk", "actions": actions}
        if type(step) is int and step % 100 < len(actions):
            print(f"[rc] step {step}: {len(actions)} actions in {1000 * (time.time() - t0):.0f} ms", flush=True)
        self._memo = (episode_id, step, out)
        return out

    def _estimated_target(self, step, joints: np.ndarray) -> np.ndarray:
        if type(step) is int and self._last_chunk is not None:
            previous_step, start, actions = self._last_chunk
            applied = step - previous_step
            if 0 < applied <= len(actions):
                return np.clip(start + np.sum([a["values"] for a in actions[:applied]], axis=0),
                               -JOINT_LIMITS, JOINT_LIMITS)
        return joints

    def _measured_joints(self, obs: dict[str, Any]) -> np.ndarray | None:
        try:
            proprio = obs["proprio"]
            gripper = float(proprio["gripper"])
            if not np.isfinite(gripper):
                return None
            self._gripper = float(np.clip(gripper, 0.0, 1.0))
            joints = np.asarray(proprio["joint_pos"], dtype=np.float64)
        except (KeyError, TypeError, ValueError, OverflowError):
            return None
        if joints.shape != (6,) or not np.isfinite(joints).all():
            return None
        return np.clip(joints, -JOINT_LIMITS, JOINT_LIMITS)

    def _predict(self, obs: dict[str, Any], joints: np.ndarray, commanded: np.ndarray) -> list[dict]:
        instruction = obs.get("instruction")
        if not isinstance(instruction, str) or not instruction.strip():
            return []
        allowance = INFERENCE_P95_S
        if self._inference_spent_s == 0.0:
            allowance += FIRST_CALL_WARMUP_S
        if self._inference_spent_s + allowance > INFERENCE_BUDGET_S:
            return _hold_actions(self.actions_per_call, self._gripper)
        start = time.perf_counter()
        frame: dict[str, Any] = {
            "observation.state": torch.tensor([*joints, self._gripper], dtype=torch.float32),
            "task": instruction,
        }
        try:
            for view, slot in CAMERA_SLOTS.items():
                frame[slot] = _jpeg_chw(obs["images"][view])
        except (KeyError, TypeError, ValueError, OSError, Image.DecompressionBombError):
            return []
        try:
            batch = self.preprocess(frame)
            with torch.inference_mode():
                chunk = self.policy.predict_action_chunk(batch)       # [1, T, 7], normalised
                chunk = self.postprocess(chunk)                       # absolute joint angles + gripper
            return _make_chunk(chunk.detach().float().cpu().numpy(), joints, self.actions_per_call, commanded,
                               gripper=self._gripper)
        finally:
            self._inference_spent_s += max(allowance, time.perf_counter() - start)
