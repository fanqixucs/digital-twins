"""Camera-based scripted policy (v1: the tray task).

Each episode:  home --(fit fixture from the wrist camera)--> survey pose --(detect parts top-down)--> pick the target
from the instruction --> approach, descend, close --> check the grasp from the gripper reading (re-survey and retry
if it missed) --> lift, carry over the tray, lower, open, retreat.

Motion is planned as absolute joint targets (one per 20 Hz step) and sent as joint deltas from our own copy of the
commanded target, through the safety layer (flange speed cap, safety box, J1/J3 ranges).
"""
from __future__ import annotations

import base64
import io
import math
import time
from collections import deque
from typing import Any

import numpy as np
from PIL import Image

from rc_sdk.policy import Policy

from . import geom, ik, motion, perception

try:
    from ..safety import limit_step
except ImportError:  # pragma: no cover
    from policy.safety import limit_step

GRASP_Z = -0.0473      # gripperframe height (base frame) for lying bolts: measured from 258 successful sim demos
GRASP_Z_WASHER = -0.054  # a 5 mm washer needs the pads lower (engine test: holds from -0.052 down)
GRASP_Z_HIGH = -0.010  # retry height when the fingers were blocked (standing bolt: grasp near its top)
CARRY_Z = 0.15         # transfers well above the fixture top (-0.072)
RELEASE_Z = 0.02       # over the tray
CLOSE_STEPS, OPEN_STEPS = 14, 10
HELD = (0.12, 0.92)    # proprio gripper after closing: ~0.07 = closed on nothing, 1.0 = never closed
SETTLE_STEPS = 6       # let the arm (which lags its command ~1 step) reach the bottom before closing
MAX_ATTEMPTS = 3
CHUNK = 16


def _rgb(b64: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        return np.asarray(im.convert("RGB"))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tool_yaw(q) -> float:
    R = geom.gripperframe(q)[:3, :3]
    return math.atan2(R[1, 1], R[0, 1])     # heading of the finger-open axis (y)


def _near(yaw: float, ref: float) -> float:
    """The gripper is symmetric: yaw and yaw + pi grasp the same way. Pick the one nearer ref (less wrist turning)."""
    return min((yaw, yaw + math.pi), key=lambda v: abs(_wrap(v - ref)))


def choose_target(dets: list[dict], instruction: str) -> dict | None:
    if not dets:
        return None
    text = (instruction or "").lower()
    if "washer" in text:
        rings = [d for d in dets if d["hole"] > 0.15 and 0.045 < d["length"] < 0.08]
        pool = rings or [d for d in dets if 0.045 < d["length"] < 0.08] or dets
        return min(pool, key=lambda d: abs(d["length"] - 0.06))
    return max(dets, key=lambda d: d["length"])   # the bolt: the longest blob (clutter nuts are <= ~4 cm)


class ScriptedTray(Policy):
    def __init__(self) -> None:
        self._reset(None)

    def _reset(self, episode) -> None:
        self.episode = episode
        self.queue: deque = deque()
        self.cmd: np.ndarray | None = None
        self.gripper = 1.0
        self.phase = "start"
        self.fixture = None
        self.target = None
        self.attempts = 0
        self.blocked = False
        self.memo = None
        self.log: list[str] = []

    def load(self) -> None:
        geom.G()                       # read geometry.json once
        perception._robot_mask()

    # ---------------------------------------------------------------- helpers
    def _say(self, msg: str) -> None:
        print(f"[scripted] {msg}", flush=True)

    def _push(self, qs, gripper=None) -> None:
        g = self.gripper if gripper is None else gripper
        for q in qs:
            self.queue.append((np.asarray(q, float), g))
        if gripper is not None:
            self.gripper = gripper

    def _hold(self, n: int, gripper=None) -> None:
        q = self.queue[-1][0] if self.queue else self.cmd
        self._push([q] * n, gripper)

    def _last_q(self):
        return self.queue[-1][0] if self.queue else self.cmd

    def _emit(self) -> dict:
        actions = []
        while self.queue and len(actions) < CHUNK:
            q, g = self.queue.popleft()
            delta = np.clip(q - self.cmd, -0.05, 0.05)
            delta, ok = limit_step(self.cmd, delta)
            if not ok:
                self._say("safety layer refused a step; holding")
                self.queue.clear()
                break
            self.cmd = self.cmd + delta
            actions.append({"type": "joint_delta", "values": [float(v) for v in delta], "gripper": float(g)})
        if not actions:
            actions = [{"type": "joint_delta", "values": [0.0] * 6, "gripper": float(self.gripper)}]
        return {"type": "action_chunk", "actions": actions}

    # ---------------------------------------------------------------- phases
    def _plan_pick(self, joints) -> bool:
        t = self.target
        yaw0 = _tool_yaw(self._last_q())
        if "hole" in t and t["hole"] > 0.15:      # washer: any heading
            yaw = _near(yaw0, yaw0)
        else:                                      # bolt: fingers across its long axis
            yaw = _near(t["axis_yaw"] + math.pi / 2, yaw0)
        R = ik.rot_topdown(yaw)
        x, y = t["xy"]
        z = GRASP_Z_WASHER if t["hole"] > 0.15 else GRASP_Z
        if self.blocked:                           # last try never closed: something (a standing bolt) was in the way
            z = GRASP_Z_HIGH
        q = self._last_q()
        a = motion.move_to(q, [x, y, CARRY_Z], R)
        if a is None:
            return False
        b = motion.cart_path(a[-1], [x, y, z], R)
        if b is None:
            return False
        self._push(a, 1.0); self._push(b, 1.0); self._hold(SETTLE_STEPS, 1.0); self._hold(CLOSE_STEPS, 0.0)
        c = motion.cart_path(self._last_q(), [x, y, z + 0.06], R)
        if c is None:
            return False
        self._push(c, 0.0); self._hold(3, 0.0)
        self.grasp_R = R
        return True

    def _plan_place(self) -> bool:
        fx, fy, fyaw = self.fixture
        lx, ly = geom.G()["seats_in_fixture_frame"]["tray"]["local_xy"]
        c, s = math.cos(fyaw), math.sin(fyaw)
        tx, ty = fx + c * lx - s * ly, fy + s * lx + c * ly
        yaw = _near(fyaw, _tool_yaw(self._last_q()))       # bolt axis along the tray's long side
        R = ik.rot_topdown(yaw)
        q = self._last_q()
        up = motion.cart_path(q, list(geom.gripperframe(q)[:2, 3]) + [CARRY_Z], self.grasp_R)
        if up is None:
            return False
        self._push(up, 0.0)
        a = motion.move_to(self._last_q(), [tx, ty, CARRY_Z], R)
        if a is None:
            return False
        self._push(a, 0.0)
        b = motion.cart_path(self._last_q(), [tx, ty, RELEASE_Z], R)
        if b is None:
            return False
        self._push(b, 0.0); self._hold(OPEN_STEPS, 1.0)
        r = motion.cart_path(self._last_q(), [tx, ty, CARRY_Z], R)
        if r is not None:
            self._push(r, 1.0)
        return True

    def _step(self, obs) -> None:
        joints = np.asarray(obs["proprio"]["joint_pos"], float)
        grip = float(obs["proprio"]["gripper"])
        if self.phase == "start":
            t0 = time.time()
            (x, y, yaw), score = perception.fit_fixture(_rgb(obs["images"]["wrist"]), joints)
            self.fixture = (x, y, yaw)
            self._say(f"fixture at ({x:.3f}, {y:.3f}) yaw {math.degrees(yaw):.1f} deg (fit {score:.3f}, {time.time()-t0:.1f}s)")
            self._push(motion.joint_path(self.cmd, perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
            self.phase = "survey"
        elif self.phase == "survey":
            if np.abs(joints - np.asarray(perception.SURVEY_Q)).max() > 0.01:
                self._hold(4); return
            dets = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints)
            self.target = choose_target(dets, obs.get("instruction", ""))
            self._say(f"survey: {len(dets)} parts; target {None if self.target is None else {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.target.items() if k in ('xy', 'length', 'width', 'hole')}}")
            if self.target is None or not self._plan_pick(joints):
                self._say("no target / no plan; holding"); self.phase = "done"; return
            self.attempts += 1
            self.phase = "check"
        elif self.phase == "check":
            if HELD[0] < grip < HELD[1]:
                self._say(f"grasp ok (gripper {grip:.2f}); placing")
                if not self._plan_place():
                    self._say("place plan failed"); self.phase = "done"; return
                self.phase = "done"
            else:
                self._say(f"grasp missed (gripper {grip:.2f}); attempt {self.attempts}/{MAX_ATTEMPTS}")
                self.blocked = grip >= HELD[1]
                self._push(motion.joint_path(self._last_q(), perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
                self.phase = "survey" if self.attempts < MAX_ATTEMPTS else "done"
        else:
            self._hold(CHUNK)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id, step = obs.get("episode_id"), obs.get("step")
        if self.memo is not None and self.memo[:2] == (episode_id, step):
            return self.memo[2]
        if episode_id != self.episode or step == 0:
            self._reset(episode_id)
            self.cmd = np.asarray(obs["proprio"]["joint_pos"], float)
        if not self.queue:
            try:
                self._step(obs)
            except Exception as exc:  # never crash the episode
                self._say(f"error in {self.phase}: {exc!r}"); self.phase = "done"; self.queue.clear()
        out = self._emit()
        self.memo = (episode_id, step, out)
        return out
