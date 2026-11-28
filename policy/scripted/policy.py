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


def _kinds(text: str) -> list[str]:
    """Part kinds named in the instruction, in the order they appear."""
    found = []
    for word, kind in (("washer", "washer"), ("nut", "nut"), ("bolt", "bolt"), ("screw", "bolt")):
        i = text.find(word)
        if i >= 0:
            found.append((i, kind))
    return [k for _, k in sorted(found)] or ["bolt"]


def _is_ring(d):
    return d["hole"] > 0.27 and 0.045 < d["length"] < 0.08


def _is_nut(d):
    return 0.03 < d["hole"] <= 0.27 and 0.03 < d["length"] < 0.075


def _is_bolt(d):
    return d["hole"] <= 0.05 and (d["length"] > 0.05 or d["length"] > 1.5 * d["width"])


def choose_target(dets: list[dict], instruction: str, kind: str | None = None, tray_xy=None) -> dict | None:
    """The part the instruction asks for, among the detections."""
    if not dets:
        return None
    text = (instruction or "").lower()
    kind = kind or _kinds(text)[0]
    pool = {"washer": [d for d in dets if _is_ring(d)], "nut": [d for d in dets if _is_nut(d)],
            "bolt": [d for d in dets if _is_bolt(d)]}[kind]
    if not pool:   # fall back on size alone
        pool = [d for d in dets if (0.045 < d["length"] < 0.08)] if kind != "bolt" else dets
    if not pool:
        return None
    if tray_xy is not None and ("nearer" in text or "closer" in text or "nearest" in text):
        return min(pool, key=lambda d: math.hypot(d["xy"][0] - tray_xy[0], d["xy"][1] - tray_xy[1]))
    if tray_xy is not None and ("farther" in text or "further" in text):
        return max(pool, key=lambda d: math.hypot(d["xy"][0] - tray_xy[0], d["xy"][1] - tray_xy[1]))
    if any(w in text for w in ("smaller", "shorter", "smallest", "shortest", "small ")):
        return min(pool, key=lambda d: d["length"])
    return max(pool, key=lambda d: d["length"])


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
        self.todo = None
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
        z = GRASP_Z_WASHER if t["hole"] > 0.27 or (t["hole"] > 0.03 and t["length"] < 0.08) else GRASP_Z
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

    def _tray_xy(self):
        if self.fixture is None:
            return None
        fx, fy, fyaw = self.fixture
        lx, ly = geom.G()["seats_in_fixture_frame"]["tray"]["local_xy"]
        c, s = math.cos(fyaw), math.sin(fyaw)
        return fx + c * lx - s * ly, fy + s * lx + c * ly

    def _plan_place(self) -> bool:
        fx, fy, fyaw = self.fixture
        tx, ty = self._tray_xy()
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
            text = (obs.get("instruction") or "").lower()
            if "tray" not in text:
                self._say(f"not a tray task ({text[:60]!r}); holding still"); self.phase = "done"; return
            if self.todo is None:
                self.todo = _kinds(text)
            if not self.todo:
                self.phase = "done"; return
            dets = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints)
            self.target = choose_target(dets, text, self.todo[0], self._tray_xy())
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
                self.todo.pop(0); self.attempts = 0; self.blocked = False
                if self.todo:                         # e.g. "the bolt and the washer": back to the survey for the next one
                    self._push(motion.joint_path(self._last_q(), perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
                    self.phase = "survey"
                else:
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
