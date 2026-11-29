"""Generic placement for goal-copy targets: pick a part top-down, carry it over a goal pose, turn it to the goal yaw,
lower it to just above the goal height, release, retreat to the survey pose.

Used for seats without a dedicated skill (a washer lying over a bore, a seat a teammate has not covered yet). The pick
is the tray path's (`ScriptedTray._plan_pick`: fingers across a bolt's axis, washers / nuts at any heading, grasp
checked from the gripper reading); the place lowers onto the seat face instead of dropping into the tray.

Entry: `run(policy, goal, obs, joints)` with goal = {part, seat, kind, size[, goal_xy, goal_yaw, goal_z]}; queues
motion on the policy and sets policy.phase = "skill", policy.skill = the runner (an object with step()).
"""
from __future__ import annotations

import math

import numpy as np

from . import geom, ik, motion, perception, planner

CARRY_Z = 0.15
HELD = (0.12, 0.92)
MAX_ATTEMPTS = 3
OPEN_STEPS = 10
# gripperframe height above the part's underside when grasped (policy GRASP_Z / GRASP_Z_WASHER minus the table)
GRASP_DZ = {"bolt": -0.0473 + 0.187, "washer": -0.054 + 0.187, "nut": -0.054 + 0.187}
RELEASE_GAP = 0.004      # drop the last few millimetres (a part pressed onto the face is a contact force)
SLOW = 0.004             # m per Cartesian sub-step for the final descent


class PlacePose:
    def __init__(self, policy, goal: dict):
        self.p, self.goal = policy, goal
        self.state = "pick"
        self.attempts = 0

    def say(self, msg):
        self.p._say(f"place-pose: {msg}")

    def _goal_pose(self):
        g = self.goal
        if "goal_xy" in g:
            return g["goal_xy"][0], g["goal_xy"][1], g.get("goal_z", -0.072), g.get("goal_yaw")
        x, y, top = planner.seat_world(self.p.fixture, g["seat"])
        return x, y, top, None

    def start(self, obs, joints) -> bool:
        p = self.p
        p.target = self.goal["part"]
        if not p._plan_pick(joints):
            self.say("no pick plan; declining")
            p.queue.clear()
            return False
        p.attempts += 1
        self.attempts += 1
        p.skill, p.phase = self, "skill"
        self.state = "check"
        return True

    def _to_survey(self):
        p = self.p
        p._push(motion.joint_path(p._last_q(), perception.SURVEY_Q), 1.0); p._hold(6, 1.0)

    def on_refused(self):
        self.say("a step was refused; back to the survey")
        self.p.skill = None
        self.p.phase = "survey"

    def step(self, obs, joints, grip):
        p = self.p
        if self.state == "check":
            if not (HELD[0] < grip < HELD[1]):
                self.say(f"grasp missed (gripper {grip:.2f}), attempt {self.attempts}/{MAX_ATTEMPTS}")
                p.blocked = grip >= HELD[1]
                p.missed.append(list(self.goal["part"]["xy"]))
                self._to_survey()
                p.skill = None
                p.phase = "survey" if p.attempts < MAX_ATTEMPTS else "done"
                return
            p.blocked = False
            if not self._plan_place():
                self.say("place plan failed; releasing where it is")
                p._hold(OPEN_STEPS, 1.0)
                self._to_survey()
                p.skill, p.phase = None, "done"
                return
            self.state = "placed"
        elif self.state == "placed":
            p.placed += 1
            p.attempts = 0
            self.say(f"{self.goal['kind']} released over {self.goal['seat']}")
            self._to_survey()
            p.skill, p.phase = None, "survey"

    def _plan_place(self) -> bool:
        p = self.p
        x, y, z_face, yaw = self._goal_pose()
        kind = self.goal.get("kind", "bolt")
        q = p._last_q()
        R0 = getattr(p, "grasp_R", None)
        if R0 is None:
            R0 = geom.gripperframe(q)[:3, :3]
        up = motion.cart_path(q, list(geom.gripperframe(q)[:2, 3]) + [CARRY_Z], R0)
        if up is None:
            return False
        p._push(up, 0.0)
        # the gripper is symmetric about its approach axis; a washer is round: keep the current heading then
        cur = math.atan2(R0[1, 1], R0[0, 1])
        if yaw is None or kind == "washer":
            yaw = cur
        else:
            yaw = min((yaw, yaw + math.pi), key=lambda v: abs((v - cur + math.pi) % (2 * math.pi) - math.pi))
        R = ik.rot_topdown(yaw)
        a = motion.move_to(p._last_q(), [x, y, CARRY_Z], R)
        if a is None:
            return False
        p._push(a, 0.0)
        z_rel = z_face + GRASP_DZ.get(kind, GRASP_DZ["bolt"]) + RELEASE_GAP
        mid = motion.cart_path(p._last_q(), [x, y, max(z_rel + 0.04, z_rel)], R)
        if mid is None:
            return False
        p._push(mid, 0.0)
        b = motion.cart_path(p._last_q(), [x, y, z_rel], R, step=SLOW)
        if b is None:
            return False
        p._push(b, 0.0); p._hold(4, 0.0); p._hold(OPEN_STEPS, 1.0)
        r = motion.cart_path(p._last_q(), [x, y, CARRY_Z], R)
        if r is not None:
            p._push(r, 1.0)
        return True


def run(policy, goal: dict, obs, joints) -> bool:
    return PlacePose(policy, goal).start(obs, joints)
