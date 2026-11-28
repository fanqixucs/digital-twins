import math
import unittest

import mujoco
import numpy as np

from policy.scripted import twin_fallback as fb
from twin import plan_in_twin, seat_positions
from twin.rc_engine.tasks.tabletop import KIT, Goal, Spawn, TableTask, TabletopEnv, TaskPart
from twin.rcdemo.arm import Arm
from twin.validate import SURVEY_Q, _perceive, _replay

FIXTURE = (0.594, 0.009, -math.pi / 2)


def det(xy, length, width, hole, yaw=0.1):
    return {"xy": list(xy), "axis_yaw": yaw, "head_yaw": yaw, "flat_yaw": 0.2, "length": length, "width": width,
            "hole": hole}


class GoalsTest(unittest.TestCase):
    def test_public_phrasings_read_bolt_to_hole_and_nut_to_pocket(self):
        for text in ("Insert the smaller bolt into the hole that matches its size, then seat the nut in the hex "
                     "pocket that matches its size.",
                     "Seat the nut in its hex pocket and the smaller bolt in its hole.",
                     "Insert the bolt nearer the tray into the hole that matches its size, then seat the nut in the "
                     "hex pocket that matches its size."):
            self.assertEqual(sorted((s, d) for s, d, _ in fb.clauses(text)), [("bolt", "hole"), ("nut", "pocket")])
        self.assertEqual([(s, d) for s, d, _ in fb.clauses("Put the bolt and the washer in the tray.")],
                         [("bolt", "tray"), ("washer", "tray")])

    def test_one_bolt_gets_no_stand_in_decoy(self):
        dets = [det((0.70, -0.15), 0.061, 0.03, 0.0), det((0.87, -0.07), 0.052, 0.05, 0.12)]
        parts, goals = fb.goals_for("Insert the bolt into its hole and the nut into its hex pocket.", dets, FIXTURE)
        self.assertEqual(goals, [("bolt_m16x50", "bore_m16"), ("nut_m30", "hex_m30")])
        self.assertEqual([p["kind"] for p in parts], ["bolt_m16x50", "nut_m30"])

    def test_size_words_pick_the_bolt_and_its_bore(self):
        dets = [det((0.70, -0.15), 0.061, 0.03, 0.0), det((0.70, -0.34), 0.086, 0.042, 0.0)]
        _, goals = fb.goals_for("Insert the larger bolt into its hole.", dets, FIXTURE)
        self.assertEqual(goals, [("bolt_m24x70", "bore_m24")])
        parts, goals = fb.goals_for("Put the smaller bolt in its matching hole.", dets, FIXTURE)
        self.assertEqual(goals, [("bolt_m16x50", "bore_m16")])
        self.assertEqual(parts[1]["kind"], "bolt_m24x70")  # the other bolt stays an obstacle

    def test_already_seated_part_is_declared_and_its_goal_skipped(self):
        bore = seat_positions(FIXTURE)["bore_m16"]
        dets = [det(bore, 0.035, 0.03, 0.0), det((0.87, -0.07), 0.052, 0.05, 0.12)]
        parts, goals = fb.goals_for("Insert the bolt into its hole and the nut into its hex pocket.", dets, FIXTURE)
        self.assertEqual(goals, [("nut_m30", "hex_m30")])

    def test_flip_turns_the_nearest_bolt(self):
        dets = [det((0.70, -0.15), 0.061, 0.03, 0.0, yaw=0.3)]
        parts, _ = fb.goals_for("Put the bolt in its hole.", dets, FIXTURE, flips=[[0.71, -0.15]])
        self.assertAlmostEqual(parts[0]["yaw"], 0.3 - math.pi)


class PlannerGoalsTest(unittest.TestCase):
    """twin_inputs on the goal planner's output (policy.scripted.planner.plan_goals)."""

    def inputs(self, text, dets):
        from policy.scripted import planner
        return fb.twin_inputs(planner.plan_goals(text, dets, FIXTURE), dets, FIXTURE)

    def test_bolt_then_nut_any_sizes_no_decoy(self):
        dets = [det((0.70, -0.15), 0.092, 0.042, 0.0), det((0.87, -0.07), 0.062, 0.06, 0.12)]
        parts, goals = self.inputs("Insert the bolt into the hole that matches its size, then seat the nut in the "
                                   "hex pocket that matches its size.", dets)
        self.assertEqual(goals, [("bolt_m24x70", "bore_m24"), ("nut_m36", "hex_m36")])
        self.assertEqual(len(parts), 2)

    def test_larger_bolt_other_bolt_is_an_obstacle(self):
        dets = [det((0.70, -0.15), 0.115, 0.05, 0.0), det((0.70, -0.34), 0.060, 0.03, 0.0)]
        parts, goals = self.inputs("Insert the larger bolt into the hole that matches its size.", dets)
        self.assertEqual(goals, [("bolt_m30x100", "bore_m30")])
        self.assertEqual([p["kind"] for p in parts], ["bolt_m30x100", "bolt_m16x50"])

    def test_fragments_dropped_and_repeated_kinds_become_clutter(self):
        dets = [det((0.615, -0.304), 0.060, 0.03, 0.0), det((0.613, -0.306), 0.058, 0.03, 0.0),
                det((0.783, -0.247), 0.056, 0.03, 0.0), det((0.601, -0.479), 0.094, 0.04, 0.0)]
        parts, goals = fb.twin_inputs([{"part": dets[0], "seat": "bore_m16", "kind": "bolt", "size": 16}], dets, FIXTURE)
        self.assertEqual(goals, [("bolt_m16x50", "bore_m16")])
        self.assertEqual([p["kind"] for p in parts], ["bolt_m16x50", "clutter", "bolt_m24x70"])

    def test_seated_seat_is_skipped(self):
        bore = seat_positions(FIXTURE)["bore_m16"]
        dets = [det(bore, 0.035, 0.03, 0.0), det((0.87, -0.07), 0.052, 0.05, 0.12)]
        parts, goals = fb.twin_inputs([{"part": dets[0], "seat": "bore_m16", "kind": "bolt", "size": 16},
                                       {"part": dets[1], "seat": "hex_m30", "kind": "nut", "size": 30}], dets, FIXTURE)
        self.assertEqual(goals, [("nut_m30", "hex_m30")])
        self.assertIn("seated", [p["state"] for p in parts])


class TwinFallbackTest(unittest.TestCase):
    def scene(self, parts, goals, seated=()):
        env = TabletopEnv(TableTask("s5", "test", parts, goals))
        self.addCleanup(env.close)
        env.reset(0, {"profile": "nominal"})
        for goal in seated:
            env._set_part(env.data, goal.part, *env.seated_pose(goal))
        mujoco.mj_forward(env.model, env.data)
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        pose, detections = _perceive(env, np.random.default_rng(0), noisy=False)
        return env, pose, detections, arm.last.obs

    def test_plans_around_an_already_seated_bolt(self):
        parts = (TaskPart("bolt", KIT["bolt_m16x50"], Spawn((0.60, -0.40), (0., 0.), 0., 0.)),
                 TaskPart("nut", KIT["nut_m30"], Spawn((0.80, -0.20), (0., 0.), 0., 0.)))
        goals = (Goal("bolt", "bore_m16"), Goal("nut", "hex_m30"))
        env, pose, detections, obs = self.scene(parts, goals, seated=goals[:1])
        detections[0].update(state="seated", seat="bore_m16")
        actions = plan_in_twin(None, pose, detections, obs.joint_pos, obs.gripper, goals=[("nut_m30", "hex_m30")])
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "success")

    def test_flipped_head_fails_and_flip_recovers(self):
        parts = (TaskPart("bolt", KIT["bolt_m16x50"], Spawn((0.62, -0.38), (0., 0.), 0.4, 0.)),)
        goals = (Goal("bolt", "bore_m16"),)
        env, pose, detections, obs = self.scene(parts, goals)
        wrong = [dict(detections[0], yaw=detections[0]["yaw"] + math.pi)]
        actions = plan_in_twin(None, pose, wrong, obs.joint_pos, obs.gripper, goals=[("bolt_m16x50", "bore_m16")])
        if actions:
            self.assertNotEqual(_replay(env, actions)[0], "success")
        env, pose, detections, obs = self.scene(parts, goals)
        self.assertTrue(fb.flip(wrong, detections[0]["xy"]))
        actions = plan_in_twin(None, pose, wrong, obs.joint_pos, obs.gripper, goals=[("bolt_m16x50", "bore_m16")])
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "success")


if __name__ == "__main__":
    unittest.main()


class TwinCheckTest(unittest.TestCase):
    def test_rank_puts_the_seated_candidate_first(self):
        from unittest.mock import patch
        from policy.scripted import twin_check
        verdicts = iter([{"seated": False, "seconds": 0.3, "collisions": ["fixture"], "protective_stop": None},
                         {"seated": True, "seconds": 0.3, "collisions": [], "protective_stop": None}])
        with patch.object(twin_check, "check", lambda plan, scn: next(verdicts)):
            order = twin_check.rank([("a", []), ("b", []), ("c", [])], {"parts": []}, say=lambda m: None)
        self.assertEqual(order, ["b", "a", "c"])

    def test_check_replays_a_hole_skill_plan_in_under_3s(self):
        import numpy as np
        from twin.check import check
        from twin.check_eval import _bolt_det, candidates
        from twin.rcdemo.arm import Arm
        from twin.validate import SURVEY_Q, _pack_env, _perceive
        env = _pack_env("h01_m16_to_bore"); env.render = False
        try:
            env.reset(0)
            arm = Arm(env); arm.joint_move(np.array(SURVEY_Q)); arm.hold(20)
            fixture, parts = _perceive(env, np.random.default_rng(0), False)
            goal = env.task.goals[0]
            plans = candidates(env.target.copy(), _bolt_det(env, goal.part), goal.seat, fixture)
            scene = dict(fixture=fixture, q=env.target.copy(), gripper=1.0, parts=parts,
                         goals=[("bolt_m16x50", goal.seat)])
            v = check(plans[0][1], scene)
        finally:
            env.close()
        self.assertTrue(v["ok"] and v["complete"] and v["seated"])
        self.assertLess(v["seconds"], 3.0)
        self.assertIn("bolt_m16x50", v["final_pose"])
