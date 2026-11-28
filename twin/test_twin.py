import math
import subprocess
import sys
import unittest
from time import monotonic
import unittest.mock
from unittest.mock import patch

import mujoco
import numpy as np

from policy.scripted import policy as scripted
from twin import EMPTY_GRIPPER, plan_in_twin
from twin.planner import _EmptyGrasp, _TwinArm, _goal_task, _initialise
from twin.rc_engine.tasks import make_env
from twin.rc_engine.tasks.fixture import FixturePose
from twin.rc_engine.tasks.tabletop import KIT, Decoy, Goal, Spawn, TableTask, TabletopEnv, TaskPart
from twin.rcdemo.arm import Arm
from twin.validate import SURVEY_Q, _perceive, _replay


class PolicyDispatchTest(unittest.TestCase):
    def survey(self, instruction):
        policy = scripted.ScriptedTray()
        policy.phase = "survey"
        policy.cmd = np.asarray(scripted.perception.SURVEY_Q)
        obs = {"instruction": instruction, "proprio": {"joint_pos": policy.cmd, "gripper": 1.0}, "images": {"wrist": ""}}
        return policy, obs

    def run_survey(self, instruction, goals):
        policy, obs = self.survey(instruction)
        with patch.object(scripted, "_rgb"), patch.object(scripted.perception, "detect_parts", return_value=[]), \
                patch.object(scripted.planner, "plan_goals", return_value=goals), \
                patch.object(policy, "_plan_fixture") as fixture, patch.object(policy, "_plan_pick", return_value=True):
            policy._step(obs)
        return policy, obs, fixture

    def test_seat_without_skill_hands_the_planner_goals_to_the_twin(self):
        goals = [{"part": {"xy": [0.7, -0.2]}, "seat": "bore_m24", "kind": "bolt", "size": 24},
                 {"part": {"xy": [0.8, -0.1]}, "seat": "hex_m36", "kind": "nut", "size": 36}]
        with patch.dict(scripted.ScriptedTray.SEAT_SKILLS, clear=True):
            policy, obs, fixture = self.run_survey("Insert the bolt nearer the tray into the hole that matches its "
                                                   "size, then seat the nut in the hex pocket that matches its size.", goals)
        fixture.assert_called_once_with(obs, policy.cmd, goals)

    def test_registered_seat_skill_runs_instead_of_the_twin(self):
        skill = unittest.mock.Mock()
        goals = [{"part": {"xy": [0.8, -0.1]}, "seat": "hex_m30", "kind": "nut", "size": 30}]
        with patch.dict(scripted.ScriptedTray.SEAT_SKILLS, {"hex_m30": skill}):
            policy, obs, fixture = self.run_survey("Seat the nut in its hex pocket.", goals)
        skill.assert_called_once()
        fixture.assert_not_called()

    def test_seat_skill_out_of_tries_hands_the_seat_to_the_twin(self):
        goals = [{"part": {"xy": [0.7, -0.2]}, "seat": "bore_m24", "kind": "bolt", "size": 24}]
        def gives_up(policy, *_):
            policy.phase = "done"; return True
        skill = unittest.mock.Mock(side_effect=gives_up)
        with patch.dict(scripted.ScriptedTray.SEAT_SKILLS, {"bore_m24": skill}):
            policy, obs, fixture = self.run_survey("Insert the bolt into its hole.", goals)
        skill.assert_called_once()
        fixture.assert_called_once_with(obs, policy.cmd, goals)
        self.assertEqual(policy.gave_up, {"bore_m24"})

    def test_tray_destination_still_uses_tray_policy(self):
        policy, _, fixture = self.run_survey("Place the bolt in the tray.", [{"part": {"xy": [0.7, -0.2]}, "seat": "tray", "kind": "bolt", "size": 30}])
        self.assertEqual(policy.phase, "check")
        fixture.assert_not_called()

    def test_manifest_policy_loads_without_mujoco(self):
        subprocess.run(
            [sys.executable, "-c", """
import importlib, json, sys
sys.modules["mujoco"] = None
with open("manifest.json") as manifest:
    module_name, class_name = json.load(manifest)["entry_point"].split(":")
module = importlib.import_module(module_name)
getattr(module, class_name)().load()
assert module.plan_in_twin is None
"""],
            check=True,
        )

    def test_policy_loads_with_malformed_twin_fixture_spec(self):
        subprocess.run(
            [sys.executable, "-c", """
from pathlib import Path
import unittest.mock
from unittest.mock import patch

read_text = Path.read_text
malformed_spec_read = False

def read_with_bad_fixture_spec(path, *args, **kwargs):
    global malformed_spec_read
    if path.name == "fixture_v3.json":
        malformed_spec_read = True
        return "{invalid JSON"
    return read_text(path, *args, **kwargs)

with patch.object(Path, "read_text", read_with_bad_fixture_spec):
    from policy.scripted import policy
assert malformed_spec_read
assert policy.plan_in_twin is None
policy.ScriptedTray().load()
"""],
            check=True,
        )


class TwinTest(unittest.TestCase):
    def setUp(self):
        self.env = make_env("bolt_to_tray")
        self.addCleanup(self.env.close)

    def test_reconstructs_fixture_and_standing_bolt(self):
        env = self.env
        fixture = FixturePose(0.61, 0.015, -1.63)
        xy = np.array([0.70, -0.28])
        with patch.object(mujoco, "Renderer", side_effect=AssertionError("unexpected render")):
            _initialise(env, 0, fixture, [(xy, 0.3, "standing")], [], np.array(SURVEY_Q), 0.97)
        self.assertEqual(env.seats["tray"].pose, fixture)
        np.testing.assert_allclose(env.data.mocap_pos[env.fixture_mocap], (fixture.x, fixture.y, 0.0))
        np.testing.assert_allclose(env.data.mocap_quat[env.fixture_mocap], fixture.quat())
        np.testing.assert_allclose(env.target, SURVEY_Q, atol=1e-6)
        np.testing.assert_allclose(env.data.qpos[:6], SURVEY_Q, atol=0.002)
        pos, rot = env.part_pose("bolt")
        np.testing.assert_allclose(pos[:2], xy, atol=0.001)
        self.assertLess(rot[2, 0], -math.cos(math.radians(5)))

    def test_empty_close_does_not_return_lift(self):
        env = self.env
        env.reset(1)
        arm = _TwinArm(env, monotonic() + 5, 1.0)
        with self.assertRaises(_EmptyGrasp):
            arm.close_on_part()
        self.assertLessEqual(arm.last.obs.gripper, EMPTY_GRIPPER)
        self.assertEqual(arm.actions, [([0.0] * 6, 0.0)] * 12)

    def test_rejects_ambiguous_or_invalid_inputs(self):
        part = {"kind": "washer_m33", "xy": [0.70, -0.28], "yaw": 0.0, "state": "lying"}
        self.assertIsNone(plan_in_twin("bolt_to_tray", (0.61, 0.015, -1.63), [part, part], SURVEY_Q, 1.0))
        self.assertIsNone(plan_in_twin("bolt_to_tray", (0.61, 0.015, -1.63), [part], SURVEY_Q, float("nan")))

    def test_deadline_returns_verified_fixture_prefix(self):
        env = make_env("bolt_and_nut_to_fixture")
        self.addCleanup(env.close)
        env.reset(11)
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        obs = arm.last.obs
        pose, parts = _perceive(env, np.random.default_rng(11), noisy=False)
        now = 0.0
        checkpoint = _TwinArm.checkpoint_placement

        def expire_after_placement(twin_arm):
            nonlocal now
            checkpoint(twin_arm)
            if twin_arm.placements:
                now = 8.0

        with patch("twin.planner.monotonic", side_effect=lambda: now), patch.object(
            _TwinArm, "checkpoint_placement", expire_after_placement
        ):
            actions = plan_in_twin(env.task.task_id, pose, parts, obs.joint_pos, obs.gripper)
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "partial")

    def test_fixture_can_use_a_true_m30_decoy_model(self):
        env = make_env("bolt_and_nut_to_fixture", decoy_kind="bolt_m30x100")
        self.addCleanup(env.close)
        self.assertEqual(env.task.part("large_bolt").part.part_id, "bolt_m30x100")
        self.assertEqual({goal.part: goal.seat for goal in env.task.goals},
                         {"small_bolt": "bore_m16", "nut": "hex_m30"})

    def test_fixture_realigns_bolt_after_transfer(self):
        env = make_env("bolt_and_nut_to_fixture")
        self.addCleanup(env.close)
        env.reset(11)
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        obs = arm.last.obs
        pose, parts = _perceive(env, np.random.default_rng(11), noisy=False)
        actions = plan_in_twin(env.task.task_id, pose, parts, obs.joint_pos, obs.gripper)
        self.assertTrue(actions)
        state, peak = _replay(env, actions)
        self.assertEqual(state, "success")
        self.assertLessEqual(peak, 0.45)

    def test_fixture_preset_replays_without_a_decoy_detection(self):
        env = make_env("bolt_and_nut_to_fixture")
        self.addCleanup(env.close)
        env.reset(11)
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        obs = arm.last.obs
        pose, detections = _perceive(env, np.random.default_rng(11), noisy=False)
        detections = [part for part in detections if part["kind"] != "bolt_m24x70"]
        actions = plan_in_twin(env.task.task_id, pose, detections, obs.joint_pos, obs.gripper)
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "success")

    def test_leaning_bolt_miss_can_return_verified_nut_placement(self):
        env = make_env("bolt_and_nut_to_fixture")
        self.addCleanup(env.close)
        env.reset(8)
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        pose, detections = _perceive(env, np.random.default_rng(8), noisy=False)
        obs = arm.last.obs
        self.assertEqual(detections[0]["state"], "unknown")
        with patch("twin.rcdemo.fixture._sweep_leaning_bolt", return_value=False):
            actions = plan_in_twin(env.task.task_id, pose, detections, obs.joint_pos, obs.gripper)
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "partial")
        self.assertEqual([g.goal.seat for g in env.last_eval.goals if g.met], ["hex_m30"])

    def test_fixture_sweeps_and_seats_leaning_bolt(self):
        env = make_env("bolt_and_nut_to_fixture")
        self.addCleanup(env.close)
        env.reset(8)
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        pose, detections = _perceive(env, np.random.default_rng(8), noisy=False)
        obs = arm.last.obs
        self.assertEqual(detections[0]["state"], "unknown")
        actions = plan_in_twin(env.task.task_id, pose, detections, obs.joint_pos, obs.gripper)
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "success")

    def test_explicit_goals_match_stock_seats_and_leave_decoys(self):
        matches = [("bolt_m16x50", "bore_m16"), ("bolt_m24x70", "bore_m24"), ("bolt_m30x100", "bore_m30"),
                   ("nut_m24", "hex_m24"), ("nut_m30", "hex_m30"), ("nut_m36", "hex_m36"),
                   ("washer_m33", "tray")]
        entries = [(kind, ((0.6, -0.4), 0.0, "lying")) for kind, _ in matches]
        entries.append(("nut_m24", ((0.8, -0.4), 0.0, "lying")))
        task = _goal_task(entries, matches)
        self.assertEqual([(task.part(g.part).part.part_id, g.seat) for g in task.goals], matches)
        self.assertEqual([d.part for d in task.decoys], ["part_7"])
        with self.assertRaises(ValueError):
            _goal_task(entries, [("bolt_m16x50", "bore_m24")])

    def test_explicit_goals_replay_multiple_tray_parts(self):
        parts = (TaskPart("nut", KIT["nut_m36"], Spawn((0.79, -0.24), (0., 0.), 0., 0.)),
                 TaskPart("bolt", KIT["bolt_m16x50"], Spawn((0.60, -0.48), (0., 0.), 0., 0.)))
        task = TableTask("mixed_tray", "Place both parts in the tray.", parts,
                         (Goal("nut", "tray"), Goal("bolt", "tray")))
        env = TabletopEnv(task)
        self.addCleanup(env.close)
        env.reset(0, {"profile": "nominal"})
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        pose, detections = _perceive(env, np.random.default_rng(0), noisy=False)
        obs = arm.last.obs
        actions = plan_in_twin(task.task_id, pose, detections, obs.joint_pos, obs.gripper,
                               goals=[("nut_m36", "tray"), ("bolt_m16x50", "tray")])
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "success")

    def test_m30_bolt_replays_into_its_bore(self):
        part = TaskPart("bolt", KIT["bolt_m30x100"], Spawn((0.60, -0.41), (0., 0.), 0., 0.))
        task = TableTask("large_bore", "Insert the bolt.", (part,), (Goal("bolt", "bore_m30"),))
        env = TabletopEnv(task)
        self.addCleanup(env.close)
        env.reset(0, {"profile": "nominal"})
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        pose, detections = _perceive(env, np.random.default_rng(0), noisy=False)
        obs = arm.last.obs
        actions = plan_in_twin(task.task_id, pose, detections, obs.joint_pos, obs.gripper,
                               goals=[("bolt_m30x100", "bore_m30")])
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "success")

    def test_explicit_goals_replay_bore_pocket_and_tray_with_decoy(self):
        entries = [("bolt_m24x70", (0.66, -0.31)), ("nut_m36", (0.79, -0.24)),
                   ("washer_m33", (0.45, -0.31)), ("nut_m24", (0.88, -0.46))]
        parts = tuple(TaskPart(f"item{i}", KIT[kind], Spawn(xy, (0., 0.), 1.05, 0.))
                      for i, (kind, xy) in enumerate(entries))
        seats = ("bore_m24", "hex_m36", "tray")
        task = TableTask("mixed", "Seat the fasteners.", parts,
                         tuple(Goal(p.name, s) for p, s in zip(parts, seats)), (Decoy("item3", seats),))
        env = TabletopEnv(task)
        self.addCleanup(env.close)
        env.reset(0, {"profile": "nominal"})
        arm = Arm(env)
        arm.joint_move(np.array(SURVEY_Q))
        arm.hold(20)
        pose, detections = _perceive(env, np.random.default_rng(0), noisy=False)
        obs = arm.last.obs
        actions = plan_in_twin(task.task_id, pose, detections, obs.joint_pos, obs.gripper,
                               goals=[(kind, seat) for (kind, _), seat in zip(entries, seats)])
        self.assertTrue(actions)
        self.assertEqual(_replay(env, actions)[0], "success")

    def test_flat_nut_replays_with_fourteen_degrees_of_perception_error(self):
        part = TaskPart("nut", KIT["nut_m36"], Spawn((0.79, -0.24), (0., 0.), 0., 0.))
        task = TableTask("nut_yaw_error", "Seat the nut.", (part,), (Goal("nut", "hex_m36"),))
        env = TabletopEnv(task)
        self.addCleanup(env.close)
        for error in (-14, 14):
            with self.subTest(error=error):
                env.reset(0, {"profile": "nominal"})
                arm = Arm(env)
                arm.joint_move(np.array(SURVEY_Q))
                arm.hold(20)
                pose, detections = _perceive(env, np.random.default_rng(0), noisy=False)
                detections[0]["yaw"] += math.radians(error)
                obs = arm.last.obs
                actions = plan_in_twin(task.task_id, pose, detections, obs.joint_pos, obs.gripper,
                                       goals=[("nut_m36", "hex_m36")])
                self.assertTrue(actions)
                self.assertEqual(_replay(env, actions)[0], "success")


if __name__ == "__main__":
    unittest.main()
