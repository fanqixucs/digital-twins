import math
import unittest
from time import monotonic
from unittest.mock import patch

import mujoco
import numpy as np

from twin import EMPTY_GRIPPER, plan_in_twin
from twin.planner import _EmptyGrasp, _TwinArm, _initialise
from twin.rc_engine.tasks import make_env
from twin.rc_engine.tasks.fixture import FixturePose
from twin.validate import SURVEY_Q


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

    def test_fixture_can_use_a_true_m30_decoy_model(self):
        env = make_env("bolt_and_nut_to_fixture", decoy_kind="bolt_m30x100")
        self.addCleanup(env.close)
        self.assertEqual(env.task.part("large_bolt").part.part_id, "bolt_m30x100")
        self.assertEqual({goal.part: goal.seat for goal in env.task.goals},
                         {"small_bolt": "bore_m16", "nut": "hex_m30"})


if __name__ == "__main__":
    unittest.main()
