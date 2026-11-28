import json
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from selftest import sample_observation
from policy.rc_smolvla import JOINT_LIMITS, RCSmolVLA


class RCSmolVLATest(unittest.TestCase):
    def setUp(self):
        with patch.dict(os.environ, {"RC_ACTIONS_PER_CALL": "10"}):
            self.policy = RCSmolVLA()
        self.policy.policy = Mock()
        self.policy.preprocess = Mock(side_effect=lambda frame: frame)
        self.policy.postprocess = Mock(side_effect=lambda chunk: chunk)

    def predict(self, rows):
        self.policy.policy.predict_action_chunk.return_value = torch.tensor([rows], dtype=torch.float32)

    def observation(self, step=0, episode_id="test"):
        obs = sample_observation(step, episode_id)
        obs["proprio"].update(joint_pos=[0.0] * 6, gripper=0.4)
        return obs

    def test_replans_from_latest_measured_joints_and_memoizes_retries(self):
        self.predict([[0.06] * 6 + [0.5], [0.06] * 6 + [0.5]])
        obs = self.observation()
        actions = self.policy.act(obs)["actions"]
        np.testing.assert_allclose(actions[0]["values"], [0.05] * 6)
        np.testing.assert_allclose(actions[1]["values"], [0.01] * 6, atol=1e-8)
        self.assertIs(self.policy.act(obs)["actions"], actions)
        self.policy.policy.predict_action_chunk.assert_called_once()

        obs = self.observation(step=2)
        obs["proprio"]["joint_pos"] = [0.02] * 6
        actions = self.policy.act(obs)["actions"]
        np.testing.assert_allclose(actions[0]["values"], [0.04] * 6)
        self.policy.policy.reset.assert_called_once()
        self.policy.act(self.observation(episode_id="new"))
        self.assertEqual(self.policy.policy.reset.call_count, 2)

    def test_clamps_prediction_and_truncates_invalid_tail(self):
        self.predict([[1e30] * 6 + [1.5], [float("nan")] * 7, [0.0] * 7])
        obs = self.observation()
        obs["proprio"]["joint_pos"][2] = float(JOINT_LIMITS[2])
        result = self.policy.act(obs)
        json.dumps(result, allow_nan=False)
        actions = result["actions"]
        self.assertEqual(len(actions), 1)
        np.testing.assert_allclose(actions[0]["values"], [0.05, 0.05, 0.0, 0.05, 0.05, 0.05])
        self.assertEqual(actions[0]["gripper"], 1.0)

    def test_invalid_or_empty_predictions_hold(self):
        for i, rows in enumerate(([[float("inf")] * 7], [[0.0] * 6], [])):
            with self.subTest(rows=rows):
                self.predict(rows)
                actions = self.policy.act(self.observation(step=i))["actions"]
                self.assertEqual(actions, [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.4}])

    def test_missing_or_corrupt_required_observations_hold(self):
        for i, edit in enumerate((
            lambda obs: obs["images"].pop("wrist"),
            lambda obs: obs["images"].update(wrist="/9j/not-a-jpeg"),
            lambda obs: obs["proprio"].pop("joint_pos"),
            lambda obs: obs.pop("instruction"),
        )):
            obs = self.observation(step=i)
            edit(obs)
            actions = self.policy.act(obs)["actions"]
            self.assertEqual(actions, [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.4}])
        self.policy.policy.predict_action_chunk.assert_not_called()

    def test_missing_unused_goal_does_not_prevent_inference(self):
        self.predict([[0.02] * 6 + [0.0]])
        obs = self.observation()
        obs.pop("goal")
        self.assertAlmostEqual(self.policy.act(obs)["actions"][0]["values"][0], 0.02)

    def test_actions_per_call_defaults_and_clamps(self):
        with patch.dict(os.environ, clear=True):
            self.assertEqual(RCSmolVLA().actions_per_call, 10)
        for value, expected in (("bad", 10), ("-1", 1), ("5", 5), ("1000", 16)):
            with self.subTest(value=value), patch.dict(os.environ, {"RC_ACTIONS_PER_CALL": value}):
                self.policy.actions_per_call = RCSmolVLA().actions_per_call
                self.predict([[0.0] * 7] * 50)
                self.assertEqual(len(self.policy.act(self.observation(episode_id=value))["actions"]), expected)


if __name__ == "__main__":
    unittest.main()
