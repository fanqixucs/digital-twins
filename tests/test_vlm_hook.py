from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from policy.scripted import policy as scripted


INSTRUCTION = "Put the larger bolt in the bore."
LARGER = {"part": {"xy": (0.7, -0.15), "length": 0.092, "width": 0.041},
          "kind": "bolt", "seat": "bore_m24", "size": 24}
SMALLER = {"part": {"xy": (0.7, -0.34), "length": 0.060, "width": 0.020},
           "kind": "bolt", "seat": "bore_m16", "size": 16}


@pytest.fixture
def vlm(monkeypatch):
    plan = Mock(return_value=[LARGER])
    stub = SimpleNamespace(ready=lambda: True, plan=plan, MODE="fallback",
                           choose=scripted.vlm_planner.choose, rematch=scripted.vlm_planner.rematch)
    monkeypatch.setattr(scripted.vlm_planner, "REFINE", False)
    monkeypatch.setattr(scripted, "vlm_planner", stub)
    monkeypatch.setattr(scripted, "_rgb", lambda _: None)
    return stub


@pytest.mark.parametrize("rule_goals", [[], [SMALLER]], ids=["empty", "contradicting"])
def test_first_survey_dispatches_chosen_vlm_goal(monkeypatch, vlm, rule_goals):
    policy = scripted.ScriptedTray()
    policy.phase = "survey"
    policy.measured = [LARGER["part"], SMALLER["part"]]
    policy.vlm_ctx = ({}, {}, [0.0] * 6)
    policy.evidence = SimpleNamespace(seat_change={"bore_m16": 0.0, "bore_m24": 0.9},
                                      filled=lambda _: ["bore_m24"], part_change=lambda _: 0.9)
    monkeypatch.setattr(scripted.planner, "plan_goals", lambda *args, **kwargs: rule_goals)
    dispatch = Mock()
    monkeypatch.setattr(policy, "_plan_seat", dispatch)
    joints = [0.0] * 6
    obs = {"instruction": INSTRUCTION, "images": {"wrist": ""}, "proprio": {"joint_pos": joints, "gripper": 1.0}}

    policy._step(obs)

    vlm.plan.assert_called_once()
    assert policy.goal == LARGER
    dispatch.assert_called_once()
    assert dispatch.call_args.args[0] == LARGER


def test_later_survey_rematches_remaining_vlm_goal_with_no_rule_goals(vlm):
    policy = scripted.ScriptedTray()
    policy.vlm_plan = [SMALLER, LARGER]
    policy.n_goals, policy.placed = 2, 1
    fresh = {**LARGER["part"], "xy": (0.71, -0.15)}

    assert policy._vlm_goals({}, INSTRUCTION, [fresh], []) == [{**LARGER, "part": fresh}]
    policy.placed = 2
    assert policy._vlm_goals({}, INSTRUCTION, [], []) == []
    vlm.plan.assert_not_called()


def test_vlm_rematch_error_falls_back_to_rule_goals(vlm):
    policy = scripted.ScriptedTray()
    policy.vlm_plan = [LARGER]
    vlm.rematch = Mock(side_effect=RuntimeError("rematch failed"))
    rule_goals = [SMALLER]

    assert policy._vlm_goals({}, INSTRUCTION, [SMALLER["part"]], rule_goals) is rule_goals
    assert policy.vlm_plan is False
