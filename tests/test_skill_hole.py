from unittest.mock import Mock, patch

from policy.scripted.skill_hole import HoleRun


def test_close_up_can_only_refine_to_an_unoccupied_larger_bore():
    policy = Mock()
    policy.done_goals = [{"seat": "bore_m30"}]
    bolt = {"length": 0.12, "width": 0.045, "hole": 0.0}
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m24", "refine_bore": True})

    run._refine_bore(bolt)
    assert run.bore == "bore_m24"
    policy.done_goals.clear()
    run._refine_bore(bolt)
    assert run.bore == "bore_m30"
    assert run.refined_bore == "bore_m30"


def test_refined_bore_rejects_raw_grip_outside_head_band():
    bolt = {"length": 0.12, "width": 0.045, "hole": 0.0}
    policy = Mock(done_goals=[])
    run = HoleRun(policy, {"part": bolt, "seat": "bore_m24", "refine_bore": True})
    run._refine_bore(bolt)
    run.info = {"bore": "bore_m30", "probes": 0}
    with patch.object(run, "_release_and_survey") as release:
        run._check(None, None, 0.44)
    release.assert_called_once_with("grip does not confirm the close-up size")
