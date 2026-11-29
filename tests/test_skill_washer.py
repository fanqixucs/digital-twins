from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from policy.scripted import skill_washer as washer


def test_measure_ring_ignores_nearer_wrong_size_and_solid_parts(monkeypatch):
    mask = np.zeros((360, 640), np.uint8)
    for u, outer, inner in ((295, 16, 0), (332, 12, 6), (368, 18, 10)):
        cv2.circle(mask, (u, 180), outer, 1, -1)
        if inner:
            cv2.circle(mask, (u, 180), inner, 0, -1)
    camera = np.eye(4)
    camera[2, 3] = washer.TABLE_Z + 1
    monkeypatch.setattr(washer.geom, "wrist_camera", lambda _: camera)
    monkeypatch.setattr(washer.geom, "focal", lambda _: 1000)
    monkeypatch.setattr(washer, "part_mask", lambda *_: mask)

    result = washer.measure_ring(None, None, (.012, 0), {20})

    assert result["size"] == 20
    assert result["xy"] == pytest.approx((.0484, -.0005), abs=.001)
    assert washer.measure_ring(None, None, (.012, 0), {33}) is None


def test_restack_rejects_undersized_ring_and_thin_blob():
    bolt = {"xy": (.70, -.5), "length": .067, "width": .015, "hole": 0}
    cut = {"xy": (.82, -.01), "length": .029, "width": .005, "hole": 0, "cut": True}
    small = {"xy": (.52, -.45), "length": .024, "width": .022, "hole": .29}
    ring = {"xy": (.40, -.36), "length": .036, "width": .036, "hole": .22}
    goals = [{"kind": "washer", "part": small}, {"kind": "bolt", "part": cut}]
    text = "Slide the washer over the standing bolt."

    assert not washer.restack(text, goals, [bolt, small, cut])
    goal, = washer.restack(text, goals, [bolt, small, cut, ring])
    assert goal["on"] is bolt
    assert goal["part"] is ring


@pytest.mark.parametrize("with_alternate", [False, True])
def test_restack_keeps_planner_standing_bolt(with_alternate):
    base = {"xy": (.7, -.5), "length": .044, "width": .042, "hole": 0}
    ring = {"xy": (.4, -.36), "length": .036, "width": .036, "hole": .22}
    alternate = {"xy": (.82, -.01), "length": .067, "width": .015, "hole": 0}
    alts = [alternate] if with_alternate else []
    planned = {"kind": "washer", "seat": None, "part": ring, "on": base, "base": base}

    goal, = washer.restack("Slide the washer over the standing bolt.", [planned], [base, ring, *alts])

    assert goal["on"] is base
    assert goal["part"] is ring
    assert goal["alts"] == alts


@pytest.mark.parametrize("grip", [0.073, 0.172])
def test_release_does_not_descend_if_grip_is_lost_during_carry(monkeypatch, grip):
    survey = []
    policy = SimpleNamespace(episode="episode", _say=lambda _: None, queue=[])
    st = washer._state(policy)
    st.release = [(np.zeros(6), 1.0)]
    st.carry_grip = 0.27
    monkeypatch.setattr(washer, "_to_survey", lambda p, phase: survey.append((p, phase)))

    washer._release(policy, {"proprio": {"gripper": grip}}, None)

    assert not policy.queue
    assert survey == [(policy, "survey")]
