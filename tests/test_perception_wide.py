import pytest

from policy.scripted.perception_wide import merge


def test_cut_detection_matches_earlier_uncut_view_after_representative_changes():
    survey = {"xy": (0.61, -0.548), "uv": (240, 270), "length": 0.077, "width": 0.033}
    better = {"xy": (0.61, -0.531), "uv": (320, 150), "length": 0.067, "width": 0.047}
    duplicate = {"xy": (0.62, -0.562), "cut": True, "edge_cut": True, "length": 0.096, "width": 0.033}
    other = {"xy": (0.70, -0.56), "cut": True}

    assert merge([([survey], None), ([better], None), ([duplicate, other], None)]) == [
        {**better, "view": 1},
        {**other, "view": 2},
    ]


@pytest.mark.parametrize("overrides", [
    {"edge_cut": False},
    {"width": 0.014},
    {"hole": 0.24},
])
def test_retained_center_does_not_match_other_cut_detections(overrides):
    survey = {"xy": (0.61, -0.548), "uv": (240, 270), "length": 0.077, "width": 0.033}
    better = {"xy": (0.61, -0.531), "uv": (320, 150), "length": 0.067, "width": 0.047}
    cut = {"xy": (0.62, -0.562), "cut": True, "edge_cut": True, "length": 0.096, "width": 0.033}
    cut.update(overrides)

    assert merge([([survey], None), ([better], None), ([cut], None)]) == [
        {**better, "view": 1},
        {**cut, "view": 2},
    ]


def test_retained_center_does_not_match_after_standing_silhouette_changes():
    survey = {"xy": (0.696, -0.559), "uv": (585, 135), "length": 0.067, "width": 0.015}
    better = {"xy": (0.693, -0.543), "uv": (406, 173), "length": 0.044, "width": 0.020}
    clipped = {"xy": (0.694, -0.582), "cut": True, "edge_cut": True, "length": 0.074, "width": 0.014}

    assert merge([([survey], None), ([better], None), ([clipped], None)]) == [
        {**better, "view": 1},
        {**clipped, "view": 2},
    ]
