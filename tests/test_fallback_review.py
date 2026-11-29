"""fallback._reacquire: a hole / pocket the review finds empty gets its part back when it lies beside it."""
import math
from types import SimpleNamespace

from policy.scripted import fallback, planner

FIX = (0.594, 0.009, -math.pi / 2)


def det(xy, L=0.047, W=0.026, hole=0.0):
    return {"xy": list(xy), "length": L, "width": W, "hole": hole, "axis_yaw": 0.0, "head_yaw": 0.0, "flat_yaw": 0.0}


def test_reacquire_nut_beside_empty_pocket(monkeypatch):
    monkeypatch.setattr(fallback, "seen_xy", lambda joints, p3: (p3[0], p3[1]))
    p = SimpleNamespace(fixture=FIX, _say=lambda *_: None)
    sx, sy, _ = planner.seat_world(FIX, "hex_m30")
    # the fixture's -y face is at fixture-local x=+0.125 rotated: put the nut on the table just past the block edge
    beside = None
    for dx, dy in ((0.0, -0.06), (0.06, 0.0), (-0.06, 0.0), (0.0, 0.06), (0.0, -0.08), (0.08, 0.0)):
        xy = (sx + dx, sy + dy)
        if not planner._on_fixture(xy, FIX, margin=0.0):
            beside = xy; break
    assert beside is not None
    far = det((0.40, -0.40))
    goals = fallback._reacquire(p, None, [det(beside), far], ["hex_m30"])
    assert [(g["kind"], g["seat"], g["part"]["xy"]) for g in goals] == [("nut", "hex_m30", list(beside))]
    # a part still on the fixture top (in the mouth) is not picked from there; nothing far away is taken either
    assert fallback._reacquire(p, None, [det((sx + 0.01, sy)), far], ["hex_m30"]) == []
