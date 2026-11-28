"""Headless, perception-driven twin for the Reality Check policy."""

from .planner import EMPTY_GRIPPER, plan_in_twin, seat_positions

__all__ = ["EMPTY_GRIPPER", "plan_in_twin", "seat_positions"]
