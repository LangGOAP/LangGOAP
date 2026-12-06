"""Unit tests for type-strict equality (#157, phase 5)."""

from __future__ import annotations

from enum import Enum
from typing import Any

import pytest

from langgoap import ActionSpec, PlanningState
from langgoap.graph.nodes._execution import PRESENSED
from langgoap.graph.threads import _looked
from langgoap.planner.astar import _membership_is_exact
from langgoap.predicates import (
    Eq,
    Gt,
    condition_met,
    may_equal_loosely,
    satisfied_by,
    strict_equal,
)


class Color(str, Enum):
    RED = "red"


def test_numbers_are_one_type_and_bools_are_not_numbers() -> None:
    assert strict_equal(1, 1.0)
    assert strict_equal(0, -0.0)
    assert not strict_equal(1, True)
    assert not strict_equal(False, 0.0)
    assert strict_equal(False, False)


def test_tuples_compare_elementwise() -> None:
    assert strict_equal((1, ("a", 2.0)), (1.0, ("a", 2)))
    assert not strict_equal((1, ("a", True)), (1, ("a", 1)))
    assert not strict_equal((1,), (1, 1))


def test_a_str_enum_member_is_not_its_string() -> None:
    # Different types: a sensor writing "red" does not meet Color.RED.
    assert not strict_equal(Color.RED, "red")
    assert strict_equal(Color.RED, Color.RED)


@pytest.mark.parametrize(
    ("condition", "value", "met"),
    [
        (True, 1, False),
        (1, True, False),
        (1, 1.0, True),
        (Eq(True), 1, False),
        (Gt(0), True, False),
    ],
)
def test_condition_met_and_satisfied_by_are_strict(
    condition: Any, value: Any, met: bool
) -> None:
    assert condition_met({"k": value}, "k", condition) is met
    assert satisfied_by(condition, value) is met


def test_a_missing_key_meets_no_plain_value() -> None:
    assert not condition_met({}, "k", None)


def test_planning_state_equality_is_strict_and_hash_consistent() -> None:
    one = PlanningState.from_dict({"k": 1, "x": "a"})
    flag = PlanningState.from_dict({"k": True, "x": "a"})
    one_float = PlanningState.from_dict({"k": 1.0, "x": "a"})
    assert one != flag
    assert one == one_float and hash(one) == hash(one_float)
    assert len({one, flag, one_float}) == 2


def test_satisfies_and_meets_are_strict() -> None:
    state = PlanningState.from_dict({"k": 1, "f": True, "n": 2.0})
    assert not state.satisfies({"k": True})
    assert not state.satisfies({"f": 1})
    assert state.satisfies({"n": 2, "k": 1.0, "f": True})
    assert state.satisfies({"n": Gt(1)})
    pair = PlanningState.from_dict({"t": (1, "a")})
    assert not pair.satisfies({"t": (True, "a")})
    assert pair.satisfies({"t": (1.0, "a")})
    assert not state.meets("k", True)
    assert not state.meets("missing", None)


def test_membership_is_exact_unless_a_key_meets_one_and_true() -> None:
    start = PlanningState.from_dict({"k": 0})
    plain = [ActionSpec("a", {"k": 0}, {"k": 2})]
    assert _membership_is_exact(start, {"k": 2}, plain)
    assert not _membership_is_exact(start, {"k": False}, plain)
    mixed = [ActionSpec("a", {}, {"k": 1}), ActionSpec("b", {}, {"k": True})]
    assert not _membership_is_exact(start, {"done": True}, mixed)
    # 1 and 1.0 are strictly equal: membership still decides.
    floats = [ActionSpec("a", {}, {"k": 1.0})]
    assert _membership_is_exact(start, {"k": 1}, floats)
    # Different keys never collide.
    apart = [ActionSpec("a", {}, {"x": 1, "y": True})]
    assert _membership_is_exact(start, {"x": 1, "y": True}, apart)


def test_satisfies_by_membership_matches_satisfies_without_collisions() -> None:
    state = PlanningState.from_dict({"k": 1, "f": True})
    for req in ({"k": 1}, {"f": True}, {"k": 2}, {"k": Gt(0)}, {"z": None}):
        assert state.satisfies_by_membership(req) == state.satisfies(req)


def test_may_equal_loosely_flags_the_types_eq_can_confuse() -> None:
    assert not may_equal_loosely("a")
    assert not may_equal_loosely(True)
    assert not may_equal_loosely(None)
    assert not may_equal_loosely(Eq(1))
    assert may_equal_loosely(1)
    assert may_equal_loosely(1.5)
    assert may_equal_loosely((True,))
    assert may_equal_loosely(Color.RED)


def test_a_str_enum_and_its_string_on_one_key_turn_membership_off() -> None:
    start = PlanningState.from_dict({"c": "red"})
    actions = [ActionSpec("paint", {}, {"c": Color.RED})]
    assert not _membership_is_exact(start, {"done": True}, actions)
    # A flag set by an action with no loose values still counts on a key
    # another action writes a number to.
    mixed = [ActionSpec("a", {}, {"k": True}), ActionSpec("b", {}, {"j": 1, "k": 1})]
    assert not _membership_is_exact(PlanningState.from_dict({}), {"z": 1}, mixed)


def test_a_resume_diff_carries_a_number_turned_flag() -> None:
    # What a notify's look sends on: True replacing 1 is an update.
    looked = _looked({"k": 1, "j": 2.0}, {"k": True, "j": 2}, {}, None)
    assert looked is not None
    assert looked.resume[PRESENSED]["updates"] == {"k": True}
    assert _looked({"j": 2.0}, {"j": 2}, {}, None) is None
