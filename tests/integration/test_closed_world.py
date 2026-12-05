"""Closed-world goals and actions (#157, phase 2).

``GoalSpec(closed_world=True)`` and ``ActionSpec(closed_world=True)`` read a
missing key as ``None`` for their own conditions: ``{"error": None}`` holds
when ``error`` was never set, and ``Absent()`` also holds when it is set to
``None``.  Everything else stays open-world.

The conditions are rewritten once, when the goal or action is built, into
the open-world predicate algebra the planner already understands, so every
reader (A*, MCTS, the router, the graph's goal check, ``explain_no_plan``)
agrees without knowing about the flag.  The tests check the rewrite against
an independent closed-world evaluator.
"""

from __future__ import annotations

import json
import random
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph, PlanningState, plan
from langgoap.planner.explain import explain_no_plan
from langgoap.predicates import (
    Absent,
    AnyOf,
    Eq,
    In,
    Not,
    Predicate,
    closed_world_condition,
    condition_met,
)
from tests.integration.test_condition_predicates import (
    MISSING,
    VALUES,
    _random_predicate,
    reference,
)
from tests.parity import Driver


def reference_closed(cond: Any, value: Any) -> bool:
    """What ``cond`` means in a closed world: a missing key holds ``None``."""
    return _closed(cond, None if value is MISSING else value)


def _closed(cond: Any, value: Any) -> bool:
    kind = type(cond).__name__ if isinstance(cond, Predicate) else "plain"
    if kind == "Absent":
        return value is None
    if kind == "Not":
        return not _closed(cond.inner, value)
    if kind == "AnyOf":
        return any(_closed(p, value) for p in cond.options)
    return reference(cond, value)


@pytest.mark.parametrize("seed", range(40))
def test_the_rewrite_agrees_with_a_closed_world_evaluator(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(25):
        cond = _random_predicate(rng)
        closed = closed_world_condition(cond)
        assert closed_world_condition(closed) == closed  # idempotent
        for value in VALUES:
            state = {} if value is MISSING else {"k": value}
            expected = reference_closed(cond, value)
            assert condition_met(state, "k", closed) == expected, (cond, value)
            assert PlanningState.from_dict(state).satisfies({"k": closed}) == (expected)


def test_a_closed_world_goal_reads_a_missing_key_as_none() -> None:
    start = PlanningState.from_dict({})
    open_goal = GoalSpec({"error": None})
    closed_goal = GoalSpec({"error": None}, closed_world=True)
    assert plan(start, open_goal, []) is None
    found = plan(start, closed_goal, [])
    assert found is not None and found.action_names == []

    status = GoalSpec({"status": Absent()}, closed_world=True)
    assert plan(PlanningState.from_dict({"status": None}), status, []) is not None
    assert plan(PlanningState.from_dict({"status": "x"}), status, []) is None


def test_plain_values_other_than_none_are_unchanged() -> None:
    goal = GoalSpec({"done": True, "count": 3}, closed_world=True)
    assert dict(goal.conditions) == {"done": True, "count": 3}
    # A missing key reads as None, which is not False.
    assert (
        plan(PlanningState.from_dict({}), GoalSpec({"e": False}, closed_world=True), [])
        is None
    )


def test_a_closed_world_action_and_an_open_world_one() -> None:
    def build(closed: bool) -> ActionSpec:
        return ActionSpec(
            "ship",
            {"hold": None, "flag": Not(None)},
            {"shipped": True},
            closed_world=closed,
        )

    start = PlanningState.from_dict({})
    goal = GoalSpec({"shipped": True})
    # Open world: {"hold": None} needs the key set to None.
    assert plan(start, goal, [build(False)]) is None
    # Closed world: hold is missing, so it is None; flag is missing, so it is
    # None, and Not(None) fails.
    assert plan(start, goal, [build(True)]) is None
    found = plan(PlanningState.from_dict({"flag": 1}), goal, [build(True)])
    assert found is not None and found.action_names == ["ship"]


def test_the_flag_round_trips_with_the_goal_and_the_action() -> None:
    goal = GoalSpec({"error": None, "status": In("a", None)}, closed_world=True)
    again = GoalSpec.from_dict(json.loads(json.dumps(goal.to_dict())))
    assert again == goal and again.closed_world

    action = ActionSpec("a", {"hold": Absent()}, {"x": True}, closed_world=True)
    data = json.loads(json.dumps(action.to_dict()))
    rebuilt = ActionSpec.from_dict(data)
    assert rebuilt.closed_world
    assert rebuilt.preconditions == action.preconditions
    assert rebuilt.preconditions["hold"] == AnyOf(Absent(), Eq(None))


def test_the_graph_finishes_a_closed_world_goal(driver: Driver) -> None:
    actions = [ActionSpec("clear", {}, {"error": None})]
    graph = GoapGraph(actions)
    goal = GoalSpec({"error": None}, closed_world=True)
    result = driver.invoke(graph, goal, {})
    assert result["status"] == "goal_achieved"
    assert result["execution_history"] == []
    # With the error set, the action clears it.
    result = driver.invoke(graph, goal, {"error": "boom"})
    assert result["status"] == "goal_achieved"
    assert [r.action_name for r in result["execution_history"]] == ["clear"]


def test_explain_names_the_closed_world_reading() -> None:
    goal = GoalSpec({"status": Absent()}, closed_world=True)
    explanation = explain_no_plan(PlanningState.from_dict({"status": "x"}), goal, [])
    assert "status is absent" in explanation.suggestion
    assert "status == None" in explanation.suggestion


def test_the_decorator_and_the_class_form_take_the_flag() -> None:
    from langgoap import GoapAction, goap_action

    @goap_action(preconditions={"hold": None}, effects={"x": True}, closed_world=True)
    def release(state: dict[str, Any]) -> dict[str, Any]:
        return {"x": True}

    class Release(GoapAction):
        preconditions = {"hold": None}
        effects = {"x": True}
        closed_world = True

    for spec in (release, Release().to_spec()):
        assert spec.closed_world
        assert spec.preconditions["hold"] == AnyOf(Eq(None), Absent())
