"""``infer_goals`` edge cases (#271)."""

from __future__ import annotations

from typing import Any

import pytest

from langgoap.distill import Trace
from langgoap.goal_inference import infer_goals


def _run(start: dict[str, Any], end: dict[str, Any], error: str | None = None) -> Trace:
    return Trace(start, (), end, error)


def test_true_and_one_are_different_achievements() -> None:
    """As the planner compares them: 1 does not meet True."""
    traces = [
        _run({"x": 0}, {"x": True}),
        _run({"x": 0}, {"x": True}),
        _run({"x": 0}, {"x": 1}),
        _run({"x": 0}, {"x": 1.0}),
    ]
    goals = infer_goals(traces).goals
    assert len(goals) == 2
    flag = next(g for g in goals if g.conditions["x"] is True)
    one = next(g for g in goals if g.conditions["x"] is not True)
    # 1 and 1.0 are the same value to the planner, so one goal.
    assert one.conditions["x"] == 1 and one.support == (2, 3)
    assert flag.support == (0, 1)


def test_success_can_come_from_an_evaluator() -> None:
    traces = [
        _run({"a": False}, {"a": True}),
        _run({"a": False}, {"a": True}),
        _run({"a": False}, {"a": True, "b": 1}),
    ]
    # An evaluator failed the first run although it raised nothing.
    report = infer_goals(traces, succeeded=lambda t: t is not traces[0], min_support=1)
    (weak,) = report.rejected
    assert weak.conditions == {"a": True} and weak.rejected_by == (0,)
    assert [g.conditions for g in report.goals] == [{"a": True, "b": 1}]


def test_a_run_that_changed_nothing_is_unexplained() -> None:
    traces = [_run({"a": 1}, {"a": 1}), _run({}, {"a": 2}), _run({}, {"a": 2})]
    report = infer_goals(traces)
    assert [g.conditions for g in report.goals] == [{"a": 2}]
    assert report.unexplained == (0,)


def test_a_rare_achievement_is_unexplained() -> None:
    traces = [_run({}, {"a": 1}), _run({}, {"a": 1}), _run({}, {"b": 1})]
    report = infer_goals(traces)
    assert [g.conditions for g in report.goals] == [{"a": 1}]
    assert report.unexplained == (2,)


def test_facts_limit_what_counts() -> None:
    traces = [_run({}, {"a": 1, "log": "x"}), _run({}, {"a": 1, "log": "y"})]
    assert [g.conditions for g in infer_goals(traces, facts=["a"]).goals] == [{"a": 1}]


def test_unhashable_values_are_data_not_facts() -> None:
    traces = [_run({}, {"a": 1, "items": [1]}), _run({}, {"a": 1, "items": [2]})]
    assert [g.conditions for g in infer_goals(traces).goals] == [{"a": 1}]


def test_min_support_must_be_positive() -> None:
    with pytest.raises(ValueError, match="min_support"):
        infer_goals([], min_support=0)


def test_no_traces_no_goals() -> None:
    report = infer_goals([])
    assert (report.goals, report.rejected, report.unexplained) == ((), (), ())
