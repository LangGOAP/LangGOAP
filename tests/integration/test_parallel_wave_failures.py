"""Every failure in a parallel wave is recorded and counted (#177).

Two members of one wave fail.  Both ran, so both belong in
``execution_history`` and both spend their own retry budget; the first in
plan order is still the failure the wave reports.  Before #177 only the
first was recorded, so the second was blacklisted a wave late and ran again.

The tests count real calls, not only history records: the bug was exactly
that a failure left no record.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any, Literal

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph, GuardResult, GuardSeverity

Driver = Literal["sync", "async"]
DRIVERS: tuple[Driver, ...] = ("sync", "async")


def _boom(name: str, calls: Counter[str]) -> Any:
    def execute(ws: dict[str, Any]) -> dict[str, Any]:
        calls[name] += 1
        raise RuntimeError(f"{name} is down")

    return execute


def _domain(
    calls: Counter[str], *, b_retries: int = 0
) -> tuple[list[ActionSpec], dict[str, Any]]:
    """``a`` and ``b`` fail; ``a2`` / ``b2`` are dearer routes that work.

    ``a`` and ``b`` touch different keys, so the first plan runs them in
    one wave.
    """
    actions = [
        ActionSpec("a", {"x": False}, {"x": True}, cost=1.0, execute=_boom("a", calls)),
        ActionSpec(
            "b",
            {"y": False},
            {"y": True},
            cost=1.0,
            execute=_boom("b", calls),
            max_retries=b_retries,
        ),
        ActionSpec("a2", {"x": False}, {"x": True}, cost=5.0),
        ActionSpec("b2", {"y": False}, {"y": True}, cost=5.0),
    ]
    return actions, {"x": False, "y": False}


def _run(
    actions: list[ActionSpec],
    world: dict[str, Any],
    driver: Driver,
    *,
    guards: list[Any] | None = None,
) -> Any:
    graph = GoapGraph(actions, executor="parallel", guards=guards)
    goal = GoalSpec(conditions={"x": True, "y": True})
    if driver == "sync":
        return graph.invoke(goal, dict(world))
    return asyncio.run(graph.ainvoke(goal, dict(world)))


def _records(result: Any, name: str) -> int:
    return sum(1 for h in result["execution_history"] if h.action_name == name)


@pytest.mark.parametrize("driver", DRIVERS)
def test_both_failures_of_a_wave_are_recorded_and_blacklisted(driver: Driver) -> None:
    calls: Counter[str] = Counter()
    actions, world = _domain(calls)

    result = _run(actions, world, driver)

    assert result.status == "goal_achieved"
    first_wave = [(h.action_name, h.success) for h in result["execution_history"][:2]]
    assert sorted(first_wave) == [("a", False), ("b", False)]
    # Each spent its own budget once and was blacklisted after one wave,
    # so neither ran again.
    assert result["action_failure_counts"] == {"a": 1, "b": 1}
    assert set(result["blacklisted_actions"]) == {"a", "b"}
    assert calls == {"a": 1, "b": 1}
    assert sorted(result.actions) == ["a2", "b2"]


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_sibling_failure_spends_its_own_retry_budget(driver: Driver) -> None:
    calls: Counter[str] = Counter()
    actions, world = _domain(calls, b_retries=1)

    result = _run(actions, world, driver)

    assert result.status == "goal_achieved"
    # ``b`` may retry once: it fails in the first wave and once more, then
    # is blacklisted.  ``a`` has no retries and is blacklisted at once.
    assert calls == {"a": 1, "b": 2}
    assert _records(result, "b") == 2  # every run of ``b`` is on record
    assert result["action_failure_counts"] == {"a": 1, "b": 2}


@pytest.mark.parametrize("driver", DRIVERS)
def test_the_wave_reports_its_first_failure_in_plan_order(driver: Driver) -> None:
    """The reported failure is the last failed record of the wave, as for a
    sequential step: the observer counts and classifies it from there."""
    actions, world = _domain(Counter())

    result = _run(actions, world, driver)

    wave = list(result["execution_history"][:2])
    assert [h.action_name for h in wave] == ["b", "a"]
    assert wave[-1].error is not None and "a is down" in wave[-1].error


class _BlockB:
    """Blocks ``b``: a policy decision, not a flake."""

    name = "block_b"

    def __init__(self) -> None:
        self.blocked = 0

    def check(self, action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
        if action.name == "b":
            self.blocked += 1
            return GuardResult(
                passed=False, message="b is not allowed", severity=GuardSeverity.BLOCK
            )
        return GuardResult(passed=True, message="ok")


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_guard_blocked_sibling_is_blacklisted_at_once(driver: Driver) -> None:
    """A guard block blacklists ``b`` whatever its ``max_retries``, even when
    it is not the failure the wave reports."""
    actions, world = _domain(Counter(), b_retries=3)
    guard = _BlockB()

    result = _run(actions, world, driver, guards=[guard])

    assert result.status == "goal_achieved"
    assert set(result["blacklisted_actions"]) == {"a", "b"}
    assert guard.blocked == 1  # never offered to the guard again
    assert _records(result, "b") == 1
    assert sorted(result.actions) == ["a2", "b2"]
