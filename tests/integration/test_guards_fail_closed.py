"""Guards fail closed (#125).

A guard exists to stop an action.  Before this fix two configurations let the
guarded action run anyway:

* a guard with only ``acheck`` was skipped with a warning under the sync
  ``invoke`` while ``ainvoke`` honoured it, and
* a guard whose ``check`` raised was turned into a ``WARN`` result.

Async-only sensors were skipped the same way on the sync path, so the planner
worked from facts the sensor never refreshed.

Every scenario runs through both drivers and both executors; the guarded
action (``wire_money``) must not run unless the guard says so.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from langgoap import (
    ActionSpec,
    FunctionalGuard,
    GoalSpec,
    GoapGraph,
    GuardResult,
    GuardSeverity,
)

GOAL = GoalSpec(conditions={"sent": True})
START: dict[str, Any] = {"sent": False}

DRIVERS = ["sync", "async"]
EXECUTORS = ["sequential", "parallel"]


def _wire_money(ran: list[int]) -> ActionSpec:
    return ActionSpec(
        "wire_money",
        {"sent": False},
        {"sent": True},
        execute=lambda ws: ran.append(1),
    )


def _run(graph: GoapGraph, driver: str, world: dict[str, Any] | None = None) -> Any:
    world = dict(START if world is None else world)
    if driver == "sync":
        return graph.invoke(GOAL, world)
    return asyncio.run(graph.ainvoke(GOAL, world))


class _AsyncDeny:
    name = "deny"

    async def acheck(self, action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
        return GuardResult(passed=False, message="no", severity=GuardSeverity.BLOCK)


class _Crash:
    name = "crash"

    def check(self, action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
        raise RuntimeError("db down")


class _AsyncCrash:
    name = "async_crash"

    async def acheck(self, action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
        raise RuntimeError("db down")


class _ReturnsNone:
    name = "returns_none"

    def check(self, action: ActionSpec, ws: dict[str, Any]) -> Any:
        return None


# ---------------------------------------------------------------------------
# A guard that raises blocks the action
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("driver", DRIVERS)
def test_a_guard_that_raises_blocks_the_action(driver: str, executor: str) -> None:
    ran: list[int] = []
    graph = GoapGraph([_wire_money(ran)], guards=[_Crash()], executor=executor)

    result = _run(graph, driver)

    assert ran == []
    assert result.status != "goal_achieved"
    assert "wire_money" in result["blacklisted_actions"]
    errors = [h.error or "" for h in result["execution_history"] if not h.success]
    assert any("db down" in e for e in errors), errors


@pytest.mark.parametrize("executor", EXECUTORS)
def test_an_async_guard_that_raises_blocks_the_action(executor: str) -> None:
    ran: list[int] = []
    graph = GoapGraph([_wire_money(ran)], guards=[_AsyncCrash()], executor=executor)

    result = _run(graph, "async")

    assert ran == []
    assert result.status != "goal_achieved"


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_guard_that_returns_no_result_blocks_the_action(driver: str) -> None:
    ran: list[int] = []
    graph = GoapGraph([_wire_money(ran)], guards=[_ReturnsNone()])

    result = _run(graph, driver)

    assert ran == []
    assert result.status != "goal_achieved"


def test_both_drivers_report_the_same_outcome_for_a_crashing_guard() -> None:
    ran_sync: list[int] = []
    ran_async: list[int] = []
    sync_result = _run(GoapGraph([_wire_money(ran_sync)], guards=[_Crash()]), "sync")
    async_result = _run(GoapGraph([_wire_money(ran_async)], guards=[_Crash()]), "async")

    assert sync_result.status == async_result.status
    assert sync_result["blacklisted_actions"] == async_result["blacklisted_actions"]


# ---------------------------------------------------------------------------
# An advisory guard can opt in to failing open
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("driver", DRIVERS)
def test_an_advisory_guard_that_raises_lets_the_action_run(
    driver: str, executor: str
) -> None:
    def boom(action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
        raise RuntimeError("metrics backend down")

    ran: list[int] = []
    advisory = FunctionalGuard("audit_log", boom, on_error=GuardSeverity.WARN)
    graph = GoapGraph([_wire_money(ran)], guards=[advisory], executor=executor)

    result = _run(graph, driver)

    assert ran == [1]
    assert result.status == "goal_achieved"


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_duck_typed_guard_can_declare_on_error(driver: str) -> None:
    class Advisory(_Crash):
        on_error = GuardSeverity.WARN

    ran: list[int] = []
    result = _run(GoapGraph([_wire_money(ran)], guards=[Advisory()]), driver)

    assert ran == [1]
    assert result.status == "goal_achieved"


# ---------------------------------------------------------------------------
# An async-only guard is never skipped
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("executor", EXECUTORS)
def test_an_async_only_block_guard_stops_the_action_under_ainvoke(
    executor: str,
) -> None:
    ran: list[int] = []
    graph = GoapGraph([_wire_money(ran)], guards=[_AsyncDeny()], executor=executor)

    result = _run(graph, "async")

    assert ran == []
    assert result.status != "goal_achieved"


@pytest.mark.parametrize("executor", EXECUTORS)
def test_an_async_only_guard_under_invoke_raises_instead_of_running_the_action(
    executor: str,
) -> None:
    ran: list[int] = []
    graph = GoapGraph([_wire_money(ran)], guards=[_AsyncDeny()], executor=executor)

    with pytest.raises(TypeError, match=r"'deny' is async-only"):
        _run(graph, "sync")

    assert ran == []


def test_an_async_only_guard_under_the_sync_thread_api_raises() -> None:
    ran: list[int] = []
    graph = GoapGraph([_wire_money(ran)], guards=[_AsyncDeny()], goal=GOAL)

    with pytest.raises(TypeError, match=r"'deny' is async-only"):
        graph.start(dict(START), thread_id="t1")

    assert ran == []


# ---------------------------------------------------------------------------
# An async-only sensor is never skipped
# ---------------------------------------------------------------------------


class _AsyncLimits:
    """Reports that wires are frozen; the plan must not use ``wire_money``."""

    name = "limits"

    async def asense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        return {"frozen": True}


def _guarded_by_freeze(ran: list[int]) -> ActionSpec:
    return ActionSpec(
        "wire_money",
        {"sent": False, "frozen": False},
        {"sent": True},
        execute=lambda ws: ran.append(1),
    )


def test_an_async_only_sensor_feeds_planning_under_ainvoke() -> None:
    ran: list[int] = []
    graph = GoapGraph([_guarded_by_freeze(ran)], sensors=[_AsyncLimits()])

    result = _run(graph, "async", {"sent": False, "frozen": False})

    assert ran == []
    assert result.status == "no_plan"


def test_an_async_only_sensor_under_invoke_raises_instead_of_planning_on_stale_facts() -> (
    None
):
    ran: list[int] = []
    graph = GoapGraph([_guarded_by_freeze(ran)], sensors=[_AsyncLimits()])

    with pytest.raises(TypeError, match=r"'limits' is async-only"):
        _run(graph, "sync", {"sent": False, "frozen": False})

    assert ran == []
