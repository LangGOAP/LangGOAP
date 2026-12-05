"""One meaning of a parallel wave, under both drivers (#129).

The parallel executor runs independent plan actions as a *wave*.  Before this
fix the two drivers disagreed on what that meant:

* ``invoke`` ran the wave in order, each action seeing its predecessors'
  writes, and stopped at the first failure;
* ``ainvoke`` gave every action the world state at the start of the wave and
  ran them all.

And under both, two actions writing the same key were merged
last-write-wins without a word.

Now both drivers give every action of a wave the snapshot taken at the start
of the wave and run every member.  Actions whose declared effects touch the
same key never share a wave, and two members returning different values for
the same key raise ``InvalidUpdateError``, as LangGraph does for two parallel
nodes writing one channel.
"""

from __future__ import annotations

import asyncio
import itertools
from typing import Any, Callable

import pytest
from langgraph.errors import InvalidUpdateError

from langgoap import ActionSpec, GoalSpec, GoapGraph

DRIVERS = ["sync", "async"]

GOAL = GoalSpec(conditions={"a_done": True, "b_done": True})
START: dict[str, Any] = {"a_done": False, "b_done": False}


def _run(graph: GoapGraph, driver: str, goal: GoalSpec = GOAL) -> Any:
    if driver == "sync":
        return graph.invoke(goal, dict(START))
    return asyncio.run(graph.ainvoke(goal, dict(START)))


def _action(
    name: str, execute: Callable[[dict[str, Any]], Any], **effects: Any
) -> ActionSpec:
    return ActionSpec(
        name,
        {f"{name}_done": False},
        {f"{name}_done": True, **effects},
        execute=execute,
    )


def _executed(result: Any) -> list[str]:
    return [h.action_name for h in result["execution_history"] if h.success]


# ---------------------------------------------------------------------------
# Every member of a wave sees the state at the start of the wave
# ---------------------------------------------------------------------------


def _note_takers() -> list[ActionSpec]:
    """Each action writes a note and records the note the other one wrote."""

    def mk(me: str, other: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def execute(ws: dict[str, Any]) -> dict[str, Any]:
            return {
                f"{me}_done": True,
                f"{me}_note": f"from {me}",
                f"{me}_saw": ws.get(f"{other}_note"),
            }

        return execute

    return [_action("a", mk("a", "b")), _action("b", mk("b", "a"))]


@pytest.mark.parametrize("driver", DRIVERS)
def test_wave_members_see_the_state_at_the_start_of_the_wave(driver: str) -> None:
    result = _run(GoapGraph(_note_takers(), executor="parallel"), driver)

    assert result.status == "goal_achieved"
    ws = result.world_state
    assert ws["a_note"] == "from a" and ws["b_note"] == "from b"
    assert ws["a_saw"] is None
    assert ws["b_saw"] is None


def test_both_drivers_end_a_wave_in_the_same_world_state() -> None:
    sync_result = _run(GoapGraph(_note_takers(), executor="parallel"), "sync")
    async_result = _run(GoapGraph(_note_takers(), executor="parallel"), "async")

    assert sync_result.world_state == async_result.world_state
    assert _executed(sync_result) == _executed(async_result)


# ---------------------------------------------------------------------------
# A failing member does not stop its siblings, under either driver
# ---------------------------------------------------------------------------


def _one_fails(ran: list[str], failing: str) -> list[ActionSpec]:
    def mk(name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def execute(ws: dict[str, Any]) -> dict[str, Any]:
            ran.append(name)
            if name == failing:
                raise RuntimeError(f"{name} broke")
            return {f"{name}_done": True}

        return execute

    return [_action("a", mk("a")), _action("b", mk("b"))]


@pytest.mark.parametrize("failing", ["a", "b"])
def test_both_drivers_run_every_member_of_a_wave_with_a_failure(failing: str) -> None:
    sync_ran: list[str] = []
    async_ran: list[str] = []

    sync_result = _run(
        GoapGraph(_one_fails(sync_ran, failing), executor="parallel"), "sync"
    )
    async_result = _run(
        GoapGraph(_one_fails(async_ran, failing), executor="parallel"), "async"
    )

    survivor = "b" if failing == "a" else "a"
    for ran, result in ((sync_ran, sync_result), (async_ran, async_result)):
        assert survivor in ran
        assert result.world_state[f"{survivor}_done"] is True
    assert sorted(sync_ran) == sorted(async_ran)
    assert sync_result.status == async_result.status
    assert sync_result.world_state == async_result.world_state
    assert sync_result["blacklisted_actions"] == async_result["blacklisted_actions"]


# ---------------------------------------------------------------------------
# Conflicting writes are never merged silently
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("driver", DRIVERS)
def test_two_members_returning_different_values_for_one_key_raise(
    driver: str,
) -> None:
    def mk(name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        return lambda ws: {f"{name}_done": True, "summary": f"from {name}"}

    graph = GoapGraph(
        [_action("a", mk("a")), _action("b", mk("b"))], executor="parallel"
    )

    with pytest.raises(InvalidUpdateError, match=r"'summary'") as info:
        _run(graph, driver)

    assert "'a'" in str(info.value) and "'b'" in str(info.value)


@pytest.mark.parametrize("driver", DRIVERS)
def test_two_members_returning_the_same_value_for_one_key_is_no_conflict(
    driver: str,
) -> None:
    def mk(name: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        return lambda ws: {f"{name}_done": True, "region": "eu"}

    graph = GoapGraph(
        [_action("a", mk("a")), _action("b", mk("b"))], executor="parallel"
    )

    result = _run(graph, driver)

    assert result.status == "goal_achieved"
    assert result.world_state["region"] == "eu"


@pytest.mark.parametrize("driver", DRIVERS)
def test_actions_declaring_the_same_effect_key_run_in_separate_waves(
    driver: str,
) -> None:
    """Declared overlaps are kept apart, so the later one sees the earlier write."""
    seen: list[tuple[str, Any]] = []

    def mk(name: str) -> Callable[[dict[str, Any]], None]:
        def execute(ws: dict[str, Any]) -> None:
            seen.append((name, ws.get("status")))

        return execute

    actions = [
        _action("a", mk("a"), status="set by a"),
        _action("b", mk("b"), status="set by b"),
    ]

    result = _run(GoapGraph(actions, executor="parallel"), driver)

    assert result.status == "goal_achieved"
    (first, first_saw), (second, second_saw) = seen
    assert first_saw is None
    assert second_saw == f"set by {first}"
    assert result.world_state["status"] == f"set by {second}"


@pytest.mark.parametrize("driver", DRIVERS)
def test_differing_readings_of_an_always_observed_key_are_no_conflict(
    driver: str,
) -> None:
    """Two readings of a changing world are observations, not conflicting writes."""
    ticks = itertools.count()

    def clock(ws: dict[str, Any]) -> dict[str, Any]:
        return {"clock": next(ticks)}

    def mk(name: str) -> Callable[[dict[str, Any]], None]:
        return lambda ws: None

    graph = GoapGraph(
        [_action("a", mk("a")), _action("b", mk("b"))],
        executor="parallel",
        sensors=[clock],
        effect_mode="observed",
        always_observe=["clock"],
    )

    result = _run(graph, driver)

    assert result.status == "goal_achieved"
    assert "clock" in result.world_state
