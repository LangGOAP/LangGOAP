"""One way to read a result, whichever entry point produced it (#135).

``GoapGraph.invoke`` returns typed objects; a compiled graph (``compile()``,
``create_goap_agent``) returns the JSON-native channel values, because it is
a plain LangGraph graph that can be embedded, streamed and checkpointed.
:class:`GoapResult` is the documented reader for both: wrapping either form
gives the same typed ``history``, ``plan`` and ``goal``.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.tools import tool

from langgoap import (
    ActionOverrides,
    ActionResult,
    ActionSpec,
    GoalSpec,
    GoapGraph,
    GoapResult,
    Plan,
    create_goap_agent,
)

GOAL = GoalSpec(conditions={"published": True})


def _actions() -> list[ActionSpec]:
    return [
        ActionSpec(
            name="research",
            effects={"have_brief": True},
            execute=lambda ws: {"have_brief": True},
        ),
        ActionSpec(
            name="write",
            preconditions={"have_brief": True},
            effects={"published": True},
            execute=lambda ws: {"published": True},
        ),
    ]


def _agent() -> Any:
    @tool
    def research(topic: str) -> str:
        """Research a topic."""
        return "brief"

    @tool
    def write(topic: str) -> str:
        """Write and publish."""
        return "done"

    return create_goap_agent(
        [research, write],
        GOAL,
        actions={
            "research": ActionOverrides(effects={"have_brief": True}),
            "write": ActionOverrides(
                preconditions={"have_brief": True}, effects={"published": True}
            ),
        },
    )


def _through_goap_graph(driver: Any) -> Any:
    return driver.invoke(GoapGraph(_actions()), GOAL, {"topic": "x"})


def _through_compile(driver: Any) -> Any:
    graph = GoapGraph(_actions())
    return driver.invoke_compiled(
        graph.compile(), graph.initial_state(GOAL, {"topic": "x"})
    )


def _through_agent(driver: Any) -> Any:
    agent = _agent()
    return driver.invoke_compiled(
        agent, {"goal": agent.goap_goal, "world_state": {"topic": "x"}}
    )


ENTRY_POINTS = {
    "GoapGraph.invoke": _through_goap_graph,
    "compile().invoke": _through_compile,
    "create_goap_agent": _through_agent,
}


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_the_reader_gives_typed_history_plan_and_goal(driver: Any, entry: str) -> None:
    result = GoapResult(ENTRY_POINTS[entry](driver))

    assert result.succeeded
    assert all(isinstance(r, ActionResult) for r in result.history)
    assert [r.action_name for r in result.history] == ["research", "write"]
    assert isinstance(result.plan, Plan)
    assert result.plan.action_names == ["research", "write"]
    assert isinstance(result.goal, GoalSpec)
    assert result.goal.conditions == GOAL.conditions


def test_every_entry_point_reads_the_same(driver: Any) -> None:
    def read(entry: str) -> tuple[Any, ...]:
        result = GoapResult(ENTRY_POINTS[entry](driver))
        return (
            result.status,
            [(r.action_name, r.success) for r in result.history],
            result.plan.action_names if result.plan else None,
            dict(result.goal.conditions) if result.goal else None,
            result.actions,
        )

    readings = {entry: read(entry) for entry in ENTRY_POINTS}
    assert len(set(map(repr, readings.values()))) == 1, readings


def test_a_result_with_no_plan_reads_none(driver: Any) -> None:
    graph = GoapGraph([ActionSpec(name="noop", effects={"x": True})])
    result = GoapResult(
        driver.invoke_compiled(
            graph.compile(), graph.initial_state(GOAL, {"topic": "x"})
        )
    )

    assert result.status == "no_plan"
    assert result.plan is None
    assert list(result.history) == []


def test_reading_typed_fields_leaves_the_state_json_native(driver: Any) -> None:
    graph = GoapGraph(_actions())
    raw = driver.invoke_compiled(
        graph.compile(), graph.initial_state(GOAL, {"topic": "x"})
    )
    result = GoapResult(raw)
    _ = (result.history, result.plan, result.goal)

    assert isinstance(result["execution_history"][0], dict)
    assert isinstance(result["plan"], dict)
    assert dict(result) == dict(raw)
