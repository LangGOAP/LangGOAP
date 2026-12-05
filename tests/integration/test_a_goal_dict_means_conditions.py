"""The same goal dict means the same goal at every entry point (#192).

``GoapGraph(goal={...})``, ``invoke(goal, ...)`` and ``start(goal=...)``
read a plain dict as goal conditions.  ``initial_state`` and a raw
``{"goal": {...}}`` input to the compiled graph used to read it as an
already serialised goal, so ``{"charged": True}`` became an empty goal that
was "achieved" at once.  A serialised goal is tagged with ``kind``; a dict
without the tag (or the ``conditions`` / ``goals`` keys of an untagged
pre-0.2 form) is conditions.
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph, MultiGoal
from langgoap.graph.state import goal_to_state

CONDITIONS = {"charged": True}
WORLD = {"charged": False}


def _graph() -> GoapGraph:
    return GoapGraph(
        [
            ActionSpec(
                "charge",
                {"charged": False},
                {"charged": True},
                execute=lambda ws: {"charged": True},
            )
        ],
        checkpointer=InMemorySaver(),
    )


def _config(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


def test_invoke_reads_a_dict_as_conditions(driver: Any) -> None:
    result = driver.invoke(_graph(), CONDITIONS, dict(WORLD), _config("i"))

    assert result.actions == ["charge"]


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_initial_state_reads_a_dict_as_conditions(asynchronous: bool) -> None:
    graph = _graph()
    graph_input = graph.initial_state(CONDITIONS, dict(WORLD))

    out = (
        await graph.compiled.ainvoke(graph_input, _config("a"))
        if asynchronous
        else graph.compiled.invoke(graph_input, _config("s"))
    )

    assert out["status"] == "goal_achieved"
    assert out["plan"]["actions"][0]["name"] == "charge"
    assert out["world_state"] == {"charged": True}


def test_a_raw_goal_input_reads_a_dict_as_conditions() -> None:
    graph = _graph()

    out = graph.compiled.invoke(
        {"goal": CONDITIONS, "world_state": dict(WORLD)}, _config("r")
    )

    assert out["world_state"] == {"charged": True}


def test_start_reads_a_dict_as_conditions(driver: Any) -> None:
    from tests.parity import Start

    graph = GoapGraph(_graph().actions, goal=CONDITIONS, checkpointer=InMemorySaver())
    outcomes = driver.run(graph, [Start(dict(WORLD))])

    assert outcomes[-1].result.actions == ["charge"]


@pytest.mark.parametrize(
    "goal",
    [GoalSpec(conditions=CONDITIONS), MultiGoal([GoalSpec(conditions=CONDITIONS)])],
    ids=["goal", "multi"],
)
def test_a_serialised_goal_still_passes_through(goal: Any) -> None:
    data = goal.to_dict()

    assert goal_to_state(data) == data


def test_an_untagged_pre_0_2_goal_still_passes_through() -> None:
    legacy = {"conditions": CONDITIONS}

    assert goal_to_state(legacy) == legacy


def test_a_conditions_dict_is_tagged_as_a_goal() -> None:
    assert goal_to_state(CONDITIONS) == GoalSpec(conditions=CONDITIONS).to_dict()
