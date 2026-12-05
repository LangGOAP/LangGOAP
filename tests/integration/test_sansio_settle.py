"""Settling an action's outcome is one step function for both drivers (#146).

``Observation.settle_steps`` decides how an action's outcome reaches the
world state (declared, merged or observed effects; a wait that looks with
``on_resume`` and the sensors) and yields the sensor work to the driver.
These tests pin the path the thread API's matrix cannot reach: a wait
resumed with a plain ``Command(resume=...)``, as from another process that
has no cached look, under both drivers.
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langgoap import ActionSpec, GoalSpec, GoapGraph
from tests.parity import Driver

DRIVERS = [Driver("sync"), Driver("async")]


class _Kitchen:
    def __init__(self) -> None:
        self.status = "cooking"
        self.reads: list[dict[str, Any]] = []

    def sense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        self.reads.append(dict(world_state))
        return {"kitchen": self.status}


def _graph(kitchen: _Kitchen, on_resume: Any = None) -> Any:
    actions = [
        ActionSpec.wait(
            "await_kitchen",
            {"kitchen": "cooking"},
            {"kitchen": "ready"},
            on_resume=on_resume,
        ),
        ActionSpec("dispatch", {"kitchen": "ready"}, {"delivered": True}),
    ]
    graph = GoapGraph(actions, sensors=[kitchen.sense])
    return graph, graph.compile(checkpointer=InMemorySaver())


def _mark_checked(world_state: dict[str, Any]) -> None:
    world_state["checked"] = world_state.get("checked", 0) + 1


def _run(driver: Driver, kitchen: _Kitchen, on_resume: Any) -> list[Any]:
    graph, compiled = _graph(kitchen, on_resume)
    config = {"configurable": {"thread_id": "t"}}
    start = graph.initial_state(GoalSpec({"delivered": True}), {"kitchen": "cooking"})
    first = driver.invoke_compiled(compiled, start, config)
    still = driver.invoke_compiled(compiled, Command(resume="woken"), config)
    kitchen.status = "ready"
    done = driver.invoke_compiled(compiled, Command(resume="woken"), config)
    return [first, still, done]


@pytest.mark.parametrize("driver", DRIVERS, ids=repr)
def test_a_plain_resume_looks_with_on_resume_and_the_sensors(driver: Driver) -> None:
    kitchen = _Kitchen()
    first, still, done = _run(driver, kitchen, _mark_checked)

    assert "__interrupt__" in first
    assert "__interrupt__" in still  # nothing changed: still waiting
    assert "__interrupt__" not in done
    assert done["status"] == "goal_achieved"
    assert done["world_state"]["kitchen"] == "ready"
    # on_resume ran on each resume, before the sensors read the state, and
    # a resume that found nothing new kept what it wrote.
    assert done["world_state"]["checked"] == 2
    seen = [r["checked"] for r in kitchen.reads if "checked" in r]
    assert seen[:2] == [1, 2]


def test_both_drivers_settle_a_plain_resume_the_same_way() -> None:
    def run(driver: Driver) -> list[Any]:
        kitchen = _Kitchen()
        results = _run(driver, kitchen, _mark_checked)
        return [
            (r.get("status"), r.get("world_state"), "__interrupt__" in r)
            for r in results
        ] + [kitchen.reads]

    assert run(Driver("sync")) == run(Driver("async"))


def test_an_async_on_resume_runs_under_the_async_driver_only() -> None:
    async def mark(world_state: dict[str, Any]) -> None:
        world_state["checked"] = 1

    *_, done = _run(Driver("async"), _Kitchen(), mark)
    assert done["status"] == "goal_achieved"
    assert done["world_state"]["checked"] == 1

    graph, compiled = _graph(_Kitchen(), mark)
    config = {"configurable": {"thread_id": "t"}}
    compiled.invoke(
        graph.initial_state(GoalSpec({"delivered": True}), {"kitchen": "cooking"}),
        config,
    )
    # Under the sync driver the wait fails, naming the async methods to use.
    failed = compiled.invoke(Command(resume="woken"), config)
    errors = [r.get("error") or "" for r in failed["execution_history"]]
    assert any("async on_resume" in e for e in errors), errors
