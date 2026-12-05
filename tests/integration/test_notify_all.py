"""Broadcast a world change to the waiting threads it can affect (#166).

``GoapGraph.notify_all(event=None, *, keys=None)`` / ``anotify_all`` finds
the waiting threads in the checkpointer and notifies only those whose
pending wait could end: its watched keys (effect keys, ``observe``,
``always_observe``) meet ``keys``, and its ``wakes_on`` (#122) accepts the
event.  The others are not sensed and not run.  It returns the threads it
notified, each mapped to what :meth:`GoapGraph.notify` returned.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoapGraph
from tests.parity import Driver, Resume, Start

WEATHER_THREADS = [f"t{i}" for i in range(3)]
KITCHEN_THREADS = [f"t{i}" for i in range(3, 10)]


class _World:
    def __init__(self) -> None:
        self.facts = {"weather_ok": False, "kitchen_ready": False}
        self.reads = 0

    def sense(self, ws: dict[str, Any]) -> dict[str, Any]:
        self.reads += 1
        return dict(self.facts)


def _graph(world: _World, saver: InMemorySaver | None = None) -> GoapGraph:
    actions = [
        ActionSpec.wait(
            "await_weather",
            {"weather_ok": False},
            {"weather_ok": True},
            wakes_on=("weather.changed",),
        ),
        ActionSpec.wait(
            "await_kitchen",
            {"kitchen_ready": False},
            {"kitchen_ready": True},
            wakes_on=("kitchen.ready",),
        ),
        ActionSpec(
            "deliver",
            {"weather_ok": True, "kitchen_ready": True},
            {"delivered": True},
            execute=lambda ws: {"delivered": True},
        ),
    ]
    return GoapGraph(
        actions,
        goal={"delivered": True},
        sensors=[world.sense],
        checkpointer=saver or InMemorySaver(),
    )


def _start_ten(graph: GoapGraph, world: _World, driver: Driver) -> None:
    """Three threads end up in await_weather, seven in await_kitchen."""
    world.facts = {"weather_ok": False, "kitchen_ready": True}
    driver.run(graph, [Start(thread_id=t) for t in WEATHER_THREADS])
    world.facts = {"weather_ok": True, "kitchen_ready": False}
    driver.run(graph, [Start(thread_id=t) for t in KITCHEN_THREADS])
    world.facts = {"weather_ok": False, "kitchen_ready": False}
    assert {graph.waiting_action(t) for t in WEATHER_THREADS} == {"await_weather"}
    assert {graph.waiting_action(t) for t in KITCHEN_THREADS} == {"await_kitchen"}


def _notify_all(graph: GoapGraph, driver: Driver, *args: Any, **kwargs: Any) -> Any:
    if driver.name == "async":
        return asyncio.run(graph.anotify_all(*args, **kwargs))
    return graph.notify_all(*args, **kwargs)


def test_a_change_to_a_key_wakes_only_the_threads_that_watch_it(
    driver: Driver,
) -> None:
    world = _World()
    graph = _graph(world)
    _start_ten(graph, world, driver)
    world.facts["weather_ok"] = True
    reads = world.reads

    results = _notify_all(graph, driver, keys=["weather_ok"])

    assert sorted(results) == WEATHER_THREADS
    assert world.reads - reads == 3  # the seven kitchen threads were not sensed
    assert {results[t].status for t in WEATHER_THREADS} == {"goal_achieved"}
    assert {graph.waiting_action(t) for t in KITCHEN_THREADS} == {"await_kitchen"}


def test_an_event_wakes_only_the_waits_that_listen_to_it(driver: Driver) -> None:
    world = _World()
    graph = _graph(world)
    _start_ten(graph, world, driver)
    world.facts["kitchen_ready"] = True
    reads = world.reads

    results = _notify_all(graph, driver, {"kind": "kitchen.ready"})

    assert sorted(results) == sorted(KITCHEN_THREADS)
    assert world.reads - reads == 7
    assert {graph.waiting_action(t) for t in KITCHEN_THREADS} == {None}
    assert {graph.waiting_action(t) for t in WEATHER_THREADS} == {"await_weather"}


def test_no_filter_looks_at_every_waiting_thread(driver: Driver) -> None:
    world = _World()
    graph = _graph(world)
    _start_ten(graph, world, driver)
    world.facts["weather_ok"] = True
    reads = world.reads

    results = _notify_all(graph, driver)

    assert sorted(results) == sorted(WEATHER_THREADS + KITCHEN_THREADS)
    assert world.reads - reads == 10
    assert {results[t].status for t in WEATHER_THREADS} == {"goal_achieved"}
    # Looked at, nothing changed: still waiting, with the state it had.
    assert {results[t].interrupt["action"] for t in KITCHEN_THREADS} == {
        "await_kitchen"
    }


def test_threads_started_by_another_graph_are_found_in_the_checkpointer(
    driver: Driver,
) -> None:
    world = _World()
    saver = InMemorySaver()
    _start_ten(_graph(world, saver), world, driver)
    other = _graph(world, saver)  # a fresh process, in effect: empty cache
    world.facts["weather_ok"] = True

    results = _notify_all(other, driver, keys=["weather_ok"])

    assert sorted(results) == WEATHER_THREADS


def test_finished_threads_and_questions_are_left_alone(driver: Driver) -> None:
    world = _World()
    actions = [
        ActionSpec(
            "deliver",
            {"approved": False},
            {"delivered": True},
            require_human_approval=True,
        )
    ]
    graph = GoapGraph(
        actions,
        goal={"delivered": True},
        sensors=[world.sense],
        checkpointer=InMemorySaver(),
    )
    driver.run(graph, [Start({"approved": False}, thread_id="q")])
    driver.run(
        graph,
        [Start({"approved": False}, thread_id="done"), Resume(True, thread_id="done")],
    )
    reads = world.reads

    assert _notify_all(graph, driver) == {}
    assert world.reads == reads
    assert graph.waiting("q")["type"] == "goap_action_approval"


def test_keys_must_be_an_iterable_of_keys() -> None:
    graph = _graph(_World())
    with pytest.raises(TypeError, match="keys"):
        graph.notify_all(keys="weather_ok")
