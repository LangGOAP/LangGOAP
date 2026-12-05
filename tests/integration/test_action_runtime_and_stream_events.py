"""Actions reach LangGraph's runtime, and the loop streams its progress (#144).

* ``execute`` / ``aexecute`` may take a ``runtime`` (LangGraph's ``Runtime``:
  store, context, stream writer) or a ``config`` (``RunnableConfig``)
  parameter, found by name or annotation as LangGraph does for nodes.
  One-argument actions are unchanged.
* The loop writes structured custom stream events, read with
  ``stream(..., stream_mode="custom")``: ``plan_created``, ``replan``,
  ``step_started``, ``step_finished``, ``wait``, ``goal_achieved`` and
  ``failed``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime
from langgraph.store.memory import InMemoryStore

from langgoap import ActionSpec, GoalSpec, GoapAction, GoapGraph

GOAL = GoalSpec({"done": True})


def _stream(
    driver: Any, graph: GoapGraph, goal: Any, ws: dict, **compile_kw: Any
) -> list[Any]:
    compiled = graph.compile(**compile_kw)
    payload = graph.initial_state(goal, ws)
    config = {"configurable": {"thread_id": "s"}}
    if driver.name == "sync":
        return list(compiled.stream(payload, config, stream_mode="custom"))

    async def collect() -> list[Any]:
        return [
            c async for c in compiled.astream(payload, config, stream_mode="custom")
        ]

    return asyncio.run(collect())


def _invoke(driver: Any, graph: GoapGraph, goal: Any, **compile_kw: Any) -> Any:
    compiled = graph.compile(**compile_kw)
    payload = graph.initial_state(goal, {})
    config = {"configurable": {"thread_id": "r"}}
    if driver.name == "sync":
        return compiled.invoke(payload, config)
    return asyncio.run(compiled.ainvoke(payload, config))


# -- runtime and config --------------------------------------------------------


def test_an_action_can_take_the_runtime(driver: Any) -> None:
    store = InMemoryStore()
    store.put(("prefs",), "user", {"tone": "brief"})
    seen: dict[str, Any] = {}

    def write(ws: dict[str, Any], runtime: Runtime) -> dict[str, Any]:
        seen["tone"] = runtime.store.get(("prefs",), "user").value["tone"]
        runtime.stream_writer({"note": "writing"})
        return {"done": True}

    graph = GoapGraph([ActionSpec("write", {}, {"done": True}, execute=write)])
    chunks = _stream(driver, graph, GOAL, {}, store=store)

    assert seen == {"tone": "brief"}
    assert {"note": "writing"} in chunks


def test_an_action_can_take_the_config(driver: Any) -> None:
    seen: list[str] = []

    async def awrite(ws: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
        seen.append(config["configurable"]["thread_id"])
        return {"done": True}

    def write(ws: dict[str, Any], config: RunnableConfig) -> dict[str, Any]:
        seen.append(config["configurable"]["thread_id"])
        return {"done": True}

    action = ActionSpec("write", {}, {"done": True}, execute=write, aexecute=awrite)
    result = _invoke(driver, GoapGraph([action]), GOAL, checkpointer=InMemorySaver())

    assert result["status"] == "goal_achieved"
    assert seen == ["r"]


def test_injection_is_by_annotation_too(driver: Any) -> None:
    seen: list[Any] = []

    def write(ws: dict[str, Any], rt: Runtime) -> dict[str, Any]:
        seen.append(rt.store)
        return {"done": True}

    store = InMemoryStore()
    _invoke(
        driver,
        GoapGraph([ActionSpec("write", {}, {"done": True}, execute=write)]),
        GOAL,
        store=store,
    )

    assert seen == [store]


@dataclass
class Context:
    user: str


def test_a_class_based_action_gets_the_runtime_and_its_context(driver: Any) -> None:
    seen: list[str] = []

    class Greet(GoapAction):
        effects = {"done": True}

        def execute(
            self, state: dict[str, Any], runtime: Runtime[Context]
        ) -> dict[str, Any]:
            seen.append(runtime.context.user)
            return {"done": True}

    compiled = GoapGraph([Greet().to_spec()]).compile()
    payload = GoapGraph([Greet().to_spec()]).initial_state(GOAL, {})
    if driver.name == "sync":
        compiled.invoke(payload, context=Context(user="ada"))
    else:
        asyncio.run(compiled.ainvoke(payload, context=Context(user="ada")))

    assert seen == ["ada"]


def test_outside_a_graph_run_the_runtime_is_none() -> None:
    from langgoap.graph.nodes import GoapExecutor

    seen: list[Any] = []

    def write(ws: dict[str, Any], runtime: Runtime) -> dict[str, Any]:
        seen.append(runtime)
        return {"done": True}

    action = ActionSpec("write", {}, {"done": True}, execute=write)
    graph = GoapGraph([action])
    plan = graph.compile().invoke(graph.initial_state(GOAL, {}))["plan"]
    seen.clear()  # that run executed the action inside the graph
    GoapExecutor(actions=[action])({"plan": plan, "current_step": 0, "world_state": {}})

    assert seen == [None]


# -- stream events -------------------------------------------------------------


def _flaky() -> list[ActionSpec]:
    calls: list[int] = []

    def fetch(ws: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("down")
        return {"data": True}

    return [
        ActionSpec("fetch", {}, {"data": True}, execute=fetch, max_retries=1),
        ActionSpec(
            "report", {"data": True}, {"done": True}, execute=lambda ws: {"done": True}
        ),
    ]


def _events(chunks: list[Any]) -> list[dict[str, Any]]:
    return [c for c in chunks if isinstance(c, dict) and "event" in c]


@pytest.mark.parametrize("executor", ["sequential", "parallel"])
def test_the_loop_streams_its_progress(driver: Any, executor: str) -> None:
    events = _events(
        _stream(
            driver,
            GoapGraph(_flaky(), executor=executor),
            GOAL,
            {},
            checkpointer=InMemorySaver(),
        )
    )

    assert [e["event"] for e in events] == [
        "plan_created",
        "step_started",
        "step_finished",
        "replan",
        "step_started",
        "step_finished",
        "step_started",
        "step_finished",
        "goal_achieved",
    ]
    plan, _, failed, replan, *_ = events
    assert plan["actions"] == ["fetch", "report"] and plan["cost"] == 2.0
    assert failed == {
        "event": "step_finished",
        "thread_id": "s",
        "action": "fetch",
        "success": False,
        "error": "down",
    }
    assert replan["kind"] == "failure" and replan["actions"] == ["fetch", "report"]
    assert all(e["thread_id"] == "s" for e in events)


def test_a_failed_run_streams_failed(driver: Any) -> None:
    events = _events(_stream(driver, GoapGraph(_flaky()), GoalSpec({"nope": True}), {}))

    assert [e["event"] for e in events] == ["failed"]
    assert events[0]["status"] == "no_plan"


def test_a_wait_streams_wait_once_per_pause(driver: Any) -> None:
    wait = ActionSpec.wait("await_pay", {"paid": False}, {"paid": True})
    graph = GoapGraph([wait], sensors=[lambda ws: {"paid": False}])

    events = _events(
        _stream(
            driver,
            graph,
            GoalSpec({"paid": True}),
            {"paid": False},
            checkpointer=InMemorySaver(),
        )
    )

    assert [e["event"] for e in events] == ["plan_created", "step_started", "wait"]
    assert events[-1]["action"] == "await_pay"
    assert events[-1]["payload"]["type"] == "goap_action_wait"


def test_no_stream_no_cost(driver: Any) -> None:
    # invoke() streams nothing custom; the events are dropped without error.
    result = _invoke(driver, GoapGraph(_flaky()), GOAL, checkpointer=InMemorySaver())
    assert result["status"] == "goal_achieved"
