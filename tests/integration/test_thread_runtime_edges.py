"""Edges of the thread runtime the main thread-API tests do not reach (#234).

Pinned down before the runtime moved out of ``GoapGraph``: a coroutine
``on_stop``, a queued ``start`` on a thread that already exists, a broadcast
that meets a wait this graph does not define, and a graph whose thread API
has no checkpointer to list threads from.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph


def test_a_coroutine_on_stop_is_awaited_by_the_async_methods() -> None:
    stopped: list[tuple[str, str]] = []

    async def on_stop(thread_id: str, state: Any) -> None:
        await asyncio.sleep(0)
        stopped.append((thread_id, state.status))

    graph = GoapGraph(
        [ActionSpec("flip", {"done": False}, {"done": True})],
        goal={"done": True},
        on_stop=on_stop,
    )

    asyncio.run(graph.astart({"done": False}, thread_id="t"))

    assert stopped == [("t", "goal_achieved")]


def test_a_queued_start_on_a_thread_created_meanwhile_is_skipped_with_a_warning(
    driver: Any, caplog: pytest.LogCaptureFixture
) -> None:
    graph: GoapGraph
    queued: list[Any] = []

    def spawn(ws: dict[str, Any]) -> dict[str, Any]:
        # Both queued during this run, while "b" does not exist yet; the
        # first creates it, so the second must not run.
        queued.append(graph.start({"done": False}, thread_id="b", goal={"done": True}))
        queued.append(graph.start({"done": False}, thread_id="b", goal={"done": True}))
        return {"spawned": True}

    graph = GoapGraph(
        [
            ActionSpec("spawn", {"spawned": False}, {"spawned": True}, execute=spawn),
            ActionSpec("flip", {"done": False}, {"done": True}),
        ],
    )
    goal = GoalSpec({"spawned": True})

    with caplog.at_level(logging.WARNING, logger="langgoap"):
        if driver.name == "sync":
            result = graph.start({"spawned": False}, thread_id="a", goal=goal)
        else:
            result = asyncio.run(
                graph.astart({"spawned": False}, thread_id="a", goal=goal)
            )

    assert result is not None and result.status == "goal_achieved"
    assert queued == [None, None]
    assert graph.waiting("b") is None
    verb = "start" if driver.name == "sync" else "astart"
    skipped = [
        r.getMessage() for r in caplog.records if "Skipping queued" in r.getMessage()
    ]
    assert len(skipped) == 1
    assert f"Skipping queued {verb}()" in skipped[0]
    assert "'b' already exists" in skipped[0]


def test_notify_all_leaves_a_wait_this_graph_does_not_define(driver: Any) -> None:
    saver = InMemorySaver()
    facts = {"ready": False}
    first = GoapGraph(
        [
            ActionSpec.wait("await_ready", {"ready": False}, {"ready": True}),
            ActionSpec("go", {"ready": True}, {"gone": True}),
        ],
        goal={"gone": True},
        sensors=[lambda ws: dict(facts)],
        checkpointer=saver,
    )
    first.start(thread_id="other")
    assert first.waiting_action("other") == "await_ready"
    # A sibling graph on the same checkpointer, without that wait.
    sibling = GoapGraph(
        [ActionSpec("go", {}, {"gone": True})],
        goal={"gone": True},
        checkpointer=saver,
    )

    if driver.name == "sync":
        notified = sibling.notify_all()
    else:
        notified = asyncio.run(sibling.anotify_all())

    assert notified == {}
    assert first.waiting_action("other") == "await_ready"


def test_notify_all_needs_a_checkpointer_to_list_threads(driver: Any) -> None:
    graph = GoapGraph(
        [ActionSpec("go", {}, {"gone": True})],
        goal=GoalSpec({"gone": True}),
        checkpointer=False,
    )

    with pytest.raises(TypeError, match="needs a checkpointer"):
        if driver.name == "sync":
            graph.notify_all()
        else:
            asyncio.run(graph.anotify_all())


def test_cancelling_a_queued_call_while_it_drains_leaves_the_caller_alone() -> None:
    """A call queued during a run is drained after it; cancelling it then
    stops only that call, and the caller who started the drain returns."""
    graph: GoapGraph
    stopped: list[str] = []

    async def spawn(ws: dict[str, Any]) -> dict[str, Any]:
        assert graph.start(thread_id="b", goal={"b_done": True}) is None  # queued
        return {"spawned": True}

    async def slow(ws: dict[str, Any]) -> dict[str, Any]:
        # Running for "b", inside the drain that astart("a") holds.
        assert graph.cancel("b") == 1
        await asyncio.sleep(0.5)
        return {"b_done": True}

    graph = GoapGraph(
        [
            ActionSpec("spawn", {"spawned": False}, {"spawned": True}, aexecute=spawn),
            ActionSpec("finish_b", {}, {"b_done": True}, aexecute=slow),
        ],
        on_stop=lambda thread_id, state: stopped.append(thread_id),
    )

    async def main() -> Any:
        return await graph.astart(
            {"spawned": False}, thread_id="a", goal=GoalSpec({"spawned": True})
        )

    result = asyncio.run(main())

    assert result is not None and result.status == "goal_achieved"
    assert stopped == ["a"]  # "b" was cancelled mid-run: no on_stop for it
    assert graph.waiting("b") is None
    assert len(graph._threads.dispatcher.mailboxes) == 0


class _SlowStore(InMemorySaver):
    """A checkpointer whose async reads time out, as a remote store's can."""

    async def aget_tuple(self, config: Any) -> Any:
        raise asyncio.TimeoutError("checkpoint read timed out")


def test_a_timeout_the_step_raises_reaches_the_caller_as_is() -> None:
    graph = GoapGraph(
        [ActionSpec("flip", {"done": False}, {"done": True})],
        goal={"done": True},
        checkpointer=_SlowStore(),
    )

    async def main() -> Any:
        # fresh=True skips the existence check made before the call is
        # posted, so the read happens inside the step, under the deadline.
        return await graph.astart(
            {"done": False}, thread_id="t", fresh=True, timeout=30
        )

    with pytest.raises(asyncio.TimeoutError) as raised:
        asyncio.run(main())

    assert str(raised.value) == "checkpoint read timed out"
    assert len(graph._threads.dispatcher.mailboxes) == 0
