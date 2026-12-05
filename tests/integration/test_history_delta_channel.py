"""``execution_history`` on LangGraph's ``DeltaChannel`` (#142).

A checkpoint stores only the entries a step appended (plus a periodic
snapshot), and the history is rebuilt by replaying ancestor writes.  What a
run, a resumed thread, a time-travelled checkpoint or an old thread sees
must not change.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.graph import builder as builder_module
from langgoap.graph import state as state_module


def _chain(n: int) -> list[ActionSpec]:
    return [
        ActionSpec(
            f"s{i}",
            {f"k{i}": True} if i else {},
            {f"k{i + 1}": True},
            execute=(lambda i: lambda ws: {f"k{i + 1}": True})(i),
        )
        for i in range(n)
    ]


class _Gate:
    """An outside fact the wait senses; ``notify`` makes it look again."""

    def __init__(self) -> None:
        self.go = False

    def __call__(self, ws: dict[str, Any]) -> dict[str, Any]:
        return {"go": self.go}


def _run(graph: GoapGraph, n: int, saver: Any, thread: str = "t") -> Any:
    compiled = graph.compile(checkpointer=saver)
    config = {"configurable": {"thread_id": thread}, "recursion_limit": 10 * n + 50}
    compiled.invoke(graph.initial_state(GoalSpec({f"k{n}": True}), {}), config)
    return compiled, config


def test_the_channel_is_a_delta_channel() -> None:
    from langgraph.channels.delta import DeltaChannel

    assert isinstance(state_module._HISTORY_CHANNEL, DeltaChannel)


def test_only_latest_only_savers_get_the_append_reducer() -> None:
    # No checkpointer (a subgraph, or the platform's saver) and savers that
    # keep the ancestors get the delta channel.
    for saver in (None, False, InMemorySaver(), object()):
        assert not state_module.keeps_latest_checkpoint_only(saver)
        assert state_module.channels_for(saver) is state_module.GoapStateChannels
    # The shallow savers themselves: tests/integration/test_history_channel_backends.py


def test_history_past_the_snapshot_interval_is_rebuilt_whole() -> None:
    n = 120  # more than two snapshot intervals
    saver = InMemorySaver()
    compiled, config = _run(GoapGraph(_chain(n), max_actions=n + 5), n, saver)

    history = compiled.get_state(config).values["execution_history"]
    assert [h["action_name"] for h in history] == [f"s{i}" for i in range(n)]


def test_an_earlier_checkpoint_sees_the_history_of_its_time() -> None:
    saver = InMemorySaver()
    compiled, config = _run(GoapGraph(_chain(6)), 6, saver)

    lengths = [
        len(snapshot.values.get("execution_history") or [])
        for snapshot in compiled.get_state_history(config)
    ]
    # Newest first: the history only ever shrinks walking back in time.
    assert lengths[0] == 6
    assert lengths == sorted(lengths, reverse=True)
    assert set(range(7)) <= set(lengths)


def test_the_async_saver_path_rebuilds_the_same_history() -> None:
    saver = InMemorySaver()
    graph = GoapGraph(_chain(8))
    compiled = graph.compile(checkpointer=saver)
    config = {"configurable": {"thread_id": "a"}}

    async def go() -> Any:
        await compiled.ainvoke(graph.initial_state(GoalSpec({"k8": True}), {}), config)
        return await compiled.aget_state(config)

    snapshot = asyncio.run(go())
    assert [h["action_name"] for h in snapshot.values["execution_history"]] == [
        f"s{i}" for i in range(8)
    ]


def test_a_fresh_start_on_an_old_thread_still_resets_the_history() -> None:
    gate = _Gate()
    wait = ActionSpec.wait("await_go", {"go": False}, {"go": True})
    work = ActionSpec("work", {"go": True}, {"done": True}, execute=lambda ws: None)
    graph = GoapGraph(
        [wait, work],
        goal=GoalSpec({"done": True}),
        sensors=[gate],
        checkpointer=InMemorySaver(),
    )
    graph.start({"go": False, "done": False}, thread_id="x")
    gate.go = True
    graph.notify("x")
    first = graph.compiled.get_state({"configurable": {"thread_id": "x"}})
    assert len(first.values["execution_history"]) == 2

    gate.go = False
    graph.start({"go": False, "done": False}, thread_id="x", fresh=True)
    again = graph.compiled.get_state({"configurable": {"thread_id": "x"}})
    # The new run is paused in its wait, which is recorded only when it ends.
    assert again.values["execution_history"] == []


def test_a_thread_checkpointed_before_the_change_keeps_its_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Write a paused thread with the old append reducer (the schema shallow
    # savers still get)...
    legacy = state_module._LatestOnlyChannels
    saver = InMemorySaver()
    gate = _Gate()
    actions = [
        ActionSpec("a", {}, {"a": True}, execute=lambda ws: None),
        ActionSpec.wait("await_go", {"a": True, "go": False}, {"go": True}),
        ActionSpec("b", {"go": True}, {"done": True}, execute=lambda ws: None),
    ]
    goal = GoalSpec({"done": True})
    with monkeypatch.context() as patch:
        patch.setattr(builder_module, "channels_for", lambda saver: legacy)
        old = GoapGraph(actions, goal=goal, sensors=[gate], checkpointer=saver)
        old.start({"a": False, "go": False, "done": False}, thread_id="old")
    stored = saver.get_tuple({"configurable": {"thread_id": "old"}})
    assert isinstance(stored.checkpoint["channel_values"]["execution_history"], list)

    # ...and finish it with the delta channel.
    new = GoapGraph(actions, goal=goal, sensors=[gate], checkpointer=saver)
    gate.go = True
    result = new.notify("old")

    assert result["status"] == "goal_achieved"
    assert [r.action_name for r in result["execution_history"]] == [
        "a",
        "await_go",
        "b",
    ]
