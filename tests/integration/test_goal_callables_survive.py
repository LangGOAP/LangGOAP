"""A goal's callables survive for as long as a run needs them (#131).

A goal's callable ``value`` and its ``metrics`` cannot be checkpointed, so
the JSON state carries a token and the process keeps the object.  That
cache evicted the oldest token after 1024 goals, and a run still in flight
then silently planned with ``value=1.0``.  Now:

* a goal a ``GoapGraph`` run uses (``invoke``, a thread until it stops) is
  pinned and never evicted;
* the graph rebinds its own ``goal=`` by declarative form, as actions are
  rebound by name, so a run resumed in a new process gets the callables;
* a token nothing can resolve fails the run with a clear error instead of
  substituting a default.
"""

from __future__ import annotations

import gc
from typing import Any, Callable

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.graph.state import goal_from_state, goal_to_state
from tests.parity import Do, Notify, Start

#: More than the cache holds, so anything unpinned and unread is evicted.
CHURN = 2000


def _churn() -> None:
    """Many other goals with callables pass through the process."""
    for i in range(CHURN):
        goal_to_state(GoalSpec(conditions={"other": i}, value=lambda ws: 1.0))
    gc.collect()


def _value(ws: Any) -> float:
    return 42.0


def test_a_goal_still_in_use_is_not_evicted() -> None:
    goal = GoalSpec(conditions={"a": True}, value=_value)
    data = goal_to_state(goal)
    for _ in range(CHURN):
        goal_to_state(GoalSpec(conditions={"a": True}, value=lambda ws: 1.0))
        # A run in flight reads its goal at every node.
        assert goal_from_state(data) is goal


class _Kitchen:
    def __init__(self) -> None:
        self.state = "cooking"

    def sense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        return {"kitchen": self.state}

    def ready(self) -> None:
        self.state = "ready"


def _waiting_graph(
    kitchen: _Kitchen, *, checkpointer: Any = None, goal: Any = None
) -> GoapGraph:
    return GoapGraph(
        [
            ActionSpec.wait(
                "await_kitchen", {"kitchen": "cooking"}, {"kitchen": "ready"}
            ),
            ActionSpec("dispatch", {"kitchen": "ready"}, {"delivered": True}),
        ],
        sensors=[kitchen.sense],
        checkpointer=checkpointer,
        goal=goal,
    )


def test_a_paused_thread_keeps_its_goal_after_the_caller_lets_go(
    driver: Any,
) -> None:
    kitchen = _Kitchen()
    graph = _waiting_graph(kitchen)
    steps = [
        # The goal is built here and referenced by nothing but the run.
        Start(goal=GoalSpec(conditions={"delivered": True}, value=_value)),
        Do(_churn),
        Do(kitchen.ready),
        Notify({"kind": "kitchen.ready"}),
    ]

    outcomes = driver.run(graph, steps)

    paused, woken = outcomes[0].result, outcomes[-1].result
    assert paused.interrupt is not None
    assert woken.status == "goal_achieved"
    assert woken["goal"].value is _value


def test_the_graph_rebinds_its_own_goal_in_a_new_process(driver: Any) -> None:
    saver = InMemorySaver()
    kitchen = _Kitchen()

    def make_goal(value: Callable[[Any], float]) -> GoalSpec:
        return GoalSpec(conditions={"delivered": True}, value=value)

    first = _waiting_graph(kitchen, checkpointer=saver, goal=make_goal(_value))
    assert driver.run(first, [Start()])[0].result.interrupt is not None
    # The first process goes away, and its goal with it.
    del first
    _churn()

    def restarted_value(ws: Any) -> float:
        return 7.0

    second = _waiting_graph(
        kitchen, checkpointer=saver, goal=make_goal(restarted_value)
    )
    kitchen.ready()
    woken = driver.run(second, [Notify({"kind": "kitchen.ready"})])[0].result

    assert woken.status == "goal_achieved"
    assert woken["goal"].value is restarted_value


def test_a_goal_nothing_can_resolve_fails_the_run_clearly(driver: Any) -> None:
    from langgoap.graph.state import GoalUnavailableError

    graph = GoapGraph(
        [ActionSpec("go", {"gone": False}, {"gone": True}, execute=lambda ws: {})]
    )
    compiled = graph.compile(
        checkpointer=InMemorySaver(), interrupt_before=["executor"]
    )
    config = {"configurable": {"thread_id": "raw"}}
    driver.invoke_compiled(
        compiled,
        graph.initial_state(
            GoalSpec(conditions={"gone": True}, value=lambda ws: 5.0),
            {"gone": False},
        ),
        config,
    )
    _churn()  # the paused run is not reading its goal, so it is evicted

    with pytest.raises(GoalUnavailableError, match="value"):
        driver.invoke_compiled(compiled, None, config)


def test_a_goal_a_stuck_handler_creates_lives_through_the_run(driver: Any) -> None:
    from langgoap.stuck import StuckHandlerResult

    def recovered_value(ws: Any) -> float:
        return 3.0

    class _SwitchGoal:
        def handle_stuck(self, state: Any, reason: Any) -> StuckHandlerResult:
            return StuckHandlerResult.replan(
                handler_name="switch",
                message="aim lower",
                # Built here: the handler keeps no reference to it.
                new_goal=GoalSpec(conditions={"b": True}, value=recovered_value),
            )

    graph = GoapGraph(
        [
            ActionSpec(
                "make_b",
                effects={"b": True},
                execute=lambda ws: (_churn(), {"b": True})[1],
            )
        ],
        stuck_handlers=[_SwitchGoal()],
    )

    result = driver.invoke(graph, GoalSpec(conditions={"unreachable": True}), {})

    assert result.status == "goal_achieved"
    assert result["goal"].value is recovered_value


# --------------------------------------------------------------------------- no leaks


def _checkpointed_goal(graph: GoapGraph, thread_id: str = "t") -> Any:
    """The raw ``goal`` channel value, with its token, from the thread's checkpoint."""
    return graph.compiled.get_state({"configurable": {"thread_id": thread_id}}).values[
        "goal"
    ]


def _still_cached(data: Any) -> bool:
    goal = goal_from_state(data)
    return isinstance(goal, GoalSpec) and goal.value is _value


def test_a_thread_that_stops_lets_its_goal_go(driver: Any) -> None:
    graph = GoapGraph(
        [ActionSpec("go", effects={"g": True}, execute=lambda ws: {"g": True})]
    )
    steps = [Start(goal=GoalSpec(conditions={"g": True}, value=_value))]
    assert driver.run(graph, steps)[0].result.status == "goal_achieved"
    data = _checkpointed_goal(graph)
    assert _still_cached(data)

    _churn()

    assert not _still_cached(data)  # unpinned when the run stopped


def test_a_fresh_start_lets_the_previous_goal_go(driver: Any) -> None:
    kitchen = _Kitchen()
    graph = _waiting_graph(kitchen)
    driver.run(
        graph, [Start(goal=GoalSpec(conditions={"delivered": True}, value=_value))]
    )
    first = _checkpointed_goal(graph)
    driver.run(
        graph,
        [
            Start(
                goal=GoalSpec(conditions={"delivered": True}, value=_value),
                fresh=True,
            )
        ],
    )
    second = _checkpointed_goal(graph)

    _churn()

    assert not _still_cached(first)
    assert _still_cached(second)  # the thread is paused on it


# --------------------------------------------------------------------------- collection


_COLLECT_UNDER_LOCK = """
import gc
from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.graph import state

graph = GoapGraph(
    [ActionSpec.wait("await_x", {"x": False}, {"x": True})],
    goal=GoalSpec({"x": True}, value=lambda ws: 1.0),
    sensors=[lambda ws: {"x": False}],
)
graph.start({"x": False}, thread_id="t")
assert state._PINNED, "the waiting thread pins its goal"
# Collection runs wherever an allocation triggers it, including inside the
# goal codec's critical section; the graph's finalizer must not deadlock.
with state._LIVE_LOCK:
    del graph
    gc.collect()
state.release_goal_tokens([])  # the next codec call applies deferred releases
assert not state._PINNED, dict(state._PINNED)
print("ok")
"""


def test_collecting_a_graph_inside_the_goal_codec_does_not_deadlock() -> None:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-c", _COLLECT_UNDER_LOCK],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"
