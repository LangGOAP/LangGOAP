"""A wait says which events can wake it (#122).

``ActionSpec.wait(..., wakes_on=...)`` takes the event kinds that can end the
wait, or a predicate on the event.  A notify whose event the wait does not
listen to runs no sensor and no graph: the thread stays as it is, the same
path an unchanged notify takes (#116).  The executor applies the same filter
to the resume value, so a compiled graph resumed with ``Command(resume=...)``
behaves the same.  An event with no kind, and a notify with no event, are
always looked at.
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langgoap import ActionSpec, GoalSpec, GoapGraph
from tests.parity import Do, Notify, Start


class _Gateway:
    """The outside world, and a sensor that counts how often it is read."""

    def __init__(self) -> None:
        self.up = False
        self.reads = 0

    def sense(self, ws: dict[str, Any]) -> dict[str, Any]:
        self.reads += 1
        return {"gateway_up": self.up}

    def restore(self) -> None:
        self.up = True


def _graph(gateway: _Gateway, wakes_on: Any) -> GoapGraph:
    actions = [
        ActionSpec.wait(
            "await_gateway",
            {"gateway_up": False},
            {"gateway_up": True},
            wakes_on=wakes_on,
        ),
        ActionSpec(
            "charge",
            {"gateway_up": True},
            {"charged": True},
            execute=lambda ws: {"charged": True},
        ),
    ]
    return GoapGraph(
        actions,
        goal={"charged": True},
        sensors=[gateway.sense],
        checkpointer=InMemorySaver(),
    )


START = Start({"gateway_up": False, "charged": False})
UNAVAILABLE = {"kind": "payment.unavailable"}
RESTORED = {"kind": "gateway.restored"}


def test_an_event_the_wait_does_not_listen_to_reads_nothing(driver: Any) -> None:
    gateway = _Gateway()
    graph = _graph(gateway, wakes_on=("gateway.restored",))
    driver.run(graph, [START])
    reads = gateway.reads

    outcomes = driver.run(graph, [Do(gateway.restore), Notify(UNAVAILABLE)])

    assert gateway.reads == reads  # no sensor ran, though the world moved
    assert outcomes[-1].waiting["action"] == "await_gateway"


def test_an_event_it_listens_to_ends_the_wait(driver: Any) -> None:
    gateway = _Gateway()
    graph = _graph(gateway, wakes_on=("gateway.restored",))

    outcomes = driver.run(
        graph, [START, Notify(UNAVAILABLE), Do(gateway.restore), Notify(RESTORED)]
    )

    assert outcomes[-1].result.status == "goal_achieved"
    assert outcomes[-1].result.actions == ["await_gateway", "charge"]


def test_a_predicate_sees_the_whole_event(driver: Any) -> None:
    gateway = _Gateway()
    graph = _graph(gateway, wakes_on=lambda event: event.get("status") == "operational")
    driver.run(graph, [START, Do(gateway.restore)])
    reads = gateway.reads

    ignored = driver.run(graph, [Notify({"kind": "gateway", "status": "degraded"})])
    assert gateway.reads == reads
    assert ignored[-1].waiting is not None

    woken = driver.run(graph, [Notify({"kind": "gateway", "status": "operational"})])
    assert woken[-1].result.status == "goal_achieved"


@pytest.mark.parametrize("event", [None, {"payload": 1}, 42])
def test_an_event_without_a_kind_is_always_looked_at(driver: Any, event: Any) -> None:
    gateway = _Gateway()
    graph = _graph(gateway, wakes_on=("gateway.restored",))

    outcomes = driver.run(graph, [START, Do(gateway.restore), Notify(event)])

    assert outcomes[-1].result.status == "goal_achieved"


def test_a_plain_string_event_is_its_own_kind(driver: Any) -> None:
    gateway = _Gateway()
    graph = _graph(gateway, wakes_on=("gateway.restored",))
    driver.run(graph, [START, Do(gateway.restore)])
    reads = gateway.reads

    driver.run(graph, [Notify("payment.unavailable")])
    assert gateway.reads == reads
    outcomes = driver.run(graph, [Notify("gateway.restored")])
    assert outcomes[-1].result.status == "goal_achieved"


def test_an_undeclared_wait_looks_at_every_event(driver: Any) -> None:
    gateway = _Gateway()
    graph = _graph(gateway, wakes_on=None)

    outcomes = driver.run(graph, [START, Do(gateway.restore), Notify(UNAVAILABLE)])

    assert outcomes[-1].result.status == "goal_achieved"


@pytest.mark.parametrize("asynchronous", [False, True])
async def test_a_compiled_graph_filters_the_resume_value(asynchronous: bool) -> None:
    gateway = _Gateway()
    graph = _graph(gateway, wakes_on=("gateway.restored",))
    compiled = graph.compiled
    config = {"configurable": {"thread_id": "t"}}
    start = graph.initial_state(
        GoalSpec({"charged": True}), {"gateway_up": False, "charged": False}
    )

    async def run(value: Any) -> Any:
        if asynchronous:
            return await compiled.ainvoke(value, config)
        return compiled.invoke(value, config)

    await run(start)
    gateway.restore()
    reads = gateway.reads

    paused = await run(Command(resume=UNAVAILABLE))
    assert gateway.reads == reads
    assert paused["__interrupt__"][0].value["action"] == "await_gateway"

    done = await run(Command(resume=RESTORED))
    assert done["status"] == "goal_achieved"


# --------------------------------------------------------------------------- declaring it


def test_only_a_wait_can_declare_wakes_on() -> None:
    with pytest.raises(ValueError, match="wakes_on"):
        ActionSpec("charge", {}, {"charged": True}, wakes_on=("x",))


def test_a_bare_string_is_refused() -> None:
    with pytest.raises(TypeError, match="wakes_on"):
        ActionSpec.wait("await_gateway", {}, {"gateway_up": True}, wakes_on="x")


def test_the_decorator_and_the_class_form_declare_it_too() -> None:
    from langgoap import GoapAction, goap_action

    @goap_action(effects={"gateway_up": True}, is_wait=True, wakes_on=["a"])
    def await_gateway(ws: dict[str, Any]) -> None:
        return None

    class AwaitGateway(GoapAction):
        effects = {"gateway_up": True}
        is_wait = True
        wakes_on = ("a",)

    assert await_gateway.wakes_on == ("a",)
    assert AwaitGateway().to_spec().wakes_on == ("a",)


def test_the_kinds_survive_to_dict_and_a_predicate_does_not() -> None:
    kinds = ActionSpec.wait("w", {}, {"up": True}, wakes_on=["a", "b"])
    predicate = ActionSpec.wait("w", {}, {"up": True}, wakes_on=lambda e: True)

    assert ActionSpec.from_dict(kinds.to_dict()).wakes_on == ("a", "b")
    assert ActionSpec.from_dict(predicate.to_dict()).wakes_on is None
