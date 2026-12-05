"""At-most-once actions across replays and crashes (#141).

LangGraph re-runs a node on resume, and a process can die mid-node.  The
sequential executor now:

* runs guards and ``on_action_start`` once per attempt, not once per replay
  (an approval resume used to run them twice);
* runs a wait's ``execute`` (its prepare step) once per wait;
* commits an *intent* before ``execute`` and gives the action a
  deterministic idempotency key (``current_idempotency_key()``).  When a
  run resumes into an action whose intent has no result, the action is
  re-run only if it is idempotent; otherwise it is *reconciled*:
  ``ActionSpec.reconcile(world_state)`` says ``"done"``, ``"not_done"`` or
  ``"unknown"``, and by default the sensors are asked whether the declared
  effects already hold.  ``"unknown"`` asks a human.

A crash is simulated with a ``BaseException`` raised after (or before) the
side effect, which aborts the graph run like a dying process; the run is
then continued from its checkpoint.
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langgoap import ActionSpec, FunctionalSensor, GoalSpec, GoapGraph
from langgoap.guards import GuardResult
from langgoap.idempotency import current_idempotency_key
from langgoap.tracing import NullTracer
from tests.parity import Do, Notify, Resume, Start


class _Crash(BaseException):
    """The process dies: not an action failure, nothing catches it."""


class _Shop:
    """The outside world: orders placed, and what a sensor can see of them."""

    def __init__(self, *, crash_after: bool = False, crash_before: bool = False):
        self.orders: list[str | None] = []
        self.crash_after = crash_after
        self.crash_before = crash_before

    def place(self, ws: dict[str, Any]) -> dict[str, Any]:
        if self.crash_before:
            self.crash_before = False
            raise _Crash
        self.orders.append(current_idempotency_key())
        if self.crash_after:
            self.crash_after = False
            raise _Crash
        return {"ordered": True}

    def sense(self, ws: dict[str, Any]) -> dict[str, Any]:
        return {"ordered": bool(self.orders)}


def _crash_then_continue(driver: Any, graph: GoapGraph, thread: str) -> Any:
    """Start a run that crashes, then continue it from the checkpoint."""
    compiled = graph.compiled  # compiled with the graph's checkpointer
    config = {"configurable": {"thread_id": thread}}
    first = graph.initial_state(GoalSpec({"ordered": True}), {"ordered": False})
    with pytest.raises(_Crash):
        driver.call(compiled, first, config)
    return driver.call(compiled, None, config)


@pytest.fixture
def call(driver: Any) -> Any:
    import asyncio

    def _call(compiled: Any, payload: Any, config: dict[str, Any]) -> Any:
        if driver.name == "sync":
            return compiled.invoke(payload, config)
        return asyncio.run(compiled.ainvoke(payload, config))

    driver.call = _call
    return driver


# -- once per attempt ---------------------------------------------------------


class _CountingGuard:
    name = "counting"

    def __init__(self) -> None:
        self.calls = 0

    def check(self, action: Any, ws: Any) -> GuardResult:
        self.calls += 1
        return GuardResult(passed=True, message="ok")


class _Starts(NullTracer):
    def __init__(self) -> None:
        self.starts: list[str] = []

    def on_action_start(self, action: Any, state: Any) -> None:
        self.starts.append(action.name)

    async def aon_action_start(self, action: Any, state: Any) -> None:
        self.starts.append(action.name)


def test_an_approval_resume_runs_guards_and_start_once(driver: Any) -> None:
    guard, tracer, shipped = _CountingGuard(), _Starts(), []
    ship = ActionSpec(
        "ship",
        {"shipped": False},
        {"shipped": True},
        require_human_approval=True,
        execute=lambda ws: shipped.append(1) or {"shipped": True},
    )
    graph = GoapGraph(
        [ship],
        goal={"shipped": True},
        guards=[guard],
        tracer=tracer,
        checkpointer=InMemorySaver(),
    )

    driver.run(
        graph, [Start({"shipped": False}, thread_id="h"), Resume(True, thread_id="h")]
    )

    assert (guard.calls, tracer.starts, len(shipped)) == (1, ["ship"], 1)


def test_a_wait_prepares_once_however_often_it_is_notified(driver: Any) -> None:
    prepared, world = [], {"paid": False}
    wait = ActionSpec.wait(
        "await_pay",
        {"paid": False},
        {"paid": True},
        execute=lambda ws: prepared.append(1),
    )
    graph = GoapGraph(
        [wait],
        goal={"paid": True},
        sensors=[FunctionalSensor("pay", lambda ws: {"paid": world["paid"]})],
        checkpointer=InMemorySaver(),
    )

    def pay() -> None:
        world["paid"] = True

    driver.run(
        graph,
        [
            Start({"paid": False}, thread_id="w"),
            Notify(thread_id="w"),
            Notify(thread_id="w"),
            Do(pay),
            Notify(thread_id="w"),
        ],
    )

    assert len(prepared) == 1
    assert graph.waiting("w") is None


def test_a_wait_that_changes_nested_state_in_place_keeps_the_change(
    driver: Any,
) -> None:
    world = {"paid": False}

    def prepare(ws: dict[str, Any]) -> None:
        ws["log"].append("invoice sent")
        ws["invoice"]["status"] = "sent"

    wait = ActionSpec.wait(
        "await_pay", {"paid": False}, {"paid": True}, execute=prepare
    )
    graph = GoapGraph(
        [wait],
        goal={"paid": True},
        sensors=[FunctionalSensor("pay", lambda ws: {"paid": world["paid"]})],
        checkpointer=InMemorySaver(),
    )

    def pay() -> None:
        world["paid"] = True

    outcomes = driver.run(
        graph,
        [
            Start(
                {"paid": False, "log": [], "invoice": {"status": "draft"}},
                thread_id="wn",
            ),
            Notify(thread_id="wn"),
            Do(pay),
            Notify(thread_id="wn"),
        ],
    )

    final = outcomes[-1].result["world_state"]
    assert final["log"] == ["invoice sent"]
    assert final["invoice"] == {"status": "sent"}


# -- crash and resume ----------------------------------------------------------


def _shop_graph(shop: _Shop, **action_kw: Any) -> GoapGraph:
    action = ActionSpec(
        "place_order",
        {"ordered": False},
        {"ordered": True},
        execute=shop.place,
        **action_kw,
    )
    return GoapGraph(
        [action],
        sensors=[FunctionalSensor("shop", shop.sense)],
        checkpointer=InMemorySaver(),
    )


def test_a_crash_after_the_side_effect_does_not_repeat_it(call: Any) -> None:
    shop = _Shop(crash_after=True)

    result = _crash_then_continue(call, _shop_graph(shop), "c1")

    assert result["status"] == "goal_achieved"
    assert len(shop.orders) == 1  # the sensors saw the order: reconciled as done
    assert result["world_state"]["ordered"] is True


def test_a_crash_before_the_side_effect_runs_the_action(call: Any) -> None:
    shop = _Shop(crash_before=True)

    result = _crash_then_continue(call, _shop_graph(shop), "c2")

    assert result["status"] == "goal_achieved"
    assert len(shop.orders) == 1  # nothing seen: reconciled as not done, run once


class _Counter:
    """A non-idempotent bump whose dynamic effect reads the key it writes."""

    def __init__(self) -> None:
        self.bumps = 0
        self.crash_after = True

    def bump(self, ws: dict[str, Any]) -> dict[str, Any]:
        self.bumps += 1
        if self.crash_after:
            self.crash_after = False
            raise _Crash
        return {"count": ws["count"] + 1}

    def sense(self, ws: dict[str, Any]) -> dict[str, Any]:
        return {"count": self.bumps}


def _counter_graph(counter: _Counter) -> GoapGraph:
    bump = ActionSpec(
        "bump",
        {"count": 0},
        lambda ws: {"count": ws["count"] + 1},
        effect_keys=("count",),
        execute=counter.bump,
    )
    return GoapGraph(
        [bump],
        sensors=[FunctionalSensor("counter", counter.sense)],
        checkpointer=InMemorySaver(),
    )


def _crash_then_continue_counter(call: Any, counter: _Counter, thread: str) -> Any:
    graph = _counter_graph(counter)
    config = {"configurable": {"thread_id": thread}}
    first = graph.initial_state(GoalSpec({"count": 1}), {"count": 0})
    with pytest.raises(_Crash):
        call.call(graph.compiled, first, config)
    return call.call(graph.compiled, None, config)


def test_a_dynamic_effect_is_reconciled_against_the_pre_action_state(
    call: Any,
) -> None:
    # The sensors see count == 1 after the crash; the effect computed from
    # the state the action ran in is count == 1 too, so it is done.
    counter = _Counter()

    result = _crash_then_continue_counter(call, counter, "c-dyn")

    assert counter.bumps == 1
    assert result["status"] == "goal_achieved"


def test_a_reconciled_dynamic_effect_is_applied_once(call: Any) -> None:
    counter = _Counter()

    result = _crash_then_continue_counter(call, counter, "c-dyn-once")

    (record,) = result["execution_history"]
    assert record["state_after"]["count"] == 1
    assert result["world_state"]["count"] == 1


def test_the_idempotency_key_survives_the_crash(call: Any) -> None:
    shop = _Shop(crash_before=True)
    keys: list[str | None] = []

    def place(ws: dict[str, Any]) -> dict[str, Any]:
        keys.append(current_idempotency_key())
        return shop.place(ws)

    graph = GoapGraph(
        [
            ActionSpec(
                "place_order", {"ordered": False}, {"ordered": True}, execute=place
            )
        ],
        sensors=[FunctionalSensor("shop", shop.sense)],
        checkpointer=InMemorySaver(),
    )
    _crash_then_continue(call, graph, "c3")

    assert len(keys) == 2
    assert keys[0] == keys[1]
    assert keys[0] is not None and "c3" in keys[0]
    assert current_idempotency_key() is None  # only set while an action runs


def test_an_idempotent_action_is_rerun_without_reconciling(call: Any) -> None:
    shop = _Shop(crash_after=True)
    asked: list[Any] = []

    graph = _shop_graph(
        shop, idempotent=True, reconcile=lambda ws: asked.append(ws) or "done"
    )
    result = _crash_then_continue(call, graph, "c4")

    assert result["status"] == "goal_achieved"
    assert asked == []
    assert len(shop.orders) == 2  # idempotent: the provider dedupes by key
    assert shop.orders[0] == shop.orders[1]


def test_a_custom_reconcile_decides(call: Any) -> None:
    shop = _Shop(crash_after=True)
    seen: list[dict[str, Any]] = []

    def reconcile(ws: dict[str, Any]) -> str:
        seen.append(dict(ws))
        return "done"

    graph = GoapGraph(
        [
            ActionSpec(
                "place_order",
                {"ordered": False},
                {"ordered": True},
                execute=shop.place,
                reconcile=reconcile,
            )
        ],
        checkpointer=InMemorySaver(),  # no sensors: only reconcile can tell
    )
    result = _crash_then_continue(call, graph, "c5")

    assert result["status"] == "goal_achieved"
    assert len(shop.orders) == 1
    assert len(seen) == 1


@pytest.mark.parametrize("answer, orders", [("done", 1), ("not_done", 2)])
def test_unknown_asks_a_human(call: Any, answer: str, orders: int) -> None:
    shop = _Shop(crash_after=True)
    graph = GoapGraph(
        [
            ActionSpec(
                "place_order",
                {"ordered": False},
                {"ordered": True},
                execute=shop.place,
                reconcile=lambda ws: "unknown",
            )
        ],
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": f"c6-{answer}"}}

    paused = _crash_then_continue(call, graph, f"c6-{answer}")
    (pending,) = paused["__interrupt__"]
    assert pending.value["type"] == "reconcile"
    assert pending.value["action"] == "place_order"
    assert pending.value["idempotency_key"] == shop.orders[0]

    result = call.call(graph.compiled, Command(resume=answer), config)

    assert result["status"] == "goal_achieved"
    assert len(shop.orders) == orders


def test_without_a_way_to_tell_the_action_runs_again(call: Any) -> None:
    # No sensor reports the effect and no reconcile: as before, re-run.
    shop = _Shop(crash_after=True)
    graph = GoapGraph(
        [
            ActionSpec(
                "place_order", {"ordered": False}, {"ordered": True}, execute=shop.place
            )
        ],
        checkpointer=InMemorySaver(),
    )

    result = _crash_then_continue(call, graph, "c7")

    assert result["status"] == "goal_achieved"
    assert len(shop.orders) == 2


def test_reconcile_must_be_a_callable() -> None:
    with pytest.raises(TypeError, match="reconcile"):
        ActionSpec("a", {}, {"x": 1}, reconcile="done")  # type: ignore[arg-type]


def test_a_reconcile_answer_outside_the_three_words_fails_the_action(
    call: Any,
) -> None:
    shop = _Shop(crash_after=True)
    graph = GoapGraph(
        [
            ActionSpec(
                "place_order",
                {"ordered": False},
                {"ordered": True},
                execute=shop.place,
                reconcile=lambda ws: "maybe",
            )
        ],
        checkpointer=InMemorySaver(),
    )

    result = _crash_then_continue(call, graph, "c8")

    failure = result["execution_history"][-1]
    assert failure["success"] is False
    assert "'maybe'" in failure["error"]
    assert len(shop.orders) == 1  # not run again on a nonsense answer


def test_every_way_to_declare_an_action_carries_the_fields() -> None:
    from langgoap import GoapAction, goap_action

    def check(ws: dict[str, Any]) -> str:
        return "done"

    @goap_action(effects={"x": 1}, idempotent=True, reconcile=check)
    def act(ws: dict[str, Any]) -> None: ...

    class Act(GoapAction):
        effects = {"x": 1}
        idempotent = True

        def reconcile(self, state: dict[str, Any]) -> Any:
            return "not_done"

    class Plain(GoapAction):
        effects = {"x": 1}

    from_class = Act().to_spec()
    assert (act.idempotent, act.reconcile) == (True, check)
    assert from_class.idempotent is True
    assert from_class.reconcile is not None and from_class.reconcile({}) == "not_done"
    assert Plain().to_spec().reconcile is None
    assert ActionSpec.from_dict(act.to_dict()).idempotent is True


@pytest.mark.parametrize(
    "checkpointer, recorded",
    [(InMemorySaver(), True), (False, False), (None, False)],
)
def test_steps_are_recorded_only_with_a_checkpointer(
    checkpointer: Any, recorded: bool
) -> None:
    # A subgraph compiled with checkpointer=False opts out of checkpointing.
    from langchain_core.runnables.config import var_child_runnable_config
    from langgraph._internal._constants import CONFIG_KEY_CALL, CONFIG_KEY_CHECKPOINTER

    from langgoap.graph.nodes._once import in_graph_run

    token = var_child_runnable_config.set(
        {
            "configurable": {
                CONFIG_KEY_CALL: object(),
                CONFIG_KEY_CHECKPOINTER: checkpointer,
            }
        }
    )
    try:
        assert in_graph_run() is recorded
    finally:
        var_child_runnable_config.reset(token)
