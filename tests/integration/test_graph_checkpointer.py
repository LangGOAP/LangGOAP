"""``GoapGraph(checkpointer=...)`` is the graph's checkpointer (#235).

It used to reach only the thread API: ``compile()``, ``invoke()``,
``ainvoke()`` and ``invoke_nl()`` ran without it, so a run silently had no
persistence and no at-most-once protection (#141 records an action's steps
only inside a checkpointed run).  Now ``compile()`` uses it when given none,
an explicit ``compile(checkpointer=...)`` wins, and ``checkpointer=False``
opts out as in LangGraph.  A graph built without one still runs ``invoke()``
unpersisted, and its thread API keeps an in-memory saver of its own.
"""

from __future__ import annotations

import gc
from typing import Any

import pytest
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from langgoap import (
    ActionSpec,
    FunctionalSensor,
    GoalSpec,
    GoapGraph,
    GoapOptions,
    GoapSubgraph,
    add_goap_subgraph,
    create_goap_agent,
)
from langgoap.graph.state import goal_from_state, goal_to_state
from langgoap.interpreter import InterpretedGoal
from tests.conftest import FakeStructuredModel
from tests.parity import Do, Invoke, Resume


def _config(thread: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread}}


def _done_graph(**kwargs: Any) -> GoapGraph:
    return GoapGraph([ActionSpec("finish", {"done": False}, {"done": True})], **kwargs)


def _checkpoints(saver: InMemorySaver, thread: str) -> int:
    return len(list(saver.list(_config(thread))))


# -- compile -------------------------------------------------------------------


def test_compile_uses_the_constructor_checkpointer() -> None:
    saver = InMemorySaver()

    assert _done_graph(checkpointer=saver).compile().checkpointer is saver


def test_an_explicit_compile_checkpointer_wins() -> None:
    saver, other = InMemorySaver(), InMemorySaver()

    compiled = _done_graph(checkpointer=saver).compile(checkpointer=other)

    assert compiled.checkpointer is other


def test_compile_checkpointer_false_opts_out() -> None:
    saver = InMemorySaver()
    compiled = _done_graph(checkpointer=saver).compile(checkpointer=False)

    assert not compiled.checkpointer
    # No thread id needed: nothing is persisted.
    out = compiled.invoke(_done_graph().initial_state({"done": True}, {"done": False}))
    assert out["status"] == "goal_achieved"
    assert list(saver.list(None)) == []


def test_options_checkpointer_is_the_graph_checkpointer() -> None:
    saver = InMemorySaver()
    graph = GoapGraph(
        [ActionSpec("finish", {"done": False}, {"done": True})],
        options=GoapOptions(checkpointer=saver),
    )

    assert graph.compile().checkpointer is saver
    assert graph.compiled.checkpointer is saver


def test_a_graph_without_one_compiles_without_one() -> None:
    graph = _done_graph()

    assert graph.compile().checkpointer is None
    # The thread API still keeps its threads somewhere.
    assert isinstance(graph.compiled.checkpointer, InMemorySaver)


@pytest.mark.filterwarnings("ignore:ShallowPostgresSaver is deprecated")
def test_a_constructor_shallow_saver_picks_the_history_channel() -> None:
    # A saver that keeps only the latest checkpoint cannot rebuild a
    # DeltaChannel (#142): compile() must see the constructor's saver too.
    from langgraph.channels.binop import BinaryOperatorAggregate
    from langgraph.channels.delta import DeltaChannel

    shallow = pytest.importorskip("langgraph.checkpoint.postgres.shallow")
    saver = shallow.ShallowPostgresSaver(conn=None)  # compile never connects
    graph = _done_graph(checkpointer=saver)

    def channel(compiled: Any) -> type:
        return type(compiled.builder.channels["execution_history"])

    assert channel(graph.compile()) is BinaryOperatorAggregate
    assert channel(graph.compiled) is BinaryOperatorAggregate
    assert channel(graph.compile(checkpointer=InMemorySaver())) is DeltaChannel
    assert channel(graph.compile(checkpointer=False)) is DeltaChannel


# -- invoke / ainvoke / invoke_nl ---------------------------------------------


def test_invoke_persists_to_the_constructor_checkpointer(driver: Any) -> None:
    saver = InMemorySaver()
    graph = _done_graph(checkpointer=saver)

    result = driver.invoke(graph, {"done": True}, {"done": False}, _config("run"))

    assert result.succeeded
    assert _checkpoints(saver, "run") > 0
    latest = saver.get_tuple(_config("run"))
    assert latest is not None
    assert latest.checkpoint["channel_values"]["status"] == "goal_achieved"


def test_invoke_without_a_checkpointer_needs_no_thread_and_keeps_nothing(
    driver: Any,
) -> None:
    graph = _done_graph()

    result = driver.invoke(graph, {"done": True}, {"done": False})

    assert result.succeeded
    # The thread API's own saver is not the one invoke() runs with.
    assert list(graph.compiled.checkpointer.list(None)) == []


def test_invoke_with_a_checkpointer_needs_a_thread_id(driver: Any) -> None:
    graph = _done_graph(checkpointer=InMemorySaver())

    with pytest.raises(ValueError, match="thread_id"):
        driver.invoke(graph, {"done": True}, {"done": False})


def test_invoke_nl_persists_to_the_constructor_checkpointer(driver: Any) -> None:
    saver = InMemorySaver()
    graph = _done_graph(checkpointer=saver)
    llm = FakeStructuredModel(
        response=InterpretedGoal(conditions={"done": True}, reasoning="finish it")
    )

    result = driver.invoke_nl(
        graph,
        "finish it",
        world_state={"done": False},
        llm=llm,
        config=_config("nl"),
    )

    assert result.succeeded
    assert _checkpoints(saver, "nl") > 0


# -- at-most-once engages on invoke() (#141) -----------------------------------


class _Crash(BaseException):
    """The process dies: not an action failure, nothing catches it."""


class _Shop:
    def __init__(self) -> None:
        self.orders = 0
        self.crash = True

    def place(self, ws: dict[str, Any]) -> dict[str, Any]:
        self.orders += 1
        if self.crash:
            self.crash = False
            raise _Crash
        return {"ordered": True}

    def sense(self, ws: dict[str, Any]) -> dict[str, Any]:
        return {"ordered": self.orders > 0}


def test_a_crash_inside_invoke_is_not_repeated_on_continue(driver: Any) -> None:
    shop = _Shop()
    graph = GoapGraph(
        [
            ActionSpec(
                "place", {"ordered": False}, {"ordered": True}, execute=shop.place
            )
        ],
        sensors=[FunctionalSensor("shop", shop.sense)],
        checkpointer=InMemorySaver(),
    )
    config = _config("order")

    with pytest.raises(_Crash):
        driver.invoke(graph, {"ordered": True}, {"ordered": False}, config)
    # Continue from the checkpoint invoke() wrote.
    result = driver.invoke_compiled(graph.compile(), None, config)

    assert result["status"] == "goal_achieved"
    # invoke() recorded the intent, so the sensors reconciled the order as
    # done instead of placing it again.
    assert shop.orders == 1


# -- a paused invoke() continues through the thread API ------------------------


def _value(ws: Any) -> float:
    return 42.0


def _churn() -> None:
    """More goals with callables than the codec keeps unpinned."""
    for i in range(2000):
        goal_to_state(GoalSpec(conditions={"other": i}, value=lambda ws: 1.0))
    gc.collect()


def test_a_paused_invoke_resumes_through_the_thread_api_with_its_goal(
    driver: Any,
) -> None:
    graph = GoapGraph(
        [
            ActionSpec(
                "ship",
                {"shipped": False},
                {"shipped": True},
                require_human_approval=True,
            )
        ],
        checkpointer=InMemorySaver(),
    )
    # The goal is referenced by nothing but the run.
    steps = [
        Invoke(
            GoalSpec(conditions={"shipped": True}, value=_value),
            {"shipped": False},
            _config("t"),
        ),
        Do(_churn),
        Resume(True, thread_id="t"),
    ]

    paused, _, resumed = (o.result for o in driver.run(graph, steps))

    assert paused.interrupt is not None
    assert resumed.status == "goal_achieved"
    assert resumed["goal"].value is _value


def test_a_new_run_on_the_thread_lets_the_paused_goal_go(driver: Any) -> None:
    graph = GoapGraph(
        [
            ActionSpec(
                "ship",
                {"shipped": False},
                {"shipped": True},
                require_human_approval=True,
            )
        ],
        checkpointer=InMemorySaver(),
    )
    steps = [
        Invoke(
            GoalSpec(conditions={"shipped": True}, value=_value),
            {"shipped": False},
            _config("t"),
        )
    ]
    assert driver.run(graph, steps)[0].result.interrupt is not None
    paused_goal = graph.compile().get_state(_config("t")).values["goal"]

    # A new run on the thread, already at its goal, replaces the paused one.
    steps = [Invoke({"shipped": False}, {"shipped": False}, _config("t"))]
    assert driver.run(graph, steps)[0].result.succeeded
    _churn()

    assert goal_from_state(paused_goal).value is not _value


# -- create_goap_agent and GoapSubgraph agree ----------------------------------


@tool
def finish(task: str) -> str:
    """Finish the task."""
    return "done"


def _agent(**kwargs: Any) -> Any:
    return create_goap_agent([finish], GoalSpec({"finish_done": True}), **kwargs)


def test_create_goap_agent_uses_the_options_checkpointer() -> None:
    saver = InMemorySaver()

    assert _agent(options=GoapOptions(checkpointer=saver)).checkpointer is saver


def test_create_goap_agent_compile_checkpointer_wins() -> None:
    saver, other = InMemorySaver(), InMemorySaver()

    agent = _agent(options=GoapOptions(checkpointer=saver), checkpointer=other)

    assert agent.checkpointer is other


def test_create_goap_agent_checkpointer_false_opts_out() -> None:
    agent = _agent(
        options=GoapOptions(checkpointer=InMemorySaver()), checkpointer=False
    )

    assert not agent.checkpointer


def test_a_subgraph_takes_no_checkpointer_of_its_own() -> None:
    with pytest.raises(TypeError, match="parent graph's"):
        GoapSubgraph(
            [ActionSpec("finish", {"done": False}, {"done": True})],
            GoalSpec({"done": True}),
            checkpointer=InMemorySaver(),
        )


def test_a_subgraph_compiles_with_none_or_an_explicit_one() -> None:
    sub = GoapSubgraph(
        [ActionSpec("finish", {"done": False}, {"done": True})],
        GoalSpec({"done": True}),
    )
    saver = InMemorySaver()

    assert sub.compile().checkpointer is None  # inherits its parent's
    assert sub.compile(checkpointer=saver).checkpointer is saver
    assert sub.compile(checkpointer=False).checkpointer is False


class _Parent(TypedDict, total=False):
    world_state: dict[str, Any]
    plan_result: dict[str, Any]


def test_an_embedded_subgraph_persists_into_its_parent_checkpointer(
    driver: Any,
) -> None:
    builder = StateGraph(_Parent)
    add_goap_subgraph(
        builder,
        name="goap",
        actions=[ActionSpec("finish", {"done": False}, {"done": True})],
        goal=GoalSpec({"done": True}),
    )
    builder.add_edge(START, "goap")
    builder.add_edge("goap", END)
    saver = InMemorySaver()
    parent = builder.compile(checkpointer=saver)

    out = driver.invoke_compiled(
        parent, {"world_state": {"done": False}}, _config("parent")
    )

    assert out["plan_result"]["status"] == "goal_achieved"
    namespaces = {
        tup.config["configurable"].get("checkpoint_ns", "")
        for tup in saver.list(_config("parent"))
    }
    assert any(ns.startswith("goap") for ns in namespaces)


# -- graphs that run nested use their parent's ---------------------------------


@pytest.mark.parametrize("bridge", ["create_goap_tool", "create_goap_subagent"])
def test_a_deepagents_bridge_takes_no_checkpointer(bridge: str) -> None:
    from langgoap.integrations import deepagents

    make = getattr(deepagents, bridge)
    llm = FakeStructuredModel(
        response=InterpretedGoal(conditions={"done": True}, reasoning="finish it")
    )

    with pytest.raises(TypeError, match="parent graph's"):
        make(
            [ActionSpec("finish", {"done": False}, {"done": True})],
            llm=llm,
            options=GoapOptions(checkpointer=InMemorySaver()),
        )


def test_a_compound_sub_plan_pauses_its_parent_not_its_own_checkpointer() -> None:
    # compile() now carries the inner graph's own saver, but LangGraph gives a
    # graph run inside a parent's node the parent's checkpointer.
    from langgraph.types import Command

    from langgoap.compound import compound_action

    own = InMemorySaver()
    inner = GoapGraph(
        [
            ActionSpec(
                "pack",
                {"packed": False},
                {"packed": True},
                require_human_approval=True,
            )
        ],
        goal=GoalSpec({"packed": True}),
        checkpointer=own,  # the graph also serves threads of its own
    )
    outer = GoapGraph(
        [compound_action("prepare", inner, {}, {"prepared": True})],
        checkpointer=InMemorySaver(),
    )
    config = _config("outer")

    paused = outer.invoke({"prepared": True}, {"packed": False}, config)
    assert paused.interrupt is not None
    done = outer.compile().invoke(Command(resume=True), config)

    assert done["status"] == "goal_achieved"
    assert done["world_state"]["packed"] is True
    assert list(own.list(None)) == []
