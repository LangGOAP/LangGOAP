"""Compound actions (#158): a whole sub-graph as one action of the catalog.

``compound_action(name, graph, preconditions, effects, ...)`` declares an
action at the outer level whose execution is a sub-plan (a ``GoapGraph``
with its own goal) or any compiled LangGraph graph.  The sub-run's outcome
maps onto the action's success or failure, so the outer loop retries,
blacklists and re-plans as for any action; its checkpoints nest under the
parent's, so an interrupt inside it pauses the parent run.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import Any, TypedDict

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.compound import compound_action

GOAL = GoalSpec({"shipped": True})


def _warehouse(calls: Counter[str], *, can_pack: bool = True) -> GoapGraph:
    def run(name: str, out: dict[str, Any]) -> Any:
        def execute(ws: dict[str, Any]) -> dict[str, Any]:
            calls[name] += 1
            return out

        return execute

    inner = [
        ActionSpec("pick", {}, {"picked": True}, execute=run("pick", {"picked": True})),
    ]
    if can_pack:
        inner.append(
            ActionSpec(
                "pack",
                {"picked": True},
                {"packed": True},
                execute=run("pack", {"packed": True}),
            )
        )
    return GoapGraph(inner, goal=GoalSpec({"packed": True}))


def _ship(calls: Counter[str]) -> ActionSpec:
    def ship(ws: dict[str, Any]) -> dict[str, Any]:
        calls["ship"] += 1
        assert ws["prepared"] and ws["packed"]  # the sub-run's facts arrived
        return {"shipped": True}

    return ActionSpec("ship", {"prepared": True}, {"shipped": True}, execute=ship)


def test_a_sub_plan_runs_as_one_action(driver: Any) -> None:
    from tests.parity import Invoke

    calls: Counter[str] = Counter()
    prepare = compound_action(
        "prepare_order", _warehouse(calls), {}, {"prepared": True}
    )
    graph = GoapGraph([prepare, _ship(calls)])

    [outcome] = driver.run(graph, [Invoke(GOAL, {"shipped": False})])
    result = outcome.result

    assert result["status"] == "goal_achieved"
    assert result["plan"].action_names == ["prepare_order", "ship"]
    assert calls == Counter(pick=1, pack=1, ship=1)
    # The outer world sees the declared effect and what the sub-run did.
    assert result["world_state"]["prepared"] is True
    assert result["world_state"]["packed"] is True


def test_a_failed_sub_plan_is_a_failed_action_and_the_outer_loop_replans() -> None:
    calls: Counter[str] = Counter()
    broken = compound_action(
        "prepare_in_house", _warehouse(calls, can_pack=False), {}, {"prepared": True}
    )
    fallback = ActionSpec(
        "outsource_prep",
        {},
        {"prepared": True, "packed": True},
        cost=5.0,
        execute=lambda ws: {"prepared": True, "packed": True},
    )
    result = GoapGraph([broken, fallback, _ship(calls)]).invoke(
        GOAL, {"shipped": False}
    )

    assert result["status"] == "goal_achieved"
    history = [(r.action_name, r.success) for r in result["execution_history"]]
    assert history[0] == ("prepare_in_house", False)
    assert "no_plan" in (result["execution_history"][0].error or "")
    assert ("outsource_prep", True) in history


class _Calc(TypedDict, total=False):
    x: int
    doubled: int


def _calculator() -> Any:
    graph = StateGraph(_Calc)
    graph.add_node("double", lambda s: {"doubled": s["x"] * 2})
    graph.add_edge(START, "double")
    graph.add_edge("double", END)
    return graph.compile()


def test_any_compiled_graph_with_input_and_output_mappings(driver: Any) -> None:
    from tests.parity import Invoke

    action = compound_action(
        "double_it",
        _calculator(),
        {"ready": True},
        {"computed": True},
        input=lambda ws: {"x": ws["amount"]},
        output=lambda out: {"computed": True, "total": out["doubled"]},
    )
    [outcome] = driver.run(
        GoapGraph([action]),
        [Invoke(GoalSpec({"computed": True}), {"ready": True, "amount": 21})],
    )

    assert outcome.result["world_state"]["total"] == 42


def test_an_interrupt_inside_the_sub_graph_pauses_the_parent() -> None:
    runs: Counter[str] = Counter()

    class _Ask(TypedDict, total=False):
        answer: str

    def ask(state: _Ask) -> dict[str, Any]:
        runs["ask"] += 1
        return {"answer": interrupt({"question": "which carrier?"})}

    inner = StateGraph(_Ask)
    inner.add_node("ask", ask)
    inner.add_edge(START, "ask")
    inner.add_edge("ask", END)

    choose = compound_action(
        "choose_carrier",
        inner.compile(),
        {},
        {"carrier_chosen": True},
        input=lambda ws: {},
        output=lambda out: {"carrier_chosen": True, "carrier": out["answer"]},
    )
    graph = GoapGraph([choose])
    compiled = graph.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "c"}}

    paused = compiled.invoke(
        graph.initial_state(GoalSpec({"carrier_chosen": True}), {}), config
    )
    assert paused["__interrupt__"][0].value == {"question": "which carrier?"}

    done = compiled.invoke(Command(resume="fedex"), config)
    assert done["status"] == "goal_achieved"
    assert done["world_state"]["carrier"] == "fedex"


def test_compound_actions_run_async_through_ainvoke() -> None:
    calls: Counter[str] = Counter()
    prepare = compound_action(
        "prepare_order", _warehouse(calls), {}, {"prepared": True}
    )

    result = asyncio.run(
        GoapGraph([prepare, _ship(calls)]).ainvoke(GOAL, {"shipped": False})
    )

    assert result["status"] == "goal_achieved"
    assert prepare.aexecute is not None
    assert calls == Counter(pick=1, pack=1, ship=1)


def test_the_sub_goal_can_be_given_and_is_required() -> None:
    no_default = GoapGraph(
        [ActionSpec("pick", {}, {"picked": True}, execute=lambda ws: None)]
    )
    with pytest.raises(ValueError, match="goal"):
        compound_action("x", no_default, {}, {"prepared": True})

    explicit = compound_action(
        "prepare", no_default, {}, {"prepared": True}, goal=GoalSpec({"picked": True})
    )
    ship = ActionSpec(
        "ship", {"prepared": True}, {"shipped": True}, execute=lambda ws: None
    )
    result = GoapGraph([explicit, ship]).invoke(GOAL, {"shipped": False})
    assert result["status"] == "goal_achieved"
    assert result["world_state"]["picked"] is True
    assert result["world_state"]["prepared"] is True


def test_bad_arguments_are_rejected() -> None:
    with pytest.raises(TypeError, match="GoapGraph or a compiled"):
        compound_action("x", object(), {}, {"a": True})
    with pytest.raises(TypeError, match="input"):
        compound_action("x", _warehouse(Counter()), {}, {"a": True}, input="ws")
    with pytest.raises(TypeError, match="output"):
        compound_action(
            "x", _warehouse(Counter()), {}, {"a": True}, output=lambda a, b: {}
        )
    with pytest.raises(TypeError, match="goal"):
        compound_action("x", _calculator(), {}, {"a": True}, goal={"a": True})
