"""One options object for every on-ramp (#148).

``GoapOptions`` holds every ``GoapGraph`` option.  ``GoapGraph``,
``create_goap_agent``, ``GoapSubgraph``, ``add_goap_subgraph`` and the
DeepAgents bridges accept it (plus the same names as keyword sugar) and
forward it along one path, so no on-ramp drops an option.
``create_goap_agent`` takes per-tool ``ActionOverrides`` and rejects unknown
tool names; ``effect_mode=`` is the effect mode (``effects=`` is only an
action's declared effects); and the first mistakes people make get errors
that say what to do.  The pre-#148 spellings are gone: they raise
``TypeError`` like any unknown keyword.
"""

from __future__ import annotations

from typing import Any, TypedDict

import pytest
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from langgoap import (
    ActionOverrides,
    ActionSpec,
    GoalSpec,
    GoapGraph,
    GoapOptions,
    GoapSubgraph,
    add_goap_subgraph,
    create_goap_agent,
    goap_action,
)

GOAL = GoalSpec({"done": True})


def _chain() -> list[ActionSpec]:
    return [
        ActionSpec("one", {}, {"a": True}, execute=lambda ws: None),
        ActionSpec("two", {"a": True}, {"b": True}, execute=lambda ws: None),
        ActionSpec("three", {"b": True}, {"done": True}, execute=lambda ws: None),
    ]


# -- GoapOptions -------------------------------------------------------------


def test_goap_graph_takes_an_options_object() -> None:
    result = GoapGraph(_chain(), options=GoapOptions(max_actions=2)).invoke(GOAL, {})
    assert result.status == "terminated"
    assert len(result["execution_history"]) == 2


def test_explicit_keywords_override_the_options_object() -> None:
    options = GoapOptions(max_actions=1)
    result = GoapGraph(_chain(), options=options, max_actions=3).invoke(GOAL, {})
    assert result.status == "goal_achieved"


def test_options_are_frozen_and_replace_validates_names() -> None:
    options = GoapOptions(max_actions=2)
    with pytest.raises(AttributeError):
        options.max_actions = 3  # type: ignore[misc]
    assert options.replace(max_actions=5).max_actions == 5
    with pytest.raises(TypeError, match="max_action"):
        options.replace(max_action=5)


def test_effect_mode_is_the_only_effect_mode_keyword() -> None:
    @goap_action(effects={"done": True})
    def finish(ws: dict[str, Any]) -> dict[str, Any]:
        return {"note": "ok"}  # data only: needs merged mode

    assert GoapGraph([finish], effect_mode="merged").invoke(GOAL, {}).succeeded
    with pytest.raises(TypeError, match="effects"):
        GoapGraph([finish], effects="merged")  # type: ignore[call-arg]
    assert GoapOptions(effect_mode="merged").effect_mode == "merged"


# -- create_goap_agent -------------------------------------------------------


@tool
def search(query: str) -> str:
    """Search for something."""
    return f"results for {query}"


@tool
def write(text: str) -> str:
    """Write the answer."""
    return "written"


def _overrides() -> dict[str, ActionOverrides]:
    return {
        "search": ActionOverrides(effects={"found": True}, result_key="hits"),
        "write": ActionOverrides(
            preconditions={"found": True}, effects={"done": True}, cost=2.0
        ),
    }


def test_create_goap_agent_takes_per_tool_overrides() -> None:
    agent = create_goap_agent([search, write], GOAL, actions=_overrides())
    result = agent.invoke({"goal": GOAL, "world_state": {"query": "x", "text": "y"}})

    assert result["status"] == "goal_achieved"
    assert result["world_state"]["hits"] == "results for x"
    by_name = {a.name: a for a in agent.goap_actions}
    assert by_name["write"].cost == 2.0


def test_an_unknown_tool_name_raises() -> None:
    with pytest.raises(ValueError, match="serach"):
        create_goap_agent([search, write], GOAL, actions={"serach": ActionOverrides()})


@pytest.mark.parametrize(
    "removed",
    [
        {"preconditions": {"write": {"found": True}}},
        {"effects": {"search": {"found": True}}},
        {"costs": {"write": 3.0}},
        {"result_keys": {"search": "hits"}},
        {"max_retries": {"search": 2}},
    ],
)
def test_the_removed_per_tool_maps_raise(removed: dict[str, Any]) -> None:
    (name,) = removed
    with pytest.raises(TypeError, match=f"unexpected keyword argument '{name}'"):
        create_goap_agent([search, write], GOAL, **removed)


def test_an_actions_value_must_be_action_overrides() -> None:
    with pytest.raises(TypeError, match="ActionOverrides"):
        create_goap_agent(
            [search, write],
            GOAL,
            actions={"write": {"cost": 3.0}},  # type: ignore[dict-item]
        )


def test_create_goap_agent_forwards_every_option() -> None:
    """The options the on-ramps used to drop: max_actions, effect_mode, goal,
    checkpointer (used for compiling when no compile checkpointer is given)."""
    saver = InMemorySaver()
    agent = create_goap_agent(
        [search, write],
        GOAL,
        actions=_overrides(),
        options=GoapOptions(max_actions=1, checkpointer=saver),
    )
    config = {"configurable": {"thread_id": "t"}}
    result = agent.invoke({"world_state": {"query": "q", "text": "t"}}, config)

    assert result["status"] == "terminated"  # max_actions reached
    assert saver.get_tuple(config) is not None  # options' checkpointer used


def test_create_goap_agent_accepts_options_as_keywords() -> None:
    agent = create_goap_agent(
        [search, write], GOAL, actions=_overrides(), max_actions=1
    )
    result = agent.invoke({"world_state": {"query": "q", "text": "t"}})
    assert result["status"] == "terminated"

    with pytest.raises(TypeError, match="max_actoins"):
        create_goap_agent([search, write], GOAL, actions=_overrides(), max_actoins=1)


def test_the_stored_goal_is_used_when_the_input_has_none() -> None:
    agent = create_goap_agent([search, write], GOAL, actions=_overrides())
    result = agent.invoke({"world_state": {"query": "q", "text": "t"}})

    assert result["status"] == "goal_achieved"
    assert result["goal"]["conditions"] == {"done": True}


# -- GoapSubgraph / add_goap_subgraph -----------------------------------------


def test_goap_subgraph_takes_options() -> None:
    sub = GoapSubgraph(_chain(), GOAL, options=GoapOptions(max_actions=2))
    result = sub.compile().invoke({"world_state": {}})
    assert result["status"] == "terminated"


class _Parent(TypedDict, total=False):
    world_state: dict[str, Any]
    plan_result: dict[str, Any]


def test_add_goap_subgraph_takes_options_and_keywords() -> None:
    for kwargs in ({"options": GoapOptions(max_actions=2)}, {"max_actions": 2}):
        parent = StateGraph(_Parent)
        add_goap_subgraph(parent, name="goap", actions=_chain(), goal=GOAL, **kwargs)
        parent.add_edge(START, "goap")
        parent.add_edge("goap", END)
        out = parent.compile().invoke({"world_state": {}})
        assert out["plan_result"]["status"] == "terminated"


def test_deepagents_bridges_take_options() -> None:
    from langgoap.integrations.deepagents import create_goap_tool
    from langgoap.interpreter import InterpretedGoal
    from langgoap.testing import FakeStructuredModel

    llm = FakeStructuredModel(response=InterpretedGoal(conditions={"done": True}))
    goap_tool = create_goap_tool(_chain(), llm=llm, options=GoapOptions(max_actions=2))
    assert "terminated" in goap_tool.invoke({"request": "finish"})

    with pytest.raises(TypeError, match="graph_kwargs"):
        create_goap_tool(_chain(), llm=llm, graph_kwargs={"max_actions": 2})


# -- review follow-ups: one rule, one name, every option -----------------------


def _data_only_chain() -> list[ActionSpec]:
    """Actions that return only data: they need effect_mode="merged"."""
    return [
        ActionSpec("one", {}, {"a": True}, execute=lambda ws: {"note": "x"}),
        ActionSpec("two", {"a": True}, {"done": True}, execute=lambda ws: {"n": 1}),
    ]


def test_effect_mode_works_on_every_on_ramp_and_effects_does_not() -> None:
    sub = GoapSubgraph(_data_only_chain(), GOAL, effect_mode="merged")
    assert sub.options.effect_mode == "merged"
    assert sub.compile().invoke({"world_state": {}})["status"] == "goal_achieved"

    with pytest.raises(TypeError, match="unexpected keyword argument 'effects'"):
        GoapSubgraph(_chain(), GOAL, effects="merged")
    with pytest.raises(TypeError, match="unexpected keyword argument 'effects'"):
        add_goap_subgraph(
            StateGraph(_Parent),
            name="goap",
            actions=_chain(),
            goal=GOAL,
            effects="merged",
        )
    with pytest.raises(TypeError, match="unexpected keyword argument 'effects'"):
        GoapOptions(effects="merged")  # type: ignore[call-arg]


def test_effect_mode_reaches_the_bridges() -> None:
    from langgoap.integrations.deepagents import create_goap_subagent, create_goap_tool
    from langgoap.interpreter import InterpretedGoal
    from langgoap.testing import FakeStructuredModel

    llm = FakeStructuredModel(response=InterpretedGoal(conditions={"done": True}))
    goap_tool = create_goap_tool(_data_only_chain(), llm=llm, effect_mode="merged")
    assert "goal_achieved" in goap_tool.invoke({"request": "finish"})
    with pytest.raises(TypeError, match="unexpected keyword argument 'effects'"):
        create_goap_tool(_data_only_chain(), llm=llm, effects="merged")

    subagent = create_goap_subagent(
        _data_only_chain(),
        llm=llm,
        name="planner",
        description="plans",
        options=GoapOptions(effect_mode="merged"),
    )
    assert subagent is not None


def test_every_on_ramp_applies_the_same_override_rule() -> None:
    """A keyword at its default leaves the options object as is, everywhere."""
    options = GoapOptions(executor="parallel")
    graph = GoapGraph(_chain(), options=options, executor="sequential")
    sub = GoapSubgraph(_chain(), GOAL, options=options, executor="sequential")
    assert sub.options.executor == "parallel"
    assert graph._executor_kind == "parallel"  # same rule as GoapSubgraph

    changed = GoapSubgraph(_chain(), GOAL, options=options, max_actions=3)
    assert (changed.options.executor, changed.options.max_actions) == ("parallel", 3)


def test_a_subgraph_rejects_a_checkpointer_instead_of_ignoring_it() -> None:
    saver = InMemorySaver()
    with pytest.raises(TypeError, match="parent graph's"):
        GoapSubgraph(_chain(), GOAL, checkpointer=saver)
    with pytest.raises(TypeError, match="parent graph's"):
        GoapSubgraph(_chain(), GOAL, options=GoapOptions(checkpointer=saver))
    compiled = GoapSubgraph(_chain(), GOAL).compile(checkpointer=saver)
    assert compiled.checkpointer is saver


def test_an_empty_always_observe_is_the_default() -> None:
    options = GoapOptions(always_observe=("x",))
    assert options.merged({"always_observe": []}).always_observe == ("x",)


def test_create_goap_agent_forwards_effect_mode_and_goal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tool output is discarded by design, so check what reaches GoapGraph."""
    import langgoap.integrations.prebuilt as prebuilt

    seen: list[GoapOptions] = []

    class Spy(GoapGraph):
        def __init__(self, actions: Any, *, options: GoapOptions) -> None:
            seen.append(options)
            super().__init__(actions, options=options)

    monkeypatch.setattr(prebuilt, "GoapGraph", Spy)
    other = GoalSpec({"other": True})
    agent = create_goap_agent(
        [search, write],
        other,
        actions=_overrides(),
        options=GoapOptions(effect_mode="merged", goal=GOAL, max_actions=7),
    )
    (options,) = seen
    assert (options.effect_mode, options.max_actions) == ("merged", 7)
    # create_goap_agent's own goal wins over options.goal.
    assert options.goal == other and agent.goap_goal == other


async def test_the_stored_goal_is_used_on_the_async_path() -> None:
    agent = create_goap_agent([search, write], GOAL, actions=_overrides())
    result = await agent.ainvoke({"world_state": {"query": "q", "text": "t"}})
    assert result["status"] == "goal_achieved"
    assert result["goal"]["conditions"] == {"done": True}


# -- friendlier first mistakes -------------------------------------------------


def test_a_raw_tool_in_goap_graph_says_to_wrap_it() -> None:
    with pytest.raises(TypeError, match="goapify_tool"):
        GoapGraph([search])  # type: ignore[list-item]


def test_goal_spec_with_a_string_names_the_mapping() -> None:
    with pytest.raises(TypeError, match="mapping"):
        GoalSpec("a")  # type: ignore[arg-type]


def test_a_zero_argument_goap_action_is_rejected_at_definition() -> None:
    with pytest.raises(TypeError, match="world state"):

        @goap_action(effects={"done": True})
        def finish() -> None:  # no parameter for the world state
            pass

    # Extra parameters (runtime, config) are fine.
    @goap_action(effects={"done": True})
    def ok(ws: dict[str, Any], runtime: Any = None) -> None:
        pass

    assert ok.name == "ok"


# -- every GoapGraph option, and goals that must survive a checkpoint ---------


def test_goap_options_has_every_goap_graph_option() -> None:
    """An option added to GoapGraph must reach every on-ramp."""
    import inspect
    from dataclasses import fields

    graph_options = set(inspect.signature(GoapGraph.__init__).parameters) - {
        "self",
        "actions",
        "options",
    }
    assert graph_options == {f.name for f in fields(GoapOptions)}


def _uncosted() -> list[ActionSpec]:
    return [
        ActionSpec(
            "go", {}, {"done": True}, cost=lambda ws: 1.0, execute=lambda ws: None
        )
    ]


def test_strict_costs_reaches_every_on_ramp() -> None:
    from langgoap.integrations import create_goap_subagent, create_goap_tool
    from langgoap.interpreter import InterpretedGoal
    from langgoap.testing import FakeStructuredModel

    llm = FakeStructuredModel(response=InterpretedGoal(conditions={"done": True}))
    with pytest.raises(ValueError, match="cost_keys"):
        GoapGraph(_uncosted(), options=GoapOptions(strict_costs=True))
    with pytest.raises(ValueError, match="cost_keys"):
        GoapSubgraph(_uncosted(), GOAL, strict_costs=True)
    with pytest.raises(ValueError, match="cost_keys"):
        add_goap_subgraph(
            StateGraph(_Parent),
            name="goap",
            actions=_uncosted(),
            goal=GOAL,
            strict_costs=True,
        )
    with pytest.raises(ValueError, match="cost_keys"):
        create_goap_tool(_uncosted(), llm=llm, options=GoapOptions(strict_costs=True))
    with pytest.raises(ValueError, match="cost_keys"):
        create_goap_subagent(_uncosted(), llm=llm, strict_costs=True)


def test_strict_contracts_reaches_the_subgraph() -> None:
    from langgoap.actions import ActionContractError

    broken = [ActionSpec("go", {}, {"done": True}, execute=lambda ws: {})]
    lenient = GoapSubgraph(broken, GOAL).compile().invoke({"world_state": {}})
    assert lenient["status"] != "goal_achieved"
    with pytest.raises(ActionContractError):
        GoapSubgraph(broken, GOAL, strict_contracts=True).compile().invoke(
            {"world_state": {}}
        )


def _goal_value(ws: Any) -> float:
    return 42.0


def test_a_default_goal_with_callables_survives_a_cache_miss() -> None:
    """The injected default goal is checkpointed like an input goal, so a raw
    compiled run resumed after the process lost the goal object rebinds the
    graph's goal (#131) instead of raising GoalUnavailableError."""
    from langgoap.graph.state import goal_to_state

    goal = GoalSpec({"done": True}, value=_goal_value)
    graph = GoapGraph(_chain(), goal=goal)
    compiled = graph.compile(
        checkpointer=InMemorySaver(), interrupt_before=["executor"]
    )
    config: Any = {"configurable": {"thread_id": "default-goal"}}
    compiled.invoke({"world_state": {}}, config)
    for i in range(2000):  # more than the goal cache holds
        goal_to_state(GoalSpec({"other": i}, value=lambda ws: 1.0))

    result: Any = None
    while compiled.get_state(config).next:
        result = compiled.invoke(None, config)
    assert result["status"] == "goal_achieved"


def test_an_empty_effect_mode_is_rejected_not_defaulted() -> None:
    with pytest.raises(ValueError, match="effect_mode"):
        GoapGraph(_chain(), effect_mode="")  # type: ignore[arg-type]
