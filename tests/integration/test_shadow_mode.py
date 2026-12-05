"""Shadow mode (#165): plan alongside an existing agent and log differences.

The existing agent runs unchanged.  At each of its steps the planner plans
from the same world state, without executing, and the report says where
GOAP's next action would have differed, which steps the model calls
inapplicable or unknown, which steps came after the goal already held, and
what the agent's path cost against the plan's.
"""

from __future__ import annotations

import asyncio
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode

from langgoap import ActionSpec, GoalSpec
from langgoap.shadow import ShadowStep, compare_trajectory, shadow_run, tool_calls

CATALOG = [
    ActionSpec("search", {}, {"found": True}, cost=1.0),
    ActionSpec("fetch", {"found": True}, {"fetched": True}, cost=2.0),
    ActionSpec("summarize", {"fetched": True}, {"summarized": True}, cost=1.0),
]
GOAL = GoalSpec({"summarized": True})


# -- trajectories ----------------------------------------------------------------


def test_an_agent_that_matches_the_plan_agrees_everywhere() -> None:
    report = compare_trajectory(
        CATALOG,
        GOAL,
        [
            ShadowStep("search", {}),
            ShadowStep("fetch", {"found": True}),
            ShadowStep("summarize", {"found": True, "fetched": True}),
        ],
        final_world_state={"found": True, "fetched": True, "summarized": True},
    )

    assert report.agreement == 1.0
    assert report.divergences == []
    assert report.goal_reached
    assert report.agent_cost == report.plan_cost == 4.0


def test_redundant_and_extra_steps_are_reported() -> None:
    steps = [
        ShadowStep("search", {}),
        ShadowStep("search", {"found": True}),  # redundant: GOAP would fetch
        ShadowStep("fetch", {"found": True}),
        ShadowStep("summarize", {"found": True, "fetched": True}),
        ShadowStep("fetch", {"found": True, "fetched": True, "summarized": True}),
    ]
    report = compare_trajectory(CATALOG, GOAL, steps)

    assert [d.step for d in report.divergences] == [1, 4]
    first, extra = report.divergences
    assert first.agent == "search" and first.planned == "fetch"
    assert first.plan == ["fetch", "summarize"]
    assert extra.kind == "after_goal" and extra.planned is None
    assert report.steps_after_goal == [4]
    assert report.agreement == 3 / 5
    assert report.agent_cost == 7.0
    assert report.plan_cost == 4.0  # from the first step's state


def test_model_mismatches_are_named() -> None:
    steps = [
        ShadowStep("browse", {}),  # not in the catalog
        ShadowStep("summarize", {}),  # preconditions do not hold in the model
    ]
    report = compare_trajectory(CATALOG, GOAL, steps)

    kinds = {d.step: d.kind for d in report.divergences}
    assert kinds == {0: "unknown_action", 1: "inapplicable"}
    assert "browse" in report.to_markdown()
    assert report.unknown_actions == ["browse"]
    assert report.plan_cost == 4.0  # still planned from the first step
    assert report.divergences[0].planned == "search"


def test_parallel_tool_calls_agree_when_the_plan_starts_with_one_of_them() -> None:
    parallel = [
        ActionSpec("weather", {}, {"weather": True}),
        ActionSpec("news", {}, {"news": True}),
        ActionSpec("brief", {"weather": True, "news": True}, {"briefed": True}),
    ]
    report = compare_trajectory(
        parallel,
        GoalSpec({"briefed": True}),
        [
            ShadowStep(("weather", "news"), {}),
            ShadowStep("brief", {"weather": True, "news": True}),
        ],
    )

    assert report.agreement == 1.0


def test_an_unreachable_goal_is_a_divergence_of_its_own() -> None:
    report = compare_trajectory(
        CATALOG, GoalSpec({"published": True}), [ShadowStep("search", {})]
    )

    assert report.divergences[0].kind == "no_plan"
    assert report.plan_cost is None


def test_the_report_serialises() -> None:
    report = compare_trajectory(
        CATALOG, GOAL, [ShadowStep("search", {}), ShadowStep("search", {"found": True})]
    )
    data = report.to_dict()

    assert data["agreement"] == 0.5
    assert data["divergences"][0]["planned"] == "fetch"


# -- a live LangGraph agent -------------------------------------------------------


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], operator.add]


@tool
def search(query: str) -> str:
    """Find a source."""
    return f"found {query}"


@tool
def fetch(url: str) -> str:
    """Fetch a page."""
    return f"page {url}"


@tool
def summarize(text: str) -> str:
    """Summarize text."""
    return f"summary of {text}"


def _react_agent(script: list[list[str]]) -> Any:
    """A ReAct-shaped graph whose model turns are scripted tool calls."""
    turns = iter(script)

    def agent(state: AgentState) -> dict[str, Any]:
        names = next(turns, [])
        calls = [
            {
                "name": n,
                "args": {"query": "x", "url": "x", "text": "x"},
                "id": f"{n}-{i}",
            }
            for i, n in enumerate(names)
        ]
        return {"messages": [AIMessage(content="", tool_calls=calls)]}

    def route(state: AgentState) -> str:
        return "tools" if state["messages"][-1].tool_calls else END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent)
    graph.add_node("tools", ToolNode([search, fetch, summarize]))
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", END])
    graph.add_edge("tools", "agent")
    return graph.compile()


def _world(values: dict[str, Any]) -> dict[str, Any]:
    done = {m.name for m in values["messages"] if getattr(m, "type", "") == "tool"}
    return {
        "found": "search" in done,
        "fetched": "fetch" in done,
        "summarized": "summarize" in done,
    }


def test_shadowing_a_running_react_agent() -> None:
    agent = _react_agent([["search"], ["search"], ["fetch"], ["summarize"]])
    result, report = shadow_run(
        agent,
        {"messages": [HumanMessage("research x")]},
        actions=CATALOG,
        goal=GOAL,
        to_world_state=_world,
        to_action=tool_calls,
    )

    # The agent ran as it always does.
    assert [m.name for m in result["messages"] if m.type == "tool"] == [
        "search",
        "search",
        "fetch",
        "summarize",
    ]
    assert [s.action for s in report.steps] == [
        "search",
        "search",
        "fetch",
        "summarize",
    ]
    assert [(d.step, d.agent, d.planned) for d in report.divergences] == [
        (1, "search", "fetch")
    ]
    assert report.goal_reached


def test_shadowing_works_async() -> None:
    from langgoap.shadow import ashadow_run

    agent = _react_agent([["search"], ["fetch"], ["summarize"]])

    async def go() -> Any:
        return await ashadow_run(
            agent,
            {"messages": [HumanMessage("research x")]},
            actions=CATALOG,
            goal=GOAL,
            to_world_state=_world,
            to_action=tool_calls,
        )

    _, report = asyncio.run(go())
    assert report.agreement == 1.0
    assert report.goal_reached
