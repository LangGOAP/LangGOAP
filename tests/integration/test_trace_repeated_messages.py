"""A recorded run whose messages carry no ids reads back as it ran (#341).

LangGraph's ``add_messages`` gives every message an id, but a ``messages``
channel with a plain list reducer does not, nor do harnesses that build
their own messages (the τ²-bench live run of #322).  From langchain-core 1.9
every message gets an automatic ``lc_<uuid>`` id instead, which langchain-core
itself ignores when comparing messages, and so does the trace reader. Such a conversation
repeats itself: the agent retries a lookup with the same arguments after
a timeout, and the user answers "yes" twice. The trace reader merges the
history each step repeats, and must still keep those repeats apart, in
order, and say so loudly through ``check_tool_steps`` if it cannot.

The agent and the user are scripted, so the run is exactly the one below.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from langgoap.distill import RESPOND, check_tool_steps, record_trace, tool_steps


class State(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]


def _call(name: str) -> AIMessage:
    return AIMessage(
        "", tool_calls=[{"name": name, "args": {"order": "1"}, "id": None}]
    )


#: What the agent says on each of its turns, in order.
SCRIPT: list[AIMessage] = [
    _call("lookup"),  # times out
    _call("lookup"),  # the same call again
    AIMessage("Order 1 is pending. Cancel it?"),
    _call("cancel"),
    AIMessage("Cancelled. Refund it too?"),
    _call("refund"),
    AIMessage("Done."),
]

RESULTS = {"cancel": "cancelled", "refund": "refunded"}


def _build() -> Any:
    def agent(state: State) -> dict[str, Any]:
        turns = sum(isinstance(m, AIMessage) for m in state["messages"])
        return {"messages": [SCRIPT[turns]]}

    def tools(state: State) -> dict[str, Any]:
        call = state["messages"][-1].tool_calls[0]
        name = call["name"]
        if name == "lookup":
            lookups = sum(
                isinstance(m, ToolMessage) and m.name == "lookup"
                for m in state["messages"]
            )
            text = "Error: TimeoutError: no answer" if lookups == 0 else "pending"
        else:
            text = RESULTS[name]
        return {"messages": [ToolMessage(text, tool_call_id="", name=name)]}

    def user(state: State) -> dict[str, Any]:
        return {"messages": [HumanMessage("yes")]}

    def route(state: State) -> str:
        last = state["messages"][-1]
        if last.tool_calls:
            return "tools"
        return "user" if last.content.endswith("?") else END

    graph = StateGraph(State)
    graph.add_node("agent", agent)
    graph.add_node("tools", tools)
    graph.add_node("user", user)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route, ["tools", "user", END])
    graph.add_edge("tools", "agent")
    graph.add_edge("user", "agent")
    return graph.compile()


def _run() -> tuple[Any, list[BaseMessage]]:
    graph = _build()
    start = {"messages": [HumanMessage("Where is order 1?")]}
    trace = record_trace(graph, start)
    live = graph.invoke(start)["messages"]
    return trace, live


def _automatic(message_id: str | None) -> bool:
    """No id, or one langchain-core (1.9 and later) made up: ``lc_<uuid>``."""
    return message_id is None or (
        message_id.startswith("lc_") and not message_id.startswith("lc_run-")
    )


def test_the_run_has_no_message_ids() -> None:
    """Nothing but its content identifies a message: before langchain-core
    1.9 messages have no id, from 1.9 an automatic one."""
    _, live = _run()
    assert all(_automatic(m.id) for m in live)
    assert [m.content for m in live if isinstance(m, HumanMessage)] == [
        "Where is order 1?",
        "yes",
        "yes",
    ]


def test_the_trace_reads_as_the_run_did() -> None:
    trace, _ = _run()
    steps = tool_steps(trace)
    assert [(s.tool, s.result, s.error, s.turn) for s in steps] == [
        ("lookup", None, "TimeoutError: no answer", 0),
        ("lookup", "pending", None, 0),
        (RESPOND, "Order 1 is pending. Cancel it?", None, 0),
        ("cancel", "cancelled", None, 1),
        (RESPOND, "Cancelled. Refund it too?", None, 1),
        ("refund", "refunded", None, 2),
        (RESPOND, "Done.", None, 2),
    ]


def test_the_trace_checks_against_the_live_run() -> None:
    trace, live = _run()
    assert check_tool_steps(trace, live) == tool_steps(trace)
