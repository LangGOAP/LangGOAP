"""DeepAgents integration — expose GOAP planning as a tool or subagent.

Two integration APIs for embedding LangGOAP inside a DeepAgents agent:

* :func:`create_goap_tool` — wraps a ``GoapGraph`` as a LangChain
  :class:`~langchain_core.tools.BaseTool`.  The main agent calls it via
  the normal tool-calling flow.
* :func:`create_goap_subagent` — returns a
  :class:`~deepagents.middleware.subagents.CompiledSubAgent`-compatible
  dict whose ``runnable`` accepts a ``{messages: [HumanMessage(...)]}``
  state and returns an ``{messages: [AIMessage(...)]}`` state after the
  GOAP loop completes.

Both use :class:`~langgoap.interpreter.GoalInterpreter` to convert the
natural-language request to a :class:`~langgoap.goals.GoalSpec` before
running the planner.

No hard dependency on the ``deepagents`` package — everything is built
on ``langchain-core`` and ``langgraph`` primitives.
"""

from __future__ import annotations

import warnings
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import StructuredTool
from langgraph.graph import StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from langgoap.actions import ActionSpec
from langgoap.graph.builder import GoapGraph
from langgoap.graph.options import GoapOptions, split_options

__all__ = [
    "create_goap_tool",
    "create_goap_subagent",
    "format_goap_result",
]


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------


#: Longest rendering of a single world-state value in a report.
_VALUE_CLIP = 120
#: Most world-state keys listed in a report.
_KEY_CAP = 40


def _clip(value: Any, limit: int = _VALUE_CLIP) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _entry_field(entry: Any, name: str, default: Any = None) -> Any:
    if isinstance(entry, dict):
        return entry.get(name, default)
    return getattr(entry, name, default)


_ROLE_ORDER = ("decision", "perception", "language")


def _format_calls_by_role(by_role: dict[str, Any]) -> list[str]:
    """Model calls per role, decision first and always shown (issue #167)."""
    roles = [*_ROLE_ORDER, *sorted(r for r in by_role if r not in _ROLE_ORDER)]
    lines = ["Model calls by role:"]
    for role in roles:
        entry = by_role.get(role)
        if entry is None and role != "decision":
            continue
        entry = entry if isinstance(entry, dict) else {}
        line = f"  {role}: {int(entry.get('calls', 0))} call(s)"
        tokens = int(entry.get("tokens", 0))
        if tokens:
            line += f", {tokens} tokens"
        cost = float(entry.get("cost_usd", 0.0))
        if cost:
            line += f", ${cost:.4f}"
        lines.append(line)
    return lines


def format_goap_result(result: dict[str, Any]) -> str:
    """Format a ``GoapState`` result dict as a compact human-readable report.

    This text is what a calling agent receives as a tool result, so it
    must stay small regardless of world-state size (issue #57): history
    entries render as one line each (never their state snapshots), failed
    steps show their error, and world-state values are clipped to
    :data:`_VALUE_CLIP` characters with at most :data:`_KEY_CAP` keys.

    Args:
        result: The dict returned by ``GoapGraph.invoke`` / ``ainvoke``
            (or ``invoke_nl`` / ``ainvoke_nl``), or the JSON-native state
            of a compiled graph.

    Returns:
        A multi-line string summarising the outcome, executed actions,
        and final world state.
    """
    lines: list[str] = []
    status = result.get("status", "unknown")
    lines.append(f"GOAP Result: {status}")

    history = result.get("execution_history")
    if history:
        lines.append("")
        lines.append("Executed actions:")
        for entry in history:
            name = _entry_field(entry, "action_name", "?")
            ok = _entry_field(entry, "success", "?")
            line = f"  - {name} (success={ok})"
            error = _entry_field(entry, "error")
            if error and not ok:
                line += f": {_clip(error)}"
            lines.append(line)

    world_state = result.get("world_state")
    by_role = (world_state or {}).get("llm_calls_by_role")
    if isinstance(by_role, dict) and by_role:
        lines.append("")
        lines.extend(_format_calls_by_role(by_role))

    if world_state:
        lines.append("")
        lines.append("Final world state:")
        items = sorted(world_state.items())
        for k, v in items[:_KEY_CAP]:
            lines.append(f"  {k}: {_clip(v)}")
        if len(items) > _KEY_CAP:
            lines.append(f"  … {len(items) - _KEY_CAP} more key(s)")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Tool input schema
# ---------------------------------------------------------------------------


class _GoapToolInput(BaseModel):
    """Input schema for the GOAP planning tool."""

    request: str = Field(
        description="Natural-language description of the goal to achieve."
    )


# ---------------------------------------------------------------------------
# create_goap_tool
# ---------------------------------------------------------------------------


def _bridge_options(
    func_name: str,
    options: GoapOptions | None,
    graph_kwargs: dict[str, Any] | None,
    kwargs: dict[str, Any],
) -> GoapOptions:
    """The bridges' one forwarding path; ``graph_kwargs=`` is a deprecated alias."""
    if graph_kwargs:
        warnings.warn(
            f"{func_name}(graph_kwargs=...) is deprecated: pass options="
            "GoapOptions(...) or the options as keywords.",
            DeprecationWarning,
            stacklevel=3,
        )
        kwargs = {**graph_kwargs, **kwargs}
    resolved, _ = split_options(func_name, options, kwargs, stacklevel=3)
    return resolved


def create_goap_tool(
    actions: list[ActionSpec],
    *,
    llm: BaseChatModel,
    name: str = "goap_planner",
    description: str = "Run a GOAP (Goal-Oriented Action Planning) loop to achieve a goal described in natural language.",
    world_state: dict[str, Any] | None = None,
    graph_kwargs: dict[str, Any] | None = None,
    options: GoapOptions | None = None,
    **kwargs: Any,
) -> StructuredTool:
    """Create a LangChain ``BaseTool`` that runs a GOAP planning loop.

    The returned tool accepts a ``request`` string (natural language),
    interprets it as a ``GoalSpec`` via ``GoalInterpreter``, and runs
    the ``GoapGraph`` to completion.

    Args:
        actions: The action library for the planner.
        llm: Chat model for natural-language goal interpretation.
        name: Tool name visible to the calling agent.
        description: Tool description for the agent's tool catalog.
        world_state: Default initial world state.  May be overridden
            per-invocation if the caller passes a ``world_state`` key.
        graph_kwargs: Deprecated: use ``options=`` or keywords.
        options: A :class:`~langgoap.graph.options.GoapOptions` with any
            :class:`~langgoap.graph.builder.GoapGraph` option.
        **kwargs: Any :class:`GoapOptions` field, overriding ``options``.

    Returns:
        A :class:`~langchain_core.tools.StructuredTool` with both sync
        and async implementations.
    """
    graph = GoapGraph(
        actions,
        options=_bridge_options("create_goap_tool", options, graph_kwargs, kwargs),
    )
    default_ws = dict(world_state or {})

    def _run(request: str) -> str:
        result = graph.invoke_nl(
            request,
            world_state=dict(default_ws),
            llm=llm,
        )
        return format_goap_result(dict(result))

    async def _arun(request: str) -> str:
        result = await graph.ainvoke_nl(
            request,
            world_state=dict(default_ws),
            llm=llm,
        )
        return format_goap_result(dict(result))

    return StructuredTool.from_function(
        func=_run,
        coroutine=_arun,
        name=name,
        description=description,
        args_schema=_GoapToolInput,
    )


# ---------------------------------------------------------------------------
# create_goap_subagent (CompiledSubAgent-compatible dict)
# ---------------------------------------------------------------------------


class _BridgeState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]


def create_goap_subagent(
    actions: list[ActionSpec],
    *,
    llm: BaseChatModel,
    name: str = "goap_planner",
    description: str = "A GOAP (Goal-Oriented Action Planning) subagent that achieves goals described in natural language.",
    world_state: dict[str, Any] | None = None,
    graph_kwargs: dict[str, Any] | None = None,
    options: GoapOptions | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Create a ``CompiledSubAgent``-compatible dict for DeepAgents.

    The returned dict has ``name``, ``description``, and ``runnable``
    keys.  The ``runnable`` is a compiled ``StateGraph`` whose state
    includes a ``messages`` list — the DeepAgents subagent protocol.

    The bridge graph has a single node that:

    1. Extracts the task from the last ``HumanMessage``.
    2. Runs ``GoapGraph.invoke_nl`` / ``ainvoke_nl``.
    3. Returns an ``AIMessage`` with the formatted result.

    Args:
        actions: The action library for the planner.
        llm: Chat model for natural-language goal interpretation.
        name: Subagent name.
        description: Subagent description for routing.
        world_state: Default initial world state.
        graph_kwargs: Deprecated: use ``options=`` or keywords.
        options: A :class:`~langgoap.graph.options.GoapOptions` with any
            :class:`~langgoap.graph.builder.GoapGraph` option.
        **kwargs: Any :class:`GoapOptions` field, overriding ``options``.

    Returns:
        A dict matching the ``CompiledSubAgent`` protocol:
        ``{"name": str, "description": str, "runnable": Runnable}``.
    """
    graph = GoapGraph(
        actions,
        options=_bridge_options("create_goap_subagent", options, graph_kwargs, kwargs),
    )
    default_ws = dict(world_state or {})

    def _extract_task(messages: list[BaseMessage]) -> str:
        """Extract the task description from the last HumanMessage."""
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage):
                return str(msg.content)
        return str(messages[-1].content) if messages else ""

    def _goap_node(state: _BridgeState) -> dict[str, Any]:
        task = _extract_task(state["messages"])
        result = graph.invoke_nl(
            task,
            world_state=dict(default_ws),
            llm=llm,
        )
        report = format_goap_result(dict(result))
        return {"messages": [AIMessage(content=report)]}

    async def _agoap_node(state: _BridgeState) -> dict[str, Any]:
        task = _extract_task(state["messages"])
        result = await graph.ainvoke_nl(
            task,
            world_state=dict(default_ws),
            llm=llm,
        )
        report = format_goap_result(dict(result))
        return {"messages": [AIMessage(content=report)]}

    builder = StateGraph(_BridgeState)
    builder.add_node(
        "goap",
        RunnableLambda(func=_goap_node, afunc=_agoap_node),
    )
    builder.set_entry_point("goap")
    builder.set_finish_point("goap")
    compiled = builder.compile()

    return {
        "name": name,
        "description": description,
        "runnable": compiled,
    }
