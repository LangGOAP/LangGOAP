"""Prebuilt GOAP agent one-liner.

Layer A of the three-layer low-code on-ramp (AD-2).  Mirrors
``langgraph.prebuilt.create_react_agent`` in shape: pass tools, a
goal, and optionally an LLM; receive a compiled LangGraph.

**Preconditions and effects are never LLM-inferred.**  The caller
either passes them explicitly, keyed by tool name, or accepts empty
pre/eff actions (which is almost never what you want for a
multi-step planner — the function logs a ``WARNING`` per affected
tool so the misuse is visible).

When ``goal`` is a natural-language string, an ``llm`` must be
provided — :class:`~langgoap.interpreter.GoalInterpreter` converts
the string to a :class:`~langgoap.goals.GoalSpec` once, at
construction time, before the graph is compiled.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Mapping
from datetime import timedelta
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.graph.builder import GoapGraph
from langgoap.graph.options import GoapOptions, split_options
from langgoap.integrations.tools import ActionOverrides, EffectValidator, goapify_tool
from langgoap.qos import ActionQos
from langgoap.types import CostFunction

logger = logging.getLogger(__name__)

# ``COMPILE_OPTIONS`` / ``_check_compile_kwargs`` live in ``_compile_options`` and are
# re-exported here for callers that imported them from this module.


#: The deprecated per-tool maps and the ``ActionOverrides`` field each fills.
_LEGACY_MAPS: dict[str, str] = {
    "preconditions": "preconditions",
    "effects": "effects",
    "resources": "resources",
    "costs": "cost",
    "result_keys": "result_key",
    "max_retries": "max_retries",
    "durations": "duration",
    "effect_validators": "effect_validator",
    "qos": "qos",
    "require_human_approval": "require_human_approval",
    "human_input_key": "human_input_key",
    "can_rerun": "can_rerun",
    "read_only": "read_only",
    "utility": "utility",
    "metadata": "metadata",
}


def create_goap_agent(
    tools: list[BaseTool],
    goal: str | GoalSpec,
    *,
    llm: BaseChatModel | None = None,
    actions: Mapping[str, ActionOverrides] | None = None,
    options: GoapOptions | None = None,
    preconditions: dict[str, dict[str, Any]] | None = None,
    effects: dict[str, dict[str, Any]] | None = None,
    resources: dict[str, dict[str, float]] | None = None,
    costs: dict[str, float] | None = None,
    result_keys: dict[str, str] | None = None,
    max_retries: dict[str, int] | None = None,
    durations: dict[str, timedelta] | None = None,
    effect_validators: dict[str, EffectValidator] | None = None,
    qos: dict[str, ActionQos] | None = None,
    require_human_approval: dict[str, bool | type] | None = None,
    human_input_key: dict[str, str] | None = None,
    can_rerun: dict[str, bool] | None = None,
    read_only: dict[str, bool] | None = None,
    utility: dict[str, float | CostFunction] | None = None,
    metadata: dict[str, dict[str, Any]] | None = None,
    **kwargs: Any,
) -> CompiledStateGraph:
    """Create a compiled GOAP agent from a list of LangChain tools and a goal.

    The returned graph exposes LangGraph's ``invoke`` / ``ainvoke`` and
    returns the JSON-native :class:`~langgoap.graph.state.GoapStateChannels`
    form (``plan`` and ``execution_history`` entries are dicts), so it
    embeds, streams and checkpoints like any LangGraph graph.  Read it with
    :class:`~langgoap.graph.state.GoapResult`: ``GoapResult(result).history``,
    ``.plan`` and ``.goal`` are typed, as on a ``GoapGraph.invoke`` result.
    The goal is the graph's default, so ``agent.invoke({"world_state":
    {...}})`` works; an input ``"goal"`` overrides it.

    **NL-at-invocation-time limitation**: the returned ``CompiledStateGraph``
    has no :meth:`~langgoap.graph.builder.GoapGraph.invoke_nl`.  For
    single-shot NL execution pass ``goal=request_string`` (interpreted once,
    at construction); for repeated NL requests build a :class:`GoapGraph`.

    Args:
        tools: The LangChain tools the agent may call.
        goal: A :class:`GoalSpec`, or a natural-language string.  If a
            string, ``llm`` must be provided.
        llm: Chat model used to interpret a string goal.  Ignored when
            ``goal`` is already a :class:`GoalSpec`.
        actions: Tool name -> :class:`~langgoap.integrations.tools.ActionOverrides`:
            what each tool needs (``preconditions``), does (``effects``),
            costs, where its result goes (``result_key``), and the rest of
            :func:`goapify_tool`'s options.  A name that is not one of
            ``tools`` raises ``ValueError``.  Tools without an entry get
            empty preconditions and effects.
        options: A :class:`~langgoap.graph.options.GoapOptions` with any
            :class:`GoapGraph` option.  Its ``checkpointer`` compiles the
            agent when no ``checkpointer=`` keyword is given.
        preconditions, effects, resources, costs, result_keys, max_retries,
        durations, effect_validators, qos, require_human_approval,
        human_input_key, can_rerun, read_only, utility, metadata: Deprecated
            per-tool maps (tool name -> value), kept for one minor release:
            use ``actions=`` instead.  A tool name that is not one of
            ``tools`` raises ``ValueError``; mixing them with ``actions=``
            raises ``TypeError``.
        **kwargs: Any :class:`GoapOptions` field (``tracer=``,
            ``max_actions=``, ``effect_mode=``, ...), overriding ``options``,
            and :meth:`GoapGraph.compile` options (``checkpointer``,
            ``store``, ``interrupt_before``, ``interrupt_after``).  Any other
            name raises ``TypeError``.

    Returns:
        A compiled :class:`CompiledStateGraph` ready for ``.invoke()``
        or ``.ainvoke()``.  It carries ``goap_goal`` (the resolved
        :class:`GoalSpec`) and ``goap_actions`` (the wrapped
        :class:`ActionSpec` list, e.g. for :func:`langgoap.rehydrate_state`
        when plan actions need their callables back).

    Raises:
        ValueError: ``goal`` is a string but ``llm`` is ``None``, or an
            override names an unknown tool.
        TypeError: An unknown keyword, or ``actions=`` mixed with the
            deprecated maps.
    """
    graph_options, compile_kwargs = split_options(
        "create_goap_agent", options, kwargs, compile_ok=True
    )
    legacy = {
        name: value
        for name, value in (
            ("preconditions", preconditions),
            ("effects", effects),
            ("resources", resources),
            ("costs", costs),
            ("result_keys", result_keys),
            ("max_retries", max_retries),
            ("durations", durations),
            ("effect_validators", effect_validators),
            ("qos", qos),
            ("require_human_approval", require_human_approval),
            ("human_input_key", human_input_key),
            ("can_rerun", can_rerun),
            ("read_only", read_only),
            ("utility", utility),
            ("metadata", metadata),
        )
        if value
    }
    overrides = _overrides(tools, actions, legacy)
    wrapped = _wrap_tools_as_actions(tools, overrides)
    resolved_goal = _resolve_goal(goal, llm=llm, actions=wrapped)

    graph_options = graph_options.replace(goal=resolved_goal)
    graph = GoapGraph(wrapped, options=graph_options)
    if "checkpointer" not in compile_kwargs and graph_options.checkpointer is not None:
        compile_kwargs["checkpointer"] = graph_options.checkpointer
    compiled = graph.compile(**compile_kwargs)
    # The resolved goal (opaque when the input was a natural-language
    # string) and the wrapped actions, for ``rehydrate_state``.
    setattr(compiled, "goap_goal", resolved_goal)
    setattr(compiled, "goap_actions", wrapped)
    return compiled


def _overrides(
    tools: list[BaseTool],
    actions: Mapping[str, ActionOverrides] | None,
    legacy: dict[str, dict[str, Any]],
) -> dict[str, ActionOverrides]:
    """Per-tool overrides from ``actions=`` or the deprecated maps; names checked."""
    known = {t.name for t in tools}
    if actions is not None and legacy:
        raise TypeError(
            "create_goap_agent got actions= and the deprecated per-tool maps "
            f"{sorted(legacy)}; move those into ActionOverrides in actions=."
        )
    if legacy:
        warnings.warn(
            f"create_goap_agent's per-tool maps ({', '.join(sorted(legacy))}) are "
            "deprecated: pass actions={tool_name: ActionOverrides(...)} instead. "
            "They go away in the next minor release.",
            DeprecationWarning,
            stacklevel=3,
        )
        problems = [
            f"{map_name}={sorted(unknown)!r}"
            for map_name, per_tool in legacy.items()
            if (unknown := set(per_tool) - known)
        ]
        if problems:
            raise ValueError(
                "create_goap_agent: per-tool map entries name no tool: "
                + ", ".join(problems)
                + f". Tools: {sorted(known)!r}."
            )
        fields_by_tool: dict[str, dict[str, Any]] = {}
        for map_name, per_tool in legacy.items():
            for tool_name, value in per_tool.items():
                fields_by_tool.setdefault(tool_name, {})[_LEGACY_MAPS[map_name]] = value
        return {name: ActionOverrides(**kw) for name, kw in fields_by_tool.items()}
    chosen = dict(actions or {})
    _check_tool_names(known, chosen, "actions=")
    for name, value in chosen.items():
        if not isinstance(value, ActionOverrides):
            raise TypeError(
                f"create_goap_agent(actions=...)[{name!r}] must be an "
                f"ActionOverrides, got {type(value).__name__}"
            )
    return chosen


def _check_tool_names(known: set[str], given: Mapping[str, Any], where: str) -> None:
    unknown = sorted(set(given) - known)
    if unknown:
        raise ValueError(
            f"create_goap_agent: {where} names unknown tool(s) {unknown}; the "
            f"tools are {sorted(known)}."
        )


def _wrap_tools_as_actions(
    tools: list[BaseTool], overrides: Mapping[str, ActionOverrides]
) -> list[ActionSpec]:
    """Wrap every tool with ``goapify_tool`` and warn on empty-effect tools."""
    wrapped: list[ActionSpec] = []
    tools_without_eff: list[str] = []
    for tool in tools:
        override = overrides.get(tool.name) or ActionOverrides()
        if not override.effects and not override.resources:
            tools_without_eff.append(tool.name)
        wrapped.append(goapify_tool(tool, **override.as_kwargs()))
    if tools_without_eff:
        logger.warning(
            "create_goap_agent: the following tools have no effects or "
            "resources declared and will be treated as no-op actions by "
            "the planner: %s. Pass actions={<tool>: ActionOverrides(effects="
            "{...})} to make them plan-visible.",
            tools_without_eff,
        )
    return wrapped


def _resolve_goal(
    goal: str | GoalSpec,
    *,
    llm: BaseChatModel | None,
    actions: list[ActionSpec],
) -> GoalSpec:
    """Return a ``GoalSpec``, interpreting a natural-language string once."""
    if not isinstance(goal, str):
        return goal
    if llm is None:
        raise ValueError(
            "create_goap_agent received a string goal but no llm. "
            "Pass llm=ChatOpenAI(...) or convert to a GoalSpec beforehand."
        )
    # Local import to keep interpreter dependencies lazy.
    from langgoap.interpreter import GoalInterpreter

    return GoalInterpreter(llm=llm, actions=actions).interpret(goal)


__all__ = ["create_goap_agent"]
