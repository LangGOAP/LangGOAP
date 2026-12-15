"""Natural language to GoalSpec interpreter using LLM structured output.

Converts free-text requests like "Generate a report under $5" into formal
GoalSpec objects via LangChain's ``with_structured_output()`` mechanism.
Provider-agnostic: works with any ``BaseChatModel`` that supports structured
output (OpenAI, Anthropic, Google, local models, etc.).

Architecture::

    "Generate a report under $5"
            ↓
    [GoalInterpreter.interpret()]
      ├─ Build prompt (system message with action catalog + user request)
      ├─ LLM call via with_structured_output(InterpretedGoal)
      └─ Convert InterpretedGoal → GoalSpec
            ↓
    GoalSpec(conditions={"report_complete": True}, ...)
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Annotated, Any, Literal, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, BeforeValidator, Field, WithJsonSchema

from langgoap.actions import ActionSpec
from langgoap.callbacks import llm_role
from langgoap.goals import ConstraintSpec, GoalSpec
from langgoap.predicates import satisfied_by
from langgoap.types import ObjectiveDirection

# ---------------------------------------------------------------------------
# Pydantic schemas (LLM-facing)
# ---------------------------------------------------------------------------


class InterpretedConstraint(BaseModel):
    """A resource constraint extracted from natural language.

    ``level`` distinguishes hard ("must not exceed $5") from soft
    ("would be nice to stay under $5") constraints.  Defaults to
    ``"hard"`` so pre-existing mocks that omit the field continue to
    produce hard constraints.
    """

    key: str = Field(description="Resource key (e.g. 'cost_usd', 'total_tokens')")
    max: float | None = Field(default=None, description="Upper bound, or null")
    min: float | None = Field(default=None, description="Lower bound, or null")
    weight: float = Field(default=1.0, description="Relative importance (default 1.0)")
    level: Literal["hard", "soft"] = Field(
        default="hard",
        description=(
            "'hard' (must not violate) or 'soft' (prefer not to "
            "violate; incurs a weighted penalty). Use 'soft' for "
            "language like 'ideally', 'preferably', 'nice to have'."
        ),
    )


class InterpretedObjective(BaseModel):
    """An optimization objective extracted from natural language."""

    metric: str = Field(description="Metric name to optimize")
    direction: Literal["minimize", "maximize"] = Field(
        description="Optimization direction — must be 'minimize' or 'maximize'"
    )


def _conditions_from_pairs(value: Any) -> Any:
    """``[{"key": k, "value": v}, ...]``, as the model writes the conditions,
    as the mapping ``{k: v}``.  A mapping passes through."""
    if not isinstance(value, list):
        return value
    conditions: dict[str, Any] = {}
    for pair in value:
        if not isinstance(pair, dict) or set(pair) != {"key", "value"}:
            raise ValueError(f"a condition must be {{key, value}}, got {pair!r}")
        if pair["key"] in conditions:
            raise ValueError(f"condition {pair['key']!r} is given twice")
        conditions[pair["key"]] = pair["value"]
    return conditions


#: How the model is asked for the conditions: a list of ``{key, value}``
#: pairs.  A strict structured-output schema (Anthropic's ``json_schema``,
#: OpenAI's strict mode) closes every object, so an open mapping would admit
#: no key at all.
_CONDITIONS_SCHEMA = {
    "type": "array",
    "description": (
        "Required world-state conditions: one {key, value} pair per "
        "world-state key, each value a hashable scalar"
    ),
    "items": {
        "type": "object",
        "properties": {
            "key": {"type": "string"},
            "value": {
                "anyOf": [
                    {"type": "string"},
                    {"type": "integer"},
                    {"type": "number"},
                    {"type": "boolean"},
                ]
            },
        },
        "required": ["key", "value"],
        "additionalProperties": False,
    },
}

Conditions = Annotated[
    dict[str, Any],
    BeforeValidator(_conditions_from_pairs),
    WithJsonSchema(_CONDITIONS_SCHEMA),
]


class InterpretedGoal(BaseModel):
    """Structured goal extracted from a natural language request.

    This is a transient LLM output — deliberately a mutable Pydantic model,
    not a frozen dataclass.  Converted to ``GoalSpec`` before use in planning.

    ``conditions`` is a mapping in Python; the model writes it as a list of
    ``{key, value}`` pairs (see :data:`_CONDITIONS_SCHEMA`).

    Note:
        ``conditions`` defaults to an empty dict so that LLM structured output
        always parses successfully even when a model omits the field (common
        with smaller models in function-calling mode when constraints dominate
        the request).  Emptiness is validated by :func:`to_goal_spec`, which
        raises ``ValueError`` if no conditions were extracted.
    """

    conditions: Conditions = Field(default_factory=dict)
    constraints: list[InterpretedConstraint] = Field(
        default_factory=list,
        description="Hard resource/budget constraints",
    )
    objectives: list[InterpretedObjective] = Field(
        default_factory=list,
        description="Optimization targets (minimize/maximize)",
    )
    reasoning: str = Field(
        default="",
        description="Brief explanation of how the goal was derived",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def build_action_catalog(actions: list[ActionSpec]) -> str:
    """Format a list of actions into a human-readable catalog for the prompt.

    Includes name, preconditions, effects, description (from metadata),
    and resources for each action.  When some actions feed others, a last
    line names the *outcomes*: the static effects no action needs as a
    precondition, which is what a request usually asks for.  Without it
    small models tend to pick an intermediate flag, or copy the start
    state, as the goal of a chained domain.
    """
    if not actions:
        return "(no actions available)"

    lines: list[str] = []
    for action in actions:
        parts = [f"- **{action.name}**"]
        if action.preconditions:
            parts.append(f"  Preconditions: {dict(action.preconditions)}")
        if action.has_dynamic_effects:
            parts.append(
                f"  Effects: <dynamic, keys={sorted(action.effect_key_set())}>"
            )
        elif action.effects:
            parts.append(f"  Effects: {dict(action.effects)}")  # type: ignore[arg-type]
        if action.metadata and action.metadata.get("description"):
            parts.append(f"  Description: {action.metadata['description']}")
        if action.metadata and action.metadata.get("args"):
            args = action.metadata["args"]
            rendered = ", ".join(
                (
                    f"{name}: {spec.get('type', 'any')}"
                    if isinstance(spec, dict)
                    else str(name)
                )
                for name, spec in dict(args).items()
            )
            if rendered:
                parts.append(f"  Args: {rendered}")
        copies = (action.metadata or {}).get("sets_from_arguments")
        if copies:
            parts.append(
                "  Sets from its arguments: "
                + ", ".join(
                    f"{key} ({_copied_from(source, action)})"
                    for key, source in dict(copies).items()
                )
            )
        if action.resources:
            parts.append(f"  Resources: {dict(action.resources)}")
        lines.append("\n".join(parts))

    outcomes = _outcomes(actions)
    if outcomes:
        lines.append(
            "\nOutcomes (effects no action needs as a precondition, so what a "
            "request usually asks for): " + ", ".join(outcomes)
        )
    return "\n".join(lines)


def _copied_from(source: str | list[str], action: ActionSpec) -> str:
    """How a fact copied from ``source`` is written: the argument, as JSON
    text when it is a list or an object."""
    if not isinstance(source, str):
        return f"a JSON object of {', '.join(source)}"
    schema = dict((action.metadata or {}).get("args") or {}).get(source)
    kind = schema.get("type") if isinstance(schema, dict) else None
    shape = {"array": ", a JSON list", "object": ", a JSON object"}.get(str(kind), "")
    return f"the {source} argument{shape}"


def _outcomes(actions: list[ActionSpec]) -> list[str]:
    """``key=value`` for each static effect no action's precondition uses.

    An effect is used when a precondition on its key is met by the value it
    sets; a guard such as ``{"answered": False}`` on the action that sets
    ``answered=True`` does not use it.  Empty when no effect is used at all:
    then every effect is an outcome and the line would add nothing.
    """
    static = [
        (key, value)
        for action in actions
        if not action.has_dynamic_effects
        for key, value in dict(action.effects).items()  # type: ignore[arg-type]
    ]

    def used(key: str, value: Any) -> bool:
        return any(
            key in action.preconditions
            and satisfied_by(action.preconditions[key], value)
            for action in actions
        )

    outcomes = [f"{key}={value!r}" for key, value in static if not used(key, value)]
    if len(outcomes) == len(static):
        return []
    return list(dict.fromkeys(outcomes))


def to_goal_spec(interpreted: InterpretedGoal) -> GoalSpec:
    """Convert an InterpretedGoal (LLM output) to a GoalSpec (planning type).

    Maps InterpretedConstraint → ConstraintSpec,
    InterpretedObjective → ObjectiveDirection enum.

    Raises:
        ValueError: If ``conditions`` is empty; if a condition value is not a
            hashable scalar (``bool``, ``str``, ``int``, or ``float``); if a
            constraint has ``min > max`` (validated by
            :class:`~langgoap.goals.ConstraintSpec`).  All three errors can
            occur when an LLM hallucinates invalid values — callers should
            catch ``ValueError`` and prompt the user to rephrase.

    Note:
        Objective ``direction`` is constrained to ``Literal["minimize",
        "maximize"]`` on :class:`InterpretedObjective` itself — Pydantic
        rejects any other value before this function is called.
    """
    if not interpreted.conditions:
        raise ValueError(
            "LLM returned empty conditions — cannot create a meaningful GoalSpec. "
            "Ask the user to rephrase the request with a concrete end-state."
        )

    _SCALAR_TYPES = (bool, int, float, str)
    bad = {
        k: type(v).__name__
        for k, v in interpreted.conditions.items()
        if not isinstance(v, _SCALAR_TYPES)
    }
    if bad:
        raise ValueError(
            f"Condition values must be bool, int, float, or str. "
            f"Non-scalar keys returned by LLM: {bad}. "
            f"Ask the user to rephrase so the goal uses only scalar values."
        )

    constraints = tuple(
        ConstraintSpec(
            key=c.key,
            max=c.max,
            min=c.min,
            weight=c.weight,
            level=c.level,
        )
        for c in interpreted.constraints
    )

    # InterpretedObjective.direction is Literal["minimize", "maximize"]; Pydantic
    # guarantees no other value reaches here.
    _direction_map: dict[str, ObjectiveDirection] = {
        "minimize": ObjectiveDirection.MINIMIZE,
        "maximize": ObjectiveDirection.MAXIMIZE,
    }
    objectives: MappingProxyType[str, ObjectiveDirection] | None = None
    if interpreted.objectives:
        objectives = MappingProxyType(
            {
                obj.metric: _direction_map[obj.direction]
                for obj in interpreted.objectives
            }
        )

    # MappingProxyType wrapping satisfies GoalSpec's field type annotation.
    # GoalSpec.__post_init__ detects it is already a MappingProxyType and skips re-wrapping.
    return GoalSpec(
        conditions=MappingProxyType(interpreted.conditions),
        constraints=constraints,
        objectives=objectives,
    )


# ---------------------------------------------------------------------------
# Default system prompt
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM_PROMPT = """\
You are a goal interpreter for a Goal-Oriented Action Planning (GOAP) system.
Given a natural language request, extract a structured goal specification.

## Available Actions

{action_catalog}

## Current World State

{world_state}

## Instructions

1. **conditions**: The goal: what must be true *after* the request is \
carried out, taken from the action effects above with the value the effect \
sets (for example, if an action has effect {{'report_sent': True}} and the \
user wants a report sent, conditions = {{'report_sent': True}}). Prefer the \
outcomes listed above, if any. Never copy the current world state, and never use a \
value no action sets. An action that *sets from its arguments* takes those \
values from the goal: when the request calls for that action, include every \
fact it sets from its arguments, with the value the request gives (a JSON \
list or object written as compact JSON text, e.g. '["1001"]'). Ask for \
the outcome the user asked for even when the current world state seems to \
rule it out (the planner decides what is possible), and never replace it \
with a different outcome the user did not ask for. Values must be hashable \
scalars: bool, str, int, or float.

2. **constraints**: Extract resource constraints from budget/limit language \
(e.g. "under $5" → key="cost_usd", max=5.0). Only include constraints \
explicitly stated in the request.

3. **objectives**: Extract optimization targets from language like \
"minimize", "cheapest", "fastest", "maximize quality". Map to the \
appropriate metric and direction ("minimize" or "maximize").

4. **reasoning**: Briefly explain how you derived the goal from the request.

Return ONLY the structured goal. Do not include actions or plans.\
"""


# ---------------------------------------------------------------------------
# GoalInterpreter
# ---------------------------------------------------------------------------


def _default_structured_output_kwargs(llm: BaseChatModel) -> dict[str, Any]:
    """Auto-detect provider-specific structured output kwargs.

    OpenAI models get ``function_calling``, as before ``conditions`` was
    sent as pairs.  Claude models get ``json_schema`` (Anthropic's
    structured outputs) when they have it: current models refuse the forced
    tool call ``function_calling`` relies on, and would call the tool only
    when they chose to.  Other models get their package's default.
    """
    try:
        # ``BaseChatOpenAI`` covers ``ChatOpenAI``, ``AzureChatOpenAI`` and
        # other OpenAI-compatible subclasses (issue #59).
        from langchain_openai.chat_models.base import BaseChatOpenAI

        if isinstance(llm, BaseChatOpenAI):
            return {"method": "function_calling"}
    except ImportError:
        pass
    try:
        from langchain_anthropic import ChatAnthropic
    except ImportError:
        return {}
    if isinstance(llm, ChatAnthropic) and not llm.model.startswith(
        _CLAUDE_WITHOUT_STRUCTURED_OUTPUTS
    ):
        return {"method": "json_schema"}
    return {}


#: Claude models released before Anthropic's structured outputs: Claude 3 and
#: the first Claude 4 models.  Every later one has them.
_CLAUDE_WITHOUT_STRUCTURED_OUTPUTS = (
    "claude-3",
    "claude-opus-4-0",
    "claude-opus-4-2025",
    "claude-sonnet-4-0",
    "claude-sonnet-4-2025",
)


class GoalInterpreter:
    """Converts natural language requests into GoalSpec objects via LLM.

    Uses ``BaseChatModel.with_structured_output()`` to extract structured
    goals from free-text requests.  Provider-agnostic: any chat model
    that supports structured output works.

    Args:
        llm: A LangChain chat model (e.g. ``ChatOpenAI``, ``ChatAnthropic``).
        actions: Available GOAP actions (used to build the prompt catalog).
        system_prompt: Custom system prompt template.  Must contain
            ``{action_catalog}`` and ``{world_state}`` placeholders.
            Defaults to :data:`DEFAULT_SYSTEM_PROMPT`.
        structured_output_kwargs: Optional keyword arguments forwarded to
            ``llm.with_structured_output()``.  Use this for provider-specific
            options, e.g. ``{"method": "function_calling"}`` for OpenAI when
            ``conditions`` must remain an open dict (OpenAI strict JSON-schema
            mode requires ``additionalProperties: false`` on all objects, which
            is incompatible with a free-form conditions mapping).  When
            ``None`` (the default), auto-detects OpenAI-compatible models
            and applies ``{"method": "function_calling"}`` automatically.
        include_world_state: Whether the prompt shows the current world
            state at all.  Only planning-relevant keys (those some action
            reads or writes) are ever included.
        max_world_state_chars: Cap on the rendered world state.
        reject_unknown_keys: Raise ``ValueError`` from :meth:`interpret` when
            a goal key is set by no action's declared effects and absent
            from the world state, so a key the model invented fails here
            rather than as a ``no_plan`` (#151).  A tool's ``result_key``
            does not count: the planner reasons over declared effects only,
            as :func:`~langgoap.lint.validate_domain` does.  Off by default: ``invoke_nl`` then still
            returns a ``no_plan`` result with its explanation.
    """

    def __init__(
        self,
        llm: BaseChatModel,
        actions: list[ActionSpec],
        system_prompt: str | None = None,
        structured_output_kwargs: dict[str, Any] | None = None,
        include_world_state: bool = True,
        max_world_state_chars: int = 2000,
        reject_unknown_keys: bool = False,
    ) -> None:
        self._reject_unknown_keys = reject_unknown_keys
        self._llm = llm
        self._actions = actions
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._include_world_state = include_world_state
        self._max_world_state_chars = max_world_state_chars

        if structured_output_kwargs is None:
            structured_output_kwargs = _default_structured_output_kwargs(llm)

        self._structured_llm = llm.with_structured_output(
            InterpretedGoal, **(structured_output_kwargs or {})
        )

    def _render_world_state(self, world_state: dict[str, Any] | None) -> str:
        """Planning-relevant world-state keys only, clipped (issue #59).

        The prompt used to interpolate ``str(world_state)`` verbatim, which
        shipped secrets and multi-kilobyte documents to the model.  Only
        keys that some action reads or writes are planning-relevant; the
        rendering is capped at ``max_world_state_chars``.
        """
        if not self._include_world_state:
            return "(not provided)"
        if not world_state:
            return "{}"
        keys: set[str] = set()
        for action in self._actions:
            keys.update(action.preconditions.keys())
            keys.update(action.effect_key_set())
        relevant = {k: v for k, v in world_state.items() if k in keys}
        text = repr(relevant)
        if len(text) > self._max_world_state_chars:
            text = text[: self._max_world_state_chars - 1] + "…"
        return text

    def build_messages(
        self, request: str, world_state: dict[str, Any] | None
    ) -> list[SystemMessage | HumanMessage]:
        catalog = build_action_catalog(self._actions)
        ws_str = self._render_world_state(world_state)
        system_text = self._system_prompt.format(
            action_catalog=catalog,
            world_state=ws_str,
        )
        return [SystemMessage(content=system_text), HumanMessage(content=request)]

    def interpret(
        self, request: str, world_state: dict[str, Any] | None = None
    ) -> GoalSpec:
        """Interpret a natural language request and return a GoalSpec.

        Raises:
            ValueError: As :func:`to_goal_spec`; with ``reject_unknown_keys``,
                also when a goal key is set by no action and absent from
                *world_state* (#151).
        """
        raw = self.interpret_raw(request, world_state=world_state)
        return self._checked(to_goal_spec(raw), world_state)

    async def ainterpret(
        self, request: str, world_state: dict[str, Any] | None = None
    ) -> GoalSpec:
        """Async variant of :meth:`interpret`."""
        raw = await self.ainterpret_raw(request, world_state=world_state)
        return self._checked(to_goal_spec(raw), world_state)

    def _checked(self, goal: GoalSpec, world_state: dict[str, Any] | None) -> GoalSpec:
        if not self._reject_unknown_keys:
            return goal
        producible = set().union(*(a.effect_key_set() for a in self._actions))
        unknown = sorted(
            k
            for k in goal.conditions
            if k not in producible and k not in (world_state or {})
        )
        if unknown:
            raise ValueError(
                f"The interpreted goal uses key(s) {unknown!r}, which no action "
                f"sets and the world state does not hold (actions set: "
                f"{sorted(producible)!r}). Ask the user to rephrase, or add an "
                "action that produces them."
            )
        return goal

    def interpret_raw(
        self, request: str, world_state: dict[str, Any] | None = None
    ) -> InterpretedGoal:
        """Interpret a request and return the raw InterpretedGoal.

        Preserves the ``reasoning`` field for debugging/transparency.
        """
        messages = self.build_messages(request, world_state)
        with llm_role("decision"):
            return cast(InterpretedGoal, self._structured_llm.invoke(messages))

    async def ainterpret_raw(
        self, request: str, world_state: dict[str, Any] | None = None
    ) -> InterpretedGoal:
        """Async variant of :meth:`interpret_raw`."""
        messages = self.build_messages(request, world_state)
        with llm_role("decision"):
            return cast(InterpretedGoal, await self._structured_llm.ainvoke(messages))
