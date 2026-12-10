"""Invent planning facts for a message-based agent (#270).

.. warning:: Experimental.  In the pre-registered evaluation on held-out
   τ²-bench domains (airline, telecom), catalogs induced over invented facts
   agreed with hand-written policy catalogs on what is forbidden at an F1 of
   0.40–0.58, short of the 0.7 bar.  The gap came from induction keeping
   every invariant fact as a precondition (#287) and from facts that cannot
   name the entity a call acts on (#288).  :func:`propose_requirements`
   addresses the first, with a policy prior.  In exploratory runs it
   raised airline to 0.85, but telecom stayed at 0.37 because the model's
   reading of the policy left out a rule.  The API may change.

A ReAct agent's state is a list of messages: :func:`~langgoap.distill.tool_steps`
says which tools ran, with what and what they returned, but there are no
planning facts (``user_authenticated``, ``order_status``) for preconditions
and effects to be stated over.  Nobody wrote them down; they are implicit
in the tool results and the agent's policy.

This module follows the LLM-Modulo split the rest of LangGOAP uses: **a
model proposes, the existing gates verify.**

1. :func:`propose_facts`: from the tool definitions, the agent's policy and
   a sample of conversations, a model proposes a small vocabulary of facts.
   Each comes with a natural-language definition and a **labelling
   function**, deterministic Python over the conversation so far, or, for
   a fact that needs judgement ("the customer agreed"), a yes/no question
   for a judge model.
2. :func:`label_traces`: the labelling functions turn each conversation
   into a :class:`~langgoap.distill.Trace` of fact states, one step per
   tool call, so :func:`~langgoap.distill.distill_actions` and
   :func:`~langgoap.distill.check_distilled` run unchanged.  Judge verdicts
   are cached by content, so a second labelling makes no calls.
3. :func:`invent_facts` runs propose, label, distill and gate in rounds,
   feeding problems back to the proposer, with its previous vocabulary, as
   counterexamples: code that does not compile, the exceptions it raised
   and the undeclared values it returned, facts that never change, lint
   findings and replay failures.  The round with the fewest problems is
   the result.

Labelling functions see ``history``, a list of dicts with keys ``tool``,
``args``, ``result`` and ``error``: every tool call so far, ``"respond"``
for what the agent said, and ``"user"`` for what the user said.  They do
not see the upcoming call.  A fact is a property of the conversation, so
every labelled trace is one consistent world state the planner can search.

Proposed code runs under restrictions: one function ``label(history)``,
no imports, no ``while`` loops, no names starting with an underscore, only
the methods of dicts, lists and strings, and a short list of builtins.  That keeps honest
mistakes contained and makes the code easy to review.  It is **not** a
security boundary: review a vocabulary before you run it on data that
could hold hostile text.  The labelling functions classify what tools
returned; they never stand in for an agent's own model calls.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from collections import Counter
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Mapping,
    MutableMapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from typing import Any

from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, Field, ValidationError, field_validator

from langgoap._sansio import Batch, Steps, drive_async, drive_sync, ok
from langgoap.distill import (
    RESPOND,
    ActionCandidate,
    DistillReport,
    Trace,
    TraceStep,
    _conversation,
    _tool_result,
    check_distilled,
    distill_actions,
    tool_steps,
)
from langgoap.lint import LintSeverity

__all__ = [
    "FactProposal",
    "FactSpec",
    "InventionReport",
    "InventionRound",
    "JUDGE_BATCH",
    "JUDGE_CONTEXT",
    "LabellerError",
    "MAX_RANGE",
    "Proposal",
    "ProposedFact",
    "ProposedRequirement",
    "RequirementProposal",
    "Requirements",
    "USER",
    "Verdict",
    "ainvent_facts",
    "alabel_traces",
    "apropose_facts",
    "apropose_requirements",
    "conversation_history",
    "fact_families",
    "invent_facts",
    "label_traces",
    "propose_facts",
    "propose_requirements",
    "render_facts",
]

USER = "user"
"""The ``tool`` of a history entry holding what the user said."""

JUDGE_CONTEXT = 6
"""History entries a judge sees: the most recent ones."""

JUDGE_BATCH = 16
"""Judge questions asked together (concurrently under the async API)."""

_RESULT_CHARS = 400
"""How much of a tool result a proposal prompt shows."""

_JUDGE_CHARS = 200
"""How much of a tool result a judge prompt shows."""


# ---------------------------------------------------------------------------
# Structured output
# ---------------------------------------------------------------------------


class ProposedFact(BaseModel):
    """One fact as a model proposes it."""

    name: str = Field(description="snake_case fact name, e.g. user_authenticated")
    description: str = Field(description="What the fact means, in one sentence")
    values: list[str] = Field(
        description='The values it takes: ["true", "false"] for a yes/no fact, '
        "or the enum members"
    )
    code: str | None = Field(
        default=None,
        description="Python source defining label(history) -> one of values "
        "(a bool for a yes/no fact). Leave empty for a judged fact.",
    )
    question: str | None = Field(
        default=None,
        description="For a fact code cannot decide: a yes/no question a judge "
        "answers from the latest messages. Leave empty when code is given.",
    )
    entity: str | None = Field(
        default=None,
        description="For a fact about each entity of a kind (each order's "
        "status), the tool argument that names the entity, e.g. order_id; "
        "label(history) then returns a dict from entity id to value.",
    )

    @field_validator("values", mode="before")
    @classmethod
    def _plain_values(cls, values: Any) -> Any:
        """Models sometimes list ``null`` or a number among the values."""
        if isinstance(values, list):
            return [str(v) for v in values if v is not None]
        return values


class FactProposal(BaseModel):
    """A proposed vocabulary."""

    facts: list[ProposedFact]
    reasoning: str = Field(description="Why these facts, briefly")


class ProposedRequirement(BaseModel):
    """One fact value a tool needs, as a model reads it off the policy."""

    tool: str = Field(description="The tool's name")
    fact: str = Field(description="A fact from the vocabulary")
    value: str = Field(description="The value the fact must have")
    reason: str = Field(description="The policy sentence that says so")


class RequirementProposal(BaseModel):
    """What the policy requires before each tool."""

    requirements: list[ProposedRequirement]


class Verdict(BaseModel):
    """A judge's answer about one judged fact."""

    answer: bool


# ---------------------------------------------------------------------------
# Facts and their labelling functions
# ---------------------------------------------------------------------------


class LabellerError(ValueError):
    """A labelling function's source is not allowed or does not compile."""


MAX_RANGE = 100_000
"""The longest ``range`` a labelling function may make, so a slip cannot
loop for hours."""


def _range(*args: int) -> range:
    span = range(*args)
    if len(span) > MAX_RANGE:
        raise ValueError(f"range of {len(span)} is longer than {MAX_RANGE}")
    return span


_BUILTINS: dict[str, Any] = {
    f.__name__: f
    for f in (
        abs, all, any, bool, dict, enumerate, filter, float, int, isinstance,
        len, list, map, max, min, next, reversed, round, set, sorted,
        str, sum, tuple, zip,
    )
}  # fmt: skip
_BUILTINS["range"] = _range

_METHODS = frozenset(
    """get items keys values copy count index lower upper strip lstrip rstrip
    startswith endswith split rsplit join replace find rfind isdigit casefold
    title append extend add update pop setdefault remove discard
    isoformat""".split()
)
"""Attributes a labelling function may use: methods of dicts, lists and
strings.  An allowlist, since objects reach the interpreter's internals
through attributes without underscores too (a generator's ``gi_frame``)."""

_FORBIDDEN = (
    ast.Import,
    ast.ImportFrom,
    ast.While,
    ast.Global,
    ast.Nonlocal,
    ast.ClassDef,
    ast.AsyncFunctionDef,
    ast.Await,
    ast.Yield,
    ast.YieldFrom,
    ast.With,
    ast.AsyncWith,
    ast.AsyncFor,
    ast.Delete,
)


def _compile(code: str) -> Callable[[list[dict[str, Any]]], Any]:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise LabellerError(f"does not parse: {exc.msg} (line {exc.lineno})") from exc
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(tree.body) != 1 or len(functions) != 1 or functions[0].name != "label":
        raise LabellerError("must define exactly one function, label(history)")
    if len(functions[0].args.args) != 1:
        raise LabellerError("label must take one argument, history")
    bound = {"label"} | {
        a.arg for n in ast.walk(tree) if isinstance(n, ast.arguments)
        for a in (*n.posonlyargs, *n.args, *n.kwonlyargs, n.vararg, n.kwarg) if a
    } | {
        n.id for n in ast.walk(tree)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }  # fmt: skip
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN):
            raise LabellerError(f"{type(node).__name__} is not allowed")
        if isinstance(node, ast.Attribute) and node.attr not in _METHODS:
            raise LabellerError(f"attribute {node.attr!r} is not allowed")
        if isinstance(node, ast.Name) and (
            node.id.startswith("_") or node.id not in bound | _BUILTINS.keys()
        ):
            raise LabellerError(f"name {node.id!r} is not defined or not allowed")
    scope: dict[str, Any] = {"__builtins__": dict(_BUILTINS)}
    exec(compile(tree, "<label>", "exec"), scope)  # nosec B102: restricted above
    return scope["label"]


def _coerce(value: Any, values: tuple[Any, ...]) -> Any:
    """``value`` as one of ``values``, or ``None`` if it is not one."""
    if isinstance(value, bool):
        return value if value in values else None
    if isinstance(value, str):
        for candidate in values:
            if isinstance(candidate, bool):
                if value.strip().lower() == str(candidate).lower():
                    return candidate
            elif value == candidate:
                return candidate
    return None


@dataclass(frozen=True)
class FactSpec:
    """A planning fact, with how to read it off a conversation.

    Attributes:
        name: The fact's key in the world state.
        description: What it means.
        values: The values it takes (``(True, False)`` for a yes/no fact).
        code: Source of ``label(history)``, for a fact code decides.
        question: For a judged fact, the yes/no question a judge answers.
        entity: For a fact family, one fact per entity (#294): the tool
            argument that names the entity (``order_id``).  The labelling
            function returns ``{entity_id: value}`` and labelled states
            hold ``name[entity_id]`` keys, which
            ``distill_actions(families=...)`` binds to each call.
    """

    name: str
    description: str
    values: tuple[Any, ...] = (True, False)
    code: str | None = None
    question: str | None = None
    entity: str | None = None
    _label: Callable[[list[dict[str, Any]]], Any] | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if (self.code is None) == (self.question is None):
            raise LabellerError(f"{self.name}: give either code or a question")
        if self.question is not None and set(self.values) != {True, False}:
            raise LabellerError(f"{self.name}: a judged fact must be yes/no")
        if self.question is not None and self.entity is not None:
            raise LabellerError(f"{self.name}: a judged fact cannot be a family")
        if self.code is not None:
            try:
                object.__setattr__(self, "_label", _compile(self.code))
            except LabellerError as exc:
                raise LabellerError(f"{self.name}: {exc}") from exc

    @property
    def judged(self) -> bool:
        """Whether a judge, not code, decides this fact."""
        return self.question is not None

    def label(self, history: Sequence[Mapping[str, Any]]) -> Any:
        """The fact's value after ``history``: one of :attr:`values`, or
        ``None`` when the labelling function raised or returned another
        value.  Judged facts are labelled by :func:`label_traces`."""
        return self.diagnose(history)[0]

    def diagnose(self, history: Sequence[Mapping[str, Any]]) -> tuple[Any, str | None]:
        """:meth:`label`, with why there is no value: the exception the
        labelling function raised, or the undeclared value it returned."""
        if self._label is None:
            raise TypeError(f"{self.name} is judged; label it with label_traces")
        try:
            # A copy: the function may change what it is given, and the
            # next fact must see the conversation as it was.
            value = self._label(copy.deepcopy([dict(entry) for entry in history]))
        except Exception as exc:
            return None, f"raised {type(exc).__name__}: {exc}"
        if self.entity is not None:
            return self._per_entity(value)
        coerced = _coerce(value, self.values)
        if coerced is None:
            return None, f"returned {value!r}, not one of {list(self.values)}"
        return coerced, None

    def _per_entity(self, value: Any) -> tuple[Any, str | None]:
        """A family's answer: each entity's value; undeclared ones left out."""
        if not isinstance(value, Mapping):
            return None, f"returned {value!r}, not a dict of entity values"
        kept: dict[str, Any] = {}
        problem = None
        for entity, raw in value.items():
            coerced = _coerce(raw, self.values)
            if coerced is None:
                problem = problem or (
                    f"returned {raw!r} for {entity}, not one of {list(self.values)}"
                )
                continue
            kept[str(entity)] = coerced
        return kept, problem

    def keyed(self, value: Any) -> dict[str, Any]:
        """A labelled value as state keys: ``{name: value}``, or for a
        family ``{name[entity]: value}`` per entity."""
        if self.entity is None:
            return {self.name: value}
        return {f"{self.name}[{e}]": v for e, v in (value or {}).items()}

    @classmethod
    def from_proposal(cls, proposed: ProposedFact) -> FactSpec:
        """Build from a model's proposal (raises :class:`LabellerError`)."""
        lowered = [v.strip().lower() for v in proposed.values]
        values: tuple[Any, ...]
        if sorted(lowered) == ["false", "true"] or not proposed.values:
            values = (True, False)
        else:
            values = tuple(proposed.values)
        return cls(
            proposed.name,
            proposed.description,
            values,
            code=proposed.code or None,
            question=None if proposed.code else (proposed.question or None),
            entity=proposed.entity or None,
        )


# ---------------------------------------------------------------------------
# Conversations as history
# ---------------------------------------------------------------------------


def conversation_history(
    trace: Trace, *, messages: str = "messages", user_tools: Collection[str] = ()
) -> list[dict[str, Any]]:
    """A trace's conversation as labelling functions see it.

    One entry per tool call (as :func:`~langgoap.distill.tool_steps` gives
    them, with ``"respond"`` for what the agent said) and one with
    ``tool="user"`` per user message, in order.  With ``user_tools``, the
    user's messages are those tools' results, and user-role messages after
    the agent's first are the harness's, so they are left out.
    """
    steps = tool_steps(trace, messages=messages, user_tools=user_tools)
    conversation, _ = _conversation(trace, messages)
    user_calls = {
        call.get("id")
        for m in conversation
        if m.type == "ai"
        for call in m.tool_calls
        if call.get("name") in user_tools
    }
    first_ai = next((i for i, m in enumerate(conversation) if m.type == "ai"), None)
    said: list[tuple[int, int, dict[str, Any]]] = []
    for position, message in enumerate(conversation):
        if message.type == "human" and (
            not user_tools or first_ai is None or position < first_ai
        ):
            text, _ = _tool_result(message)
            said.append((position, 1, _entry(USER, {}, text, None)))
        elif message.type == "tool" and message.tool_call_id in user_calls:
            reply, error = _tool_result(message)
            if error is None:
                said.append((position, 1, _entry(USER, {}, reply, None)))
    entries = [
        (s.position, 0, _entry(s.tool, s.args, s.result, s.error)) for s in steps
    ]
    return [entry for _, _, entry in sorted(entries + said, key=lambda e: e[:2])]


def _entry(
    tool: str, args: Mapping[str, Any], result: Any, error: str | None
) -> dict[str, Any]:
    return {"tool": tool, "args": dict(args), "result": result, "error": error}


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Ask:
    """A request for a structured model call."""

    model: Any
    schema: type[BaseModel]
    prompt: str


def _invoke(request: _Ask) -> Any:
    return _answered(
        request,
        request.model.with_structured_output(request.schema).invoke(request.prompt),
    )


async def _ainvoke(request: _Ask) -> Any:
    return _answered(
        request,
        await request.model.with_structured_output(request.schema).ainvoke(
            request.prompt
        ),
    )


def _answered(request: _Ask, answer: Any) -> Any:
    """``answer``, unless the model gave none: tool-calling structured
    output returns ``None`` when the model calls no tool, which is a
    malformed answer like any other."""
    if answer is None:
        raise OutputParserException(
            f"the model returned no {request.schema.__name__} (it called no tool)"
        )
    return answer


def _render(entry: Mapping[str, Any], limit: int = _RESULT_CHARS) -> str:
    result = entry["result"]
    text = (
        result
        if isinstance(result, str)
        else json.dumps(result, default=repr, ensure_ascii=False)
    )
    if len(text) > limit:
        text = text[:limit] + " ..."
    if entry["tool"] == USER:
        return f"USER: {text}"
    if entry["tool"] == RESPOND:
        return f"AGENT: {text}"
    args = json.dumps(entry["args"], default=repr, ensure_ascii=False)
    outcome = f"ERROR {entry['error']}" if entry["error"] else text
    return f"CALL {entry['tool']}({args}) -> {outcome}"


def _judge_prompt(fact: FactSpec, history: Sequence[Mapping[str, Any]]) -> str:
    recent = "\n".join(_render(e, _JUDGE_CHARS) for e in history[-JUDGE_CONTEXT:])
    recent = recent or "(nothing yet)"
    return (
        "You label a conversation between a support agent and a user.\n"
        f"Fact: {fact.name}: {fact.description}\n"
        f"Question: {fact.question}\n\n"
        f"The conversation so far (most recent last):\n{recent}\n\n"
        "Answer the question about the conversation as it stands now."
    )


def _judge_key(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def _label_steps(
    traces: Sequence[Trace],
    facts: Sequence[FactSpec],
    judge: Any,
    cache: MutableMapping[str, bool],
    messages: str,
    user_tools: Collection[str],
    only: Collection[str] | None,
) -> Steps[list[Trace]]:
    if judge is None and any(f.judged for f in facts):
        raise ValueError("judged facts need a judge model")
    judged = [f for f in facts if f.judged]
    plans = []
    for trace in traces:
        history = conversation_history(trace, messages=messages, user_tools=user_tools)
        actions = [
            i
            for i, e in enumerate(history)
            if e["tool"] != USER
            and (only is None or e["tool"] in only or e["tool"] == RESPOND)
        ]
        cuts = [actions[0] if actions else len(history), *actions[1:], len(history)]
        plans.append((trace, history, actions, cuts))

    # A judge prompt depends only on the history before it, so every
    # uncached one is known now and can be asked in batches.
    asks: dict[str, str] = {}
    for _, history, _, cuts in plans:
        for cut in cuts:
            for fact in judged:
                prompt = _judge_prompt(fact, history[:cut])
                key = _judge_key(prompt)
                if key not in cache:
                    asks.setdefault(key, prompt)
    pending = list(asks.items())
    for at in range(0, len(pending), JUDGE_BATCH):
        chunk = pending[at : at + JUDGE_BATCH]
        outcomes = yield Batch(_Ask(judge, Verdict, prompt) for _, prompt in chunk)
        for (key, _), outcome in zip(chunk, outcomes):
            cache[key] = bool(ok(outcome).answer)

    labelled: list[Trace] = []
    for trace, history, actions, cuts in plans:
        states = []
        for cut in cuts:
            prefix = history[:cut]
            values: dict[str, Any] = {}
            for fact in facts:
                if not fact.judged:
                    values.update(fact.keyed(fact.label(prefix)))
            for fact in judged:
                values[fact.name] = cache[_judge_key(_judge_prompt(fact, prefix))]
            states.append(values)
        steps = []
        for n, index in enumerate(actions):
            before, after = states[n], states[n + 1]
            entry = history[index]
            steps.append(
                TraceStep(
                    entry["tool"],
                    before,
                    {k: v for k, v in after.items() if before.get(k) != v},
                    entry["error"],
                    args=dict(entry["args"] or {}),
                )
            )
        labelled.append(Trace(states[0], tuple(steps), states[-1], run_id=trace.run_id))
    return labelled


def label_traces(
    traces: Iterable[Trace],
    facts: Sequence[FactSpec],
    *,
    judge: Any = None,
    cache: MutableMapping[str, bool] | None = None,
    messages: str = "messages",
    user_tools: Collection[str] = (),
    actions: Collection[str] | None = None,
) -> list[Trace]:
    """Label conversations with ``facts``: one :class:`Trace` of fact
    states per conversation, one step per tool call (``"respond"`` for
    what the agent said), ready for :func:`~langgoap.distill.distill_actions`.

    A step's ``before`` is the facts after everything before the call; its
    ``update`` the facts it and the user's following messages changed.  A
    fact whose labelling function raised or returned an undeclared value is
    ``None`` there.  Judged facts are asked of ``judge`` (a chat model with
    structured output), :data:`JUDGE_BATCH` at a time (concurrently with
    :func:`alabel_traces`); verdicts go in ``cache`` keyed by the prompt's
    hash, so pass the same mapping again (or a persisted one) to label
    without calls.  ``actions`` limits the steps to calls of those tools
    (and ``"respond"``); other calls still count in the history the facts
    are read from, and what they change goes with the step before them
    (or into the start state).
    """
    return drive_sync(
        _label_steps(
            list(traces),
            facts,
            judge,
            {} if cache is None else cache,
            messages,
            user_tools,
            actions,
        ),
        _invoke,
    )


async def alabel_traces(
    traces: Iterable[Trace],
    facts: Sequence[FactSpec],
    *,
    judge: Any = None,
    cache: MutableMapping[str, bool] | None = None,
    messages: str = "messages",
    user_tools: Collection[str] = (),
    actions: Collection[str] | None = None,
) -> list[Trace]:
    """Async :func:`label_traces`."""
    return await drive_async(
        _label_steps(
            list(traces),
            facts,
            judge,
            {} if cache is None else cache,
            messages,
            user_tools,
            actions,
        ),
        _ainvoke,
    )


# ---------------------------------------------------------------------------
# Proposing
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Proposal:
    """What a model proposed.

    Attributes:
        facts: The facts whose labelling function compiled.
        rejected: ``(name, reason)`` for each that did not.
        reasoning: The model's stated reasoning.
    """

    facts: tuple[FactSpec, ...]
    rejected: tuple[tuple[str, str], ...] = ()
    reasoning: str = ""


_ENTITY_INSTRUCTIONS = """\
When the policy speaks of each entity of a kind (an order can be cancelled
only if *its* status is pending), make the fact a family: set entity to the
tool argument that names the entity (order_id) and have label(history)
return a dict from each entity id seen so far to its value. A call is then
checked against the entity it names, not the last one seen.
"""

_INSTRUCTIONS = """\
You design the planning facts for a tool-using agent, so a planner can
state each tool's preconditions and effects over them.

Propose at most {budget} facts that capture what the policy requires before
an action and what the tools establish: identities verified, the status of
the thing being acted on, eligibility rules, the user's consent. Prefer
yes/no facts; use a small enum only for a status the policy distinguishes.

For each fact, write a labelling function:

    def label(history):
        ...

history is a list of dicts with keys "tool", "args", "result", "error":
every tool call so far in order, "respond" entries for what the agent said
(result is the text) and "user" entries for what the user said. A failed
call has "error" set; result may be a dict, list or string. Return one of
the fact's values (True/False for a yes/no fact). Use only plain Python:
no imports, no while loops, no names starting with an underscore. Read the
latest relevant result when a status can change.

Only when code cannot decide a fact (whether the user agreed, say), leave
code empty and give a yes/no question for a judge instead. Use this rarely.
"""


def _tool_lines(tools: Iterable[Any]) -> list[str]:
    lines = []
    for tool in tools:
        if isinstance(tool, Mapping):
            spec = tool.get("function", tool)
            name, description = spec.get("name"), spec.get("description") or ""
            schema = spec.get("parameters") or spec.get("input_schema") or {}
        else:
            from langchain_core.utils.function_calling import convert_to_openai_tool

            spec = convert_to_openai_tool(tool)["function"]
            name, description = spec["name"], spec.get("description") or ""
            schema = spec.get("parameters") or {}
        params = ", ".join(sorted((schema.get("properties") or {})))
        lines.append(
            f"- {name}({params}): {description.strip().splitlines()[0] if description.strip() else ''}"
        )
    return lines


def _proposal_prompt(
    histories: Sequence[Sequence[Mapping[str, Any]]],
    tools: Sequence[Any],
    policy: str | None,
    budget: int,
    feedback: Sequence[str],
    previous: Sequence[FactSpec] | None = None,
    entities: bool = False,
) -> str:
    parts = [_INSTRUCTIONS.format(budget=budget)]
    if entities:
        parts.append(_ENTITY_INSTRUCTIONS)
    if policy:
        parts.append(f"The agent's policy:\n{policy.strip()}")
    if tools:
        parts.append("The agent's tools:\n" + "\n".join(_tool_lines(tools)))
    for n, history in enumerate(histories, 1):
        parts.append(f"Conversation {n}:\n" + "\n".join(_render(e) for e in history))
    if previous is not None:
        parts.append("Your previous vocabulary:\n" + render_facts(previous))
    if feedback:
        parts.append(
            "It had these problems. Fix them, keeping the facts that worked:\n"
            + "\n".join(f"- {line}" for line in feedback)
        )
    return "\n\n".join(parts)


def _propose_steps(
    model: Any,
    traces: Sequence[Trace],
    tools: Sequence[Any],
    policy: str | None,
    budget: int,
    sample: int,
    feedback: Sequence[str],
    messages: str,
    user_tools: Collection[str],
    previous: Sequence[FactSpec] | None = None,
    entities: bool = False,
) -> Steps[Proposal]:
    histories = [
        conversation_history(t, messages=messages, user_tools=user_tools)
        for t in traces[:sample]
    ]
    prompt = _proposal_prompt(
        histories, tools, policy, budget, feedback, previous, entities
    )
    outcome = yield _Ask(model, FactProposal, prompt)
    if isinstance(outcome.error, (ValidationError, OutputParserException)):
        # A malformed answer is a problem to feed back, not a crash.
        return Proposal(
            (), (("(the answer)", f"did not parse: {_brief(outcome.error)}"),)
        )
    answer: FactProposal = ok(outcome)
    facts: list[FactSpec] = []
    rejected: list[tuple[str, str]] = []
    names: set[str] = set()
    for proposed in answer.facts[:budget]:
        if proposed.name in names:
            rejected.append((proposed.name, "duplicate name"))
            continue
        try:
            facts.append(FactSpec.from_proposal(proposed))
            names.add(proposed.name)
        except LabellerError as exc:
            rejected.append((proposed.name, str(exc)))
    return Proposal(tuple(facts), tuple(rejected), answer.reasoning)


def _brief(error: Exception) -> str:
    """A parse error on one line, without the documentation links."""
    lines = [
        line.strip()
        for line in str(error).splitlines()
        if line.strip() and not line.strip().startswith("For further information")
    ]
    return " ".join(lines)[:_RESULT_CHARS]


def propose_facts(
    model: Any,
    traces: Iterable[Trace],
    *,
    tools: Iterable[Any] = (),
    policy: str | None = None,
    budget: int = 8,
    sample: int = 3,
    feedback: Sequence[str] = (),
    messages: str = "messages",
    user_tools: Collection[str] = (),
) -> Proposal:
    """Ask ``model`` (a chat model with structured output) for a fact
    vocabulary.

    The prompt holds the ``policy`` text, the ``tools`` (LangChain tools,
    or definitions as :func:`~langgoap.distill.tools_from_genai` returns
    them), the first ``sample`` conversations of ``traces`` and any
    ``feedback`` from an earlier round.  At most ``budget`` facts are kept;
    those whose code is not allowed or does not compile are in
    :attr:`Proposal.rejected`.
    """
    return drive_sync(
        _propose_steps(
            model,
            list(traces),
            list(tools),
            policy,
            budget,
            sample,
            feedback,
            messages,
            user_tools,
        ),
        _invoke,
    )


async def apropose_facts(
    model: Any,
    traces: Iterable[Trace],
    *,
    tools: Iterable[Any] = (),
    policy: str | None = None,
    budget: int = 8,
    sample: int = 3,
    feedback: Sequence[str] = (),
    messages: str = "messages",
    user_tools: Collection[str] = (),
) -> Proposal:
    """Async :func:`propose_facts`."""
    return await drive_async(
        _propose_steps(
            model,
            list(traces),
            list(tools),
            policy,
            budget,
            sample,
            feedback,
            messages,
            user_tools,
        ),
        _ainvoke,
    )


# ---------------------------------------------------------------------------
# What the policy requires (#287)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Requirements:
    """What a model read off the policy, over a vocabulary.

    Attributes:
        requires: Per tool, the fact values it needs, ready for
            ``distill_actions(requires=...)``.  Every tool asked about is
            here, needing nothing if the policy says nothing about it.
        reasons: ``(tool, fact) -> the policy sentence`` cited.
        discarded: ``(tool, fact, value, why)`` for each answer that named
            an unknown tool or fact, or a value the fact does not take.
    """

    requires: Mapping[str, Mapping[str, Any]]
    reasons: Mapping[tuple[str, str], str] = field(default_factory=dict)
    discarded: tuple[tuple[str, str, str, str], ...] = ()


_REQUIREMENT_INSTRUCTIONS = """For each tool, say which facts must have which value before the agent may
call it, as the policy states. Cite the policy sentence for each.

A rule the policy states for every action, or for a kind of action
(identify the user before anything else, say, or get consent before any
change), is a requirement of each tool it covers: list it for every one of
those tools.

List only what the policy requires: leave out a tool the policy places no
condition on, even if it always happened to run in some state. Use only
the facts and values below.
"""


def _lifted(fact: FactSpec) -> str:
    """How a requirement names the fact: a family by its lifted key."""
    return fact.name if fact.entity is None else f"{fact.name}[{fact.entity}]"


def _tool_name(tool: Any) -> str:
    if isinstance(tool, Mapping):
        return str(tool.get("function", tool).get("name"))
    return str(getattr(tool, "name"))


def _requirement_steps(
    model: Any,
    facts: Sequence[FactSpec],
    tools: Sequence[Any],
    names: Sequence[str],
    policy: str | None,
) -> Steps[Requirements]:
    known = {_lifted(f): f for f in facts}
    parts = [_REQUIREMENT_INSTRUCTIONS]
    if policy:
        parts.append(f"The agent's policy:\n{policy.strip()}")
    described = {_tool_name(t) for t in tools}
    lines = _tool_lines(tools) + [f"- {n}" for n in names if n not in described]
    parts.append("The tools:\n" + "\n".join(lines))
    parts.append(
        "The facts:\n"
        + "\n".join(
            f"- {_lifted(f)} ({', '.join(map(repr, f.values))}): {f.description}"
            + (f" (of the {f.entity} the call names)" if f.entity else "")
            for f in facts
        )
    )
    outcome = yield _Ask(model, RequirementProposal, "\n\n".join(parts))
    requires: dict[str, dict[str, Any]] = {name: {} for name in names}
    if isinstance(outcome.error, (ValidationError, OutputParserException)):
        return Requirements(
            requires,
            discarded=(("", "", "", f"did not parse: {_brief(outcome.error)}"),),
        )
    answer: RequirementProposal = ok(outcome)
    reasons: dict[tuple[str, str], str] = {}
    discarded: list[tuple[str, str, str, str]] = []
    for r in answer.requirements:
        fact = known.get(r.fact)
        value = None if fact is None else _coerce(r.value, fact.values)
        why = (
            "unknown tool" if r.tool not in requires
            else "unknown fact" if fact is None
            else f"not one of {list(fact.values)}" if value is None
            else None
        )  # fmt: skip
        if why is not None:
            discarded.append((r.tool, r.fact, r.value, why))
            continue
        requires[r.tool][r.fact] = value
        reasons[(r.tool, r.fact)] = r.reason
    return Requirements(requires, reasons, tuple(discarded))


def _names(
    tools: Sequence[Any],
    histories: Iterable[Sequence[Mapping[str, Any]]],
) -> list[str]:
    names = [_tool_name(t) for t in tools]
    for history in histories:
        for entry in history:
            if entry["tool"] not in names and entry["tool"] not in (RESPOND, USER):
                names.append(entry["tool"])
    return names


def propose_requirements(
    model: Any,
    facts: Iterable[FactSpec],
    *,
    tools: Iterable[Any] = (),
    traces: Iterable[Trace] = (),
    policy: str | None = None,
    messages: str = "messages",
    user_tools: Collection[str] = (),
) -> Requirements:
    """Ask ``model`` what the ``policy`` requires before each tool, over
    the vocabulary ``facts``: a prior for
    ``distill_actions(requires=...)``.

    The tools asked about are ``tools`` and any other tool ``traces``
    called (``messages`` and ``user_tools`` as for :func:`propose_facts`).  Answers outside the vocabulary are discarded, so the prior
    cannot invent facts; :func:`~langgoap.distill.distill_actions` then
    keeps only what the recorded runs allow.
    """
    tools = list(tools)
    histories = [
        conversation_history(t, messages=messages, user_tools=user_tools)
        for t in traces
    ]
    return drive_sync(
        _requirement_steps(model, list(facts), tools, _names(tools, histories), policy),
        _invoke,
    )


async def apropose_requirements(
    model: Any,
    facts: Iterable[FactSpec],
    *,
    tools: Iterable[Any] = (),
    traces: Iterable[Trace] = (),
    policy: str | None = None,
    messages: str = "messages",
    user_tools: Collection[str] = (),
) -> Requirements:
    """Async :func:`propose_requirements`."""
    tools = list(tools)
    histories = [
        conversation_history(t, messages=messages, user_tools=user_tools)
        for t in traces
    ]
    return await drive_async(
        _requirement_steps(model, list(facts), tools, _names(tools, histories), policy),
        _ainvoke,
    )


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InventionRound:
    """One round of :func:`invent_facts`.

    Attributes:
        proposal: What the model proposed.
        labelled: The traces labelled with its facts.
        candidates: Actions induced over them.
        report: The gates' verdict, on the candidates without requirements
            a successful run broke (:attr:`ActionCandidate.contradicted`):
            those runs broke the policy, which says nothing about the
            vocabulary.
        feedback: The problems found, as sent to the next round.
        requirements: What the policy requires, when asked for.
    """

    proposal: Proposal
    labelled: tuple[Trace, ...]
    candidates: tuple[ActionCandidate, ...]
    report: DistillReport
    feedback: tuple[str, ...]
    requirements: Requirements | None = None


@dataclass(frozen=True)
class InventionReport:
    """Every round of :func:`invent_facts`.

    The result is the :attr:`best` round, the one with the fewest problems
    (the earliest on a tie): a model does not always improve on feedback.
    """

    rounds: tuple[InventionRound, ...]

    @property
    def best(self) -> InventionRound:
        return min(self.rounds, key=lambda r: len(r.feedback))

    @property
    def facts(self) -> tuple[FactSpec, ...]:
        return self.best.proposal.facts

    @property
    def candidates(self) -> tuple[ActionCandidate, ...]:
        return self.best.candidates

    @property
    def report(self) -> DistillReport:
        return self.best.report

    @property
    def ok(self) -> bool:
        """Whether the best round left nothing to feed back."""
        return not self.best.feedback


_MAX_PROBLEMS = 12
"""Replay problems quoted back per round."""

_MAX_REASONS = 3
"""Distinct reasons quoted back per fact without a value."""


def _feedback(
    proposal: Proposal,
    histories: Sequence[Sequence[Mapping[str, Any]]],
    labelled: Sequence[Trace],
    report: DistillReport,
    candidates: Sequence[ActionCandidate] = (),
) -> list[str]:
    lines = [f"{name}: rejected, {reason}" for name, reason in proposal.rejected]
    for fact in proposal.facts:
        why: Counter[str] = Counter()
        if not fact.judged:
            for history in histories:
                for cut in range(len(history) + 1):
                    problem = fact.diagnose(history[:cut])[1]
                    if problem is not None:
                        why[problem] += 1
        states = [
            state
            for trace in labelled
            for state in (trace.initial, *(s.before for s in trace.steps), trace.final)
        ]
        if fact.entity is not None:
            if not any(fact.entity in s.args for t in labelled for s in t.steps):
                lines.append(
                    f"{fact.name}: no call passes {fact.entity}, so it never binds"
                )
            # A family has no key for an entity not seen yet: that is not
            # a missing value.
            seen = [
                v
                for state in states
                for k, v in state.items()
                if k.startswith(f"{fact.name}[")
            ] or [None]
        else:
            seen = [state.get(fact.name) for state in states]
        unknown = sum(v is None for v in seen)
        if seen and unknown == len(seen):
            reasons = "; ".join(p for p, _ in why.most_common(_MAX_REASONS))
            lines.append(f"{fact.name}: never has a value: {reasons or 'no states'}")
            continue
        if unknown:
            reasons = "; ".join(f"{p} ({n}x)" for p, n in why.most_common(_MAX_REASONS))
            lines.append(
                f"{fact.name}: no value at {unknown} of {len(seen)} states: {reasons}"
            )
        if len({v for v in seen if v is not None}) < 2:
            lines.append(
                f"{fact.name}: never changes in any conversation, so it says nothing"
            )
    lines += [
        f"lint {f.severity.value}: {f.message}"
        for f in report.findings
        if f.severity in (LintSeverity.ERROR, LintSeverity.WARNING)
    ]
    lines += report.replay.problems[:_MAX_PROBLEMS]
    for candidate in candidates:
        for error in dict.fromkeys(candidate.unexplained):
            lines.append(
                f"{candidate.name} was refused ({error}) while every "
                "precondition held: no fact says why"
            )
    return lines


def _unbroken(candidate: ActionCandidate) -> ActionCandidate:
    """``candidate`` without the requirements a successful run broke."""
    if not candidate.contradicted:
        return candidate
    kept = {
        k: v
        for k, v in candidate.preconditions.items()
        if k not in candidate.contradicted
    }
    return replace(candidate, preconditions=kept)


def _invent_steps(
    model: Any,
    traces: Sequence[Trace],
    tools: Sequence[Any],
    policy: str | None,
    judge: Any,
    rounds: int,
    budget: int,
    sample: int,
    cache: MutableMapping[str, bool],
    messages: str,
    user_tools: Collection[str],
    only: Collection[str] | None,
    requirements: bool,
    entities: bool,
) -> Steps[InventionReport]:
    done: list[InventionRound] = []
    feedback: Sequence[str] = ()
    previous: Sequence[FactSpec] | None = None
    histories = [
        conversation_history(t, messages=messages, user_tools=user_tools)
        for t in traces
    ]
    for _ in range(1 + rounds):
        proposal = yield from _propose_steps(
            model, traces, tools, policy, budget, sample, feedback, messages,
            user_tools, previous, entities,
        )  # fmt: skip
        previous = proposal.facts
        labelled = yield from _label_steps(
            traces, proposal.facts, judge, cache, messages, user_tools, only
        )
        names = [f.name for f in proposal.facts]
        required = None
        if requirements:
            required = yield from _requirement_steps(
                model, proposal.facts, tools, _names(tools, histories), policy
            )
        families = fact_families(proposal.facts)
        candidates = distill_actions(
            labelled,
            facts=names,
            requires=None if required is None else required.requires,
            families=families,
        )
        # Runs that broke a policy requirement are the agent's violations,
        # not the vocabulary's flaws: gate without those requirements, or
        # the round whose prior requires least would look best.
        report = check_distilled(
            [_unbroken(c) for c in candidates], labelled, families=families
        )
        feedback = tuple(_feedback(proposal, histories, labelled, report, candidates))
        done.append(
            InventionRound(
                proposal, tuple(labelled), tuple(candidates), report, feedback,
                required,
            )
        )  # fmt: skip
        if not feedback:
            break
    return InventionReport(tuple(done))


def invent_facts(
    model: Any,
    traces: Iterable[Trace],
    *,
    tools: Iterable[Any] = (),
    policy: str | None = None,
    judge: Any = None,
    rounds: int = 2,
    budget: int = 8,
    sample: int = 3,
    cache: MutableMapping[str, bool] | None = None,
    messages: str = "messages",
    user_tools: Collection[str] = (),
    actions: Collection[str] | None = None,
    requirements: bool = False,
    entities: bool = False,
) -> InventionReport:
    """Propose facts, label ``traces``, induce actions and gate them, then
    feed the problems back for up to ``rounds`` more proposals.

    Stops early when a round leaves nothing to fix.  ``judge`` labels
    judged facts (default: none allowed); ``cache`` holds its verdicts;
    ``actions`` is as for :func:`label_traces`.  With ``requirements``,
    each round also asks ``model`` what the policy requires before each
    tool (:func:`propose_requirements`) and induces with that prior, so
    facts that merely held are not preconditions (#287); refusals no fact
    explains are fed back.  With ``entities``, the proposer may make a fact
    a family, one fact per entity (#294); induction and the gates bind it
    to each call's arguments.  The other arguments are as for
    :func:`propose_facts`.  Check the
    result on conversations it did not see: a vocabulary explains the
    traces it was fitted on by construction.
    """
    return drive_sync(
        _invent_steps(
            model, list(traces), list(tools), policy, judge, rounds, budget, sample,
            {} if cache is None else cache, messages, user_tools, actions,
            requirements, entities,
        ),
        _invoke,
    )  # fmt: skip


async def ainvent_facts(
    model: Any,
    traces: Iterable[Trace],
    *,
    tools: Iterable[Any] = (),
    policy: str | None = None,
    judge: Any = None,
    rounds: int = 2,
    budget: int = 8,
    sample: int = 3,
    cache: MutableMapping[str, bool] | None = None,
    messages: str = "messages",
    user_tools: Collection[str] = (),
    actions: Collection[str] | None = None,
    requirements: bool = False,
    entities: bool = False,
) -> InventionReport:
    """Async :func:`invent_facts`."""
    return await drive_async(
        _invent_steps(
            model, list(traces), list(tools), policy, judge, rounds, budget, sample,
            {} if cache is None else cache, messages, user_tools, actions,
            requirements, entities,
        ),
        _ainvoke,
    )  # fmt: skip


def fact_families(facts: Iterable[FactSpec]) -> dict[str, str]:
    """The families among ``facts``, as ``distill_actions(families=...)``
    takes them: fact name -> the argument that names its entity."""
    return {f.name: f.entity for f in facts if f.entity is not None}


def render_facts(facts: Iterable[FactSpec]) -> str:
    """The vocabulary as reviewable Python: each fact's definition, values
    and labelling function (or judge question)."""
    blocks = []
    for fact in facts:
        values = ", ".join(map(repr, fact.values))
        head = f"# {fact.name} ({'judged' if fact.judged else 'code'}): {values}\n# {fact.description}"
        if fact.entity is not None:
            head += f"\n# entity: {fact.entity} (one fact per entity)"
        body = fact.code.strip() if fact.code else f"# judge: {fact.question}"
        blocks.append(f"{head}\n{body}")
    return "\n\n\n".join(blocks) + "\n"
