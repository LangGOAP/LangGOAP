"""A GOAP agent learned from a tool-calling agent's recorded conversations.

A ReAct agent decides at every turn which tool to call next.  Its recorded
conversations already show what each tool needs and what it changes:
``cancel_pending_order`` was only called on pending orders and left them
cancelled, with the reason it was given.  :func:`learn_tool_catalog` learns
that from the conversations and returns a :class:`ToolCatalog`, from which
``catalog.agent(goal)`` builds a GOAP agent for one goal:

* **Actions.**  Each tool that changed something becomes an action per
  entity the goal names (``cancel_pending_order[order_id='#W1']``).  A value
  the tool copied from its arguments (the reason) is taken from the goal,
  and the action calls the tool with those arguments.
* **Sensors.**  The tool the agent used to look a kind of record up
  (``get_order_details``) reads the goal's entities before every planning
  round, so the planner starts from the real state, and a replan sees what
  changed.
* **Effects.**  What a tool returns is read the way the conversations were,
  so the world state follows the tool, not the model of it.

Tools are the authority: a tool that refuses (a rule the conversations
never showed) fails its action, and the agent replans or stops.  Facts are
only those the tools' records show: a rule about the conversation itself
(authenticate the user first) is not one, and stays with the application.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from langgoap.actions import ActionSpec
from langgoap.distill import (
    ActionCandidate,
    Trace,
    _record_facts,
    _records,
    backfill,
    distill_actions,
    ground_catalog,
    observed_records,
    tool_steps,
)
from langgoap.goals import GoalSpec
from langgoap.graph.builder import GoapGraph
from langgoap.graph.options import GoapOptions, split_options
from langgoap.integrations.tools import _strict_runner
from langgoap.interpreter import GoalInterpreter

__all__ = ["RecordSensor", "ToolCatalog", "learn_tool_catalog"]


class RecordSensor:
    """Reads entities' records with a lookup tool, as entity facts.

    Each planning round calls ``tool`` once per entity, with the entity id
    as ``argument``, and reports the record's fields as
    :func:`~langgoap.distill.observed_records` does (``order_status[#W1]``).
    """

    def __init__(
        self,
        catalog: ToolCatalog,
        kind: str,
        tool: BaseTool,
        entities: Sequence[str],
        goal: Mapping[str, Any] | None = None,
    ) -> None:
        self._catalog = catalog
        self._goal = dict(goal or {})
        self._kind = kind
        self._tool = _strict_runner(tool)
        self._argument = catalog.records[kind]
        self._entities = tuple(entities)

    @property
    def name(self) -> str:
        return f"{self._tool.name}[{self._kind}]"

    def sense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        facts: dict[str, Any] = {}
        for entity in self._entities:
            facts.update(
                self._catalog.facts(self._tool.invoke({self._argument: entity}))
            )
        return _as_asked(facts, self._goal)

    async def asense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        facts: dict[str, Any] = {}
        for entity in self._entities:
            facts.update(
                self._catalog.facts(await self._tool.ainvoke({self._argument: entity}))
            )
        return _as_asked(facts, self._goal)


@dataclass(frozen=True)
class ToolCatalog:
    """What :func:`learn_tool_catalog` learned, and agents built from it.

    Attributes:
        candidates: One lifted candidate per tool
            (:func:`~langgoap.distill.distill_actions` with entity families):
            review them with :func:`~langgoap.distill.render_catalog`.
        tools: The tools, by name.
        records: Record kind -> the field holding its id (and the argument
            that names it), as given.
        fields: Record kind -> every field the conversations' records showed.
        readers: Record kind -> the tool that looked one record of that kind
            up by its id.  A kind without one cannot be sensed.
    """

    candidates: tuple[ActionCandidate, ...]
    tools: Mapping[str, BaseTool]
    records: Mapping[str, str]
    fields: Mapping[str, tuple[str, ...]]
    readers: Mapping[str, str] = field(default_factory=dict)

    @property
    def families(self) -> dict[str, str]:
        """Fact family -> the argument naming its entity (``order_status`` ->
        ``order_id``)."""
        return {
            f"{kind}_{name}": self.records[kind]
            for kind, names in self.fields.items()
            for name in names
        }

    def candidate(self, name: str) -> ActionCandidate:
        """The candidate learned for tool ``name``."""
        for candidate in self.candidates:
            if candidate.name == name:
                return candidate
        raise KeyError(name)

    def facts(self, result: Any) -> dict[str, Any]:
        """The entity facts in a tool's result (its records)."""
        return _record_facts(_records(result, self.records), self.records, self.fields)

    def read(self, entities: Mapping[str, Iterable[str]]) -> dict[str, Any]:
        """The facts of the records ``entities`` name, looked up with the
        readers: ``{"order_id": ["#W1", "#W2"]}`` reads both orders.

        Keys are id fields (:attr:`records` values); a kind without a
        reader raises ``KeyError``.  No model is called.
        """
        facts: dict[str, Any] = {}
        for argument, ids in entities.items():
            kinds = [k for k, field in self.records.items() if field == argument]
            if not kinds:
                raise KeyError(f"no record kind is identified by {argument!r}")
            for kind in kinds:
                if kind not in self.readers:
                    raise KeyError(f"no tool was seen reading a {kind!r} record")
                tool = _strict_runner(self.tools[self.readers[kind]])
                for entity in ids:
                    facts.update(self.facts(tool.invoke({argument: entity})))
        return facts

    def interpreter(
        self, llm: BaseChatModel, facts: Mapping[str, Any], **kwargs: Any
    ) -> GoalInterpreter:
        """A :class:`~langgoap.interpreter.GoalInterpreter` over the actions on
        the records in ``facts`` (from :meth:`read`).

        Its catalog shows each action grounded for those records, and which
        facts it sets from its arguments, so a request like "cancel my
        laptop order, I don't need it" becomes the goal ``{"order_status[#W2]":
        "cancelled", "order_cancel_reason[#W2]": "no longer needed"}``.  Pass
        ``facts`` as ``world_state`` when interpreting.  ``kwargs`` go to
        :class:`~langgoap.interpreter.GoalInterpreter`.
        """
        families = self.families
        entities = self._entities(facts)
        by_argument = {
            argument: [entity for _, entity in entities.get(argument, ())]
            for argument in set(families.values())
        }
        described = [
            replace(
                spec,
                metadata={
                    **(spec.metadata or {}),
                    "description": self.tools[candidate.name].description or "",
                    "args": dict(self.tools[candidate.name].args),
                },
            )
            for candidate in self.candidates
            if candidate.name in self.tools
            and (candidate.effects or candidate.outcomes or candidate.from_arguments)
            for spec in ground_catalog([candidate], families, by_argument)
        ]
        return GoalInterpreter(llm, described, **kwargs)

    def actions(self, goal: Mapping[str, Any]) -> list[ActionSpec]:
        """Executable actions for the entities ``goal`` names.

        A tool that changed nothing in the conversations is not an action.
        A grounding whose call would lack an argument the tool requires
        (a reason the goal does not give) is left out.
        """
        families = self.families
        entities = self._entities(goal)
        by_argument = {
            argument: [entity for _, entity in entities.get(argument, ())]
            for argument in set(families.values())
        }
        actions: list[ActionSpec] = []
        for candidate in self.candidates:
            tool = self.tools.get(candidate.name)
            if tool is None or not (
                candidate.effects or candidate.outcomes or candidate.from_arguments
            ):
                continue
            for spec in ground_catalog([candidate], families, by_argument, goal=goal):
                metadata = dict(spec.metadata or {})
                call = _call(tool, metadata["arguments"])
                if call is None:
                    continue
                execute, aexecute = self._runner(tool, call, goal)
                actions.append(
                    replace(
                        spec,
                        execute=execute,
                        aexecute=aexecute,
                        metadata={
                            **metadata,
                            "tool": tool.name,
                            "description": tool.description or "",
                        },
                    )
                )
        return actions

    def sensors(self, goal: Mapping[str, Any]) -> list[RecordSensor]:
        """One sensor per record kind ``goal`` names that has a reader."""
        by_kind: dict[str, list[str]] = {}
        for kind, entity in (
            pair for pairs in self._entities(goal).values() for pair in pairs
        ):
            if entity not in by_kind.setdefault(kind, []):
                by_kind[kind].append(entity)
        return [
            RecordSensor(self, kind, self.tools[self.readers[kind]], entities, goal)
            for kind, entities in by_kind.items()
            if kind in self.readers and self.readers[kind] in self.tools
        ]

    def agent(
        self,
        goal: Mapping[str, Any] | GoalSpec,
        *,
        options: GoapOptions | None = None,
        **kwargs: Any,
    ) -> CompiledStateGraph:
        """A compiled GOAP agent for ``goal`` (facts, or a :class:`GoalSpec`
        such as :meth:`interpreter` returns): :meth:`actions`, :meth:`sensors`.

        Takes :class:`GoapOptions` fields and :meth:`GoapGraph.compile`
        options as keywords, as :func:`create_goap_agent` does.  Without
        ``options``, ``effect_mode`` is ``"merged"``: the declared effects
        apply, and the records a tool returns are merged over them.  Given
        sensors run before the catalog's.
        """
        graph_options, compile_kwargs = split_options(
            "ToolCatalog.agent",
            options or GoapOptions(effect_mode="merged"),
            kwargs,
            compile_ok=True,
        )
        spec = goal if isinstance(goal, GoalSpec) else GoalSpec(dict(goal))
        conditions = {k: _canonical_json(v) for k, v in spec.conditions.items()}
        spec = replace(spec, conditions=conditions)
        actions = self.actions(conditions)
        graph_options = graph_options.replace(
            goal=spec,
            sensors=[*(graph_options.sensors or ()), *self.sensors(conditions)],
        )
        compiled = GoapGraph(actions, options=graph_options).compile(**compile_kwargs)
        setattr(compiled, "goap_goal", spec)
        setattr(compiled, "goap_actions", actions)
        return compiled

    def _entities(self, goal: Mapping[str, Any]) -> dict[str, list[tuple[str, str]]]:
        """Argument -> ``(kind, entity)`` for each entity the goal names."""
        kinds = {
            f"{kind}_{name}": kind
            for kind, names in self.fields.items()
            for name in names
        }
        found: dict[str, list[tuple[str, str]]] = {}
        for key in goal:
            family, bracket, rest = key.partition("[")
            if not bracket or not rest.endswith("]") or family not in kinds:
                continue
            kind = kinds[family]
            pair = (kind, rest[:-1])
            listed = found.setdefault(self.records[kind], [])
            if pair not in listed:
                listed.append(pair)
        return found

    def _runner(
        self, tool: BaseTool, call: Mapping[str, Any], goal: Mapping[str, Any]
    ) -> tuple[Any, Any]:
        runner = _strict_runner(tool)
        arguments = dict(call)
        asked = dict(goal)

        def execute(state: dict[str, Any]) -> dict[str, Any]:
            return _as_asked(self.facts(runner.invoke(arguments)), asked)

        async def aexecute(state: dict[str, Any]) -> dict[str, Any]:
            return _as_asked(self.facts(await runner.ainvoke(arguments)), asked)

        return execute, aexecute


def _json(value: Any) -> Any:
    """``value`` decoded, when it is JSON text for a list or an object."""
    if isinstance(value, str) and value[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return None


def _canonical_json(value: Any) -> Any:
    """A list or object given as JSON text, in the canonical form record
    facts use (:func:`~langgoap.distill.observed_records`), so that
    ``'["a","b"]'`` from a model meets ``'["a", "b"]'`` from a record.
    Other values are returned unchanged."""
    decoded = _json(value)
    if isinstance(decoded, (list, dict)):
        return json.dumps(decoded, sort_keys=True, default=str)
    return value


def _as_asked(facts: dict[str, Any], goal: Mapping[str, Any]) -> dict[str, Any]:
    """``facts`` with each list the goal asks for reported as asked when the
    record holds the same items in another order: a tool may store the item
    ids of a return sorted, and that return is the one asked for."""
    for key, wanted in goal.items():
        asked, found = _json(wanted), _json(facts.get(key))
        if (
            isinstance(asked, list)
            and isinstance(found, list)
            and asked != found
            and _items(asked) == _items(found)
        ):
            facts[key] = wanted
    return facts


def _items(values: list[Any]) -> list[str]:
    return sorted(json.dumps(v, sort_keys=True, default=str) for v in values)


def _call(tool: BaseTool, arguments: Mapping[str, Any]) -> dict[str, Any] | None:
    """``arguments`` as ``tool`` takes them, or ``None`` if one it requires
    is missing.  A list or object argument copied as JSON is decoded."""
    declared: Mapping[str, Any] = tool.args
    missing = [
        name
        for name, schema in declared.items()
        if name not in arguments and "default" not in schema
    ]
    if missing:
        return None
    call: dict[str, Any] = {}
    for name, value in arguments.items():
        if name not in declared:
            continue
        if isinstance(value, str) and _structured(declared[name]):
            value = json.loads(value)
        call[name] = value
    return call


def _structured(schema: Mapping[str, Any]) -> bool:
    """Whether an argument's JSON schema takes a list or an object (an
    optional one is declared through ``anyOf``)."""
    types = {schema.get("type")} | {
        option.get("type") for option in schema.get("anyOf", ())
    }
    return bool(types & {"array", "object"})


def learn_tool_catalog(
    conversations: Iterable[Trace | Sequence[Trace]],
    tools: Sequence[BaseTool],
    *,
    records: Mapping[str, str],
    messages: str = "messages",
    user_tools: Collection[str] = (),
    requires: Mapping[str, Mapping[str, Any]] | None = None,
    trust: Literal["policy", "runs"] = "policy",
) -> ToolCatalog:
    """Learn what an agent's tools need and do from its conversations.

    Args:
        conversations: One entry per conversation: a
            :class:`~langgoap.distill.Trace`, or the traces of its turns in
            order (``record_trace``, ``traces_from_langsmith``,
            ``traces_from_otel`` or ``traces_from_genai``).
        tools: The agent's tools.  Actions call them; a recorded tool
            missing here is learned but never an action.
        records: Record kind -> the field holding its id, ``{"order":
            "order_id"}``.  A tool result holding that field is a record, and
            an argument of the same name names one.
        messages: The state key holding the conversation.
        user_tools: Tools whose calls are the agent talking to the user, as
            for :func:`~langgoap.distill.tool_steps`.
        requires: Per tool, preconditions a policy states, with lifted keys
            (``{"cancel_pending_order": {"order_status[order_id]":
            "pending"}}``), as for :func:`~langgoap.distill.distill_actions`.
        trust: As for :func:`~langgoap.distill.distill_actions`.
    """
    convs = [
        [conversation] if isinstance(conversation, Trace) else list(conversation)
        for conversation in conversations
    ]
    calls = [
        call
        for turns in convs
        for trace in turns
        for call in tool_steps(
            trace, messages=messages, respond=None, user_tools=user_tools
        )
        if call.error is None
    ]
    fields: dict[str, set[str]] = {}
    read: dict[str, Counter[str]] = {}
    for call in calls:
        for kind, record in _records(call.result, records):
            key = records[kind]
            fields.setdefault(kind, set()).update(f for f in record if f != key)
            if key in call.args and call.args[key] == record[key]:
                read.setdefault(kind, Counter())[call.tool] += 1
    schema = {kind: tuple(sorted(names)) for kind, names in fields.items()}
    traces = [
        backfill(
            observed_records(
                turns,
                records,
                schema=schema,
                messages=messages,
                user_tools=user_tools,
            )
        )
        for turns in convs
    ]
    families = {
        f"{kind}_{name}": records[kind]
        for kind, names in schema.items()
        for name in names
    }
    candidates = tuple(
        distill_actions(traces, families=families, requires=requires, trust=trust)
    )
    writes = {c.name for c in candidates if c.effects or c.outcomes or c.from_arguments}
    readers = {}
    for kind, counts in read.items():
        lookups = [(n, name) for name, n in counts.items() if name not in writes]
        if lookups:
            readers[kind] = max(lookups, key=lambda item: (item[0], item[1]))[1]
    return ToolCatalog(
        candidates=candidates,
        tools={tool.name: tool for tool in tools},
        records=dict(records),
        fields=schema,
        readers=readers,
    )
