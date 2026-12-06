"""Distil candidate ``ActionSpec`` s from ``StateGraph`` traces (#162).

Migrating an existing LangGraph agent means writing its action model, the
hard part.  This module proposes one from runs of the agent:

1. :func:`record_trace` / :func:`arecord_trace` run a compiled graph and
   keep, for each node run, the state it received and the update it wrote
   (LangGraph's ``tasks`` stream).
2. :func:`distill_actions` induces one :class:`ActionCandidate` per node,
   in the style of safe action-model learning (SAM; Stern & Juba, 2017):
   *preconditions* are the facts that held every time the node ran,
   *effects* the facts it always wrote with the same value.  A fact the
   node wrote with different values becomes a set of observed *outcomes*;
   :meth:`ActionCandidate.determinized` turns them into one action per
   outcome (all-outcomes determinization, as in FF-Replan), and at run time
   the executor's observed effects and replanning handle the outcome that
   actually happens.
3. :func:`replay_fidelity` checks the model against traces, ideally
   held-out ones: is every recorded step allowed by the induced
   preconditions, did it write an observed outcome, and does the planner
   reach each trace's end state in at most as many steps.
4. :func:`render_catalog` writes the candidates as Python source for a
   human to review.  Nothing here changes the agent.

**Facts and data.** Only some state keys are planning facts.  A key is
*data* (kept out of the model, listed on the candidate) when a write of it
is unhashable (lists, dicts, messages), a string longer than
:data:`MAX_FACT_STRING`, or, for a node seen at least
:data:`MIN_DATA_OBSERVATIONS` times, a string or number that never repeats
(free text, ids).  Booleans, ``None`` and ``Enum`` members are always
facts: a verdict seen once each way is two outcomes, not data.  Keys no
node writes (the graph's inputs) are not facts either.  Pass ``facts=`` to
:func:`distill_actions` when the guess is wrong.

Equality conditions cannot say "after refund *or* troubleshoot": a node
reached by several paths gets only the facts common to all of them, often
none, so its order is left to the planner.  Review adds what is missing.

Preconditions induced from a few traces are as strong as the evidence: a
fact that happened to hold every time becomes a precondition until a trace
shows the node running without it.  That is why the output is proposed
code, gated by replay and review, never applied automatically.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from langgraph.errors import GraphBubbleUp

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.planner.astar import plan
from langgoap.predicates import strict_equal

#: Strings longer than this are data, not planning facts.
MAX_FACT_STRING = 64


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceStep:
    """One node run: the state it received and the update it wrote."""

    node: str
    before: Mapping[str, Any]
    update: Mapping[str, Any]
    error: str | None = None


@dataclass(frozen=True)
class Trace:
    """One run of a graph: its start state, node runs and final state.

    ``error`` is the exception that ended the run, if one did; the node
    run that raised it is the step whose ``error`` is set.
    """

    initial: Mapping[str, Any]
    steps: tuple[TraceStep, ...]
    final: Mapping[str, Any]
    error: str | None = None


class _Recorder:
    def __init__(self) -> None:
        self.initial: dict[str, Any] | None = None
        self.final: dict[str, Any] = {}
        self.started: dict[str, tuple[str, dict[str, Any]]] = {}
        self.steps: list[TraceStep] = []

    def feed(self, mode: str, payload: Any) -> None:
        if mode == "values":
            if self.initial is None:
                self.initial = dict(payload)
            self.final = dict(payload)
            return
        if "input" in payload:
            # The graph state the step started from, not the task's input:
            # a Send task's input is its payload, and a node with its own
            # input schema sees a projection.
            self.started[payload["id"]] = (payload["name"], dict(self.final))
            return
        name, before = self.started.pop(payload["id"], (payload["name"], {}))
        if payload.get("interrupts"):
            return  # paused mid-run: it wrote nothing; the resumed run counts
        result = payload.get("result")
        update = dict(result) if isinstance(result, Mapping) else {}
        error = payload.get("error")
        self.steps.append(
            TraceStep(name, before, update, None if error is None else str(error))
        )

    def trace(self, error: BaseException | None = None) -> Trace:
        return Trace(
            dict(self.initial or {}),
            tuple(self.steps),
            dict(self.final),
            None if error is None else f"{type(error).__name__}: {error}",
        )


def _same(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    """Two fact dicts with the same keys and strictly equal values (#157)."""
    return a.keys() == b.keys() and all(strict_equal(a[k], b[k]) for k in a)


def record_trace(graph: Any, input: Any, config: Any = None) -> Trace:
    """Run the compiled ``graph`` on ``input`` and record every node run.

    A node that raises ends the run as it would anyway, but the trace is
    returned rather than lost: the failing step carries the error, and so
    does :attr:`Trace.error`.  An interrupted node run is not recorded;
    record the resumed run (``Command(resume=...)``) as a trace of its own.
    """
    recorder = _Recorder()
    try:
        for mode, payload in graph.stream(
            input, config, stream_mode=["values", "tasks"]
        ):
            recorder.feed(mode, payload)
    except GraphBubbleUp:
        raise
    except Exception as exc:
        return recorder.trace(exc)
    return recorder.trace()


async def arecord_trace(graph: Any, input: Any, config: Any = None) -> Trace:
    """Async :func:`record_trace`."""
    recorder = _Recorder()
    try:
        async for mode, payload in graph.astream(
            input, config, stream_mode=["values", "tasks"]
        ):
            recorder.feed(mode, payload)
    except GraphBubbleUp:
        raise
    except Exception as exc:
        return recorder.trace(exc)
    return recorder.trace()


# ---------------------------------------------------------------------------
# Induction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionCandidate:
    """A proposed action for one graph node.

    Attributes:
        name: The node's name.
        preconditions: Facts that held every time the node ran.
        effects: Facts it always wrote with the same value.
        outcomes: For facts it wrote with different values (or only
            sometimes), each distinct combination observed.
        data_keys: Keys it wrote that are data, not planning facts.
        observations: How many runs the candidate is induced from.
    """

    name: str
    preconditions: dict[str, Any]
    effects: dict[str, Any]
    outcomes: tuple[dict[str, Any], ...] = ()
    data_keys: tuple[str, ...] = ()
    observations: int = 0

    def determinized(self) -> list[ActionSpec]:
        """One ``ActionSpec`` per observed outcome (just one without outcomes)."""
        if not self.outcomes:
            return [ActionSpec(self.name, self.preconditions, self.effects)]
        return [
            ActionSpec(
                _outcome_name(self.name, outcome),
                self.preconditions,
                {**self.effects, **outcome},
            )
            for outcome in self.outcomes
        ]


def _outcome_name(name: str, outcome: Mapping[str, Any]) -> str:
    # repr: an outcome x=1 and an outcome x="1" must get different names.
    inner = ",".join(f"{k}={v!r}" for k, v in sorted(outcome.items())) or "no-change"
    return f"{name}[{inner}]"


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return not (isinstance(value, str) and len(value) > MAX_FACT_STRING)


#: Writes a never-repeating key needs before it counts as data.
MIN_DATA_OBSERVATIONS = 3


def _open_ended(value: Any) -> bool:
    """A value from an open-ended domain: text or a number (not a bool,
    ``None`` or an ``Enum`` member, whose domains are small and fixed)."""
    return isinstance(value, (str, int, float)) and not isinstance(
        value, (bool, enum.Enum)
    )


def _data_keys(runs: Mapping[str, list[TraceStep]]) -> set[str]:
    data: set[str] = set()
    for steps in runs.values():
        written: dict[str, list[Any]] = {}
        for step in steps:
            for key, value in step.update.items():
                written.setdefault(key, []).append(value)
        for key, values in written.items():
            if not all(_hashable(v) for v in values):
                data.add(key)
            elif (
                len(values) >= MIN_DATA_OBSERVATIONS
                and all(_open_ended(v) for v in values)
                and len(set(values)) == len(values)
            ):
                data.add(key)  # never repeats: free text, ids, counters
    return data


def distill_actions(
    traces: Iterable[Trace], *, facts: Iterable[str] | None = None
) -> list[ActionCandidate]:
    """Induce one :class:`ActionCandidate` per node from ``traces``.

    ``facts`` overrides which keys are planning facts (default: the keys
    some node writes that are not data, see the module docstring).  Failed
    node runs are ignored.  Candidates come back in order of first
    appearance.
    """
    runs: dict[str, list[TraceStep]] = {}
    for trace in traces:
        for step in trace.steps:
            if step.error is None:
                runs.setdefault(step.node, []).append(step)
    data = _data_keys(runs)
    if facts is None:
        fact_keys = {
            k for steps in runs.values() for s in steps for k in s.update
        } - data
    else:
        fact_keys = set(facts)

    candidates: list[ActionCandidate] = []
    for name, steps in runs.items():
        pre: dict[str, Any] | None = None
        for step in steps:
            seen = {
                k: v for k, v in step.before.items() if k in fact_keys and _hashable(v)
            }
            pre = (
                seen
                if pre is None
                else {
                    k: v
                    for k, v in pre.items()
                    if k in seen and strict_equal(seen[k], v)
                }
            )
        written = [{k: v for k, v in s.update.items() if k in fact_keys} for s in steps]
        keys = {k for w in written for k in w}
        effects = {
            k: written[0][k]
            for k in sorted(keys)
            if all(k in w and strict_equal(w[k], written[0][k]) for w in written)
        }
        outcomes: list[dict[str, Any]] = []
        for w in written:
            outcome = {k: v for k, v in sorted(w.items()) if k not in effects}
            if not any(_same(outcome, seen_outcome) for seen_outcome in outcomes):
                outcomes.append(outcome)
        if outcomes == [{}]:
            outcomes = []
        # A key the caller declared a fact is modelled above, not data.
        own_data = sorted({k for s in steps for k in s.update} & (data - fact_keys))
        candidates.append(
            ActionCandidate(
                name=name,
                preconditions=pre or {},
                effects=effects,
                outcomes=tuple(outcomes),
                data_keys=tuple(own_data),
                observations=len(steps),
            )
        )
    return candidates


# ---------------------------------------------------------------------------
# Gates
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReplayReport:
    """How well a candidate model explains a set of traces.

    Attributes:
        traces: Traces checked.
        valid: Traces whose every step the model allows (preconditions
            held, writes match an effect or an observed outcome).
        reproduced: Traces whose end state the planner reaches, from their
            start state, in at most as many steps as succeeded in the trace.
        problems: One line per step or trace the model does not explain.
    """

    traces: int
    valid: int
    reproduced: int
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.valid == self.reproduced == self.traces


def replay_fidelity(
    candidates: Sequence[ActionCandidate], traces: Iterable[Trace]
) -> ReplayReport:
    """Check ``candidates`` against ``traces`` (see :class:`ReplayReport`)."""
    by_name = {c.name: c for c in candidates}
    fact_keys = {
        k
        for c in candidates
        for k in (*c.preconditions, *c.effects, *(k for o in c.outcomes for k in o))
    }
    actions = [a for c in candidates for a in c.determinized()]

    def facts(state: Mapping[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in state.items() if k in fact_keys and _hashable(v)}

    checked = valid = reproduced = 0
    problems: list[str] = []
    for i, trace in enumerate(traces):
        checked += 1
        state = facts(trace.initial)
        start = dict(state)
        ok = True
        for j, step in enumerate(trace.steps):
            if step.error is not None:
                continue  # failed runs are not evidence (see distill_actions)
            where = f"trace {i} step {j} ({step.node})"
            candidate = by_name.get(step.node)
            if candidate is None:
                problems.append(f"{where}: no candidate for this node")
                ok = False
                continue
            for key, value in candidate.preconditions.items():
                # A missing key is not None: the planner cannot match it.
                if key not in state or not strict_equal(state[key], value):
                    was = repr(state[key]) if key in state else "unset"
                    problems.append(
                        f"{where}: precondition {key} == {value!r} not met "
                        f"(was {was})"
                    )
                    ok = False
            wrote = facts(step.update)
            static = {k: wrote[k] for k in candidate.effects if k in wrote}
            outcome = {k: v for k, v in wrote.items() if k not in candidate.effects}
            # Without outcomes, any write beyond the effects is unexplained.
            if not _same(static, candidate.effects) or not any(
                _same(outcome, known) for known in candidate.outcomes or ({},)
            ):
                problems.append(f"{where}: wrote {wrote!r}, never observed")
                ok = False
            state.update(wrote)
        valid += ok

        # As for preconditions, a missing key is not None.
        goal = {
            k: v
            for k, v in facts(trace.final).items()
            if k not in start or not strict_equal(start[k], v)
        }
        if not goal:
            reproduced += 1
            continue
        found = plan(start, GoalSpec(goal), actions)
        # Failed runs changed nothing, so they are not part of the budget.
        ran = sum(1 for step in trace.steps if step.error is None)
        if found is not None and len(found.actions) <= ran:
            reproduced += 1
        else:
            problems.append(
                f"trace {i}: planner "
                + (
                    "found no plan"
                    if found is None
                    else f"needs {len(found.actions)} steps, recorded {ran}"
                )
                + f" for {goal!r}"
            )
    return ReplayReport(checked, valid, reproduced, problems)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_catalog(candidates: Sequence[ActionCandidate]) -> str:
    """Python source of the candidates as ``ACTIONS``, for review.

    Each action carries a comment with its evidence: how often its node
    was observed, the data keys it also writes, and whether it is one of
    several observed outcomes.  Wire ``execute=`` to the node's function
    and adjust what the evidence got wrong before using it.

    Raises:
        ValueError: A precondition or effect value has no source form (an
            ``Enum`` member is imported from its module; ``inf`` and
            tuples are written out).
    """
    imports: set[str] = set()
    lines = [
        '"""Candidate actions distilled from StateGraph traces.',
        "",
        "Proposed, not verified: review the preconditions (they are as",
        "strong as the traces that produced them), wire execute= to each",
        "node's function, and check with replay_fidelity on held-out traces.",
        '"""',
        "",
        "from langgoap import ActionSpec",
        "",
        "ACTIONS = [",
    ]
    for candidate in candidates:
        note = f"# {candidate.name}: observed {candidate.observations} times"
        if candidate.outcomes:
            note += f"; one action per observed outcome ({len(candidate.outcomes)})"
        lines.append(f"    {note}")
        if candidate.data_keys:
            lines.append(
                "    # also writes data, not planning facts: "
                + ", ".join(candidate.data_keys)
            )
        for action in candidate.determinized():
            # determinized() builds static effects only.
            effects = cast(Mapping[str, Any], action.effects)
            lines.append("    ActionSpec(")
            lines.append(f"        name={action.name!r},")
            lines.append(
                f"        preconditions={_mapping_source(action.preconditions, imports)},"
            )
            lines.append(f"        effects={_mapping_source(effects, imports)},")
            lines.append("    ),")
    lines.append("]")
    header = lines[: lines.index("from langgoap import ActionSpec")]
    body = lines[len(header) :]
    import_lines = [f"import {module}" for module in sorted(imports)]
    return "\n".join(header + import_lines + body) + "\n"


def _mapping_source(mapping: Mapping[str, Any], imports: set[str]) -> str:
    items = ", ".join(
        f"{key!r}: {_value_source(key, value, imports)}"
        for key, value in mapping.items()
    )
    return "{" + items + "}"


def _value_source(key: str, value: Any, imports: set[str]) -> str:
    """Python source that evaluates to ``value``; ``ValueError`` if none."""
    if isinstance(value, enum.Enum):
        cls = type(value)
        if "<locals>" not in cls.__qualname__ and cls.__module__ != "__main__":
            imports.add(cls.__module__)
            return f"{cls.__module__}.{cls.__qualname__}.{value.name}"
    elif isinstance(value, float) and not math.isfinite(value):
        return f"float({str(value)!r})"
    elif isinstance(value, tuple):
        inner = [_value_source(key, v, imports) for v in value]
        return "(" + ", ".join(inner) + ("," if len(inner) == 1 else "") + ")"
    elif isinstance(value, frozenset):
        inner = sorted(_value_source(key, v, imports) for v in value)
        return "frozenset({" + ", ".join(inner) + "})" if inner else "frozenset()"
    elif value is None or isinstance(value, (bool, int, float, str, bytes)):
        return repr(value)
    raise ValueError(
        f"render_catalog: the value of {key!r} ({value!r}) has no source form; "
        "write that action by hand"
    )


__all__ = [
    "ActionCandidate",
    "MAX_FACT_STRING",
    "MIN_DATA_OBSERVATIONS",
    "ReplayReport",
    "Trace",
    "TraceStep",
    "arecord_trace",
    "distill_actions",
    "record_trace",
    "render_catalog",
    "replay_fidelity",
]
