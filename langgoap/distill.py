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
   :func:`check_distilled` runs replay together with the other gates a
   catalog must pass before it is trusted (#254): ``validate_domain`` for
   modelling mistakes and, opt-in, ``fuzz_domain`` under injected faults.
4. :func:`render_catalog` writes the candidates as Python source for a
   human to review, with the lint findings in its header when given them.
   Nothing here changes the agent.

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

import ast
import base64
import dataclasses
import difflib
import enum
import hashlib
import itertools
import json
import logging
import math
import re
import textwrap
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from operator import attrgetter, itemgetter
from typing import TYPE_CHECKING, Any, Literal, TypeVar, cast

from langgraph.errors import GraphBubbleUp

from langgoap.actions import ActionSpec
from langgoap.calibration import _since
from langgoap.goals import GoalSpec
from langgoap.lint import LintFinding, LintSeverity, validate_domain
from langgoap.planner.astar import plan
from langgoap.predicates import strict_equal

if TYPE_CHECKING:
    from langgoap.fuzz import FuzzFailure, FuzzReport

_T = TypeVar("_T")

#: Strings longer than this are data, not planning facts.
MAX_FACT_STRING = 64

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceStep:
    """One node run: the state it received and the update it wrote.

    ``run_id`` is the recorded run behind the step, when the trace was
    read from telemetry (:func:`traces_from_langsmith`): provenance only,
    not compared.  ``args`` are the call's arguments, for a step that is a
    tool call (:func:`~langgoap.invent.label_traces`): what entity-keyed
    facts bind to (``distill_actions(families=...)``).
    """

    node: str
    before: Mapping[str, Any]
    update: Mapping[str, Any]
    error: str | None = None
    run_id: str | None = field(default=None, compare=False, repr=False)
    args: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Trace:
    """One run of a graph: its start state, node runs and final state.

    ``error`` is the exception that ended the run, if one did; the node
    run that raised it is the step whose ``error`` is set.  ``run_id`` is
    the recorded root run, when read from telemetry (not compared).
    """

    initial: Mapping[str, Any]
    steps: tuple[TraceStep, ...]
    final: Mapping[str, Any]
    error: str | None = None
    run_id: str | None = field(default=None, compare=False, repr=False)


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
# Importing recorded runs
# ---------------------------------------------------------------------------

#: A ``Send`` task: its input is the payload, not the graph state.
_PUSH_TRIGGER = "__pregel_push"
#: The prefix of a paused node run's error.
_INTERRUPT_ERRORS = ("GraphInterrupt", "NodeInterrupt")
#: The fields of a serialized ``langgraph.types.Command``.
_COMMAND_FIELDS = frozenset({"graph", "update", "resume", "goto"})


def traces_from_runs(
    runs: Iterable[Any], *, keys: Iterable[str] | None = None
) -> list[Trace]:
    """Rebuild :class:`Trace` s from recorded LangSmith-format runs.

    LangGraph's tracing writes one run per graph invocation and, under it,
    one run per node run, with ``langgraph_step`` and ``langgraph_node`` in
    its metadata, the state the node saw as its inputs and the update it
    wrote as its outputs.  *runs* are such ``Run`` objects (from
    ``langsmith.Client.list_runs``, or LangChain's
    ``RunCollectorCallbackHandler``), as a flat list or as trees with
    ``child_runs``; runs that are not part of a graph run are ignored.

    Each invocation is one trace, as :func:`record_trace` gives:

    * **The state before a step** is the state after the previous
      superstep: rebuilt from the invocation's input and the updates so
      far, overlaid with what the step's nodes recorded seeing (so values
      merged by reducers come out as the graph merged them).  Nodes of
      one superstep ran on the same state and share it; a ``Send`` task,
      whose input is its payload, gets it too.
    * **A subgraph** run as a node is one step; its inner nodes are not.
    * **An interrupted node run** wrote nothing and is skipped; the
      resumed invocation is a trace of its own.
    * **A failing node** carries its error, and so does the trace.
    * Each step and trace keeps its ``run_id`` for provenance.

    ``keys`` keeps only those state keys, everywhere: read only what
    planning needs from production state.

    The runs went through JSON: an enum or message comes back as its
    serialized form, so the fact/data split can differ from a
    :func:`record_trace` of the same run when the state holds such values.
    One more difference: a node's recorded input includes managed values
    (``remaining_steps``), which ``keys`` can leave out.

    A superstep of ``Send`` tasks only (a ReAct agent's parallel tool
    calls) shows no node the full state, so its ``before`` is rebuilt from
    the updates.  A list key that the recorded states show a reducer
    appending to (``messages``, ``Annotated[list, operator.add]``) is
    appended to there, as the graph did; any other key is overwritten.
    """
    allowed = None if keys is None else frozenset(keys)
    by_id: dict[str, Any] = {}
    for run in runs:
        for each in _walk(run):
            by_id.setdefault(str(each.id), each)
    children: dict[str, list[Any]] = {}
    for run in by_id.values():
        parent = getattr(run, "parent_run_id", None)
        if parent is not None:
            children.setdefault(str(parent), []).append(run)
    traces = []
    for run in sorted(by_id.values(), key=_run_order):
        nodes = [c for c in children.get(str(run.id), ()) if _is_node_run(c)]
        if nodes:
            traces.append(_trace_of(run, nodes, allowed))
    return traces


def traces_from_langsmith(
    client: Any,
    project_name: str,
    *,
    since: datetime | str | None = None,
    filter: str | None = None,
    limit: int | None = None,
    keys: Iterable[str] | None = None,
) -> list[Trace]:
    """The traces of a graph's invocations recorded in a LangSmith project.

    Lists the project's root runs (``since``, ``filter`` and ``limit`` go
    to ``list_runs``: ``filter`` is a LangSmith filter expression, such as
    ``'eq(status, "success")'``), reads each one's runs, and rebuilds the
    traces with :func:`traces_from_runs`, oldest first.

    Args:
        client: A ``langsmith.Client``.
        project_name: The project the agent's runs were sent to.
        since: Only invocations started at or after this time (with a time
            zone).
        filter: A LangSmith filter expression for the root runs.
        limit: At most this many invocations.
        keys: Keep only these state keys (see :func:`traces_from_runs`).
    """
    moment = _since(since)
    roots = list(
        client.list_runs(
            project_name=project_name,
            is_root=True,
            start_time=moment,
            filter=filter,
            limit=limit,
        )
    )
    runs: list[Any] = []
    for root in sorted(roots, key=_run_order):
        runs.extend(
            client.list_runs(
                project_name=project_name, trace_id=getattr(root, "trace_id", root.id)
            )
        )
    return traces_from_runs(runs, keys=keys)


def traces_from_otel(
    spans: Iterable[Any] | Mapping[str, Any], *, keys: Iterable[str] | None = None
) -> list[Trace]:
    """Rebuild :class:`Trace` s from OpenTelemetry spans of graph runs.

    *spans* are OpenTelemetry SDK spans (``ReadableSpan``, as an exporter
    receives them), an OTLP JSON export (a mapping with ``resourceSpans``,
    as a collector's file exporter writes it), or OTLP JSON span objects.
    Span and trace ids may be hex (the OTLP/JSON encoding) or base64
    (protobuf's JSON mapping).

    Two conventions for LangGraph runs are read:

    * LangSmith's OTel export: inputs and outputs as JSON in
      ``gen_ai.prompt`` / ``gen_ai.completion``, metadata as
      ``langsmith.metadata.<key>``;
    * OpenInference (``openinference-instrumentation-langchain``, as Arize
      Phoenix receives it): ``input.value`` / ``output.value`` and a JSON
      ``metadata`` attribute.  OpenInference writes a one-key dict as its
      bare value, so such an update's key is recovered from the state the
      next nodes recorded seeing (the key that changed to that value); a
      value that changed nothing stays unknown, with a warning.

    The spans become runs and go through :func:`traces_from_runs`, so the
    traces are what :func:`record_trace` would have recorded; each step's
    ``run_id`` is its span id (hex).

    .. note:: LangSmith's OTel mode could leave a span out of the export
       before langsmith 0.16.12 (#284): when a run's start and end were
       drained in different batches, the end could be handled first and the
       span was never ended.  LangSmith 0.16.12 fixes the queue ordering.
       That release requires Python 3.11+, so Python 3.10 users remain on an
       older release; the integration test applies the ordering workaround
       there.  OpenInference's instrumentation does not have this problem.
    """
    return traces_from_runs([_SpanRun.of(s) for s in _otel_spans(spans)], keys=keys)


#: Attributes holding a span's inputs and outputs, by convention.
_INPUT_ATTRIBUTES = ("gen_ai.prompt", "input.value")
_OUTPUT_ATTRIBUTES = ("gen_ai.completion", "output.value")
_LANGSMITH_METADATA = "langsmith.metadata."
#: An error written as ``Name('message')`` (LangSmith's form).
_REPR_ERROR = re.compile(r"[A-Za-z_]\w*\(")


@dataclass(frozen=True)
class _SpanRun:
    """A span read as the run fields :func:`traces_from_runs` uses."""

    id: str
    trace_id: str
    parent_run_id: str | None
    name: str
    start_time: int
    inputs: Any
    outputs: Any
    error: str | None
    extra: Mapping[str, Any]

    @property
    def dotted_order(self) -> str:
        return f"{self.start_time:024d}"

    @classmethod
    def of(cls, span: Mapping[str, Any]) -> _SpanRun:
        attributes = span["attributes"]
        metadata: dict[str, Any] = {}
        raw = attributes.get("metadata")
        if isinstance(raw, str):
            decoded = _json_or_none(raw)
            if isinstance(decoded, Mapping):
                metadata.update(decoded)
        for key, value in attributes.items():
            if key.startswith(_LANGSMITH_METADATA):
                decoded = _json_or_none(value) if isinstance(value, str) else None
                metadata[key[len(_LANGSMITH_METADATA) :]] = (
                    decoded if isinstance(decoded, list) else value
                )
        return cls(
            id=span["span_id"],
            trace_id=span["trace_id"],
            parent_run_id=span["parent_id"],
            name=span["name"],
            start_time=span["start"],
            inputs=_io_value(attributes, _INPUT_ATTRIBUTES),
            outputs=_io_value(attributes, _OUTPUT_ATTRIBUTES),
            error=span["error"],
            extra={"metadata": metadata},
        )


def _json_or_none(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        return None


def _io_value(attributes: Mapping[str, Any], names: Sequence[str]) -> Any:
    """A JSON mapping, else the bare value (see :class:`_BareValue`)."""
    for name in names:
        text = attributes.get(name)
        if text is None:
            continue
        decoded = _json_or_none(str(text))
        if isinstance(decoded, Mapping):
            return dict(decoded)
        return _BareValue(str(text))
    return None


def _otel_spans(spans: Iterable[Any] | Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize SDK spans, OTLP JSON and JSON span records to plain records."""
    if isinstance(spans, Mapping):
        spans = [
            span
            for resource in spans.get("resourceSpans", ())
            for scope in resource.get("scopeSpans", ())
            for span in scope.get("spans", ())
        ]
    return [
        (
            (_otlp_span(s) if "spanId" in s else _json_span(s))
            if isinstance(s, Mapping)
            else _sdk_span(s)
        )
        for s in spans
    ]


def _json_span(span: Mapping[str, Any]) -> dict[str, Any]:
    """A span record as JSON: ids at the top level (as span datasets keep
    them) or under ``context`` (``ReadableSpan.to_json()``)."""
    context = span.get("context") or {}
    status = span.get("status") or {}
    failed = status.get("code") in (2, "2", "STATUS_CODE_ERROR") or (
        status.get("status_code") == "ERROR"
    )
    message = status.get("message") or status.get("description")
    start = span.get("start_time") or span.get("start") or 0
    if isinstance(start, str):
        start = int(datetime.fromisoformat(start).timestamp() * 1_000_000_000)

    def ident(name: str) -> str:
        value = str(span.get(name) or context.get(name) or "")
        return value[2:] if value.startswith("0x") else value

    return {
        "span_id": ident("span_id"),
        "trace_id": ident("trace_id"),
        "parent_id": span.get("parent_id") or None,
        "name": span.get("name", ""),
        "start": int(start),
        "attributes": dict(span.get("attributes") or {}),
        "error": (message or "error") if failed else None,
    }


def _sdk_span(span: Any) -> dict[str, Any]:
    failed = getattr(span.status, "status_code", None) is not None and (
        span.status.status_code.name == "ERROR"
    )
    error = _span_error(
        [(e.name, dict(e.attributes or {})) for e in span.events],
        span.status.description,
        failed,
    )
    parent = span.parent
    return {
        "span_id": format(span.context.span_id, "016x"),
        "trace_id": format(span.context.trace_id, "032x"),
        "parent_id": None if parent is None else format(parent.span_id, "016x"),
        "name": span.name,
        "start": int(span.start_time or 0),
        "attributes": dict(span.attributes or {}),
        "error": error,
    }


def _otlp_span(span: Mapping[str, Any]) -> dict[str, Any]:
    status = span.get("status") or {}
    events = [
        (e.get("name"), _otlp_attributes(e.get("attributes") or ()))
        for e in span.get("events") or ()
    ]
    error = _span_error(
        events,
        status.get("message"),
        status.get("code") in (2, "2", "STATUS_CODE_ERROR"),
    )
    parent = span.get("parentSpanId") or None
    return {
        "span_id": _otlp_id(span["spanId"], 8),
        "trace_id": _otlp_id(span["traceId"], 16),
        "parent_id": None if parent is None else _otlp_id(parent, 8),
        "name": span["name"],
        "start": int(span.get("startTimeUnixNano") or 0),
        "attributes": _otlp_attributes(span.get("attributes") or ()),
        "error": error,
    }


def _otlp_id(value: str, size: int) -> str:
    """A span or trace id as hex, from hex or base64."""
    if len(value) == 2 * size and all(c in "0123456789abcdefABCDEF" for c in value):
        return value.lower()
    return base64.b64decode(value).hex()


def _otlp_attributes(items: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    return {item["key"]: _otlp_value(item.get("value") or {}) for item in items}


def _otlp_value(value: Mapping[str, Any]) -> Any:
    if "stringValue" in value:
        return value["stringValue"]
    if "intValue" in value:
        return int(value["intValue"])
    if "doubleValue" in value:
        return float(value["doubleValue"])
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "arrayValue" in value:
        return [_otlp_value(v) for v in value["arrayValue"].get("values", ())]
    return None


def _span_error(
    events: Sequence[tuple[Any, Mapping[str, Any]]],
    description: str | None,
    failed: bool,
) -> str | None:
    """The error text of a span, from its exception event if any.

    LangSmith's export puts the run's ``Name('message')`` error in the
    event's message under the type ``Exception``; OpenInference records the
    exception's own (qualified) type and message.  A span that did not
    fail has no error, except a paused node: OpenInference marks it OK but
    records the ``GraphInterrupt``, which is how it is told apart.
    """
    for name, attributes in events:
        if name != "exception":
            continue
        kind = str(attributes.get("exception.type") or "").rpartition(".")[2]
        message = str(attributes.get("exception.message") or "")
        if not failed and kind not in _INTERRUPT_ERRORS:
            continue
        if _REPR_ERROR.match(message) or not kind or kind == "Exception":
            return message or kind
        return f"{kind}: {message}"
    return (description or "error") if failed else None


def _walk(run: Any) -> Iterable[Any]:
    yield run
    for child in getattr(run, "child_runs", None) or ():
        yield from _walk(child)


def _run_order(run: Any) -> tuple[str, str]:
    return (str(getattr(run, "dotted_order", None) or ""), str(run.start_time))


def _metadata(run: Any) -> Mapping[str, Any]:
    extra = getattr(run, "extra", None) or {}
    metadata = extra.get("metadata") if isinstance(extra, Mapping) else None
    return metadata if isinstance(metadata, Mapping) else {}


def _is_node_run(run: Any) -> bool:
    """A node run of the graph its parent invoked.

    Runs inside a node (its branch functions, model calls, a subgraph)
    inherit the node's metadata; the node run itself is named after the
    node and owns its checkpoint namespace.  A subgraph's nodes have a
    nested namespace (``parent:id|child:id``).  LangGraph's ``__start__``
    run writes the input: it is not a step.
    """
    meta = _metadata(run)
    node = meta.get("langgraph_node")
    namespace = str(meta.get("langgraph_checkpoint_ns", ""))
    return (
        node is not None
        and "langgraph_step" in meta
        and run.name == node
        and not str(node).startswith("__")
        and "|" not in namespace
        and namespace.startswith(f"{node}:")
    )


def _first_line(error: str) -> str:
    """The error without its traceback (LangSmith appends it)."""
    head = error.partition("Traceback (most recent call last)")[0].strip()
    return head.splitlines()[0] if head else error.strip()


def _error_parts(error: str) -> tuple[str, str]:
    """``("RuntimeError", "kaput")`` from LangSmith's ``RuntimeError('kaput')``
    or from ``RuntimeError: kaput``."""
    line = _first_line(error)
    name, paren, rest = line.partition("(")
    if paren and name.isidentifier() and rest.endswith(")"):
        args = rest[:-1]
        try:
            value = ast.literal_eval(args) if args else ""
        except (ValueError, SyntaxError):
            return name, args
        return name, str(value[0] if isinstance(value, tuple) and value else value)
    name, colon, rest = line.partition(": ")
    if colon and name.isidentifier():
        return name, rest
    return "", line


def _kept(state: Any, allowed: frozenset[str] | None) -> dict[str, Any]:
    if not isinstance(state, Mapping):
        return {}
    if allowed is None:
        return dict(state)
    return {k: v for k, v in state.items() if k in allowed}


def _is_state_input(inputs: Any) -> bool:
    """Whether a root run's inputs are a state (not a resume ``Command``)."""
    if not isinstance(inputs, Mapping):
        return False
    if set(inputs) == _COMMAND_FIELDS:
        return False  # OpenInference records the Command's fields themselves
    if set(inputs) == {"input"}:
        # A resume: the Command itself, or its serialized form.
        value = inputs["input"]
        if type(value).__name__ == "Command" or str(value).startswith("Command("):
            return False
        if isinstance(value, Mapping) and value and set(value) <= _COMMAND_FIELDS:
            return False
    return True


@dataclass(frozen=True)
class _BareValue:
    """An update recorded as its value alone (OpenInference writes a one-key
    dict that way): the key has to be recovered from a later state."""

    text: str


def _resolve_bare(
    steps: list[TraceStep],
    pending: list[tuple[int, str]],
    before: Mapping[str, Any],
    after: Mapping[str, Any],
    allowed: frozenset[str] | None,
) -> None:
    """Give each pending bare update the one key that changed to its value.

    *before* is the state the pending steps saw, *after* the next recorded
    state.  A key written by a sibling's full update is not a candidate.
    A value that changed no key, or that matches several, stays unknown
    (an empty update), with a warning; keys left out by ``keys=`` are not
    warned about.
    """
    if not pending:
        return
    explained = {
        key
        for step in steps
        if step.before is before  # the pending steps' superstep
        for key in step.update
    }
    changed = {
        key: value
        for key, value in after.items()
        if key not in explained
        and (key not in before or not strict_equal(before[key], value))
    }
    for index, text in pending:
        keys = [k for k, v in changed.items() if text in _spellings(v)]
        step = steps[index]
        if len(keys) == 1:
            key = keys[0]
            steps[index] = dataclasses.replace(step, update={key: changed[key]})
        elif allowed is None:
            logger.warning(
                "node %r recorded its update as the bare value %r and %s: "
                "its update is left empty",
                step.node,
                text,
                (
                    "no later state shows which key it wrote"
                    if not keys
                    else f"several keys changed to it ({', '.join(sorted(keys))})"
                ),
            )


def _spellings(value: Any) -> set[str]:
    """How a value can read when written bare: ``str`` and JSON."""
    spellings = {str(value)}
    try:
        spellings.add(json.dumps(value))
    except (TypeError, ValueError):
        pass
    return spellings


def _accumulating(
    supersteps: Mapping[int, list[Any]],
    seen: Callable[[Any], dict[str, Any] | None],
    final: Any,
    allowed: frozenset[str] | None,
) -> set[str]:
    """The list keys a reducer appends to, as the recorded states show.

    A key accumulates when a recorded value, followed by every update
    written to it since, is the next recorded value (in any order within a
    superstep, whose tasks have none).  Nothing else in a run tree tells a
    reducer key from an overwritten one.
    """
    last: dict[str, list[Any]] = {}
    since: dict[str, list[Any]] = {}
    found: set[str] = set()

    def observe(view: Mapping[str, Any]) -> None:
        for key, value in view.items():
            if not isinstance(value, list):
                last.pop(key, None)
                continue
            added = since.get(key)
            if key in last and added:
                prefix, rest = value[: len(last[key])], value[len(last[key]) :]
                if _same_list(prefix, last[key]) and _same_bag(rest, added):
                    found.add(key)
            last[key], since[key] = value, []

    for number in sorted(supersteps):
        views = [v for v in map(seen, supersteps[number]) if v is not None]
        for view in views:
            observe(view)
        for node in supersteps[number]:
            if getattr(node, "error", None):
                continue
            for key, value in _kept(node.outputs, allowed).items():
                if key in since and isinstance(value, list):
                    since[key] = since[key] + value
                else:
                    last.pop(key, None)
    if isinstance(final, Mapping):
        observe(_kept(final, allowed))
    return found


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr)


def _same_list(a: Sequence[Any], b: Sequence[Any]) -> bool:
    return len(a) == len(b) and all(map(_same_value_json, a, b))


def _same_bag(a: Sequence[Any], b: Sequence[Any]) -> bool:
    return sorted(map(_canonical, a)) == sorted(map(_canonical, b))


def _same_value_json(a: Any, b: Any) -> bool:
    return _canonical(a) == _canonical(b)


def _trace_of(root: Any, nodes: list[Any], allowed: frozenset[str] | None) -> Trace:
    supersteps: dict[int, list[Any]] = {}
    for node in nodes:
        supersteps.setdefault(int(_metadata(node)["langgraph_step"]), []).append(node)

    def pushed(node: Any) -> bool:
        triggers = _metadata(node).get("langgraph_triggers") or ()
        return any(_PUSH_TRIGGER in str(t) for t in triggers)

    root_outputs = getattr(root, "outputs", None)

    def later_state(number: int) -> Mapping[str, Any] | None:
        """The first full state recorded after superstep *number*."""
        for later in sorted(n for n in supersteps if n > number):
            for node in supersteps[later]:
                if not pushed(node) and isinstance(node.inputs, Mapping):
                    return cast(Mapping[str, Any], node.inputs)
        return root_outputs if isinstance(root_outputs, Mapping) else None

    def seen(node: Any) -> dict[str, Any] | None:
        """The state a node recorded seeing, unless it is a Send payload.

        A state recorded as a bare value (OpenInference writes a one-key
        state that way) is the one key a later state holds that value in.
        """
        if pushed(node):
            return None
        if isinstance(node.inputs, _BareValue):
            later = later_state(int(_metadata(node)["langgraph_step"])) or {}
            keys = [k for k, v in later.items() if node.inputs.text in _spellings(v)]
            return _kept({keys[0]: later[keys[0]]}, allowed) if len(keys) == 1 else None
        return _kept(node.inputs, allowed) if isinstance(node.inputs, Mapping) else None

    inputs = getattr(root, "inputs", None)
    accumulating = _accumulating(supersteps, seen, root_outputs, allowed)
    state = _kept(inputs, allowed) if _is_state_input(inputs) else {}
    first = sorted(supersteps[min(supersteps)], key=_run_order)
    for node in first:
        view = seen(node)
        if view is not None:
            state = {**state, **view} if _is_state_input(inputs) else view
            break
    initial = dict(state)

    steps: list[TraceStep] = []
    # Steps whose update was recorded as a bare value, waiting for the next
    # recorded state to show which key it wrote.
    bare: list[tuple[int, str]] = []
    bare_before: dict[str, Any] = {}
    failed = False
    for number in sorted(supersteps):
        before = dict(state)
        for node in supersteps[number]:
            view = seen(node)
            if view is not None:
                before.update(view)
        _resolve_bare(steps, bare, bare_before, before, allowed)
        bare, bare_before = [], before
        updates: list[Mapping[str, Any]] = []
        for node in sorted(supersteps[number], key=_run_order):
            error = getattr(node, "error", None)
            if error and _first_line(error).startswith(_INTERRUPT_ERRORS):
                continue
            update = _kept(node.outputs, allowed)
            if isinstance(node.outputs, _BareValue):
                bare.append((len(steps), node.outputs.text))
            message = None if not error else _error_parts(error)[1]
            if message is not None:
                failed = True
                update = {}
            steps.append(TraceStep(node.name, before, update, message, str(node.id)))
            updates.append(update)
        state = before
        if not failed:
            state = dict(before)
            for update in updates:
                for key, value in update.items():
                    if key in accumulating and isinstance(state.get(key), list):
                        # A superstep of Send tasks only records no full
                        # state, so the next one may rest on this (#283).
                        state[key] = state[key] + list(value)
                    else:
                        state[key] = value

    root_error = getattr(root, "error", None)
    outputs = getattr(root, "outputs", None)
    final = dict(state)
    if not root_error and isinstance(outputs, Mapping) and outputs:
        final = _kept(outputs, allowed)
    _resolve_bare(steps, bare, bare_before, final, allowed)
    error = None
    if root_error:
        name, message = _error_parts(root_error)
        error = f"{name}: {message}" if name else message
    return Trace(initial, tuple(steps), final, error, str(root.id))


# ---------------------------------------------------------------------------
# Induction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionCandidate:
    """A proposed action for one graph node, or one tool of an agent.

    Attributes:
        name: The node's name.
        preconditions: Facts that held every time the node ran.
        effects: Facts it always wrote with the same value.
        outcomes: For facts it wrote with different values (or only
            sometimes), each distinct combination observed.
        data_keys: Keys it wrote that are data, not planning facts.
        observations: How many runs the candidate is induced from.
        tool: For a tool of a message-based agent
            (:func:`distill_tool_actions`), the evidence about it.
        dropped: Facts that held every time the node ran but are not
            preconditions: ``requires=`` did not name them and no refused
            run calls for them (see :func:`distill_actions`).
        contradicted: Facts ``requires=`` named that a successful run had
            at another value.  Under ``trust="policy"`` they stay
            preconditions (those runs broke the policy); under
            ``trust="runs"`` they are dropped.
        unexplained: Refused runs no fact explains (every precondition
            held): a fact the vocabulary is missing.
        from_arguments: Facts the call sets to its own arguments: fact ->
            the argument (``"reason"``), or the arguments a JSON object is
            built from, by name (``("address1", "city", "zip")``).  Their
            value comes from the goal (:meth:`determinized`,
            :func:`ground_catalog`), so they are in neither ``effects`` nor
            ``outcomes``.
    """

    name: str
    preconditions: dict[str, Any]
    effects: dict[str, Any]
    outcomes: tuple[dict[str, Any], ...] = ()
    data_keys: tuple[str, ...] = ()
    observations: int = 0
    tool: ToolEvidence | None = None
    dropped: dict[str, Any] = field(default_factory=dict)
    contradicted: dict[str, Any] = field(default_factory=dict)
    unexplained: tuple[str, ...] = ()
    from_arguments: dict[str, str | tuple[str, ...]] = field(default_factory=dict)

    def determinized(self, values: Mapping[str, Any] | None = None) -> list[ActionSpec]:
        """One ``ActionSpec`` per observed outcome (just one without outcomes).

        ``values`` gives the facts in :attr:`from_arguments` their values
        (a goal's conditions, say); a copied fact without one is no effect,
        since the planner cannot know what it will be set to.
        """
        effects = {
            **self.effects,
            **{k: values[k] for k in self.from_arguments if values and k in values},
        }
        if not self.outcomes:
            return [ActionSpec(self.name, self.preconditions, effects)]
        return [
            ActionSpec(
                _outcome_name(self.name, outcome),
                self.preconditions,
                {**effects, **outcome},
            )
            for outcome in self.outcomes
        ]


def ground_catalog(
    candidates: Sequence[ActionCandidate],
    families: Mapping[str, str],
    entities: Mapping[str, Iterable[Any]],
    *,
    goal: Mapping[str, Any] | None = None,
) -> list[ActionSpec]:
    """Ground a lifted catalog for the entities currently in scope.

    ``families`` maps entity-keyed fact names to action argument names, as in
    :func:`distill_actions`. ``entities`` maps those argument names to the
    known entity ids (for example ``{"order_id": ["#1", "#2"]}``). Only
    arguments used by a candidate's lifted facts are expanded, so unrelated
    entities do not duplicate global actions. Each output action has a
    unique, entity-qualified name. Call this again when the known entity set
    changes; bindings absent from ``entities`` cannot enter the plan.

    ``goal`` (grounded facts) gives the facts in
    :attr:`ActionCandidate.from_arguments` their values.  Each action's
    ``metadata["arguments"]`` holds the call it stands for: the entity
    arguments, and the copied arguments the goal fixes (an object of
    arguments unpacked by name).  ``metadata["sets_from_arguments"]`` maps
    each grounded copied fact to its argument (or list of arguments), which
    :func:`~langgoap.interpreter.build_action_catalog` shows the goal
    interpreter.
    """
    families = dict(families)
    values: dict[str, tuple[Any, ...]] = {}
    for argument in set(families.values()):
        if argument not in entities:
            raise ValueError(f"entities is missing argument {argument!r}")
        values[argument] = tuple(entities[argument])
        for entity in values[argument]:
            try:
                hash(entity)
            except TypeError as exc:
                raise TypeError(f"entity id for {argument!r} must be hashable") from exc

    grounded: list[ActionSpec] = []
    for candidate in candidates:
        fact_keys = (
            *candidate.preconditions,
            *candidate.effects,
            *(key for outcome in candidate.outcomes for key in outcome),
            *candidate.from_arguments,
        )
        arguments = sorted(
            {
                argument
                for family, argument in families.items()
                if _entity_key(family, argument) in fact_keys
            }
        )
        bindings = (
            (
                dict(zip(arguments, binding))
                for binding in itertools.product(*(values[arg] for arg in arguments))
            )
            if arguments
            else [dict()]
        )
        for binding in bindings:
            suffix = ",".join(f"{arg}={binding[arg]!r}" for arg in arguments)
            bound = replace(
                candidate,
                name=f"{candidate.name}[{suffix}]" if suffix else candidate.name,
                preconditions=_ground(candidate.preconditions, binding, families),
                effects=_ground(candidate.effects, binding, families),
                outcomes=tuple(
                    _ground(outcome, binding, families)
                    for outcome in candidate.outcomes
                ),
                from_arguments=_ground(candidate.from_arguments, binding, families),
            )
            call = {**binding, **_copied_arguments(bound.from_arguments, goal or {})}
            metadata: dict[str, Any] = {"arguments": call}
            if bound.from_arguments:
                metadata["sets_from_arguments"] = {
                    key: source if isinstance(source, str) else list(source)
                    for key, source in bound.from_arguments.items()
                }
            grounded.extend(
                replace(action, metadata={**(action.metadata or {}), **metadata})
                for action in bound.determinized(goal)
            )
    return grounded


def _copied_arguments(
    copies: Mapping[str, str | tuple[str, ...]], values: Mapping[str, Any]
) -> dict[str, Any]:
    """The call arguments that set the copied facts to ``values``."""
    call: dict[str, Any] = {}
    for key, source in copies.items():
        if key not in values:
            continue
        if isinstance(source, str):
            call[source] = values[key]
            continue
        built = json.loads(values[key])
        if not isinstance(built, dict) or set(built) != set(source):
            raise ValueError(
                f"{key} must be a JSON object with exactly the fields {sorted(source)}"
            )
        call.update(built)
    return call


def _copy_of(value: Any, argument: Any) -> bool:
    """Whether a written ``value`` is ``argument``, as written (a list or
    dict as its canonical JSON, as :func:`observed_records` writes it)."""
    if isinstance(argument, (list, dict)):
        return isinstance(value, str) and value == json.dumps(
            argument, sort_keys=True, default=str
        )
    return _hashable(argument) and strict_equal(value, argument)


def _object_of(value: Any, args: Mapping[str, Any]) -> tuple[str, ...] | None:
    """The arguments a JSON object ``value`` is built from, by name."""
    if not isinstance(value, str):
        return None
    try:
        built = json.loads(value)
    except ValueError:
        return None
    if (
        not isinstance(built, dict)
        or not built
        or not all(k in args and _copy_of(v, args[k]) for k, v in built.items())
    ):
        return None
    return tuple(sorted(built))


def _copies(
    steps: Sequence[TraceStep], keys: Collection[str]
) -> dict[str, str | tuple[str, ...]]:
    """Facts every successful run set to the same argument (or object of
    arguments).  At least one write must be specific (:func:`_specific`),
    so a ``1`` that an argument happens to equal is not a copy."""
    copies: dict[str, str | tuple[str, ...]] = {}
    for key in sorted({k for s in steps for k in s.update if k in keys}):
        writes = [(s.update[key], s.args) for s in steps if key in s.update]
        if not any(_specific(v) or _object_of(v, a) for v, a in writes):
            continue
        shared = set.intersection(
            *({name for name, arg in a.items() if _copy_of(v, arg)} for v, a in writes)
        )
        if shared:
            copies[key] = min(shared)
            continue
        objects = {_object_of(v, a) for v, a in writes}
        if len(objects) == 1 and None not in objects:
            (copies[key],) = cast(set[tuple[str, ...]], objects)
    return copies


def _outcome_name(name: str, outcome: Mapping[str, Any]) -> str:
    # repr: an outcome x=1 and an outcome x="1" must get different names.
    inner = ",".join(f"{k}={v!r}" for k, v in sorted(outcome.items())) or "no-change"
    return f"{name}[{inner}]"


def _hashable_value(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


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


#: The error kind of a failed run that is evidence about preconditions.
#: A transient failure says nothing about the state, a validation error
#: is about the arguments' shape, and not-found about the arguments.
_REFUSED = "refused"


def _family(key: str, families: Mapping[str, str]) -> str | None:
    """The family an entity key like ``order_status[#W1]`` belongs to."""
    if key.endswith("]"):
        name = key.split("[", 1)[0]
        if name in families:
            return name
    return None


def _entity_key(family: str, entity: Any) -> str:
    return f"{family}[{entity}]"


def _bind(
    state: Mapping[str, Any], args: Mapping[str, Any], families: Mapping[str, str]
) -> dict[str, Any]:
    """``state`` as the call with ``args`` sees it: each family's value for
    the entity the call names, under the lifted key; other entities gone."""
    bound = {k: v for k, v in state.items() if _family(k, families) is None}
    for family, argument in families.items():
        if argument in args:
            key = _entity_key(family, args[argument])
            if key in state:
                bound[_entity_key(family, argument)] = state[key]
    return bound


def _bind_trace(trace: Trace, families: Mapping[str, str]) -> Trace:
    steps = tuple(
        replace(
            step,
            before=_bind(step.before, step.args, families),
            update=_bind(step.update, step.args, families),
        )
        for step in trace.steps
    )
    return replace(
        trace,
        initial=_bind(trace.initial, {}, families),
        steps=steps,
        final=_bind(trace.final, {}, families),
    )


def _bound_keys(
    state: Mapping[str, Any], args: Mapping[str, Any], families: Mapping[str, str]
) -> dict[str, Any]:
    """The part of a grounded ``state`` a call with ``args`` binds:
    globals, and each family's key for the entity the call names."""
    named = {_entity_key(f, args[a]) for f, a in families.items() if a in args}
    return {
        k: v for k, v in state.items() if _family(k, families) is None or k in named
    }


def _ground(
    lifted: Mapping[str, Any], args: Mapping[str, Any], families: Mapping[str, str]
) -> dict[str, Any]:
    """Lifted keys made concrete for a call: ``order_status[order_id]`` is
    ``order_status[#W1]`` when the call passes ``order_id="#W1"``; left as
    it is when the call does not pass it (then nothing can match it)."""
    grounded = {}
    for key, value in lifted.items():
        family = _family(key, families)
        if family is not None:
            argument = families[family]
            if key == _entity_key(family, argument) and argument in args:
                key = _entity_key(family, args[argument])
        grounded[key] = value
    return grounded


def distill_actions(
    traces: Iterable[Trace],
    *,
    facts: Iterable[str] | None = None,
    requires: Mapping[str, Mapping[str, Any]] | None = None,
    trust: Literal["policy", "runs"] = "policy",
    families: Mapping[str, str] | None = None,
) -> list[ActionCandidate]:
    """Induce one :class:`ActionCandidate` per node from ``traces``.

    ``facts`` overrides which keys are planning facts (default: the keys
    some node writes that are not data, see the module docstring).  Failed
    node runs are no evidence for effects.  Candidates come back in order
    of first appearance.

    **Preconditions.**  By default a node's preconditions are every fact
    that held, with the same value, every time it ran (SAM's sound model:
    Stern and Juba, IJCAI 2017).  No recorded run breaks them, but they are
    rarely minimal: a lookup that only ever ran before login comes out
    requiring ``logged_in == False``, and more traces of the same kind
    never remove that.

    ``requires`` is a prior: what nodes need, by name, as a policy states
    it (written by hand, or proposed by a model reading the policy).  For
    a node it names, the preconditions are chosen inside the version space
    the runs allow (Aineto and Scala, KR 2024; OLAM, IJCAI 2021):

    * a required fact is kept.  If a successful run had it at another
      value it is also in :attr:`ActionCandidate.contradicted`, and
      ``trust`` decides.  ``"policy"`` (the default) keeps it: an agent
      can break a policy its tools do not enforce and still succeed, and
      :func:`replay_fidelity` then reports those runs.  ``"runs"`` drops
      it, for an environment that refuses whatever its preconditions
      forbid, where a success proves the fact is not needed (the version
      space proper);
    * each **refused** run (its error reads as a refusal, ``Error: cannot
      ...``) must stay explained: at least one precondition must have been
      false then.  The candidates are the sound preconditions it broke; one
      alone is kept as certain, otherwise the first by name joins unless a
      kept one already explains it.  A refused run that broke none is in
      :attr:`ActionCandidate.unexplained`: the facts cannot say why it was
      refused;
    * the other sound preconditions are in :attr:`ActionCandidate.dropped`;
    * a node that never ran still gets a candidate (``observations=0``,
      preconditions ``requires[node]``), unverified, so the policy's
      tools are all in the catalog.

    Without ``requires``, or for a node it does not name, preconditions
    are the sound ones.

    **Entity-keyed facts.**  ``families`` maps a fact family to the
    argument that names its entity: ``{"order_status": "order_id"}`` for
    states holding ``order_status[#W1]``, ``order_status[#W2]``, ....  Each
    step is read through its call's arguments (:attr:`TraceStep.args`),
    as lifted SAM binds facts to action parameters (Juba, Le and Stern,
    KR 2021): ``order_status[order_id]`` is the status of the order the
    call names.  Facts about other entities do not bind, and neither does
    a family when the call does not pass its argument.  Preconditions,
    effects, ``facts`` (by family name) and ``requires`` use the lifted
    keys; check the catalog with ``replay_fidelity(families=...)``.
    """
    if families:
        traces = [_bind_trace(t, families) for t in traces]
        if facts is not None:
            facts = [f"{f}[{families[f]}]" if f in families else f for f in facts]
    runs: dict[str, list[TraceStep]] = {}
    failures: dict[str, list[TraceStep]] = {}
    for trace in traces:
        for step in trace.steps:
            (runs if step.error is None else failures).setdefault(step.node, []).append(
                step
            )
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
        copies = _copies(steps, fact_keys | data)
        written = [
            {k: v for k, v in s.update.items() if k in fact_keys and k not in copies}
            for s in steps
        ]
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
        own_data = sorted(
            {k for s in steps for k in s.update} & (data - fact_keys) - set(copies)
        )
        sound = pre or {}
        selected = _Selection(sound)
        if requires is not None and name in requires:
            selected = _select(
                sound, requires[name], failures.get(name, ()), trust == "runs"
            )
        candidates.append(
            ActionCandidate(
                name=name,
                preconditions=selected.preconditions,
                effects=effects,
                outcomes=tuple(outcomes),
                data_keys=tuple(own_data),
                observations=len(steps),
                dropped=selected.dropped,
                contradicted=selected.contradicted,
                unexplained=selected.unexplained,
                from_arguments=copies,
            )
        )
    for name, needs in (requires or {}).items():
        if name not in runs:
            # Unverified: the prior is all there is (failures alone cannot
            # say which value of a fact the node needs).
            candidates.append(ActionCandidate(name, dict(needs), {}))
    return candidates


@dataclass(frozen=True)
class _Selection:
    preconditions: dict[str, Any]
    dropped: dict[str, Any] = field(default_factory=dict)
    contradicted: dict[str, Any] = field(default_factory=dict)
    unexplained: tuple[str, ...] = ()


def _select(
    sound: Mapping[str, Any],
    prior: Mapping[str, Any],
    failures: Iterable[TraceStep],
    drop_contradicted: bool,
) -> _Selection:
    """The prior, plus what refusals force; within the sound model (Aineto
    and Scala's version space) only when ``drop_contradicted``."""
    held = {k: v for k, v in prior.items() if k in sound and strict_equal(sound[k], v)}
    contradicted = {k: v for k, v in prior.items() if k not in held}
    kept = held if drop_contradicted else dict(prior)
    clauses: list[list[str]] = []
    unexplained: list[str] = []
    for step in failures:
        if _error_kind(str(step.error)) != _REFUSED:
            continue
        broke = sorted(
            k
            for k, v in sound.items()
            if k in step.before and not strict_equal(step.before[k], v)
        )
        if broke:
            clauses.append(broke)
        else:
            unexplained.append(str(step.error))
    # Certain first: a refusal only one fact explains.
    for clause in sorted(clauses, key=len):
        if not any(k in kept for k in clause):
            kept[clause[0]] = sound[clause[0]]
    dropped = {k: v for k, v in sound.items() if k not in kept}
    return _Selection(kept, dropped, contradicted, tuple(unexplained))


# ---------------------------------------------------------------------------
# Tool-level traces (#269)
# ---------------------------------------------------------------------------

#: The pseudo-tool for a model turn that calls no tool: an answer to the user.
RESPOND = "respond"

#: A string argument shorter than this is never matched to a source.
MIN_SPECIFIC_LENGTH = 5
#: A number with fewer significant digits than this is never matched.
MIN_SPECIFIC_DIGITS = 4

#: The prefix ``ToolNode`` (and τ²-bench's environment) give an error result.
_ERROR_PREFIX = "Error: "
#: The prefix of an MCP client's error for a failed tool call.
_MCP_ERROR_PREFIX = "MCP error "

#: Error kinds, tried in order: (kind, exception names, message pattern).
_ERROR_KINDS: tuple[tuple[str, frozenset[str], re.Pattern[str]], ...] = (
    (
        "transient",
        frozenset({"TimeoutError", "ConnectionError", "RateLimitError"}),
        re.compile(
            r"timed? ?out|temporar|rate.?limit|service unavailable|try again"
            r"|connection (?:reset|refused|error|aborted|closed)",
            re.IGNORECASE,
        ),
    ),
    (
        "not_found",
        frozenset({"KeyError", "FileNotFoundError", "LookupError"}),
        re.compile(
            r"not found|no such|does not exist|doesn't exist"
            r"|(?:cannot|can't|could not|couldn't) find",
            re.IGNORECASE,
        ),
    ),
    (
        "refused",
        frozenset({"PermissionError"}),
        re.compile(
            r"cannot|can't|can not|not allowed|forbidden|denied|permission"
            r"|not enough|insufficient",
            re.IGNORECASE,
        ),
    ),
    (
        "validation",
        frozenset({"ValidationError", "TypeError", "ToolInvocationError"}),
        re.compile(
            r"invalid|required|missing|must be|should be|expected|validation",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class ArgumentSource:
    """Where an argument value was seen before the call that used it.

    Evidence, not fact: the value matched, so the agent *may* have taken
    it from there.  ``source`` is a tool name or ``"user"``; ``field`` the
    path of the value in that tool's result (``None`` for text);
    ``position`` the message's index in the conversation.
    """

    argument: str
    value: Any
    source: str
    field: str | None
    position: int


@dataclass(frozen=True)
class ToolStep:
    """One tool call of a message-based agent, or one answer to the user.

    Attributes:
        tool: The tool's name, or :data:`RESPOND` for a model turn that
            called no tool.
        args: The call's arguments (empty for a response).
        result: The tool's output, JSON-decoded when it is JSON; the
            answer's text for a response; ``None`` when the call failed.
        error: ``"ValueError: User not found"`` for a failed call.
        error_kind: ``"not_found"``, ``"validation"``, ``"refused"``,
            ``"transient"`` or ``"error"``, from the exception name and
            message (no model involved).
        call_id: The tool call's id.
        position: The index of the model message that made the call.
        superstep: The index of that message among the model's messages:
            calls made by one message (a parallel tool step) share it.
        turn: How many user messages came before the call, minus one.
        sources: Earlier values the arguments match, see
            :class:`ArgumentSource`.
    """

    tool: str
    args: Mapping[str, Any]
    result: Any
    error: str | None
    error_kind: str | None
    call_id: str | None
    position: int
    superstep: int
    turn: int
    sources: tuple[ArgumentSource, ...] = ()


@dataclass(frozen=True)
class DataDependency:
    """How often a tool's argument matched a value from ``source``.

    ``calls`` counts the tool's calls that passed ``argument`` a value
    specific enough to match; ``observed`` those where it matched one
    from ``source`` (a tool or ``"user"``), at ``field`` in its result.
    """

    argument: str
    source: str
    field: str | None
    observed: int
    calls: int

    @property
    def always(self) -> bool:
        """Every call took the argument from this source."""
        return self.observed == self.calls


@dataclass(frozen=True)
class ToolEvidence:
    """What the traces show about one tool, next to its declared contract.

    Attributes:
        description: The tool's docstring, when the tool was given.
        args_schema: Its argument JSON schema, when the tool was given.
        arguments: The argument names seen in calls.
        outcomes: Calls per outcome: ``"ok"`` or an error kind.
        errors: Calls per error message.
        result_shapes: Successful calls per result shape: the sorted keys
            of a JSON object, ``"list"``, ``"text"`` or a type name.
        dependencies: See :class:`DataDependency`; the most observed
            first for each argument.
    """

    description: str | None
    args_schema: Mapping[str, Any] | None
    arguments: tuple[str, ...]
    outcomes: Mapping[str, int]
    errors: Mapping[str, int]
    result_shapes: Mapping[str, int]
    dependencies: tuple[DataDependency, ...] = ()


@dataclass(frozen=True)
class _Message:
    """The fields of a chat message that tool steps need, whatever its form."""

    type: str
    content: Any
    id: str | None
    tool_calls: tuple[Mapping[str, Any], ...]
    tool_call_id: str | None
    name: str | None
    status: str | None

    @property
    def key(self) -> Any:
        # A tool message's id is assigned by the reducer, after the update
        # was recorded; its call id is set when it is made.
        if self.type == "tool" and self.tool_call_id:
            return ("tool", self.tool_call_id)
        if self.id:
            return self.id
        # Tool-calling messages are usually all empty text, so the calls
        # tell them apart.
        calls = [c.get("id") or [c.get("name"), c.get("args")] for c in self.tool_calls]
        return (
            self.type,
            json.dumps([self.content, calls], sort_keys=True, default=repr),
        )

    @property
    def anonymous(self) -> bool:
        """Whether nothing but its content identifies the message: no id, no
        tool call id, no ids on its calls.  Two such messages with the same
        content are told apart only by where they occur (#341)."""
        if self.id or (self.type == "tool" and self.tool_call_id):
            return False
        return not any(c.get("id") for c in self.tool_calls)


#: Message class names in LangChain's serialized (``lc``) form.
_MESSAGE_CLASSES = {
    "AIMessage": "ai",
    "AIMessageChunk": "ai",
    "HumanMessage": "human",
    "HumanMessageChunk": "human",
    "SystemMessage": "system",
    "ToolMessage": "tool",
    "ToolMessageChunk": "tool",
}


def _message(value: Any) -> _Message | None:
    """A message object, or one serialized by LangSmith, OpenInference
    (``{"type", "data"}``) or ``dumpd`` (``{"lc", "kwargs"}``)."""
    if isinstance(value, Mapping):
        if value.get("lc") and isinstance(value.get("kwargs"), Mapping):
            kind = _MESSAGE_CLASSES.get(str((value.get("id") or [""])[-1]))
            fields: Mapping[str, Any] = value["kwargs"]
        elif isinstance(value.get("data"), Mapping):
            kind, fields = value.get("type"), value["data"]
        else:
            kind, fields = value.get("type"), value
        get: Callable[[str], Any] = fields.get
    else:
        kind = getattr(value, "type", None)

        def get(name: str) -> Any:
            return getattr(value, name, None)

    if kind not in ("ai", "human", "system", "tool"):
        return None
    return _Message(
        type=kind,
        content=get("content"),
        id=_given_id(get("id")),
        tool_calls=tuple(get("tool_calls") or ()),
        tool_call_id=get("tool_call_id"),
        name=get("name"),
        status=get("status"),
    )


def _given_id(message_id: Any) -> str | None:
    """A message's id, unless langchain-core made it up.

    Since langchain-core 1.9 every message gets an automatic ``lc_<uuid>``
    id, and message equality ignores it: two messages built separately
    with the same fields are equal.  A harness that rebuilds its
    conversation gets new automatic ids each time, so they do not tell
    messages apart; they count as no id.  ``lc_run-`` ids name the model
    call that made a message and are kept.
    """
    if not message_id:
        return None
    text = str(message_id)
    if text.startswith(_AUTO_ID_PREFIX) and not text.startswith(_RUN_ID_PREFIX):
        return None
    return text


#: langchain-core's prefixes for automatic message ids and for ids naming a
#: model run (``langchain_core.utils.utils.LC_AUTO_PREFIX`` / ``LC_ID_PREFIX``,
#: added in 1.9; spelled out so older versions read the same).
_AUTO_ID_PREFIX = "lc_"
_RUN_ID_PREFIX = "lc_run-"


def _messages(value: Any) -> list[_Message]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return []
    return [m for m in map(_message, value) if m is not None]


def _merge(
    known: list[_T],
    keys: set[Any],
    new: Iterable[_T],
    at: int,
    key: Callable[[_T], Any] = attrgetter("key"),
) -> int:
    """Insert ``new`` messages into ``known``, keeping their order.

    A message already known moves the cursor past it; an unknown one goes
    in at the cursor.  So a full history merged into a shorter one fills in
    what came before, and an update merged at the end is appended.  Returns
    the cursor: just past the last of ``new``.
    """
    position = {key(m): i for i, m in enumerate(known)}
    for message in new:
        k = key(message)
        if k in keys:
            at = position[k] + 1
            continue
        known.insert(at, message)
        keys.add(k)
        position = {key(m): i for i, m in enumerate(known)}
        at += 1
    return at


_Numbered = tuple[Any, _Message]


def _numbered(messages: Sequence[_Message], after: Counter[Any]) -> list[_Numbered]:
    """Each message with the key it merges by.

    An anonymous message (:attr:`_Message.anonymous`) is told apart from an
    identical one only by occurrence, so its key is numbered: the n-th
    ``"yes"`` is ``(key, n)``.  Counting starts ``after`` the occurrences
    already known.  A message that identifies itself keeps one key, so it is
    one message however often it is sent.
    """
    seen = Counter(after)
    numbered = []
    for message in messages:
        if message.anonymous:
            numbered.append(((message.key, seen[message.key]), message))
            seen[message.key] += 1
        else:
            numbered.append(((message.key, 0), message))
    return numbered


def _conversation(trace: Trace, key: str) -> tuple[list[_Message], set[int]]:
    """Every message the trace saw, in order, and the positions of those
    its steps wrote.

    A step's input repeats the history, so its messages are numbered from
    the start.  So is an update that holds the whole history (a channel
    without a reducer); any other update adds messages, so a repeat of an
    earlier anonymous message in it is a new message (#341).
    """
    known: list[_Numbered] = []
    keys: set[Any] = set()
    written: set[Any] = set()
    by_key = itemgetter(0)
    _merge(
        known, keys, _numbered(_messages(trace.initial.get(key)), Counter()), 0, by_key
    )
    for step in trace.steps:
        before = _numbered(_messages(step.before.get(key)), Counter())
        _merge(known, keys, before, 0, by_key)
        update = _messages(step.update.get(key))
        whole = len(update) >= len(known) and all(
            u.key == k[0] for u, (k, _) in zip(update, known)
        )
        anonymous = Counter(k[0] for k, m in known if m.anonymous)
        numbered = _numbered(update, Counter() if whole else anonymous)
        _merge(known, keys, numbered, len(known), by_key)
        written.update(k for k, _ in numbered)
    return [m for _, m in known], {i for i, (k, _) in enumerate(known) if k in written}


def _text(content: Any) -> str:
    """The text of a message's content (a string or content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        return "".join(
            str(b.get("text", "")) if isinstance(b, Mapping) else str(b)
            for b in content
        )
    return "" if content is None else str(content)


def _tool_result(message: _Message) -> tuple[Any, str | None]:
    """The result, and the error if the call failed."""
    text = _text(message.content)
    if text.startswith(_MCP_ERROR_PREFIX):
        return None, _first_line(text)
    if message.status == "error" or text.startswith(_ERROR_PREFIX):
        body = text[len(_ERROR_PREFIX) :] if text.startswith(_ERROR_PREFIX) else text
        name, detail = _error_parts(body)
        return None, f"{name}: {detail}" if name else detail
    try:
        return json.loads(text), None
    except ValueError:
        return text, None


def _error_kind(error: str) -> str:
    name, _, message = error.partition(": ")
    if not message:
        name, message = "", error
    for kind, names, pattern in _ERROR_KINDS:
        if name in names or pattern.search(message):
            return kind
    return "error"


def _specific(value: Any) -> bool:
    """Whether matching ``value`` elsewhere says anything: ids, emails,
    amounts and phrases do; ``1``, ``"yes"`` and ``True`` do not."""
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        if not math.isfinite(value):
            return False
        text = repr(abs(value))
        if text.endswith(".0"):
            text = text[:-2]
        return len(text.replace(".", "").lstrip("0")) >= MIN_SPECIFIC_DIGITS
    if isinstance(value, str):
        text = value.strip()
        return len(text) >= MIN_SPECIFIC_LENGTH and bool(
            re.search(r"[\d@#_./:\-\s]", text)
        )
    return False


def _leaves(value: Any, path: str = "") -> Iterable[tuple[str, Any]]:
    """``(path, value)`` for every scalar in a JSON value: ``a.b`` for a key,
    ``a[]`` for list elements."""
    if isinstance(value, Mapping):
        for k, v in value.items():
            yield from _leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for v in value:
            yield from _leaves(v, f"{path}[]")
    else:
        yield path, value


def _in_text(value: Any, text: str) -> bool:
    """``value`` appears in ``text`` as a whole token."""
    needle = re.escape(str(value).strip())
    return re.search(rf"(?<![\w.@#-]){needle}(?![\w@#-]|\.\w)", text, re.I) is not None


def _same_value(a: Any, b: Any) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    return strict_equal(a, b)


def _matches(value: Any, message: _Message) -> list[str | None]:
    """The fields of an earlier message ``value`` appears at."""
    if message.type == "human":
        return [None] if _in_text(value, _text(message.content)) else []
    result, error = _tool_result(message)
    if error is not None:
        return []
    if isinstance(result, str):
        return [None] if _in_text(value, result) else []
    fields: list[str | None] = []
    for field_path, leaf in _leaves(result):
        found = _same_value(value, leaf) or (
            isinstance(leaf, str)
            and len(leaf) > len(str(value))
            and _in_text(value, leaf)
        )
        if found and field_path not in fields:
            fields.append(field_path)
    return fields


def _sources_of(
    args: Mapping[str, Any],
    earlier: Sequence[tuple[int, _Message]],
    user_tools: Collection[str] = (),
) -> tuple[ArgumentSource, ...]:
    found: list[ArgumentSource] = []
    for argument, value in _leaves(args):
        if not _specific(value):
            continue
        for position, message in earlier:
            from_user = message.type == "human" or message.name in user_tools
            source = "user" if from_user else str(message.name)
            for field_path in _matches(value, message):
                found.append(
                    ArgumentSource(argument, value, source, field_path, position)
                )
    return tuple(found)


def tool_steps(
    trace: Trace,
    *,
    messages: str = "messages",
    respond: str | None = RESPOND,
    user_tools: Collection[str] = (),
) -> tuple[ToolStep, ...]:
    """The tool calls in a message-based agent's trace, as steps.

    Reads the ``messages`` list of a trace from :func:`record_trace`,
    :func:`traces_from_langsmith` or :func:`traces_from_otel`: every
    tool call a model message in the trace made, paired with its tool
    message by call id, and, unless ``respond`` is ``None``, every model
    message that called no tool as a step of that name.  A trace that
    continues a thread (a later turn) gives only its own calls, but the
    earlier conversation counts for positions, turns and sources.

    A tool message with ``status="error"``, or whose text starts with
    ``Error: `` (as ``ToolNode`` and τ²-bench write a caught exception), is
    a failed call.

    Each step's arguments are matched against the user's messages and
    the successful tool results before the call, see
    :class:`ArgumentSource`.  Only values at least
    :data:`MIN_SPECIFIC_LENGTH` characters long with a digit, symbol or
    space, or numbers with :data:`MIN_SPECIFIC_DIGITS` significant digits,
    are matched: ``"yes"`` or ``2`` would match anything.

    ``user_tools`` names the tools an agent talks to its user through, for
    harnesses where the agent cannot answer directly (a ``message`` or
    ``ask_user`` tool whose result is the user's reply).  A call to one is
    a ``respond`` step whose result is the text sent; its result is the
    user speaking: a source named ``"user"`` and the start of a turn.  User
    messages after the agent's first message then start no turn, since in
    such harnesses they carry the harness's own instructions.
    """
    conversation, written = _conversation(trace, messages)
    return _steps(conversation, written, respond, user_tools)


class TraceMismatchError(ValueError):
    """A trace does not read as the run it recorded: a tool call or answer
    is missing from it, extra, or read differently (#341)."""


def check_tool_steps(
    trace: Trace,
    run_messages: Sequence[Any],
    *,
    messages: str = "messages",
    respond: str | None = RESPOND,
    user_tools: Collection[str] = (),
) -> tuple[ToolStep, ...]:
    """:func:`tool_steps` of ``trace``, checked against the run it recorded.

    ``run_messages`` is the conversation as the run holds it, read by no
    trace reader: a graph's final ``messages``, its checkpointed state, or
    the list a harness built.  Read as one list, it needs no merging, so it
    shows every tool call and answer the agent made.  The trace's whole
    conversation (earlier turns included) must read as the same steps, in
    order: the same tools and answers, arguments, results, errors and
    turns.  Otherwise this raises :class:`TraceMismatchError` naming the
    first difference, so a reader that loses or misreads a call fails
    loudly instead of passing as a clean, shorter result.

    Suggested by Rithvik Duddupudi.
    """
    conversation, _ = _conversation(trace, messages)
    expected = _steps(_messages(run_messages), None, respond, user_tools)
    actual = _steps(conversation, None, respond, user_tools)
    _require_same_steps(expected, actual)
    return tool_steps(trace, messages=messages, respond=respond, user_tools=user_tools)


def _step_signature(step: ToolStep) -> str:
    return json.dumps(
        [step.tool, step.args, step.result, step.error, step.turn],
        sort_keys=True,
        default=repr,
    )


#: How much of a value a mismatch shows: enough to recognise it.
_DESCRIBED_LENGTH = 60


def _short(value: Any) -> str:
    text = repr(value)
    if len(text) <= _DESCRIBED_LENGTH:
        return text
    return text[: _DESCRIBED_LENGTH - 1] + "…"


def _describe_step(step: ToolStep) -> str:
    if step.tool == RESPOND or not step.args and step.call_id is None:
        return f"{step.tool}({_short(step.result)}) in turn {step.turn}"
    args = ", ".join(f"{k}={_short(v)}" for k, v in step.args.items())
    outcome = f"error {_short(step.error)}" if step.error else _short(step.result)
    return f"{step.tool}({args}) -> {outcome} in turn {step.turn}"


def _require_same_steps(
    expected: Sequence[ToolStep], actual: Sequence[ToolStep]
) -> None:
    run = [_step_signature(s) for s in expected]
    read = [_step_signature(s) for s in actual]
    if run == read:
        return
    matcher = difflib.SequenceMatcher(a=run, b=read, autojunk=False)
    differences = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        ran = "; ".join(_describe_step(s) for s in expected[i1:i2])
        traced = "; ".join(_describe_step(s) for s in actual[j1:j2])
        if tag == "delete":
            differences.append(f"run step {i1 + 1} is missing from the trace: {ran}")
        elif tag == "insert":
            differences.append(
                f"the trace has an extra step after run step {i1}: {traced}"
            )
        elif tag == "replace":
            differences.append(
                f"run step {i1 + 1} reads differently: the run made {ran}, "
                f"the trace reads {traced}"
            )
    raise TraceMismatchError(
        f"The trace does not read as the run ({len(expected)} steps in the run, "
        f"{len(actual)} read from the trace):\n"
        + "\n".join(f"- {d}" for d in differences)
    )


def _anonymous_results(
    conversation: Sequence[_Message],
) -> dict[tuple[int, int], int]:
    """Where the results of calls without ids are, by the call's message
    position and index: a tool message without a call id answers the
    earliest unanswered call without an id before it (#341)."""
    pending: list[tuple[int, int]] = []
    results: dict[tuple[int, int], int] = {}
    for position, message in enumerate(conversation):
        if message.type == "ai":
            pending += [
                (position, i)
                for i, c in enumerate(message.tool_calls)
                if not c.get("id")
            ]
        elif message.type == "tool" and not message.tool_call_id and pending:
            results[pending.pop(0)] = position
    return results


def _steps(
    conversation: Sequence[_Message],
    written: set[int] | None,
    respond: str | None,
    user_tools: Collection[str],
) -> tuple[ToolStep, ...]:
    """The tool steps of a merged ``conversation``: those its messages at
    the ``written`` positions made, or all of them (``None``)."""
    results = {
        m.tool_call_id: (i, m)
        for i, m in enumerate(conversation)
        if m.type == "tool" and m.tool_call_id
    }
    anonymous_results = _anonymous_results(conversation)
    # Where each user tool's results are: the user speaking.
    user_replies = {
        results[call["id"]][0] if call.get("id") else anonymous_results.get((i, n))
        for i, m in enumerate(conversation)
        if m.type == "ai"
        for n, call in enumerate(m.tool_calls)
        if call.get("name") in user_tools
        and (call.get("id") in results or (i, n) in anonymous_results)
    }
    steps: list[ToolStep] = []
    superstep = turn = -1
    for position, message in enumerate(conversation):
        if message.type == "human":
            if not user_tools or superstep < 0:
                turn += 1
            continue
        if message.type == "tool" and position in user_replies:
            if _tool_result(message)[1] is None:
                turn += 1
            continue
        if message.type != "ai":
            continue
        superstep += 1
        if written is not None and position not in written:
            continue
        earlier = [
            (i, m)
            for i, m in enumerate(conversation[:position])
            if m.type in ("human", "tool")
        ]
        if not message.tool_calls:
            if respond is not None:
                steps.append(
                    ToolStep(
                        respond,
                        {},
                        _text(message.content),
                        None,
                        None,
                        None,
                        position,
                        superstep,
                        max(turn, 0),
                    )
                )
            continue
        for index, call in enumerate(message.tool_calls):
            args = dict(call.get("args") or {})
            call_id = call.get("id")
            result, error = None, None
            if call_id in results:
                result, error = _tool_result(results[call_id][1])
            elif not call_id and (position, index) in anonymous_results:
                answer = conversation[anonymous_results[position, index]]
                result, error = _tool_result(answer)
            if call.get("name") in user_tools:
                if respond is not None:
                    steps.append(
                        ToolStep(
                            respond,
                            {},
                            _sent_text(args),
                            error,
                            None if error is None else _error_kind(error),
                            call_id,
                            position,
                            superstep,
                            max(turn, 0),
                        )
                    )
                continue
            steps.append(
                ToolStep(
                    str(call.get("name")),
                    args,
                    result,
                    error,
                    None if error is None else _error_kind(error),
                    call_id,
                    position,
                    superstep,
                    max(turn, 0),
                    _sources_of(args, earlier, user_tools),
                )
            )
    return tuple(steps)


def _sent_text(args: Mapping[str, Any]) -> str:
    """What a call to a user tool sent: its ``content`` (or only) string
    argument, else its arguments as JSON."""
    texts = [v for v in args.values() if isinstance(v, str)]
    if isinstance(args.get("content"), str):
        return str(args["content"])
    if len(texts) == 1:
        return texts[0]
    return json.dumps(dict(args), ensure_ascii=False, default=repr)


def _shape(result: Any) -> str:
    if isinstance(result, Mapping):
        return "{" + ", ".join(sorted(map(str, result))) + "}"
    if isinstance(result, str):
        return "text"
    if isinstance(result, Sequence):
        return "list"
    return type(result).__name__


def _contract(tool: Any) -> tuple[str, str | None, Mapping[str, Any] | None]:
    """A tool's name, description and argument schema."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    function = convert_to_openai_tool(tool)["function"]
    return (
        str(function["name"]),
        function.get("description"),
        function.get("parameters"),
    )


def _dependencies(steps: Sequence[ToolStep]) -> tuple[DataDependency, ...]:
    """One dependency per (argument, source), with the field seen most."""
    calls: dict[str, int] = {}
    observed: dict[tuple[str, str], int] = {}
    fields: dict[tuple[str, str], dict[str | None, int]] = {}
    for step in steps:
        for argument in {a for a, v in _leaves(step.args) if _specific(v)}:
            calls[argument] = calls.get(argument, 0) + 1
        for pair in {(s.argument, s.source) for s in step.sources}:
            observed[pair] = observed.get(pair, 0) + 1
        for field_key in {(s.argument, s.source, s.field) for s in step.sources}:
            counts = fields.setdefault(field_key[:2], {})
            counts[field_key[2]] = counts.get(field_key[2], 0) + 1
    found = []
    for (argument, source), count in observed.items():
        counts = fields[(argument, source)]
        field_path = max(counts, key=lambda f: counts[f])
        found.append(
            DataDependency(argument, source, field_path, count, calls[argument])
        )
    return tuple(sorted(found, key=lambda d: (d.argument, -d.observed, d.source)))


def distill_tool_actions(
    traces: Iterable[Trace],
    *,
    tools: Iterable[Any] = (),
    messages: str = "messages",
    respond: str | None = RESPOND,
    user_tools: Collection[str] = (),
) -> list[ActionCandidate]:
    """One :class:`ActionCandidate` per tool a message-based agent called.

    The unit of action in a ReAct agent (``create_react_agent``, an agent
    ↔ tools graph) is the tool call, not the node: see :func:`tool_steps`.
    Each candidate carries :class:`ToolEvidence` (outcomes, errors, result
    shapes and data dependencies) and no preconditions or effects yet: the
    traces hold messages, not planning facts.  The dependencies are what
    preconditions will be made from once facts exist.

    ``tools`` (``BaseTool`` s or anything ``convert_to_openai_tool``
    takes) adds each tool's own description and argument schema, so the
    contract sits next to the evidence in :func:`render_catalog`.  Model
    turns that call no tool are one more candidate named ``respond``
    (``None`` leaves them out); ``user_tools`` is passed to
    :func:`tool_steps`.  Candidates come in order of first call.
    """
    contracts = {}
    for tool in tools:
        name, description, schema = _contract(tool)
        contracts[name] = (description, schema)
    by_tool: dict[str, list[ToolStep]] = {}
    for trace in traces:
        for step in tool_steps(
            trace, messages=messages, respond=respond, user_tools=user_tools
        ):
            by_tool.setdefault(step.tool, []).append(step)
    candidates = []
    for name, steps in by_tool.items():
        outcomes: dict[str, int] = {}
        errors: dict[str, int] = {}
        shapes: dict[str, int] = {}
        for step in steps:
            outcome = step.error_kind or "ok"
            outcomes[outcome] = outcomes.get(outcome, 0) + 1
            if step.error is not None:
                errors[step.error] = errors.get(step.error, 0) + 1
            else:
                shape = _shape(step.result)
                shapes[shape] = shapes.get(shape, 0) + 1
        description, schema = contracts.get(name, (None, None))
        evidence = ToolEvidence(
            description=description,
            args_schema=schema,
            arguments=tuple(sorted({k for s in steps for k in s.args})),
            outcomes=outcomes,
            errors=errors,
            result_shapes=shapes,
            dependencies=_dependencies(steps),
        )
        candidates.append(
            ActionCandidate(name, {}, {}, observations=len(steps), tool=evidence)
        )
    return candidates


# ---------------------------------------------------------------------------
# OpenTelemetry GenAI spans
# ---------------------------------------------------------------------------

#: The GenAI span attributes holding a model call's messages and tools.
_GENAI_INPUT = "gen_ai.input.messages"
_GENAI_OUTPUT = "gen_ai.output.messages"
_GENAI_TOOLS = "gen_ai.tool.definitions"


def traces_from_genai(spans: Iterable[Any] | Mapping[str, Any]) -> list[Trace]:
    """Rebuild one :class:`Trace` per conversation from model-call spans.

    Most agents, LangGraph or not, are traced at the model call, as the
    OpenTelemetry GenAI conventions describe: one span per call, with the
    conversation so far in ``gen_ai.input.messages`` and the reply in
    ``gen_ai.output.messages``.  This reads such spans, so
    :func:`tool_steps` and :func:`distill_tool_actions` work on any agent
    exported that way.  (:func:`traces_from_otel` reads LangGraph's node
    spans instead.)

    *spans* are OpenTelemetry SDK spans, an OTLP JSON export, OTLP span
    objects, or span records as JSON (``trace_id`` / ``span_id`` /
    ``start_time`` / ``attributes`` / ``status``, top level or under
    ``context`` as ``ReadableSpan.to_json()`` writes them).  Spans without
    GenAI messages are ignored.

    * **A conversation** is the model calls of one trace that start from
      the same first message, so a sub-agent or a simulated user traced
      alongside gives a trace of its own.
    * **Its messages** are merged from every call: each repeats the
      conversation so far, so spans sampled away or a history trimmed
      later lose nothing the other calls hold.
    * **Message parts** follow the conventions: ``text``, ``tool_call``
      (``id``, ``name``, ``arguments``) and ``tool_call_response`` (``id``
      and ``response``, or ``result`` as some exporters write it), in
      ``user``, ``assistant``, ``tool`` and ``system`` messages.
    * Each assistant message is a ``model`` step, each tool result a
      ``tools`` step and each later user message a ``user`` step; a failed
      model call (error status) is a ``model`` step with its error.
    * The trace's ``run_id`` is the trace id.

    The messages carry no ids, so each gets one from its content and how
    many identical messages came before it.
    """
    records = [
        r
        for r in _otel_spans(spans)
        if _GENAI_INPUT in r["attributes"] or _GENAI_OUTPUT in r["attributes"]
    ]
    records.sort(key=lambda r: (r["start"], r["span_id"]))
    conversations: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    last_of_trace: dict[str, tuple[str, Any]] = {}
    for record in records:
        first = _genai_messages(record["attributes"].get(_GENAI_INPUT), {})[:1]
        trace_id = record["trace_id"]
        group = (
            (trace_id, first[0]["id"])
            if first
            else last_of_trace.get(trace_id, (trace_id, None))
        )
        conversations.setdefault(group, []).append(record)
        last_of_trace[trace_id] = group
    return [
        _genai_trace(trace_id, calls) for (trace_id, _), calls in conversations.items()
    ]


def tools_from_genai(spans: Iterable[Any] | Mapping[str, Any]) -> list[dict[str, Any]]:
    """The tools model-call spans declared (``gen_ai.tool.definitions``).

    Each as ``{"name", "description", "parameters"}``, in order of first
    appearance, ready for :func:`distill_tool_actions`'s ``tools=``.
    """
    found: dict[str, dict[str, Any]] = {}
    for record in _otel_spans(spans):
        raw = record["attributes"].get(_GENAI_TOOLS)
        definitions = _json_or_none(raw) if isinstance(raw, str) else raw
        for definition in definitions if isinstance(definitions, list) else ():
            if not isinstance(definition, Mapping):
                continue
            function = definition.get("function", definition)
            name = function.get("name")
            if not name or name in found:
                continue
            found[name] = {
                "name": name,
                "description": function.get("description") or "",
                "parameters": function.get("parameters")
                or function.get("input_schema")
                or {"type": "object", "properties": {}},
            }
    return list(found.values())


def _genai_trace(trace_id: str, calls: Sequence[Mapping[str, Any]]) -> Trace:
    names: dict[str, str] = {}
    conversation: list[dict[str, Any]] = []
    keys: set[Any] = set()

    def key(message: Mapping[str, Any]) -> Any:
        parsed = _message(message)
        return None if parsed is None else parsed.key

    failures: list[tuple[int, str]] = []
    for call in calls:
        attributes = call["attributes"]
        inputs = _genai_messages(attributes.get(_GENAI_INPUT), names)
        at = _merge(conversation, keys, inputs, 0, key)
        if not inputs:
            at = len(conversation)
        if call["error"]:
            failures.append((at, str(call["error"])))
            continue
        counts = Counter(m["id"].rsplit(":", 1)[0] for m in inputs)
        outputs = _genai_messages(attributes.get(_GENAI_OUTPUT), names, counts)
        _merge(conversation, keys, outputs, at, key)
    start = next(
        (i for i, m in enumerate(conversation) if m["type"] == "ai"),
        len(conversation),
    )
    steps: list[tuple[int, TraceStep]] = []
    for i in range(start, len(conversation)):
        message = conversation[i]
        node = {"ai": "model", "tool": "tools"}.get(message["type"], "user")
        before = {"messages": conversation[:i]}
        steps.append((i, TraceStep(node, before, {"messages": [message]})))
    for at, error in failures:
        before = {"messages": conversation[:at]}
        steps.append((at, TraceStep("model", before, {}, error)))
    steps.sort(key=lambda item: (item[0], item[1].error is None))
    return Trace(
        {"messages": conversation[:start]},
        tuple(step for _, step in steps),
        {"messages": list(conversation)},
        None,
        trace_id,
    )


def _genai_messages(
    raw: Any, names: dict[str, str], counts: Counter[str] | None = None
) -> list[dict[str, Any]]:
    """GenAI messages as LangChain message dicts, each with a stable id.

    ``names`` maps tool call ids to tool names, filled as calls are read;
    ``counts`` continues the occurrence counts of a preceding list (the
    input a call's output follows).
    """
    messages = _json_or_none(raw) if isinstance(raw, str) else raw
    seen: Counter[str] = Counter(counts or {})
    out: list[dict[str, Any]] = []

    def add(message: dict[str, Any]) -> None:
        call_ids = [c["id"] for c in message.get("tool_calls") or () if c["id"]]
        if call_ids:
            # Exporters re-render a reply's text when it comes back as
            # input (a placeholder for empty text, say); its calls' ids
            # stay the same.
            digest = "\n".join(call_ids)
        else:
            digest = json.dumps(message, sort_keys=True, default=repr)
        base = (
            f"genai:{message['type']}:{hashlib.sha1(digest.encode()).hexdigest()[:16]}"
        )
        message["id"] = f"{base}:{seen[base]}"
        seen[base] += 1
        out.append(message)

    for message in messages if isinstance(messages, list) else ():
        if not isinstance(message, Mapping):
            continue
        role = message.get("role")
        texts: list[str] = []
        calls: list[dict[str, Any]] = []
        responses: list[Mapping[str, Any]] = []
        for part in message.get("parts") or ():
            kind = part.get("type")
            if kind == "text" and isinstance(part.get("content"), str):
                texts.append(part["content"])
            elif kind == "tool_call":
                arguments = part.get("arguments")
                if isinstance(arguments, str):
                    arguments = _json_or_none(arguments)
                call_id = part.get("id")
                if call_id is not None:
                    names[call_id] = str(part.get("name"))
                calls.append(
                    {
                        "name": part.get("name"),
                        "args": arguments if isinstance(arguments, Mapping) else {},
                        "id": call_id,
                        "type": "tool_call",
                    }
                )
            elif kind == "tool_call_response":
                responses.append(part)
        text = "\n".join(texts)
        if role == "assistant":
            if text or calls:
                add({"type": "ai", "content": text, "tool_calls": calls})
            continue
        for response in responses:
            call_id = response.get("id")
            add(
                {
                    "type": "tool",
                    "content": _genai_result(
                        response.get("response", response.get("result"))
                    ),
                    "tool_call_id": call_id,
                    "name": names.get(call_id) if call_id is not None else None,
                }
            )
        if text and role in ("user", "system"):
            add({"type": "human" if role == "user" else "system", "content": text})
    return out


def _genai_result(value: Any) -> str:
    """A tool response as text: content blocks joined, objects as JSON."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(
            str(block.get("text", "")) if isinstance(block, Mapping) else str(block)
            for block in value
        )
    return "" if value is None else json.dumps(value, ensure_ascii=False)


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
    candidates: Sequence[ActionCandidate],
    traces: Iterable[Trace],
    *,
    families: Mapping[str, str] | None = None,
) -> ReplayReport:
    """Check ``candidates`` against ``traces`` (see :class:`ReplayReport`).

    With ``families`` (as for :func:`distill_actions`), each step is checked
    against its call arguments, then the catalog is grounded over the entity
    ids found in the trace's states and arguments.  This offline entity
    universe is used to plan from the trace's initial facts to its final
    facts; a live caller should ground against the current world state.
    """
    by_name = {c.name: c for c in candidates}
    families = dict(families or {})
    facts = _fact_view(candidates, families)
    checked = valid = reproduced = 0
    problems: list[str] = []
    for i, trace in enumerate(traces):
        checked += 1
        state = facts(trace.initial)
        start = dict(state)
        ok = True
        for j, step in enumerate(trace.steps):
            if step.error is not None:
                # Failed runs are not evidence (see distill_actions), but
                # what changed across one still did: nothing for a node
                # run, maybe a fact for a labelled conversation.
                state.update(facts(step.update))
                continue
            where = f"trace {i} step {j} ({step.node})"
            candidate = by_name.get(step.node)
            if candidate is None:
                problems.append(f"{where}: no candidate for this node")
                ok = False
                continue
            if families:
                candidate = replace(
                    candidate,
                    preconditions=_ground(candidate.preconditions, step.args, families),
                    effects=_ground(candidate.effects, step.args, families),
                    outcomes=tuple(
                        _ground(o, step.args, families) for o in candidate.outcomes
                    ),
                    from_arguments=_ground(
                        candidate.from_arguments, step.args, families
                    ),
                )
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
            # A call that mentions other entities (a user's reservations)
            # discovers them: their keys join the state but are no effect
            # of this call, which only binds the entity it names.
            own = _bound_keys(wrote, step.args, families) if families else wrote
            for key, source in candidate.from_arguments.items():
                if key in own and not (
                    _copy_of(own[key], step.args.get(source, object()))
                    if isinstance(source, str)
                    else _object_of(own[key], step.args) == source
                ):
                    problems.append(
                        f"{where}: wrote {key} == {own[key]!r}, not its "
                        f"argument {source!r}"
                    )
                    ok = False
            own = {k: v for k, v in own.items() if k not in candidate.from_arguments}
            static = {k: own[k] for k in candidate.effects if k in own}
            outcome = {k: v for k, v in own.items() if k not in candidate.effects}
            # Without outcomes, any write beyond the effects is unexplained.
            if not _same(static, candidate.effects) or not any(
                _same(outcome, known) for known in candidate.outcomes or ({},)
            ):
                problems.append(f"{where}: wrote {own!r}, never observed")
                ok = False
            state.update(wrote)
        valid += ok
        goal = _trace_goal(start, facts(trace.final))
        if not goal:
            reproduced += 1
            continue
        planning_actions = (
            ground_catalog(
                candidates, families, _entities_for_trace(trace, families), goal=goal
            )
            if families
            else [a for c in candidates for a in c.determinized(goal)]
        )
        found = plan(start, GoalSpec(goal), planning_actions)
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


def _fact_view(
    candidates: Sequence[ActionCandidate],
    families: Mapping[str, str] | None = None,
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """The planning facts of a state, as the candidates model them (with
    ``families``, every entity's key of a family too)."""
    fact_keys = {
        k
        for c in candidates
        for k in (*c.preconditions, *c.effects, *(k for o in c.outcomes for k in o))
    }
    # A copied value may be as long as the argument was (an address).
    copied = {k for c in candidates for k in c.from_arguments}
    copied_families = {k.split("[", 1)[0] for k in copied}

    families = families or {}

    def facts(state: Mapping[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in state.items()
            if ((k in fact_keys or _family(k, families) is not None) and _hashable(v))
            or (
                (k in copied or k.split("[", 1)[0] in copied_families)
                and _hashable_value(v)
            )
        }

    return facts


def _entities_for_trace(
    trace: Trace, families: Mapping[str, str]
) -> dict[str, list[Any]]:
    """Entity universe observed in a trace, grouped by action argument."""
    found: dict[str, dict[str, Any]] = {argument: {} for argument in families.values()}
    states = [trace.initial, trace.final]
    for step in trace.steps:
        states.extend((step.before, step.update))
        for argument, entities in found.items():
            if argument in step.args:
                entity = step.args[argument]
                try:
                    hash(entity)
                    entities.setdefault(repr(entity), entity)
                except TypeError:
                    continue
    for state in states:
        for family, argument in families.items():
            prefix = f"{family}["
            for key in state:
                if key.startswith(prefix) and key.endswith("]"):
                    entity = key[len(prefix) : -1]
                    found[argument].setdefault(repr(entity), entity)
    return {argument: list(entities.values()) for argument, entities in found.items()}


def observed_records(
    turns: Trace | Sequence[Trace],
    records: Mapping[str, str],
    *,
    schema: Mapping[str, Iterable[str]] | None = None,
    messages: str = "messages",
    user_tools: Collection[str] = (),
) -> Trace:
    """What a message-based agent *saw*, as a trace of entity facts.

    ``turns`` are the traces of one conversation's turns (or one trace).
    Each tool result that is a record (a dict, or a list of dicts, holding
    the key ``records`` names for its kind, ``{"order": "order_id"}``)
    is observed field by field: ``order_status[#W1]``, lists and dicts as
    canonical JSON.  A record shows its whole content, so a field it lacks
    is observed **absent** (``None``): every field ``schema`` declares for
    the kind, or by default every field any record of that kind showed in
    the conversation.  :func:`backfill` then keeps a field that a later
    write adds (a cancellation's reason) as a change, since the record read
    before the write showed it missing.

    Each tool call is a step with its arguments; a failed call observes
    nothing.
    """
    traces = [turns] if isinstance(turns, Trace) else list(turns)
    calls = [
        call
        for trace in traces
        for call in tool_steps(
            trace, messages=messages, respond=None, user_tools=user_tools
        )
    ]
    seen = [
        (call, _records(call.result, records)) if call.error is None else (call, [])
        for call in calls
    ]
    fields: dict[str, set[str]] = {
        kind: set(declared) for kind, declared in (schema or {}).items()
    }
    if schema is None:
        for _, found in seen:
            for kind, record in found:
                fields.setdefault(kind, set()).update(
                    f for f in record if f != records[kind]
                )
    state: dict[str, Any] = {}
    steps = []
    for call, found in seen:
        observed = _record_facts(found, records, fields)
        update = {k: v for k, v in observed.items() if k not in state or state[k] != v}
        steps.append(
            TraceStep(call.tool, dict(state), update, call.error, args=dict(call.args))
        )
        state.update(update)
    return Trace({}, tuple(steps), dict(state))


def _record_facts(
    found: Iterable[tuple[str, Mapping[str, Any]]],
    records: Mapping[str, str],
    fields: Mapping[str, Iterable[str]],
) -> dict[str, Any]:
    """Records as entity facts, ``order_status[#W1]``: every field of its
    kind in ``fields`` (``None`` when the record lacks it), lists and dicts
    as canonical JSON."""
    facts: dict[str, Any] = {}
    for kind, record in found:
        entity = record[records[kind]]
        for name in sorted(fields.get(kind, ())):
            value = record.get(name)
            if isinstance(value, (list, dict)):
                value = json.dumps(value, sort_keys=True, default=str)
            facts[f"{kind}_{name}[{entity}]"] = value
    return facts


def _records(
    result: Any, records: Mapping[str, str]
) -> list[tuple[str, dict[str, Any]]]:
    """The records in a tool result, with their kind."""
    items = result if isinstance(result, list) else [result]
    found = []
    for item in items:
        if not isinstance(item, Mapping):
            continue
        for kind, key in records.items():
            if key in item:
                found.append((kind, dict(item)))
                break
    return found


def backfill(trace: Trace) -> Trace:
    """``trace`` with each fact holding from the start until first observed.

    A trace labelled from what an agent saw (tool results) has no value for
    a fact before the agent first looked: an order's status appears when
    the order is read, as if the lookup had set it.  Under the frame
    assumption a fact persists until something changes it, so its first
    observed value held all along: ``backfill`` puts it in the initial
    state and every earlier step's state, and a step that only showed what
    already held writes nothing.  Goals (:func:`~langgoap.goal_inference.\
infer_goals`) and preconditions then see changes, not discoveries.

    A fact first seen right after a step changed it is back-filled with the
    changed value, and the change is lost: read before you write, as most
    agent policies require, or record the earlier value.
    """
    first: dict[str, Any] = {}

    def see(state: Mapping[str, Any]) -> None:
        for key, value in state.items():
            first.setdefault(key, value)

    see(trace.initial)
    for step in trace.steps:
        see(step.before)
        see(step.update)
    see(trace.final)

    def filled(state: Mapping[str, Any]) -> dict[str, Any]:
        return {**first, **state}

    steps = []
    for step in trace.steps:
        before = filled(step.before)
        update = {k: v for k, v in step.update.items() if before.get(k) != v}
        steps.append(replace(step, before=before, update=update))
    return replace(
        trace,
        initial=filled(trace.initial),
        steps=tuple(steps),
        final=filled(trace.final),
    )


def _trace_goal(start: Mapping[str, Any], end: Mapping[str, Any]) -> dict[str, Any]:
    """The facts a trace changed: its end state, less what held at the start.

    As for preconditions, a missing key is not ``None``.
    """
    return {
        k: v for k, v in end.items() if k not in start or not strict_equal(start[k], v)
    }


#: Lint findings that depend on the start state: a distilled catalog is
#: checked against many starts, and one of these counts only when every
#: start shows it (an action no recorded start lets run is dead; one only
#: some starts reach is a branch).
_START_DEPENDENT = frozenset(
    {"unproducible-precondition", "unprovided-tool-argument", "unset-numeric-key"}
)


@dataclass(frozen=True)
class DistillReport:
    """The gates a distilled catalog passed or failed (:func:`check_distilled`).

    Attributes:
        replay: :func:`replay_fidelity` on the traces.
        findings: ``validate_domain`` findings, errors first (empty when the
            lint gate was off).
        fuzz: One :class:`~langgoap.fuzz.FuzzReport` per scenario that ended
            truthfully under faults (empty when the fuzz gate was off).
        fuzz_failures: One :class:`~langgoap.fuzz.FuzzFailure` per scenario
            whose fuzzed runs did not, shrunk to its smallest fault schedule.
        fail_on: The lowest finding severity that fails the lint gate.
    """

    replay: ReplayReport
    findings: tuple[LintFinding, ...] = ()
    fuzz: tuple[FuzzReport, ...] = ()
    fuzz_failures: tuple[FuzzFailure, ...] = ()
    fail_on: LintSeverity = LintSeverity.ERROR

    @property
    def failing_findings(self) -> list[LintFinding]:
        """The findings at or above :attr:`fail_on`."""
        cutoff = _SEVERITY_RANK[self.fail_on]
        return [f for f in self.findings if _SEVERITY_RANK[f.severity] <= cutoff]

    @property
    def ok(self) -> bool:
        """Every gate passed."""
        return self.replay.ok and not self.failing_findings and not self.fuzz_failures

    def problems(self) -> list[str]:
        """One line per thing that failed a gate."""
        lines = [f"replay: {p}" for p in self.replay.problems]
        lines += [
            f"lint: [{f.severity.value}] {f.code}: {f.message}"
            for f in self.failing_findings
        ]
        lines += [
            f"fuzz: {'; '.join(failure.problems)} (fault schedule {failure.schedule})"
            for failure in self.fuzz_failures
        ]
        return lines


_SEVERITY_RANK = {LintSeverity.ERROR: 0, LintSeverity.WARNING: 1, LintSeverity.INFO: 2}


def check_distilled(
    candidates: Sequence[ActionCandidate],
    traces: Iterable[Trace],
    *,
    goal: GoalSpec | Mapping[str, Any] | None = None,
    lint: bool = True,
    fail_on: LintSeverity | str = LintSeverity.ERROR,
    fuzz: bool = False,
    fuzz_runs: int = 50,
    fuzz_seed: int | None = None,
    fuzz_kwargs: Mapping[str, Any] | None = None,
    families: Mapping[str, str] | None = None,
) -> DistillReport:
    """Run the gates a distilled catalog must pass before it is trusted.

    Each trace is a *scenario*: its start facts, and as the goal either
    *goal* or the facts the trace changed.  The gates:

    * **replay** (always): :func:`replay_fidelity` on *traces* (with
      ``families`` for a lifted catalog);
    * **lint** (``lint=True``): ``validate_domain`` on the determinized
      catalog, once per scenario.  An error from any scenario is reported
      (a goal no action sets, an unsatisfiable condition); a start-dependent
      warning only when every scenario shows it, so an action none of the
      recorded starts lets run is reported as dead while one that only some
      starts reach, a branch, is not.  Findings at or above *fail_on* fail
      the gate;
    * **fuzz** (``fuzz=True``, needs ``langgoap[fuzz]``): ``fuzz_domain``
      per scenario, ``fuzz_runs`` runs each, seeded by *fuzz_seed*, with
      *fuzz_kwargs* passed on (``failures``, ``drift``, ``graph_kwargs``,
      ...).  A run that does not end truthfully fails the gate; its shrunk
      :class:`~langgoap.fuzz.FuzzFailure` is in the report.

    Check held-out traces where you have them: the candidates explain the
    traces they came from by construction.

    Raises:
        ImportError: ``fuzz=True`` without Hypothesis (before any gate runs).
    """
    severity = LintSeverity(fail_on)
    if fuzz:
        from langgoap.fuzz import FuzzFailure, fuzz_domain

        try:
            import hypothesis  # noqa: F401
        except ImportError as exc:
            raise ImportError(
                'check_distilled(fuzz=True) needs Hypothesis: pip install "langgoap[fuzz]"'
            ) from exc
    trace_list = list(traces)
    replay = replay_fidelity(candidates, trace_list, families=families)
    actions = [a for c in candidates for a in c.determinized()]
    scenarios = _scenarios(candidates, trace_list, goal)

    findings: list[LintFinding] = []
    if lint:
        findings = _lint(actions, scenarios, goal)

    reports: list[FuzzReport] = []
    failures: list[FuzzFailure] = []
    if fuzz:
        for start, conditions in scenarios:
            try:
                reports.append(
                    fuzz_domain(
                        actions,
                        GoalSpec(conditions),
                        start,
                        runs=fuzz_runs,
                        seed=fuzz_seed,
                        **dict(fuzz_kwargs or {}),
                    )
                )
            except FuzzFailure as failure:
                failures.append(failure)
    return DistillReport(
        replay=replay,
        findings=tuple(findings),
        fuzz=tuple(reports),
        fuzz_failures=tuple(failures),
        fail_on=severity,
    )


def _scenarios(
    candidates: Sequence[ActionCandidate],
    traces: Sequence[Trace],
    goal: GoalSpec | Mapping[str, Any] | None,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """Distinct ``(start facts, goal conditions)`` pairs, one per trace."""
    facts = _fact_view(candidates)
    wanted = None
    if goal is not None:
        wanted = dict(goal.conditions if isinstance(goal, GoalSpec) else goal)
    seen: set[str] = set()
    scenarios: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for trace in traces:
        start = facts(trace.initial)
        conditions = (
            wanted if wanted is not None else _trace_goal(start, facts(trace.final))
        )
        if not conditions:
            continue  # nothing to reach: no planning problem
        key = repr(
            (sorted(start.items(), key=repr), sorted(conditions.items(), key=repr))
        )
        if key not in seen:
            seen.add(key)
            scenarios.append((start, conditions))
    return scenarios


def _lint(
    actions: list[ActionSpec],
    scenarios: list[tuple[dict[str, Any], dict[str, Any]]],
    goal: GoalSpec | Mapping[str, Any] | None,
) -> list[LintFinding]:
    if not scenarios:
        wanted = None
        if goal is not None:
            wanted = goal if isinstance(goal, GoalSpec) else GoalSpec(dict(goal))
        return validate_domain(actions, wanted)
    runs = [
        validate_domain(actions, GoalSpec(conditions), world_state=start)
        for start, conditions in scenarios
    ]

    def ident(f: LintFinding) -> tuple[str, tuple[str, ...], tuple[str, ...]]:
        return (f.code, f.actions, f.keys)

    in_every = set.intersection(*({ident(f) for f in run} for run in runs))
    kept: dict[tuple[str, tuple[str, ...], tuple[str, ...]], LintFinding] = {}
    for run in runs:
        for finding in run:
            key = ident(finding)
            if key in kept:
                continue
            if finding.code in _START_DEPENDENT:
                if key in in_every:
                    kept[key] = finding
            elif finding.severity is LintSeverity.ERROR or key in in_every:
                kept[key] = finding
    return sorted(kept.values(), key=lambda f: _SEVERITY_RANK[f.severity])


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_catalog(
    candidates: Sequence[ActionCandidate],
    findings: Sequence[LintFinding] = (),
) -> str:
    """Python source of the candidates as ``ACTIONS``, for review.

    Each action carries a comment with its evidence: how often its node
    was observed, the data keys it also writes, and whether it is one of
    several observed outcomes.  A tool candidate (:func:`distill_tool_actions`)
    also shows the tool's own description and arguments, its outcomes,
    result shapes and data dependencies.  Wire ``execute=`` to the node's
    function or the tool and adjust what the evidence got wrong before
    using it.

    *findings* (``DistillReport.findings``, or ``validate_domain``'s) are
    written as comments under the module docstring, so a generated catalog
    says what it failed.

    Raises:
        ValueError: A precondition or effect value has no source form (an
            ``Enum`` member is imported from its module; ``inf`` and
            tuples are written out).
    """
    imports: set[str] = set()
    lines = [
        '"""Candidate actions distilled from agent traces.',
        "",
        "Proposed, not verified: review the preconditions (they are as",
        "strong as the traces that produced them), wire execute= to each",
        "node's function or tool, and check with replay_fidelity on",
        "held-out traces.",
        '"""',
        "",
        *_finding_comments(findings),
        "from langgoap import ActionSpec",
        "",
        "ACTIONS = [",
    ]
    for candidate in candidates:
        note = f"# {candidate.name}: observed {candidate.observations} times"
        if not candidate.observations:
            note = f"# {candidate.name}: never observed; preconditions from requires="
        if candidate.outcomes:
            note += f"; one action per observed outcome ({len(candidate.outcomes)})"
        lines.append(f"    {note}")
        if candidate.tool is not None:
            lines.extend(f"    # {line}" for line in _evidence_lines(candidate.tool))
        if candidate.data_keys:
            lines.append(
                "    # also writes data, not planning facts: "
                + ", ".join(candidate.data_keys)
            )
        if candidate.dropped:
            lines.append(
                "    # always held, not required: "
                + ", ".join(f"{k}={v!r}" for k, v in candidate.dropped.items())
            )
        if candidate.contradicted:
            lines.append(
                "    # required, but a successful run had otherwise: "
                + ", ".join(f"{k}={v!r}" for k, v in candidate.contradicted.items())
            )
        for error in candidate.unexplained:
            lines.append(f"    # refused, and no fact says why: {error}")
        if candidate.from_arguments:
            lines.append(
                "    # sets from its arguments: "
                + ", ".join(
                    f"{key} = "
                    + (
                        source
                        if isinstance(source, str)
                        else "{" + ", ".join(source) + "}"
                    )
                    for key, source in candidate.from_arguments.items()
                )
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


#: Width of a wrapped tool description in a rendered catalog.
_COMMENT_WIDTH = 72


def _evidence_lines(evidence: ToolEvidence) -> list[str]:
    """Comment lines for a tool candidate: contract first, then evidence."""
    lines: list[str] = []
    if evidence.description:
        lines += textwrap.wrap(evidence.description, _COMMENT_WIDTH)
    properties = (evidence.args_schema or {}).get("properties") or {}
    if properties:
        lines.append("arguments:")
        for name, schema in properties.items():
            line = f"  {name}: {_schema_type(schema)}"
            if schema.get("description"):
                line += f" - {schema['description']}"
            lines += textwrap.wrap(line, _COMMENT_WIDTH, subsequent_indent="      ")
    elif evidence.arguments:
        lines.append("arguments seen: " + ", ".join(evidence.arguments))
    lines.append("outcomes: " + _counts(evidence.outcomes))
    for error, count in evidence.errors.items():
        lines.append(f"  {error} ({count})")
    if evidence.result_shapes:
        lines.append("results: " + _counts(evidence.result_shapes))
    for dep in evidence.dependencies:
        source = dep.source if dep.field is None else f"{dep.source}.{dep.field}"
        lines.append(f"{dep.argument} <- {source} ({dep.observed}/{dep.calls})")
    return lines


def _counts(counts: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in counts.items())


def _schema_type(schema: Mapping[str, Any]) -> str:
    kind = schema.get("type")
    if kind == "array":
        return f"array of {_schema_type(schema.get('items') or {})}"
    if kind is None and "anyOf" in schema:
        return " | ".join(_schema_type(s) for s in schema["anyOf"])
    return str(kind or "any")


def _finding_comments(findings: Sequence[LintFinding]) -> list[str]:
    if not findings:
        return []
    lines = ["# validate_domain found:"]
    for finding in findings:
        lines.append(
            f"# - [{finding.severity.value}] {finding.code}: {finding.message}"
        )
    return [*lines, ""]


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
    "MAX_FACT_STRING",
    "MIN_DATA_OBSERVATIONS",
    "MIN_SPECIFIC_DIGITS",
    "MIN_SPECIFIC_LENGTH",
    "RESPOND",
    "ActionCandidate",
    "ArgumentSource",
    "DataDependency",
    "DistillReport",
    "ReplayReport",
    "ToolEvidence",
    "ToolStep",
    "Trace",
    "TraceMismatchError",
    "TraceStep",
    "arecord_trace",
    "backfill",
    "check_distilled",
    "check_tool_steps",
    "distill_actions",
    "distill_tool_actions",
    "ground_catalog",
    "observed_records",
    "record_trace",
    "render_catalog",
    "replay_fidelity",
    "tool_steps",
    "tools_from_genai",
    "traces_from_genai",
    "traces_from_langsmith",
    "traces_from_otel",
    "traces_from_runs",
]
