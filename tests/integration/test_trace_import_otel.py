"""Distil from OpenTelemetry spans (#268).

``traces_from_otel`` rebuilds ``distill.Trace`` objects from OTLP span
data, so runs exported to any OpenTelemetry backend can be distilled.  It
reads both conventions LangGraph runs are exported in:

* LangSmith's OTel export (``Client(tracing_mode="otel")``): inputs and
  outputs as JSON in ``gen_ai.prompt`` / ``gen_ai.completion``, metadata as
  ``langsmith.metadata.<key>``;
* OpenInference (Arize Phoenix and others, via
  ``openinference-instrumentation-langchain``): ``input.value`` /
  ``output.value`` and a JSON ``metadata`` attribute.  It writes a
  one-key dict as its bare value, so the key is recovered from the state
  the next nodes recorded seeing.

Every fixture is real spans from real graph runs, captured with the
OpenTelemetry SDK's in-memory exporter and compared against
``record_trace`` on the same graph; OTLP JSON is produced with the
OpenTelemetry protobuf encoder.
"""

from __future__ import annotations

import base64
import importlib.metadata
import json
import logging
from collections.abc import Callable
from typing import Any
from unittest.mock import patch

import pytest
from google.protobuf.json_format import MessageToDict
from langchain_core.tracers.langchain import LangChainTracer
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from langsmith import Client
from langsmith._internal._background_thread import TracingQueueItem
from openinference.instrumentation.langchain import LangChainInstrumentor
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from packaging.version import Version

from langgoap.distill import (
    distill_actions,
    record_trace,
    replay_fidelity,
    traces_from_otel,
)
from tests.integration.test_distill_gates import HELD_OUT, TRAINING, support_graph
from tests.integration.test_trace_import import (
    Fan,
    _boom,
    _llm,
    _same_traces,
    fan_graph,
)

Invocation = tuple[Any, dict[str, Any] | None]
_LANGSMITH_VERSION = Version(importlib.metadata.version("langsmith"))
#: Runs invocations of a graph and returns the spans they exported.
Exporter = Callable[[Any, list[Invocation]], list[ReadableSpan]]


def _needs_legacy_langsmith_ordering(version: Version) -> bool:
    return version < Version("0.16.12")


def _provider() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


def _invoke(graph: Any, input: Any, config: dict[str, Any]) -> None:
    try:
        graph.invoke(input, config)
    except RuntimeError:
        pass  # a failing node: its span is still exported


def _run_start_first(self: TracingQueueItem, other: TracingQueueItem) -> bool:
    """Compatibility for LangSmith <0.16.12, used by Python 3.10."""

    def key(item: TracingQueueItem) -> tuple[str, str, int]:
        operation = getattr(item.item, "operation", "")
        return (item.priority, item.item.__class__.__name__, operation != "post")

    return key(self) < key(other)


def langsmith_spans(graph: Any, invocations: list[Invocation]) -> list[ReadableSpan]:
    """LangSmith's own OTel export, into an in-memory exporter (no network)."""
    provider, exporter = _provider()
    client = Client(
        api_key="unused", tracing_mode="otel", otel_tracer_provider=provider
    )
    tracer = LangChainTracer(client=client, project_name="otel")

    def capture() -> None:
        for input, config in invocations:
            _invoke(graph, input, {**(config or {}), "callbacks": [tracer]})
            tracer.wait_for_futures()
        # All invocation queues are drained above; flush the exporter once
        # after capture instead of forcing a network-client flush per run.
        client.flush()

    if _needs_legacy_langsmith_ordering(_LANGSMITH_VERSION):
        with patch.object(TracingQueueItem, "__lt__", _run_start_first):
            capture()
    else:
        capture()
    provider.force_flush()
    return list(exporter.get_finished_spans())


def openinference_spans(
    graph: Any, invocations: list[Invocation]
) -> list[ReadableSpan]:
    """OpenInference's LangChain instrumentation, as Phoenix receives it."""
    provider, exporter = _provider()
    instrumentor = LangChainInstrumentor()
    instrumentor.instrument(tracer_provider=provider)
    try:
        for input, config in invocations:
            _invoke(graph, input, dict(config or {}))
    finally:
        instrumentor.uninstrument()
    provider.force_flush()
    return list(exporter.get_finished_spans())


CONVENTIONS = pytest.mark.parametrize(
    "export",
    [langsmith_spans, openinference_spans],
    ids=["langsmith", "openinference"],
)


@pytest.mark.parametrize(
    ("version", "needs_workaround"),
    [("0.16.11", True), ("0.16.12", False), ("0.17.0rc1", False)],
)
def test_langsmith_prerelease_versions_are_supported(
    version: str, needs_workaround: bool
) -> None:
    assert _needs_legacy_langsmith_ordering(Version(version)) is needs_workaround


def _otlp_json(spans: list[ReadableSpan], *, hex_ids: bool) -> dict[str, Any]:
    """OTLP JSON of *spans*: protobuf's mapping (base64 ids), or with hex ids
    as the OTLP/JSON spec and the collector's file exporter write them."""
    data = MessageToDict(encode_spans(spans))
    if hex_ids:
        for resource in data["resourceSpans"]:
            for scope in resource["scopeSpans"]:
                for span in scope["spans"]:
                    for key in ("traceId", "spanId", "parentSpanId"):
                        if key in span:
                            span[key] = base64.b64decode(span[key]).hex()
    return json.loads(json.dumps(data))


# ---------------------------------------------------------------------------
# Acceptance: the support agent
# ---------------------------------------------------------------------------


@CONVENTIONS
class TestSupportAgent:
    def test_spans_give_the_recorded_traces_and_identical_candidates(
        self, export: Exporter
    ) -> None:
        inputs = TRAINING + HELD_OUT
        spans = export(support_graph(_llm()), [(i, None) for i in inputs])
        graph = support_graph(_llm())
        recorded = [record_trace(graph, i) for i in inputs]

        imported = traces_from_otel(spans)

        _same_traces(imported, recorded)
        n = len(TRAINING)
        assert distill_actions(imported[:n]) == distill_actions(recorded[:n])
        candidates = distill_actions(recorded[:n])
        assert replay_fidelity(candidates, imported[n:]) == replay_fidelity(
            candidates, recorded[n:]
        )

    @pytest.mark.parametrize("hex_ids", [False, True], ids=["base64", "hex"])
    def test_otlp_json_gives_the_same_traces(
        self, export: Exporter, hex_ids: bool
    ) -> None:
        spans = export(support_graph(_llm()), [(i, None) for i in TRAINING])

        from_json = traces_from_otel(_otlp_json(spans, hex_ids=hex_ids))
        assert from_json == traces_from_otel(spans)
        # A list of OTLP span objects works as well as a whole export.
        span_dicts = [
            span
            for resource in _otlp_json(spans, hex_ids=hex_ids)["resourceSpans"]
            for scope in resource["scopeSpans"]
            for span in scope["spans"]
        ]
        assert traces_from_otel(span_dicts) == from_json

    def test_every_step_names_its_span(self, export: Exporter) -> None:
        spans = export(support_graph(_llm()), [(TRAINING[0], None)])
        ids = {format(s.context.span_id, "016x"): s for s in spans}

        (trace,) = traces_from_otel(spans)

        assert ids[trace.run_id].parent is None
        assert [ids[s.run_id].name for s in trace.steps] == [
            s.node for s in trace.steps
        ]

    def test_keys_keep_only_the_named_state_keys(self, export: Exporter) -> None:
        spans = export(support_graph(_llm()), [(i, None) for i in TRAINING])
        keys = {"ticket", "category", "refunded", "resolved", "replied"}
        for trace in traces_from_otel(spans, keys=keys):
            assert set(trace.final) <= keys
            for step in trace.steps:
                assert set(step.before) <= keys and set(step.update) <= keys


# ---------------------------------------------------------------------------
# Graph shapes
# ---------------------------------------------------------------------------


@CONVENTIONS
class TestGraphShapes:
    def test_parallel_supersteps_sends_and_a_subgraph(self, export: Exporter) -> None:
        spans = export(fan_graph(), [({"ticket": "refund"}, None)])
        recorded = record_trace(fan_graph(), {"ticket": "refund"})

        (imported,) = traces_from_otel(spans)

        _same_traces([imported], [recorded])

    def test_a_failing_node(self, export: Exporter) -> None:
        def build() -> Any:
            g = StateGraph(Fan)
            g.add_node("classify", lambda s: {"category": "billing", "log": ["c"]})
            g.add_node("boom", _boom)
            g.add_edge(START, "classify")
            g.add_edge("classify", "boom")
            return g.compile()

        spans = export(build(), [({"ticket": "x"}, None)])
        recorded = record_trace(build(), {"ticket": "x"})

        (imported,) = traces_from_otel(spans)

        _same_traces([imported], [recorded])
        assert imported.error == "RuntimeError: kaput"

    def test_an_interrupted_thread(self, export: Exporter) -> None:
        config = {"configurable": {"thread_id": "t"}}
        graph = fan_graph(approve=True, checkpointer=InMemorySaver())
        spans = export(
            graph, [({"ticket": "refund"}, config), (Command(resume=True), config)]
        )
        graph = fan_graph(approve=True, checkpointer=InMemorySaver())
        recorded = [
            record_trace(graph, {"ticket": "refund"}, config),
            record_trace(graph, Command(resume=True), config),
        ]

        imported = traces_from_otel(spans)

        _same_traces(imported, recorded)


# ---------------------------------------------------------------------------
# OpenInference's bare values
# ---------------------------------------------------------------------------


def test_a_bare_value_that_changed_nothing_is_reported(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The node writes the value the state already holds: no later state
    # shows which key it wrote, so the update is unknown, and said so.
    g = StateGraph(Fan)
    g.add_node("classify", lambda s: {"category": "billing", "log": ["c"]})
    g.add_node("again", lambda s: {"category": "billing"})
    g.add_edge(START, "classify")
    g.add_edge("classify", "again")
    g.add_edge("again", END)
    spans = openinference_spans(g.compile(), [({"ticket": "x"}, None)])

    with caplog.at_level(logging.WARNING, logger="langgoap.distill"):
        (trace,) = traces_from_otel(spans)

    (again,) = [s for s in trace.steps if s.node == "again"]
    assert again.update == {}
    assert "again" in caplog.text and "bare value" in caplog.text


def test_spans_that_are_not_graph_runs_are_ignored() -> None:
    provider, exporter = _provider()
    with provider.get_tracer("test").start_as_current_span("unrelated"):
        pass
    assert traces_from_otel(exporter.get_finished_spans()) == []
