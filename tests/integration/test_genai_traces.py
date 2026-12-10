"""Distil from OpenTelemetry GenAI spans of real agent runs.

Most agents, LangGraph or not, are traced at the model call: one span per
call, with the conversation so far in ``gen_ai.input.messages``, the
reply in ``gen_ai.output.messages`` and the tools in
``gen_ai.tool.definitions`` (the OpenTelemetry GenAI conventions).
``traces_from_genai`` reads those spans as one ``Trace`` per conversation,
so ``tool_steps`` and ``distill_tool_actions`` work on them unchanged.

The fixture is seven real τ²-bench retail conversations from the Exgentic
agent-llm-traces dataset (CDLA-Permissive-2.0; see
``tutorial_examples/data/README.md``): Claude Opus 4.5 and Gemini 3 Pro
driving the Claude Code harness against τ²'s retail tools over MCP.  The
expectations below were read off the raw spans, not off this reader.
"""

from __future__ import annotations

import gzip
import json
import random
from datetime import datetime
from typing import Any

import pytest
from google.protobuf.json_format import MessageToDict
from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import Status, StatusCode
from tutorial_examples.retail_support import DATA

from langgoap.distill import (
    RESPOND,
    Trace,
    distill_tool_actions,
    render_catalog,
    tool_steps,
    tools_from_genai,
    traces_from_genai,
)

FIXTURE = DATA / "exgentic_tau2_retail.json.gz"
#: τ²'s tools reach Claude Code through an MCP server named "environment".
MCP = "mcp__environment__"
#: The tool the agent talks to the customer through; replies are its results.
MESSAGE = MCP + "message"


@pytest.fixture(scope="module")
def dataset() -> list[dict[str, Any]]:
    with gzip.open(FIXTURE, "rt", encoding="utf-8") as f:
        return list(json.load(f)["traces"])


def _spans(dataset: list[dict[str, Any]], *sessions: str) -> list[dict[str, Any]]:
    return [
        span
        for row in dataset
        if not sessions or row["session_id"].endswith(sessions)
        for span in row["spans"]
    ]


def _trace(dataset: list[dict[str, Any]], session: str) -> Trace:
    (trace,) = traces_from_genai(_spans(dataset, session))
    return trace


def _tools(trace: Trace) -> list[str]:
    return [s.tool.removeprefix(MCP) for s in tool_steps(trace)]


# ---------------------------------------------------------------------------
# Conversations
# ---------------------------------------------------------------------------


class TestConversations:
    def test_one_trace_per_conversation(self, dataset: list[dict[str, Any]]) -> None:
        traces = traces_from_genai(_spans(dataset))
        # In order of their first model call.
        assert sorted(t.run_id for t in traces) == sorted(
            row["session_id"] for row in dataset
        )
        starts = [
            min(s["start_time"] for s in _spans(dataset, t.run_id)) for t in traces
        ]
        assert starts == sorted(starts)

    def test_span_order_does_not_matter(self, dataset: list[dict[str, Any]]) -> None:
        spans = _spans(dataset)
        shuffled = list(spans)
        random.Random(7).shuffle(shuffled)
        expected = [tool_steps(t) for t in traces_from_genai(spans)]
        assert [tool_steps(t) for t in traces_from_genai(shuffled)] == expected

    def test_the_calls_of_a_cancellation(self, dataset: list[dict[str, Any]]) -> None:
        trace = _trace(dataset, "5294f42f")
        assert _tools(trace) == [
            "message",
            "find_user_id_by_email",
            "get_user_details",
            "get_order_details",
            "get_order_details",
            "get_product_details",
            "message",
            "message",
            "cancel_pending_order",
            "message",
            RESPOND,
        ]
        cancel = next(
            s for s in tool_steps(trace) if s.tool.endswith("cancel_pending_order")
        )
        assert dict(cancel.args) == {
            "order_id": "#W8835847",
            "reason": "ordered by mistake",
        }
        assert cancel.result["status"] == "cancelled"

    def test_the_last_span_alone_holds_the_conversation(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        # Spans can be sampled away; each repeats the conversation so far.
        spans = _spans(dataset, "5294f42f")
        assert tool_steps(traces_from_genai(spans[-1:])[0]) == tool_steps(
            traces_from_genai(spans)[0]
        )

    def test_a_sampled_trace_reads_whole(self, dataset: list[dict[str, Any]]) -> None:
        # The fixture keeps only the first and last spans of this trace.
        trace = _trace(dataset, "b094a948")
        assert _tools(trace)[:3] == [
            "message",
            "find_user_id_by_name_zip",
            "get_user_details",
        ]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class TestErrors:
    def test_tau2_errors_are_classified(self, dataset: list[dict[str, Any]]) -> None:
        steps = tool_steps(_trace(dataset, "a54fa260"))
        failed = [
            (s.tool.removeprefix(MCP), s.error, s.error_kind) for s in steps if s.error
        ]
        assert failed[:2] == [
            ("find_user_id_by_email", "User not found", "not_found"),
            ("find_user_id_by_name_zip", "User not found", "not_found"),
        ]

    def test_a_refused_action(self, dataset: list[dict[str, Any]]) -> None:
        steps = tool_steps(_trace(dataset, "b094a948"))
        (refused,) = [s for s in steps if s.error_kind == "refused"]
        assert refused.error is not None
        assert refused.error.startswith("Non-delivered order cannot be")

    def test_a_closed_mcp_connection_is_transient(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        last_call = tool_steps(_trace(dataset, "5294f42f"))[-2]
        assert last_call.tool == MESSAGE
        assert last_call.error == "MCP error -32000: Connection closed"
        assert last_call.error_kind == "transient"


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


def _sources(trace: Trace, tool: str, nth: int = 0) -> set[tuple[str, str, str | None]]:
    step = [s for s in tool_steps(trace) if s.tool == MCP + tool][nth]
    return {
        (src.argument, src.source.removeprefix(MCP), src.field) for src in step.sources
    }


class TestProvenance:
    def test_what_the_customer_said_comes_through_the_message_tool(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        trace = _trace(dataset, "5294f42f")
        assert _sources(trace, "find_user_id_by_email") == {
            ("email", "message", "message")
        }

    def test_ids_come_from_earlier_results(self, dataset: list[dict[str, Any]]) -> None:
        trace = _trace(dataset, "5294f42f")
        assert _sources(trace, "get_user_details") == {
            ("user_id", "find_user_id_by_email", None)
        }
        assert ("order_id", "get_user_details", "orders[]") in _sources(
            trace, "get_order_details"
        )
        cancel = _sources(trace, "cancel_pending_order")
        assert ("order_id", "get_user_details", "orders[]") in cancel
        assert ("order_id", "get_order_details", "order_id") in cancel

    def test_an_exchange_draws_on_three_lookups(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        sources = _sources(
            _trace(dataset, "a54fa260"), "exchange_delivered_order_items"
        )
        by_argument: dict[str, set[str]] = {}
        for argument, source, _ in sources:
            by_argument.setdefault(argument, set()).add(source)
        assert "get_order_details" in by_argument["item_ids[]"]
        assert "get_product_details" in by_argument["new_item_ids[]"]
        assert "get_user_details" in by_argument["payment_method_id"]

    def test_a_lookup_before_authentication_shows(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        # Gemini looked both orders up at once, before finding the user:
        # their ids came from the customer's first message (which the
        # harness puts in the opening prompt), not from get_user_details,
        # and the user id then came from an order.
        trace = _trace(dataset, "a1a7bb8c")
        assert _tools(trace).index("get_order_details") < _tools(trace).index(
            "find_user_id_by_name_zip"
        )
        lookups = [s for s in tool_steps(trace) if s.tool == MCP + "get_order_details"]
        assert lookups[0].superstep == lookups[1].superstep
        assert {src.source for src in lookups[0].sources} == {"user"}
        assert ("user_id", "get_order_details", "user_id") in _sources(
            trace, "get_user_details"
        )


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


class TestCandidates:
    def test_tool_definitions_give_the_contract(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        tools = tools_from_genai(_spans(dataset, "5294f42f"))
        by_name = {t["name"]: t for t in tools}
        cancel = by_name[MCP + "cancel_pending_order"]
        assert cancel["description"].startswith("Cancel a pending order.")
        assert set(cancel["parameters"]["properties"]) == {"order_id", "reason"}

    def test_dependencies_across_models(self, dataset: list[dict[str, Any]]) -> None:
        spans = _spans(dataset)
        candidates = {
            c.name: c
            for c in distill_tool_actions(
                traces_from_genai(spans), tools=tools_from_genai(spans)
            )
        }
        lookups = candidates[MCP + "get_order_details"].tool
        assert lookups is not None
        from_user = {
            d.source: d for d in lookups.dependencies if d.argument == "order_id"
        }
        # Nearly always from the user's details; not when Gemini skipped
        # authentication.
        assert not from_user[MCP + "get_user_details"].always
        assert from_user[MCP + "get_user_details"].observed >= 10
        assert lookups.description is not None
        source = render_catalog(list(candidates.values()))
        assert "Cancel a pending order." in source
        assert "outcomes: ok" in source


# ---------------------------------------------------------------------------
# Span forms
# ---------------------------------------------------------------------------


def _sdk_spans(spans: list[dict[str, Any]]) -> list[ReadableSpan]:
    """The fixture's spans replayed through the OpenTelemetry SDK."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("fixture")
    with tracer.start_as_current_span("invoke_agent"):
        for span in spans:
            start = int(datetime.fromisoformat(span["start_time"]).timestamp() * 1e9)
            end = int(datetime.fromisoformat(span["end_time"]).timestamp() * 1e9)
            with tracer.start_as_current_span(
                span["name"], start_time=start, end_on_exit=False
            ) as s:
                s.set_attributes(span["attributes"])
                if span["status"]["code"] == 2:
                    s.set_status(Status(StatusCode.ERROR, span["status"]["message"]))
                s.end(end_time=end)
    provider.force_flush()
    return list(exporter.get_finished_spans())


class TestSpanForms:
    def test_sdk_spans_and_otlp_json(self, dataset: list[dict[str, Any]]) -> None:
        spans = _spans(dataset, "a54fa260")
        expected = tool_steps(traces_from_genai(spans)[0])
        sdk = _sdk_spans(spans)
        (from_sdk,) = traces_from_genai(sdk)
        assert tool_steps(from_sdk) == expected
        otlp = MessageToDict(encode_spans(sdk))
        (from_otlp,) = traces_from_genai(otlp)
        assert tool_steps(from_otlp) == expected


# ---------------------------------------------------------------------------
# The user channel (#282)
# ---------------------------------------------------------------------------


class TestUserChannel:
    """The harness's agent can only reach the customer through the message
    tool, whose results are the customer's replies."""

    def test_message_calls_are_responses(self, dataset: list[dict[str, Any]]) -> None:
        steps = tool_steps(_trace(dataset, "5294f42f"), user_tools=(MESSAGE,))
        assert [s.tool.removeprefix(MCP) for s in steps] == [
            RESPOND,
            "find_user_id_by_email",
            "get_user_details",
            "get_order_details",
            "get_order_details",
            "get_product_details",
            RESPOND,
            RESPOND,
            "cancel_pending_order",
            RESPOND,
            RESPOND,
        ]
        assert steps[0].result.startswith("Hello! I'd be happy to help")
        # The goodbye never arrived: the customer had hung up.
        assert steps[-2].error_kind == "transient"

    def test_what_the_customer_said_is_from_the_user(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        steps = tool_steps(_trace(dataset, "5294f42f"), user_tools=(MESSAGE,))
        find = next(s for s in steps if s.tool == MCP + "find_user_id_by_email")
        assert {(s.argument, s.source, s.field) for s in find.sources} == {
            ("email", "user", "message")
        }

    def test_turns_follow_the_customers_replies(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        steps = tool_steps(_trace(dataset, "5294f42f"), user_tools=(MESSAGE,))
        turns = {s.tool.removeprefix(MCP): s.turn for s in steps if s.tool != RESPOND}
        # Email given (turn 1); "cancel the whole order" (2); "I confirm" (3).
        assert turns["find_user_id_by_email"] == 1
        assert turns["cancel_pending_order"] == 3
        # Three replies, and the injected <system-reminder> user text
        # starts no turn of its own.
        assert max(s.turn for s in steps) == 3

    def test_candidates_fold_the_channel_into_responding(
        self, dataset: list[dict[str, Any]]
    ) -> None:
        spans = _spans(dataset)
        names = [
            c.name
            for c in distill_tool_actions(
                traces_from_genai(spans), user_tools=(MESSAGE,)
            )
        ]
        assert MESSAGE not in names
        assert RESPOND in names
