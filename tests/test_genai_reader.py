"""``traces_from_genai`` on hand-built GenAI spans: the conventions' own
spellings and the cases the recorded dataset does not show."""

from __future__ import annotations

import json
from typing import Any

from langgoap.distill import (
    RESPOND,
    tool_steps,
    tools_from_genai,
    traces_from_genai,
)


def _span(
    messages: list[dict[str, Any]],
    output: list[dict[str, Any]] | None = None,
    *,
    trace: str = "t1",
    span: str = "s",
    start: str = "2026-01-01T00:00:00+00:00",
    status: int = 1,
    **attributes: Any,
) -> dict[str, Any]:
    attrs = {"gen_ai.input.messages": json.dumps(messages), **attributes}
    if output is not None:
        attrs["gen_ai.output.messages"] = json.dumps(output)
    return {
        "trace_id": trace,
        "span_id": span,
        "name": "chat",
        "start_time": start,
        "status": {"code": status, "message": "boom" if status == 2 else ""},
        "attributes": attrs,
    }


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "parts": [{"type": "text", "content": text}]}


def _call(name: str, arguments: Any, call_id: str, text: str = "") -> dict[str, Any]:
    parts: list[dict[str, Any]] = [{"type": "text", "content": text}] if text else []
    parts.append(
        {"type": "tool_call", "id": call_id, "name": name, "arguments": arguments}
    )
    return {"role": "assistant", "parts": parts}


def _response(call_id: str, response: Any) -> dict[str, Any]:
    return {
        "role": "tool",
        "parts": [{"type": "tool_call_response", "id": call_id, "response": response}],
    }


def _answer(text: str) -> dict[str, Any]:
    return {"role": "assistant", "parts": [{"type": "text", "content": text}]}


CONVERSATION = [
    _user("Where is order ord_40213?"),
    _call("lookup", '{"order": "ord_40213"}', "c1"),  # arguments as a JSON string
    _response("c1", {"order": "ord_40213", "carrier": "UPS-77810"}),
]


class TestConventions:
    def test_the_semantic_conventions_spellings(self) -> None:
        (trace,) = traces_from_genai(
            [_span(CONVERSATION, [_answer("It ships via UPS-77810.")])]
        )
        lookup, answer = tool_steps(trace)
        assert (lookup.tool, dict(lookup.args)) == ("lookup", {"order": "ord_40213"})
        assert lookup.result == {"order": "ord_40213", "carrier": "UPS-77810"}
        assert [(s.source, s.field) for s in lookup.sources] == [("user", None)]
        assert (answer.tool, answer.result) == (RESPOND, "It ships via UPS-77810.")

    def test_spans_without_genai_messages_are_ignored(self) -> None:
        other = {
            "trace_id": "t1",
            "span_id": "x",
            "name": "db",
            "attributes": {"db.system": "redis"},
        }
        assert traces_from_genai([other]) == []
        assert len(traces_from_genai([other, _span(CONVERSATION)])) == 1

    def test_a_to_json_span(self) -> None:
        span = _span(CONVERSATION)
        record = {
            "name": "chat",
            "context": {"trace_id": "0xabc", "span_id": "0x1"},
            "start_time": span["start_time"],
            "status": {"status_code": "UNSET"},
            "attributes": span["attributes"],
        }
        (trace,) = traces_from_genai([record])
        assert trace.run_id == "abc"
        assert [s.tool for s in tool_steps(trace)] == ["lookup"]


class TestConversations:
    def test_two_conversations_in_one_trace(self) -> None:
        agent = _span(CONVERSATION, span="a", start="2026-01-01T00:00:01+00:00")
        helper = _span(
            [
                _user("Summarize the carrier policy."),
                _call("search", {"q": "policy"}, "h1"),
            ],
            span="b",
            start="2026-01-01T00:00:02+00:00",
        )
        traces = traces_from_genai([helper, agent])
        assert [[s.tool for s in tool_steps(t)] for t in traces] == [
            ["lookup"],
            ["search"],
        ]

    def test_calls_are_merged_across_spans(self) -> None:
        first = _span(CONVERSATION[:1], [CONVERSATION[1]], span="a")
        # The next call repeats the reply with a placeholder text part.
        replayed = [
            CONVERSATION[0],
            _call("lookup", '{"order": "ord_40213"}', "c1", "(no content)"),
        ]
        second = _span(
            replayed + [CONVERSATION[2]],
            [_answer("Shipped.")],
            span="b",
            start="2026-01-01T00:00:05+00:00",
        )
        (trace,) = traces_from_genai([first, second])
        assert [s.tool for s in tool_steps(trace)] == ["lookup", RESPOND]

    def test_repeated_messages_keep_their_places(self) -> None:
        reminder = _user("<reminder>be brief</reminder>")
        messages = [
            _user("hi"),
            _call("a", {}, "c1"),
            _response("c1", "one"),
            reminder,
            _call("b", {}, "c2"),
            _response("c2", "two"),
            reminder,
            _call("c", {}, "c3"),
        ]
        partial = _span(messages[:5], span="p")
        whole = _span(messages, span="w", start="2026-01-01T00:00:09+00:00")
        (trace,) = traces_from_genai([whole, partial])
        assert [s.tool for s in tool_steps(trace)] == ["a", "b", "c"]
        assert [s.turn for s in tool_steps(trace)] == [0, 1, 2]

    def test_a_failed_model_call_is_a_failed_step(self) -> None:
        failed = _span(CONVERSATION, span="f", status=2)
        retried = _span(
            CONVERSATION,
            [_answer("Shipped.")],
            span="r",
            start="2026-01-01T00:00:03+00:00",
        )
        (trace,) = traces_from_genai([failed, retried])
        errors = [(s.node, s.error) for s in trace.steps if s.error]
        assert errors == [("model", "boom")]
        assert [s.tool for s in tool_steps(trace)] == ["lookup", RESPOND]


class TestToolDefinitions:
    def test_flat_and_nested_definitions(self) -> None:
        flat = {
            "type": "function",
            "name": "lookup",
            "description": "Find an order.",
            "parameters": {
                "type": "object",
                "properties": {"order": {"type": "string"}},
            },
        }
        nested = {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search.",
                "parameters": {"type": "object", "properties": {}},
            },
        }
        spans = [
            _span(
                CONVERSATION, **{"gen_ai.tool.definitions": json.dumps([flat, nested])}
            ),
            _span(
                CONVERSATION,
                span="2",
                **{"gen_ai.tool.definitions": json.dumps([flat])},
            ),
        ]
        tools = tools_from_genai(spans)
        assert [t["name"] for t in tools] == ["lookup", "search"]
        assert tools[0]["description"] == "Find an order."
        assert set(tools[0]["parameters"]["properties"]) == {"order"}


class TestMatching:
    def test_a_value_inside_a_text_field_matches(self) -> None:
        messages = [
            _user("hi"),
            _call("message", {"content": "Your order?"}, "c1"),
            _response("c1", {"sender": "user", "message": "It is ord_40213, thanks."}),
            _call("lookup", {"order": "ord_40213"}, "c2"),
        ]
        (trace,) = traces_from_genai([_span(messages)])
        lookup = tool_steps(trace)[1]
        assert [(s.source, s.field) for s in lookup.sources] == [("message", "message")]

    def test_an_mcp_transport_error(self) -> None:
        messages = [
            _user("hi"),
            _call("lookup", {}, "c1"),
            _response("c1", "MCP error -32000: Connection closed"),
        ]
        (trace,) = traces_from_genai([_span(messages)])
        (step,) = tool_steps(trace)
        assert (step.error, step.error_kind) == (
            "MCP error -32000: Connection closed",
            "transient",
        )


class TestUserTools:
    def test_without_user_tools_harness_text_counts_as_turns(self) -> None:
        messages = [
            _user("Context: help the customer."),
            _call("message", {"content": "How can I help?"}, "m1"),
            _response("m1", {"sender": "user", "message": "Find ord_40213."}),
            _user("<reminder>be brief</reminder>"),
            _call("lookup", {"order": "ord_40213"}, "c1"),
        ]
        (trace,) = traces_from_genai([_span(messages)])
        plain = tool_steps(trace)
        assert [s.tool for s in plain] == ["message", "lookup"]
        assert plain[1].turn == 1  # the reminder
        channel = tool_steps(trace, user_tools={"message"})
        assert [(s.tool, s.result) for s in channel][:1] == [
            (RESPOND, "How can I help?")
        ]
        lookup = channel[1]
        assert lookup.turn == 1  # the customer's reply, not the reminder
        assert [(s.source, s.field) for s in lookup.sources] == [("user", "message")]
