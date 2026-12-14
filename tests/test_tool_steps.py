"""``tool_steps`` on hand-built message traces: the cases a recorded agent
does not happen to show (#269)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from langchain_core.load import dumpd
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    ToolMessage,
    message_to_dict,
)

from langgoap.distill import (
    RESPOND,
    Trace,
    TraceStep,
    distill_tool_actions,
    render_catalog,
    tool_steps,
)


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _trace(*messages: BaseMessage, given: int = 1) -> Trace:
    """A trace whose first ``given`` messages were its input and each later
    message one step's update."""
    initial = {"messages": list(messages[:given])}
    steps = []
    history = list(messages[:given])
    for message in messages[given:]:
        node = "tools" if isinstance(message, ToolMessage) else "agent"
        steps.append(
            TraceStep(node, {"messages": list(history)}, {"messages": [message]})
        )
        history.append(message)
    return Trace(initial, tuple(steps), {"messages": history})


def _lookup(value: Any, *, result: str = "ok", user: str = "hello") -> Trace:
    return _trace(
        HumanMessage(user, id="h"),
        AIMessage("", tool_calls=[_call("find", {"q": "x"}, "c1")], id="a1"),
        ToolMessage(result, tool_call_id="c1", name="find"),
        AIMessage("", tool_calls=[_call("use", {"value": value}, "c2")], id="a2"),
        ToolMessage("done", tool_call_id="c2", name="use"),
    )


class TestSpecificity:
    @pytest.mark.parametrize(
        "value, result",
        [
            ("ord_12345", json.dumps({"id": "ord_12345"})),
            ("a.b@example.com", json.dumps({"email": "A.B@example.com"})),
            (158.89, json.dumps({"amount": 158.89})),
            (40213, json.dumps({"n": 40213})),
            ("no longer needed", "the reason was no longer needed, noted"),
        ],
    )
    def test_specific_values_are_matched(self, value: Any, result: str) -> None:
        step = tool_steps(_lookup(value, result=result))[1]
        assert [s.source for s in step.sources] == ["find"]

    @pytest.mark.parametrize(
        "value, result",
        [
            ("yes", json.dumps({"answer": "yes"})),
            (1, json.dumps({"n": 1})),
            (250, json.dumps({"n": 250})),
            (2.0, json.dumps({"n": 2.0})),
            (True, json.dumps({"ok": True})),
            (None, json.dumps({"v": None})),
            ("pending", json.dumps({"status": "pending"})),
        ],
    )
    def test_common_values_never_match(self, value: Any, result: str) -> None:
        assert tool_steps(_lookup(value, result=result))[1].sources == ()

    def test_a_value_inside_a_longer_token_does_not_match(self) -> None:
        trace = _lookup("ord_12345", result="see ord_123456 and xord_12345")
        assert tool_steps(trace)[1].sources == ()

    def test_user_text_matches_whole_tokens(self) -> None:
        trace = _lookup("ord_12345", user="My order is ord_12345.")
        step = tool_steps(trace)[1]
        assert [(s.source, s.position) for s in step.sources] == [("user", 0)]


class TestErrors:
    @pytest.mark.parametrize(
        "content, error, kind",
        [
            (
                "Error: ValueError('User not found')\n Please fix your mistakes.",
                "ValueError: User not found",
                "not_found",
            ),
            (
                "Error: ValueError('Non-pending order cannot be cancelled')",
                "ValueError: Non-pending order cannot be cancelled",
                "refused",
            ),
            (
                "Error: ValueError('Invalid reason')",
                "ValueError: Invalid reason",
                "validation",
            ),
            ("Error: TimeoutError('read')", "TimeoutError: read", "transient"),
            (
                "Error: ValueError('Cannot find order')",
                "ValueError: Cannot find order",
                "not_found",
            ),
            (
                "Error: ValueError('Product unavailable in that size')",
                "ValueError: Product unavailable in that size",
                "error",
            ),
            ("Error: RuntimeError('kaput')", "RuntimeError: kaput", "error"),
            ("Error: the service said no", "the service said no", "error"),
        ],
    )
    def test_error_results_are_classified(
        self, content: str, error: str, kind: str
    ) -> None:
        trace = _trace(
            HumanMessage("hi", id="h"),
            AIMessage("", tool_calls=[_call("t", {}, "c")], id="a"),
            ToolMessage(content, tool_call_id="c", name="t", status="error"),
        )
        (step,) = tool_steps(trace)
        assert (step.error, step.error_kind, step.result) == (error, kind, None)

    def test_an_error_status_without_the_prefix_is_an_error(self) -> None:
        trace = _trace(
            HumanMessage("hi", id="h"),
            AIMessage("", tool_calls=[_call("t", {}, "c")], id="a"),
            ToolMessage("quota exceeded", tool_call_id="c", name="t", status="error"),
        )
        (step,) = tool_steps(trace)
        assert step.error == "quota exceeded"

    def test_a_call_without_a_result_has_none(self) -> None:
        # The run ended before the tool answered.
        trace = _trace(
            HumanMessage("hi", id="h"),
            AIMessage("", tool_calls=[_call("t", {"a": 1}, "c")], id="a"),
        )
        (step,) = tool_steps(trace)
        assert (step.result, step.error) == (None, None)


def _conversation() -> list[BaseMessage]:
    return [
        HumanMessage("I am user_0042", id="h"),
        AIMessage("", tool_calls=[_call("get", {"user_id": "user_0042"}, "c")], id="a"),
        ToolMessage(json.dumps({"orders": ["#W123456"]}), tool_call_id="c", name="get"),
        AIMessage([{"type": "text", "text": "You have #W123456."}], id="b"),
    ]


class TestMessagesWithoutIds:
    def test_calls_in_messages_with_the_same_text_stay_apart(self) -> None:
        """A model's tool-calling messages are usually all empty text."""
        messages = [
            HumanMessage("cancel my order"),
            AIMessage(
                "", tool_calls=[{"name": "lookup", "args": {"order": "1"}, "id": "c0"}]
            ),
            ToolMessage("pending", tool_call_id="c0"),
            AIMessage(
                "", tool_calls=[{"name": "cancel", "args": {"order": "1"}, "id": "c1"}]
            ),
            ToolMessage("cancelled", tool_call_id="c1"),
        ]
        trace = Trace({}, (TraceStep("agent", {}, {"messages": messages}),), {})
        steps = tool_steps(trace, respond=None)
        assert [(s.tool, s.result) for s in steps] == [
            ("lookup", "pending"),
            ("cancel", "cancelled"),
        ]

    def test_a_message_seen_twice_is_still_one_message(self) -> None:
        call = AIMessage("", tool_calls=[{"name": "lookup", "args": {}, "id": "c0"}])
        result = ToolMessage("pending", tool_call_id="c0")
        trace = Trace(
            {},
            (
                TraceStep("agent", {}, {"messages": [call]}),
                TraceStep("tools", {"messages": [call]}, {"messages": [result]}),
            ),
            {},
        )
        assert [s.tool for s in tool_steps(trace, respond=None)] == ["lookup"]


class TestMessageForms:
    @pytest.mark.parametrize(
        "encode",
        [
            lambda m: m.model_dump(),  # LangSmith's run JSON
            message_to_dict,  # OpenInference
            dumpd,  # LangChain's serialized form
        ],
        ids=["langsmith", "openinference", "dumpd"],
    )
    def test_serialized_messages_read_as_objects(self, encode: Any) -> None:
        expected = tool_steps(_trace(*_conversation()))
        encoded = [encode(m) for m in _conversation()]
        trace = Trace(
            {"messages": encoded[:1]},
            tuple(
                TraceStep("n", {"messages": encoded[:i]}, {"messages": [m]})
                for i, m in enumerate(encoded[1:], start=1)
            ),
            {"messages": encoded},
        )
        assert tool_steps(trace) == expected

    def test_content_blocks_are_read_as_text(self) -> None:
        answer = tool_steps(_trace(*_conversation()))[-1]
        assert (answer.tool, answer.result) == (RESPOND, "You have #W123456.")

    def test_a_custom_respond_name_and_messages_key(self) -> None:
        messages = _conversation()
        trace = Trace(
            {"chat": messages[:1]},
            tuple(
                TraceStep("n", {"chat": messages[:i]}, {"chat": [m]})
                for i, m in enumerate(messages[1:], start=1)
            ),
            {"chat": messages},
        )
        steps = tool_steps(trace, messages="chat", respond="answer")
        assert [s.tool for s in steps] == ["get", "answer"]

    def test_a_trace_without_messages_has_no_steps(self) -> None:
        trace = Trace({"x": 1}, (TraceStep("n", {"x": 1}, {"x": 2}),), {"x": 2})
        assert tool_steps(trace) == ()
        assert distill_tool_actions([trace]) == []


class TestDependencies:
    def test_a_source_counts_once_per_call_whatever_field_matched(self) -> None:
        traces = []
        for i, field_name in enumerate(["id", "previous_id"]):
            traces.append(
                _trace(
                    HumanMessage("hi", id=f"h{i}"),
                    AIMessage("", tool_calls=[_call("find", {}, f"f{i}")], id=f"a{i}"),
                    ToolMessage(
                        json.dumps({field_name: f"ord_1000{i}"}),
                        tool_call_id=f"f{i}",
                        name="find",
                    ),
                    AIMessage(
                        "",
                        tool_calls=[_call("use", {"order": f"ord_1000{i}"}, f"u{i}")],
                        id=f"b{i}",
                    ),
                )
            )
        use = distill_tool_actions(traces)[1]
        assert use.tool is not None
        (dependency,) = use.tool.dependencies
        assert (dependency.observed, dependency.calls, dependency.always) == (
            2,
            2,
            True,
        )
        assert dependency.field in {"id", "previous_id"}


class TestCatalog:
    def test_evidence_without_a_contract(self) -> None:
        candidates = distill_tool_actions([_trace(*_conversation())])
        source = render_catalog(candidates)
        assert "arguments seen: user_id" in source
        assert "user_id <- user (1/1)" in source
        assert "results: {orders} 1" in source
