"""backfill: facts hold from the start until first observed (#271)."""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from langgoap.distill import (
    Trace,
    TraceStep,
    backfill,
    distill_actions,
    observed_records,
)
from langgoap.goal_inference import infer_goals


def test_a_fact_first_seen_later_held_from_the_start() -> None:
    seen = {"status[#1]": "pending"}
    trace = Trace(
        {},
        (
            TraceStep("lookup", {}, seen),
            TraceStep("cancel", seen, {"status[#1]": "cancelled"}),
        ),
        {"status[#1]": "cancelled"},
    )
    filled = backfill(trace)
    assert filled.initial == {"status[#1]": "pending"}
    assert filled.steps[0].before == {"status[#1]": "pending"}
    # A lookup that only shows what held is no change.
    assert filled.steps[0].update == {}
    assert filled.steps[1].before == {"status[#1]": "pending"}
    assert filled.steps[1].update == {"status[#1]": "cancelled"}
    assert filled.final == {"status[#1]": "cancelled"}


def test_known_values_and_other_fields_are_kept() -> None:
    trace = Trace(
        {"a": 1},
        (TraceStep("s", {"a": 1}, {"b": 2}, error="boom", args={"x": 1}),),
        {"a": 1, "b": 2},
    )
    filled = backfill(trace)
    assert filled.initial == {"a": 1, "b": 2}
    (step,) = filled.steps
    assert (step.error, dict(step.args), step.update) == ("boom", {"x": 1}, {})


def test_a_fact_first_seen_in_the_final_state_is_back_filled() -> None:
    trace = Trace({}, (), {"c": 3})
    assert backfill(trace).initial == {"c": 3}


# ---------------------------------------------------------------------------
# observed_records (#299)
# ---------------------------------------------------------------------------


def _turn(*calls: tuple[str, dict, object], prefix: str = "") -> Trace:
    """One recorded turn: the model calls each tool, the tool answers (a
    string result is sent as is, so ``"Error: ..."`` is a failed call)."""
    messages: list = [HumanMessage("cancel my order", id=f"{prefix}u")]
    for i, (tool, args, result) in enumerate(calls):
        call = {"name": tool, "args": args, "id": f"{prefix}c{i}"}
        text = result if isinstance(result, str) else json.dumps(result)
        messages.append(AIMessage("", tool_calls=[call], id=f"{prefix}a{i}"))
        messages.append(ToolMessage(text, tool_call_id=call["id"], id=f"{prefix}t{i}"))
    messages.append(AIMessage("done", id=f"{prefix}end"))
    start = {"messages": messages[:1]}
    step = TraceStep("agent", start, {"messages": messages[1:]})
    return Trace(start, (step,), {"messages": messages})


PENDING = {"order_id": "#1", "status": "pending", "items": ["a"]}
CANCELLED = {**PENDING, "status": "cancelled", "cancel_reason": "no longer needed"}


class TestObservedRecords:
    def test_a_field_a_record_lacked_was_observed_absent(self) -> None:
        trace = observed_records(
            [_turn(("get_order", {"order_id": "#1"}, PENDING),
                   ("cancel", {"order_id": "#1"}, CANCELLED))],
            records={"order": "order_id"},
        )  # fmt: skip
        lookup, cancel = trace.steps
        assert lookup.update == {
            "order_status[#1]": "pending",
            "order_items[#1]": '["a"]',
            "order_cancel_reason[#1]": None,
        }
        assert dict(cancel.args) == {"order_id": "#1"}
        assert cancel.update == {
            "order_status[#1]": "cancelled",
            "order_cancel_reason[#1]": "no longer needed",
        }

    def test_backfill_then_keeps_a_field_the_write_added(self) -> None:
        trace = backfill(
            observed_records(
                [_turn(("get_order", {"order_id": "#1"}, PENDING),
                       ("cancel", {"order_id": "#1"}, CANCELLED))],
                records={"order": "order_id"},
            )
        )  # fmt: skip
        assert trace.initial["order_cancel_reason[#1]"] is None
        assert trace.steps[0].update == {}
        assert trace.final["order_cancel_reason[#1]"] == "no longer needed"

    def test_turns_of_one_conversation_make_one_trace(self) -> None:
        first = _turn(("get_order", {"order_id": "#1"}, PENDING))
        second = _turn(("cancel", {"order_id": "#1"}, CANCELLED), prefix="b")
        trace = observed_records([first, second], records={"order": "order_id"})
        assert [s.node for s in trace.steps] == ["get_order", "cancel"]

    def test_a_failed_call_observes_nothing(self) -> None:
        turn = _turn(("cancel", {"order_id": "#1"}, "Error: ValueError: nope"))
        (step,) = observed_records([turn], records={"order": "order_id"}).steps
        assert step.error is not None and step.update == {}

    def test_records_in_a_list_are_each_observed(self) -> None:
        turn = _turn(("list_orders", {}, [PENDING, {**PENDING, "order_id": "#2"}]))
        (step,) = observed_records([turn], records={"order": "order_id"}).steps
        assert {"order_status[#1]", "order_status[#2]"} <= set(step.update)

    def test_a_declared_schema_marks_fields_never_seen(self) -> None:
        turn = _turn(("get_order", {"order_id": "#1"}, PENDING))
        (step,) = observed_records(
            [turn], records={"order": "order_id"},
            schema={"order": ["status", "refund"]},
        ).steps  # fmt: skip
        assert step.update["order_refund[#1]"] is None


class TestUnmodelled:
    def test_achievements_outside_the_catalog_are_kept(self) -> None:
        def run(entity: str) -> Trace:
            before = {f"s[{entity}]": "pending", f"h[{entity}]": "[]"}
            after = {f"s[{entity}]": "cancelled", f"h[{entity}]": f"[refund {entity}]"}
            return Trace(
                before, (TraceStep("cancel", before, after),), {**before, **after}
            )

        traces = [run("1"), run("1")]
        report = infer_goals(
            traces, candidates=distill_actions(traces, facts=["s[1]"]), min_support=1
        )
        (goal,) = report.goals
        assert goal.conditions == {"s[1]": "cancelled"}
        assert goal.unmodelled == {"h[1]": "[refund 1]"}
