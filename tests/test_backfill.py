"""backfill: facts hold from the start until first observed (#271)."""

from __future__ import annotations

from langgoap.distill import Trace, TraceStep, backfill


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
