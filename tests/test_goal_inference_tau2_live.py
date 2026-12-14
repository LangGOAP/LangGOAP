"""Offline checks for the preregistered live τ² scorer."""

from __future__ import annotations

import json

from examples.tutorials.tutorial_examples.goal_inference_tau2_live import (
    PREREGISTRATION,
    _changed,
    _score,
    _TaskRun,
)
from langgoap.distill import ActionCandidate, Trace
from langgoap.goal_inference import GoalCandidate, GoalReport


def test_preregistration_pins_twenty_distinct_tasks_and_source() -> None:
    prereg = json.loads(PREREGISTRATION.read_text())
    ids = prereg["sampling"]["task_ids"]
    assert len(ids) == len(set(ids)) == 20
    assert prereg["source"]["commit"] == "fc0055dc4e0a316c3f83133267fbd6faaa770992"
    assert prereg["source"]["tasks_blob"] == "e95a9f898b2d1f6568ea8faec78edc3767ce747d"
    assert (
        prereg["source"]["database_blob"] == "4d67b03b2d39ade5a7ab6facb2edd7ab3e013d48"
    )
    assert prereg["sampling"]["state_changing_reference_tasks"] == 15
    assert prereg["sampling"]["no_change_or_handoff_reference_tasks"] == 5


def test_unscoreable_reference_facts_stay_in_the_recall_denominator() -> None:
    runs = [
        _TaskRun(
            task_id="first",
            reference={"order_status[#1]": "cancelled", "order_reason[#1]": "done"},
            observed={},
            executed={"order_status[#1]": "cancelled", "order_reason[#1]": "done"},
            trace=Trace({}, (), {}),
            status="completed",
            error=None,
            cost_usd=0.0,
            user_cost_usd=0.0,
            tau2_reward=1.0,
        ),
        _TaskRun(
            task_id="unscoreable",
            reference={"order_status[#2]": "cancelled"},
            observed={},
            executed={},
            trace=Trace({}, (), {}, error="no trace"),
            status="unscoreable",
            error="no trace",
            cost_usd=0.0,
            user_cost_usd=0.0,
            tau2_reward=None,
        ),
    ]
    goal = GoalCandidate(
        conditions={"order_status[#1]": "cancelled", "order_reason[#1]": "done"},
        support=(0,),
        plannable=1.0,
    )

    aggregate, _ = _score(runs, GoalReport((goal,), (), ()))

    assert aggregate["hits"] == 2
    assert aggregate["reference_target_count"] == 3
    assert aggregate["recall"] == 2 / 3
    assert aggregate["unscoreable_task_ids"] == ["unscoreable"]


def test_inferred_goal_on_no_change_task_fails_acceptance() -> None:
    run = _TaskRun(
        task_id="no-change",
        reference={},
        observed={},
        executed={},
        trace=Trace({}, (), {}),
        status="completed",
        error=None,
        cost_usd=0.0,
        user_cost_usd=0.0,
        tau2_reward=1.0,
    )
    goal = GoalCandidate(conditions={"order_status[#1]": "cancelled"}, support=(0,))

    aggregate, _ = _score([run], GoalReport((goal,), (), ()))

    assert aggregate["no_change_goal_task_ids"] == ["no-change"]
    assert aggregate["pass"] is False


def test_reference_fields_missing_from_catalog_remain_visible() -> None:
    run = _TaskRun(
        task_id="refund",
        reference={"order_status[#1]": "returned", "payment_history[#1]": "refund"},
        observed={},
        executed={},
        trace=Trace({}, (), {}),
        status="completed",
        error=None,
        cost_usd=0.0,
        user_cost_usd=0.0,
        tau2_reward=1.0,
    )
    catalog = [ActionCandidate("return_order", {}, {"order_status[#1]": "returned"})]

    _, rows = _score([run], GoalReport((), (), ()), catalog)

    assert rows[0]["reference_target_outside_catalog"] == {
        "payment_history[#1]": "refund"
    }


def test_state_deletions_are_counted_as_reference_changes() -> None:
    assert _changed({"order_note[#1]": "old"}, {}) == {"order_note[#1]": None}


def test_unscoreable_task_counts_as_a_miss_in_the_twenty_task_denominator() -> None:
    runs = [
        _TaskRun(
            task_id=str(index),
            reference={f"order_status[#{index}]": "cancelled"},
            observed={},
            executed={},
            trace=(
                Trace({}, (), {}, error="run failed")
                if index == 19
                else Trace({}, (), {})
            ),
            status="unscoreable" if index == 19 else "completed",
            error="run failed" if index == 19 else None,
            cost_usd=0.0,
            user_cost_usd=0.0,
            tau2_reward=None,
        )
        for index in range(20)
    ]
    goals = tuple(
        GoalCandidate(
            conditions={f"order_status[#{index}]": "cancelled"},
            support=(index,),
            plannable=1.0,
        )
        for index in range(19)
    )

    aggregate, _ = _score(runs, GoalReport(goals, (), ()))

    assert aggregate["precision"] == 1.0
    assert aggregate["recall"] == 0.95
    assert aggregate["scoreable_task_count"] == 19
    assert aggregate["pass"] is True
