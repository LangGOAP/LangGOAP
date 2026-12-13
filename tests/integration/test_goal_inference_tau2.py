"""Goals recovered from a ReAct agent's τ²-bench retail runs (#271).

The subject is the tutorial's ``create_react_agent`` over six τ²-bench
retail tools, its gpt-4o-mini calls recorded once and replayed.  Facts are
what the agent *saw*: the fields of every order and user a tool returned.
The target is τ²'s ground truth: the reference actions replayed on a fresh
database, diffed against the start.  The bars were pre-registered before
the first run (summarised on #271): precision and recall of recovered conditions
at least 0.90, no goal for a run that changed nothing, and every
recovered goal plannable with the distilled catalog.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from tutorial_examples.retail_support import (
    SCENARIOS,
    build_support_agent,
    load_db,
    replay_model,
    retail_tools,
    run_scenario,
)

from langgoap.distill import (
    Trace,
    backfill,
    distill_actions,
    observed_records,
    record_trace,
    tool_steps,
)
from langgoap.goal_inference import GoalReport, infer_goals

#: τ²-bench retail tasks 69 and 66 verbatim; ``return_mouse`` is adapted
#: from task 13 (the mouse only, refunded to PayPal), so its reference is
#: ours, written in τ²'s format.
REFERENCE: dict[str, list[tuple[str, dict[str, Any]]]] = {
    "cancel_laptop": [
        (
            "cancel_pending_order",
            {"order_id": "#W2417020", "reason": "no longer needed"},
        )
    ],
    "cancel_luggage": [
        (
            "cancel_pending_order",
            {"order_id": "#W3361211", "reason": "no longer needed"},
        )
    ],
    "order_status": [],
}

PRECISION_BAR = RECALL_BAR = 0.90


def _facts(result: Any) -> dict[str, Any]:
    """The fields of an order or user dict, keyed by entity."""
    if not isinstance(result, dict):
        return {}
    if "order_id" in result and "items" in result:
        kind, entity = "order", result["order_id"]
    elif "user_id" in result and "orders" in result:
        kind, entity = "user", result["user_id"]
    else:
        return {}
    return {
        f"{kind}_{field}[{entity}]": (
            json.dumps(value, sort_keys=True)
            if isinstance(value, (list, dict))
            else value
        )
        for field, value in result.items()
        if field not in ("order_id", "user_id")
    }


def _recorded(name: str) -> list[Trace]:
    """Raw LangGraph traces for one scenario, one trace per user turn."""
    agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
    return run_scenario(agent, name, run=record_trace)


def _return_reference(trace: Trace) -> list[tuple[str, dict[str, Any]]]:
    """``return_mouse``: the reference action, with the ids the database
    holds for Mia's gaming mouse and PayPal account."""
    db = load_db()
    user = db["users"]["mia_garcia_4516"]
    paypal = next(k for k in user["payment_methods"] if k.startswith("paypal"))
    for order_id in user["orders"]:
        order = db["orders"][order_id]
        mice = [i for i in order["items"] if "mouse" in i["name"].lower()]
        if mice and order["status"] == "delivered":
            return [
                (
                    "return_delivered_order_items",
                    {
                        "order_id": order_id,
                        "item_ids": [mice[0]["item_id"]],
                        "payment_method_id": paypal,
                    },
                )
            ]
    raise AssertionError("no delivered mouse in the fixture database")


def _full_target(actions: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    """All facts changed by reference actions, including database side effects."""
    before = load_db()
    db = load_db()
    tools = {t.name: t for t in retail_tools(db)}
    for name, args in actions:
        tools[name].invoke(args)
    changed: dict[str, Any] = {}
    for kind, table in (("order", "orders"), ("user", "users")):
        for entity, record in db[table].items():
            old = _facts(before[table][entity])
            for key, value in _facts(record).items():
                if old.get(key) != value:
                    changed[key] = value
    return changed


def _target(
    actions: list[tuple[str, dict[str, Any]]], seen: set[str]
) -> dict[str, Any]:
    """The pre-registered target projection: changed facts on observed entities."""
    return {
        key: value
        for key, value in _full_target(actions).items()
        if key.split("[")[1].rstrip("]") in seen
    }


def _executed_target(traces: list[Trace]) -> dict[str, Any]:
    """Replay successful writes from the recorded agent on a fresh database."""
    before = load_db()
    db = load_db()
    tools = {tool.name: tool for tool in retail_tools(db)}
    writes = {"cancel_pending_order", "return_delivered_order_items"}
    for trace in traces:
        for step in tool_steps(trace):
            if step.tool in writes and step.error is None:
                result = tools[step.tool].invoke(dict(step.args))
                assert result == step.result
    changed: dict[str, Any] = {}
    for kind, table in (("order", "orders"), ("user", "users")):
        for entity, record in db[table].items():
            old = _facts(before[table][entity])
            for key, value in _facts(record).items():
                if old.get(key) != value:
                    changed[key] = value
    return changed


@pytest.fixture(scope="module")
def raw_runs() -> dict[str, list[Trace]]:
    return {name: _recorded(name) for name in SCENARIOS}


@pytest.fixture(scope="module")
def runs(raw_runs: dict[str, list[Trace]]) -> dict[str, Trace]:
    return {
        name: backfill(
            observed_records(traces, records={"order": "order_id", "user": "user_id"})
        )
        for name, traces in raw_runs.items()
    }


@pytest.fixture(scope="module")
def report(runs: dict[str, Trace]) -> GoalReport:
    traces = list(runs.values())
    return infer_goals(traces, candidates=distill_actions(traces), min_support=1)


def _recovered(report: GoalReport, index: int) -> dict[str, Any]:
    goals = [g for g in report.goals if index in g.support]
    return dict(goals[0].conditions) if goals else {}


def _scores(
    runs: dict[str, Trace], report: GoalReport
) -> dict[str, tuple[int, int, int]]:
    names = list(runs)
    out = {}
    for name in ("return_mouse", "cancel_laptop", "cancel_luggage"):
        trace = runs[name]
        seen = {k.split("[")[1].rstrip("]") for k in trace.final}
        actions = REFERENCE.get(name) or _return_reference(trace)
        target = _target(actions, seen)
        got = _recovered(report, names.index(name))
        hits = sum(1 for k, v in got.items() if target.get(k, object()) == v)
        out[name] = (hits, len(got), len(target))
    return out


def test_recovered_conditions_against_the_ground_truth(
    runs: dict[str, Trace], report: GoalReport
) -> None:
    """The pre-registered H1 bars (0.90 each) are **missed**: precision
    0.857, recall 0.667 (first run, before #299: 1.000 and 0.333).

    * The one wrong condition is the agent's, not the inference's: in
      ``cancel_luggage`` the recorded agent passed the reason "ordered by
      mistake" (the user's words) where τ²'s reference says "no longer
      needed", and the goal reports what the run did.
    * The missed conditions are the refunds in ``payment_history``:
      distillation treats them as data, so they are reported as
      ``unmodelled`` instead of as goal conditions.
    """
    scores = _scores(runs, report)
    assert scores == {
        "return_mouse": (3, 3, 3),
        "cancel_laptop": (2, 2, 3),
        "cancel_luggage": (1, 2, 3),
    }
    hits = sum(h for h, _, _ in scores.values())
    precision = hits / sum(g for _, g, _ in scores.values())
    recall = hits / sum(t for _, _, t in scores.values())
    assert precision < PRECISION_BAR and recall < RECALL_BAR


def test_the_wrong_reason_is_what_the_agent_sent(
    runs: dict[str, Trace], report: GoalReport
) -> None:
    got = _recovered(report, list(runs).index("cancel_luggage"))
    assert got["order_cancel_reason[#W3361211]"] == "ordered by mistake"
    cancel = next(
        s
        for s in runs["cancel_luggage"].steps
        if s.node == "cancel_pending_order" and s.error is None
    )
    assert cancel.args["reason"] == "ordered by mistake"


def test_reference_mismatch_is_separated_from_agent_execution_accuracy(
    runs: dict[str, Trace],
    raw_runs: dict[str, list[Trace]],
    report: GoalReport,
) -> None:
    """Measure inference against executed outcomes as a diagnostic only.

    This must not replace the pre-registered τ² reference-action score above:
    an agent can execute a semantically wrong action consistently.
    """
    names = list(runs)
    hits = proposed = targets = 0
    for name in ("return_mouse", "cancel_laptop", "cancel_luggage"):
        index = names.index(name)
        trace = runs[name]
        seen = {key.split("[")[1].rstrip("]") for key in trace.final}
        actual = {
            key: value
            for key, value in _executed_target(raw_runs[name]).items()
            if key.split("[")[1].rstrip("]") in seen
        }
        got = _recovered(report, index)
        hits += sum(value == actual.get(key, object()) for key, value in got.items())
        proposed += len(got)
        targets += len(actual)

    assert (hits, proposed, targets) == (7, 7, 9)
    assert hits / proposed == 1.0
    assert hits / targets == pytest.approx(7 / 9)


def test_the_refunds_are_reported_as_unmodelled(
    runs: dict[str, Trace], report: GoalReport
) -> None:
    for name, order in (
        ("cancel_laptop", "#W2417020"),
        ("cancel_luggage", "#W3361211"),
    ):
        index = list(runs).index(name)
        (goal,) = [g for g in report.goals if index in g.support]
        history = json.loads(goal.unmodelled[f"order_payment_history[{order}]"])
        assert history[-1]["transaction_type"] == "refund"


def test_a_run_that_changed_nothing_has_no_goal(
    runs: dict[str, Trace], report: GoalReport
) -> None:
    index = list(runs).index("order_status")
    assert _recovered(report, index) == {}
    assert index in report.unexplained


def test_the_planner_reaches_every_recovered_goal(report: GoalReport) -> None:
    assert report.goals
    assert all(g.plannable == 1.0 for g in report.goals)


def test_the_cancellations_name_the_order_and_its_reason(
    runs: dict[str, Trace], report: GoalReport
) -> None:
    got = _recovered(report, list(runs).index("cancel_laptop"))
    assert got["order_status[#W2417020]"] == "cancelled"
    assert got["order_cancel_reason[#W2417020]"] == "no longer needed"


def test_full_reference_transitions_include_side_effects(
    runs: dict[str, Trace],
    raw_runs: dict[str, list[Trace]],
) -> None:
    """Score changed DB fields separately from inferred goals and τ² reward."""
    matched_fields = 0
    target_fields = 0
    for name in ("return_mouse", "cancel_laptop", "cancel_luggage"):
        trace = runs[name]
        actions = REFERENCE.get(name) or _return_reference(trace)
        action, arguments = actions[0]
        order_id = arguments["order_id"]
        if action == "cancel_pending_order":
            keys = {
                f"order_status[{order_id}]",
                f"order_cancel_reason[{order_id}]",
                f"order_payment_history[{order_id}]",
            }
        else:
            keys = {
                f"order_status[{order_id}]",
                f"order_return_items[{order_id}]",
                f"order_return_payment_method_id[{order_id}]",
            }
        target = _full_target(actions)
        assert set(target) == keys
        actual = _executed_target(raw_runs[name])
        assert set(actual) == keys
        matched_fields += sum(actual[key] == value for key, value in target.items())
        target_fields += len(target)
        if name != "cancel_luggage":
            assert actual == target
        else:
            reason_key = f"order_cancel_reason[{order_id}]"
            assert actual[reason_key] == "ordered by mistake"
            assert target[reason_key] == "no longer needed"
            assert {
                key: value for key, value in actual.items() if key != reason_key
            } == {key: value for key, value in target.items() if key != reason_key}
        # The simulator must retain the refund transition, even though it is
        # not a required planning condition in the pre-registered goal metric.
        if name.startswith("cancel_"):
            history = json.loads(target[f"order_payment_history[{order_id}]"])
            assert history[-1]["transaction_type"] == "refund"
    # Eight of nine changed fields match the reference end states. The sole
    # mismatch is the agent's cancellation reason on the luggage task. This
    # field-level score does not include τ²'s communication criterion.
    assert (matched_fields, target_fields) == (8, 9)
