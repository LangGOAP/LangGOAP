"""Infer goals from traces (#271): a synthetic support graph, three goals.

The graph routes a request to one of three jobs: cancel an order, refund
it, or change the shipping address.  Each needs a login, which the user
may already have, so ``logged_in`` changes in some runs and not others:
a side effect, not part of any goal.  Some cancellations fail on a
shipped order after logging in; those failed runs achieved
``logged_in == True`` too, which is how they reject it as a goal.
"""

from __future__ import annotations

from typing import Any, TypedDict

import pytest
from langgraph.graph import END, START, StateGraph

from langgoap import GoalSpec
from langgoap.distill import Trace, distill_actions, record_trace
from langgoap.goal_inference import GoalCandidate, infer_goals


class Support(TypedDict, total=False):
    request: str
    shipped: bool
    logged_in: bool
    order_status: str
    refunded: bool
    address_updated: bool


def _login(state: Support) -> dict[str, Any]:
    return {"logged_in": True}


def _look_up(state: Support) -> dict[str, Any]:
    return {"order_status": "shipped" if state.get("shipped") else "pending"}


def _cancel(state: Support) -> dict[str, Any]:
    if state["order_status"] != "pending":
        raise ValueError("Error: cannot cancel a shipped order")
    return {"order_status": "cancelled"}


def _refund(state: Support) -> dict[str, Any]:
    return {"refunded": True}


def _update_address(state: Support) -> dict[str, Any]:
    return {"address_updated": True}


def _first(state: Support) -> str:
    return "look_up" if state.get("logged_in") else "login"


def _job(state: Support) -> str:
    return {"cancel": "look_up", "refund": "look_up", "address": "update_address"}[
        state["request"]
    ]


def _after_look_up(state: Support) -> str:
    return "cancel" if state["request"] == "cancel" else "refund"


def build() -> Any:
    g = StateGraph(Support)
    g.add_node("login", _login)
    g.add_node("look_up", _look_up)
    g.add_node("cancel", _cancel)
    g.add_node("refund", _refund)
    g.add_node("update_address", _update_address)
    g.add_conditional_edges(
        START,
        lambda s: _job(s) if s.get("logged_in") else "login",
        ["login", "look_up", "update_address"],
    )
    g.add_conditional_edges("login", _job, ["look_up", "update_address"])
    g.add_conditional_edges("look_up", _after_look_up, ["cancel", "refund"])
    for node in ("cancel", "refund", "update_address"):
        g.add_edge(node, END)
    return g.compile()


START_STATE = {
    "logged_in": False,
    "order_status": "unknown",
    "refunded": False,
    "address_updated": False,
}

#: Each job three times, twice from logged out.  One refund is of a
#: shipped order, so the order's status is not part of the refund goal.
RUNS = [
    {
        **START_STATE,
        "request": request,
        "logged_in": logged_in,
        "shipped": request == "refund" and logged_in,
    }
    for request in ("cancel", "refund", "address")
    for logged_in in (False, True, False)
]
#: Cancellations of a shipped order, from logged out: they fail.
FAILING = [{**START_STATE, "request": "cancel", "shipped": True} for _ in range(2)]

FACTS = ["logged_in", "order_status", "refunded", "address_updated"]


@pytest.fixture(scope="module")
def traces() -> list[Trace]:
    graph = build()
    return [record_trace(graph, start) for start in RUNS + FAILING]


@pytest.fixture(scope="module")
def report(traces: list[Trace]) -> Any:
    return infer_goals(traces, facts=FACTS)


def _conditions(goals: tuple[GoalCandidate, ...]) -> list[dict[str, Any]]:
    return sorted((g.conditions for g in goals), key=repr)


class TestRecovery:
    def test_the_three_goals_are_recovered_exactly(self, report: Any) -> None:
        assert _conditions(report.goals) == sorted(
            [
                {"order_status": "cancelled"},
                {"refunded": True},
                {"address_updated": True},
            ],
            key=repr,
        )
        assert report.unexplained == ()

    def test_each_goal_is_supported_by_its_runs(
        self, report: Any, traces: list[Trace]
    ) -> None:
        for goal in report.goals:
            assert len(goal.support) == 3
            for i in goal.support:
                final = traces[i].final
                assert all(final[k] == v for k, v in goal.conditions.items())

    def test_a_login_that_only_some_runs_needed_is_a_side_effect(
        self, report: Any
    ) -> None:
        for goal in report.goals:
            assert goal.side_effects[("logged_in", True)] == 2
        # A refund looks the order up; which status it finds varies.
        refund = next(g for g in report.goals if "refunded" in g.conditions)
        assert refund.side_effects == {
            ("logged_in", True): 2,
            ("order_status", "pending"): 2,
            ("order_status", "shipped"): 1,
        }

    def test_failed_runs_reject_a_goal_that_is_too_weak(
        self, report: Any, traces: list[Trace]
    ) -> None:
        """Every logged-out run, successful or not, logged in: without the
        failed runs, ``logged_in == True`` would explain six runs."""
        (weak,) = [g for g in report.rejected if g.conditions == {"logged_in": True}]
        failed = {i for i, t in enumerate(traces) if t.error is not None}
        assert set(weak.rejected_by) == failed and len(failed) == 2
        assert len(weak.support) == 6

    def test_without_failed_runs_the_weak_goal_wins(self, traces: list[Trace]) -> None:
        ok = [t for t in traces if t.error is None]
        goals = infer_goals(ok, facts=FACTS).goals
        assert {"logged_in": True} in [g.conditions for g in goals]

    def test_a_goal_is_a_goal_spec(self, report: Any) -> None:
        goal = next(g for g in report.goals if "refunded" in g.conditions)
        assert goal.goal == GoalSpec(conditions={"refunded": True})


class TestInversePlanning:
    def test_every_goal_is_plannable(self, traces: list[Trace]) -> None:
        catalog = distill_actions(traces, facts=FACTS)
        report = infer_goals(traces, candidates=catalog)
        assert _conditions(report.goals) == _conditions(
            infer_goals(traces, facts=FACTS).goals
        )
        assert [g.plannable for g in report.goals] == [1.0, 1.0, 1.0]

    def test_optimality_flags_a_step_the_catalog_does_not_need(
        self, traces: list[Trace]
    ) -> None:
        """The graph looks an order up before refunding it, but refunds ran
        on pending and shipped orders alike, so the induced catalog lets
        ``refund`` run without the lookup.  Against that catalog the lookup
        is a detour: the goal or the catalog is off, here the catalog."""
        catalog = distill_actions(traces, facts=FACTS)
        goals = {
            next(iter(g.conditions)): g
            for g in infer_goals(traces, candidates=catalog).goals
        }
        assert goals["order_status"].optimality == 1.0
        assert goals["address_updated"].optimality == 1.0
        # Logged out: login, refund (2) of login, look_up, refund (3);
        # logged in: refund (1) of look_up, refund (2).
        assert goals["refunded"].optimality == pytest.approx(
            (2 / 3 + 1 / 2 + 2 / 3) / 3
        )

    def test_a_detour_lowers_the_optimality(self, traces: list[Trace]) -> None:
        """A run that looked the order up before changing the address took
        a step the goal does not need."""
        catalog = distill_actions(traces, facts=FACTS)
        detour = Trace(
            {**START_STATE, "logged_in": True},
            (
                _step("look_up", {**START_STATE, "logged_in": True},
                      {"order_status": "pending"}),
                _step("update_address",
                      {**START_STATE, "logged_in": True, "order_status": "pending"},
                      {"address_updated": True}),
            ),  # fmt: skip
            {**START_STATE, "logged_in": True, "order_status": "pending",
             "address_updated": True},
        )  # fmt: skip
        report = infer_goals([*traces, detour], candidates=catalog)
        address = next(g for g in report.goals if "address_updated" in g.conditions)
        # Three runs at 1.0 (one step needed, one taken) and the detour at
        # 0.5 (one needed, two taken).
        assert address.optimality == pytest.approx((3 * 1.0 + 0.5) / 4)

    def test_without_a_catalog_there_are_no_planning_scores(self, report: Any) -> None:
        assert all(g.plannable is None and g.optimality is None for g in report.goals)


def _step(node: str, before: dict[str, Any], update: dict[str, Any]) -> Any:
    from langgoap.distill import TraceStep

    return TraceStep(node, before, update)
