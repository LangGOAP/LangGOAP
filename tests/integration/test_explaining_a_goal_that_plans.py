"""``explain_no_plan`` tells the truth about a goal that does plan (#138).

It used to say "A* found no valid action ordering ... circular precondition
dependencies" for any goal its static checks passed, including goals
``plan()`` solves, and it rejected the plain ``dict`` start state that
``plan()`` accepts.
"""

from __future__ import annotations

from langgoap import ActionSpec, GoalSpec, explain_no_plan, plan
from langgoap.state import PlanningState

ACTIONS = [
    ActionSpec(name="a", effects={"x": True}),
    ActionSpec(name="b", preconditions={"x": True}, effects={"g": True}),
]
GOAL = GoalSpec(conditions={"g": True})


def test_a_goal_that_plans_is_reported_reachable_with_its_plan() -> None:
    found = plan({}, GOAL, ACTIONS)
    assert found is not None and found.action_names == ["a", "b"]

    explanation = explain_no_plan(PlanningState.from_dict({}), GOAL, ACTIONS)

    assert explanation.reachable_plan == ("a", "b")
    assert "reachable" in explanation.suggestion
    assert "['a', 'b']" in explanation.suggestion
    assert "circular" not in explanation.suggestion
    assert explanation.unreachable_conditions == ()
    assert explanation.missing_preconditions == ()


def test_a_plain_dict_start_state_is_accepted_as_plan_accepts_it() -> None:
    from_dict = explain_no_plan({}, GOAL, ACTIONS)
    from_state = explain_no_plan(PlanningState.from_dict({}), GOAL, ACTIONS)

    assert from_dict == from_state


def test_a_goal_already_met_says_so() -> None:
    explanation = explain_no_plan({"g": True}, GOAL, ACTIONS)

    assert explanation.reachable_plan == ()
    assert "already" in explanation.suggestion


def test_a_goal_with_no_static_cause_and_no_plan_keeps_the_ordering_advice() -> None:
    # Each action needs what the other produces: statically fine, no plan.
    deadlock = [
        ActionSpec(name="a0", preconditions={"y": True}, effects={"x": True}),
        ActionSpec(name="a1", preconditions={"x": True}, effects={"y": True}),
    ]
    goal = GoalSpec(conditions={"x": True})
    assert plan({}, goal, deadlock) is None

    explanation = explain_no_plan({}, goal, deadlock)

    assert explanation.reachable_plan is None
    # The search is bounded: the planner node calls this after its own search
    # failed, possibly on a time budget.
    assert "no valid action ordering within 1000 ms" in explanation.suggestion

    unbounded = explain_no_plan({}, goal, deadlock, search_budget_ms=None)
    assert unbounded.reachable_plan is None
    assert "no valid action ordering." in unbounded.suggestion


def test_the_documented_matching_rules_hold() -> None:
    """``docs/concepts``: a missing key is not ``False``, and ``1`` is not
    ``True`` (#157), while ``1.0`` is ``1``."""
    open_door = ActionSpec(
        name="open_door", preconditions={"locked": False}, effects={"open": True}
    )
    assert plan({}, GoalSpec(conditions={"open": True}), [open_door]) is None
    found = plan({"locked": False}, GoalSpec(conditions={"open": True}), [open_door])
    assert found is not None and found.action_names == ["open_door"]

    not_a_flag = plan({"g": 1}, GOAL, ACTIONS)
    assert not_a_flag is not None and not_a_flag.action_names == ["a", "b"]
    counted = plan({"n": 1.0}, GoalSpec(conditions={"n": 1}), ACTIONS)
    assert counted is not None and counted.action_names == []


def test_the_explanation_round_trips_with_its_plan() -> None:
    from langgoap.planner.explain import NoPlanExplanation

    explanation = explain_no_plan({}, GOAL, ACTIONS)

    assert NoPlanExplanation.from_dict(explanation.to_dict()) == explanation
