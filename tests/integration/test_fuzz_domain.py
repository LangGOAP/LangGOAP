"""Property-based domain fuzzing (#155).

``fuzz_domain(actions, goal, start, ...)`` replaces every ``execute`` with a
stub that applies the declared effects to a simulated world, then, on a
schedule Hypothesis draws, makes calls raise, time out, take effect only
partly, or the sensors misread.  Every run must end *truthfully*:

* ``goal_achieved`` only when the simulated world satisfies the goal;
* any other end names a real cause: blacklisted actions that actually
  failed, unreachable keys no action can produce, ``max_replans_exceeded``
  only after injected faults;
* no exception escapes (``GraphRecursionError`` included).

A violation is shrunk to the smallest fault schedule and reported with the
run's events.
"""

from __future__ import annotations

from typing import Any

import pytest
from tutorial_examples.hungry_agent import hungry_agent_actions, hungry_agent_start
from tutorial_examples.robot_navigation import (
    weighted_grid_actions,
    weighted_grid_start,
)

from langgoap import ActionSpec, GoalSpec
from langgoap.testing import FuzzFailure, check_truthful_run, fuzz_domain


def _pipeline() -> list[ActionSpec]:
    return [
        ActionSpec("fetch", {}, {"data": True}, max_retries=3),
        ActionSpec("fetch_mirror", {}, {"data": True}, cost=3.0, max_retries=3),
        ActionSpec("report", {"data": True}, {"done": True}, max_retries=3),
    ]


def test_a_robust_domain_survives_faults() -> None:
    report = fuzz_domain(
        _pipeline(),
        GoalSpec({"done": True}),
        {},
        failures=0.3,
        drift=0.1,
        runs=60,
        seed=7,
    )

    assert report.runs == 60
    assert report.faults["raise"] + report.faults["timeout"] > 0
    assert report.faults["partial"] > 0 and report.faults["drift"] > 0
    assert report.outcomes["goal_achieved"] > 0
    assert sum(report.outcomes.values()) == 60
    # Every outcome is one the property allows; failures were real ones.
    assert set(report.outcomes) <= {"goal_achieved", "no_plan", "failed", "terminated"}


def test_the_same_seed_gives_the_same_report() -> None:
    def run() -> Any:
        return fuzz_domain(_pipeline(), GoalSpec({"done": True}), {}, runs=20, seed=3)

    first, second = run(), run()
    assert (first.outcomes, first.faults) == (second.outcomes, second.faults)


def test_runs_are_checkpointed_with_a_graph_checkpointer() -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    saver = InMemorySaver()
    report = fuzz_domain(
        _pipeline(),
        GoalSpec({"done": True}),
        {},
        failures=0.3,
        runs=10,
        seed=5,
        graph_kwargs={"checkpointer": saver},
    )

    # Each run on a thread of its own (#235): none failed for want of one.
    assert report.runs == 10
    threads = {t.config["configurable"]["thread_id"] for t in saver.list(None)}
    assert len(threads) >= 10


def test_a_planted_bug_is_found_and_shrunk() -> None:
    # A repair action whose dynamic effect crashes.  The planner only
    # evaluates it where repair applies: after a partial build.
    def broken_repair(ws: dict[str, Any]) -> dict[str, Any]:
        raise ZeroDivisionError("repair effect")

    actions = [
        ActionSpec("build", {}, {"frame": True, "roof": True}, max_retries=2),
        ActionSpec(
            "repair_roof",
            {"frame": True, "roof": False},
            broken_repair,
            effect_keys=("roof",),
        ),
        ActionSpec("move_in", {"frame": True, "roof": True}, {"home": True}),
    ]

    with pytest.raises(FuzzFailure) as caught:
        fuzz_domain(
            actions,
            GoalSpec({"home": True}),
            {"frame": False, "roof": False},
            failures=0.5,
            drift=0.0,
            runs=100,
            seed=1,
        )

    failure = caught.value
    assert failure.schedule == ["partial"]  # shrunk to the one fault that matters
    assert "ZeroDivisionError" in str(failure)
    assert any("build" in line for line in failure.events)


def test_the_repo_tutorial_domains_end_truthfully() -> None:
    hungry = fuzz_domain(
        hungry_agent_actions(),
        GoalSpec({"hungry": False, "tired": False}),
        hungry_agent_start(has_snack=True, has_ingredients=True),
        runs=40,
        seed=11,
    )
    grid = fuzz_domain(
        weighted_grid_actions(),
        GoalSpec({"at_E": True}),
        weighted_grid_start("A"),
        runs=40,
        seed=11,
    )

    assert hungry.runs == grid.runs == 40


# -- the property itself --------------------------------------------------------


def _goal() -> GoalSpec:
    return GoalSpec({"done": True})


def test_goal_achieved_must_be_true_in_the_world() -> None:
    result = {"status": "goal_achieved", "execution_history": []}
    problems = check_truthful_run(result, _pipeline(), _goal(), {"done": False})

    assert problems and "goal_achieved" in problems[0]


def test_a_blacklisted_action_must_have_failed() -> None:
    result = {
        "status": "no_plan",
        "blacklisted_actions": ["fetch"],
        "no_plan_explanation": {
            "blacklisted_actions": ["fetch"],
            "unreachable_conditions": [],
        },
        "execution_history": [{"action_name": "fetch", "success": True}],
    }
    problems = check_truthful_run(result, _pipeline(), _goal(), {})

    assert problems and "'fetch'" in problems[0]


def test_an_unreachable_key_must_really_be_unreachable() -> None:
    result = {
        "status": "no_plan",
        "no_plan_explanation": {"unreachable_conditions": ["done"]},
        "execution_history": [],
    }
    problems = check_truthful_run(result, _pipeline(), _goal(), {})

    assert problems and "'done'" in problems[0]


def test_max_replans_exceeded_needs_a_fault() -> None:
    result = {
        "status": "failed",
        "replan_reason": "max_replans_exceeded (10)",
        "execution_history": [{"action_name": "fetch", "success": True}],
    }
    problems = check_truthful_run(result, _pipeline(), _goal(), {}, faults=0)

    assert problems and "max_replans_exceeded" in problems[0]


def test_a_truthful_run_has_no_problems() -> None:
    result = {
        "status": "goal_achieved",
        "execution_history": [{"action_name": "report", "success": True}],
    }
    assert check_truthful_run(result, _pipeline(), _goal(), {"done": True}) == []


# -- goal forms -----------------------------------------------------------------


def test_a_plain_dict_goal_is_checked_against_the_world() -> None:
    # ``invoke`` treats a mapping goal as its conditions; so does the check.
    result = {"status": "goal_achieved", "execution_history": []}
    problems = check_truthful_run(result, _pipeline(), {"done": True}, {"done": False})

    assert problems and "goal_achieved" in problems[0]


def test_a_plain_dict_goal_has_its_unreachable_keys_checked() -> None:
    result = {
        "status": "no_plan",
        "no_plan_explanation": {"unreachable_conditions": ["done"]},
        "execution_history": [],
    }
    problems = check_truthful_run(result, _pipeline(), {"done": True}, {})

    assert problems and "'done'" in problems[0]


def test_fuzz_domain_takes_a_plain_dict_goal() -> None:
    report = fuzz_domain(_pipeline(), {"done": True}, {}, runs=20, seed=3)

    assert report.runs == 20 and report.outcomes["goal_achieved"] > 0


def test_a_plain_dict_goal_contributes_its_keys_to_the_sensor() -> None:
    from langgoap.fuzz import _planning_keys

    keys = _planning_keys(_pipeline(), {"done": True, "audited": True})

    assert {"data", "done", "audited"} <= keys


def test_a_missing_key_does_not_satisfy_a_none_condition() -> None:
    # The observer requires the key to be present: ``{"error": None}`` is not
    # met by a world without ``error``.
    goal = GoalSpec({"error": None})
    result = {"status": "goal_achieved", "execution_history": []}
    problems = check_truthful_run(result, _pipeline(), goal, {})

    assert problems and "goal_achieved" in problems[0]
    assert check_truthful_run(result, _pipeline(), goal, {"error": None}) == []


def test_goal_conditions_are_judged_as_the_observer_judges_them() -> None:
    from langgoap.graph.nodes.observer import _is_goal_satisfied

    def at_least_three(v: Any) -> bool:
        return bool(v >= 3)

    result = {"status": "goal_achieved", "execution_history": []}
    cases: list[tuple[GoalSpec, dict[str, Any]]] = [
        (GoalSpec({"done": True}), {"done": True}),
        (GoalSpec({"done": True}), {}),
        (GoalSpec({"n": at_least_three}), {"n": 5}),
        (GoalSpec({"n": at_least_three}), {"n": at_least_three}),
    ]
    for goal, world in cases:
        problems = check_truthful_run(result, _pipeline(), goal, world)
        assert (problems == []) == _is_goal_satisfied(goal, world), (goal, world)


def test_a_predicate_condition_is_unreachable_only_without_a_producer() -> None:
    # ``explain_no_plan`` matches predicate conditions by key presence, so a
    # catalog that produces the key makes "unreachable" untrue.
    def positive(v: Any) -> bool:
        return bool(v)

    result = {
        "status": "no_plan",
        "no_plan_explanation": {"unreachable_conditions": ["done"]},
        "execution_history": [],
    }
    goal = GoalSpec({"done": positive})
    problems = check_truthful_run(result, _pipeline(), goal, {})

    assert problems and "'done'" in problems[0]
