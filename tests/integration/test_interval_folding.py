"""Interval folding behind ``fold_intervals`` (#157, phase 6).

With ``fold_intervals=True``, A* treats two values of an assignment-only
numeric key as one state when they fall in the same interval between the
constants the conditions mention (``x = 21`` and ``x = 37`` under
``x >= 20``).  That is an exact bisimulation, so plans stay optimal; the
checks below compare folded and unfolded search with uniform-cost search
on seeded domains, and pin down what is not folded.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph, PlanningState, plan
from langgoap.planner.strategy import AStarStrategy
from langgoap.predicates import Ge, Gt, In, Inc, Le, Lt, Not, condition_met
from tests.parity import Driver


def _ucs(
    actions: list[ActionSpec], start: dict[str, Any], goal: dict[str, Any]
) -> float:
    def holds(state: dict[str, Any], conditions: Any) -> bool:
        return all(condition_met(state, k, v) for k, v in conditions.items())

    def key(state: dict[str, Any]) -> frozenset[tuple[str, Any]]:
        return frozenset((k, (type(v) is bool, v)) for k, v in state.items())

    tie = itertools.count()
    queue = [(0.0, next(tie), start)]
    best = {key(start): 0.0}
    while queue:
        g, _, state = heapq.heappop(queue)
        if g > best[key(state)]:
            continue
        if holds(state, goal):
            return g
        for a in actions:
            if holds(state, a.preconditions):
                nxt = {**state, **a.get_effects(state)}
                cost = g + a.get_cost(state)
                if cost < best.get(key(nxt), math.inf):
                    best[key(nxt)] = cost
                    heapq.heappush(queue, (cost, next(tie), nxt))
    return math.inf


CONDITIONS = [
    lambda r: Ge(r.randint(0, 9)),
    lambda r: Lt(r.randint(0, 9)),
    lambda r: Gt(r.randint(0, 9)),
    lambda r: Le(r.randint(0, 9)),
    lambda r: r.randint(0, 9),
    lambda r: In(r.randint(0, 9), r.randint(0, 9)),
    lambda r: Not(r.randint(0, 9)),
]


def _random_domain(
    seed: int,
) -> tuple[list[ActionSpec], dict[str, Any], dict[str, Any]]:
    rng = random.Random(seed)
    keys = ["a", "b", "c"]
    actions = []
    for i in range(rng.randint(4, 12)):
        pre = {
            k: rng.choice(CONDITIONS)(rng) for k in rng.sample(keys, rng.randint(0, 2))
        }
        eff: dict[str, Any] = {
            k: rng.choice([rng.randint(0, 9), rng.random() * 10])
            for k in rng.sample(keys, rng.randint(1, 2))
        }
        if rng.random() < 0.2:
            eff["flag"] = True
        actions.append(ActionSpec(f"x{i}", pre, eff, cost=rng.choice([1.0, 2.0, 0.5])))
    start = {k: rng.randint(0, 9) for k in keys if rng.random() < 0.8}
    goal = {k: rng.choice(CONDITIONS)(rng) for k in rng.sample(keys, rng.randint(1, 2))}
    if rng.random() < 0.3:
        goal["flag"] = True
    return actions, start, goal


def _replay(found: Any, start: dict[str, Any], goal: dict[str, Any]) -> None:
    state = dict(start)
    for a in found.actions:
        assert all(condition_met(state, k, v) for k, v in a.preconditions.items())
        state.update(a.get_effects(state))
    assert all(condition_met(state, k, v) for k, v in goal.items())


@pytest.mark.parametrize("seed", range(200))
def test_folded_search_matches_uniform_cost_search(seed: int) -> None:
    actions, start, goal = _random_domain(seed)
    optimal = _ucs(actions, start, goal)
    folded = plan(start, GoalSpec(goal), actions, fold_intervals=True)
    unfolded = plan(start, GoalSpec(goal), actions)
    if optimal == math.inf:
        assert folded is None and unfolded is None
        return
    assert folded is not None and unfolded is not None
    assert folded.total_cost == pytest.approx(optimal)
    assert unfolded.total_cost == pytest.approx(optimal)
    _replay(folded, start, goal)
    assert folded.metadata.nodes_explored <= unfolded.metadata.nodes_explored


@pytest.mark.parametrize("seed", range(0, 200, 4))
@pytest.mark.parametrize("heuristic", ["h_max", "lm_cut"])
def test_folding_keeps_admissible_heuristics_optimal(seed: int, heuristic: str) -> None:
    actions, start, goal = _random_domain(seed)
    optimal = _ucs(actions, start, goal)
    found = plan(
        start,
        GoalSpec(goal),
        actions,
        heuristic=heuristic,  # type: ignore[arg-type]
        fold_intervals=True,
    )
    if optimal == math.inf:
        assert found is None
        return
    assert found is not None and found.total_cost == pytest.approx(optimal)


def _wait_domain(n_values: int) -> list[ActionSpec]:
    """The design doc's example: ``wait_minutes >= 20`` to escalate."""
    actions = [
        ActionSpec(f"wait_{m}", {}, {"wait_minutes": m}, cost=1.0)
        for m in range(0, 40, 40 // n_values)
    ]
    actions.append(
        ActionSpec(
            "escalate",
            {"wait_minutes": Ge(20), "ticket": Not("closed")},
            {"escalated": True},
        )
    )
    actions.append(ActionSpec("close", {"wait_minutes": Lt(5)}, {"ticket": "closed"}))
    return actions


def test_folding_explores_fewer_states_with_the_same_plan() -> None:
    actions = _wait_domain(20)
    goal = GoalSpec({"escalated": True, "ticket": "closed"})
    start = {"wait_minutes": 0, "ticket": "open"}
    folded = plan(start, goal, actions, fold_intervals=True)
    unfolded = plan(start, goal, actions)
    assert folded is not None and unfolded is not None
    # wait_20, escalate, wait_0, close: closing first would block escalate.
    assert folded.total_cost == unfolded.total_cost == 4.0
    assert folded.metadata.nodes_explored < unfolded.metadata.nodes_explored
    # The plan keeps the real values the actions set, not the intervals.
    assert all(isinstance(s.get("wait_minutes"), int) for s in folded.expected_states)


def test_a_key_a_cost_reads_is_not_folded() -> None:
    # Waiting longer is dearer, and the cost reads the value: 21 and 39 are
    # not interchangeable for escalate even though Ge(20) cannot tell.
    actions = [
        ActionSpec("wait_39", {}, {"wait_minutes": 39}, cost=1.0),
        ActionSpec("wait_21", {}, {"wait_minutes": 21}, cost=1.0),
        ActionSpec(
            "escalate",
            {"wait_minutes": Ge(20)},
            {"escalated": True},
            cost=lambda s: float(s["wait_minutes"]),
            cost_keys=("wait_minutes",),
        ),
    ]
    found = plan(
        {"wait_minutes": 0}, GoalSpec({"escalated": True}), actions, fold_intervals=True
    )
    assert found is not None and found.action_names == ["wait_21", "escalate"]
    assert found.total_cost == 22.0


def test_a_dynamic_effect_turns_folding_off() -> None:
    # double reads the raw value: 6 and 9 are one interval under Ge(5) but
    # double them and only 9 reaches 15.
    actions = [
        ActionSpec("set_6", {}, {"x": 6}, cost=1.0),
        ActionSpec("set_9", {}, {"x": 9}, cost=1.0),
        ActionSpec(
            "double",
            {"x": Ge(5)},
            lambda s: {"x": s["x"] * 2},
            effect_keys=("x",),
            cost=1.0,
        ),
    ]
    found = plan({"x": 0}, GoalSpec({"x": Ge(15)}), actions, fold_intervals=True)
    assert found is not None and found.action_names == ["set_9", "double"]


def test_counted_keys_keep_their_own_fold() -> None:
    # tries only grows: phase 4's fold above the largest bound applies;
    # level is assignment-only and folds into intervals.
    actions = [
        ActionSpec("retry", {"tries": Lt(3)}, {"tries": Inc(1)}),
        ActionSpec("raise_7", {}, {"level": 7}),
        ActionSpec("raise_8", {}, {"level": 8}),
        ActionSpec("page", {"tries": Ge(2), "level": Ge(5)}, {"paged": True}),
    ]
    start = {"tries": 0, "level": 0}
    folded = plan(start, GoalSpec({"paged": True}), actions, fold_intervals=True)
    assert folded is not None and folded.total_cost == 4.0
    assert folded.action_names.count("retry") == 2


def test_the_flag_reaches_the_strategy(driver: Driver) -> None:
    actions = _wait_domain(10)
    graph = GoapGraph(actions, strategy=AStarStrategy(fold_intervals=True))
    result = driver.invoke(
        graph,
        GoalSpec({"escalated": True, "ticket": "closed"}),
        {"wait_minutes": 0, "ticket": "open"},
    )
    assert result.status == "goal_achieved"
    assert [h.action_name for h in result["execution_history"]][-1] in (
        "escalate",
        "close",
    )


def test_non_numbers_on_a_folded_key_stay_apart() -> None:
    actions = [
        ActionSpec("unset", {}, {"x": None}),
        ActionSpec("set_5", {}, {"x": 5}),
        ActionSpec("finish", {"x": None}, {"done": True}),
    ]
    found = plan(
        {"x": 3}, GoalSpec({"done": True, "x": Ge(1)}), actions, fold_intervals=True
    )
    assert found is not None
    assert found.action_names == ["unset", "finish", "set_5"]


def test_planning_state_from_a_folded_search_is_real() -> None:
    found = plan(
        PlanningState.from_dict({"x": 0}),
        GoalSpec({"x": Gt(3)}),
        [
            ActionSpec("set_4", {}, {"x": 4}),
            ActionSpec("set_9", {}, {"x": 9}, cost=2.0),
        ],
        fold_intervals=True,
    )
    assert found is not None and found.expected_states[-1].get("x") == 4
