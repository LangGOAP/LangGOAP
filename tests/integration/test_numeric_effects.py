"""Numeric effects: ``Inc(n)`` and ``Dec(n)`` (#157, phase 4).

An effect value assigns it to the key, as before; ``Inc(n)`` / ``Dec(n)``
add or subtract ``n`` instead (PDDL 2.1 ``increase`` / ``decrease`` with a
constant operand, as in unified-planning's ``add_increase_effect``).  A
missing key counts from ``0``.

The planner handles them everywhere it reads effects: A* (a state abstraction
keeps the search finite), relevance pruning, the reachability pre-check (by
direction), the count heuristic, the relaxed heuristics and partial-order
reduction, the plan shorteners, lint, ``explain_no_plan`` and the CSP
ordering.  Execution applies them to the world state under every
``effect_mode``.

Plans are compared with uniform-cost search over the same seeded random
domains, bounded to a numeric range far wider than any condition reads.
"""

from __future__ import annotations

import heapq
import itertools
import json
import logging
import math
import random
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph, PlanningState, plan
from langgoap.lint import LintSeverity, validate_domain
from langgoap.planner.csp import build_dependency_graph
from langgoap.planner.explain import explain_no_plan
from langgoap.planner.mcts import MCTSExploration, MCTSStrategy
from langgoap.planner.strategy import TwoPhasePipelineStrategy
from langgoap.predicates import (
    Dec,
    Eq,
    Ge,
    Gt,
    In,
    Inc,
    Le,
    Lt,
    Not,
    NumericEffect,
    Predicate,
)
from tests.integration.test_condition_predicates import MISSING, reference
from tests.parity import Driver

# -- an independent reference ----------------------------------------------------

#: The reference search stays within this range; conditions read 0..4.
BOUND = 40


def _apply(state: dict[str, Any], effects: dict[str, Any]) -> dict[str, Any]:
    out = dict(state)
    for k, v in effects.items():
        if isinstance(v, NumericEffect):
            base = state.get(k, 0)
            out[k] = base + v.amount if isinstance(v, Inc) else base - v.amount
        else:
            out[k] = v
    return out


def _holds(state: dict[str, Any], conditions: dict[str, Any]) -> bool:
    return all(reference(c, state.get(k, MISSING)) for k, c in conditions.items())


def _ucs(
    actions: list[ActionSpec], start: dict[str, Any], goal: dict[str, Any]
) -> float:
    """Optimal cost by uniform-cost search, numbers kept within ``BOUND``."""

    def key(state: dict[str, Any]) -> frozenset[tuple[str, Any]]:
        return frozenset((k, (type(v), v)) for k, v in state.items())

    tie = itertools.count()
    queue = [(0.0, next(tie), start)]
    best = {key(start): 0.0}
    while queue:
        g, _, state = heapq.heappop(queue)
        if g > best[key(state)]:
            continue
        if _holds(state, goal):
            return g
        for a in actions:
            if not _holds(state, dict(a.preconditions)):
                continue
            nxt = _apply(state, dict(a.effects))  # type: ignore[arg-type]
            if any(
                isinstance(v, int) and not isinstance(v, bool) and abs(v) > BOUND
                for v in nxt.values()
            ):
                continue
            cost = g + float(a.cost)  # type: ignore[arg-type]
            if cost < best.get(key(nxt), math.inf):
                best[key(nxt)] = cost
                heapq.heappush(queue, (cost, next(tie), nxt))
    return math.inf


def _random_domain(
    seed: int,
) -> tuple[list[ActionSpec], dict[str, Any], dict[str, Any]]:
    rng = random.Random(seed)
    numeric = ["a", "b"]

    def condition(key: str) -> Any:
        if key == "flag":
            return rng.choice([True, False, Not(True)])
        return rng.choice(
            [
                lambda: rng.randint(0, 4),
                lambda: Ge(rng.randint(0, 4)),
                lambda: Gt(rng.randint(0, 4)),
                lambda: Lt(rng.randint(0, 4)),
                lambda: Le(rng.randint(0, 4)),
                lambda: Eq(rng.randint(0, 4)),
                lambda: In(*rng.sample(range(5), 2)),
            ]
        )()

    def effect(key: str) -> Any:
        if key == "flag":
            return rng.choice([True, False])
        return rng.choice(
            [
                lambda: Inc(rng.randint(1, 3)),
                lambda: Inc(1),
                lambda: Dec(rng.randint(1, 2)),
                lambda: rng.randint(0, 4),
            ]
        )()

    keys = [*numeric, "flag"]
    actions = []
    for i in range(rng.randint(3, 7)):
        pre = {k: condition(k) for k in rng.sample(keys, rng.randint(0, 2))}
        eff = {k: effect(k) for k in rng.sample(keys, rng.randint(1, 2))}
        actions.append(ActionSpec(f"x{i}", pre, eff, cost=rng.choice([1.0, 2.0, 0.5])))
    start: dict[str, Any] = {
        k: rng.randint(0, 4) for k in numeric if rng.random() < 0.7
    }
    if rng.random() < 0.5:
        start["flag"] = rng.choice([True, False])
    goal = {k: condition(k) for k in rng.sample(keys, rng.randint(1, 2))}
    return actions, start, goal


def _replay(found_actions: Any, start: dict[str, Any], goal: dict[str, Any]) -> None:
    """The plan reaches the goal under the reference semantics."""
    state = dict(start)
    for action in found_actions:
        assert _holds(state, dict(action.preconditions)), action.name
        state = _apply(state, dict(action.effects))
    assert _holds(state, goal), (state, goal)


@pytest.fixture(autouse=True)
def _small_node_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unreachable goals over keys that grow and shrink end at the node limit;
    a smaller one keeps the seeded comparison fast."""
    from langgoap.planner import astar

    monkeypatch.setattr(astar, "UNBOUNDED_NUMERIC_NODE_LIMIT", 5_000)


@pytest.mark.parametrize("seed", range(200))
def test_plans_match_exhaustive_search_on_bounded_numeric_domains(seed: int) -> None:
    actions, start, goal = _random_domain(seed)
    optimal = _ucs(actions, start, goal)
    found = plan(PlanningState.from_dict(start), GoalSpec(goal), actions)
    if optimal == math.inf:
        assert found is None, (start, goal, found and found.action_names)
        return
    assert found is not None, (start, goal)
    assert found.total_cost == pytest.approx(optimal)
    _replay(found.actions, start, goal)
    # The expected states are real values, never Inc objects.
    for state in found.expected_states:
        assert not any(isinstance(v, NumericEffect) for v in state.to_dict().values())


@pytest.mark.parametrize("seed", range(0, 200, 4))
@pytest.mark.parametrize("heuristic", ["goal_count", "h_max", "lm_cut"])
def test_admissible_heuristics_and_por_stay_optimal(seed: int, heuristic: str) -> None:
    actions, start, goal = _random_domain(seed)
    optimal = _ucs(actions, start, goal)
    for por in (True, False):
        found = plan(
            PlanningState.from_dict(start),
            GoalSpec(goal),
            actions,
            heuristic=heuristic,  # type: ignore[arg-type]
            partial_order_reduction=por,
        )
        if optimal == math.inf:
            assert found is None
            continue
        assert found is not None, (heuristic, por)
        assert found.total_cost == pytest.approx(optimal), (heuristic, por)
        _replay(found.actions, start, goal)


@pytest.mark.parametrize("seed", range(0, 200, 4))
@pytest.mark.parametrize("heuristic", ["h_add", "h_ff"])
def test_inadmissible_heuristics_find_a_valid_plan(seed: int, heuristic: str) -> None:
    actions, start, goal = _random_domain(seed)
    optimal = _ucs(actions, start, goal)
    found = plan(
        PlanningState.from_dict(start),
        GoalSpec(goal),
        actions,
        heuristic=heuristic,  # type: ignore[arg-type]
    )
    assert (found is None) == (optimal == math.inf)
    if found is not None:
        assert found.total_cost >= optimal - 1e-9
        _replay(found.actions, start, goal)


# -- the design doc's examples ---------------------------------------------------


def _escalation_actions() -> list[ActionSpec]:
    return [
        ActionSpec("wait_a_bit", {}, {"wait_minutes": Inc(5)}, cost=1.0),
        ActionSpec(
            "escalate",
            {
                "wait_minutes": Ge(20),
                "kitchen": In("late", "failed"),
                "credited": Not(True),
            },
            {"escalated": True, "contacts": Inc(1)},
            cost=1.0,
        ),
    ]


def test_the_escalation_example_waits_until_the_threshold() -> None:
    found = plan(
        {"wait_minutes": 5, "kitchen": "late"},
        GoalSpec({"escalated": True}),
        _escalation_actions(),
    )
    assert found is not None
    assert found.action_names == ["wait_a_bit"] * 3 + ["escalate"]
    assert [s.get("wait_minutes") for s in found.expected_states] == [10, 15, 20, 20]
    # A missing counter starts from 0.
    assert found.expected_states[-1].get("contacts") == 1


def test_counter_effects_reach_a_count() -> None:
    actions = [
        ActionSpec("attempt", {"attempts": Lt(3)}, {"attempts": Inc(1)}, cost=1.0),
        ActionSpec("give_up", {"attempts": Ge(3)}, {"status": "gave_up"}, cost=1.0),
    ]
    found = plan({"attempts": 0}, GoalSpec({"status": "gave_up"}), actions)
    assert found is not None
    assert found.action_names == ["attempt", "attempt", "attempt", "give_up"]


def test_a_budget_decrements_until_it_runs_out() -> None:
    actions = [
        ActionSpec(
            "spend",
            {"budget": Ge(30)},
            {"budget": Dec(30), "items": Inc(1)},
            cost=1.0,
        ),
    ]
    assert plan({"budget": 100}, GoalSpec({"items": Ge(3)}), actions) is not None
    assert plan({"budget": 80}, GoalSpec({"items": Ge(3)}), actions) is None


# -- reachability by direction, termination and explanations ------------------


def test_a_threshold_in_the_wrong_direction_is_rejected_before_searching() -> None:
    actions = [ActionSpec("up", {}, {"x": Inc(1)})]
    found = plan({"x": 5}, GoalSpec({"x": Lt(3)}), actions)
    assert found is None
    assert plan({"x": 5}, GoalSpec({"x": Gt(7)}), actions) is not None
    # An assignment seeds the other direction.
    reset = [*actions, ActionSpec("reset", {}, {"x": 0}, cost=5.0)]
    assert plan({"x": 5}, GoalSpec({"x": Le(1)}), reset) is not None


def test_a_count_steps_cannot_hit_is_proved_unreachable_and_ends() -> None:
    # 0, 2, 4, 6, ...: never 5.  Values above 5 are one state, so it ends.
    actions = [ActionSpec("up", {}, {"x": Inc(2)})]
    assert plan({"x": 0}, GoalSpec({"x": Eq(5)}), actions) is None


def test_a_key_that_grows_and_shrinks_gives_up_after_a_node_limit(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langgoap.planner import astar

    monkeypatch.setattr(astar, "UNBOUNDED_NUMERIC_NODE_LIMIT", 500)
    actions = [
        ActionSpec("up", {}, {"x": Inc(2)}),
        ActionSpec("down", {}, {"x": Dec(2)}),
    ]
    # Parity: no sum of +-2 makes 0 into 5, and nothing bounds the search.
    with caplog.at_level(logging.WARNING, logger="langgoap.planner.astar"):
        assert plan({"x": 0}, GoalSpec({"x": Eq(5)}), actions) is None
    assert "Gave up after 500 expansions" in caplog.text
    assert "['x']" in caplog.text
    # A reachable value is found long before the limit.
    found = plan(
        {"x": 0}, GoalSpec({"x": 5}), [*actions, ActionSpec("up3", {}, {"x": Inc(3)})]
    )
    assert found is not None and sorted(found.action_names) == ["up", "up3"]


def test_a_counter_a_cost_reads_is_not_folded(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from langgoap.planner import astar

    monkeypatch.setattr(astar, "UNBOUNDED_NUMERIC_NODE_LIMIT", 300)

    def rising(state: Any) -> float:
        return 1.0 + state["x"] / 10

    actions = [
        ActionSpec("bump", {}, {"x": Inc(2)}, cost=rising, cost_keys=frozenset({"x"})),
        ActionSpec("finish", {"x": Ge(4)}, {"done": True}, cost=1.0),
    ]
    found = plan({"x": 0}, GoalSpec({"done": True}), actions)
    assert found is not None
    assert found.total_cost == pytest.approx(1.0 + 1.2 + 1.0)
    # The cost sees every value, so values past 5 are not one state: the
    # search over an unreachable count ends at the node limit instead.
    with caplog.at_level(logging.WARNING, logger="langgoap.planner.astar"):
        assert plan({"x": 0}, GoalSpec({"x": Eq(5)}), actions) is None
    assert "Gave up after 300 expansions" in caplog.text


def test_explain_no_plan_names_the_condition_and_the_increment() -> None:
    actions = [ActionSpec("up", {}, {"x": Inc(1)})]
    explanation = explain_no_plan({"x": 5}, GoalSpec({"x": Lt(3)}), actions)
    assert explanation.unreachable_conditions == ("x",)
    assert "x < 3 (actions: x += 1)" in explanation.suggestion
    reachable = explain_no_plan({"x": 0}, GoalSpec({"x": Ge(3)}), actions)
    assert reachable.reachable_plan == ("up", "up", "up")


def test_incrementing_a_non_number_is_a_type_error() -> None:
    actions = [ActionSpec("up", {}, {"x": Inc(1), "done": True})]
    for start in ("five", True, None):
        with pytest.raises(TypeError, match="needs a number"):
            plan({"x": start}, GoalSpec({"done": True}), actions)
    # Only a number can count up to a threshold: proved unreachable, no search.
    assert plan({"x": "five"}, GoalSpec({"x": Ge(3)}), actions) is None


# -- the plan shorteners -----------------------------------------------------------


def test_the_shortener_keeps_the_assignment_increments_count_from() -> None:
    actions = [
        ActionSpec("reset", {}, {"x": 0}, cost=1.0),
        ActionSpec("bump", {}, {"x": Inc(1)}, cost=1.0),
    ]
    found = plan({"x": 7}, GoalSpec({"x": 2}), actions)
    assert found is not None
    assert found.action_names == ["reset", "bump", "bump"]


def test_the_shortener_still_drops_a_free_detour() -> None:
    actions = [
        ActionSpec("noise", {}, {"chatter": Inc(1)}, cost=0.0),
        ActionSpec("bump", {"chatter": Ge(0)}, {"x": Inc(1)}, cost=1.0),
    ]
    found = plan({"x": 0, "chatter": 0}, GoalSpec({"x": 2}), actions)
    assert found is not None
    assert found.action_names == ["bump", "bump"]


# -- dynamic effects, lint, CSP, MCTS and serialisation ----------------------------


def test_a_dynamic_effect_may_return_an_increment() -> None:
    def pour(state: Any) -> dict[str, Any]:
        return {"level": Inc(3 if state.get("big_jug") else 1)}

    actions = [
        ActionSpec("pour", {}, pour, effect_keys=frozenset({"level"}), cost=1.0),
    ]
    found = plan({"level": 0, "big_jug": True}, GoalSpec({"level": Ge(6)}), actions)
    assert found is not None and found.action_names == ["pour", "pour"]
    assert found.expected_states[-1].get("level") == 6


def test_lint_checks_numeric_effects() -> None:
    actions = [
        ActionSpec("up", {}, {"x": Inc(1)}),
        ActionSpec("act", {"x": Ge(3)}, {"done": True}),
    ]
    by_code = {f.code: f for f in validate_domain(actions, GoalSpec({"done": True}))}
    assert by_code["unset-numeric-key"].severity is LintSeverity.INFO
    assert "unproducible-precondition" not in by_code

    known = validate_domain(actions, GoalSpec({"x": Lt(0)}), {"x": 2})
    codes = {f.code: f for f in known}
    assert codes["unreachable-goal"].severity is LintSeverity.ERROR
    assert "unset-numeric-key" not in codes

    unset = {f.code: f for f in validate_domain(actions, None, {})}
    assert unset["unset-numeric-key"].severity is LintSeverity.WARNING

    wrong = {f.code: f for f in validate_domain(actions, None, {"x": "high"})}
    assert wrong["numeric-effect-on-non-number"].severity is LintSeverity.ERROR


def test_the_csp_orders_an_increment_before_the_threshold_it_feeds() -> None:
    bump = ActionSpec("bump", {}, {"x": Inc(5)}, resources={"cpu": 1.0})
    check = ActionSpec("check", {"x": Ge(5)}, {"ok": True}, resources={"cpu": 1.0})
    other = ActionSpec("other", {}, {"y": True}, resources={"cpu": 1.0})
    deps = build_dependency_graph([bump, other, check])
    assert 0 in deps[2] and 1 not in deps[2]

    strategy = TwoPhasePipelineStrategy()
    found = strategy.plan(
        PlanningState.from_dict({"x": 0}), GoalSpec({"ok": True}), [bump, check]
    )
    assert found is not None and found.action_names == ["bump", "check"]


def test_mcts_plans_with_increments() -> None:
    actions = [
        ActionSpec("bump", {}, {"x": Inc(1)}, cost=1.0),
        ActionSpec("finish", {"x": Ge(2)}, {"done": True}, cost=1.0),
    ]
    strategy = MCTSStrategy(exploration=MCTSExploration(iterations=300, seed=7))
    found = strategy.plan(
        PlanningState.from_dict({"x": 0}), GoalSpec({"done": True}), actions
    )
    assert found is not None
    assert found.action_names == ["bump", "bump", "finish"]


def test_actions_with_numeric_effects_round_trip_through_json() -> None:
    action = ActionSpec("bump", {"x": Lt(5)}, {"x": Inc(2), "y": Dec(0.5), "z": 1})
    data = json.loads(json.dumps(action.to_dict()))
    again = ActionSpec.from_dict(data)
    assert dict(again.effects) == {"x": Inc(2), "y": Dec(0.5), "z": 1}  # type: ignore[arg-type]
    assert again.preconditions == action.preconditions


@pytest.mark.parametrize(
    ("build", "error"),
    [
        (lambda: Inc(0), ValueError),
        (lambda: Inc(-1), ValueError),
        (lambda: Dec(float("inf")), ValueError),
        (lambda: Inc(float("nan")), ValueError),
        (lambda: Inc(True), TypeError),
        (lambda: Dec("1"), TypeError),
    ],
)
def test_bad_amounts_are_rejected_when_built(build: Any, error: type) -> None:
    with pytest.raises(error):
        build()


def test_numeric_effects_are_values_not_predicates() -> None:
    assert Inc(1) == Inc(1.0) and hash(Inc(1)) == hash(Inc(1.0))
    assert Inc(1) != Dec(1)
    assert not isinstance(Inc(1), Predicate)
    with pytest.raises(ValueError, match="Dec\\(1\\)"):
        Inc(-1)


# -- execution ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["declared", "merged", "observed"])
def test_the_graph_applies_increments_to_the_world_state(
    driver: Driver, mode: str
) -> None:
    from langgoap import FunctionalSensor

    # Under "observed" a sensor reports the counter as the world has it.
    sensors = (
        [
            FunctionalSensor(
                "clock", lambda state: {"wait_minutes": state["wait_minutes"]}
            )
        ]
        if mode == "observed"
        else None
    )
    graph = GoapGraph(
        _escalation_actions(),
        effect_mode=mode,  # type: ignore[arg-type]
        sensors=sensors,
    )
    result = driver.invoke(
        graph,
        GoalSpec({"escalated": True}),
        {"wait_minutes": 5, "kitchen": "late", "contacts": 2},
    )
    assert result.status == "goal_achieved"
    world = result["world_state"]
    assert world["wait_minutes"] == 20
    assert world["contacts"] == 3
    history = result["execution_history"]
    assert [h.action_name for h in history] == ["wait_a_bit"] * 3 + ["escalate"]
    assert history[0].state_after["wait_minutes"] == 10


def test_a_returned_increment_counts_from_the_current_value(driver: Driver) -> None:
    def call(state: dict[str, Any]) -> dict[str, Any]:
        return {"calls": Inc(1), "called": True}

    actions = [
        ActionSpec("call", {}, {"called": True}, execute=call, cost=1.0),
    ]
    graph = GoapGraph(actions, effect_mode="merged")
    result = driver.invoke(graph, GoalSpec({"called": True}), {"calls": 4})
    assert result["world_state"]["calls"] == 5


def test_the_execution_history_of_a_counter_is_json(driver: Driver) -> None:
    from langgraph.store.memory import InMemoryStore

    from langgoap import StoreExecutionHistory

    history = StoreExecutionHistory(InMemoryStore())
    graph = GoapGraph(_escalation_actions(), history=history)
    result = driver.invoke(
        graph,
        GoalSpec({"escalated": True}),
        {"wait_minutes": 15, "kitchen": "failed"},
    )
    assert result.status == "goal_achieved"
    json.dumps(result["world_state"])
    json.dumps([h.to_dict() for h in result["execution_history"]])
