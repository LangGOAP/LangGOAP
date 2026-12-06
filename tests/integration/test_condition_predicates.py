"""Predicates as condition values (#157, phase 1).

Preconditions and goal conditions used to be equality-only, so a
threshold, an enum membership or "anything but approved" needed a sensor
writing a derived flag.  ``langgoap.predicates`` adds a closed, hashable
algebra over one key: ``Eq``, ``Gt`` / ``Ge`` / ``Lt`` / ``Le``, ``In``,
``Not``, ``Absent`` and ``AnyOf``.  A plain value keeps today's meaning.
The planner (satisfaction, reachability, the count heuristic, the backward
shortener), the graph's goal check, MCTS, the router, the CSP ordering and
``explain_no_plan`` all read predicates, and goals and plans that carry
them survive a JSON round-trip through the checkpointer.

The semantics are checked against an independent evaluator on seeded
random states, and plans against uniform-cost search on random domains.
The sensor-flag examples from the issue are rewritten as predicates and
must give the same plans.
"""

from __future__ import annotations

import heapq
import itertools
import math
import operator
import random
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph, PlanningState, plan
from langgoap.planner.explain import explain_no_plan
from langgoap.planner.mcts import MCTSExploration, MCTSStrategy
from langgoap.predicates import (
    Absent,
    AnyOf,
    Eq,
    Ge,
    Gt,
    In,
    Le,
    Lt,
    Not,
    Predicate,
    condition_met,
)
from tests.parity import Driver

MISSING = object()


# -- an independent evaluator ---------------------------------------------------


def _numeric(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _strict_eq(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _numeric(a) and _numeric(b):
        return bool(a == b)
    return type(a) is type(b) and bool(a == b)


def reference(cond: Any, value: Any) -> bool:
    """What ``cond`` means for a key holding ``value`` (MISSING if unset)."""
    present = value is not MISSING
    if not isinstance(cond, Predicate):
        return present and _strict_eq(value, cond)  # plain values: strict (phase 5)
    kind = type(cond).__name__
    if kind == "Eq":
        return present and _strict_eq(value, cond.value)
    if kind in ("Gt", "Ge", "Lt", "Le"):
        if not (present and _numeric(value)):
            return False
        compare = {
            "Gt": operator.gt,
            "Ge": operator.ge,
            "Lt": operator.lt,
            "Le": operator.le,
        }
        return bool(compare[kind](value, cond.bound))
    if kind == "In":
        return present and any(_strict_eq(value, v) for v in cond.values)
    if kind == "Not":
        return not reference(cond.inner, value)
    if kind == "Absent":
        return not present
    if kind == "AnyOf":
        return any(reference(p, value) for p in cond.options)
    raise AssertionError(kind)


VALUES: list[Any] = [MISSING, None, True, False, 0, 1, 2, 5, 2.5, -1, "a", "b", "1"]


def _random_predicate(rng: random.Random, depth: int = 0) -> Any:
    leaf = rng.choice(["eq", "cmp", "in", "absent", "plain"])
    if depth < 2 and rng.random() < 0.3:
        if rng.random() < 0.5:
            return Not(_random_predicate(rng, depth + 1))
        return AnyOf(*(_random_predicate(rng, depth + 1) for _ in range(2)))
    scalar = [v for v in VALUES if v is not MISSING]
    if leaf == "eq":
        return Eq(rng.choice(scalar))
    if leaf == "cmp":
        return rng.choice([Gt, Ge, Lt, Le])(rng.choice([0, 1, 2, 2.5, -1]))
    if leaf == "in":
        return In(*rng.sample(scalar, rng.randint(1, 3)))
    if leaf == "absent":
        return Absent()
    return rng.choice(scalar)


# -- the algebra -----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(40))
def test_every_predicate_agrees_with_the_reference(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(25):
        cond = _random_predicate(rng)
        for value in VALUES:
            state = {} if value is MISSING else {"k": value}
            assert condition_met(state, "k", cond) == reference(cond, value), (
                cond,
                value,
            )
            planning = PlanningState.from_dict(state)
            assert planning.satisfies({"k": cond}) == reference(cond, value)


def test_predicates_are_hashable_values_with_structural_equality() -> None:
    assert Ge(20) == Ge(20) and hash(Ge(20)) == hash(Ge(20))
    assert Ge(20) != Gt(20) and Ge(20) != 20
    assert In("a", "b") == In("a", "b", "a")  # duplicates dropped
    assert Not("x") == Not(Eq("x"))  # a plain value means Eq
    assert AnyOf(AnyOf(1, 2), 3) == AnyOf(1, 2, 3)  # nested AnyOf flattens
    assert {Ge(1): "ok"}[Ge(1)] == "ok"


def test_strict_equality_for_plain_values_and_inside_predicates() -> None:
    assert not condition_met({"done": 1}, "done", True)  # strict since phase 5
    assert not condition_met({"done": 1}, "done", Eq(True))
    assert condition_met({"n": 2.0}, "n", 2)
    assert not condition_met({"n": True}, "n", Ge(1))  # bool is not a number
    assert condition_met({"n": 2.0}, "n", Eq(2))  # int and float are one type


def test_bad_predicates_are_rejected_when_built() -> None:
    with pytest.raises(ValueError, match="at least one"):
        In()
    with pytest.raises(ValueError, match="at least one"):
        AnyOf()
    with pytest.raises(TypeError, match="number"):
        Gt("5")
    with pytest.raises(TypeError, match="number"):
        Ge(True)
    with pytest.raises(ValueError, match="NaN"):
        Lt(math.nan)
    with pytest.raises(ValueError, match="hashable"):
        In([1, 2])


def test_predicates_describe_themselves() -> None:
    assert Ge(20).describe("wait") == "wait >= 20"
    assert In("late", "failed").describe("kitchen") == "kitchen in ('late', 'failed')"
    assert Not(True).describe("credited") == "not (credited == True)"
    assert Absent().describe("ticket") == "ticket is absent"
    assert AnyOf(Ge(5), Absent()).describe("x") == "(x >= 5 or x is absent)"


def test_a_predicate_is_not_an_effect() -> None:
    with pytest.raises(TypeError, match="effects"):
        ActionSpec("a", {}, {"n": Ge(3)})


# -- planning --------------------------------------------------------------------


def _ucs(
    actions: list[ActionSpec], start: dict[str, Any], goal: dict[str, Any]
) -> float:
    """Optimal cost by uniform-cost search with the reference semantics."""

    def holds(state: dict[str, Any], conditions: dict[str, Any]) -> bool:
        return all(reference(c, state.get(k, MISSING)) for k, c in conditions.items())

    def key(state: dict[str, Any]) -> frozenset[tuple[str, Any]]:
        return frozenset((k, (type(v), v)) for k, v in state.items())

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
            if holds(state, dict(a.preconditions)):
                nxt = {**state, **a.effects}  # type: ignore[dict-item]
                cost = g + float(a.cost)  # type: ignore[arg-type]
                if cost < best.get(key(nxt), math.inf):
                    best[key(nxt)] = cost
                    heapq.heappush(queue, (cost, next(tie), nxt))
    return math.inf


def _random_domain(
    seed: int,
) -> tuple[list[ActionSpec], dict[str, Any], dict[str, Any]]:
    rng = random.Random(seed)
    keys = [f"k{i}" for i in range(rng.randint(2, 4))]
    values = [0, 1, 2, 3, "a", "b", True, False]

    def condition() -> Any:
        if rng.random() < 0.5:
            return rng.choice(values)
        return rng.choice(
            [
                lambda: Ge(rng.randint(0, 3)),
                lambda: Lt(rng.randint(1, 3)),
                lambda: In(*rng.sample(values, 2)),
                lambda: Not(rng.choice(values)),
                lambda: Absent(),
                lambda: AnyOf(Eq(rng.choice(values)), Ge(2)),
            ]
        )()

    actions = []
    for i in range(rng.randint(3, 9)):
        pre = {k: condition() for k in rng.sample(keys, rng.randint(0, 2))}
        eff = {k: rng.choice(values) for k in rng.sample(keys, rng.randint(1, 2))}
        actions.append(ActionSpec(f"x{i}", pre, eff, cost=rng.choice([1.0, 2.0, 0.5])))
    start = {k: rng.choice(values) for k in keys if rng.random() < 0.6}
    goal = {k: condition() for k in rng.sample(keys, rng.randint(1, len(keys)))}
    return actions, start, goal


@pytest.mark.parametrize("seed", range(150))
def test_plans_are_optimal_against_uniform_cost_search(seed: int) -> None:
    actions, start, goal = _random_domain(seed)
    optimal = _ucs(actions, start, goal)
    found = plan(PlanningState.from_dict(start), GoalSpec(goal), actions)
    if optimal == math.inf:
        assert found is None
        return
    assert found is not None, (start, goal)
    assert found.total_cost == pytest.approx(optimal)
    # The plan really reaches the goal under the reference semantics.
    state = dict(start)
    for action in found.actions:
        assert all(
            reference(c, state.get(k, MISSING)) for k, c in action.preconditions.items()
        ), action.name
        state.update(action.effects)  # type: ignore[arg-type]
    assert all(reference(c, state.get(k, MISSING)) for k, c in goal.items())


# The issue's sensor flags, and the same domain with predicates instead.


def _kitchen_actions(**pre: Any) -> list[ActionSpec]:
    return [
        ActionSpec("wait_a_bit", {}, {"wait_minutes": 25}, cost=5.0),
        ActionSpec("escalate", pre, {"escalated": True}, cost=1.0),
        ActionSpec("credit", {"escalated": True}, {"credited": True}, cost=1.0),
    ]


def test_threshold_and_enum_predicates_match_the_derived_flag_domain() -> None:
    start = {"wait_minutes": 10, "kitchen": "late", "credited": False}
    goal = GoalSpec({"credited": True})

    with_predicates = plan(
        PlanningState.from_dict(start),
        goal,
        _kitchen_actions(wait_minutes=Ge(20), kitchen=In("late", "failed")),
    )
    # The old way: a sensor computed kitchen_slow; a "wait" action set it.
    flags = [
        ActionSpec(
            "wait_a_bit", {}, {"wait_minutes": 25, "kitchen_slow": True}, cost=5.0
        ),
        ActionSpec("escalate", {"kitchen_slow": True}, {"escalated": True}, cost=1.0),
        ActionSpec("credit", {"escalated": True}, {"credited": True}, cost=1.0),
    ]
    with_flags = plan(
        PlanningState.from_dict({**start, "kitchen_slow": False}), goal, flags
    )
    assert with_predicates is not None and with_flags is not None
    assert with_predicates.action_names == with_flags.action_names
    assert with_predicates.total_cost == with_flags.total_cost


def test_approval_ok_as_a_disjunction() -> None:
    """approval_ok = (not needs_approval) or approved, without a sensor."""
    actions = [
        ActionSpec("approve", {}, {"approved": True}, cost=3.0),
        ActionSpec(
            "ship",
            {"approved": AnyOf(True, Absent()), "needs_approval": Not(True)},
            {"shipped": True},
        ),
        ActionSpec("ship_approved", {"approved": True}, {"shipped": True}),
    ]
    goal = GoalSpec({"shipped": True})
    no_approval_needed = plan(PlanningState.from_dict({}), goal, actions)
    needs_it = plan(PlanningState.from_dict({"needs_approval": True}), goal, actions)
    assert no_approval_needed is not None and no_approval_needed.action_names == [
        "ship"
    ]
    assert needs_it is not None and needs_it.action_names == [
        "approve",
        "ship_approved",
    ]


def test_an_unreachable_predicate_is_explained_by_name() -> None:
    actions = [ActionSpec("bump", {}, {"wait_minutes": 10})]
    start = PlanningState.from_dict({"wait_minutes": 0})
    goal = GoalSpec({"wait_minutes": Ge(20)})
    assert plan(start, goal, actions) is None
    explanation = explain_no_plan(start, goal, actions)
    assert "wait_minutes >= 20" in explanation.suggestion, explanation
    assert explanation.unreachable_conditions == ("wait_minutes",)


def test_mcts_plans_for_a_predicate_goal() -> None:
    actions = _kitchen_actions(wait_minutes=Ge(20))
    start = PlanningState.from_dict({"wait_minutes": 0})
    found = MCTSStrategy(exploration=MCTSExploration(iterations=300, seed=1)).plan(
        start, GoalSpec({"credited": True, "wait_minutes": Gt(20)}), actions
    )
    assert found is not None
    assert found.action_names == ["wait_a_bit", "escalate", "credit"]


# -- in the graph ----------------------------------------------------------------


def test_the_graph_reaches_a_predicate_goal(driver: Driver) -> None:
    graph = GoapGraph(_kitchen_actions(wait_minutes=Ge(20), kitchen=In("late")))
    result = driver.invoke(
        graph,
        GoalSpec({"credited": True, "kitchen": Not("ready")}),
        {"wait_minutes": 0, "kitchen": "late"},
    )
    assert result.status == "goal_achieved"
    assert [h.action_name for h in result["execution_history"]] == [
        "wait_a_bit",
        "escalate",
        "credit",
    ]


def test_goals_and_plans_with_predicates_survive_checkpoints(driver: Driver) -> None:
    from tests.parity import Resume, Start

    actions = _kitchen_actions(wait_minutes=Ge(20), kitchen=In("late", "failed"))
    actions[1] = ActionSpec(
        "escalate",
        {"wait_minutes": Ge(20), "kitchen": In("late", "failed")},
        {"escalated": True},
        require_human_approval=True,
    )
    graph = GoapGraph(
        actions,
        goal=GoalSpec({"credited": True, "ticket": Absent()}),
        checkpointer=InMemorySaver(),
    )
    paused, done = driver.run(
        graph, [Start({"wait_minutes": 0, "kitchen": "late"}), Resume(True)]
    )
    assert paused.result.status != "goal_achieved"
    assert done.result.status == "goal_achieved"


def test_goal_and_action_dicts_round_trip_predicates() -> None:
    goal = GoalSpec({"w": Ge(20), "k": In("a", ("t", 1)), "x": Not(AnyOf(1, Absent()))})
    assert GoalSpec.from_dict(goal.to_dict()).conditions == goal.conditions
    import json

    json.dumps(goal.to_dict())  # JSON-native
    action = ActionSpec("a", {"w": Lt(3), "e": Absent()}, {"done": True})
    restored = ActionSpec.from_dict(json.loads(json.dumps(action.to_dict())))
    assert restored.preconditions == action.preconditions


def test_states_that_differ_only_by_bool_and_int_are_not_merged() -> None:
    """0 == False, so a frozenset state cannot tell them apart; the search
    must, or it closes the state a strict predicate needs."""
    actions = [
        ActionSpec("zero", {}, {"k": 0}, cost=1.0),  # cheaper: reached first
        ActionSpec("false", {}, {"k": False}, cost=2.0),
        ActionSpec("finish", {"k": Eq(False)}, {"done": True}, cost=1.0),
    ]
    found = plan(PlanningState.from_dict({}), GoalSpec({"done": True}), actions)
    assert found is not None
    assert found.action_names == ["false", "finish"]


def test_the_plan_shortener_keeps_a_change_only_a_predicate_sees() -> None:
    """k=0 -> k=False looks like a no-op to plain equality."""
    actions = [
        ActionSpec("false", {}, {"k": False}),
        ActionSpec("finish", {"k": Eq(False)}, {"done": True}),
    ]
    start = PlanningState.from_dict({"k": 0})
    found = plan(start, GoalSpec({"done": True}), actions)
    assert found is not None
    assert found.action_names == ["false", "finish"]


def test_the_actions_cli_lists_predicates_as_json(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from click.testing import CliRunner

    from langgoap.cli.main import cli

    (tmp_path / "pred_catalog.py").write_text(
        "from langgoap import ActionSpec\n"
        "from langgoap.predicates import Ge\n"
        "ACTIONS = [ActionSpec('a', {'w': Ge(20)}, {'done': True})]\n"
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    result = CliRunner().invoke(
        cli, ["actions", "pred_catalog:ACTIONS", "--format", "json"]
    )
    assert result.exit_code == 0, result.output
    (entry,) = json.loads(result.output)
    assert entry["preconditions"]["w"]["args"] == [20]


def test_predicate_equality_is_as_strict_as_its_semantics() -> None:
    assert Eq(1) != Eq(True) and Eq(2) == Eq(2.0)
    assert AnyOf(Eq(1), Eq(True)).options == (Eq(1), Eq(True))
    assert In(1, True) != In(1)
    assert len({Eq(0), Eq(False)}) == 2


# --------------------------------------------------------------------------- review fixes

# compute_goal_hash(GoalSpec({"done": True})) before predicates existed.
_PLAIN_GOAL_HASH = "4668d032d91fed35"


def test_a_key_holding_an_unhashable_value_is_present_to_predicates() -> None:
    world = {"error": {"code": 500}, "ticket": {"id": 1}}
    state = PlanningState.from_dict(world)
    assert not state.satisfies({"error": Absent()})
    assert state.satisfies({"error": Not("ok")})
    # The planner agrees with the graph's goal check: nothing removes a key.
    assert plan(state, GoalSpec({"error": Absent()}), []) is None
    # An action that needs the ticket absent is not planned while it is set.
    open_ticket = ActionSpec("open", {"ticket": Absent()}, {"opened": True})
    assert plan(state, GoalSpec({"opened": True}), [open_ticket]) is None
    # Filtered to planning keys, the same holds.
    filtered = PlanningState.from_dict(world, keys={"ticket", "opened"})
    assert plan(filtered, GoalSpec({"opened": True}), [open_ticket]) is None


def test_an_absent_goal_on_an_unhashable_key_fails_without_replanning(
    driver: Driver,
) -> None:
    graph = GoapGraph([ActionSpec("noop", {}, {"x": True})])
    result = driver.invoke(graph, GoalSpec({"error": Absent()}), {"error": {"c": 1}})
    assert result["status"] != "goal_achieved"
    assert result["replan_count"] == 0


def test_execution_history_of_a_predicate_goal_is_json(driver: Driver) -> None:
    import json

    from langgraph.store.memory import InMemoryStore

    from langgoap.history import (
        ExecutionRecord,
        StoreExecutionHistory,
        compute_goal_hash,
    )

    history = StoreExecutionHistory(InMemoryStore())
    goal = GoalSpec({"wait": Ge(20), "kitchen": In("late", "failed")})
    actions = [
        ActionSpec("wait_more", {}, {"wait": 30}),
        ActionSpec("flag", {}, {"kitchen": "late"}),
    ]
    driver.invoke(GoapGraph(actions, history=history), goal, {})
    (record,) = history.query_by_goal(compute_goal_hash(goal))
    assert record.goal_conditions == dict(goal.conditions)
    data = json.loads(json.dumps(record.to_dict()))
    assert ExecutionRecord.from_dict(data).goal_conditions == dict(goal.conditions)


def test_infer_start_state_leaves_predicate_keys_unset() -> None:
    from langgoap.state import infer_start_state

    actions = [
        ActionSpec("open", {"ticket": Absent(), "ready": True}, {"opened": True}),
        ActionSpec("prepare", {}, {"ready": True}),
    ]
    start = infer_start_state(actions)
    assert "ticket" not in start
    found = plan(PlanningState.from_dict(start), GoalSpec({"opened": True}), actions)
    assert found is not None and found.action_names == ["prepare", "open"]


def test_numeric_predicates_accept_numpy_and_decimal_numbers() -> None:
    from decimal import Decimal

    import numpy as np

    assert Ge(3).holds(True, np.int64(5))
    assert Lt(3.5).holds(True, np.float32(1.5))
    assert Ge(1).holds(True, Decimal(2))
    assert Eq(5).holds(True, np.int64(5))
    assert In(5, 6).holds(True, np.int64(6))
    assert not Ge(0).holds(True, True)  # bool is still not a number
    assert Ge(np.int64(3)) == Ge(3)


def test_equal_predicates_compare_hash_and_file_history_alike() -> None:
    from langgoap.history import compute_goal_hash

    assert In(1, 2) == In(2, 1) and hash(In(1, 2)) == hash(In(2, 1))
    assert AnyOf(1, Absent()) == AnyOf(Absent(), 1)
    assert hash(AnyOf(1, Absent())) == hash(AnyOf(Absent(), 1))
    assert compute_goal_hash(GoalSpec({"k": Eq(1)})) == compute_goal_hash(
        GoalSpec({"k": Eq(1.0)})
    )
    assert compute_goal_hash(GoalSpec({"k": In("a", "b")})) == compute_goal_hash(
        GoalSpec({"k": In("b", "a")})
    )
    assert compute_goal_hash(GoalSpec({"k": Eq(1)})) != compute_goal_hash(
        GoalSpec({"k": Eq(True)})
    )
    # Plain goals keep the hashes they had, so stored indexes still resolve.
    assert compute_goal_hash(GoalSpec({"done": True})) == _PLAIN_GOAL_HASH


def test_strict_equality_reaches_inside_tuples_and_rejects_nan() -> None:
    assert not Eq((True,)).holds(True, (1,))
    assert Eq((1,)).holds(True, (1.0,))
    assert Eq((True,)) != Eq((1,))
    for build in (lambda: Eq(math.nan), lambda: In(1, math.nan)):
        with pytest.raises(ValueError, match="NaN"):
            build()


# --------------------------------------------------------------------------- second review


def test_the_planner_tells_tuples_apart_as_strictly_as_predicates() -> None:
    """``(0,)`` and ``(False,)`` are one value to a frozenset, two to Eq."""
    actions = [
        ActionSpec("zero", {}, {"k": (0,)}),
        ActionSpec("false", {"k": Eq((0,))}, {"k": (False,)}),
    ]
    goal = GoalSpec({"k": Eq((False,))})
    found = plan(PlanningState.from_dict({}), goal, actions)
    assert found is not None and found.action_names == ["zero", "false"]
    # Reachability alone, with the producer listed second.
    found = plan(PlanningState.from_dict({}), goal, actions[::-1])
    assert found is not None
    # A start at (0,) is not the goal, and the step to (False,) is not a no-op.
    start = PlanningState.from_dict({"k": (0,)})
    found = plan(start, goal, actions)
    assert found is not None and found.action_names == ["false"]
    # explain and the router read the same typed values.
    assert explain_no_plan(start, goal, actions[1:]).suggestion is not None
    from langgoap.planner.router import relaxed_plan_depth

    assert relaxed_plan_depth(start, goal, actions) == 1


def test_infinite_bounds_hash_and_nan_inside_tuples_is_rejected() -> None:
    from langgoap.history import compute_goal_hash

    for cond in (Lt(math.inf), Ge(-math.inf), Eq(math.inf)):
        assert compute_goal_hash(GoalSpec({"k": cond}))
    assert Lt(math.inf).holds(True, 1e308)
    for build in (lambda: Eq((math.nan,)), lambda: In((1, math.nan))):
        with pytest.raises(ValueError, match="NaN"):
            build()
