"""Type-strict equality for plain values (#157, phase 5).

A plain condition value used to match with Python's ``==``, so ``1``
satisfied ``True`` and ``0`` satisfied ``False``, and a ``frozenset`` state
could not tell ``{"k": 1}`` from ``{"k": True}``.  Plain values now match as
``Eq`` always did: same type and equal, every number one type (``1 == 1.0``),
``bool`` not a number.  There was no warning release: the switch is direct.

Checked end to end: goals and preconditions, A*'s duplicate detection under
every heuristic and partial-order reduction (against uniform-cost search on
seeded domains that mix flags and numbers on one key), the CSP ordering,
lint, ``explain_no_plan``, the observer's deviation check, and the graph run.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalPolicy, GoalSpec, GoapGraph, PlanningState, plan
from langgoap.lint import validate_domain
from langgoap.planner.csp import build_dependency_graph
from langgoap.planner.explain import explain_no_plan
from langgoap.predicates import strict_equal
from tests.parity import Driver, Notify, Start

# -- the semantics -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("a", "b", "equal"),
    [
        (1, True, False),
        (0, False, False),
        (1, 1.0, True),
        (True, True, True),
        ((1, "a"), (1.0, "a"), True),
        ((1,), (True,), False),
        ("1", 1, False),
        (None, None, True),
        (None, False, False),
    ],
)
def test_strict_equality_table(a: Any, b: Any, equal: bool) -> None:
    assert strict_equal(a, b) is equal
    assert strict_equal(b, a) is equal
    assert (PlanningState.from_dict({"k": a}) == PlanningState.from_dict({"k": b})) is (
        equal
    )


def test_a_goal_flag_is_not_met_by_a_number() -> None:
    set_flag = ActionSpec("set_flag", {}, {"done": True})
    found = plan({"done": 1}, GoalSpec({"done": True}), [set_flag])
    assert found is not None and found.action_names == ["set_flag"]
    # ... while 1.0 and 1 are one number.
    assert plan({"n": 1.0}, GoalSpec({"n": 1}), []).action_names == []  # type: ignore[union-attr]


def test_a_precondition_flag_is_not_met_by_a_number() -> None:
    go = ActionSpec("go", {"ready": True}, {"gone": True})
    assert plan({"ready": 1}, GoalSpec({"gone": True}), [go]) is None
    assert plan({"ready": True}, GoalSpec({"gone": True}), [go]) is not None


def test_states_that_differ_by_flag_and_number_are_searched_apart() -> None:
    # Loose equality took {k: 1} for the goal {k: True} and stopped there.
    actions = [
        ActionSpec("count", {}, {"k": 1}, cost=1.0),
        ActionSpec("flag", {}, {"k": True}, cost=2.0),
    ]
    found = plan({}, GoalSpec({"k": True}), actions)
    assert found is not None and found.action_names == ["flag"]
    # From k=True, setting k=1 is a change, not a no-op.
    back = plan({"k": True}, GoalSpec({"k": 1}), actions)
    assert back is not None and back.action_names == ["count"]


# -- against uniform-cost search ---------------------------------------------------

VALUES: list[Any] = [0, 1, 1.0, 2, True, False, "a", None]


def _ucs(
    actions: list[ActionSpec], start: dict[str, Any], goal: dict[str, Any]
) -> float:
    def holds(state: dict[str, Any], conditions: dict[str, Any]) -> bool:
        return all(k in state and _ref_eq(state[k], v) for k, v in conditions.items())

    def key(state: dict[str, Any]) -> frozenset[tuple[str, Any]]:
        return frozenset((k, _ref_key(v)) for k, v in state.items())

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


def _ref_key(v: Any) -> Any:
    """An independent strict key: bools apart, numbers as floats."""
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, (int, float)):
        return ("num", float(v))
    return (type(v).__name__, v)


def _ref_eq(a: Any, b: Any) -> bool:
    return _ref_key(a) == _ref_key(b)


def _random_domain(
    seed: int,
) -> tuple[list[ActionSpec], dict[str, Any], dict[str, Any]]:
    rng = random.Random(seed)
    keys = [f"k{i}" for i in range(rng.randint(2, 3))]
    actions = []
    for i in range(rng.randint(3, 8)):
        pre = {k: rng.choice(VALUES) for k in rng.sample(keys, rng.randint(0, 2))}
        eff = {k: rng.choice(VALUES) for k in rng.sample(keys, rng.randint(1, 2))}
        actions.append(ActionSpec(f"x{i}", pre, eff, cost=rng.choice([1.0, 2.0, 0.5])))
    start = {k: rng.choice(VALUES) for k in keys if rng.random() < 0.7}
    goal = {k: rng.choice(VALUES) for k in rng.sample(keys, rng.randint(1, len(keys)))}
    return actions, start, goal


def _replay(actions: Any, start: dict[str, Any], goal: dict[str, Any]) -> None:
    state = dict(start)
    for a in actions:
        assert all(
            k in state and _ref_eq(state[k], v) for k, v in a.preconditions.items()
        ), a.name
        state.update(a.effects)
    assert all(k in state and _ref_eq(state[k], v) for k, v in goal.items())


@pytest.mark.parametrize("seed", range(150))
def test_plans_match_strict_uniform_cost_search(seed: int) -> None:
    actions, start, goal = _random_domain(seed)
    optimal = _ucs(actions, start, goal)
    found = plan(PlanningState.from_dict(start), GoalSpec(goal), actions)
    if optimal == math.inf:
        assert found is None
        return
    assert found is not None, (start, goal)
    assert found.total_cost == pytest.approx(optimal)
    _replay(found.actions, start, goal)


@pytest.mark.parametrize("seed", range(0, 150, 3))
@pytest.mark.parametrize("heuristic", ["goal_count", "h_max", "lm_cut"])
def test_admissible_heuristics_and_por_are_strict_too(
    seed: int, heuristic: str
) -> None:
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
        assert found is not None and found.total_cost == pytest.approx(optimal)
        _replay(found.actions, start, goal)


# -- static analysis ---------------------------------------------------------------


def test_the_csp_does_not_take_a_number_for_a_flag() -> None:
    count = ActionSpec("count", {}, {"k": 1})
    flag = ActionSpec("flag", {}, {"k": True})
    needs_flag = ActionSpec("needs_flag", {"k": True}, {"done": True})
    deps = build_dependency_graph([flag, count, needs_flag])
    # The closest producer of k=True is flag, not count (loose equality took
    # count's 1 for it).
    assert deps[2] == [0]
    assert deps[1] == [0]  # count and flag write one key


def test_lint_does_not_take_a_number_for_a_flag() -> None:
    actions = [
        ActionSpec("count", {}, {"k": 1}, cost=1.0),
        ActionSpec("count_dear", {}, {"k": True}, cost=2.0),
        ActionSpec("finish", {"k": True}, {"done": True}),
    ]
    findings = {f.code for f in validate_domain(actions, GoalSpec({"done": True}), {})}
    assert "dominated-action" not in findings  # 1 and True are different effects
    assert "unproducible-precondition" not in findings
    only_count = [actions[0], actions[2]]
    codes = {f.code for f in validate_domain(only_count, GoalSpec({"done": True}), {})}
    assert "unproducible-precondition" in codes


def test_explain_no_plan_does_not_take_a_number_for_a_flag() -> None:
    explanation = explain_no_plan(
        {"done": 1}, GoalSpec({"done": True}), [ActionSpec("c", {}, {"done": 1})]
    )
    assert explanation.unreachable_conditions == ("done",)


# -- at run time -------------------------------------------------------------------


def test_a_number_written_for_a_declared_flag_is_a_deviation(driver: Driver) -> None:
    def returns_one(state: dict[str, Any]) -> dict[str, Any]:
        return {"x": 1}

    actions = [
        ActionSpec("a", {}, {"x": True}, execute=returns_one),
        ActionSpec("b", {"x": True}, {"g": True}),
    ]
    graph = GoapGraph(actions)
    result = driver.invoke(
        graph,
        GoalSpec({"g": True}, policy=GoalPolicy(max_replans=2)),
        {"x": False},
    )
    # Loose equality ran b on x=1 and declared the goal achieved.
    assert result.status != "goal_achieved"
    assert "b" not in [h.action_name for h in result["execution_history"]]
    assert result["world_state"]["x"] == 1


def test_a_flag_goal_is_achieved_with_flags(driver: Driver) -> None:
    actions = [
        ActionSpec("a", {}, {"x": True}),
        ActionSpec("b", {"x": True}, {"g": True}),
    ]
    result = driver.invoke(GoapGraph(actions), GoalSpec({"g": True}), {"x": 0})
    assert result.status == "goal_achieved"
    assert [h.action_name for h in result["execution_history"]] == ["a", "b"]


def test_a_notify_sees_a_number_turn_into_a_flag(driver: Any) -> None:
    # The gateway reports 1 while it warms up and True once it is up.  A
    # notify compares the fresh reading with the stored one: loose equality
    # took True for 1, found nothing changed, and left the thread waiting.
    reading: list[Any] = [1]
    actions = [
        ActionSpec.wait("await_gateway", {}, {"gateway_up": True}),
        ActionSpec(
            "charge",
            {"gateway_up": True},
            {"charged": True},
            execute=lambda ws: {"charged": True},
        ),
    ]
    graph = GoapGraph(
        actions,
        goal={"charged": True},
        sensors=[lambda ws: {"gateway_up": reading[0]}],
        checkpointer=InMemorySaver(),
    )
    first = driver.run(graph, [Start({"charged": False})])
    assert first[-1].waiting["action"] == "await_gateway"

    reading[0] = True
    outcomes = driver.run(graph, [Notify({"kind": "gateway.restored"})])
    assert outcomes[-1].result.status == "goal_achieved"
    assert outcomes[-1].result.actions == ["await_gateway", "charge"]
