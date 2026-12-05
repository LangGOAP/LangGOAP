"""Relaxed-plan heuristics for the A* planner (#156).

The default heuristic counts unsatisfied goal conditions, so it cannot see
precondition chains: on N independent chains of length L, A* expands the
whole ``(L+1)^N`` state space.  ``plan(..., heuristic=...)`` and
``AStarStrategy(heuristic=...)`` add the classical delete-relaxation
heuristics:

* ``"hmax"`` and ``"lmcut"`` (Helmert & Domshlak, 2009) are admissible, so
  plans stay optimal; LM-cut is exact on independent chains.
* ``"ff"`` (Hoffmann & Nebel, 2001) is inadmissible and fast: it trades
  optimality for far fewer expansions.

The admissible heuristics are checked against the default on seeded random
domains (same optimal cost) and against classical domains (gripper, blocks
world).
"""

from __future__ import annotations

import math
import random
from typing import Any

import pytest

from langgoap import ActionSpec, AStarStrategy, GoalSpec, GoapGraph, plan


def chains(n: int, length: int) -> tuple[list[ActionSpec], GoalSpec]:
    actions = [
        ActionSpec(
            name=f"a{c}_{s}",
            preconditions={f"c{c}_{s - 1}": True} if s else {},
            effects={f"c{c}_{s}": True},
        )
        for c in range(n)
        for s in range(length)
    ]
    return actions, GoalSpec(conditions={f"c{c}_{length - 1}": True for c in range(n)})


def gripper(balls: int) -> tuple[list[ActionSpec], dict[str, Any], GoalSpec]:
    """IPC gripper: move every ball from room A to room B with two hands."""
    rooms, hands = ("A", "B"), ("left", "right")
    actions: list[ActionSpec] = [
        ActionSpec(f"move_{r}_{t}", {"robot": r}, {"robot": t})
        for r in rooms
        for t in rooms
        if r != t
    ]
    for b in range(balls):
        for r in rooms:
            for h in hands:
                actions.append(
                    ActionSpec(
                        f"pick_{b}_{r}_{h}",
                        {"robot": r, f"ball{b}": r, f"free_{h}": True},
                        {f"ball{b}": h, f"free_{h}": False},
                    )
                )
                actions.append(
                    ActionSpec(
                        f"drop_{b}_{r}_{h}",
                        {"robot": r, f"ball{b}": h},
                        {f"ball{b}": r, f"free_{h}": True},
                    )
                )
    start = {"robot": "A", "free_left": True, "free_right": True}
    start.update({f"ball{b}": "A" for b in range(balls)})
    return actions, start, GoalSpec({f"ball{b}": "B" for b in range(balls)})


def blocks_world(
    blocks: tuple[str, ...], start_on: dict[str, str], goal_on: dict[str, str]
) -> tuple[list[ActionSpec], dict[str, Any], GoalSpec]:
    """Four-operator blocks world, grounded over ``blocks``."""
    actions: list[ActionSpec] = []
    for x in blocks:
        actions.append(
            ActionSpec(
                f"pickup_{x}",
                {f"on_{x}": "table", f"clear_{x}": True, "hand": "empty"},
                {f"on_{x}": "hand", f"clear_{x}": False, "hand": x},
            )
        )
        actions.append(
            ActionSpec(
                f"putdown_{x}",
                {"hand": x},
                {f"on_{x}": "table", f"clear_{x}": True, "hand": "empty"},
            )
        )
        for y in blocks:
            if x == y:
                continue
            actions.append(
                ActionSpec(
                    f"stack_{x}_{y}",
                    {"hand": x, f"clear_{y}": True},
                    {
                        f"on_{x}": y,
                        f"clear_{x}": True,
                        f"clear_{y}": False,
                        "hand": "empty",
                    },
                )
            )
            actions.append(
                ActionSpec(
                    f"unstack_{x}_{y}",
                    {f"on_{x}": y, f"clear_{x}": True, "hand": "empty"},
                    {
                        f"on_{x}": "hand",
                        f"clear_{x}": False,
                        f"clear_{y}": True,
                        "hand": x,
                    },
                )
            )
    start: dict[str, Any] = {"hand": "empty"}
    under = set(start_on.values())
    for x in blocks:
        start[f"on_{x}"] = start_on[x]
        start[f"clear_{x}"] = x not in under
    return actions, start, GoalSpec({f"on_{x}": y for x, y in goal_on.items()})


def random_domain(seed: int) -> tuple[list[ActionSpec], dict[str, Any], GoalSpec]:
    """Small multi-valued domains with chains, alternatives and costs."""
    rng = random.Random(seed)
    keys = [f"k{i}" for i in range(rng.randint(3, 5))]
    values = (0, 1, 2)
    actions = []
    for i in range(rng.randint(5, 10)):
        pre = {k: rng.choice(values) for k in rng.sample(keys, rng.randint(0, 2))}
        eff = {k: rng.choice(values) for k in rng.sample(keys, rng.randint(1, 2))}
        actions.append(ActionSpec(f"x{i}", pre, eff, cost=float(rng.randint(1, 5))))
    start = {k: 0 for k in keys}
    goal = GoalSpec({k: rng.choice(values[1:]) for k in rng.sample(keys, 2)})
    return actions, start, goal


def valid(result: Any, start: dict[str, Any], goal: GoalSpec) -> bool:
    state = dict(start)
    for action in result.actions:
        if any(state.get(k) != v for k, v in action.preconditions.items()):
            return False
        state.update(action.effects)
    return all(state.get(k) == v for k, v in goal.conditions.items())


class TestAdmissibleHeuristicsStayOptimal:
    @pytest.mark.parametrize("seed", range(60))
    def test_same_optimal_cost_as_the_default(self, seed: int) -> None:
        actions, start, goal = random_domain(seed)
        baseline = plan(start, goal, actions)
        for kind in ("hmax", "lmcut"):
            result = plan(start, goal, actions, heuristic=kind)
            if baseline is None:
                assert result is None, kind
                continue
            assert result is not None, kind
            assert valid(result, start, goal), kind
            assert result.total_cost == pytest.approx(baseline.total_cost), kind

    def test_gripper_optimal_with_far_fewer_expansions(self) -> None:
        actions, start, goal = gripper(4)
        count = plan(start, goal, actions)
        lmcut = plan(start, goal, actions, heuristic="lmcut")
        assert count is not None and lmcut is not None
        assert lmcut.total_cost == count.total_cost
        assert valid(lmcut, start, goal)
        assert lmcut.metadata.nodes_explored * 2 < count.metadata.nodes_explored

    def test_blocks_world_reversal_is_optimal(self) -> None:
        blocks = ("a", "b", "c", "d")
        actions, start, goal = blocks_world(
            blocks,
            {"a": "b", "b": "c", "c": "d", "d": "table"},
            {"d": "c", "c": "b", "b": "a"},
        )
        count = plan(start, goal, actions)
        lmcut = plan(start, goal, actions, heuristic="lmcut")
        assert count is not None and lmcut is not None
        assert lmcut.total_cost == count.total_cost == 8.0
        assert valid(lmcut, start, goal)
        assert lmcut.metadata.nodes_explored < count.metadata.nodes_explored

    def test_lmcut_is_exact_on_independent_chains(self) -> None:
        actions, goal = chains(7, 5)
        result = plan({}, goal, actions, heuristic="lmcut")
        assert result is not None and len(result.actions) == 35
        # 279,936 expansions with the default; one per step here.
        assert result.metadata.nodes_explored <= 36

    def test_hmax_is_weaker_than_lmcut_but_optimal(self) -> None:
        actions, goal = chains(3, 3)
        hmax = plan({}, goal, actions, heuristic="hmax")
        lmcut = plan({}, goal, actions, heuristic="lmcut")
        assert hmax is not None and lmcut is not None
        assert hmax.total_cost == lmcut.total_cost == 9.0
        assert lmcut.metadata.nodes_explored < hmax.metadata.nodes_explored

    def test_action_costs_count(self) -> None:
        cheap_long = [
            ActionSpec("s1", {}, {"a": True}, cost=1.0),
            ActionSpec("s2", {"a": True}, {"b": True}, cost=1.0),
            ActionSpec("s3", {"b": True}, {"done": True}, cost=1.0),
        ]
        shortcut = ActionSpec("jump", {}, {"done": True}, cost=5.0)
        result = plan(
            {}, GoalSpec({"done": True}), [shortcut, *cheap_long], heuristic="lmcut"
        )
        assert result is not None and result.action_names == ["s1", "s2", "s3"]


class TestFastHeuristic:
    def test_ff_solves_the_chain_domain_quickly(self) -> None:
        actions, goal = chains(7, 5)
        result = plan({}, goal, actions, heuristic="ff")
        assert result is not None and len(result.actions) == 35
        assert result.metadata.nodes_explored <= 100

    @pytest.mark.parametrize("seed", range(40))
    def test_ff_plans_are_valid_and_never_beat_optimal(self, seed: int) -> None:
        actions, start, goal = random_domain(seed)
        optimal = plan(start, goal, actions)
        result = plan(start, goal, actions, heuristic="ff")
        assert (optimal is None) == (result is None)
        if result is not None and optimal is not None:
            assert valid(result, start, goal)
            assert result.total_cost >= optimal.total_cost - 1e-9

    def test_ff_on_gripper(self) -> None:
        actions, start, goal = gripper(6)
        result = plan(start, goal, actions, heuristic="ff")
        assert result is not None and valid(result, start, goal)


class TestEdges:
    def test_relaxed_dead_end_is_pruned(self) -> None:
        # "key" is never produced, so "door" is unreachable even relaxed.
        actions = [
            ActionSpec("walk", {}, {"near": True}),
            ActionSpec("open", {"near": True, "key": True}, {"door": True}),
            ActionSpec("idle", {}, {"bored": True}),
        ]
        for kind in ("hmax", "lmcut", "ff"):
            assert plan({}, GoalSpec({"door": True}), actions, heuristic=kind) is None

    def test_dynamic_effects_fall_back_to_the_default(self) -> None:
        dyn = ActionSpec(
            "compute",
            {},
            lambda ws: {"done": True},
            effect_keys=frozenset({"done"}),
        )
        for kind in ("hmax", "lmcut", "ff"):
            result = plan({}, GoalSpec({"done": True}), [dyn], heuristic=kind)
            assert result is not None and result.action_names == ["compute"]

    def test_callable_costs_stay_admissible(self) -> None:
        pricey = ActionSpec(
            "pricey",
            {},
            {"done": True},
            cost=lambda ws: 9.0,
            cost_keys=frozenset(),
        )
        cheap = ActionSpec("cheap", {}, {"done": True}, cost=2.0)
        result = plan({}, GoalSpec({"done": True}), [pricey, cheap], heuristic="lmcut")
        assert result is not None and result.action_names == ["cheap"]

    def test_unknown_heuristic_is_refused(self) -> None:
        with pytest.raises(ValueError, match="lmcut"):
            plan({}, GoalSpec({"x": True}), [], heuristic="magic")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="lmcut"):
            AStarStrategy(heuristic="magic")  # type: ignore[arg-type]

    def test_anytime_search_uses_the_heuristic(self) -> None:
        actions, goal = chains(7, 5)
        result = plan({}, goal, actions, heuristic="lmcut", time_budget_ms=5_000)
        assert result is not None and len(result.actions) == 35
        assert result.metadata.nodes_explored <= 4 * 36


class TestThroughTheGraph:
    def test_strategy_option_reaches_the_planner(self) -> None:
        actions, goal = chains(5, 4)
        executable = [
            ActionSpec(
                a.name,
                a.preconditions,
                a.effects,
                execute=lambda ws, eff=dict(a.effects): eff,
            )
            for a in actions
        ]
        graph = GoapGraph(executable, strategy=AStarStrategy(heuristic="lmcut"))
        result = graph.invoke(goal, {})
        assert result.status == "goal_achieved"
        assert len(result["execution_history"]) == 20


def _true_cost(
    actions: list[ActionSpec], start: dict[str, Any], goal: GoalSpec
) -> float:
    """Optimal cost by uniform-cost search over real (not relaxed) states."""
    import heapq
    import itertools

    def key(state: dict[str, Any]) -> frozenset[tuple[str, Any]]:
        return frozenset((k, (type(v), v)) for k, v in state.items())

    tie = itertools.count()
    queue = [(0.0, next(tie), start)]
    best = {key(start): 0.0}
    while queue:
        g, _, state = heapq.heappop(queue)
        if g > best.get(key(state), math.inf):
            continue
        if all(k in state and state[k] == v for k, v in goal.conditions.items()):
            return g
        for a in actions:
            if all(k in state and state[k] == v for k, v in a.preconditions.items()):
                nxt = {**state, **a.effects}
                cost = g + float(a.cost)
                if cost < best.get(key(nxt), math.inf):
                    best[key(nxt)] = cost
                    heapq.heappush(queue, (cost, next(tie), nxt))
    return math.inf


def _property_domain(seed: int) -> tuple[list[ActionSpec], dict[str, Any], GoalSpec]:
    """Harder than random_domain: zero and fractional costs, empty
    preconditions, missing start keys, goals already partly true."""
    rng = random.Random(seed)
    keys = [f"k{i}" for i in range(rng.randint(2, 5))]
    values = (0, 1, 2)
    actions = []
    for i in range(rng.randint(3, 12)):
        pre = {k: rng.choice(values) for k in rng.sample(keys, rng.randint(0, 2))}
        eff = {k: rng.choice(values) for k in rng.sample(keys, rng.randint(1, 2))}
        cost = rng.choice([0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
        actions.append(ActionSpec(f"x{i}", pre, eff, cost=cost))
    start = {k: rng.choice(values) for k in keys if rng.random() < 0.6}
    n_goal = rng.randint(1, min(3, len(keys)))
    goal = GoalSpec({k: rng.choice(values) for k in rng.sample(keys, n_goal)})
    return actions, start, goal


@pytest.mark.parametrize("seed", range(300))
def test_relaxed_estimates_never_exceed_the_true_cost(seed: int) -> None:
    """hmax <= LM-cut <= h*, checked directly (not through plan costs, which
    a slightly inadmissible LM-cut can leave unchanged)."""
    from langgoap import PlanningState
    from langgoap.planner.heuristics import RelaxedTask

    actions, start, goal = _property_domain(seed)
    task = RelaxedTask(goal.conditions, actions, [a.cost for a in actions])
    state = PlanningState.from_dict(start)
    optimal = _true_cost(actions, start, goal)
    hmax, lmcut = task.hmax(state), task.lmcut(state)
    assert hmax <= lmcut + 1e-9, (hmax, lmcut)
    if optimal == math.inf:
        return  # any estimate is admissible
    assert lmcut <= optimal + 1e-9, (lmcut, optimal)
