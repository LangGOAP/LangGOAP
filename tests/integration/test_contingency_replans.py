"""Replans from precomputed contingencies (#255).

``ContingencyStrategy`` computes, right after a fresh plan, the plan to
switch to if each step fails (what ``langgoap verify`` reports as
contingencies), and answers the observer's replan from them after one plan
simulation instead of a search.

The contract: the run ends exactly as it would with the inner strategy
alone (same actions executed, same status, same world) whenever the stored
plan is used; whenever it would not be the inner strategy's answer (the
state drifted, a cost changed, the catalog cannot be keyed), the inner
strategy plans.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.goals import GoalPolicy
from langgoap.planner.contingency import ContingencyStrategy
from langgoap.planner.repair import RepairStrategy
from langgoap.planner.strategy import AStarStrategy
from tests.benchmarks import classical_domains


def road_grid(n: int) -> tuple[list[ActionSpec], GoalSpec, dict[str, Any]]:
    """The benchmark's road grid, with a plain start dict for ``invoke``."""
    actions, goal, start = classical_domains.road_grid(n)
    return actions, goal, start.to_dict()


def _failing(actions: list[ActionSpec], name: str) -> list[ActionSpec]:
    def closed(ws: dict[str, Any]) -> None:
        raise RuntimeError(f"{name} is closed")

    return [
        dataclasses.replace(a, execute=closed) if a.name == name else a for a in actions
    ]


class _Counting(AStarStrategy):
    """A* that counts its searches.

    The count is a shared list: the planner node plans through a
    tracer-bound shallow copy of the strategy.
    """

    def __init__(self) -> None:
        super().__init__()
        self._calls: list[None] = []

    @property
    def searches(self) -> int:
        return len(self._calls)

    def plan(self, *args: Any, **kwargs: Any) -> Any:
        self._calls.append(None)
        return super().plan(*args, **kwargs)


def _run(
    actions: list[ActionSpec], goal: GoalSpec, start: dict[str, Any], strategy: Any
) -> Any:
    return GoapGraph(actions, strategy=strategy).invoke(goal, dict(start))


def _summary(result: Any) -> tuple[Any, ...]:
    history = [(r.action_name, r.success) for r in result["execution_history"]]
    return result["status"], history, result["world_state"]["at"]


def _nominal(
    actions: list[ActionSpec], goal: GoalSpec, start: dict[str, Any]
) -> list[str]:
    from langgoap.state import PlanningState

    plan = AStarStrategy().plan(PlanningState.from_dict(start), goal, actions)
    assert plan is not None
    return plan.action_names


class TestEquivalence:
    """A stored contingency gives the run a fresh search would give."""

    @pytest.mark.parametrize("step", range(6))
    def test_each_step_failing(self, step: int) -> None:
        actions, goal, start = road_grid(4)
        failed = _nominal(actions, goal, start)[step]
        catalog = _failing(actions, failed)

        fresh = _run(catalog, goal, start, AStarStrategy())
        strategy = ContingencyStrategy(_Counting())
        cached = _run(catalog, goal, start, strategy)

        assert _summary(cached) == _summary(fresh)
        assert cached["status"] == "goal_achieved"
        assert (failed, False) in _summary(cached)[1]
        assert strategy.hits == 1  # the replan

    async def test_async(self) -> None:
        actions, goal, start = road_grid(4)
        failed = _nominal(actions, goal, start)[2]
        catalog = _failing(actions, failed)

        fresh = await GoapGraph(catalog, strategy=AStarStrategy()).ainvoke(
            goal, dict(start)
        )
        strategy = ContingencyStrategy()
        cached = await GoapGraph(catalog, strategy=strategy).ainvoke(goal, dict(start))

        assert _summary(cached) == _summary(fresh)
        assert strategy.hits == 1

    def test_a_single_point_of_failure_ends_the_same(self) -> None:
        # One road out of the corner: closing it leaves no plan, either way.
        actions = [
            ActionSpec("only_road", {"at": "a"}, {"at": "b"}, cost=1.0),
            ActionSpec("last_mile", {"at": "b"}, {"at": "c"}, cost=1.0),
        ]
        goal, start = GoalSpec({"at": "c"}), {"at": "a"}
        catalog = _failing(actions, "only_road")

        fresh = _run(catalog, goal, start, AStarStrategy())
        strategy = ContingencyStrategy()
        cached = _run(catalog, goal, start, strategy)

        assert _summary(cached) == _summary(fresh)
        assert cached["status"] == "no_plan"
        assert strategy.hits == 1  # "no plan" was stored too

    def test_a_retried_action_is_not_answered_with_its_contingency(self) -> None:
        # max_retries=1: the first failure does not blacklist the road, so
        # the planner's question is not the one the contingency answers.
        actions, goal, start = road_grid(3)
        failed = _nominal(actions, goal, start)[1]
        calls: list[int] = []

        def flaky(ws: dict[str, Any]) -> None:
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("pothole")

        catalog = [
            (
                dataclasses.replace(a, execute=flaky, max_retries=1)
                if a.name == failed
                else a
            )
            for a in actions
        ]
        fresh = _run(catalog, goal, start, AStarStrategy())
        calls.clear()
        strategy = ContingencyStrategy()
        cached = _run(catalog, goal, start, strategy)

        assert _summary(cached) == _summary(fresh)
        assert [name for name, ok in _summary(cached)[1]].count(failed) == 2


class TestNoSearch:
    def test_the_replan_runs_no_search(self) -> None:
        actions, goal, start = road_grid(4)
        nominal = _nominal(actions, goal, start)
        catalog = _failing(actions, nominal[3])
        inner = _Counting()
        strategy = ContingencyStrategy(inner)

        result = _run(catalog, goal, start, strategy)

        assert result["status"] == "goal_achieved"
        # The nominal plan, then one contingency per step; the replan is a hit.
        assert inner.searches == 1 + len(nominal)
        assert (strategy.hits, strategy.misses) == (1, 1)

    def test_a_shared_strategy_reuses_answers_across_runs(self) -> None:
        actions, goal, start = road_grid(4)
        catalog = _failing(actions, _nominal(actions, goal, start)[2])
        inner = _Counting()
        strategy = ContingencyStrategy(inner)
        graph = GoapGraph(catalog, strategy=strategy)

        graph.invoke(goal, dict(start))
        searches = inner.searches
        second = graph.invoke(goal, dict(start))

        assert second["status"] == "goal_achieved"
        assert inner.searches == searches  # the first plan and the replan: lookups
        assert strategy.hits == 3

    def test_without_precompute_a_situation_seen_once_is_a_lookup(self) -> None:
        actions, goal, start = road_grid(4)
        catalog = _failing(actions, _nominal(actions, goal, start)[2])
        inner = _Counting()
        strategy = ContingencyStrategy(inner, precompute=False)
        graph = GoapGraph(catalog, strategy=strategy)

        graph.invoke(goal, dict(start))
        assert inner.searches == 2  # the nominal plan and the replan
        graph.invoke(goal, dict(start))
        assert inner.searches == 2


class TestFallsBackToSearch:
    def test_a_drifted_state_is_planned_afresh(self) -> None:
        # The closed road's attempt strands the truck in a neighbouring
        # town, and the GPS sensor reports where it really is: not the
        # state any contingency was made for.
        from langgoap.sensors import FunctionalSensor

        actions, goal, start = road_grid(4)
        closed_road = _nominal(actions, goal, start)[2]
        stranded: dict[str, str] = {}

        def closed_and_lost(ws: dict[str, Any]) -> None:
            stranded["at"] = "0,1"
            raise RuntimeError("closed; took a wrong turn")

        def gps(ws: dict[str, Any]) -> dict[str, Any]:
            return {"at": stranded.pop("at")} if stranded else {}

        catalog = [
            (
                dataclasses.replace(a, execute=closed_and_lost)
                if a.name == closed_road
                else a
            )
            for a in actions
        ]

        def run(strategy: Any) -> Any:
            sensor = FunctionalSensor("gps", gps)
            return GoapGraph(catalog, strategy=strategy, sensors=[sensor]).invoke(
                goal, dict(start)
            )

        fresh = run(AStarStrategy())
        contingency = ContingencyStrategy()
        cached = run(contingency)

        assert _summary(cached) == _summary(fresh)
        assert cached["status"] == "goal_achieved"
        assert contingency.hits == 0  # nothing stored matched the stranded truck
        assert contingency.misses == 2  # the nominal plan and the replan

    def test_a_cost_that_changed_is_planned_afresh(self) -> None:
        # A callable cost declared to read only "at" but reading a toll
        # that changes: the stored plan no longer adds up, so it is dropped.
        toll = {"value": 1.0}
        actions = [
            ActionSpec("a_to_b", {"at": "a"}, {"at": "b"}, cost=1.0),
            ActionSpec(
                "b_to_c_toll",
                {"at": "b"},
                {"at": "c"},
                cost=lambda ws: toll["value"],
                cost_keys=("at",),
            ),
            ActionSpec("b_to_c_free", {"at": "b"}, {"at": "c"}, cost=5.0),
        ]
        goal, start = GoalSpec({"at": "c"}), {"at": "a"}
        inner = _Counting()
        strategy = ContingencyStrategy(inner)
        graph = GoapGraph(actions, strategy=strategy)

        assert graph.invoke(goal, dict(start))["world_state"]["at"] == "c"
        toll["value"] = 10.0
        result = graph.invoke(goal, dict(start))
        names = [r.action_name for r in result["execution_history"]]

        assert names == ["a_to_b", "b_to_c_free"]  # what a fresh search picks now
        assert strategy.hits == 0

    @pytest.mark.parametrize(
        "kind", ["dynamic-effects", "cost-without-keys", "objectives"]
    )
    def test_what_the_key_cannot_hold_is_never_stored(self, kind: str) -> None:
        actions, goal, start = road_grid(3)
        if kind == "dynamic-effects":
            first = actions[0]
            actions[0] = dataclasses.replace(
                first,
                effects=lambda ws, e=dict(first.effects): dict(e),  # type: ignore[arg-type]
                effect_keys=frozenset({"at"}),
            )
        elif kind == "cost-without-keys":
            actions[0] = dataclasses.replace(actions[0], cost=lambda ws: 1.0)
        else:
            from langgoap.types import Minimize

            goal = dataclasses.replace(goal, objectives={"cost": Minimize})
        strategy = ContingencyStrategy()
        graph = GoapGraph(actions, strategy=strategy)

        graph.invoke(goal, dict(start))
        graph.invoke(goal, dict(start))

        assert strategy.hits == 0
        assert len(strategy) == 0

    def test_the_goal_policy_is_part_of_the_key(self) -> None:
        actions, goal, start = road_grid(3)
        strategy = ContingencyStrategy()
        graph = GoapGraph(actions, strategy=strategy)
        graph.invoke(goal, dict(start))
        other = dataclasses.replace(goal, policy=GoalPolicy(blacklist_fallback=True))

        hits = strategy.hits
        graph.invoke(other, dict(start))

        assert strategy.hits == hits


class TestBookkeeping:
    def test_entries_are_bounded(self) -> None:
        actions, goal, start = road_grid(4)
        strategy = ContingencyStrategy(max_entries=3)
        GoapGraph(actions, strategy=strategy).invoke(goal, dict(start))
        assert len(strategy) == 3
        strategy.clear()
        assert len(strategy) == 0

    def test_a_catalog_is_released_with_its_last_entry(self) -> None:
        # A server building a graph per request must not keep every catalog.
        strategy = ContingencyStrategy(max_entries=2)
        actions, goal, start = road_grid(3)
        GoapGraph(actions, strategy=strategy).invoke(goal, dict(start))
        first = tuple(id(a) for a in actions)
        assert first in strategy._catalogs
        kept = []
        for _ in range(3):  # later catalogs push the first one's entries out
            others, _, _ = road_grid(3)
            kept.append(others)
            GoapGraph(others, strategy=strategy).invoke(goal, dict(start))

        assert first not in strategy._catalogs
        assert len(strategy._catalogs) == 1  # only the catalog still named
        strategy.clear()
        assert strategy._catalogs == {}

    def test_refuses_a_strategy_that_reads_the_prior_plan(self) -> None:
        with pytest.raises(TypeError, match="prior plan"):
            ContingencyStrategy(RepairStrategy())

    def test_refuses_an_empty_store(self) -> None:
        with pytest.raises(ValueError, match="max_entries"):
            ContingencyStrategy(max_entries=0)

    def test_the_returned_plan_holds_this_catalogs_actions(self) -> None:
        actions, goal, start = road_grid(3)
        strategy = ContingencyStrategy()
        graph = GoapGraph(actions, strategy=strategy)
        graph.invoke(goal, dict(start))

        from langgoap.state import PlanningState

        plan = strategy.plan(PlanningState.from_dict(start), goal, actions)
        assert plan is not None
        assert all(any(a is b for b in actions) for a in plan.actions)
        assert plan.metadata.nodes_explored == 0
