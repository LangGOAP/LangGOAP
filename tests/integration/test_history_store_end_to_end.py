"""End-to-end integration tests for ``StoreExecutionHistory`` through the graph.

Exercises the full planner → executor → observer loop with a history
attached and confirms that success and failure terminal states both
produce queryable records in an ``InMemoryStore``.  The same contract
is expected to hold on production-grade stores (PostgreSQL, Redis)
because :class:`StoreExecutionHistory` only uses ``get``/``put`` and
never calls ``search`` (see AD-6 NS3).
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from langgoap.actions import ActionSpec
from langgoap.goals import GoalPolicy, GoalSpec
from langgoap.graph.builder import GoapGraph
from langgoap.guards import FunctionalGuard, GuardResult, GuardSeverity
from langgoap.history import StoreExecutionHistory, compute_goal_hash

DRIVERS = ["sync", "async"]


def _run(
    graph: GoapGraph, goal: GoalSpec, world_state: dict[str, Any], driver: str
) -> Any:
    if driver == "sync":
        return graph.invoke(goal=goal, world_state=dict(world_state))
    return asyncio.run(graph.ainvoke(goal=goal, world_state=dict(world_state)))


def _query_failures(
    history: StoreExecutionHistory, action_name: str, driver: str
) -> list[Any]:
    if driver == "sync":
        return history.query_failures(action_name)
    return asyncio.run(history.aquery_failures(action_name))


def _actions() -> list[ActionSpec]:
    return [
        ActionSpec(name="gather", preconditions={}, effects={"data": True}, cost=1.0),
        ActionSpec(
            name="process",
            preconditions={"data": True},
            effects={"done": True},
            cost=1.0,
        ),
    ]


class TestHistoryStoreSync:
    def test_success_is_recorded(self) -> None:
        store = InMemoryStore()
        history = StoreExecutionHistory(store)
        graph = GoapGraph(_actions(), history=history)

        goal = GoalSpec(conditions={"done": True})
        result = graph.invoke(goal=goal, world_state={})
        assert result["status"] == "goal_achieved"

        records = history.query_by_goal(compute_goal_hash(goal), limit=10)
        assert len(records) == 1
        assert records[0].outcome == "success"
        assert records[0].plan_actions == ("gather", "process")
        assert records[0].expected_cost == pytest.approx(2.0)

    def test_failure_is_recorded(self) -> None:
        store = InMemoryStore()
        history = StoreExecutionHistory(store)
        graph = GoapGraph(_actions(), history=history)

        goal = GoalSpec(conditions={"unreachable": True})
        result = graph.invoke(goal=goal, world_state={})
        assert result["status"] == "no_plan"

        records = history.query_by_goal(compute_goal_hash(goal), limit=10)
        assert len(records) == 1
        assert records[0].outcome == "failed"
        assert records[0].plan_actions == ()


class TestHistoryStoreAsync:
    @pytest.mark.asyncio
    async def test_success_is_recorded_async(self) -> None:
        store = InMemoryStore()
        history = StoreExecutionHistory(store)
        graph = GoapGraph(_actions(), history=history)

        goal = GoalSpec(conditions={"done": True})
        result = await graph.ainvoke(goal=goal, world_state={})
        assert result["status"] == "goal_achieved"

        records = await history.aquery_by_goal(compute_goal_hash(goal), limit=10)
        assert len(records) == 1
        assert records[0].outcome == "success"


class TestHistoryStoreMultipleGoals:
    def test_accumulates_across_runs(self) -> None:
        store = InMemoryStore()
        history = StoreExecutionHistory(store)
        graph = GoapGraph(_actions(), history=history)

        # Two successful runs against the same goal should produce two
        # records in the goal index.
        goal = GoalSpec(conditions={"done": True})
        graph.invoke(goal=goal, world_state={})
        graph.invoke(goal=goal, world_state={})

        records = history.query_by_goal(compute_goal_hash(goal), limit=10)
        assert len(records) == 2
        assert all(r.outcome == "success" for r in records)


class TestFailureIndexAccuracy:
    """Failure index records actions whose ActionResult.success is False (#130)."""

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_failed_action_is_indexed_and_successful_predecessor_is_not(
        self, driver: str
    ) -> None:
        """Reproduction from #130: prep succeeds, deploy fails."""

        def boom(ws: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("down")

        acts = [
            ActionSpec("prep", {"p": False}, {"p": True}),
            ActionSpec("deploy", {"p": True, "d": False}, {"d": True}, execute=boom),
        ]
        history = StoreExecutionHistory(InMemoryStore())
        goal = GoalSpec(conditions={"d": True})
        result = _run(
            GoapGraph(acts, history=history), goal, {"p": False, "d": False}, driver
        )
        assert result["status"] == "no_plan"

        deploy_failures = _query_failures(history, "deploy", driver)
        prep_failures = _query_failures(history, "prep", driver)

        assert len(deploy_failures) == 1
        assert deploy_failures[0].outcome == "failed"
        assert deploy_failures[0].plan_actions == ("prep",)
        assert deploy_failures[0].failed_actions == ("deploy",)
        assert prep_failures == []

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_recovered_action_failure_is_still_indexed(self, driver: str) -> None:
        """When primary fails and fallback succeeds, primary's failure is queryable."""

        def boom(ws: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("primary down")

        acts = [
            ActionSpec("prep", {"p": False}, {"p": True}, cost=1.0),
            ActionSpec(
                "deploy_primary",
                {"p": True, "d": False},
                {"d": True},
                cost=1.0,
                execute=boom,
            ),
            ActionSpec(
                "deploy_fallback",
                {"p": True, "d": False},
                {"d": True},
                cost=5.0,
            ),
        ]
        history = StoreExecutionHistory(InMemoryStore())
        goal = GoalSpec(conditions={"d": True})
        result = _run(
            GoapGraph(acts, history=history), goal, {"p": False, "d": False}, driver
        )
        assert result["status"] == "goal_achieved"

        primary_failures = _query_failures(history, "deploy_primary", driver)
        assert len(primary_failures) == 1
        assert primary_failures[0].outcome == "success"
        assert primary_failures[0].plan_actions == ("prep", "deploy_fallback")
        assert primary_failures[0].failed_actions == ("deploy_primary",)
        assert _query_failures(history, "prep", driver) == []
        assert _query_failures(history, "deploy_fallback", driver) == []

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_retried_failures_in_one_run_are_deduplicated_in_index(
        self, driver: str
    ) -> None:
        """Multiple failed attempts of the same action in one run index the run once."""

        def boom(ws: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("still down")

        acts = [
            ActionSpec(
                "deploy",
                {"d": False},
                {"d": True},
                max_retries=2,
                execute=boom,
            )
        ]
        history = StoreExecutionHistory(InMemoryStore())
        goal = GoalSpec(conditions={"d": True})
        result = _run(GoapGraph(acts, history=history), goal, {"d": False}, driver)
        assert result["status"] == "no_plan"

        deploy_failures = _query_failures(history, "deploy", driver)
        assert len(deploy_failures) == 1
        assert deploy_failures[0].failed_actions == ("deploy", "deploy", "deploy")
        assert len(deploy_failures[0].metadata["failed_attempts"]) == 3

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_failed_run_without_action_failures_indexes_no_successful_actions(
        self, driver: str
    ) -> None:
        """If every action succeeded but the run failed on deviation cap, no action failed."""
        world = {"done": False}
        acts = [
            ActionSpec("poke", {"done": False}, {"done": True}, execute=lambda ws: None)
        ]
        history = StoreExecutionHistory(InMemoryStore())
        goal = GoalSpec(
            conditions={"done": True},
            policy=GoalPolicy(max_replans=2),
        )
        result = _run(
            GoapGraph(
                acts,
                sensors=[lambda ws: dict(world)],
                effect_mode="observed",
                history=history,
            ),
            goal,
            world,
            driver,
        )
        assert result["status"] == "failed"
        assert _query_failures(history, "poke", driver) == []

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_guard_blocked_action_is_indexed_as_failure(self, driver: str) -> None:
        acts = [
            ActionSpec("risky", {"d": False}, {"d": True}, cost=1.0),
            ActionSpec("safe", {"d": False}, {"d": True}, cost=5.0),
        ]
        guard = FunctionalGuard(
            "block_risky",
            lambda act, ws: GuardResult(
                passed=act.name != "risky",
                message="blocked",
                severity=GuardSeverity.BLOCK,
            ),
        )
        history = StoreExecutionHistory(InMemoryStore())
        goal = GoalSpec(conditions={"d": True})
        result = _run(
            GoapGraph(acts, guards=[guard], history=history),
            goal,
            {"d": False},
            driver,
        )
        assert result["status"] == "goal_achieved"
        assert len(_query_failures(history, "risky", driver)) == 1
        assert _query_failures(history, "safe", driver) == []
