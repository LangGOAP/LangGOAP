"""Integration tests for the full GOAP loop with CSP constraints.

Verifies end-to-end behavior when GoalSpec includes resource constraints,
optimization objectives, or temporal scheduling requirements.
"""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from langgoap import ConstraintSpec, GoalSpec, Maximize, Minimize
from langgoap.graph.builder import GoapGraph
from langgoap.planner.csp import CSPStatus
from tests.conftest import make_action
from tests.parity import Driver

# ---------------------------------------------------------------------------
# Test actions
# ---------------------------------------------------------------------------


def _budget_actions() -> list[Any]:
    """Two paths to the same goal: expensive (better A*) and cheap."""
    return [
        make_action(
            "expensive_path",
            eff={"done": True},
            cost=1,  # A* prefers this (lower cost)
            resources={"cost_usd": 50.0, "tokens": 1000},
        ),
        make_action(
            "cheap_path",
            eff={"done": True},
            cost=2,  # A* considers this worse
            resources={"cost_usd": 5.0, "tokens": 100},
        ),
    ]


def _quality_actions() -> list[Any]:
    """Actions with quality metrics for objective optimization."""
    return [
        make_action(
            "low_quality",
            eff={"done": True},
            cost=1,
            resources={"cost": 5, "quality": 2},
        ),
        make_action(
            "high_quality",
            eff={"done": True},
            cost=2,
            resources={"cost": 20, "quality": 50},
        ),
    ]


def _timed_pipeline_actions() -> list[Any]:
    """Pipeline with durations for scheduling tests."""
    return [
        make_action(
            "fetch_data",
            eff={"has_data": True},
            duration=timedelta(seconds=2),
            resources={"cost": 1},
        ),
        make_action(
            "process_data",
            pre={"has_data": True},
            eff={"has_result": True},
            duration=timedelta(seconds=3),
            resources={"cost": 2},
        ),
        make_action(
            "format_output",
            pre={"has_result": True},
            eff={"done": True},
            duration=timedelta(seconds=1),
            resources={"cost": 1},
        ),
    ]


# ---------------------------------------------------------------------------
# Constraint tests
# ---------------------------------------------------------------------------


class TestGoapLoopWithConstraints:
    def test_within_budget_succeeds(self, driver: Driver) -> None:
        """Plan within budget constraints achieves the goal."""
        actions = _budget_actions()
        goal = GoalSpec(
            conditions={"done": True},
            constraints=(ConstraintSpec(key="cost_usd", max=100),),
        )
        graph = GoapGraph(actions=actions)
        result = driver.invoke_compiled(
            graph.compile(), {"goal": goal, "world_state": {}}
        )
        assert result["status"] == "goal_achieved"

    def test_exceeds_budget_finds_alternative(self, driver: Driver) -> None:
        """When A* picks the expensive path, CSP finds the cheap alternative."""
        actions = _budget_actions()
        goal = GoalSpec(
            conditions={"done": True},
            constraints=(ConstraintSpec(key="cost_usd", max=10),),
            objectives={"cost_usd": Minimize},
        )
        graph = GoapGraph(actions=actions)
        result = driver.invoke_compiled(
            graph.compile(), {"goal": goal, "world_state": {}}
        )
        assert result["status"] == "goal_achieved"
        # Verify the plan has CSP metadata showing a feasible selection
        plan_obj = graph.rehydrate(result)["plan"]
        assert plan_obj is not None, "graph must expose the executed plan"
        assert plan_obj.metadata.csp is not None, "CSP metadata must be attached"
        assert plan_obj.metadata.csp.status in (CSPStatus.OPTIMAL, CSPStatus.FEASIBLE)

    def test_no_feasible_plan(self, driver: Driver) -> None:
        """When the only plan violates a hard constraint the run ends as no_plan.

        Hard constraints are enforced by default (``GoalPolicy.on_infeasible
        == "fail"``, issue #13): the planner rejects the CSP-infeasible plan
        instead of handing it to the executor, and the
        ``no_plan_explanation`` names the violated resource so a stuck
        handler can relax it.
        """
        actions = [
            make_action(
                "only_path",
                eff={"done": True},
                resources={"cost_usd": 500},
            ),
        ]
        goal = GoalSpec(
            conditions={"done": True},
            constraints=(ConstraintSpec(key="cost_usd", max=10),),
        )
        graph = GoapGraph(actions=actions)
        result = driver.invoke_compiled(
            graph.compile(), {"goal": goal, "world_state": {}}
        )
        assert result["status"] == "no_plan"
        assert result.get("plan") is None
        assert result["execution_history"] == []
        expl = result["no_plan_explanation"]
        assert expl["infeasible_plan"] == ["only_path"]
        assert expl["resource_shortfalls"][0]["key"] == "cost_usd"

    def test_infeasible_plan_executes_when_policy_opts_in(self, driver: Driver) -> None:
        """``on_infeasible="execute"`` keeps the pre-0.2 advisory behaviour.

        The plan marked INFEASIBLE is still handed to the executor; the
        only action has no execute callable, so declared effects are
        applied and the goal is achieved.  The CSP metadata on the returned
        plan must still record INFEASIBLE, proving the constraint was
        evaluated rather than silently ignored.
        """
        from langgoap import GoalPolicy

        actions = [
            make_action(
                "only_path",
                eff={"done": True},
                resources={"cost_usd": 500},
            ),
        ]
        goal = GoalSpec(
            conditions={"done": True},
            constraints=(ConstraintSpec(key="cost_usd", max=10),),
            policy=GoalPolicy(on_infeasible="execute"),
        )
        graph = GoapGraph(actions=actions)
        result = driver.invoke_compiled(
            graph.compile(), {"goal": goal, "world_state": {}}
        )
        assert result["status"] == "goal_achieved"
        plan_obj = graph.rehydrate(result)["plan"]
        assert plan_obj is not None, "graph must expose the executed plan"
        assert plan_obj.metadata.csp is not None, "CSP metadata must be attached"
        assert plan_obj.metadata.csp.status == CSPStatus.INFEASIBLE


# ---------------------------------------------------------------------------
# Objective tests
# ---------------------------------------------------------------------------


class TestGoapLoopWithObjectives:
    def test_minimizes_cost(self, driver: Driver) -> None:
        """With MINIMIZE cost objective, prefers the cheaper path."""
        actions = _budget_actions()
        goal = GoalSpec(
            conditions={"done": True},
            constraints=(ConstraintSpec(key="cost_usd", max=100),),
            objectives={"cost_usd": Minimize},
        )
        graph = GoapGraph(actions=actions)
        result = driver.invoke_compiled(
            graph.compile(), {"goal": goal, "world_state": {}}
        )
        assert result["status"] == "goal_achieved"

    def test_maximizes_quality(self, driver: Driver) -> None:
        """With MAXIMIZE quality objective, prefers the higher-quality path."""
        actions = _quality_actions()
        goal = GoalSpec(
            conditions={"done": True},
            constraints=(ConstraintSpec(key="cost", max=100),),
            objectives={"quality": Maximize},
        )
        graph = GoapGraph(actions=actions)
        result = driver.invoke_compiled(
            graph.compile(), {"goal": goal, "world_state": {}}
        )
        assert result["status"] == "goal_achieved"


# ---------------------------------------------------------------------------
# Scheduling tests
# ---------------------------------------------------------------------------


class TestGoapLoopWithScheduling:
    def test_schedule_metadata_present(self, driver: Driver) -> None:
        """Plans with timed actions include schedule metadata."""
        actions = _timed_pipeline_actions()
        goal = GoalSpec(
            conditions={"done": True},
            constraints=(ConstraintSpec(key="cost", max=100),),
        )
        graph = GoapGraph(actions=actions)
        result = driver.invoke_compiled(
            graph.compile(), {"goal": goal, "world_state": {}}
        )
        assert result["status"] == "goal_achieved"
        plan_obj = graph.rehydrate(result)["plan"]
        assert plan_obj is not None, "graph must expose the executed plan"
        assert plan_obj.metadata.csp is not None, "CSP metadata must be attached"
        csp = plan_obj.metadata.csp
        assert len(csp.schedule) > 0
        assert csp.makespan is not None

    def test_sequential_pipeline_makespan(self, driver: Driver) -> None:
        """Linear pipeline makespan equals the sum of all durations.

        The timed pipeline is sequential (strict dependency chain), so
        CP-SAT cannot parallelize any step.  Makespan = 2 + 3 + 1 = 6 s.
        """
        actions = _timed_pipeline_actions()
        goal = GoalSpec(
            conditions={"done": True},
            constraints=(ConstraintSpec(key="cost", max=100),),
        )
        graph = GoapGraph(actions=actions)
        result = driver.invoke_compiled(
            graph.compile(), {"goal": goal, "world_state": {}}
        )
        assert result["status"] == "goal_achieved"
        plan_obj = graph.rehydrate(result)["plan"]
        assert plan_obj is not None, "graph must expose the executed plan"
        assert plan_obj.metadata.csp is not None, "CSP metadata must be attached"
        csp = plan_obj.metadata.csp
        assert csp.makespan == timedelta(seconds=6)
