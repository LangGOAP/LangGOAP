"""End-to-end integration tests for plan explanation (MUS)."""

from __future__ import annotations

import pytest

from langgoap.actions import ActionSpec
from langgoap.goals import ConstraintSpec, GoalSpec
from langgoap.graph.builder import GoapGraph
from langgoap.planner.csp import CSPStatus
from langgoap.planner.explain import InfeasibilityExplanation
from langgoap.planner.pipeline import plan as pipeline_plan
from langgoap.state import PlanningState
from tests.parity import Driver


def test_pipeline_infeasible_plan_has_explanation() -> None:
    """Two-phase pipeline attaches explanation to INFEASIBLE plans."""
    action = ActionSpec(
        name="expensive",
        effects={"done": True},
        resources={"cost_usd": 10.0},
        execute=lambda ws: {"done": True},
    )
    goal = GoalSpec(
        conditions={"done": True},
        constraints=(ConstraintSpec(key="cost_usd", max=5.0, level="hard"),),
    )
    start = PlanningState.from_dict({})
    result = pipeline_plan(start, goal, [action])

    assert result is not None
    assert result.metadata.csp is not None
    assert result.metadata.csp.status == CSPStatus.INFEASIBLE
    assert result.metadata.csp.explanation is not None
    assert isinstance(result.metadata.csp.explanation, InfeasibilityExplanation)
    assert result.metadata.csp.explanation.conflicting_constraints[0].key == "cost_usd"


def test_pipeline_feasible_plan_no_explanation() -> None:
    """Feasible plans have no explanation attached."""
    action = ActionSpec(
        name="cheap",
        effects={"done": True},
        resources={"cost_usd": 3.0},
        execute=lambda ws: {"done": True},
    )
    goal = GoalSpec(
        conditions={"done": True},
        constraints=(ConstraintSpec(key="cost_usd", max=5.0, level="hard"),),
    )
    start = PlanningState.from_dict({})
    result = pipeline_plan(start, goal, [action])

    assert result is not None
    assert result.metadata.csp is not None
    assert result.metadata.csp.status == CSPStatus.FEASIBLE
    assert result.metadata.csp.explanation is None


def test_graph_invoke_with_infeasible_constraints(driver: Driver) -> None:
    """Full graph invocation with infeasible constraints ends as no_plan.

    Hard constraints are enforced by default (issue #13).  The
    infeasibility explanation is surfaced through ``no_plan_explanation``
    so stuck handlers and callers can act on the shortfall.
    """
    calls: list[str] = []
    action = ActionSpec(
        name="act",
        effects={"done": True},
        resources={"cost": 10.0},
        execute=lambda ws: calls.append("act") or {"done": True},
    )
    goal = GoalSpec(
        conditions={"done": True},
        constraints=(ConstraintSpec(key="cost", max=5.0, level="hard"),),
    )
    graph = GoapGraph(actions=[action])
    result = driver.invoke(graph, goal=goal, world_state={})

    assert result["status"] == "no_plan"
    assert calls == []
    expl = result["no_plan_explanation"]
    assert expl["infeasible_plan"] == ["act"]
    assert expl["resource_shortfalls"][0]["key"] == "cost"
    assert expl["resource_shortfalls"][0]["overrun"] == pytest.approx(5.0)


def test_graph_invoke_with_infeasible_constraints_execute_opt_in(
    driver: Driver,
) -> None:
    """``on_infeasible="execute"`` runs the plan and keeps the explanation
    attached to the plan metadata."""
    from langgoap.goals import GoalPolicy

    action = ActionSpec(
        name="act",
        effects={"done": True},
        resources={"cost": 10.0},
        execute=lambda ws: {"done": True},
    )
    goal = GoalSpec(
        conditions={"done": True},
        constraints=(ConstraintSpec(key="cost", max=5.0, level="hard"),),
        policy=GoalPolicy(on_infeasible="execute"),
    )
    graph = GoapGraph(actions=[action])
    result = driver.invoke(graph, goal=goal, world_state={})

    assert result["status"] == "goal_achieved"
    plan = result.get("plan")
    assert plan is not None
    assert plan.metadata.csp is not None
    assert plan.metadata.csp.status == CSPStatus.INFEASIBLE
    assert plan.metadata.csp.explanation is not None


def test_explanation_serializes_in_ascii_output() -> None:
    """ASCII rendering includes the infeasibility explanation."""
    action = ActionSpec(
        name="act",
        effects={"done": True},
        resources={"cost": 10.0},
    )
    goal = GoalSpec(
        conditions={"done": True},
        constraints=(ConstraintSpec(key="cost", max=5.0, level="hard"),),
    )
    start = PlanningState.from_dict({})
    result = pipeline_plan(start, goal, [action])

    assert result is not None
    ascii_out = result.to_ascii()
    assert "Infeasibility Explanation" in ascii_out
    assert "cost" in ascii_out


def test_explanation_serializes_in_mermaid_output() -> None:
    """Mermaid rendering includes an explanation note."""
    action = ActionSpec(
        name="act",
        effects={"done": True},
        resources={"cost": 10.0},
    )
    goal = GoalSpec(
        conditions={"done": True},
        constraints=(ConstraintSpec(key="cost", max=5.0, level="hard"),),
    )
    start = PlanningState.from_dict({})
    result = pipeline_plan(start, goal, [action])

    assert result is not None
    mermaid_out = result.to_mermaid()
    assert "INFEASIBLE" in mermaid_out
