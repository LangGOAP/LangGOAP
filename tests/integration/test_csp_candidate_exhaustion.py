"""Integration tests for honest CSP candidate-exhaustion verdicts (issue #126).

When the two-phase A* -> CSP pipeline evaluates ``primary`` plus up to
``max_alternatives`` breadth-first alternatives and none satisfy the goal's
hard constraints, the verdict must distinguish two cases:

* **Truncated search** (enumeration stopped because it hit
  ``max_alternatives`` while unexplored alternatives remained): status is
  ``CSPStatus.NO_FEASIBLE_CANDIDATE``, ``plans_evaluated == N``,
  ``candidates_truncated is True``, and the explanation advises raising
  ``max_alternatives`` rather than claiming the problem is infeasible or
  telling the user to relax a constraint.
* **Exhausted search** (the enumeration frontier emptied without hitting
  ``max_alternatives``): status stays ``CSPStatus.INFEASIBLE``,
  ``plans_evaluated == N``, and ``candidates_truncated is False``.
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import (
    ActionSpec,
    ConstraintSpec,
    CSPStatus,
    GoalPolicy,
    GoalSpec,
    GoapGraph,
    TwoPhasePipelineStrategy,
    rehydrate_state,
)
from langgoap.planner.csp import CSPMetadata
from langgoap.planner.pipeline import plan as pipeline_plan
from langgoap.types import ObjectiveDirection

# These tests pin the enumeration fallback the pipeline uses when the
# resource-constrained search (#152) is capped or does not apply; capping
# it at one label forces that path on #126's reproduction.
_FALLBACK = TwoPhasePipelineStrategy(max_labels=1)


def _vendor_actions(
    count: int,
    *,
    calls: dict[str, int] | None = None,
) -> list[ActionSpec]:
    """Build ``count`` competing single-step vendors.

    ``vendor0`` has lowest A* cost (1) and highest resource usage (``count``),
    while higher-numbered vendors have higher A* cost and lower ``usd`` usage
    (``count - i``).  With ``count=20`` and ``usd <= 5``, ``vendor15``..``vendor19``
    are feasible, but default ``max_alternatives=8`` only reaches ``vendor8``.
    """
    actions: list[ActionSpec] = []
    for i in range(count):
        name = f"vendor{i}"

        def _make_exec(action_name: str) -> Any:
            def _run(ws: dict[str, Any]) -> dict[str, Any]:
                if calls is not None:
                    calls[action_name] = calls.get(action_name, 0) + 1
                return {"done": True}

            return _run

        actions.append(
            ActionSpec(
                name=name,
                effects={"done": True},
                cost=float(1 + i),
                resources={"usd": float(count - i)},
                execute=_make_exec(name),
            )
        )
    return actions


def _budget_goal(
    max_usd: float = 5.0,
    *,
    on_infeasible: str = "fail",
    objectives: dict[str, ObjectiveDirection] | None = None,
) -> GoalSpec:
    return GoalSpec(
        conditions={"done": True},
        constraints=(ConstraintSpec(key="usd", max=max_usd, level="hard"),),
        objectives=objectives,
        policy=GoalPolicy(on_infeasible=on_infeasible),  # type: ignore[arg-type]
    )


class TestIssue126Reproduction:
    """Exact reproduction from issue #126: 20 vendors with hard usd <= 5."""

    def test_truncated_search_reports_no_feasible_candidate_not_infeasible(
        self,
    ) -> None:
        acts = _vendor_actions(20)
        goal = _budget_goal(max_usd=5.0)

        result = pipeline_plan({"done": False}, goal, acts, max_labels=1)
        assert result is not None
        assert result.action_names == ["vendor0"]

        csp = result.metadata.csp
        assert csp is not None
        assert csp.status == CSPStatus.NO_FEASIBLE_CANDIDATE
        assert csp.plans_evaluated == 9
        assert csp.candidates_truncated is True

        assert csp.explanation is not None
        assert csp.explanation.resource_shortfalls[0].key == "usd"
        assert csp.explanation.resource_shortfalls[0].required == 20.0
        assert csp.explanation.resource_shortfalls[0].available_max == 5.0
        assert csp.explanation.resource_shortfalls[0].overrun == pytest.approx(15.0)
        suggestion = csp.explanation.suggestion
        assert "9" in suggestion
        assert "max_alternatives" in suggestion
        assert "relax" not in suggestion.lower()

    def test_raising_max_alternatives_finds_feasible_vendor15(self) -> None:
        acts = _vendor_actions(20)
        goal = _budget_goal(max_usd=5.0)

        result = pipeline_plan(
            {"done": False}, goal, acts, max_alternatives=30, max_labels=1
        )
        assert result is not None
        assert result.action_names == ["vendor15"]

        csp = result.metadata.csp
        assert csp is not None
        assert csp.status in (CSPStatus.OPTIMAL, CSPStatus.FEASIBLE)
        assert csp.plans_evaluated == 20
        assert csp.candidates_truncated is False

    def test_zero_max_alternatives_is_marked_truncated(self) -> None:
        acts = _vendor_actions(5)
        goal = _budget_goal(max_usd=2.0)

        result = pipeline_plan(
            {"done": False}, goal, acts, max_alternatives=0, max_labels=1
        )
        assert result is not None
        csp = result.metadata.csp
        assert csp is not None
        assert csp.status == CSPStatus.NO_FEASIBLE_CANDIDATE
        assert csp.plans_evaluated == 1
        assert csp.candidates_truncated is True


class TestGoapGraphCandidateExhaustionEndToEnd:
    """Full GoapGraph sync and async runs for truncated vs exhausted search."""

    def test_sync_graph_rejects_with_honest_explanation(self) -> None:
        calls: dict[str, int] = {}
        acts = _vendor_actions(20, calls=calls)
        goal = _budget_goal(max_usd=5.0)

        result = GoapGraph(acts, strategy=_FALLBACK).invoke(
            goal=goal, world_state={"done": False}
        )
        assert result["status"] == "no_plan"
        assert calls == {}
        assert result["plan"] is None

        expl = result["no_plan_explanation"]
        assert expl["csp_status"] == CSPStatus.NO_FEASIBLE_CANDIDATE.value
        assert expl["plans_evaluated"] == 9
        assert expl["candidates_truncated"] is True
        assert expl["infeasible_plan"] == ["vendor0"]
        assert expl["resource_shortfalls"][0]["key"] == "usd"
        assert "9" in expl["suggestion"]
        assert "max_alternatives" in expl["suggestion"]
        assert "relax" not in expl["suggestion"].lower()

    async def test_async_graph_rejects_with_honest_explanation(self) -> None:
        calls: dict[str, int] = {}
        acts = _vendor_actions(20, calls=calls)
        goal = _budget_goal(max_usd=5.0)

        result = await GoapGraph(acts, strategy=_FALLBACK).ainvoke(
            goal=goal, world_state={"done": False}
        )
        assert result["status"] == "no_plan"
        assert calls == {}

        expl = result["no_plan_explanation"]
        assert expl["csp_status"] == CSPStatus.NO_FEASIBLE_CANDIDATE.value
        assert expl["plans_evaluated"] == 9
        assert expl["candidates_truncated"] is True
        assert "max_alternatives" in expl["suggestion"]
        assert "relax" not in expl["suggestion"].lower()

    def test_graph_succeeds_when_strategy_raises_max_alternatives(self) -> None:
        calls: dict[str, int] = {}
        acts = _vendor_actions(20, calls=calls)
        goal = _budget_goal(max_usd=5.0)

        graph = GoapGraph(
            acts,
            strategy=TwoPhasePipelineStrategy(max_alternatives=30, max_labels=1),
        )
        result = graph.invoke(goal=goal, world_state={"done": False})
        assert result["status"] == "goal_achieved"
        assert result["plan"].action_names == ["vendor15"]
        assert calls == {"vendor15": 1}

    def test_on_infeasible_execute_runs_and_preserves_truncated_status(self) -> None:
        calls: dict[str, int] = {}
        acts = _vendor_actions(20, calls=calls)
        goal = _budget_goal(max_usd=5.0, on_infeasible="execute")

        graph = GoapGraph(acts, strategy=_FALLBACK)
        compiled = graph.compile(checkpointer=InMemorySaver())
        raw = compiled.invoke(
            graph.initial_state(goal, {"done": False}),
            config={"configurable": {"thread_id": "t-trunc-exec"}},
        )
        restored = rehydrate_state(raw, acts)
        assert restored["status"] == "goal_achieved"
        assert calls == {"vendor0": 1}

        csp = restored["plan"].metadata.csp
        assert csp is not None
        assert csp.status == CSPStatus.NO_FEASIBLE_CANDIDATE
        assert csp.plans_evaluated == 9
        assert csp.candidates_truncated is True


class TestExhaustedSearchStillReportsInfeasible:
    """When enumeration finishes without hitting max_alternatives, keep INFEASIBLE."""

    def test_small_catalog_exhausts_all_candidates(self) -> None:
        calls: dict[str, int] = {}
        # 3 vendors costing usd=20, 19, 18 against max=5 -> all 3 fit under
        # default max_alternatives=8, so the search exhausts the frontier.
        acts = [
            ActionSpec(
                name=f"v{i}",
                effects={"done": True},
                cost=float(1 + i),
                resources={"usd": float(20 - i)},
                execute=lambda ws, n=f"v{i}": (
                    calls.__setitem__(n, 1) or {"done": True}
                ),
            )
            for i in range(3)
        ]
        goal = _budget_goal(max_usd=5.0)

        plan_obj = pipeline_plan({"done": False}, goal, acts, max_labels=1)
        assert plan_obj is not None
        csp = plan_obj.metadata.csp
        assert csp is not None
        assert csp.status == CSPStatus.INFEASIBLE
        assert csp.plans_evaluated == 3
        assert csp.candidates_truncated is False

        result = GoapGraph(acts, strategy=_FALLBACK).invoke(
            goal=goal, world_state={"done": False}
        )
        assert result["status"] == "no_plan"
        assert calls == {}
        expl = result["no_plan_explanation"]
        assert expl["csp_status"] == CSPStatus.INFEASIBLE.value
        assert expl["plans_evaluated"] == 3
        assert expl["candidates_truncated"] is False
        assert "max_alternatives" not in expl["suggestion"]


class TestPreferencesAndSerdeAndViz:
    """Selection truncation visibility, checkpoint compat, and rendering."""

    def test_preference_selection_marks_candidates_truncated_honestly(self) -> None:
        acts = _vendor_actions(20)
        goal = _budget_goal(
            max_usd=25.0,
            objectives={"usd": ObjectiveDirection.MINIMIZE},
        )

        bounded = pipeline_plan(
            {"done": False}, goal, acts, max_alternatives=8, max_labels=1
        )
        assert bounded is not None
        assert bounded.metadata.csp is not None
        assert bounded.metadata.csp.status in (CSPStatus.OPTIMAL, CSPStatus.FEASIBLE)
        assert bounded.metadata.csp.plans_evaluated == 9
        assert bounded.metadata.csp.candidates_truncated is True

        full = pipeline_plan(
            {"done": False}, goal, acts, max_alternatives=30, max_labels=1
        )
        assert full is not None
        assert full.action_names == ["vendor19"]
        assert full.metadata.csp is not None
        assert full.metadata.csp.plans_evaluated == 20
        assert full.metadata.csp.candidates_truncated is False

    def test_csp_metadata_from_dict_defaults_candidates_truncated_false(self) -> None:
        # Older checkpoints without the new field still deserialize cleanly.
        legacy = {
            "status": "infeasible",
            "solver_time_ms": 1.2,
            "resource_usage": [],
            "objective_values": {},
            "schedule": [],
            "makespan": None,
            "plans_evaluated": 1,
            "scale_factor": 1000,
            "explanation": None,
        }
        restored = CSPMetadata.from_dict(legacy)
        assert restored.status == CSPStatus.INFEASIBLE
        assert restored.candidates_truncated is False

    def test_visualization_distinguishes_truncated_from_infeasible(self) -> None:
        acts = _vendor_actions(20)
        goal = _budget_goal(max_usd=5.0)
        plan_obj = pipeline_plan({"done": False}, goal, acts, max_labels=1)
        assert plan_obj is not None

        mermaid_src = plan_obj.to_mermaid()
        ascii_src = plan_obj.to_ascii()
        assert "INFEASIBLE PLAN" not in mermaid_src
        assert "9" in mermaid_src
        assert "max_alternatives" in mermaid_src
        assert "max_alternatives" in ascii_src
