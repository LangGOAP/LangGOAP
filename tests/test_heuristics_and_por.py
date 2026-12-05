"""Tests for delete-relaxation heuristics (h_max, LM-cut, h_add, h_FF) and POR (#156)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.planner.astar import plan
from langgoap.planner.heuristics import (
    RelaxedTask,
    h_add,
    h_ff,
    h_max,
    lm_cut,
)
from langgoap.planner.por import StubbornSetPruner
from langgoap.planner.strategy import AnytimePlanningStrategy, AStarStrategy
from langgoap.state import PlanningState
from tests.benchmarks.classical_domains import (
    blocks_world,
    gripper,
    independent_chains,
    logistics,
    sussman_anomaly,
)


def _replay_satisfies(
    start: PlanningState,
    goal: GoalSpec,
    plan_actions: tuple[ActionSpec, ...],
) -> tuple[PlanningState, float]:
    """Verify every precondition holds along the plan and return (final_state, cost)."""
    cur = start
    total = 0.0
    for act in plan_actions:
        assert cur.satisfies(act.preconditions), (
            f"Action {act.name!r} preconditions {dict(act.preconditions)} "
            f"not met in {cur.to_dict()}"
        )
        ctx = cur.as_context()
        total += act.get_cost(ctx)
        cur = cur.apply(act.get_effects(ctx))
    assert cur.satisfies(
        goal.conditions
    ), f"Goal {dict(goal.conditions)} not satisfied after plan in {cur.to_dict()}"
    return cur, total


class TestHeuristicValues:
    def test_already_satisfied_goal_is_zero(self) -> None:
        actions, goal, _ = independent_chains(2, 3)
        done = PlanningState.from_dict({"c0_2": True, "c1_2": True})
        assert h_max(done, goal, actions) == 0.0
        assert lm_cut(done, goal, actions) == 0.0
        assert h_add(done, goal, actions) == 0.0
        assert h_ff(done, goal, actions) == 0.0

    def test_unreachable_goal_is_infinity(self) -> None:
        actions = [
            ActionSpec(
                name="needs_missing",
                preconditions={"missing": True},
                effects={"done": True},
            )
        ]
        goal = GoalSpec(conditions={"done": True})
        start = PlanningState.from_dict({})
        assert math.isinf(h_max(start, goal, actions))
        assert math.isinf(lm_cut(start, goal, actions))
        assert math.isinf(h_add(start, goal, actions))
        assert math.isinf(h_ff(start, goal, actions))

    def test_independent_chains_exact_values(self) -> None:
        actions, goal, start = independent_chains(4, 3)
        # Longest chain is 3; sum across all 4 chains is 12.
        assert h_max(start, goal, actions) == pytest.approx(3.0)
        assert lm_cut(start, goal, actions) == pytest.approx(12.0)
        assert h_add(start, goal, actions) == pytest.approx(12.0)
        assert h_ff(start, goal, actions) == pytest.approx(12.0)

    def test_shared_subplan_h_ff_avoids_double_counting(self) -> None:
        # One expensive setup action enables two goal actions:
        # setup (cost 10) -> {ready: True}; g1 (cost 1) -> {a: True}; g2 (cost 1) -> {b: True}
        # True optimal cost = 12.
        # h_add double-counts setup: (10 + 1) + (10 + 1) = 22.
        # h_ff extracts {setup, g1, g2} once: 12.
        # lm_cut cuts {setup} (10) + {g1} (1) + {g2} (1) = 12 (admissible & exact!).
        actions = [
            ActionSpec("setup", {}, {"ready": True}, cost=10.0),
            ActionSpec("g1", {"ready": True}, {"a": True}, cost=1.0),
            ActionSpec("g2", {"ready": True}, {"b": True}, cost=1.0),
        ]
        goal = GoalSpec(conditions={"a": True, "b": True})
        start = PlanningState.from_dict({})
        assert h_max(start, goal, actions) == pytest.approx(11.0)
        assert lm_cut(start, goal, actions) == pytest.approx(12.0)
        assert h_ff(start, goal, actions) == pytest.approx(12.0)
        assert h_add(start, goal, actions) == pytest.approx(22.0)

    def test_admissibility_dominance_hierarchy_across_classical_domains(self) -> None:
        """0 <= h_max(s) <= lm_cut(s) <= h*(s) at every state along optimal plans."""
        problems = [
            ("chains_3x3", independent_chains(3, 3, chain_costs=(1.0, 2.0, 3.0))),
            ("sussman", sussman_anomaly()),
            ("gripper_2", gripper(2)),
            ("logistics_2x1", logistics(n_cities=2, n_packages=1)),
        ]
        for label, (actions, goal, start) in problems:
            optimal = plan(
                start,
                goal,
                actions,
                heuristic="goal_count",
                partial_order_reduction=False,
            )
            assert optimal is not None, label
            task = RelaxedTask.compile(goal.conditions, actions, start=start)
            # Walk states along optimal plan from start to goal; remaining optimal cost is exact.
            states = [start, *optimal.expected_states]
            remaining_costs: list[float] = [0.0] * len(states)
            running = 0.0
            for idx in range(len(optimal.actions) - 1, -1, -1):
                running += float(optimal.actions[idx].cost)  # type: ignore[arg-type]
                remaining_costs[idx] = running

            for st, true_h_star in zip(states, remaining_costs):
                hm = task.h_max(st)
                lc = task.lm_cut(st)
                assert 0.0 <= hm <= lc + 1e-9, f"{label}: h_max={hm} > lm_cut={lc}"
                assert (
                    lc <= true_h_star + 1e-9
                ), f"{label}: lm_cut={lc} overestimated h*={true_h_star}"

    def test_dynamic_effects_are_sound_in_admissible_heuristics(self) -> None:
        def dyn_eff(ws: dict[str, Any]) -> dict[str, Any]:
            return {"a": True, "b": True}

        actions = [
            ActionSpec(
                "dyn",
                {},
                dyn_eff,
                effect_keys=frozenset({"a", "b"}),
                cost=2.0,
            ),
            ActionSpec("slow_a", {}, {"a": True}, cost=5.0),
            ActionSpec("slow_b", {}, {"b": True}, cost=5.0),
        ]
        goal = GoalSpec(conditions={"a": True, "b": True})
        start = PlanningState.from_dict({})
        # True optimal cost is 2.0 via dyn; admissible heuristics must be <= 2.0.
        assert h_max(start, goal, actions) <= 2.0 + 1e-9
        assert lm_cut(start, goal, actions) <= 2.0 + 1e-9
        result = plan(start, goal, actions, heuristic="lm_cut")
        assert result is not None
        assert result.total_cost == pytest.approx(2.0)

    def test_state_dependent_callable_cost_preserves_optimality(self) -> None:
        actions = [
            ActionSpec("discount", {}, {"cheap": True}, cost=1.0),
            ActionSpec(
                "finish",
                {},
                {"done": True},
                cost=lambda ws: 1.0 if ws.get("cheap") else 10.0,
                cost_keys=("cheap",),
            ),
        ]
        goal = GoalSpec(conditions={"done": True})
        for heuristic in ("goal_count", "h_max", "lm_cut"):
            for por in (False, True):
                res = plan(
                    {},
                    goal,
                    actions,
                    heuristic=heuristic,  # type: ignore[arg-type]
                    partial_order_reduction=por,
                )
                assert res is not None
                assert res.total_cost == pytest.approx(2.0)
                assert res.action_names == ["discount", "finish"]


class TestOptimalAndFastSearch:
    def test_7x5_independent_chains_expansions_collapse(self) -> None:
        """Issue #156 reproduction: 7x5 chains took 279,936 nodes under goal_count."""
        actions, goal, start = independent_chains(7, 5)

        # Optimal default ("auto"): the classic search spends its escalation
        # budget, then goal_count + POR solves 7x5 in ~36 more expansions.
        from langgoap.planner.astar import AUTO_ESCALATE_AFTER

        opt = plan(start, goal, actions)
        assert opt is not None
        _, cost = _replay_satisfies(start, goal, opt.actions)
        assert cost == pytest.approx(35.0)
        assert opt.metadata.nodes_explored <= AUTO_ESCALATE_AFTER + 40

        # LM-cut alone (without POR) also collapses 279,936 -> ~36 expansions!
        opt_no_por = plan(
            start, goal, actions, heuristic="lm_cut", partial_order_reduction=False
        )
        assert opt_no_por is not None
        assert opt_no_por.total_cost == pytest.approx(35.0)
        assert opt_no_por.metadata.nodes_explored <= 40

        # POR alone (even with plain goal_count heuristic) collapses 279,936 -> ~36 expansions!
        por_only = plan(
            start, goal, actions, heuristic="goal_count", partial_order_reduction=True
        )
        assert por_only is not None
        assert por_only.total_cost == pytest.approx(35.0)
        assert por_only.metadata.nodes_explored <= 40

        # Additive and FF heuristics without POR also collapse expansions!
        for h_name in ("h_add", "h_ff"):
            fast = plan(
                start,
                goal,
                actions,
                heuristic=h_name,  # type: ignore[arg-type]
                partial_order_reduction=False,
            )
            assert fast is not None
            assert fast.total_cost == pytest.approx(35.0)
            assert fast.metadata.nodes_explored <= 40

    @pytest.mark.parametrize("heuristic", ["h_max", "lm_cut"])
    @pytest.mark.parametrize("por", [False, True])
    def test_optimality_matches_baseline_on_classical_domains(
        self, heuristic: str, por: bool
    ) -> None:
        problems = [
            ("sussman", sussman_anomaly(), 6.0),
            (
                "blocks_4",
                blocks_world(
                    [["a", "b", "c", "d"]],
                    {"on_d": "table", "on_c": "d", "on_b": "c", "on_a": "b"},
                ),
                None,
            ),
            ("gripper_2", gripper(2), 5.0),
            ("gripper_3", gripper(3), 9.0),
            ("logistics_2x1", logistics(n_cities=2, n_packages=1), None),
        ]
        for label, (actions, goal, start), known_opt in problems:
            if known_opt is None:
                baseline = plan(
                    start,
                    goal,
                    actions,
                    heuristic="goal_count",
                    partial_order_reduction=False,
                )
                assert baseline is not None, label
                expected_cost = baseline.total_cost
            else:
                expected_cost = known_opt

            result = plan(
                start,
                goal,
                actions,
                heuristic=heuristic,  # type: ignore[arg-type]
                partial_order_reduction=por,
            )
            assert result is not None, f"{label} with {heuristic} por={por}"
            _, replayed_cost = _replay_satisfies(start, goal, result.actions)
            assert replayed_cost == pytest.approx(
                expected_cost
            ), f"{label}: expected optimal {expected_cost}, got {replayed_cost}"

    def test_gripper_4_and_logistics_2x2_benefit_dramatically(self) -> None:
        for label, problem, max_nodes in [
            ("gripper_4", gripper(4), 600),
            ("logistics_2x2", logistics(n_cities=2, n_packages=2), 600),
        ]:
            actions, goal, start = problem
            baseline = plan(
                start,
                goal,
                actions,
                heuristic="goal_count",
                partial_order_reduction=False,
            )
            improved = plan(
                start, goal, actions, heuristic="lm_cut", partial_order_reduction=True
            )
            assert baseline is not None and improved is not None, label
            _replay_satisfies(start, goal, improved.actions)
            assert improved.total_cost == pytest.approx(baseline.total_cost)
            assert improved.metadata.nodes_explored < baseline.metadata.nodes_explored
            assert improved.metadata.nodes_explored <= max_nodes

    def test_weighted_and_anytime_strategies_use_strong_heuristics(self) -> None:
        actions, goal, start = independent_chains(7, 5)

        weighted = AStarStrategy(heuristic="h_ff", weight=2.0).plan(
            start, goal, actions
        )
        assert weighted is not None
        assert weighted.total_cost == pytest.approx(35.0)
        assert weighted.metadata.nodes_explored <= 40

        anytime = AnytimePlanningStrategy(time_budget_ms=5_000).plan(
            start, goal, actions
        )
        assert anytime is not None
        assert anytime.total_cost == pytest.approx(35.0)

    def test_invalid_heuristic_name_raises(self) -> None:
        actions, goal, start = independent_chains(1, 2)
        with pytest.raises(ValueError, match="heuristic"):
            plan(start, goal, actions, heuristic="bogus")  # type: ignore[arg-type]


class TestStubbornSetPorSoundness:
    def test_commuting_chains_pruned_to_single_branch(self) -> None:
        actions, goal, start = independent_chains(5, 3)
        pruner = StubbornSetPruner.build(goal.conditions, actions)
        assert pruner is not None
        applicable = [a for a in actions if start.satisfies(a.preconditions)]
        assert len(applicable) == 5
        reduced = pruner.prune(start, applicable)
        assert len(reduced) == 1

    def test_interfering_competing_actions_are_both_kept(self) -> None:
        # Both actions write 'choice' to different values; only choice='fast' enables finish.
        actions = [
            ActionSpec("pick_slow", {}, {"choice": "slow"}, cost=1.0),
            ActionSpec("pick_fast", {}, {"choice": "fast"}, cost=1.0),
            ActionSpec("finish", {"choice": "fast"}, {"done": True}, cost=1.0),
        ]
        goal = GoalSpec(conditions={"done": True})
        res = plan({}, goal, actions, partial_order_reduction=True)
        assert res is not None
        assert res.action_names == ["pick_fast", "finish"]

    def test_single_use_actions_work_soundly_with_por(self) -> None:
        actions = [
            ActionSpec("step_a", {}, {"a": True}, can_rerun=False, cost=1.0),
            ActionSpec(
                "step_b",
                {"a": True},
                {"b": True},
                can_rerun=False,
                cost=1.0,
            ),
            ActionSpec("other", {}, {"c": True}, can_rerun=False, cost=1.0),
        ]
        goal = GoalSpec(conditions={"b": True, "c": True})
        res = plan({}, goal, actions, partial_order_reduction=True)
        assert res is not None
        assert res.total_cost == pytest.approx(3.0)
        _replay_satisfies(PlanningState.from_dict({}), goal, res.actions)

    def test_por_disabled_for_undeclared_callable_cost_and_dynamic_effects(
        self,
    ) -> None:
        undeclared = [
            ActionSpec("a", {}, {"x": True}, cost=lambda ws: 1.0),
        ]
        assert StubbornSetPruner.build({"x": True}, undeclared) is None

        dynamic = [
            ActionSpec(
                "dyn",
                {},
                lambda ws: {"x": True},
                effect_keys=frozenset({"x"}),
            ),
        ]
        assert StubbornSetPruner.build({"x": True}, dynamic) is None
