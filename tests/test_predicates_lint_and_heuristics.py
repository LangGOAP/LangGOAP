"""Unit tests for predicate support in predicates.py, lint.py, heuristics.py, and por.py (#157, phase 3)."""

from __future__ import annotations

import math
from decimal import Decimal
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, PlanningState, plan
from langgoap.lint import LintSeverity, validate_domain
from langgoap.planner.heuristics import h_add, h_ff, h_max, lm_cut
from langgoap.planner.por import StubbornSetPruner, _actions_interfere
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
    is_satisfiable,
    is_satisfiable_when_present,
)


class TestPredicateSatisfiability:
    @pytest.mark.parametrize(
        "cond",
        [
            42,
            Eq(1),
            Eq(True),
            Ge(10),
            Gt(5),
            Lt(0),
            Le(0),
            In("a", "b"),
            Absent(),
            Not(True),
            Not(Absent()),
            AnyOf(Gt(10), Lt(0)),
            # 5 < x < 6 (via De Morgan)
            Not(AnyOf(Not(Gt(5)), Not(Lt(6)))),
            # 5 <= x <= 5 (exact point 5)
            Not(AnyOf(Not(Ge(5)), Not(Le(5)))),
            # Very close floats: 1.0 < x < 1.0 + 1e-15
            Not(AnyOf(Not(Gt(1.0)), Not(Lt(1.0 + 1e-15)))),
            # Decimal exact midpoint
            Not(AnyOf(Not(Gt(Decimal("0.1"))), Not(Lt(Decimal("0.2"))))),
            # Non-number or absent satisfies Not(AnyOf(Le(5), Gt(5)))
            Not(AnyOf(Le(5), Gt(5))),
        ],
    )
    def test_satisfiable_predicates(self, cond: Any) -> None:
        assert is_satisfiable(cond) is True

    @pytest.mark.parametrize(
        "cond",
        [
            # Gt(5) AND Lt(3)
            Not(AnyOf(Not(Gt(5)), Not(Lt(3)))),
            # Gt(5) AND Le(5)
            Not(AnyOf(Not(Gt(5)), Not(Le(5)))),
            # Ge(5) AND Lt(5)
            Not(AnyOf(Not(Ge(5)), Not(Lt(5)))),
            # Eq(1) AND Eq(2)
            Not(AnyOf(Not(Eq(1)), Not(Eq(2)))),
            # Eq(1) AND Eq(True) (strict equality!)
            Not(AnyOf(Not(Eq(1)), Not(Eq(True)))),
            # Absent() AND Eq(None)
            Not(AnyOf(Not(Absent()), Not(Eq(None)))),
            # Tautology negated: Not(Absent() OR Not(Absent()))
            Not(AnyOf(Absent(), Not(Absent()))),
            # x > +inf and x < -inf are impossible
            Gt(float("inf")),
            Lt(float("-inf")),
            AnyOf(Gt(float("inf")), Lt(float("-inf"))),
            # Plain NaN never equals itself
            float("nan"),
        ],
    )
    def test_unsatisfiable_predicates(self, cond: Any) -> None:
        assert is_satisfiable(cond) is False

    def test_satisfiable_when_present_distinguishes_absent(self) -> None:
        assert is_satisfiable_when_present(Absent()) is False
        assert is_satisfiable_when_present(Not(Absent())) is True
        assert is_satisfiable_when_present(AnyOf(Absent(), Eq(None))) is True
        assert is_satisfiable_when_present(Not(True)) is True
        assert is_satisfiable_when_present(Ge(10)) is True
        assert is_satisfiable_when_present(Gt(float("inf"))) is False


class TestLintWithPredicates:
    def test_threshold_effect_satisfies_ge_goal_and_precondition(self) -> None:
        actions = [
            ActionSpec("heat", {}, {"temp": 100}),
            ActionSpec("boil", {"temp": Ge(90)}, {"boiled": True}),
        ]
        findings = validate_domain(actions, GoalSpec({"boiled": True}), {})
        assert [f for f in findings if f.severity is not LintSeverity.INFO] == []

    def test_threshold_effect_too_low_flags_unproducible_and_unreachable(self) -> None:
        actions = [
            ActionSpec("warm", {}, {"temp": 50}),
            ActionSpec("boil", {"temp": Ge(90)}, {"boiled": True}),
        ]
        findings = validate_domain(actions, GoalSpec({"temp": Ge(90)}), {})
        codes = {f.code: f for f in findings}
        assert "unproducible-precondition" in codes
        assert codes["unproducible-precondition"].actions == ("boil",)
        assert "unreachable-goal" in codes
        assert codes["unreachable-goal"].severity is LintSeverity.ERROR

    def test_strict_eq_predicate_rejects_bool_int_mismatch_in_lint(self) -> None:
        actions = [ActionSpec("set_one", {}, {"flag": 1})]
        findings = validate_domain(actions, GoalSpec({"flag": Eq(True)}), {})
        codes = {f.code: f for f in findings}
        assert "unreachable-goal" in codes
        assert codes["unreachable-goal"].severity is LintSeverity.ERROR

    def test_absent_goal_with_present_start_is_unreachable_even_with_dynamic_effect(
        self,
    ) -> None:
        actions = [
            ActionSpec(
                "dyn",
                {},
                lambda ws: {"ticket": "X"},
                effect_keys=frozenset({"ticket"}),
            )
        ]
        # Dynamic effects can set keys, never delete them -> Absent() stays unreachable.
        findings = validate_domain(
            actions, GoalSpec({"ticket": Absent()}), {"ticket": "T-1"}
        )
        codes = {f.code: f for f in findings}
        assert "unreachable-goal" in codes
        assert codes["unreachable-goal"].severity is LintSeverity.ERROR

    def test_unsatisfiable_predicate_does_not_double_report_unreachable(self) -> None:
        impossible = Not(AnyOf(Not(Gt(5)), Not(Lt(3))))
        findings = validate_domain([], GoalSpec({"x": impossible}), {})
        codes = [f.code for f in findings]
        assert codes == ["unsatisfiable-predicate"]

    def test_dominated_action_respects_strict_effect_types_and_predicate_implication(
        self,
    ) -> None:
        # With predicates in catalog, effects {x: 1} and {x: True} are NOT equivalent.
        actions_typed = [
            ActionSpec("a_int", {"go": Eq(True)}, {"x": 1}, cost=1.0),
            ActionSpec("a_bool", {"go": Eq(True)}, {"x": True}, cost=2.0),
        ]
        codes = {f.code for f in validate_domain(actions_typed)}
        assert "dominated-action" not in codes

        # Cheaper action with weaker predicate precondition (Ge(10) vs Ge(20)) dominates.
        actions_dom = [
            ActionSpec("broad_cheap", {"x": Ge(10)}, {"done": True}, cost=1.0),
            ActionSpec("narrow_dear", {"x": Ge(20)}, {"done": True}, cost=5.0),
        ]
        dom = [f for f in validate_domain(actions_dom) if f.code == "dominated-action"]
        assert len(dom) == 1
        assert dom[0].actions == ("narrow_dear", "broad_cheap")


class TestRelaxedHeuristicsWithPredicates:
    def test_predicate_goal_and_precondition_exact_heuristic_values(self) -> None:
        actions = [
            ActionSpec("step1", {"ticket": Absent()}, {"wait": 25}, cost=3.0),
            ActionSpec("step2", {"wait": Ge(20)}, {"status": "ready"}, cost=4.0),
        ]
        goal = GoalSpec({"status": In("ready", "served")})
        start = PlanningState.from_dict({})

        assert h_max(start, goal, actions) == pytest.approx(7.0)
        assert lm_cut(start, goal, actions) == pytest.approx(7.0)
        assert h_add(start, goal, actions) == pytest.approx(7.0)
        assert h_ff(start, goal, actions) == pytest.approx(7.0)

    def test_unsatisfiable_absent_goal_returns_infinity(self) -> None:
        actions = [ActionSpec("a", {}, {"x": 1}, cost=1.0)]
        goal = GoalSpec({"x": Absent()})
        start = PlanningState.from_dict({"x": 0})
        assert math.isinf(h_max(start, goal, actions))
        assert math.isinf(lm_cut(start, goal, actions))
        assert math.isinf(h_add(start, goal, actions))
        assert math.isinf(h_ff(start, goal, actions))

    def test_strict_eq_distinguishes_int_and_bool_in_heuristics(self) -> None:
        actions = [
            ActionSpec("make_int", {}, {"flag": 1}, cost=1.0),
            ActionSpec("make_bool", {}, {"flag": True}, cost=5.0),
        ]
        goal = GoalSpec({"flag": Eq(True)})
        start = PlanningState.from_dict({})
        assert h_max(start, goal, actions) == pytest.approx(5.0)
        assert lm_cut(start, goal, actions) == pytest.approx(5.0)
        assert h_ff(start, goal, actions) == pytest.approx(5.0)

    def test_dynamic_effects_over_approximate_predicate_but_not_absent(self) -> None:
        actions = [
            ActionSpec(
                "dyn",
                {},
                lambda ws: {"score": 50},
                effect_keys=frozenset({"score"}),
                cost=2.0,
            ),
            ActionSpec("slow", {}, {"score": 50}, cost=10.0),
        ]
        start = PlanningState.from_dict({"score": 0})
        assert lm_cut(start, GoalSpec({"score": Ge(20)}), actions) <= 2.0 + 1e-9
        assert math.isinf(lm_cut(start, GoalSpec({"score": Absent()}), actions))


class TestPorWithPredicates:
    def test_interference_checks_predicate_disabling_and_strict_effects(self) -> None:
        write_high = ActionSpec("w_high", {}, {"x": 25})
        write_low = ActionSpec("w_low", {}, {"x": 10})
        needs_ge20 = ActionSpec("need_ge20", {"x": Ge(20)}, {"y": True})
        needs_absent = ActionSpec("need_abs", {"x": Absent()}, {"y": True})
        write_int = ActionSpec("w_int", {}, {"f": 1})
        write_bool = ActionSpec("w_bool", {}, {"f": True})

        # write_high (25) satisfies Ge(20) -> does NOT disable needs_ge20
        assert _actions_interfere(write_high, needs_ge20, strict=True) is False
        # write_low (10) violates Ge(20) -> DOES disable needs_ge20
        assert _actions_interfere(write_low, needs_ge20, strict=True) is True
        # write_high sets x -> disables Absent()
        assert _actions_interfere(write_high, needs_absent, strict=True) is True
        # strict mode: f=1 vs f=True is an effect-effect conflict
        assert _actions_interfere(write_int, write_bool, strict=True) is True

    def test_por_prunes_commuting_predicate_chains_to_single_branch(self) -> None:
        actions = [
            ActionSpec("c0_0", {}, {"x0": 10}),
            ActionSpec("c0_1", {"x0": Ge(10)}, {"x0": 20}),
            ActionSpec("c1_0", {}, {"x1": 10}),
            ActionSpec("c1_1", {"x1": Ge(10)}, {"x1": 20}),
        ]
        goal = GoalSpec({"x0": Ge(20), "x1": Ge(20)})
        start = PlanningState.from_dict({})
        pruner = StubbornSetPruner.build(goal.conditions, actions)
        assert pruner is not None
        applicable = [a for a in actions if start.satisfies(a.preconditions)]
        assert len(applicable) == 2
        reduced = pruner.prune(start, applicable)
        assert len(reduced) == 1

    def test_por_keeps_action_disabled_by_absent_conflict(self) -> None:
        # Ordering matters: must run use_while_absent BEFORE set_x writes x!
        actions = [
            ActionSpec("set_x", {}, {"x": 1}, cost=1.0),
            ActionSpec("use_while_absent", {"x": Absent()}, {"used": True}, cost=1.0),
        ]
        goal = GoalSpec({"x": Eq(1), "used": True})
        res = plan({}, goal, actions, partial_order_reduction=True)
        assert res is not None
        assert res.action_names == ["use_while_absent", "set_x"]
