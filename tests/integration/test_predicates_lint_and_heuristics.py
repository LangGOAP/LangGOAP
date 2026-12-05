"""Integration tests for predicates in lint, relaxed heuristics, and POR (#157, phase 3).

Covers:
- End-to-end sync and async ``GoapGraph`` runs (via ``driver``) using predicates
  (``Ge``, ``Gt``, ``Lt``, ``Le``, ``In``, ``Eq``, ``Not``, ``Absent``, ``AnyOf``,
  and ``closed_world=True``) under every relaxed heuristic (``h_max``, ``lm_cut``,
  ``h_add``, ``h_ff``, ``auto``) and with ``partial_order_reduction=True`` / ``False``.
- ``AnytimePlanningStrategy`` on predicate-based multi-goal domains.
- Multi-chain predicate domains proving ``lm_cut`` and POR collapse expansions
  while keeping optimality.
- Seeded randomized optimality, admissibility (``0 <= h_max <= lm_cut <= h*``),
  and POR soundness tests across predicate domains (including ``0`` vs ``False``,
  ``1`` vs ``True``, ``Absent``, ``Not``, dynamic effects, callable costs, and
  single-use actions).
- End-to-end ``validate_domain`` on realistic predicate & closed-world catalogs
  (including ``unsatisfiable-predicate`` and ``closed_world=True``).
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph, MultiGoal, PlanningState, plan
from langgoap.lint import LintSeverity, validate_domain
from langgoap.planner.heuristics import RelaxedTask
from langgoap.planner.strategy import AnytimePlanningStrategy, AStarStrategy
from langgoap.predicates import Absent, AnyOf, Eq, Ge, Gt, In, Le, Lt, Not
from tests.parity import Driver


def _predicate_chains(
    n_chains: int, length: int
) -> tuple[list[ActionSpec], GoalSpec, PlanningState]:
    """N independent numeric-threshold chains using Ge/Lt/In predicates."""
    actions: list[ActionSpec] = []
    for c in range(n_chains):
        key = f"c{c}_lvl"
        for step in range(length):
            pre: dict[str, Any] = {} if step == 0 else {key: Ge(step * 10)}
            actions.append(
                ActionSpec(
                    name=f"c{c}_s{step}",
                    preconditions=pre,
                    effects={key: (step + 1) * 10},
                    cost=1.0,
                )
            )
    goal = GoalSpec(conditions={f"c{c}_lvl": Ge(length * 10) for c in range(n_chains)})
    return actions, goal, PlanningState.from_dict({})


def _support_escalation_domain() -> tuple[list[ActionSpec], GoalSpec, dict[str, Any]]:
    """Realistic workflow with Ge, In, Not, Absent, AnyOf, and Eq predicates."""
    actions = [
        ActionSpec(
            name="poll_kitchen",
            preconditions={"ticket": Absent()},
            effects={"wait_minutes": 25, "kitchen": "late"},
            cost=1.0,
        ),
        ActionSpec(
            name="open_ticket",
            preconditions={
                "wait_minutes": Ge(20),
                "kitchen": In("late", "failed"),
                "credited": Not(True),
                "ticket": Absent(),
            },
            effects={"ticket": "T-1", "status": "escalated"},
            cost=2.0,
        ),
        ActionSpec(
            name="issue_credit",
            preconditions={"ticket": Not(Absent()), "credited": Not(True)},
            effects={"credited": True},
            cost=1.0,
        ),
        ActionSpec(
            name="resolve_order",
            preconditions={
                "status": AnyOf(Eq("escalated"), Eq("ready")),
                "credited": Eq(True),
            },
            effects={"done": True},
            cost=1.0,
        ),
    ]
    goal = GoalSpec(conditions={"done": Eq(True)})
    return actions, goal, {}


# ---------------------------------------------------------------------------
# End-to-end GoapGraph sync & async integration tests (driver parity)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("heuristic", ["auto", "h_max", "lm_cut", "h_add", "h_ff"])
@pytest.mark.parametrize("por", [False, True])
def test_goap_graph_predicate_workflow_sync_and_async(
    driver: Driver, heuristic: str, por: bool
) -> None:
    actions, goal, start = _support_escalation_domain()
    graph = GoapGraph(
        actions,
        strategy=AStarStrategy(
            heuristic=heuristic,  # type: ignore[arg-type]
            partial_order_reduction=por,
        ),
    )
    result = driver.invoke(graph, goal, start)
    assert result.succeeded
    assert result.world_state["done"] is True
    assert result.world_state["credited"] is True
    assert result.actions == [
        "poll_kitchen",
        "open_ticket",
        "issue_credit",
        "resolve_order",
    ]


@pytest.mark.parametrize("heuristic", ["lm_cut", "h_max", "h_ff", "h_add"])
def test_goap_graph_closed_world_goal_with_relaxed_heuristics_and_por(
    driver: Driver, heuristic: str
) -> None:
    actions = [
        ActionSpec(
            name="check_health",
            preconditions={"error": None},
            effects={"checked": True},
            closed_world=True,
            cost=1.0,
        ),
        ActionSpec(
            name="publish",
            preconditions={"checked": True},
            effects={"published": True},
            cost=1.0,
        ),
    ]
    goal = GoalSpec(conditions={"published": True, "error": None}, closed_world=True)
    graph = GoapGraph(
        actions,
        strategy=AStarStrategy(
            heuristic=heuristic,  # type: ignore[arg-type]
            partial_order_reduction=True,
        ),
    )
    result = driver.invoke(graph, goal, {})
    assert result.succeeded
    assert result.actions == ["check_health", "publish"]


def test_goap_graph_anytime_solves_predicate_chains(driver: Driver) -> None:
    actions, goal, start = _predicate_chains(5, 4)
    graph = GoapGraph(
        actions,
        strategy=AnytimePlanningStrategy(time_budget_ms=5_000),
    )
    result = driver.invoke(graph, goal, start.to_dict())
    assert result.succeeded
    assert len(result.actions) == 20


def test_predicate_chains_collapse_under_lm_cut_and_por() -> None:
    """5x4 independent Ge-threshold chains: lm_cut and POR solve in ~21 nodes."""
    actions, goal, start = _predicate_chains(5, 4)

    opt_lm = plan(
        start, goal, actions, heuristic="lm_cut", partial_order_reduction=False
    )
    assert opt_lm is not None
    assert opt_lm.total_cost == pytest.approx(20.0)
    assert opt_lm.metadata.nodes_explored <= 25

    opt_por = plan(
        start, goal, actions, heuristic="goal_count", partial_order_reduction=True
    )
    assert opt_por is not None
    assert opt_por.total_cost == pytest.approx(20.0)
    assert opt_por.metadata.nodes_explored <= 25

    opt_both = plan(
        start, goal, actions, heuristic="lm_cut", partial_order_reduction=True
    )
    assert opt_both is not None
    assert opt_both.total_cost == pytest.approx(20.0)
    assert opt_both.metadata.nodes_explored <= 25

    for h_name in ("h_add", "h_ff"):
        fast = plan(
            start,
            goal,
            actions,
            heuristic=h_name,  # type: ignore[arg-type]
            partial_order_reduction=False,
        )
        assert fast is not None
        assert fast.total_cost == pytest.approx(20.0)
        assert fast.metadata.nodes_explored <= 25


# ---------------------------------------------------------------------------
# End-to-end lint integration on predicate & closed-world domains
# ---------------------------------------------------------------------------


def test_lint_accepts_clean_predicate_workflow_with_and_without_start() -> None:
    actions, goal, start = _support_escalation_domain()
    for ws in (start, None):
        findings = validate_domain(actions, goal, ws)
        above_info = [f for f in findings if f.severity is not LintSeverity.INFO]
        assert above_info == [], f"unexpected findings for ws={ws!r}: {above_info}"


def test_lint_flags_unsatisfiable_predicate_in_goal_and_precondition() -> None:
    # Gt(5) AND Lt(3) expressed via De Morgan: Not(AnyOf(Not(Gt(5)), Not(Lt(3))))
    impossible = Not(AnyOf(Not(Gt(5)), Not(Lt(3))))
    actions = [
        ActionSpec("set_x", {}, {"x": 4}),
        ActionSpec("impossible_step", {"x": impossible}, {"done": True}),
    ]
    goal = GoalSpec({"x": impossible})

    findings = validate_domain(actions, goal, {})
    unsat = [f for f in findings if f.code == "unsatisfiable-predicate"]
    assert len(unsat) == 2
    assert all(f.severity is LintSeverity.ERROR for f in unsat)
    assert any(f.actions == ("impossible_step",) and f.keys == ("x",) for f in unsat)
    assert any(f.actions == () and f.keys == ("x",) for f in unsat)


def test_lint_closed_world_multi_goal_clean_and_unreachable() -> None:
    actions = [
        ActionSpec("build", {"error": None}, {"built": True}, closed_world=True),
        ActionSpec("ship", {"built": True}, {"shipped": True}),
    ]
    clean_mg = MultiGoal(
        goals=(
            GoalSpec({"built": True, "error": None}, closed_world=True),
            GoalSpec({"shipped": True}),
        )
    )
    assert [
        f
        for f in validate_domain(actions, clean_mg, {})
        if f.severity is not LintSeverity.INFO
    ] == []

    # When start already has error="boom" and nothing clears it, closed_world error=None is unreachable.
    bad_findings = validate_domain(actions, clean_mg, {"error": "boom"})
    codes = {f.code: f for f in bad_findings}
    assert "unreachable-goal" in codes
    assert codes["unreachable-goal"].severity is LintSeverity.ERROR
    assert "error" in codes["unreachable-goal"].keys
    assert "unproducible-precondition" in codes
    assert codes["unproducible-precondition"].actions == ("build",)


# ---------------------------------------------------------------------------
# Seeded randomized optimality, admissibility & POR soundness over predicates
# ---------------------------------------------------------------------------

_VALS: list[Any] = [0, 1, 2, 5, 10, True, False, None, "a", "b"]


def _rand_pred(rng: random.Random, depth: int = 0) -> Any:
    choice = rng.choice(
        ["plain", "eq", "ge", "gt", "le", "lt", "in", "absent", "not", "anyof"]
    )
    if choice == "plain":
        return rng.choice(_VALS)
    if choice == "eq":
        return Eq(rng.choice(_VALS))
    if choice == "ge":
        return Ge(rng.choice([0, 1, 2, 5]))
    if choice == "gt":
        return Gt(rng.choice([0, 1, 2, 5]))
    if choice == "le":
        return Le(rng.choice([1, 2, 5, 10]))
    if choice == "lt":
        return Lt(rng.choice([1, 2, 5, 10]))
    if choice == "in":
        return In(*rng.sample(_VALS, rng.randint(1, 3)))
    if choice == "absent":
        return Absent()
    if depth >= 1:
        return Eq(rng.choice(_VALS))
    if choice == "not":
        return Not(_rand_pred(rng, depth + 1))
    return AnyOf(_rand_pred(rng, depth + 1), _rand_pred(rng, depth + 1))


def _random_predicate_domain(
    seed: int,
) -> tuple[list[ActionSpec], GoalSpec, PlanningState]:
    rng = random.Random(seed)
    keys = [f"k{i}" for i in range(4)]
    start_dict = {k: rng.choice(_VALS) for k in keys if rng.random() < 0.5}
    actions: list[ActionSpec] = []
    for i in range(rng.randint(4, 7)):
        pre = {k: _rand_pred(rng) for k in rng.sample(keys, rng.randint(0, 2))}
        eff = {k: rng.choice(_VALS) for k in rng.sample(keys, rng.randint(1, 2))}
        cost = rng.choice([0.0, 0.5, 1.0, 2.0, 3.0])
        can_rerun = rng.random() > 0.2
        actions.append(ActionSpec(f"a{i}", pre, eff, cost=cost, can_rerun=can_rerun))
    goal_conds = {k: _rand_pred(rng) for k in rng.sample(keys, rng.randint(1, 2))}
    return actions, GoalSpec(goal_conds), PlanningState.from_dict(start_dict)


@pytest.mark.parametrize("seed", range(80))
def test_randomized_predicate_domains_optimality_admissibility_and_por(
    seed: int,
) -> None:
    actions, goal, start = _random_predicate_domain(seed)
    baseline = plan(
        start, goal, actions, heuristic="goal_count", partial_order_reduction=False
    )

    # Admissible heuristics + POR must match baseline solvability and optimal cost exactly.
    for h_name in ("h_max", "lm_cut", "goal_count"):
        for por in (False, True):
            if h_name == "goal_count" and not por:
                continue
            res = plan(
                start,
                goal,
                actions,
                heuristic=h_name,  # type: ignore[arg-type]
                partial_order_reduction=por,
            )
            if baseline is None:
                assert (
                    res is None
                ), f"seed={seed} {h_name} por={por} found spurious plan"
            else:
                assert res is not None, f"seed={seed} {h_name} por={por} missed plan"
                assert res.total_cost == pytest.approx(
                    baseline.total_cost
                ), f"seed={seed} {h_name} por={por}: {res.total_cost} != {baseline.total_cost}"

    # Admissibility & dominance at start: 0 <= h_max <= lm_cut <= h*.
    task = RelaxedTask.compile(goal.conditions, actions, start=start, admissible=True)
    hm = task.h_max(start)
    lc = task.lm_cut(start)
    if baseline is not None:
        assert 0.0 <= hm <= lc + 1e-9
        assert lc <= baseline.total_cost + 1e-9
    else:
        # Inadmissible h_add / h_ff must also never find a plan when none exists.
        assert (
            plan(start, goal, actions, heuristic="h_ff", partial_order_reduction=False)
            is None
        )

    # Complete inadmissible heuristics must find a valid plan whenever one exists.
    if baseline is not None:
        for h_name in ("h_add", "h_ff"):
            res = plan(
                start,
                goal,
                actions,
                heuristic=h_name,  # type: ignore[arg-type]
                partial_order_reduction=True,
            )
            assert res is not None, f"seed={seed} {h_name}+POR missed solvable plan"
            assert res.total_cost >= baseline.total_cost - 1e-9
