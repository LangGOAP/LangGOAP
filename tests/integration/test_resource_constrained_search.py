"""Resource-constrained search (#152).

A* ignores ``ActionSpec.resources``; the pipeline used to validate its plan
and compare a handful of enumerated alternatives, so "infeasible" meant
"none of the candidates it looked at fit" (#126).  The resource-constrained
search carries the accumulated resource vector in every search label,
prunes labels over a hard ``max`` (sound: static resources are non-negative,
so usage only grows) and drops labels another label at the same state
dominates on cost and every resource.  It finds the cheapest plan within
the limits, and when there is none, says so as a proof relative to the
model (``CSPMetadata.proven``).  ``pareto_frontier`` extends the same search
to several objectives (NAMOA*), returning the true frontier.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from langgoap import (
    ActionSpec,
    ConstraintSpec,
    GoalSpec,
    GoapGraph,
    Minimize,
)
from langgoap.planner.csp import CSPStatus, compute_resource_totals
from langgoap.planner.pipeline import plan as pipeline_plan
from langgoap.planner.rcsp import pareto_frontier, resource_constrained_plan
from langgoap.predicates import Eq
from langgoap.state import PlanningState

FEASIBLE = (CSPStatus.FEASIBLE, CSPStatus.OPTIMAL)


def _vendors(n: int = 20, *, floor: float = 0.0) -> list[ActionSpec]:
    """#126's reproduction: cheaper vendors spend more of the budget."""
    return [
        ActionSpec(
            f"vendor{i}",
            {},
            {"done": True},
            cost=1 + i,
            resources={"usd": max(20 - i, floor)},
        )
        for i in range(n)
    ]


def _budget(usd: float) -> GoalSpec:
    return GoalSpec({"done": True}, constraints=(ConstraintSpec("usd", max=usd),))


def test_the_126_reproduction_finds_the_plan_that_fits() -> None:
    result = pipeline_plan({"done": False}, _budget(5), _vendors())

    assert result is not None
    assert result.action_names == ["vendor15"]  # the cheapest within budget
    assert result.metadata.csp is not None
    assert result.metadata.csp.status in FEASIBLE
    assert result.metadata.csp.proven


def test_no_plan_within_budget_is_a_proof() -> None:
    result = pipeline_plan({"done": False}, _budget(5), _vendors(floor=6))

    assert result is not None
    csp = result.metadata.csp
    assert csp is not None
    assert csp.status == CSPStatus.INFEASIBLE
    assert csp.proven
    assert not csp.candidates_truncated


def test_the_graph_runs_the_plan_that_fits_and_explains_a_proof() -> None:
    ran: list[str] = []
    actions = [
        ActionSpec(
            a.name,
            a.preconditions,
            a.effects,
            cost=a.cost,
            resources=a.resources,
            execute=(lambda n: lambda ws: ran.append(n))(a.name),
        )
        for a in _vendors()
    ]
    result = GoapGraph(actions).invoke(_budget(5), {"done": False})
    assert result["status"] == "goal_achieved"
    assert ran == ["vendor15"]

    proof = GoapGraph(_vendors(floor=6)).invoke(_budget(5), {"done": False})
    assert proof["status"] == "no_plan"
    explanation = proof["no_plan_explanation"]
    assert explanation["proven"] is True
    assert "no plan" in explanation["suggestion"].lower()
    assert "max_alternatives" not in explanation["suggestion"]


def _routes() -> list[ActionSpec]:
    """Two-step journeys: the cheapest legs blow the time budget."""
    return [
        ActionSpec(
            "fly_a", {}, {"at_hub": True}, cost=1, resources={"hours": 8, "usd": 1}
        ),
        ActionSpec(
            "bus_a", {}, {"at_hub": True}, cost=3, resources={"hours": 2, "usd": 1}
        ),
        ActionSpec(
            "train_a", {}, {"at_hub": True}, cost=2, resources={"hours": 4, "usd": 4}
        ),
        ActionSpec(
            "fly_b",
            {"at_hub": True},
            {"home": True},
            cost=1,
            resources={"hours": 8, "usd": 1},
        ),
        ActionSpec(
            "bus_b",
            {"at_hub": True},
            {"home": True},
            cost=3,
            resources={"hours": 2, "usd": 1},
        ),
        ActionSpec(
            "train_b",
            {"at_hub": True},
            {"home": True},
            cost=2,
            resources={"hours": 4, "usd": 4},
        ),
    ]


def _brute_force(
    actions: list[ActionSpec], start: dict[str, Any], goal: GoalSpec, depth: int = 3
) -> list[tuple[str, ...]]:
    """Every action sequence up to *depth* that reaches the goal."""
    found = []
    for n in range(1, depth + 1):
        for seq in itertools.product(actions, repeat=n):
            state = PlanningState.from_dict(start)
            ok = True
            for a in seq:
                if not state.satisfies(a.preconditions):
                    ok = False
                    break
                state = state.apply(a.get_effects(state.as_context()))
            if ok and state.satisfies(goal.conditions):
                found.append(seq)
    return [tuple(a.name for a in seq) for seq in found]


def test_multi_resource_limits_pick_the_cheapest_plan_that_fits_both() -> None:
    goal = GoalSpec(
        {"home": True},
        constraints=(ConstraintSpec("hours", max=8), ConstraintSpec("usd", max=6)),
    )
    result = resource_constrained_plan({}, goal, _routes())

    assert result.complete
    assert result.plan is not None
    # Brute force: the cheapest sequence whose totals fit both limits.
    actions = {a.name: a for a in _routes()}
    fitting = [
        seq
        for seq in _brute_force(_routes(), {}, goal)
        if (t := compute_resource_totals(tuple(actions[n] for n in seq)))["hours"] <= 8
        and t["usd"] <= 6
    ]
    best = min(fitting, key=lambda s: sum(actions[n].cost for n in s))  # type: ignore[misc]
    assert result.plan.total_cost == sum(actions[n].cost for n in best)  # type: ignore[misc]
    totals = compute_resource_totals(result.plan.actions)
    assert totals["hours"] <= 8 and totals["usd"] <= 6


def test_the_pareto_frontier_is_the_true_frontier() -> None:
    goal = GoalSpec({"home": True}, objectives={"hours": Minimize, "usd": Minimize})
    frontier = pareto_frontier({}, goal, _routes())
    assert frontier.complete

    got = {
        (
            p.total_cost,
            *(compute_resource_totals(p.actions)[k] for k in ("hours", "usd")),
        )
        for p in frontier.plans
    }
    actions = {a.name: a for a in _routes()}
    vectors = {
        (
            float(sum(actions[n].cost for n in seq)),  # type: ignore[misc]
            *(
                compute_resource_totals(tuple(actions[n] for n in seq))[k]
                for k in ("hours", "usd")
            ),
        )
        for seq in _brute_force(_routes(), {}, goal, depth=2)
    }
    expected = {
        v
        for v in vectors
        if not any(o != v and all(a <= b for a, b in zip(o, v)) for o in vectors)
    }
    assert got == expected


def test_a_label_cap_falls_back_and_is_not_a_proof() -> None:
    result = resource_constrained_plan(
        {"done": False}, _budget(5), _vendors(floor=6), max_labels=3
    )
    assert not result.complete
    assert result.plan is None

    piped = pipeline_plan({"done": False}, _budget(5), _vendors(floor=6))
    assert piped is not None and piped.metadata.csp is not None
    assert piped.metadata.csp.proven  # the default cap is ample here


def test_negative_resources_are_not_searched() -> None:
    refund = ActionSpec("refund", {}, {"done": True}, cost=1, resources={"usd": -5})
    with pytest.raises(ValueError, match="non-negative"):
        resource_constrained_plan({"done": False}, _budget(5), [refund])

    # The pipeline falls back to its enumeration path, unproven.
    piped = pipeline_plan({"done": False}, _budget(5), [refund])
    assert piped is not None and piped.metadata.csp is not None
    assert not piped.metadata.csp.proven


def test_min_only_constraints_keep_the_enumeration_path() -> None:
    goal = GoalSpec({"done": True}, constraints=(ConstraintSpec("usd", min=10),))
    piped = pipeline_plan({"done": False}, goal, _vendors())

    assert piped is not None and piped.metadata.csp is not None
    assert not piped.metadata.csp.proven


def test_blacklist_fallback_is_tried_before_claiming_a_proof() -> None:
    from langgoap import GoalPolicy

    acts = _vendors()
    fits = ["vendor15", "vendor16", "vendor17", "vendor18", "vendor19"]

    strict = pipeline_plan({"done": False}, _budget(5), acts, fits)
    assert strict is not None and strict.metadata.csp is not None
    assert strict.metadata.csp.status == CSPStatus.INFEASIBLE
    assert strict.metadata.csp.proven  # relative to the catalog minus the blacklist

    lenient = GoalSpec(
        {"done": True},
        constraints=(ConstraintSpec("usd", max=5),),
        policy=GoalPolicy(blacklist_fallback=True),
    )
    result = pipeline_plan({"done": False}, lenient, acts, fits)
    assert result is not None and result.metadata.csp is not None
    assert result.action_names == ["vendor15"]
    assert result.metadata.csp.status in FEASIBLE


def test_proven_round_trips_through_plan_state() -> None:
    from langgoap.planner.types import Plan

    result = pipeline_plan({"done": False}, _budget(5), _vendors())
    assert result is not None
    again = Plan.from_dict(result.to_dict(), actions=_vendors())

    assert again.metadata.csp is not None and again.metadata.csp.proven


def _simple_paths(
    actions: list[ActionSpec], start: PlanningState, goal: GoalSpec
) -> list[tuple[ActionSpec, ...]]:
    """Every goal-reaching path that never revisits a state (DFS).

    With positive costs and non-negative resources an optimal plan within
    the limits never revisits a state, so these are the only candidates.
    """
    out: list[tuple[ActionSpec, ...]] = []

    def walk(
        state: PlanningState, path: tuple[ActionSpec, ...], seen: set[PlanningState]
    ) -> None:
        if state.satisfies(goal.conditions):
            out.append(path)
            return
        for a in actions:
            if not a.can_rerun and a in path:
                continue
            if not state.satisfies(a.preconditions):
                continue
            nxt = state.apply(a.get_effects(state.as_context()))
            if nxt in seen:
                continue
            walk(nxt, path + (a,), seen | {nxt})

    walk(start, (), {start})
    return out


@pytest.mark.parametrize("seed", range(80))
def test_matches_brute_force_on_random_domains(seed: int) -> None:
    import random

    rng = random.Random(seed)
    keys = ("a", "b", "c")
    actions = [
        ActionSpec(
            f"act{i}",
            {k: rng.random() < 0.5 for k in rng.sample(keys, rng.randint(0, 1))},
            {k: rng.random() < 0.7 for k in rng.sample(keys, rng.randint(1, 2))},
            cost=float(rng.randint(1, 5)),
            resources={"r1": float(rng.randint(0, 4)), "r2": float(rng.randint(0, 4))},
            can_rerun=rng.random() < 0.8,
        )
        for i in range(6)
    ]
    limits = {"r1": float(rng.randint(2, 6)), "r2": float(rng.randint(2, 6))}
    goal = GoalSpec(
        {"a": True, "b": True},
        constraints=tuple(ConstraintSpec(k, max=v) for k, v in limits.items()),
    )
    start = PlanningState.from_dict({k: False for k in keys})

    fitting = [
        p
        for p in _simple_paths(actions, start, goal)
        if all(compute_resource_totals(p).get(k, 0.0) <= v for k, v in limits.items())
    ]
    result = resource_constrained_plan(start, goal, actions)

    assert result.complete
    if not fitting:
        assert result.plan is None
    else:
        assert result.plan is not None
        best = min(sum(a.cost for a in p) for p in fitting)  # type: ignore[misc]
        assert result.plan.total_cost == pytest.approx(best)
        totals = compute_resource_totals(result.plan.actions)
        assert all(totals.get(k, 0.0) <= v for k, v in limits.items())


def test_the_frontier_refuses_maximize_objectives() -> None:
    from langgoap import Maximize

    goal = GoalSpec({"home": True}, objectives={"hours": Maximize})
    with pytest.raises(ValueError, match="minimises"):
        pareto_frontier({}, goal, _routes())


def _decimal_budget_actions() -> list[ActionSpec]:
    """Two cheap steps whose float total (0.1 + 0.2) overshoots 0.3."""
    return [
        ActionSpec("draft", {}, {"drafted": True}, cost=1, resources={"usd": 0.1}),
        ActionSpec(
            "polish", {"drafted": True}, {"done": True}, cost=1, resources={"usd": 0.2}
        ),
        ActionSpec("agency", {}, {"done": True}, cost=5, resources={"usd": 0.25}),
    ]


def test_search_and_validation_agree_on_a_float_total_at_the_limit() -> None:
    # 0.1 + 0.2 == 0.30000000000000004 > 0.3: validate_plan rejects it, so
    # the search must prune it too instead of returning it as the answer.
    goal = _budget(0.3)
    found = resource_constrained_plan({}, goal, _decimal_budget_actions())
    assert found.complete and found.plan is not None
    assert found.plan.action_names == ["agency"]

    result = pipeline_plan({}, goal, _decimal_budget_actions())
    assert result is not None and result.metadata.csp is not None
    assert result.action_names == ["agency"]
    assert result.metadata.csp.status in FEASIBLE
    assert result.metadata.csp.proven

    without_fallback = [a for a in _decimal_budget_actions() if a.name != "agency"]
    proof = pipeline_plan({}, goal, without_fallback)
    assert proof is not None and proof.metadata.csp is not None
    assert proof.metadata.csp.status == CSPStatus.INFEASIBLE
    assert proof.metadata.csp.proven


def test_dominance_keeps_a_label_that_is_exactly_lower_on_a_resource() -> None:
    # At the state {drafted, polished} the path draft+polish (cost 1, usd
    # 0.30000000000000004) must not dominate rush (cost 2, usd 0.3): only
    # rush leaves room for the final 0.05 under a 0.35 limit.
    actions = [
        ActionSpec("draft", {}, {"drafted": True}, cost=0.5, resources={"usd": 0.1}),
        ActionSpec(
            "polish",
            {"drafted": True},
            {"polished": True},
            cost=0.5,
            resources={"usd": 0.2},
        ),
        ActionSpec(
            "rush",
            {},
            {"drafted": True, "polished": True},
            cost=2,
            resources={"usd": 0.3},
        ),
        ActionSpec(
            "ship", {"polished": True}, {"done": True}, cost=1, resources={"usd": 0.05}
        ),
    ]
    found = resource_constrained_plan({}, _budget(0.35), actions)
    assert found.complete and found.plan is not None
    assert found.plan.action_names == ["rush", "ship"]
    assert compute_resource_totals(found.plan.actions)["usd"] <= 0.35


def test_proven_is_not_set_on_a_plan_validation_rejects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dataclasses import replace

    import langgoap.planner.pipeline as pipeline_module

    real = pipeline_module.validate_plan

    def rejecting(plan: Any, goal: GoalSpec, **kwargs: Any) -> Any:
        # Stands in for a check the search does not model (a schedule
        # CP-SAT cannot satisfy).
        return replace(real(plan, goal, **kwargs), status=CSPStatus.INFEASIBLE)

    monkeypatch.setattr(pipeline_module, "validate_plan", rejecting)
    result = pipeline_plan({"done": False}, _budget(5), _vendors())

    assert result is not None and result.metadata.csp is not None
    assert result.metadata.csp.status not in FEASIBLE
    assert not result.metadata.csp.proven


def test_duplicate_hard_max_constraints_keep_the_tightest() -> None:
    from langgoap.planner.rcsp import hard_limits

    goal = GoalSpec(
        {"done": True},
        constraints=(ConstraintSpec("usd", max=5), ConstraintSpec("usd", max=10)),
    )
    assert hard_limits(goal) == {"usd": 5.0}

    found = resource_constrained_plan({"done": False}, goal, _vendors())
    assert found.plan is not None
    assert found.plan.action_names == ["vendor15"]


def test_predicates_tell_false_apart_from_zero() -> None:
    """``Eq(False)`` is not met by ``0``, so setting False is a real step (#157)."""
    actions = [ActionSpec("clear", {}, {"flag": False}, cost=1, resources={"usd": 1})]
    goal = GoalSpec({"flag": Eq(False)}, constraints=(ConstraintSpec("usd", max=5),))

    result = resource_constrained_plan({"flag": 0}, goal, actions)

    assert result.complete
    assert result.plan is not None
    assert result.plan.action_names == ["clear"]
