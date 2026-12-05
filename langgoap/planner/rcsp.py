"""Resource-constrained search: plans within hard resource limits (issue #152).

A* plans on cost alone and ignores :attr:`~langgoap.actions.ActionSpec.resources`;
the CSP pipeline then checks its plan and compares a bounded set of
alternatives, so "infeasible" there means "none of the candidates looked at
fit" (#126).  This module searches with the resources instead, as in the
resource-constrained shortest path literature:

* **Labels.**  A search label is a planning state plus the cost and the
  resource vector accumulated on the path to it.  Several labels can share
  a state.
* **Budget pruning.**  A label whose usage exceeds a hard ``max`` is
  dropped.  Static resources are non-negative, so usage only grows along a
  path and nothing below a pruned label could come back under the limit.
* **Dominance.**  At the same state a label no better on cost and on every
  tracked resource than another label is dropped: whatever plan extends it,
  the same extension of the other is at least as good.
* **Order.**  Labels leave the open list by ``cost + h`` with the admissible
  A* heuristic, so the first label to reach the goal is the cheapest plan
  within the limits, and an exhausted open list *proves* no plan fits,
  relative to the model (the catalog's declared preconditions, effects and
  resources).

:func:`pareto_frontier` is the multi-objective form (NAMOA*): every label
not dominated on ``(cost, *objectives)`` is kept, giving the true Pareto
frontier rather than one over enumerated candidates.

Limits: resources must be static and non-negative (they are a plain
mapping on ``ActionSpec``, so static; a negative value is refused); ``min``
bounds cannot prune, so callers keep the enumeration path for them; label
sets can grow with many resource dimensions, so the search is capped by
``max_labels`` and reports when it hit the cap (no proof then).
"""

from __future__ import annotations

import heapq
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langgoap.actions import ActionSpec
from langgoap.goals import ConstraintSpec, GoalSpec
from langgoap.planner.astar import (
    _has_predicate,
    _heuristic,
    _heuristic_scale,
    _is_reachable,
    _simulate,
    _typed_key,
    relevant_actions,
)
from langgoap.planner.costs import CostMemo
from langgoap.planner.csp import exceeds_max
from langgoap.planner.types import Plan, PlanMetadata
from langgoap.score import SimpleScore
from langgoap.state import PlanningState
from langgoap.types import ObjectiveDirection

__all__ = [
    "DEFAULT_MAX_LABELS",
    "ParetoResult",
    "RCSPResult",
    "hard_limits",
    "pareto_frontier",
    "resource_constrained_plan",
    "supports_resource_search",
]

DEFAULT_MAX_LABELS = 200_000
"""Default cap on the labels one search may generate."""

_EPS = 1e-9
"""Tolerance for ties in cost and, when reporting a Pareto frontier, in
objective values.  Limits and label dominance compare resource totals
exactly (limits through :func:`langgoap.planner.csp.exceeds_max`), so a plan
the search returns is one :func:`~langgoap.planner.csp.validate_plan`
accepts."""


@dataclass(frozen=True)
class RCSPResult:
    """Outcome of :func:`resource_constrained_plan`.

    Attributes:
        plan: The cheapest plan within the hard limits, or ``None``.
        complete: ``True`` when the search ran to its end: then a ``plan``
            is optimal within the limits and ``plan=None`` proves no plan
            fits.  ``False`` when it stopped at ``max_labels`` (no proof).
        labels_generated: Labels created, counting those pruned.
    """

    plan: Plan | None
    complete: bool
    labels_generated: int


@dataclass(frozen=True)
class ParetoResult:
    """Outcome of :func:`pareto_frontier`.

    Attributes:
        plans: The non-dominated plans, ordered by cost.
        complete: ``True`` when the search ran to its end, so ``plans`` is
            the whole frontier; ``False`` when it stopped at ``max_labels``.
        labels_generated: Labels created, counting those pruned.
    """

    plans: tuple[Plan, ...]
    complete: bool
    labels_generated: int


@dataclass(order=True)
class _Label:
    key: tuple[float, ...]
    counter: int
    g: float = field(compare=False)
    usage: tuple[float, ...] = field(compare=False)
    state: PlanningState = field(compare=False)
    actions: tuple[ActionSpec, ...] = field(compare=False)
    alive: bool = field(compare=False, default=True)


def hard_limits(goal: GoalSpec) -> dict[str, float]:
    """The goal's hard ``max`` bounds, by resource key.

    Several hard ``max`` constraints on one key all apply, so the tightest
    one is kept.
    """
    limits: dict[str, float] = {}
    for c in goal.constraints:
        if c.level == "hard" and c.max is not None:
            bound = float(c.max)
            limits[c.key] = min(limits.get(c.key, bound), bound)
    return limits


def _has_hard_min(constraints: Sequence[ConstraintSpec]) -> bool:
    return any(c.level == "hard" and c.min is not None for c in constraints)


def _check_resources(actions: Sequence[ActionSpec]) -> None:
    for a in actions:
        for key, value in (a.resources or {}).items():
            if value < 0:
                raise ValueError(
                    f"resource search needs non-negative resources; action "
                    f"{a.name!r} declares {key}={value}"
                )


def supports_resource_search(goal: GoalSpec, actions: Sequence[ActionSpec]) -> bool:
    """Whether :func:`resource_constrained_plan` can decide this goal.

    It needs at least one hard ``max``, no hard ``min`` (a lower bound
    cannot prune) and non-negative resources on every action.
    """
    if not hard_limits(goal) or _has_hard_min(goal.constraints):
        return False
    return all(v >= 0 for a in actions for v in (a.resources or {}).values())


def _dominated(
    candidate: tuple[float, ...], others: Sequence[_Label], *, g: float
) -> bool:
    for other in others:
        if (
            other.alive
            and other.g <= g + _EPS
            and all(o <= c for o, c in zip(other.usage, candidate))
        ):
            return True
    return False


def _search(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec,
    actions: list[ActionSpec],
    blacklisted_actions: Sequence[str] | None,
    *,
    tracked: tuple[str, ...],
    limits: Mapping[str, float],
    frontier: bool,
    max_labels: int,
    objective_dims: int = 0,
) -> tuple[list[_Label], bool, int, int, float, CostMemo, PlanningState]:
    """Label-setting search shared by the constrained and Pareto forms.

    Returns ``(goal labels, complete, labels generated, labels expanded,
    start time, memo, start state)``.  With ``frontier=False`` it stops at
    the first goal label.
    """
    t0 = time.perf_counter()
    if isinstance(start, dict):
        start = PlanningState.from_dict(start)
    _check_resources(actions)
    banned = set(blacklisted_actions or ())
    pool = [a for a in actions if a.name not in banned]
    conditions = goal.conditions
    memo = CostMemo()
    if not _is_reachable(start, conditions, pool):
        return [], True, 0, 0, t0, memo, start
    pool = sorted(
        relevant_actions(conditions, pool),
        key=lambda a: len(a.preconditions),
        reverse=True,
    )
    single_use = any(not a.can_rerun for a in pool)
    per_action, min_cost = _heuristic_scale(conditions, pool, start=start, memo=memo)
    limit_vec = tuple(limits.get(k, float("inf")) for k in tracked)

    # With predicates in play, states are told apart by typed values, as in
    # A*: a frozenset state cannot distinguish k=0 from k=False, which
    # Eq(False) does (#157).  Plain catalogs keep the state itself.
    typed = _has_predicate(conditions) or any(a._has_predicates for a in pool)

    def push(label: _Label) -> None:
        heapq.heappush(open_list, label)

    def node_key(state: PlanningState, path: tuple[ActionSpec, ...]) -> Any:
        base: Any = _typed_key(state) if typed else state
        if not single_use:
            return base
        return (base, frozenset(a.name for a in path if not a.can_rerun))

    open_list: list[_Label] = []
    labels_at: dict[Any, list[_Label]] = {}
    counter = 0
    h0 = _heuristic(start, conditions, per_action=per_action, min_cost=min_cost)
    zero = tuple(0.0 for _ in tracked)
    root = _Label((h0, *zero) if frontier else (h0,), counter, 0.0, zero, start, ())
    labels_at[node_key(start, ())] = [root]
    push(root)
    generated = 1
    expanded = 0
    solutions: list[_Label] = []

    while open_list:
        label = heapq.heappop(open_list)
        if not label.alive:
            continue
        if frontier and any(
            s.g <= label.key[0] + _EPS
            and all(
                a <= b + _EPS
                for a, b in zip(s.usage[:objective_dims], label.usage[:objective_dims])
            )
            for s in solutions
        ):
            continue  # a plan already found is at least as good everywhere
        if label.state.satisfies(conditions):
            solutions.append(label)
            if not frontier:
                return solutions, True, generated, expanded, t0, memo, start
            continue
        expanded += 1
        context = label.state.as_context()
        used = (
            frozenset(a.name for a in label.actions if not a.can_rerun)
            if single_use
            else frozenset()
        )
        for action in pool:
            if not action.can_rerun and action.name in used:
                continue
            if not label.state.satisfies(action.preconditions):
                continue
            effects = action.get_effects(context)
            if not typed and label.state.satisfies(effects):
                continue
            new_state = label.state.apply(effects)
            if typed:
                if _typed_key(new_state) == _typed_key(label.state):
                    continue
            elif new_state == label.state:
                continue
            generated += 1
            if generated > max_labels:
                return solutions, False, generated, expanded, t0, memo, start
            res = action.resources or {}
            usage = tuple(
                u + float(res.get(k, 0.0)) for u, k in zip(label.usage, tracked)
            )
            if any(exceeds_max(u, lim) for u, lim in zip(usage, limit_vec)):
                continue  # over a hard max: nothing below can come back
            g = label.g + memo.cost(action, label.state, context)
            path = label.actions + (action,)
            key = node_key(new_state, path)
            here = labels_at.setdefault(key, [])
            if _dominated(usage, here, g=g):
                continue
            for other in here:
                if (
                    other.alive
                    and g <= other.g + _EPS
                    and all(u <= o for u, o in zip(usage, other.usage))
                ):
                    other.alive = False
            here[:] = [o for o in here if o.alive]
            h = _heuristic(
                new_state, conditions, per_action=per_action, min_cost=min_cost
            )
            counter += 1
            child = _Label(
                (g + h, *usage) if frontier else (g + h,),
                counter,
                g,
                usage,
                new_state,
                path,
            )
            here.append(child)
            push(child)
    return solutions, True, generated, expanded, t0, memo, start


def _to_plan(
    label: _Label,
    start: PlanningState,
    memo: CostMemo,
    expanded: int,
    t0: float,
) -> Plan:
    expected, total = _simulate(label.actions, start, memo)
    return Plan(
        actions=label.actions,
        expected_states=tuple(expected),
        total_cost=total,
        metadata=PlanMetadata(
            nodes_explored=expanded,
            planning_time_ms=(time.perf_counter() - t0) * 1000,
        ),
        score=SimpleScore(scalar=total),
    )


def resource_constrained_plan(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec,
    actions: list[ActionSpec],
    blacklisted_actions: Sequence[str] | None = None,
    *,
    max_labels: int = DEFAULT_MAX_LABELS,
) -> RCSPResult:
    """The cheapest plan whose resource totals respect the goal's hard ``max``.

    Args:
        start: The world state to plan from.
        goal: The goal; its hard ``max`` constraints are enforced, other
            constraints are ignored here (the CSP layer still checks them).
        actions: The catalog.
        blacklisted_actions: Action names to leave out.
        max_labels: Stop (``complete=False``) after generating this many
            labels.

    Raises:
        ValueError: An action declares a negative resource.
    """
    limits = hard_limits(goal)
    tracked = tuple(sorted(limits))
    found, complete, generated, expanded, t0, memo, state = _search(
        start,
        goal,
        actions,
        blacklisted_actions,
        tracked=tracked,
        limits=limits,
        frontier=False,
        max_labels=max_labels,
    )
    plan = _to_plan(found[0], state, memo, expanded, t0) if found else None
    return RCSPResult(plan=plan, complete=complete, labels_generated=generated)


def pareto_frontier(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec,
    actions: list[ActionSpec],
    blacklisted_actions: Sequence[str] | None = None,
    *,
    max_labels: int = DEFAULT_MAX_LABELS,
) -> ParetoResult:
    """Every plan not dominated on cost and the goal's objectives (NAMOA*).

    The objectives are resource keys to minimise (``goal.objectives``);
    the goal's hard ``max`` limits prune as in
    :func:`resource_constrained_plan`.  Plans with equal vectors are
    reported once.

    Raises:
        ValueError: An objective is not ``Minimize`` (a total that may only
            grow has no maximum once paths can repeat), or an action
            declares a negative resource.
    """
    objectives = dict(goal.objectives or {})
    for key, direction in objectives.items():
        if direction != ObjectiveDirection.MINIMIZE:
            raise ValueError(
                f"pareto_frontier minimises resource totals; objective {key!r} "
                f"is {direction}"
            )
    limits = hard_limits(goal)
    tracked = tuple(objectives) + tuple(sorted(set(limits) - set(objectives)))
    found, complete, generated, expanded, t0, memo, state = _search(
        start,
        goal,
        actions,
        blacklisted_actions,
        tracked=tracked,
        limits=limits,
        frontier=True,
        max_labels=max_labels,
        objective_dims=len(objectives),
    )
    n = len(objectives)
    kept: list[_Label] = []
    for label in found:  # popped in lexicographic order, so none dominates a later
        if not any(
            k.g <= label.g + _EPS
            and all(a <= b + _EPS for a, b in zip(k.usage[:n], label.usage[:n]))
            for k in kept
        ):
            kept.append(label)
    plans = tuple(_to_plan(label, state, memo, expanded, t0) for label in kept)
    return ParetoResult(plans=plans, complete=complete, labels_generated=generated)
