"""Infer goals from agent traces (#271).

A catalog of actions is half a planning model; the planner also needs the
goal.  :func:`infer_goals` proposes goals that generalize across runs, from
what successful runs achieved, checked against failed runs and, given a
distilled catalog, against the planner:

1. **Candidates.**  Each successful trace's *achievement* is the facts it
   changed (its end state less what held at its start).  The candidates
   are the closed sets of those achievements: every non-empty fact set
   that is exactly what some group of successful traces achieved in
   common (closed itemsets, as in frequent-pattern mining).
2. **Negative evidence.**  A candidate that a *failed* run also achieved
   is too weak: reaching it did not make the run a success.  It is
   rejected, with the failed runs that reject it.
3. **Cover.**  Goals are chosen greedily, each time the candidate that
   explains the most successful traces not yet explained (the more
   specific one on a tie), until no candidate explains ``min_support``
   more.  A goal's conditions are what every trace it explains achieved;
   what only some of them achieved is reported as a side effect, not
   required.
4. **Inverse planning** (with ``candidates``): from each trace's start the
   planner looks for a plan to the goal with the distilled catalog.  The
   goal is *plannable* from that start if it finds one.  It *explains* the
   trace as well as the optimal plan's cost compares with what the run
   spent (goal recognition as planning: Ramírez and Geffner, IJCAI 2009,
   AAAI 2010).  A goal the agent's own path is far from optimal for is
   suspect: the goal, or the costs, are wrong.

Facts are compared as the planner compares them (a missing key is not
``None``; ``1`` is not ``True``).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from langgoap.distill import ActionCandidate, Trace, _fact_view, _trace_goal
from langgoap.goals import GoalSpec
from langgoap.planner.astar import plan

__all__ = ["GoalCandidate", "GoalReport", "infer_goals"]

#: An item is ``(fact, kind, value)``: the kind keeps ``True`` and ``1``
#: apart, as the planner does, while ``1`` and ``1.0`` stay equal.
Item = tuple[str, str, Any]
Achievement = frozenset[Item]


def _item(key: str, value: Any) -> Item:
    if isinstance(value, bool):
        kind = "bool"
    elif isinstance(value, (int, float)):
        kind = "number"
    else:
        kind = type(value).__name__
    return (key, kind, value)


def _facts(items: Iterable[Item]) -> dict[str, Any]:
    return {key: value for key, _, value in sorted(items, key=repr)}


@dataclass(frozen=True)
class GoalCandidate:
    """A goal proposed from traces.

    Attributes:
        conditions: What every trace it explains achieved.
        support: Indices (into the traces given) of the successful traces
            it explains.  For a rejected candidate, every successful trace
            that achieved it.
        side_effects: ``(fact, value) -> count`` for what only some of
            those traces achieved besides the conditions.
        rejected_by: Indices of the failed traces that achieved it too.
        plannable: The share of its traces from whose start the planner
            reaches it with the catalog, or ``None`` without a catalog.
        optimality: Over those traces, the mean of the optimal plan's cost
            over the cost the run spent: 1.0 when the agent's route was
            optimal, below 1 when it took steps the catalog says the goal
            does not need, above 1 when the run was cheaper than any plan
            (the catalog is missing a shortcut).  ``None`` without a
            catalog or a plannable trace.
        unmodelled: With a catalog, what every trace it explains also
            changed outside the catalog's facts (a refund in a payment
            history the catalog treats as data): part of what the runs did,
            but nothing the planner can aim at.
    """

    conditions: dict[str, Any]
    support: tuple[int, ...]
    side_effects: dict[tuple[str, Any], int] = field(default_factory=dict)
    rejected_by: tuple[int, ...] = ()
    plannable: float | None = None
    optimality: float | None = None
    unmodelled: dict[str, Any] = field(default_factory=dict)

    @property
    def goal(self) -> GoalSpec:
        """The candidate as a goal for the planner."""
        return GoalSpec(conditions=dict(self.conditions))


@dataclass(frozen=True)
class GoalReport:
    """What :func:`infer_goals` found.

    Attributes:
        goals: The chosen goals, most supported first.
        rejected: Candidates failed runs achieved too, with at least
            ``min_support`` successful traces behind them.
        unexplained: Successful traces no goal explains: their
            achievement is rare, or empty.
    """

    goals: tuple[GoalCandidate, ...]
    rejected: tuple[GoalCandidate, ...] = ()
    unexplained: tuple[int, ...] = ()


def infer_goals(
    traces: Iterable[Trace],
    *,
    candidates: Sequence[ActionCandidate] | None = None,
    facts: Iterable[str] | None = None,
    succeeded: Callable[[Trace], bool] | None = None,
    min_support: int = 2,
) -> GoalReport:
    """Propose goals from ``traces`` (see the module docstring).

    ``candidates`` is a distilled catalog: its facts are the planning facts
    and it enables the inverse-planning scores.  Without it, ``facts``
    names the planning facts (default: every hashable key).
    ``succeeded`` says which traces succeeded (default: those without an
    error); pass one built from an evaluator score or user feedback when
    the runs record them.  A goal needs ``min_support`` successful traces.
    """
    traces = list(traces)
    if min_support < 1:
        raise ValueError(f"min_support must be at least 1, got {min_support}")
    view = _view(candidates, facts)
    ok = succeeded if succeeded is not None else (lambda t: t.error is None)
    achieved = [_achievement(view(t.initial), view(t.final)) for t in traces]
    successful = [i for i, t in enumerate(traces) if ok(t)]
    good = [i for i in successful if achieved[i]]
    bad = [i for i, t in enumerate(traces) if not ok(t)]

    goals: list[GoalCandidate] = []
    rejected: list[GoalCandidate] = []
    viable: list[Achievement] = []
    for itemset in _closed(achieved[i] for i in good):
        support = tuple(i for i in good if itemset <= achieved[i])
        if len(support) < min_support:
            continue
        against = tuple(j for j in bad if itemset <= achieved[j])
        if against:
            rejected.append(
                GoalCandidate(_facts(itemset), support, rejected_by=against)
            )
        else:
            viable.append(itemset)

    # A successful run that changed nothing stays unexplained.
    left = set(successful)
    while True:
        best = max(
            viable,
            key=lambda s: (
                sum(1 for i in left if s <= achieved[i]),
                len(s),
                # Deterministic last: the canonical text of the itemset.
                _key(s),
            ),
            default=None,
        )
        if best is None:
            break
        covered = tuple(sorted(i for i in left if best <= achieved[i]))
        if len(covered) < min_support:
            break
        left -= set(covered)
        viable.remove(best)
        conditions = frozenset.intersection(*(achieved[i] for i in covered))
        extra: Counter[tuple[str, Any]] = Counter(
            (key, value) for i in covered for key, _, value in achieved[i] - conditions
        )
        side_effects = dict(sorted(extra.items(), key=repr))
        goal = GoalCandidate(_facts(conditions), covered, side_effects)
        if candidates is not None:
            goal = _score(goal, traces, candidates, view)
            outside = frozenset.intersection(
                *(
                    _achievement(_every(traces[i].initial), _every(traces[i].final))
                    - achieved[i]
                    for i in covered
                )
            )
            goal = replace(goal, unmodelled=_facts(outside))
        goals.append(goal)
    return GoalReport(
        tuple(goals),
        tuple(
            sorted(
                rejected, key=lambda g: (-len(g.support), _key(g.conditions.items()))
            )
        ),
        tuple(sorted(left)),
    )


def _view(
    candidates: Sequence[ActionCandidate] | None, facts: Iterable[str] | None
) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    if candidates is not None:
        return _fact_view(candidates)
    keys = None if facts is None else frozenset(facts)

    def view(state: Mapping[str, Any]) -> dict[str, Any]:
        return {
            k: v
            for k, v in state.items()
            if (keys is None or k in keys) and _hashable(v)
        }

    return view


def _every(state: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in state.items() if _hashable(v)}


def _hashable(value: Any) -> bool:
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _achievement(start: Mapping[str, Any], end: Mapping[str, Any]) -> Achievement:
    return frozenset(_item(k, v) for k, v in _trace_goal(start, end).items())


def _key(items: Iterable[Any]) -> str:
    return repr(sorted(map(repr, items)))


def _closed(achievements: Iterable[Achievement]) -> list[Achievement]:
    """Every non-empty intersection of some of the achievements."""
    closed: set[Achievement] = set()
    for achievement in achievements:
        if not achievement:
            continue
        new = {achievement} | {achievement & known for known in closed}
        closed |= {s for s in new if s}
    return sorted(closed, key=_key)


def _score(
    goal: GoalCandidate,
    traces: Sequence[Trace],
    candidates: Sequence[ActionCandidate],
    view: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> GoalCandidate:
    actions = [spec for c in candidates for spec in c.determinized(goal.conditions)]
    costs = {spec.name: spec.cost for spec in actions}
    reached = 0
    ratios: list[float] = []
    for i in goal.support:
        trace = traces[i]
        found = plan(view(trace.initial), goal.goal, actions)
        if found is None:
            continue
        reached += 1
        spent = sum(
            _step_cost(step.node, costs) for step in trace.steps if step.error is None
        )
        if spent > 0:
            ratios.append(found.total_cost / spent)
    return GoalCandidate(
        goal.conditions,
        goal.support,
        goal.side_effects,
        goal.rejected_by,
        plannable=reached / len(goal.support),
        optimality=sum(ratios) / len(ratios) if ratios else None,
    )


def _step_cost(node: str, costs: Mapping[str, Any]) -> float:
    """What a recorded step cost under the catalog (1 when unknown)."""
    cost = costs.get(node)
    if cost is None:
        # A node with outcomes is determinized into ``node[...]`` specs.
        cost = next((c for n, c in costs.items() if n.startswith(f"{node}[")), 1.0)
    return float(cost) if isinstance(cost, (int, float)) else 1.0
