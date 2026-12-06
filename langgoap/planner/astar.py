"""A* GOAP planner with two-pass optimization.

Forward-chaining A* search over GOAP state space. Includes:
- Reachability pre-check (fast early exit when a goal condition has no
  producing action)
- An admissible, consistent heuristic (unsatisfied goal conditions scaled
  by the largest per-action goal coverage and the smallest action cost),
  so the first goal state popped is cost-optimal
- Dynamic costs asked once per distinct input for the whole planning call
- Action specificity tie-breaking
- Two-pass plan optimization: backward relevance + forward simulation
"""

from __future__ import annotations

import heapq
import logging
import math
import time
from bisect import bisect_left
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Any, Literal, cast

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.planner.costs import CostMemo
from langgoap.planner.heuristics import (
    DomainHeuristic,
    HeuristicName,
    HeuristicSpec,
    as_domain_heuristic,
    build_heuristic,
    validate_heuristic,
)
from langgoap.planner.por import StubbornSetPruner
from langgoap.planner.types import Plan, PlanMetadata
from langgoap.predicates import (
    NumericEffect,
    Predicate,
    can_reach,
    condition_met,
    effect_may_satisfy,
    is_number,
    may_equal_loosely,
    numeric_constants,
    strict_equal,
    strict_key,
)
from langgoap.score import SimpleScore
from langgoap.state import PlanningState

# Monotonic clock used for time budgets; a module attribute so tests can
# inject a deterministic clock without patching ``time`` globally.
_clock = time.monotonic

#: Weight schedule for anytime search: weighted A* (f = g + w*h) with a
#: tightening ``w`` returns a complete plan early and improves it while
#: the budget lasts.  The final ``1.0`` iteration is plain (optimal) A*.
ANYTIME_WEIGHTS: tuple[float, ...] = (3.0, 2.0, 1.5, 1.0)

#: Under ``heuristic="auto"`` a search first runs as the planner always has
#: (goal-count heuristic, no partial-order reduction), which is the fastest
#: configuration on small and medium searches.  Only once it has expanded
#: this many nodes is it restarted with the stronger configuration
#: (partial-order reduction, plus ``h_ff`` for weighted search), whose
#: per-node cost pays off only on large searches (#156).
AUTO_ESCALATE_AFTER = 1000

#: Expansions over which partial-order reduction is watched; if over this
#: probe it removed under :data:`POR_MIN_PRUNED_FRACTION` of the applicable
#: actions, the rest of the search expands every action and skips it.
POR_PROBE_EXPANSIONS = 256
POR_MIN_PRUNED_FRACTION = 0.05

PartialOrderReduction = bool | Literal["auto"]


class _NodeBudgetSpent(Exception):
    """A budgeted search expanded its budget without finishing."""

    def __init__(self, nodes: int) -> None:
        super().__init__(nodes)
        self.nodes = nodes


logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Internal types
# ---------------------------------------------------------------------------


@dataclass(order=False)
class _SearchNode:
    """A node in the A* open list."""

    f_score: float
    g_score: float
    # Tie-breaker: prefer smaller h (deeper / closer to goal) on equal f,
    # then lower counter (FIFO among equal f and h).
    # ``counter`` also doubles as the stable ``node_id`` reported via search
    # tracer hooks so observability consumers can reconstruct parent/child
    # edges without coupling to the heap internals.
    counter: int = field(compare=False)
    state: PlanningState = field(compare=False)
    actions: tuple[ActionSpec, ...] = field(compare=False, default=())
    trace_parent_id: int | None = field(compare=False, default=None)
    trace_action_name: str | None = field(compare=False, default=None)
    h_score: float = field(compare=False, default=0.0)

    def __lt__(self, other: _SearchNode) -> bool:
        if abs(self.f_score - other.f_score) > 1e-12:
            return self.f_score < other.f_score
        if abs(self.h_score - other.h_score) > 1e-12:
            return self.h_score < other.h_score
        return self.counter < other.counter


# ---------------------------------------------------------------------------
# Heuristic
# ---------------------------------------------------------------------------


def _heuristic_scale(
    goal_conditions: Mapping[str, Any],
    actions: list[ActionSpec],
    *,
    start: PlanningState | None = None,
    memo: CostMemo | None = None,
) -> tuple[int, float]:
    """Return ``(max_goal_effects_per_action, min_action_cost)`` for ``actions``.

    These two scalars turn the raw unsatisfied-condition count into an
    admissible estimate (see :func:`_heuristic`):

    * ``max_goal_effects_per_action`` is the largest number of goal
      ``(key, value)`` pairs any single action can establish.  For
      dynamic-effect actions only the declared ``effect_keys`` are known,
      so every goal key they list counts.  Never below 1.
    * ``min_action_cost`` is the smallest action cost in the set.  A cost
      function whose declared ``cost_keys`` no action in the set writes is
      constant for the search, so its value at ``start`` counts (asked
      through ``memo``, once).  Any other callable cost has no lower bound
      and forces ``0.0`` (the search then degrades gracefully to
      uniform-cost search, which is still optimal).
    """
    goal_keys = set(goal_conditions)
    goal_items = (
        None
        if _has_predicate(goal_conditions)
        or any(a._has_numeric_effects for a in actions)
        else set(goal_conditions.items())
    )
    per_action = 1
    floor: float | None = None
    unbounded = False
    written: frozenset[str] | None = None
    start_dict: dict[str, Any] | None = None
    for a in actions:
        if a.has_dynamic_effects:
            n = len((a.effect_keys or frozenset()) & goal_keys)
        else:
            static_effects = cast(Mapping[str, Any], a.effects)
            if goal_items is not None:
                # ``==`` may take an effect's 1 for a goal's True (#157): that
                # only raises per_action, which lowers the estimate.
                n = len([kv for kv in static_effects.items() if kv in goal_items])
            else:
                # An Inc covers a threshold it may need several steps for:
                # counting it as one keeps the estimate a lower bound.
                n = sum(
                    1
                    for k, v in static_effects.items()
                    if k in goal_conditions
                    and effect_may_satisfy(goal_conditions[k], v)
                )
        if n > per_action:
            per_action = n
        if unbounded:
            continue
        cost: Any = a.cost
        if callable(cost):
            if start is None or memo is None or a.cost_keys is None:
                unbounded = True
                continue
            if written is None:
                written = frozenset().union(*(x.effect_key_set() for x in actions))
            if a.cost_keys & written:
                unbounded = True
                continue
            if start_dict is None:
                start_dict = start.as_context()
            cost = memo.cost(a, start, start_dict)
        if floor is None or cost < floor:
            floor = float(cost)
    if unbounded or floor is None or floor < 0.0:
        floor = 0.0
    return per_action, floor


def _has_predicate(conditions: Mapping[str, Any]) -> bool:
    return any(isinstance(v, Predicate) for v in conditions.values())


def _same_state(state: PlanningState) -> PlanningState:
    """A state is its own key: its equality is strict (``k=0`` is not ``k=False``)."""
    return state


def _membership_is_exact(
    start: PlanningState,
    goal_conditions: Mapping[str, Any],
    actions: list[ActionSpec],
) -> bool:
    """Whether ``(key, value)`` membership decides conditions exactly (#157).

    Equality is strict (``1`` is not ``True``), which a frozenset cannot
    see.  It does not need to when no key ever holds, or is compared with,
    two values that are ``==`` without being strictly equal: the values a
    key can hold come from the start and the static effects, and the values
    it is compared with from the plain conditions.  Then A* keys states by
    their frozenset and checks conditions by membership, as fast as before.
    Dynamic and numeric effects produce values no static pass sees, so they
    take the strict path.
    """
    loose: set[str] = set()
    for a in actions:
        if a.has_dynamic_effects or a._has_numeric_effects:
            return False
        loose |= a._loose_keys
    loose.update(k for k, v in goal_conditions.items() if may_equal_loosely(v))
    loose.update(k for k, v in start.conditions if may_equal_loosely(v))
    if not loose:
        return True  # str, bool and None values only: == is strict
    # (key, value) -> the first value seen equal to it under ``==``.
    seen: dict[tuple[str, Any], Any] = {}
    groups: list[Any] = [start.conditions, goal_conditions.items()]
    for a in actions:
        # A key is loose if any value on it is: take every value on it.
        if not loose.isdisjoint(a.preconditions) or not loose.isdisjoint(
            cast(Mapping[str, Any], a.effects)
        ):
            groups.append(a.preconditions.items())
            groups.append(cast(Mapping[str, Any], a.effects).items())
    for items in groups:
        for kv in items:
            if kv[0] not in loose:
                continue
            value = kv[1]
            first = seen.setdefault(kv, value)
            if first is not value and not strict_equal(first, value):
                return False
    return True


def _conditions_key(state: PlanningState) -> Any:
    """The state's frozenset: a key when membership is exact, cheaper than the state."""
    return state.conditions


#: The number key a state is folded to, beyond the conditions' last bound.
_ABOVE = "__above__"
_BELOW = "__below__"
#: Marks an interval index in a folded state key (phase 6).
_INTERVAL = "__interval__"


#: Expansions after which a search over a numeric key that both grows and
#: shrinks gives up (#157).  Such a key can take unboundedly many values, so
#: without a limit a goal it cannot reach would be searched forever; numeric
#: planning with increments and decrements is undecidable in general
#: (Helmert 2002).  A goal it can reach is found well before the limit in
#: any domain small enough to plan without a time budget.
UNBOUNDED_NUMERIC_NODE_LIMIT = 100_000


class _NumericStateKey:
    """Duplicate detection for catalogs with ``Inc`` / ``Dec`` effects (#157).

    Numeric effects make the state space infinite.  A key that only grows
    (only ``Inc`` changes it; assignments may set it) holds values above the
    largest number its conditions mention that no condition tells apart,
    now or after more increments: they are one state.  Symmetrically for a
    key that only shrinks, below the smallest; a key no condition reads a
    number of is folded whole.  This is an exact bisimulation, so A* stays
    optimal and a goal such keys cannot reach is proved unreachable.

    A key that both grows and shrinks is not folded (two values above every
    bound differ in how far they are from coming back), nor is a key a cost
    function may read (``cost_keys`` listing it, or not declared) or any key
    when a dynamic effect is in play: both see the raw number.  Such keys
    are listed in :attr:`unbounded`, and the search gives up after
    :data:`UNBOUNDED_NUMERIC_NODE_LIMIT` expansions.  Other values are keyed
    by type, as for predicates.

    With ``intervals=True`` (``plan(..., fold_intervals=True)``, phase 6) a
    key that actions only *assign* numbers to is folded too: two numbers in
    the same interval between the constants its conditions mention (each
    constant its own interval) meet the same conditions, now and after any
    action, since an assignment does not read the old value.  That is exact
    as well.  A counted key keeps the fold above: between two bounds, the
    number of increments left to the next one still matters, so folding it
    there would merge states that are not equivalent.
    """

    __slots__ = ("_folds", "_intervals", "raw", "unbounded")

    def __init__(
        self,
        folds: dict[str, tuple[str, Any]],
        unbounded: frozenset[str],
        intervals: dict[str, list[Any]] | None = None,
    ) -> None:
        self._folds = folds
        self._intervals = intervals or {}
        self.unbounded = unbounded
        #: Set when membership is exact (:func:`_membership_is_exact`): values
        #: then key states as they are, with no type tag.
        self.raw = False

    @property
    def folds_anything(self) -> bool:
        """Whether this key differs from the state itself."""
        return bool(self._folds or self._intervals)

    @classmethod
    def build(
        cls,
        goal_conditions: Mapping[str, Any],
        actions: list[ActionSpec],
        *,
        intervals: bool = False,
    ) -> _NumericStateKey:
        steps: dict[str, list[NumericEffect]] = {}
        conditions: dict[str, list[Any]] = {}
        for k, v in goal_conditions.items():
            conditions.setdefault(k, []).append(v)
        # A dynamic effect may read any number raw, or count it either way.
        raw_reader = False
        cost_keys: set[str] = set()
        assigned: set[str] = set()
        for a in actions:
            for k, v in a.preconditions.items():
                conditions.setdefault(k, []).append(v)
            if callable(a.cost):
                if a.cost_keys is None:
                    raw_reader = True
                else:
                    cost_keys.update(a.cost_keys)
            if a.has_dynamic_effects:
                raw_reader = True
                continue
            for k, v in cast(Mapping[str, Any], a.effects).items():
                if isinstance(v, NumericEffect):
                    steps.setdefault(k, []).append(v)
                elif _finite_number(v):
                    assigned.add(k)
        folds: dict[str, tuple[str, Any]] = {}
        unbounded: set[str] = set()
        for k, effects in steps.items():
            consts = numeric_constants(conditions.get(k, ()))
            ups = any(e.sign > 0 for e in effects)
            downs = any(e.sign < 0 for e in effects)
            if raw_reader or k in cost_keys or (ups and downs):
                unbounded.add(k)
            elif not consts:
                folds[k] = (_ABOVE, None)
            elif not downs:
                folds[k] = (_ABOVE, max(consts))
            else:
                folds[k] = (_BELOW, min(consts))
        cuts: dict[str, list[Any]] = {}
        if intervals and not raw_reader:
            for k in assigned - steps.keys() - cost_keys:
                cuts[k] = sorted(
                    {_as_float(c) for c in numeric_constants(conditions.get(k, ()))}
                )
        return cls(folds, frozenset(unbounded), cuts)

    def __call__(self, state: PlanningState) -> Any:
        folds = self._folds
        cuts = self._intervals
        if self.raw and not folds:
            return self._intervals_only(state)
        out: list[tuple[str, Any]] = []
        for k, v in state.conditions:
            fold = folds.get(k)
            if fold is not None and _finite_number(v):
                side, bound = fold
                if bound is None or (v > bound if side == _ABOVE else v < bound):
                    out.append((k, side))
                    continue
            points = cuts.get(k)
            if points is not None and _finite_number(v):
                # Interval 2i lies below points[i]; 2i + 1 is points[i] itself.
                i = bisect_left(points, v)
                on = i < len(points) and points[i] == v
                out.append((k, (_INTERVAL, 2 * i + on)))
                continue
            out.append((k, strict_key(v)))
        return frozenset(out)

    def _intervals_only(self, state: PlanningState) -> Any:
        """:meth:`__call__` when membership is exact: unfolded pairs as they are."""
        cuts = self._intervals
        out: list[tuple[str, Any]] = []
        append = out.append
        for kv in state.conditions:
            points = cuts.get(kv[0])
            v = kv[1]
            if points is not None and type(v) in (int, float) and math.isfinite(v):
                i = bisect_left(points, v)
                on = i < len(points) and points[i] == v
                append((kv[0], (_INTERVAL, 2 * i + on)))
            else:
                append(kv)
        return frozenset(out)


def _as_float(value: Fraction) -> Any:
    """``value`` as a float when that is exact (faster to compare), else as is."""
    as_float = float(value)
    return as_float if as_float == value else value


def _finite_number(value: Any) -> bool:
    return is_number(value) and math.isfinite(value)


def _heuristic(
    state: PlanningState,
    goal_conditions: Mapping[str, Any],
    *,
    per_action: int = 1,
    min_cost: float = 1.0,
    strict: bool = True,
) -> float:
    """Admissible, consistent heuristic for the A* search.

    ``ceil(unsatisfied / per_action) * min_cost`` where ``unsatisfied`` is
    the number of goal conditions the state does not yet meet.  At least
    ``ceil(unsatisfied / per_action)`` more actions are needed because no
    action establishes more than ``per_action`` goal conditions, and each
    of them costs at least ``min_cost``.  With the defaults
    (``per_action=1``, ``min_cost=1.0``) this is the plain count, which is
    only admissible when every action costs at least 1 and establishes at
    most one goal condition; :func:`_search` always supplies the scalars
    from :func:`_heuristic_scale` so the estimate never overshoots.

    ``strict=False`` counts by ``(key, value)`` membership, which is exact
    when :func:`_membership_is_exact` holds and allocates nothing (#63).
    """
    unsatisfied = 0
    if strict:
        meets = state.meets
        for k, v in goal_conditions.items():
            if not meets(k, v):
                unsatisfied += 1
    else:
        conditions = state.conditions
        for kv in goal_conditions.items():
            if kv not in conditions and not (
                # A predicate is never a stored value: ask it (#157).
                isinstance(kv[1], Predicate)
                and kv[1].holds(*state._lookup(kv[0]))
            ):
                unsatisfied += 1
    if unsatisfied == 0 or min_cost <= 0.0:
        return 0.0
    return math.ceil(unsatisfied / per_action) * min_cost


# ---------------------------------------------------------------------------
# Reachability pre-check
# ---------------------------------------------------------------------------


def _is_reachable(
    start: PlanningState,
    goal_conditions: Mapping[str, Any],
    actions: list[ActionSpec],
) -> bool:
    """Fast check: every unsatisfied goal condition must be producible by some action.

    This is a necessary (not sufficient) condition for plan existence.
    Used as a cheap early-exit before entering the full A* search.

    Dynamic-effect actions cannot be introspected statically; any goal
    key listed in their ``effect_keys`` is treated as producible with
    any value, and the check short-circuits conservatively to ``True``
    for those keys.
    """
    if _has_predicate(goal_conditions) or any(a._has_numeric_effects for a in actions):
        return _is_reachable_with_predicates(start, goal_conditions, actions)
    # ``==`` may take a 1 for a True (#157), so this may pass a goal strict
    # equality cannot reach: harmless in a necessary test, and cheaper.
    producible: set[tuple[str, Any]] = set()
    dynamic_keys: set[str] = set()
    for action in actions:
        if action.has_dynamic_effects:
            dynamic_keys.update(action.effect_keys or ())
        else:
            for k, v in action.effects.items():  # type: ignore[union-attr]
                producible.add((k, v))

    conditions = start.conditions
    for kv in goal_conditions.items():
        if kv in conditions or kv[0] in dynamic_keys:
            continue
        if kv not in producible:
            return False
    return True


def _is_reachable_with_predicates(
    start: PlanningState,
    goal_conditions: Mapping[str, Any],
    actions: list[ActionSpec],
) -> bool:
    """:func:`_is_reachable` for a goal with predicates or numeric effects (#157).

    A numeric effect counts in its direction from the start value (or a
    number an action assigns): ``Inc`` cannot bring ``5`` to ``Lt(3)``.
    """
    # Values per key, typed: a plain set would fold False into 0 and True
    # into 1, which strict predicates tell apart.
    producible: dict[str, dict[Any, Any]] = {}
    dynamic_keys: set[str] = set()
    for action in actions:
        if action.has_dynamic_effects:
            dynamic_keys.update(action.effect_keys or ())
        else:
            for k, v in action.effects.items():  # type: ignore[union-attr]
                producible.setdefault(k, {})[strict_key(v)] = v

    state_dict = start.as_context()
    for k, v in goal_conditions.items():
        if condition_met(state_dict, k, v) or k in dynamic_keys:
            continue
        held = (True, state_dict[k]) if k in state_dict else (False, None)
        if not can_reach(v, producible.get(k, {}).values(), start=held):
            return False
    return True


# ---------------------------------------------------------------------------
# Relevance pruning
# ---------------------------------------------------------------------------


def relevant_actions(
    goal_conditions: Mapping[str, Any], actions: list[ActionSpec]
) -> list[ActionSpec]:
    """Drop the actions that cannot contribute to ``goal_conditions``.

    A key is relevant when the goal reads it or when an action that writes a
    relevant key reads it in a precondition or in its declared ``cost_keys``
    (a backward closure over keys).
    An action is kept when it writes at least one relevant key; dynamic
    effects count through their declared ``effect_keys``, and when a relevant
    action has dynamic effects nothing is dropped at all, because such an
    effect may read any key.

    Dropping the rest is sound: preconditions and goal conditions only ever
    read relevant keys, so an action that writes none of them cannot change
    what any later action or the goal sees. All it could do in a plan is add
    cost. Searching through such actions multiplies the state space by every
    combination of the facts they write, which is what made domains with a
    few reachable but useless actions exponentially slower than their size.
    """
    relevant: set[str] = set(goal_conditions)
    footprints = [(action, action.effect_key_set()) for action in actions]
    kept: list[ActionSpec] = []
    pending = footprints
    frontier = set(relevant)
    while frontier and pending:
        still: list[tuple[ActionSpec, frozenset[str]]] = []
        newly: set[str] = set()
        for action, written in pending:
            if written & frontier:
                kept.append(action)
                newly.update(k for k in action.preconditions if k not in relevant)
                if action.cost_keys:
                    newly.update(k for k in action.cost_keys if k not in relevant)
            else:
                still.append((action, written))
        relevant |= newly
        frontier = newly
        pending = still
    if any(a.has_dynamic_effects for a in kept):
        # A callable effect reads whatever it likes from the state, so the keys
        # a relevant action depends on are unknown: every action may matter.
        # Same conservatism as the backward optimisation pass.
        return list(actions)
    order = {id(a): i for i, a in enumerate(actions)}
    kept.sort(key=lambda a: order[id(a)])
    return kept


# ---------------------------------------------------------------------------
# Two-pass optimization
# ---------------------------------------------------------------------------


def _needs(items: Any, exact: bool) -> dict[tuple[str, Any], tuple[str, Any]]:
    """Conditions keyed so ``(k, 1)`` and ``(k, True)`` stay two needs (#157);
    by the pair itself when no such values meet (:func:`_membership_is_exact`)."""
    if exact:
        return {kv: kv for kv in items}
    return {(k, strict_key(v)): (k, v) for k, v in items}


def _backward_optimization(
    actions: tuple[ActionSpec, ...],
    goal_conditions: Mapping[str, Any],
    start: PlanningState | None = None,
    *,
    exact: bool = False,
) -> tuple[ActionSpec, ...]:
    """Backward pass: keep only actions whose effects are needed.

    Walk the plan backward. Track which conditions are still needed
    (starting from goal conditions). An action is kept only if at least
    one of its effects is needed. Its preconditions then become needed
    for earlier actions, and so do the values its declared ``cost_keys``
    had when the plan reached it (#119), which takes ``start`` to replay.

    Dynamic-effect actions read arbitrary state at execution time; the
    backward pass has no static way to know which keys they depend on,
    so the optimization is skipped entirely when any action has
    dynamic effects.  A* has already returned an optimal path — the
    pass is a best-effort shortener, and bailing out is safe.
    """
    dynamic = [a.name for a in actions if a.has_dynamic_effects]
    if dynamic:
        logger.debug(
            "skipping backward optimization: plan contains dynamic-effect "
            "action(s) %s whose state reads cannot be tracked statically; "
            "returning A* result unmodified",
            dynamic,
        )
        return actions

    pre_states: list[PlanningState] = []
    if start is not None and any(a.cost_keys for a in actions):
        sim = start
        for action in actions:
            pre_states.append(sim)
            sim = sim.apply(action.get_effects(sim.as_context()))

    needed = _needs(goal_conditions.items(), exact)
    # Keys a kept Inc / Dec counts from: every earlier write to them matters,
    # up to the closest assignment (#157).
    counted: set[str] = set()
    kept: list[ActionSpec] = []

    for index in range(len(actions) - 1, -1, -1):
        action = actions[index]
        effects = cast(Mapping[str, Any], action.effects)
        # An effect feeds a need when its value meets the needed condition
        # (equality, or a predicate it satisfies); a numeric effect when it
        # may, since earlier steps decide where it counts from.
        fed = [
            need
            for need, (k, cond) in needed.items()
            if k in effects and effect_may_satisfy(cond, effects[k])
        ]
        if fed or not counted.isdisjoint(effects):
            kept.append(action)
            # Remove the conditions an assignment satisfies (a numeric effect
            # leaves them needed: the earlier increments count too), add
            # preconditions as new needs.
            for need in fed:
                if not isinstance(effects[need[0]], NumericEffect):
                    del needed[need]
            needed.update(_needs(action.preconditions.items(), exact))
            for k, v in effects.items():
                if isinstance(v, NumericEffect):
                    counted.add(k)
                else:
                    counted.discard(k)
            if pre_states and action.cost_keys:
                pre = pre_states[index]
                needed.update(
                    _needs(
                        [(k, pre.get(k)) for k in action.cost_keys if k in pre], exact
                    )
                )

    kept.reverse()
    return tuple(kept)


def _forward_optimization(
    actions: tuple[ActionSpec, ...],
    start: PlanningState,
    goal_conditions: Mapping[str, Any],
) -> tuple[ActionSpec, ...]:
    """Forward pass: skip actions whose effects are already true.

    Simulate the plan forward. If an action's effects are already
    satisfied in the current state, skip it — it's redundant.
    Verify the final state still satisfies the goal; if not, fall back
    to the unoptimized input.
    """
    kept: list[ActionSpec] = []
    current = start
    # A dropped action can break a later predicate precondition: replay the
    # preconditions then (#157).  Changes compare strictly: k=0 -> k=False is
    # one.
    strict = _has_predicate(goal_conditions) or any(a._has_predicates for a in actions)

    for action in actions:
        # Check if this action actually changes state toward the goal.
        # Dynamic-effect actions are always kept — their effects depend
        # on the simulated state and may produce new values we cannot
        # evaluate without running the callable.
        current_dict = current.as_context()
        resolved = action.get_effects(current_dict)
        if action.has_dynamic_effects or _changes(current_dict, resolved):
            if strict and not current.satisfies(action.preconditions):
                return actions  # dropping an earlier action broke this one
            kept.append(action)
            current = current.apply(resolved)

    # Verify goal is still satisfied
    if current.satisfies(goal_conditions):
        return tuple(kept)
    return actions  # Fall back to unoptimized


def _changes(state: Mapping[str, Any], effects: Mapping[str, Any]) -> bool:
    """Whether ``effects`` change ``state``; ``1`` to ``True`` is a change (#157)."""
    for k, v in effects.items():
        if k not in state:
            return True
        old = state[k]
        if old is not v and not strict_equal(old, v):
            return True
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def _domain_estimate(
    domain: DomainHeuristic,
    goal_conditions: Mapping[str, Any],
    goal_count: Callable[[PlanningState], float],
) -> Callable[[PlanningState], float]:
    """A* estimate for a domain heuristic (#164): checked, combined if admissible.

    An ``admissible=True`` heuristic is combined with the goal count by
    ``max``, which is admissible when both are; otherwise ``fn`` guides the
    search alone.
    """

    def estimate(state: PlanningState) -> float:
        return domain.estimate(state.as_context(), goal_conditions)

    if not domain.admissible:
        return estimate

    def combined(state: PlanningState) -> float:
        return max(goal_count(state), estimate(state))

    return combined


def _search(
    start: PlanningState,
    goal_conditions: Mapping[str, Any],
    actions: list[ActionSpec],
    t0: float,
    deadline: float | None = None,
    *,
    tracer: Any = None,
    record_expansions: bool = False,
    attempt: int = 1,
    weight: float = 1.0,
    memo: CostMemo | None = None,
    heuristic: HeuristicSpec = "auto",
    partial_order_reduction: PartialOrderReduction = "auto",
    fold_intervals: bool = False,
) -> tuple[Plan | None, int]:
    """One A* search, choosing its heuristic and pruning (#156).

    An explicit ``heuristic`` (a name other than ``"auto"``, or a domain
    heuristic, #164) runs once, with partial-order reduction unless
    ``partial_order_reduction=False``.  ``"auto"`` runs the classic search
    (goal count; reduction only if ``partial_order_reduction=True``) for up
    to :data:`AUTO_ESCALATE_AFTER` expansions, then, if it has not finished,
    restarts with reduction (unless ``False``) and, for ``weight > 1``,
    ``h_ff``.  Both phases are optimal at ``weight == 1``: the goal count is
    admissible and the reduction preserves optimality.  ``nodes_explored``
    counts both phases.
    """
    once: dict[str, Any] = dict(
        tracer=tracer,
        record_expansions=record_expansions,
        attempt=attempt,
        weight=weight,
        memo=memo,
        fold_intervals=fold_intervals,
    )
    if heuristic != "auto":
        return _search_once(
            start,
            goal_conditions,
            actions,
            t0,
            deadline,
            heuristic=heuristic,
            prune=partial_order_reduction is not False,
            **once,
        )
    strong: HeuristicName = "goal_count" if weight <= 1.0 else "h_ff"
    strong_prune = partial_order_reduction is not False
    first_prune = partial_order_reduction is True
    if (strong, strong_prune) == ("goal_count", first_prune):
        # Nothing stronger to escalate to.
        return _search_once(
            start,
            goal_conditions,
            actions,
            t0,
            deadline,
            heuristic="goal_count",
            prune=first_prune,
            **once,
        )
    try:
        return _search_once(
            start,
            goal_conditions,
            actions,
            t0,
            deadline,
            heuristic="goal_count",
            prune=first_prune,
            node_budget=AUTO_ESCALATE_AFTER,
            **once,
        )
    except _NodeBudgetSpent as spent:
        found, nodes = _search_once(
            start,
            goal_conditions,
            actions,
            t0,
            deadline,
            heuristic=strong,
            prune=strong_prune,
            **once,
        )
        total = spent.nodes + nodes
        return (_with_nodes(found, total) if found is not None else None), total


def _search_once(
    start: PlanningState,
    goal_conditions: Mapping[str, Any],
    actions: list[ActionSpec],
    t0: float,
    deadline: float | None = None,
    *,
    tracer: Any = None,
    record_expansions: bool = False,
    attempt: int = 1,
    weight: float = 1.0,
    memo: CostMemo | None = None,
    heuristic: HeuristicSpec = "goal_count",
    prune: bool = False,
    node_budget: int | None = None,
    fold_intervals: bool = False,
) -> tuple[Plan | None, int]:
    """Core A* search loop.

    Separated from :func:`plan` so the blacklist fallback can call it
    without duplicating the search implementation.

    Args:
        deadline: Absolute monotonic time (seconds) after which the search
            should stop and return the best complete plan found so far.
            ``None`` means no limit (original behaviour).
        tracer: Optional :class:`~langgoap.tracing.PlanningTracer` whose
            ``on_search_expand`` / ``on_search_dead_end`` hooks receive
            per-expansion and dead-end events.  ``on_search_complete`` is
            *not* fired from this function — :func:`plan` owns the single
            completion event so retry loops do not produce duplicates.
        record_expansions: Opt-in gate for the per-expansion firehose.
            Must be ``True`` *and* a tracer supplied for any hook to fire.
        attempt: 1-based index of this search invocation within the
            enclosing :func:`plan` call.  Included in every
            ``on_search_dead_end`` detail so consumers can reconstruct
            the retry shape (e.g. blacklist fallback) from the event
            stream even though only one completion event is emitted.

    Returns:
        ``(plan, nodes_explored)`` — ``plan`` is ``None`` when no path
        exists or the deadline expired before a complete plan was found.
        ``weight`` > 1 runs weighted A* (``f = g + weight * h``): complete
        and faster, which is what the anytime schedule in :func:`plan`
        relies on.  The cost is within ``weight`` times optimal only with an
        admissible heuristic (``goal_count``, ``h_max``, ``lm_cut``, or a
        domain heuristic whose ``admissible=True`` claim holds), not with
        ``h_ff`` / ``h_add``, which a weighted ``"auto"`` search escalates
        to.
        ``nodes_explored`` is always the number of nodes popped during
        this attempt and feeds the aggregate reported by :func:`plan`.

    Raises:
        _NodeBudgetSpent: ``node_budget`` nodes were expanded without
            reaching the goal (only when a budget is given).
    """
    # Resolve hooks once, up-front.  Missing attributes (legacy tracers
    # pre-dating the search hooks) resolve to ``None`` and silently
    # skip at each call site — this is the "zero overhead when silent"
    # path guaranteed by the public API.
    record = tracer is not None and record_expansions
    if memo is None:
        memo = CostMemo()
    on_expand = getattr(tracer, "on_search_expand", None) if record else None
    on_dead_end = getattr(tracer, "on_search_dead_end", None) if record else None

    # Reachability pre-check
    if not _is_reachable(start, goal_conditions, actions):
        if on_dead_end is not None:
            on_dead_end(
                "not_reachable",
                {
                    "goal_conditions": dict(goal_conditions),
                    "attempt": attempt,
                },
            )
        return None, 0

    # Only the actions that can move the goal take part in the search.
    actions = relevant_actions(goal_conditions, actions)

    # Sort actions by descending precondition count (specificity tie-breaking)
    sorted_actions = sorted(actions, key=lambda a: len(a.preconditions), reverse=True)

    # Strict equality by frozenset membership when no value can collide (#157).
    exact = _membership_is_exact(start, goal_conditions, sorted_actions)
    satisfies: Callable[[PlanningState, Mapping[str, Any]], bool] = (
        PlanningState.satisfies_by_membership if exact else PlanningState.satisfies
    )

    # Hoist the single-use detection out of the per-expansion loop: the
    # common case (every action is rerunnable) pays no cost.
    has_single_use_actions = any(not a.can_rerun for a in sorted_actions)

    # A* search — ``counter`` is a mutable box so ``_expand_neighbors`` can
    # increment the tie-breaker and keep the open list's ordering stable
    # across calls.
    counter = [0]

    def _make_goal_count() -> Callable[[PlanningState], float]:
        per_action, min_cost = _heuristic_scale(
            goal_conditions, sorted_actions, start=start, memo=memo
        )
        return lambda st: _heuristic(
            st,
            goal_conditions,
            per_action=per_action,
            min_cost=min_cost,
            strict=not exact,
        )

    domain = as_domain_heuristic(heuristic)
    heuristic_fn: Callable[[PlanningState], float]
    if domain is not None:
        heuristic_fn = _domain_estimate(domain, goal_conditions, _make_goal_count())
    elif heuristic == "goal_count":
        heuristic_fn = _make_goal_count()
    else:
        heuristic_fn = build_heuristic(
            cast(HeuristicName, heuristic),
            goal_conditions,
            sorted_actions,
            start=start,
            memo=memo,
            weight=weight,
            goal_count_fn=_make_goal_count,
        )

    h0 = heuristic_fn(start)
    if math.isinf(h0):
        if on_dead_end is not None:
            on_dead_end(
                "not_reachable",
                {
                    "goal_conditions": dict(goal_conditions),
                    "attempt": attempt,
                },
            )
        return None, 0

    pruner = StubbornSetPruner.build(goal_conditions, sorted_actions) if prune else None
    # [applicable actions seen, kept] while the pruner is on probation.
    por_tally = [0, 0]

    root = _SearchNode(
        f_score=weight * h0,
        g_score=0.0,
        counter=counter[0],
        state=start,
        h_score=h0,
    )
    open_list: list[_SearchNode] = [root]
    # States are told apart strictly (k=0 is not k=False, #157): by their
    # frozenset when no value can collide, else by the state itself, whose
    # equality is strict; numeric effects fold values no condition separates.
    state_key: Callable[[PlanningState], Any] = (
        _conditions_key if exact else _same_state
    )
    node_limit: int | None = None
    unbounded: list[str] = []
    if fold_intervals or any(a._has_numeric_effects for a in sorted_actions):
        numeric_key = _NumericStateKey.build(
            goal_conditions, sorted_actions, intervals=fold_intervals
        )
        numeric_key.raw = exact
        if numeric_key.folds_anything:
            state_key = numeric_key
        unbounded = sorted(numeric_key.unbounded)
        if unbounded:
            node_limit = UNBOUNDED_NUMERIC_NODE_LIMIT
    # Map from state → best g_score seen (the start is never pruned).
    best_g: dict[Any, float] = {state_key(start): 0.0}
    nodes_explored = 0

    while open_list:
        # Deadline: a single A* run has no "best so far" (the first goal it
        # pops is the only complete plan it ever sees), so give up and let
        # the anytime loop in :func:`plan` keep the plan from a previous,
        # more heavily weighted iteration.
        if deadline is not None and _clock() >= deadline:
            return None, nodes_explored
        if node_budget is not None and nodes_explored >= node_budget:
            raise _NodeBudgetSpent(nodes_explored)
        if node_limit is not None and nodes_explored >= node_limit:
            logger.warning(
                "Gave up after %d expansions: %s both increase and decrease, so "
                "the search space has no bound and the goal may be unreachable. "
                "Bound the keys with preconditions, or plan with time_budget_ms.",
                nodes_explored,
                unbounded,
            )
            return None, nodes_explored
        current = heapq.heappop(open_list)
        nodes_explored += 1
        if pruner is not None and nodes_explored == POR_PROBE_EXPANSIONS:
            seen, kept = por_tally
            if seen and (seen - kept) < POR_MIN_PRUNED_FRACTION * seen:
                # Stubborn sets are keeping (nearly) everything: stop paying
                # for them.  Sound: expanding every applicable action is a
                # superset of any stubborn set.
                pruner = None

        if on_expand is not None:
            on_expand(
                current.counter,
                current.state,
                current.g_score,
                current.f_score - current.g_score,
                current.f_score,
                current.trace_parent_id,
                current.trace_action_name,
            )

        if satisfies(current.state, goal_conditions):
            # With ``weight == 1`` and an admissible heuristic the first goal
            # popped is optimal; with ``weight > 1`` it is a complete plan
            # found faster for weighted / anytime search.
            built = _build_plan_from_node(
                current, start, goal_conditions, nodes_explored, t0, memo, exact=exact
            )
            return built, nodes_explored

        # Skip if we've found a better path to this state
        if current.g_score > best_g.get(state_key(current.state), float("inf")):
            continue

        _expand_neighbors(
            current,
            sorted_actions,
            best_g,
            open_list,
            counter,
            heuristic_fn=heuristic_fn,
            pruner=pruner,
            por_tally=por_tally,
            has_single_use_actions=has_single_use_actions,
            weight=weight,
            state_key=state_key,
            satisfies=satisfies,
            memo=memo,
        )

    # Open list exhausted without reaching the goal — reachability pre-check
    # was optimistic (e.g. preconditions unreachable despite effect coverage).
    if on_dead_end is not None:
        on_dead_end(
            "exhausted",
            {"nodes_explored": nodes_explored, "attempt": attempt},
        )
    return None, nodes_explored  # No path found


def _simulate(
    actions: tuple[ActionSpec, ...], start: PlanningState, memo: CostMemo
) -> tuple[list[PlanningState], float]:
    """The expected states and the total cost of *actions* from *start*."""
    expected: list[PlanningState] = []
    sim_state = start
    total_cost = 0.0
    for a in actions:
        sim_dict = sim_state.as_context()
        total_cost += memo.cost(a, sim_state, sim_dict)
        sim_state = sim_state.apply(a.get_effects(sim_dict))
        expected.append(sim_state)
    return expected, total_cost


def _build_plan_from_node(
    node: _SearchNode,
    start: PlanningState,
    goal_conditions: Mapping[str, Any],
    nodes_explored: int,
    t0: float,
    memo: CostMemo | None = None,
    *,
    exact: bool = False,
) -> Plan:
    """Materialize a :class:`Plan` from a goal-satisfying search node."""
    if memo is None:
        memo = CostMemo()
    raw_actions = node.actions
    original_len = len(raw_actions)
    # Two-pass optimization
    optimized = _backward_optimization(raw_actions, goal_conditions, start, exact=exact)
    optimized = _forward_optimization(optimized, start, goal_conditions)
    expected, total_cost = _simulate(optimized, start, memo)
    if len(optimized) != original_len and total_cost > node.g_score + 1e-9:
        # The shortener dropped an action a later dynamic cost relied on
        # (#119): the path A* found stands.
        optimized = raw_actions
        expected, total_cost = _simulate(optimized, start, memo)
    actions_pruned = original_len - len(optimized)

    elapsed_ms = (_clock() - t0) * 1000
    return Plan(
        actions=optimized,
        expected_states=tuple(expected),
        total_cost=total_cost,
        metadata=PlanMetadata(
            nodes_explored=nodes_explored,
            planning_time_ms=elapsed_ms,
            actions_pruned=actions_pruned,
        ),
        score=SimpleScore(scalar=total_cost),
    )


def _expand_neighbors(
    current: _SearchNode,
    sorted_actions: list[ActionSpec],
    best_g: dict[Any, float],
    open_list: list[_SearchNode],
    counter: list[int],
    *,
    heuristic_fn: Callable[[PlanningState], float],
    pruner: StubbornSetPruner | None = None,
    por_tally: list[int] | None = None,
    has_single_use_actions: bool = False,
    weight: float = 1.0,
    memo: CostMemo | None = None,
    state_key: Callable[[PlanningState], Any] = _same_state,
    satisfies: Callable[[PlanningState, Mapping[str, Any]], bool] = (
        PlanningState.satisfies
    ),
) -> None:
    """Push every improving neighbour of ``current`` onto the open list.

    ``counter`` is a single-element mutable list used as a tie-breaker
    box so the caller's value survives across invocations.

    When ``has_single_use_actions`` is ``True`` the expander tracks the
    set of action names already on the path through ``current`` and
    skips any successor whose action has ``can_rerun=False``.  The flag
    is hoisted to the caller so the common case (every action is
    rerunnable) pays no per-expansion cost.

    ``state_key`` is how ``best_g`` tells states apart (see
    :class:`_NumericStateKey`); the default is the state itself.
    ``satisfies`` checks conditions (see :func:`_membership_is_exact`).
    """
    state = current.state
    current_key = state_key(state)
    current_dict = current.state.as_context()
    used_names: frozenset[str] = (
        frozenset(a.name for a in current.actions)
        if has_single_use_actions
        else frozenset()
    )
    applicable = [
        action
        for action in sorted_actions
        if (action.can_rerun or action.name not in used_names)
        and satisfies(state, action.preconditions)
    ]
    if pruner is not None and len(applicable) > 1:
        seen = len(applicable)
        applicable = pruner.prune(current.state, applicable, used_names=used_names)
        if por_tally is not None:
            por_tally[0] += seen
            por_tally[1] += len(applicable)

    for action in applicable:
        effects = action.get_effects(current_dict)
        if satisfies(state, effects):
            continue  # no-op transition: every effect already holds, nothing to copy
        new_state = state.apply(effects)
        new_key = state_key(new_state)
        if new_key == current_key:
            continue  # no-op transition (or one a numeric fold cannot tell apart)
        cost = action.cost
        if callable(cost):
            # Declared keys go through the memo; an undeclared cost is asked
            # as it always was, with no lookup in between.
            if memo is None or action.cost_keys is None:
                cost = action.get_cost(current_dict)
            else:
                cost = memo.cost(action, current.state, current_dict)
        tentative_g = current.g_score + cost
        if tentative_g >= best_g.get(new_key, float("inf")):
            continue
        h = heuristic_fn(new_state)
        if math.isinf(h):
            continue  # dead-end state proven unreachable under delete relaxation
        best_g[new_key] = tentative_g
        counter[0] += 1
        heapq.heappush(
            open_list,
            _SearchNode(
                f_score=tentative_g + weight * h,
                g_score=tentative_g,
                counter=counter[0],
                state=new_state,
                actions=current.actions + (action,),
                trace_parent_id=current.counter,
                trace_action_name=action.name,
                h_score=h,
            ),
        )


def _with_nodes(plan_obj: Plan, nodes_explored: int) -> Plan:
    """Return *plan_obj* with ``metadata.nodes_explored`` set to the total."""
    if plan_obj.metadata.nodes_explored == nodes_explored:
        return plan_obj
    return replace(
        plan_obj, metadata=replace(plan_obj.metadata, nodes_explored=nodes_explored)
    )


def _run_search(
    start: PlanningState,
    goal_conditions: Mapping[str, Any],
    actions: list[ActionSpec],
    t0: float,
    deadline: float | None,
    *,
    tracer: Any,
    record_expansions: bool,
    attempt: int,
    memo: CostMemo | None = None,
    heuristic: HeuristicSpec = "auto",
    partial_order_reduction: PartialOrderReduction = "auto",
    fold_intervals: bool = False,
    weight: float = 1.0,
) -> tuple[Plan | None, int]:
    """One logical search: plain/weighted A* without a deadline, anytime A* with one.

    The anytime loop runs weighted A* over :data:`ANYTIME_WEIGHTS`.  Each
    iteration is complete, so the first one that finishes yields a usable
    plan; later, tighter iterations can only improve it and the ``1.0``
    iteration is optimal.  Under ``heuristic="auto"`` each iteration
    starts as the classic goal-count search; one that outgrows
    :data:`AUTO_ESCALATE_AFTER` escalates (``h_ff`` when weighted, partial-
    order reduction), and the final ``1.0`` iteration stays admissible.
    """
    if deadline is None:
        return _search(
            start,
            goal_conditions,
            actions,
            t0,
            None,
            tracer=tracer,
            record_expansions=record_expansions,
            attempt=attempt,
            weight=weight,
            memo=memo,
            heuristic=heuristic,
            partial_order_reduction=partial_order_reduction,
            fold_intervals=fold_intervals,
        )
    best: Plan | None = None
    total = 0
    for w in ANYTIME_WEIGHTS:
        if _clock() >= deadline:
            break
        result, n = _search(
            start,
            goal_conditions,
            actions,
            t0,
            deadline,
            tracer=tracer,
            record_expansions=record_expansions,
            attempt=attempt,
            weight=w,
            memo=memo,
            heuristic=heuristic,
            partial_order_reduction=partial_order_reduction,
            fold_intervals=fold_intervals,
        )
        total += n
        if result is None:
            # Either the deadline interrupted this iteration (keep the best
            # so far) or weighted A*, which is complete, proved no plan
            # exists.  Both end the loop.
            break
        if best is None or result.total_cost < best.total_cost:
            best = result
    return (_with_nodes(best, total) if best is not None else None), total


def plan(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec,
    actions: list[ActionSpec],
    blacklisted_actions: list[str] | None = None,
    *,
    time_budget_ms: float | None = None,
    tracer: Any = None,
    record_expansions: bool = False,
    blacklist_fallback: bool | None = None,
    heuristic: HeuristicSpec = "auto",
    partial_order_reduction: PartialOrderReduction = "auto",
    fold_intervals: bool = False,
    weight: float = 1.0,
) -> Plan | None:
    """Find an optimal (or weighted/anytime) action sequence from start to goal using A*.

    Args:
        start: Current world state.  Accepts a plain ``dict`` for
            convenience; it will be coerced to ``PlanningState`` internally.
        goal: Goal specification with target conditions.
        actions: Available actions to choose from.
        blacklisted_actions: Action names to exclude from planning.
        blacklist_fallback: When the blacklist makes the goal unreachable,
            ``True`` retries with the full action set (re-admitting the
            blacklisted actions) instead of returning ``None``.  ``None``
            (default) reads ``goal.policy.blacklist_fallback``, which is
            ``False`` unless the caller opted in: a permanently failing,
            human-denied, or guard-blocked action must not be re-run just
            because it is the only path (issue #15).
        time_budget_ms: Optional wall-clock budget in milliseconds.
            When set, the search is *anytime*: weighted A* runs with the
            tightening schedule :data:`ANYTIME_WEIGHTS`, so a complete
            plan is available early and is improved while the budget lasts;
            the final iteration is optimal A*.
            ``None`` (the default) means no limit — plain A* at *weight*.
        tracer: Optional :class:`~langgoap.tracing.PlanningTracer` that
            receives per-expansion, dead-end, and completion events when
            ``record_expansions`` is also ``True``.
        record_expansions: Opt-in gate for the search-tree firehose.
            Off by default so production planning stays zero-overhead.
        heuristic: Heuristic to guide search (#156): ``"auto"`` (default)
            runs the classic goal-count search, which is fastest unless the
            search is large, and after :data:`AUTO_ESCALATE_AFTER`
            expansions restarts it with partial-order reduction (and
            ``h_ff`` when weighted).  Or one of ``"goal_count"``,
            ``"h_max"`` / ``"lm_cut"`` (admissible; fewer nodes but costly
            per node), ``"h_ff"`` / ``"h_add"`` (inadmissible).  A callable
            ``(world_state, goal_conditions) -> float`` or a
            :class:`~langgoap.planner.heuristics.DomainHeuristic` plugs in a
            heuristic written for the domain (#164); a bare callable makes
            no admissibility claim, and ``DomainHeuristic(admissible=True)``
            is combined with the goal count by ``max``.
        partial_order_reduction: Strong Stubborn Set pruning of commuting
            actions (#156): ``"auto"`` (default) applies it when ``"auto"``
            escalates (always, with an explicit heuristic), ``True`` always,
            ``False`` never.  Sound and optimal-preserving; bypassed for
            dynamic effects or undeclared callable costs, and switched off
            for the rest of a search that it prunes almost nothing of.
        weight: Heuristic inflation factor ``f = g + weight * h`` when
            ``time_budget_ms`` is ``None`` (default ``1.0`` = optimal).
        fold_intervals: Treat two numbers that actions assign to a key as
            one search state when they fall in the same interval between
            the constants that key's conditions mention (``x = 21`` and
            ``x = 37`` under ``x >= 20``; #157).  Exact, so plans stay
            optimal; the plan keeps the real values.  Pays when actions
            assign many numbers no condition tells apart, and costs a
            little per node otherwise (see
            ``tests/benchmarks/test_interval_folding_bench.py``).  Not
            applied to a key a cost reads, nor with dynamic effects or a
            callable cost without ``cost_keys``.  Default ``False``.

    Returns:
        A Plan if a path exists, None if the goal is unreachable.
    """
    validate_heuristic(heuristic)
    if weight < 1.0:
        raise ValueError(f"weight must be >= 1.0, got {weight!r}")
    if isinstance(start, dict):
        start = PlanningState.from_dict(start)
    t0 = _clock()
    goal_conditions = goal.conditions
    memo = CostMemo()  # one planning call: each dynamic cost once per input (#118)
    deadline = (t0 + time_budget_ms / 1000.0) if time_budget_ms is not None else None

    # Single owner of ``on_search_complete`` — see :func:`_search` for
    # the rationale.  Retry loops (blacklist fallback) still produce
    # exactly one completion event per ``plan()`` invocation.
    on_complete = (
        getattr(tracer, "on_search_complete", None)
        if tracer is not None and record_expansions
        else None
    )

    def _emit_complete(found: bool, total_nodes: int) -> None:
        if on_complete is not None:
            on_complete(total_nodes, (_clock() - t0) * 1000, found)

    # Early exit: goal already satisfied
    if start.satisfies(goal_conditions):
        elapsed_ms = (_clock() - t0) * 1000
        _emit_complete(True, 0)
        return Plan(
            actions=(),
            expected_states=(),
            total_cost=0.0,
            metadata=PlanMetadata(
                nodes_explored=0,
                planning_time_ms=elapsed_ms,
            ),
            score=SimpleScore(scalar=0.0),
        )

    if blacklist_fallback is None:
        blacklist_fallback = goal.policy.blacklist_fallback

    # Filter blacklisted actions
    blacklist_set = set(blacklisted_actions) if blacklisted_actions else set()
    if blacklist_set:
        available = [a for a in actions if a.name not in blacklist_set]
        result, n1 = _run_search(
            start,
            goal_conditions,
            available,
            t0,
            deadline,
            tracer=tracer,
            record_expansions=record_expansions,
            attempt=1,
            memo=memo,
            heuristic=heuristic,
            partial_order_reduction=partial_order_reduction,
            fold_intervals=fold_intervals,
            weight=weight,
        )
        if result is not None or not blacklist_fallback:
            _emit_complete(result is not None, n1)
            return result
        # Opt-in blacklist fallback: the filtered action set made the goal
        # unreachable, so retry with all actions and let the executor
        # decide at runtime.
        result, n2 = _run_search(
            start,
            goal_conditions,
            actions,
            t0,
            deadline,
            tracer=tracer,
            record_expansions=record_expansions,
            attempt=2,
            memo=memo,
            heuristic=heuristic,
            partial_order_reduction=partial_order_reduction,
            fold_intervals=fold_intervals,
            weight=weight,
        )
        _emit_complete(result is not None, n1 + n2)
        # Report the whole planning effort, not just the second search
        # (issue #23).
        return _with_nodes(result, n1 + n2) if result is not None else None

    result, n = _run_search(
        start,
        goal_conditions,
        actions,
        t0,
        deadline,
        tracer=tracer,
        record_expansions=record_expansions,
        attempt=1,
        memo=memo,
        heuristic=heuristic,
        partial_order_reduction=partial_order_reduction,
        fold_intervals=fold_intervals,
        weight=weight,
    )
    _emit_complete(result is not None, n)
    return result
