"""Replans from precomputed contingencies, without a search (#255).

``langgoap verify`` computes, for each step of the nominal plan, the plan to
switch to if that step fails: a *contingency*.  :class:`ContingencyStrategy`
uses them at run time.  When a step fails, the observer blacklists its
action and asks the planner again; if a contingency was computed for exactly
that situation, it is returned after one plan simulation instead of a
search.

**When a stored plan is the answer.**  An entry is keyed on everything a
deterministic strategy's answer depends on:

* the planning state, exactly (the state the nominal plan expected before
  the step; sensors, partial effects or ``effect_mode="observed"`` that left
  the run elsewhere give another state, and a miss);
* the goal (its conditions and policy);
* the catalog, by identity, so actions rebuilt elsewhere are never confused
  with these;
* the blacklist, exactly: the failed action, the single-use actions already
  spent and whatever was blacklisted before, which is what the observer
  hands the planner.

On a hit the plan is checked once more against the current catalog: every
precondition must hold in turn, the goal at the end, and the costs, which
callable costs compute from the state (``cost_keys``), must add up to the
stored total.  Anything else falls back to the inner strategy.  So a cached
answer is the one a fresh search would give, for any inner strategy whose
plan depends only on its arguments (A*, the CSP pipeline; not MCTS, and not
:class:`~langgoap.planner.repair.RepairStrategy`, which reads the prior plan).

**What is cached.**  With ``precompute=True`` (the default) a fresh plan's
contingencies are computed right after it, one inner search per step, so the
first plan for a start state costs that much more and every failure on that
plan afterwards costs a lookup.  Every answer the inner strategy gives on a
miss is kept too, so a situation seen once is a lookup the next time.
Entries live on the strategy object (shared by the graphs that use it, up to
``max_entries``, least recently used dropped first), not in the checkpoint:
a run resumed in another process searches again.

Catalogs with dynamic effects, or callable costs without ``cost_keys``, read
the full world state, which the key does not hold: they are planned by the
inner strategy every time.  So are goals with objectives, constraints, soft
goals or metrics.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Hashable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from langgoap._sansio import Steps
from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.planner.steps import SteppedStrategy, strategy_steps
from langgoap.planner.types import Plan
from langgoap.predicates import canonical_condition
from langgoap.state import PlanningState

if TYPE_CHECKING:
    from langgoap.planner.strategy import PlanningStrategy

__all__ = ["ContingencyStrategy"]

#: How far a re-costed plan may drift from its stored total (float noise).
_COST_TOLERANCE = 1e-9

#: (catalog ids, goal key, planning state, blacklist).
_Key = tuple[tuple[int, ...], Hashable, PlanningState, frozenset[str]]


@dataclass(frozen=True)
class _Entry:
    """A stored answer: the plan's action names and cost, or no plan."""

    names: tuple[str, ...] | None
    total_cost: float
    plan: Plan | None


class ContingencyStrategy(SteppedStrategy):
    """Answer replans from stored contingencies; search only on a miss.

    Args:
        inner: The strategy that plans on a miss (default
            :class:`~langgoap.planner.strategy.AStarStrategy`).  It must be
            deterministic in its arguments.
        precompute: Compute a fresh plan's contingencies right after it.
        max_entries: Keep at most this many answers.

    Attributes:
        hits: Planning calls answered from the store.
        misses: Planning calls the inner strategy answered.
    """

    def __init__(
        self,
        inner: PlanningStrategy | None = None,
        *,
        precompute: bool = True,
        max_entries: int = 10_000,
    ) -> None:
        if inner is None:
            from langgoap.planner.strategy import AStarStrategy

            inner = AStarStrategy()
        from langgoap.planner.repair import RepairStrategy

        if isinstance(inner, RepairStrategy):
            raise TypeError(
                "ContingencyStrategy needs an inner strategy whose plan depends "
                "only on its arguments; RepairStrategy reads the prior plan"
            )
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._inner: PlanningStrategy = inner
        self.precompute = precompute
        self.max_entries = max_entries
        # Shared, like the entries, with the tracer-bound copies the
        # planner node plans through.
        self._counts = {"hits": 0, "misses": 0}
        self._entries: OrderedDict[_Key, _Entry] = OrderedDict()
        # The catalogs the entries' keys name, with how many entries name
        # each: held while named, so an id in a key is never reused by
        # another object, and dropped with the last entry naming it.
        self._catalogs: dict[tuple[int, ...], tuple[tuple[ActionSpec, ...], int]] = {}
        self._lock = threading.Lock()

    def _with_tracer(self, tracer: Any, record_expansions: bool) -> ContingencyStrategy:
        from langgoap.planner.strategy import rebind_inner_tracer

        # A shallow copy: the clone shares the stored answers and the lock.
        clone: ContingencyStrategy = rebind_inner_tracer(
            self, tracer, record_expansions
        )
        return clone

    @property
    def hits(self) -> int:
        return self._counts["hits"]

    @property
    def misses(self) -> int:
        return self._counts["misses"]

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        """Forget every stored answer."""
        with self._lock:
            self._entries.clear()
            self._catalogs.clear()

    def plan_steps(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Steps[Plan | None]:
        """A stored plan for this exact situation, else the inner strategy's."""
        blacklist = frozenset(blacklisted_actions or ())
        if not _cacheable(goal, actions):
            planned: Plan | None = yield from self._search(
                start, goal, actions, blacklist, prior_plan, current_step
            )
            return planned
        catalog = self._catalog(actions)
        goal_key = _goal_key(goal)
        key = (catalog, goal_key, start, blacklist)
        found = self._lookup(key, start, goal, actions)
        if found is not None:
            stored, plan = found
            with self._lock:
                self._counts["hits"] += 1
            return plan if stored.names is not None else None

        with self._lock:
            self._counts["misses"] += 1
        result = yield from self._search(
            start, goal, actions, blacklist, prior_plan, current_step
        )
        self._store(key, result, actions)
        if self.precompute and result is not None and prior_plan is None:
            yield from self._precompute(
                catalog, goal_key, start, goal, actions, blacklist, result
            )
        return result

    def _search(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        blacklist: frozenset[str],
        prior_plan: Plan | None,
        current_step: int,
    ) -> Steps[Plan | None]:
        extras: dict[str, Any] = {}
        if prior_plan is not None:
            extras = {"prior_plan": prior_plan, "current_step": current_step}
        result: Plan | None = yield from strategy_steps(
            self._inner,
            start,
            goal,
            actions,
            blacklisted_actions=sorted(blacklist),
            **extras,
        )
        return result

    def _precompute(
        self,
        catalog: tuple[int, ...],
        goal_key: Hashable,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        blacklist: frozenset[str],
        nominal: Plan,
    ) -> Steps[None]:
        """Each step's contingency: the plan if that step fails there.

        The observer blacklists the failed action and keeps the single-use
        actions that already ran blacklisted, so that is the blacklist each
        contingency is planned (and keyed) with.
        """
        spent: set[str] = set()
        state = start
        for step, action in enumerate(nominal.actions):
            excluded = frozenset(blacklist | {action.name} | spent)
            key = (catalog, goal_key, state, excluded)
            with self._lock:
                known = key in self._entries
            if not known:
                result = yield from self._search(
                    state, goal, actions, excluded, None, 0
                )
                self._store(key, result, actions)
            if not action.can_rerun:
                spent.add(action.name)
            if step < len(nominal.expected_states):
                state = nominal.expected_states[step]

    @staticmethod
    def _catalog(actions: Sequence[ActionSpec]) -> tuple[int, ...]:
        """The catalog's identity (see :meth:`_store` for why ids are safe)."""
        return tuple(id(a) for a in actions)

    def _store(
        self, key: _Key, plan: Plan | None, actions: Sequence[ActionSpec]
    ) -> None:
        entry = _Entry(
            names=None if plan is None else tuple(plan.action_names),
            total_cost=0.0 if plan is None else float(plan.total_cost),
            plan=plan,
        )
        with self._lock:
            if key not in self._entries:
                held, count = self._catalogs.get(key[0], (tuple(actions), 0))
                self._catalogs[key[0]] = (held, count + 1)
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                evicted, _ = self._entries.popitem(last=False)
                self._release(evicted)

    def _release(self, key: _Key) -> None:
        """Forget that *key* names its catalog (the lock is held)."""
        held, count = self._catalogs[key[0]]
        if count > 1:
            self._catalogs[key[0]] = (held, count - 1)
        else:
            del self._catalogs[key[0]]

    def _lookup(
        self,
        key: _Key,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
    ) -> tuple[_Entry, Plan | None] | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                self._entries.move_to_end(key)
        if entry is None:
            return None
        if entry.names is None:
            return entry, None
        began = time.perf_counter()
        plan = _replay(entry, start, goal, actions)
        if plan is None:  # the catalog no longer agrees: plan afresh
            with self._lock:
                if self._entries.pop(key, None) is not None:
                    self._release(key)
            return None
        metadata = replace(
            plan.metadata,
            nodes_explored=0,
            planning_time_ms=(time.perf_counter() - began) * 1000.0,
        )
        return entry, replace(plan, metadata=metadata)


def _replay(
    entry: _Entry, start: PlanningState, goal: GoalSpec, actions: list[ActionSpec]
) -> Plan | None:
    """The stored plan, checked step by step against *actions*; ``None`` if stale."""
    assert entry.names is not None and entry.plan is not None
    by_name = {a.name: a for a in actions}
    state = start
    chosen: list[ActionSpec] = []
    expected: list[PlanningState] = []
    total = 0.0
    for name in entry.names:
        action = by_name.get(name)
        if action is None or not state.satisfies(action.preconditions):
            return None
        context = state.as_context()
        total += action.get_cost(context)
        state = state.apply(action.get_effects(context))
        chosen.append(action)
        expected.append(state)
    if not state.satisfies(goal.conditions):
        return None
    if not math.isclose(
        total, entry.total_cost, rel_tol=_COST_TOLERANCE, abs_tol=_COST_TOLERANCE
    ):
        return None
    return replace(entry.plan, actions=tuple(chosen), expected_states=tuple(expected))


def _cacheable(goal: GoalSpec, actions: Sequence[ActionSpec]) -> bool:
    """Whether the key holds everything the inner strategy's answer reads."""
    # ``value`` only ranks a MultiGoal's sub-goals, in the planner node.
    if goal.objectives or goal.constraints or goal.soft_goals or goal.metrics:
        return False
    for action in actions:
        if action.has_dynamic_effects:
            return False
        if callable(action.cost) and action.cost_keys is None:
            return False
    return True


def _goal_key(goal: GoalSpec) -> Hashable:
    conditions = sorted(
        (str(k), canonical_condition(v)) for k, v in goal.conditions.items()
    )
    return (
        json.dumps(conditions, default=str, sort_keys=True),
        repr(goal.policy),
        goal.closed_world,
    )
