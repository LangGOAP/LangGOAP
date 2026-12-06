"""Delete-relaxation heuristics for the GOAP A* planner (#156).

Provides four classical planning heuristics operating over LangGOAP's
``(key, value)`` state model:

* :func:`h_max` — admissible and consistent delete-relaxation max heuristic
  (Bonet & Geffner 2001).
* :func:`lm_cut` — admissible landmark-cut heuristic (Helmert & Domshlak 2009),
  which dominates ``h_max`` and solves independent precondition chains in linear
  expansions while preserving optimal A* guarantees.
* :func:`h_add` — inadmissible additive delete-relaxation heuristic.
* :func:`h_ff` — inadmissible Fast-Forward relaxed-plan heuristic
  (Hoffmann & Nebel 2001), which extracts a relaxed plan to avoid double-counting
  shared subplans; ideal for weighted and anytime search phases.

All four compile the action catalog once into an integer-indexed
:class:`RelaxedTask` per planning call so per-state evaluations run in
tight loops without dict allocations.

:class:`DomainHeuristic` is the extension point for a heuristic written for
one domain (#164), by hand or drafted by an LLM and checked with
:func:`langgoap.planner.heuristic_eval.evaluate_heuristic`.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Union, cast

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.planner.costs import CostMemo
from langgoap.predicates import (
    Predicate,
    condition_met,
    effect_may_satisfy,
    is_satisfiable_when_present,
    strict_equal,
)
from langgoap.state import PlanningState

HeuristicName = Literal["auto", "goal_count", "h_max", "h_add", "h_ff", "lm_cut"]

VALID_HEURISTICS: frozenset[str] = frozenset(
    {"auto", "goal_count", "h_max", "h_add", "h_ff", "lm_cut"}
)

_INF = math.inf
_EPS = 1e-12

#: A domain heuristic's signature: the world state (planning keys over the
#: start's other keys) and the goal conditions, to an estimate of the
#: remaining cost.
DomainHeuristicFn = Callable[[dict[str, Any], Mapping[str, Any]], float]


@dataclass(frozen=True)
class DomainHeuristic:
    """A heuristic written for one domain, for ``plan(heuristic=...)`` (#164).

    Args:
        fn: ``(world_state, goal_conditions) -> float``, the estimated cost
            still to pay.  ``math.inf`` declares a dead end and prunes the
            state, so return it only when the goal truly cannot be reached.
            Negative or ``nan`` estimates raise ``ValueError``.
        admissible: ``True`` claims ``fn`` never overestimates.  A* then
            combines it with the goal count by ``max`` and the plan stays
            optimal *if the claim holds*; check it with
            :func:`~langgoap.planner.heuristic_eval.evaluate_heuristic`.
            ``False`` (the default, and what a bare callable means) makes no
            claim: the search is guided by ``fn`` alone and the plan may
            cost more than optimal.
        name: Shown in errors and reports.
    """

    fn: DomainHeuristicFn
    admissible: bool = False
    name: str = "domain"

    def __post_init__(self) -> None:
        if not callable(self.fn):
            raise TypeError(f"DomainHeuristic.fn must be callable, got {self.fn!r}")

    def __call__(self, state: dict[str, Any], goal: Mapping[str, Any]) -> float:
        return self.fn(state, goal)

    def estimate(self, state: dict[str, Any], goal: Mapping[str, Any]) -> float:
        """``fn``'s value as a float, refusing ``nan`` and negative estimates."""
        value = float(self.fn(state, goal))
        if math.isnan(value):
            raise ValueError(f"heuristic {self.name!r} returned nan")
        if value < 0.0:
            raise ValueError(
                f"heuristic {self.name!r} returned a negative estimate ({value})"
            )
        return value


#: What ``plan(heuristic=...)`` accepts: a name, a :class:`DomainHeuristic`
#: or a bare ``(world_state, goal_conditions) -> float`` callable.
HeuristicSpec = Union[HeuristicName, DomainHeuristic, DomainHeuristicFn]


def as_domain_heuristic(heuristic: HeuristicSpec) -> DomainHeuristic | None:
    """The :class:`DomainHeuristic` for a callable, ``None`` for a name."""
    if isinstance(heuristic, DomainHeuristic):
        return heuristic
    if isinstance(heuristic, str):
        return None
    return DomainHeuristic(heuristic, name=getattr(heuristic, "__name__", "domain"))


def validate_heuristic(heuristic: HeuristicSpec) -> HeuristicSpec:
    """Return ``heuristic`` when ``plan`` accepts it, else raise ``ValueError``."""
    if isinstance(heuristic, str):
        if heuristic not in VALID_HEURISTICS:
            raise ValueError(
                f"Unknown heuristic {heuristic!r}; expected one of "
                f"{sorted(VALID_HEURISTICS)}"
            )
        return heuristic
    if callable(heuristic):
        return heuristic
    raise ValueError(
        f"heuristic must be one of {sorted(VALID_HEURISTICS)}, a DomainHeuristic "
        f"or a callable (world_state, goal_conditions) -> float, got {heuristic!r}"
    )


@dataclass(frozen=True, slots=True)
class _RelaxedOp:
    """Integer-indexed delete-relaxed operator."""

    pre: tuple[int, ...]
    eff: tuple[int, ...]
    cost: float


def _resolve_op_cost(
    action: ActionSpec,
    *,
    written_keys: frozenset[str],
    start: PlanningState | None,
    start_dict: dict[str, Any] | None,
    memo: CostMemo | None,
    admissible: bool,
) -> tuple[float, bool]:
    """Return ``(non_negative_cost, saw_negative)`` for *action* in relaxation."""
    raw: Any = action.cost
    if callable(raw):
        if (
            start is not None
            and memo is not None
            and action.cost_keys is not None
            and not (action.cost_keys & written_keys)
        ):
            val = float(memo.cost(action, start, start_dict))
            if val < 0.0:
                return 0.0, True
            return val, False
        # State-dependent or undeclared callable cost: 0.0 is the only sound
        # lower bound for admissible search; 1.0 gives step-count guidance for
        # inadmissible search without calling the cost function mid-relaxation.
        return (0.0 if admissible else 1.0), False
    val = float(raw)
    if val < 0.0:
        return 0.0, True
    return val, False


def _collect_facts(
    goal_conditions: Mapping[str, Any], actions: list[ActionSpec]
) -> tuple[dict[tuple[str, Any], int], dict[str, list[int]]] | None:
    """Index every relevant ``(key, value)`` atom appearing in the task.

    ``None`` when two of the values are equal under ``==`` but not strictly
    (``1`` and ``True`` for one key): one dict entry cannot hold both, so
    the caller compiles condition facts instead.
    """
    fact_to_id: dict[tuple[str, Any], int] = {}
    fact_value: dict[tuple[str, Any], Any] = {}
    key_to_facts: dict[str, list[int]] = {}
    collision = False

    def _intern(kv: tuple[str, Any]) -> None:
        nonlocal collision
        if kv not in fact_to_id:
            fid = len(fact_to_id)
            fact_to_id[kv] = fid
            fact_value[kv] = kv[1]
            key_to_facts.setdefault(kv[0], []).append(fid)
        elif not strict_equal(fact_value[kv], kv[1]):
            collision = True

    for kv in goal_conditions.items():
        _intern(kv)
    for action in actions:
        for kv in action.preconditions.items():
            _intern(kv)
        if not action.has_dynamic_effects:
            for kv in cast(Mapping[str, Any], action.effects).items():
                _intern(kv)
    return None if collision else (fact_to_id, key_to_facts)


def _state_fact_ids(
    state: PlanningState,
    fact_to_id: Mapping[tuple[str, Any], int],
    fact_values: tuple[Any, ...],
) -> set[int]:
    """Fact IDs that hold in *state*, compared strictly (``1`` is not ``True``)."""
    out: set[int] = set()
    for kv in state.conditions:
        fid = fact_to_id.get(kv)
        if fid is not None:
            fact = fact_values[fid]
            if fact is kv[1] or strict_equal(fact, kv[1]):
                out.add(fid)
    return out


def _has_predicate_conditions(
    goal_conditions: Mapping[str, Any], actions: list[ActionSpec]
) -> bool:
    # Numeric effects take the condition-fact path too: an Inc achieves a
    # threshold, not a (key, value) atom.
    return any(isinstance(v, Predicate) for v in goal_conditions.values()) or any(
        a._has_predicates or a._has_numeric_effects for a in actions
    )


def _collect_predicate_facts(
    goal_conditions: Mapping[str, Any], actions: list[ActionSpec]
) -> tuple[
    dict[tuple[str, bool, Any], int],
    tuple[tuple[str, Any, int], ...],
    dict[str, list[tuple[Any, int]]],
]:
    """Index every condition atom ``(key, condition)`` for predicate-aware relaxation."""
    cond_to_id: dict[tuple[str, bool, Any], int] = {}
    cond_facts: list[tuple[str, Any, int]] = []
    key_to_conds: dict[str, list[tuple[Any, int]]] = {}

    def _intern(key: str, cond: Any) -> None:
        ckey = (key, isinstance(cond, Predicate), cond)
        if ckey not in cond_to_id:
            fid = len(cond_to_id)
            cond_to_id[ckey] = fid
            cond_facts.append((key, cond, fid))
            key_to_conds.setdefault(key, []).append((cond, fid))

    for k, v in goal_conditions.items():
        _intern(k, v)
    for action in actions:
        for k, v in action.preconditions.items():
            _intern(k, v)
    return cond_to_id, tuple(cond_facts), key_to_conds


class RelaxedTask:
    """Compiled delete-relaxed planning task for fast repeated heuristic calls."""

    __slots__ = (
        "_fact_to_id",
        "_fact_values",
        "_cond_facts",
        "_num_facts",
        "_goal_ids",
        "_ops",
        "_pre_of",
        "_zero_pre_ops",
        "_degenerate",
    )

    def __init__(
        self,
        fact_to_id: dict[tuple[str, Any], int],
        goal_ids: tuple[int, ...],
        ops: tuple[_RelaxedOp, ...],
        pre_of: tuple[tuple[int, ...], ...],
        zero_pre_ops: tuple[int, ...],
        *,
        degenerate: bool = False,
        cond_facts: tuple[tuple[str, Any, int], ...] | None = None,
    ) -> None:
        self._fact_to_id = fact_to_id
        values: list[Any] = [None] * len(fact_to_id)
        for (_, value), fid in fact_to_id.items():
            values[fid] = value
        self._fact_values = tuple(values)
        self._cond_facts = cond_facts
        self._num_facts = len(cond_facts) if cond_facts is not None else len(fact_to_id)
        self._goal_ids = goal_ids
        self._ops = ops
        self._pre_of = pre_of
        self._zero_pre_ops = zero_pre_ops
        self._degenerate = degenerate

    def _state_facts(self, state: PlanningState) -> set[int]:
        if self._cond_facts is None:
            return _state_fact_ids(state, self._fact_to_id, self._fact_values)
        sd = state.as_context()
        return {
            fid for key, cond, fid in self._cond_facts if condition_met(sd, key, cond)
        }

    @classmethod
    def compile(
        cls,
        goal_conditions: Mapping[str, Any],
        actions: list[ActionSpec],
        *,
        start: PlanningState | None = None,
        memo: CostMemo | None = None,
        admissible: bool = True,
    ) -> RelaxedTask:
        """Compile *goal_conditions* and *actions* into a :class:`RelaxedTask`."""
        use_predicates = _has_predicate_conditions(goal_conditions, actions)
        plain = None if use_predicates else _collect_facts(goal_conditions, actions)
        use_predicates = plain is None
        cond_facts: tuple[tuple[str, Any, int], ...] | None
        if plain is None:
            cond_to_id, cond_facts, key_to_conds = _collect_predicate_facts(
                goal_conditions, actions
            )
            fact_to_id: dict[tuple[str, Any], int] = {}
            key_to_facts: dict[str, list[int]] = {}
            goal_ids = tuple(
                cond_to_id[(k, isinstance(v, Predicate), v)]
                for k, v in goal_conditions.items()
            )
            num_facts = len(cond_facts)
        else:
            fact_to_id, key_to_facts = plain
            cond_to_id = {}
            cond_facts = None
            key_to_conds = {}
            goal_ids = tuple(fact_to_id[kv] for kv in goal_conditions.items())
            num_facts = len(fact_to_id)

        has_callable_cost = any(callable(a.cost) for a in actions)
        written_keys: frozenset[str] = (
            frozenset().union(*(a.effect_key_set() for a in actions))
            if has_callable_cost
            else frozenset()
        )
        start_dict = (
            start.as_context() if (has_callable_cost and start is not None) else None
        )

        ops: list[_RelaxedOp] = []
        degenerate = False
        for action in actions:
            cost, saw_negative = _resolve_op_cost(
                action,
                written_keys=written_keys,
                start=start,
                start_dict=start_dict,
                memo=memo,
                admissible=admissible,
            )
            if saw_negative and admissible:
                degenerate = True
            if use_predicates:
                pre = tuple(
                    cond_to_id[(k, isinstance(v, Predicate), v)]
                    for k, v in action.preconditions.items()
                )
                if action.has_dynamic_effects:
                    if not action.effect_keys:
                        if admissible:
                            degenerate = True
                        eff: tuple[int, ...] = ()
                    else:
                        dyn_fids: list[int] = []
                        for key in action.effect_keys:
                            for cond, fid in key_to_conds.get(key, ()):
                                if is_satisfiable_when_present(cond):
                                    dyn_fids.append(fid)
                        eff = tuple(dyn_fids)
                else:
                    static_eff = cast(Mapping[str, Any], action.effects)
                    pre_set = set(pre)
                    matched: list[int] = []
                    for key, eff_val in static_eff.items():
                        for cond, fid in key_to_conds.get(key, ()):
                            # An Inc / Dec achieves what some number meets, in
                            # one relaxed step: a lower bound on the steps the
                            # gap needs, so admissibility holds.
                            if fid not in pre_set and effect_may_satisfy(cond, eff_val):
                                matched.append(fid)
                    eff = tuple(matched)
            else:
                pre = tuple(fact_to_id[kv] for kv in action.preconditions.items())
                if action.has_dynamic_effects:
                    if not action.effect_keys:
                        if admissible:
                            degenerate = True
                        eff = ()
                    else:
                        dyn_fids = []
                        for key in action.effect_keys:
                            dyn_fids.extend(key_to_facts.get(key, ()))
                        eff = tuple(dyn_fids)
                else:
                    static_eff = cast(Mapping[str, Any], action.effects)
                    eff = tuple(
                        fact_to_id[kv] for kv in static_eff.items() if kv in fact_to_id
                    )
            if eff:
                ops.append(_RelaxedOp(pre=pre, eff=eff, cost=cost))

        pre_lists: list[list[int]] = [[] for _ in range(num_facts)]
        zero_pre: list[int] = []
        for op_idx, op in enumerate(ops):
            if not op.pre:
                zero_pre.append(op_idx)
            else:
                for fid in op.pre:
                    pre_lists[fid].append(op_idx)

        return cls(
            fact_to_id=fact_to_id,
            goal_ids=goal_ids,
            ops=tuple(ops),
            pre_of=tuple(tuple(lst) for lst in pre_lists),
            zero_pre_ops=tuple(zero_pre),
            degenerate=degenerate,
            cond_facts=cond_facts if use_predicates else None,
        )

    def _dijkstra_h_max(
        self,
        state_facts: set[int],
        op_costs: list[float],
    ) -> list[float]:
        """Compute per-fact ``h_max`` values using Dijkstra propagation."""
        num_facts = self._num_facts
        fact_cost = [_INF] * num_facts
        heap: list[tuple[float, int]] = []
        for fid in state_facts:
            fact_cost[fid] = 0.0
            heapq.heappush(heap, (0.0, fid))

        ops = self._ops
        unsat = [len(op.pre) for op in ops]

        for op_idx in self._zero_pre_ops:
            c = op_costs[op_idx]
            for eff_fid in ops[op_idx].eff:
                if c < fact_cost[eff_fid]:
                    fact_cost[eff_fid] = c
                    heapq.heappush(heap, (c, eff_fid))

        pre_of = self._pre_of
        while heap:
            d, fid = heapq.heappop(heap)
            if d > fact_cost[fid]:
                continue
            for op_idx in pre_of[fid]:
                rem = unsat[op_idx] - 1
                unsat[op_idx] = rem
                if rem == 0:
                    new_c = d + op_costs[op_idx]
                    for eff_fid in ops[op_idx].eff:
                        if new_c < fact_cost[eff_fid]:
                            fact_cost[eff_fid] = new_c
                            heapq.heappush(heap, (new_c, eff_fid))
        return fact_cost

    def _dijkstra_h_add(
        self,
        state_facts: set[int],
        *,
        record_supporters: bool = False,
    ) -> tuple[list[float], list[int]]:
        """Compute per-fact ``h_add`` values and optional best supporters."""
        num_facts = self._num_facts
        fact_cost = [_INF] * num_facts
        supporter = [-1] * num_facts if record_supporters else []
        heap: list[tuple[float, int]] = []
        for fid in state_facts:
            fact_cost[fid] = 0.0
            heapq.heappush(heap, (0.0, fid))

        ops = self._ops
        unsat = [len(op.pre) for op in ops]
        pre_sum = [0.0] * len(ops)

        for op_idx in self._zero_pre_ops:
            c = ops[op_idx].cost
            for eff_fid in ops[op_idx].eff:
                if c < fact_cost[eff_fid]:
                    fact_cost[eff_fid] = c
                    if record_supporters:
                        supporter[eff_fid] = op_idx
                    heapq.heappush(heap, (c, eff_fid))

        pre_of = self._pre_of
        while heap:
            d, fid = heapq.heappop(heap)
            if d > fact_cost[fid]:
                continue
            for op_idx in pre_of[fid]:
                pre_sum[op_idx] += d
                rem = unsat[op_idx] - 1
                unsat[op_idx] = rem
                if rem == 0:
                    new_c = pre_sum[op_idx] + ops[op_idx].cost
                    for eff_fid in ops[op_idx].eff:
                        if new_c < fact_cost[eff_fid]:
                            fact_cost[eff_fid] = new_c
                            if record_supporters:
                                supporter[eff_fid] = op_idx
                            heapq.heappush(heap, (new_c, eff_fid))
        return fact_cost, supporter

    def h_max(self, state: PlanningState) -> float:
        """Admissible, consistent delete-relaxation max heuristic."""
        if self._degenerate or not self._goal_ids:
            return 0.0
        state_facts = self._state_facts(state)
        if all(g in state_facts for g in self._goal_ids):
            return 0.0
        op_costs = [op.cost for op in self._ops]
        fact_cost = self._dijkstra_h_max(state_facts, op_costs)
        return max(fact_cost[g] for g in self._goal_ids)

    def h_add(self, state: PlanningState) -> float:
        """Inadmissible additive delete-relaxation heuristic."""
        if not self._goal_ids:
            return 0.0
        state_facts = self._state_facts(state)
        if all(g in state_facts for g in self._goal_ids):
            return 0.0
        fact_cost, _ = self._dijkstra_h_add(state_facts, record_supporters=False)
        total = 0.0
        for g in self._goal_ids:
            c = fact_cost[g]
            if math.isinf(c):
                return _INF
            total += c
        return total

    def h_ff(self, state: PlanningState) -> float:
        """Fast-Forward relaxed-plan heuristic (Hoffmann & Nebel 2001)."""
        if not self._goal_ids:
            return 0.0
        state_facts = self._state_facts(state)
        if all(g in state_facts for g in self._goal_ids):
            return 0.0
        fact_cost, supporter = self._dijkstra_h_add(state_facts, record_supporters=True)
        for g in self._goal_ids:
            if math.isinf(fact_cost[g]):
                return _INF

        marked: set[int] = set(state_facts)
        used_ops: set[int] = set()
        stack: list[int] = [g for g in self._goal_ids if g not in marked]
        ops = self._ops
        total = 0.0
        while stack:
            fid = stack.pop()
            if fid in marked:
                continue
            marked.add(fid)
            op_idx = supporter[fid]
            if op_idx < 0 or op_idx in used_ops:
                continue
            used_ops.add(op_idx)
            op = ops[op_idx]
            total += op.cost
            # Only mark effects that are not strictly earlier than ``fid`` in
            # the relaxed graph: a later action that also satisfies a weaker
            # earlier predicate (e.g. setting 40 satisfies Ge(10)) cannot
            # justify an earlier action's preconditions.
            fid_cost = fact_cost[fid]
            for eff_fid in op.eff:
                if fact_cost[eff_fid] >= fid_cost - _EPS:
                    marked.add(eff_fid)
            for pre_fid in op.pre:
                if pre_fid not in marked:
                    stack.append(pre_fid)
        return total

    def _lm_cut_iteration(
        self,
        state_facts: set[int],
        op_costs: list[float],
        fact_cost: list[float],
    ) -> tuple[set[int], float]:
        """Run one LM-cut justification-graph pass; return ``(cut_ops, min_cost)``."""
        num_facts = self._num_facts
        start_node = num_facts
        goal_node = num_facts + 1
        ops = self._ops

        # Precondition choice function (pcf): for every reachable operator pick
        # the precondition maximising h_max; zero-pre ops attach to start_node.
        fwd: list[list[tuple[int, int]]] = [[] for _ in range(num_facts + 2)]
        zero_rev: list[list[int]] = [[] for _ in range(num_facts + 2)]

        for op_idx, op in enumerate(ops):
            if not op.pre:
                sup = start_node
            else:
                sup = op.pre[0]
                best_d = fact_cost[sup]
                if math.isinf(best_d):
                    continue
                reachable = True
                for fid in op.pre[1:]:
                    d = fact_cost[fid]
                    if math.isinf(d):
                        reachable = False
                        break
                    if d > best_d:
                        best_d = d
                        sup = fid
                if not reachable:
                    continue
            is_zero = op_costs[op_idx] <= _EPS
            for eff_fid in op.eff:
                fwd[sup].append((eff_fid, op_idx))
                if is_zero:
                    zero_rev[eff_fid].append(sup)

        # Virtual zero-cost GOAL_OP: max-cost goal fact -> goal_node.
        goal_sup = max(self._goal_ids, key=lambda g: fact_cost[g])
        zero_rev[goal_node].append(goal_sup)

        # Backward search from goal_node over zero-cost justification edges -> N_goal.
        goal_zone: set[int] = {goal_node}
        bstack = [goal_node]
        while bstack:
            node = bstack.pop()
            for pred in zero_rev[node]:
                if pred not in goal_zone:
                    goal_zone.add(pred)
                    bstack.append(pred)

        # Forward search from state_facts U {start_node} avoiding goal_zone -> cut L.
        before_zone: set[int] = set(state_facts)
        before_zone.add(start_node)
        fstack = list(before_zone)
        cut: set[int] = set()
        while fstack:
            node = fstack.pop()
            for nxt, op_idx in fwd[node]:
                if nxt in goal_zone:
                    cut.add(op_idx)
                elif nxt not in before_zone:
                    before_zone.add(nxt)
                    fstack.append(nxt)

        if not cut:
            return cut, 0.0
        min_cut = min(op_costs[op_idx] for op_idx in cut)
        return cut, min_cut

    def lm_cut(self, state: PlanningState) -> float:
        """Admissible landmark-cut heuristic (Helmert & Domshlak 2009)."""
        if self._degenerate or not self._goal_ids:
            return 0.0
        state_facts = self._state_facts(state)
        if all(g in state_facts for g in self._goal_ids):
            return 0.0

        op_costs = [op.cost for op in self._ops]
        total = 0.0
        max_iters = len(op_costs) + 1
        for _ in range(max_iters):
            fact_cost = self._dijkstra_h_max(state_facts, op_costs)
            goal_h = max(fact_cost[g] for g in self._goal_ids)
            if math.isinf(goal_h):
                return _INF
            if goal_h <= _EPS:
                break
            cut, min_cut = self._lm_cut_iteration(state_facts, op_costs, fact_cost)
            if min_cut <= _EPS:
                break
            total += min_cut
            for op_idx in cut:
                rem = op_costs[op_idx] - min_cut
                op_costs[op_idx] = 0.0 if rem <= _EPS else rem
        return total


def _coerce_start_and_goal(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec | Mapping[str, Any],
) -> tuple[PlanningState, Mapping[str, Any]]:
    st = PlanningState.from_dict(start) if isinstance(start, dict) else start
    conds = goal.conditions if isinstance(goal, GoalSpec) else goal
    return st, conds


def h_max(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec | Mapping[str, Any],
    actions: list[ActionSpec],
) -> float:
    """Evaluate the admissible ``h_max`` heuristic at *start*."""
    st, conds = _coerce_start_and_goal(start, goal)
    return RelaxedTask.compile(conds, actions, start=st, admissible=True).h_max(st)


def lm_cut(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec | Mapping[str, Any],
    actions: list[ActionSpec],
) -> float:
    """Evaluate the admissible ``LM-cut`` heuristic at *start*."""
    st, conds = _coerce_start_and_goal(start, goal)
    return RelaxedTask.compile(conds, actions, start=st, admissible=True).lm_cut(st)


def h_add(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec | Mapping[str, Any],
    actions: list[ActionSpec],
) -> float:
    """Evaluate the inadmissible additive ``h_add`` heuristic at *start*."""
    st, conds = _coerce_start_and_goal(start, goal)
    return RelaxedTask.compile(conds, actions, start=st, admissible=False).h_add(st)


def h_ff(
    start: PlanningState | dict[str, Any],
    goal: GoalSpec | Mapping[str, Any],
    actions: list[ActionSpec],
) -> float:
    """Evaluate the inadmissible Fast-Forward ``h_FF`` heuristic at *start*."""
    st, conds = _coerce_start_and_goal(start, goal)
    return RelaxedTask.compile(conds, actions, start=st, admissible=False).h_ff(st)


def build_heuristic(
    name: HeuristicName,
    goal_conditions: Mapping[str, Any],
    actions: list[ActionSpec],
    *,
    start: PlanningState,
    memo: CostMemo,
    weight: float = 1.0,
    goal_count_fn: Callable[[], Callable[[PlanningState], float]],
) -> Callable[[PlanningState], float]:
    """Build a per-search heuristic function ``(PlanningState) -> float``.

    ``"auto"`` selects :meth:`RelaxedTask.lm_cut` for optimal search
    (``weight <= 1.0``) and :meth:`RelaxedTask.h_ff` for weighted / anytime
    phases (``weight > 1.0``).
    """
    if name not in VALID_HEURISTICS:
        raise ValueError(
            f"Unknown heuristic {name!r}; expected one of {sorted(VALID_HEURISTICS)}"
        )
    resolved = ("lm_cut" if weight <= 1.0 else "h_ff") if name == "auto" else name
    if resolved == "goal_count":
        return goal_count_fn()

    admissible = resolved in ("h_max", "lm_cut")
    task = RelaxedTask.compile(
        goal_conditions,
        actions,
        start=start,
        memo=memo,
        admissible=admissible,
    )
    if resolved == "h_max":
        return task.h_max
    if resolved == "lm_cut":
        return task.lm_cut
    if resolved == "h_add":
        return task.h_add
    return task.h_ff


__all__ = [
    "DomainHeuristic",
    "DomainHeuristicFn",
    "HeuristicName",
    "HeuristicSpec",
    "RelaxedTask",
    "VALID_HEURISTICS",
    "as_domain_heuristic",
    "build_heuristic",
    "h_add",
    "h_ff",
    "h_max",
    "lm_cut",
    "validate_heuristic",
]
