"""Delete-relaxation heuristics for the A* planner (#156).

The planner's default estimate counts unsatisfied goal conditions, which is
blind to precondition chains.  The heuristics here reason over the
*delete relaxation* of the task: a fact, once reached, stays reached, so a
key may hold several values at once.  Facts are ``(key, value)`` pairs, the
same equality conditions the planner already uses.

* :meth:`RelaxedTask.hmax` -- the cost of the most expensive goal fact
  (Bonet & Geffner, 2001).  Admissible.
* :meth:`RelaxedTask.lmcut` -- the landmark-cut heuristic (Helmert &
  Domshlak, 2009): repeatedly finds a set of actions one of which every
  relaxed plan must use, adds its cheapest cost and discounts it.
  Admissible, dominates ``hmax``, and exact on independent chains.
* :meth:`RelaxedTask.ff` -- the cost of a relaxed plan extracted from the
  ``h_add`` best supporters (Hoffmann & Nebel, 2001).  Not admissible, but
  a strong guide when optimality is not required.

Each returns ``math.inf`` when the goal is unreachable even under the
relaxation, which is then a proof that it is unreachable at all: the
search prunes the state.

:class:`DomainHeuristic` is the extension point for a heuristic written
for one domain (#164), by hand or drafted by an LLM and checked with
:func:`langgoap.planner.heuristic_eval.evaluate_heuristic`.

Only actions with static effects can be relaxed this way.  Costs are lower
bounds: a static cost as declared, a dynamic cost that is constant for the
search at its value from the start, anything else ``0``; so the admissible
heuristics stay admissible.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Union, cast

from langgoap.actions import ActionSpec
from langgoap.state import PlanningState

#: Names accepted by ``plan(heuristic=...)`` and ``AStarStrategy``.
HeuristicName = Literal["count", "hmax", "lmcut", "ff"]
HEURISTICS: tuple[str, ...] = ("count", "hmax", "lmcut", "ff")
#: The heuristics that never overestimate, so A* stays optimal.
ADMISSIBLE: frozenset[str] = frozenset({"count", "hmax", "lmcut"})

_EPS = 1e-9
_INF = math.inf


#: A domain heuristic's signature: the world state (planning keys over the
#: start's other keys) and the goal conditions, to an estimate of the
#: remaining cost.
DomainHeuristicFn = Callable[[dict[str, Any], Mapping[str, Any]], float]


@dataclass(frozen=True)
class DomainHeuristic:
    """A heuristic written for one domain, for ``plan(heuristic=...)``.

    Args:
        fn: ``(world_state, goal_conditions) -> float``, the estimated cost
            still to pay.  ``math.inf`` declares a dead end and prunes the
            state, so return it only when the goal truly cannot be reached.
            Negative or ``nan`` estimates raise ``ValueError``.
        admissible: ``True`` claims ``fn`` never overestimates.  A* then
            combines it with the default count by ``max`` and the plan stays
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


#: What ``plan(heuristic=...)`` accepts.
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
        if heuristic not in HEURISTICS:
            raise ValueError(
                f"heuristic must be one of {HEURISTICS}, got {heuristic!r}"
            )
        return heuristic
    if callable(heuristic):
        return heuristic
    raise ValueError(
        f"heuristic must be one of {HEURISTICS}, a DomainHeuristic or a "
        f"callable (world_state, goal_conditions) -> float, got {heuristic!r}"
    )


class RelaxedTask:
    """The delete relaxation of one search: actions, goal, cost lower bounds.

    Built once per search; each heuristic call takes the state's facts.
    Facts that no action reads or writes and the goal does not mention are
    ignored.  An action with no precondition is attached to an artificial
    "always true" fact so every action has at least one.
    """

    def __init__(
        self,
        goal_conditions: Mapping[str, Any],
        actions: Iterable[ActionSpec],
        costs: Iterable[float],
    ) -> None:
        index: dict[tuple[str, Any], int] = {}

        def fact(kv: tuple[str, Any]) -> int:
            found = index.get(kv)
            if found is None:
                found = index[kv] = len(index) + 1  # 0 is the "true" fact
            return found

        self._pre: list[tuple[int, ...]] = []
        self._eff: list[tuple[int, ...]] = []
        self._cost: list[float] = []
        for action, cost in zip(actions, costs):
            # Callers pass static-effect actions only (see the module doc).
            effects = cast(Mapping[str, Any], action.effects)
            pre = tuple(fact(kv) for kv in action.preconditions.items()) or (0,)
            self._pre.append(pre)
            self._eff.append(tuple(fact(kv) for kv in effects.items()))
            self._cost.append(max(0.0, float(cost)))
        self._goal = tuple(fact(kv) for kv in goal_conditions.items())
        self._index = index
        self._n_facts = len(index) + 1
        # For each fact, the actions that need it.
        self._needed_by: list[list[int]] = [[] for _ in range(self._n_facts)]
        for a, pre in enumerate(self._pre):
            for p in pre:
                self._needed_by[p].append(a)

    # -- shared ------------------------------------------------------------

    def _facts(self, state: PlanningState) -> list[int]:
        index = self._index
        return [0] + [index[kv] for kv in state.conditions if kv in index]

    def _propagate(
        self,
        initial: list[int],
        costs: list[float],
        combine: Callable[[float, float], float],
    ) -> tuple[list[float], list[float], list[int]]:
        """Generalized Dijkstra over facts.

        ``combine`` folds precondition costs (``max`` for ``h_max``, ``+``
        for ``h_add``); both are monotone in each argument and costs are
        non-negative, so the first time a fact is popped its cost is final.
        Returns per-fact costs, per-action costs (precondition cost plus the
        action's), and each fact's cheapest achiever (``-1`` for none).
        """
        n_actions = len(self._pre)
        fact_cost = [_INF] * self._n_facts
        support = [-1] * self._n_facts
        pre_cost = [0.0] * n_actions
        waiting = [len(p) for p in self._pre]
        act_cost = [_INF] * n_actions
        queue: list[tuple[float, int]] = []
        for f in initial:
            if fact_cost[f] > 0.0:
                fact_cost[f] = 0.0
                queue.append((0.0, f))
        heapq.heapify(queue)
        done = [False] * self._n_facts
        while queue:
            c, f = heapq.heappop(queue)
            if done[f]:
                continue
            done[f] = True
            for a in self._needed_by[f]:
                pre_cost[a] = combine(pre_cost[a], c)
                waiting[a] -= 1
                if waiting[a]:
                    continue
                total = pre_cost[a] + costs[a]
                act_cost[a] = total
                for e in self._eff[a]:
                    if total < fact_cost[e]:
                        fact_cost[e] = total
                        support[e] = a
                        heapq.heappush(queue, (total, e))
        return fact_cost, act_cost, support

    # -- heuristics --------------------------------------------------------

    def hmax(self, state: PlanningState) -> float:
        """The relaxed cost of the most expensive goal fact."""
        fact_cost, _, _ = self._propagate(self._facts(state), self._cost, max)
        return max((fact_cost[g] for g in self._goal), default=0.0)

    def ff(self, state: PlanningState) -> float:
        """The cost of a relaxed plan built from ``h_add`` best supporters."""
        initial = self._facts(state)
        fact_cost, _, support = self._propagate(initial, self._cost, lambda x, y: x + y)
        reached = set(initial)
        chosen: set[int] = set()
        stack = [g for g in self._goal if g not in reached]
        seen = set(stack)
        while stack:
            f = stack.pop()
            if fact_cost[f] == _INF:
                return _INF
            a = support[f]
            if a in chosen:
                continue
            chosen.add(a)
            for p in self._pre[a]:
                if p not in reached and p not in seen:
                    seen.add(p)
                    stack.append(p)
        return sum(self._cost[a] for a in chosen)

    def lmcut(self, state: PlanningState) -> float:
        """The landmark-cut estimate (admissible, dominates ``hmax``)."""
        initial = self._facts(state)
        reached = set(initial)
        if all(g in reached for g in self._goal):
            return 0.0
        costs = list(self._cost)
        n_actions = len(self._pre)
        total = 0.0
        while True:
            fact_cost, act_cost, _ = self._propagate(initial, costs, max)
            goal_cost = max(fact_cost[g] for g in self._goal)
            if goal_cost == _INF:
                return _INF
            if goal_cost <= _EPS:
                return total
            # Precondition choice: the most expensive precondition of each
            # applicable action (ties: the first).
            pcf = [-1] * n_actions
            for a in range(n_actions):
                if act_cost[a] == _INF:
                    continue
                pcf[a] = max(self._pre[a], key=fact_cost.__getitem__)
            goal_pcf = max(self._goal, key=fact_cost.__getitem__)
            # Goal zone: facts from which the goal is reached through
            # zero-cost justification edges.
            in_goal_zone = [False] * self._n_facts
            in_goal_zone[goal_pcf] = True
            achievers: list[list[int]] = [[] for _ in range(self._n_facts)]
            for a in range(n_actions):
                if pcf[a] >= 0:
                    for e in self._eff[a]:
                        achievers[e].append(a)
            stack = [goal_pcf]
            while stack:
                f = stack.pop()
                for a in achievers[f]:
                    if costs[a] <= _EPS and not in_goal_zone[pcf[a]]:
                        in_goal_zone[pcf[a]] = True
                        stack.append(pcf[a])
            # Before-goal zone: facts reached from the state without
            # entering the goal zone.  Actions crossing into it are the cut.
            in_before = [False] * self._n_facts
            stack = []
            for f in initial:
                if not in_goal_zone[f] and not in_before[f]:
                    in_before[f] = True
                    stack.append(f)
            by_pcf: list[list[int]] = [[] for _ in range(self._n_facts)]
            for a in range(n_actions):
                if pcf[a] >= 0:
                    by_pcf[pcf[a]].append(a)
            cut: set[int] = set()
            while stack:
                f = stack.pop()
                for a in by_pcf[f]:
                    for e in self._eff[a]:
                        if in_goal_zone[e]:
                            cut.add(a)
                        elif not in_before[e]:
                            in_before[e] = True
                            stack.append(e)
            if not cut:  # pragma: no cover - h_max > 0 guarantees a cut
                return total
            m = min(costs[a] for a in cut)
            total += m
            for a in cut:
                costs[a] -= m
