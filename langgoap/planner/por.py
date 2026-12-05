"""Partial-order reduction via Strong Stubborn Sets for optimal GOAP search (#156).

Independent actions in a catalog create ``n!`` interleavings of identical
states during forward search.  Strong Stubborn Sets (Alkhazraji et al. 2012;
Wehrle & Helmert 2014) prune commuting actions at each expansion while
guaranteeing that at least one cost-optimal plan is preserved.

Two static actions ``a`` and ``b`` *interfere* if any of:

1. They write different values to the same key (effect-effect conflict).
2. One writes a key to a value that differs from the other's precondition
   (disabling conflict).
3. One writes a key declared in the other's ``cost_keys`` (cost interaction).

When a catalog contains dynamic effects or undeclared callable costs,
interference cannot be determined statically and :meth:`StubbornSetPruner.build`
returns ``None`` so search expands all applicable actions unchanged.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from langgoap.actions import ActionSpec
from langgoap.state import PlanningState


def _actions_interfere(a: ActionSpec, b: ActionSpec) -> bool:
    """True when static actions *a* and *b* do not safely commute."""
    eff_a = cast(Mapping[str, Any], a.effects)
    eff_b = cast(Mapping[str, Any], b.effects)

    # 1. Effect-effect conflict on a shared key with differing values.
    for k, va in eff_a.items():
        if k in eff_b and eff_b[k] != va:
            return True

    # 2. Disabling conflict: a's effect contradicts b's precondition or vice versa.
    for k, va in eff_a.items():
        if k in b.preconditions and b.preconditions[k] != va:
            return True
    for k, vb in eff_b.items():
        if k in a.preconditions and a.preconditions[k] != vb:
            return True

    # 3. Cost interaction: one writes a key that affects the other's cost.
    if b.cost_keys and any(k in b.cost_keys for k in eff_a):
        return True
    if a.cost_keys and any(k in a.cost_keys for k in eff_b):
        return True

    return False


class StubbornSetPruner:
    """Precomputed Strong Stubborn Set pruner for one search call."""

    __slots__ = (
        "_goal_items",
        "_actions",
        "_name_to_idx",
        "_achievers",
        "_interferes",
    )

    def __init__(
        self,
        goal_items: tuple[tuple[str, Any], ...],
        actions: tuple[ActionSpec, ...],
        name_to_idx: dict[str, int],
        achievers: dict[tuple[str, Any], tuple[int, ...]],
        interferes: tuple[tuple[int, ...], ...],
    ) -> None:
        self._goal_items = goal_items
        self._actions = actions
        self._name_to_idx = name_to_idx
        self._achievers = achievers
        self._interferes = interferes

    @classmethod
    def build(
        cls,
        goal_conditions: Mapping[str, Any],
        actions: list[ActionSpec],
    ) -> StubbornSetPruner | None:
        """Build a pruner for *actions*, or ``None`` if static analysis is unsound."""
        if len(actions) <= 1 or not goal_conditions:
            return None
        for action in actions:
            if action.has_dynamic_effects:
                return None
            if callable(action.cost) and action.cost_keys is None:
                return None

        act_tuple = tuple(actions)
        name_to_idx = {a.name: idx for idx, a in enumerate(act_tuple)}

        achiever_lists: dict[tuple[str, Any], list[int]] = {}
        for idx, action in enumerate(act_tuple):
            for kv in cast(Mapping[str, Any], action.effects).items():
                achiever_lists.setdefault(kv, []).append(idx)
        achievers = {kv: tuple(lst) for kv, lst in achiever_lists.items()}

        n = len(act_tuple)
        adj: list[list[int]] = [[] for _ in range(n)]
        for i in range(n):
            ai = act_tuple[i]
            for j in range(i + 1, n):
                if _actions_interfere(ai, act_tuple[j]):
                    adj[i].append(j)
                    adj[j].append(i)

        return cls(
            goal_items=tuple(goal_conditions.items()),
            actions=act_tuple,
            name_to_idx=name_to_idx,
            achievers=achievers,
            interferes=tuple(tuple(row) for row in adj),
        )

    def prune(
        self,
        state: PlanningState,
        applicable: list[ActionSpec],
        *,
        used_names: frozenset[str] = frozenset(),
    ) -> list[ActionSpec]:
        """Return the Strong Stubborn Set subset of *applicable* in input order."""
        if len(applicable) <= 1:
            return applicable

        conditions = state.conditions
        unsat_goals = [kv for kv in self._goal_items if kv not in conditions]
        if not unsat_goals:
            return applicable

        achievers = self._achievers
        # Pick the unsatisfied goal condition with the fewest achievers to
        # keep the stubborn set small (ties preserve deterministic goal order).
        seed_kv = min(unsat_goals, key=lambda kv: len(achievers.get(kv, ())))

        applicable_idxs = {self._name_to_idx[a.name] for a in applicable}
        stubborn: set[int] = set(achievers.get(seed_kv, ()))
        queue: list[int] = list(stubborn)
        actions = self._actions
        interferes = self._interferes

        while queue:
            idx = queue.pop()
            if idx in applicable_idxs:
                for other in interferes[idx]:
                    if other not in stubborn:
                        stubborn.add(other)
                        queue.append(other)
            else:
                act = actions[idx]
                if not act.can_rerun and act.name in used_names:
                    # Permanently inapplicable on this path: empty NES.
                    continue
                # Pick one unsatisfied precondition (fewest achievers first).
                best_nes: tuple[int, ...] | None = None
                for kv in act.preconditions.items():
                    if kv not in conditions:
                        nes = achievers.get(kv, ())
                        if best_nes is None or len(nes) < len(best_nes):
                            best_nes = nes
                            if not best_nes:
                                break
                if best_nes:
                    for enabler in best_nes:
                        if enabler not in stubborn:
                            stubborn.add(enabler)
                            queue.append(enabler)

        return [a for a in applicable if self._name_to_idx[a.name] in stubborn]


__all__ = ["StubbornSetPruner"]
