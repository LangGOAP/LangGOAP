"""Shared helpers for the planner / executor / observer node modules.

Module-private utilities that more than one node module needs:

* :func:`_planning_keys` \u2014 union of action precondition / effect /
  goal keys used by the planner to slice ``world_state`` down for A*.
* :func:`_is_better_plan` \u2014 feasibility-first comparison for
  ``MultiGoal`` ``any``-mode plan selection.
* :class:`Hook`, :func:`fire_hook_sync` / :func:`fire_hook_async` and
  :func:`ok` \u2014 the tracer-hook request and outcome helper shared by the
  nodes' sans-IO step functions.

Lives in its own module so the per-node files do not have to
cross-import each other.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from langgoap._sansio import Outcome
from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.planner.types import Plan
from langgoap.score import SimpleScore
from langgoap.tracing import PlanningTracer

logger = logging.getLogger("langgoap.graph.nodes")


#: The union of precondition and effect keys per action list, remembered by the
#: list's identity and a fingerprint of its names so a list changed in place is
#: not confused with a stale one.  Every graph node asked for it on every step
#: (#92).  The entry holds the list itself: an ``id()`` alone can be reused by a
#: new list once the old one is collected, and that list would get stale keys
#: (#131).
_ACTION_KEYS: dict[int, tuple[list[ActionSpec], tuple[str, ...], frozenset[str]]] = {}


def _action_keys(actions: list[ActionSpec]) -> frozenset[str]:
    names = tuple(a.name for a in actions)
    cached = _ACTION_KEYS.get(id(actions))
    if cached is not None and cached[0] is actions and cached[1] == names:
        return cached[2]
    keys: set[str] = set()
    for action in actions:
        keys.update(action.preconditions.keys())
        keys.update(action.effect_key_set())
    if (
        len(_ACTION_KEYS) > 64
    ):  # a handful of graphs per process; never let it grow unbounded
        _ACTION_KEYS.clear()
    _ACTION_KEYS[id(actions)] = (actions, names, frozenset(keys))
    return frozenset(keys)


def _planning_keys(actions: list[ActionSpec], goal: GoalSpec) -> set[str]:
    """Compute the set of world-state keys relevant to A* planning.

    Returns the union of all keys appearing in action preconditions,
    action effects, and goal conditions.  Used to filter a rich
    ``world_state`` dict down to the hashable boolean flags that
    the planner operates on.
    """
    keys = set(_action_keys(actions))
    keys.update(goal.conditions.keys())
    return keys


def _is_better_plan(candidate: Plan, best: Plan) -> bool:
    """Feasibility-first comparison for MultiGoal ``any`` mode.

    Uses three-tier ordering so that CSP soft-score information is never
    silently discarded when sub-goals are compared:

    **Tier 1 \u2014 Feasibility**
        A feasible plan always beats an infeasible one, regardless of cost
        or objective value.

    **Tier 2 \u2014 Native score comparison**
        When both plans share the same concrete :class:`~langgoap.score.Score`
        subtype, the subtype's own comparison is used.  Sign conventions
        differ between subtypes and are handled explicitly:

        * :class:`~langgoap.score.SimpleScore` \u2014 *lower* scalar is better
          (A* minimises path cost; ``scalar`` equals ``total_cost``).
        * :class:`~langgoap.score.HardSoftScore` /
          :class:`~langgoap.score.BendableScore` \u2014 *higher* (less-negative)
          is better (lexicographic convention; ``hard == 0`` is feasible).

        Using native comparison preserves CSP soft-score information: a
        ``HardSoftScore(hard=0, soft=-1)`` plan correctly beats a
        ``HardSoftScore(hard=0, soft=-10)`` plan even when both have the
        same ``total_cost``.

        A :class:`TypeError` raised by cross-subtype comparisons or
        mismatched :class:`~langgoap.score.BendableScore` shapes falls
        through to tier 3.

    **Tier 3 \u2014 total_cost fallback**
        ``total_cost`` (a plain ``float``, always present on every
        :class:`~langgoap.planner.types.Plan`) breaks ties when tier 2
        cannot resolve them.

        Among *infeasible* plans this picks the cheapest rather than the
        *least* infeasible (i.e. the plan whose ``hard`` score is closest
        to zero).  This is acceptable because MultiGoal ``any`` reports
        ``no_plan`` when *every* sub-goal is infeasible regardless of which
        infeasible candidate is selected.  A future improvement could
        compare ``hard`` scores directly for the infeasible-vs-infeasible
        case; for now the simpler ``total_cost`` tiebreaker is documented
        here rather than silently applied.
    """
    c_feasible = candidate.score.is_feasible()
    b_feasible = best.score.is_feasible()
    if c_feasible != b_feasible:
        return c_feasible
    # Tier 2: same-subtype native comparison preserves soft-score information.
    # TypeError fires on cross-subtype or mismatched BendableScore shapes.
    try:
        if isinstance(candidate.score, SimpleScore):
            # SimpleScore: lower scalar is better (cost minimisation).
            return candidate.score < best.score
        # HardSoftScore / BendableScore: higher (less-negative) is better.
        return candidate.score > best.score
    except TypeError:
        pass
    # Tier 3: cross-subtype fallback \u2014 total_cost is a uniform float proxy.
    return candidate.total_cost < best.total_cost


@dataclass(frozen=True)
class Hook:
    """A sans-IO request to fire tracer hook ``on_<name>`` / ``aon_<name>``.

    Nodes written as step functions (:mod:`langgoap._sansio`) yield one per
    hook, so the sync and async paths fire the same hooks in the same order.
    """

    name: str
    args: tuple[Any, ...] = ()
    kwargs: Mapping[str, Any] = field(default_factory=dict)


def fire_hook_sync(tracer: PlanningTracer, hook: Hook) -> Any:
    """Fire ``tracer.on_<name>`` for *hook*."""
    return getattr(tracer, f"on_{hook.name}")(*hook.args, **hook.kwargs)


async def fire_hook_async(tracer: PlanningTracer, hook: Hook) -> Any:
    """Fire ``tracer.aon_<name>`` for *hook*."""
    return await getattr(tracer, f"aon_{hook.name}")(*hook.args, **hook.kwargs)


def ok(outcome: Outcome) -> Any:
    """The outcome's value; its error is raised in the step function."""
    if outcome.error is not None:
        raise outcome.error
    return outcome.value


__all__ = [
    "Hook",
    "logger",
    "_planning_keys",
    "_is_better_plan",
    "fire_hook_async",
    "fire_hook_sync",
    "ok",
]
