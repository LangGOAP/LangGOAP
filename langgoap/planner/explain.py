"""Plan infeasibility explanation via greedy MUS approximation.

When the CSP returns ``INFEASIBLE``, this module identifies the minimal
set of conflicting constraints (Minimal Unsatisfiable Subset — MUS) and
produces a human-readable explanation with resource shortfall details
and actionable suggestions.

The greedy MUS algorithm iteratively removes constraints and checks if
the remaining set is still infeasible.  For v0.1.x, this O(n) approach
suffices because constraint counts are typically small (< 10).  A full
QuickXplain (O(n log n) but optimal) is a future enhancement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from langgoap.goals import ConstraintSpec, GoalSpec
from langgoap.planner.csp import (
    CSPMetadata,
    below_min,
    compute_resource_totals,
    exceeds_max,
)
from langgoap.predicates import (
    NumericEffect,
    Predicate,
    can_reach,
    condition_met,
    describe_condition,
    describe_effect,
)
from langgoap.state import PlanningState

if TYPE_CHECKING:
    from langgoap.actions import ActionSpec
    from langgoap.planner.types import Plan


@dataclass(frozen=True, slots=True)
class ResourceShortfall:
    """A single resource that exceeds its constraint.

    Attributes:
        key: Resource identifier.
        required: Total consumption in the plan.
        available_max: Upper bound from the constraint (or None if the
            violation is a lower-bound violation).
        available_min: Lower bound from the constraint (or None if the
            violation is an upper-bound violation).
        overrun: Amount by which the constraint is violated. Always >= 0.
    """

    key: str
    required: float
    available_max: float | None = None
    available_min: float | None = None
    overrun: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-native dict (inverse of :meth:`from_dict`)."""
        return {
            "key": self.key,
            "required": self.required,
            "available_max": self.available_max,
            "available_min": self.available_min,
            "overrun": self.overrun,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ResourceShortfall:
        """Reconstruct from the dict produced by :meth:`to_dict`."""
        return cls(
            key=data["key"],
            required=float(data["required"]),
            available_max=data.get("available_max"),
            available_min=data.get("available_min"),
            overrun=float(data.get("overrun", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class InfeasibilityExplanation:
    """Explanation of why a plan is infeasible.

    Attributes:
        conflicting_constraints: Every hard constraint the plan violates.
            Resource totals are fixed per plan, so each violated bound is
            independently unsatisfiable and the set is its own minimal
            unsatisfiable subset.
        resource_shortfalls: Per-resource breakdown of violations.
        suggestion: Human-readable suggestion for resolving the conflict.
    """

    conflicting_constraints: tuple[ConstraintSpec, ...]
    resource_shortfalls: tuple[ResourceShortfall, ...]
    suggestion: str

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-native dict (inverse of :meth:`from_dict`)."""
        return {
            "conflicting_constraints": [
                c.to_dict() for c in self.conflicting_constraints
            ],
            "resource_shortfalls": [r.to_dict() for r in self.resource_shortfalls],
            "suggestion": self.suggestion,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InfeasibilityExplanation:
        """Reconstruct from the dict produced by :meth:`to_dict`."""
        return cls(
            conflicting_constraints=tuple(
                ConstraintSpec.from_dict(c)
                for c in data.get("conflicting_constraints") or ()
            ),
            resource_shortfalls=tuple(
                ResourceShortfall.from_dict(r)
                for r in data.get("resource_shortfalls") or ()
            ),
            suggestion=data.get("suggestion", ""),
        )


def _check_feasibility(
    totals: dict[str, float],
    constraints: list[ConstraintSpec],
) -> bool:
    """Return True if all hard constraints are satisfied given totals."""
    for c in constraints:
        if c.level != "hard":
            continue
        total = totals.get(c.key, 0.0)
        if c.max is not None and exceeds_max(total, c.max):
            return False
        if c.min is not None and below_min(total, c.min):
            return False
    return True


def _build_shortfalls(
    totals: dict[str, float],
    constraints: tuple[ConstraintSpec, ...],
) -> tuple[ResourceShortfall, ...]:
    """Build shortfall records for violated constraints."""
    shortfalls: list[ResourceShortfall] = []
    for c in constraints:
        total = totals.get(c.key, 0.0)
        if c.max is not None and exceeds_max(total, c.max):
            shortfalls.append(
                ResourceShortfall(
                    key=c.key,
                    required=total,
                    available_max=c.max,
                    overrun=total - c.max,
                )
            )
        elif c.min is not None and below_min(total, c.min):
            shortfalls.append(
                ResourceShortfall(
                    key=c.key,
                    required=total,
                    available_min=c.min,
                    overrun=c.min - total,
                )
            )
    return tuple(shortfalls)


def _build_suggestion(
    shortfalls: tuple[ResourceShortfall, ...],
    violated: tuple[ConstraintSpec, ...],
) -> str:
    """Generate a human-readable suggestion from the shortfalls."""
    if not shortfalls and not violated:
        return "No constraint violations detected."

    parts: list[str] = []
    for sf in shortfalls:
        if sf.available_max is not None:
            parts.append(
                f"Resource '{sf.key}' uses {sf.required:.4g} but the hard "
                f"limit is {sf.available_max:.4g} (overrun: {sf.overrun:.4g}). "
                f"Consider relaxing the constraint, reducing action costs, "
                f"or removing expensive actions."
            )
        elif sf.available_min is not None:
            parts.append(
                f"Resource '{sf.key}' uses {sf.required:.4g} but the minimum "
                f"required is {sf.available_min:.4g} (shortfall: {sf.overrun:.4g}). "
                f"Consider adding actions that produce more of this resource."
            )

    if not parts:
        keys = [c.key for c in violated]
        parts.append(
            f"Constraints on {', '.join(keys)} are mutually unsatisfiable. "
            f"Relax at least one constraint to make the plan feasible."
        )

    return " ".join(parts)


def _is_violated(c: ConstraintSpec, totals: dict[str, float]) -> bool:
    """Return True when *c* is violated by the observed resource totals."""
    total = totals.get(c.key, 0.0)
    if c.max is not None and exceeds_max(total, c.max):
        return True
    if c.min is not None and below_min(total, c.min):
        return True
    return False


def explain_infeasibility(
    plan: Plan,
    goal: GoalSpec,
    meta: CSPMetadata,
) -> InfeasibilityExplanation | None:
    """Analyze an INFEASIBLE plan and explain which constraints conflict.

    Resource totals of a fixed plan do not interact, so every violated hard
    constraint is independently unsatisfiable: the minimal unsatisfiable
    subset is exactly the set of violated constraints.  All of them are
    reported, each with its own shortfall, so a plan over both its cost
    and its token budget names both (issue #25).

    Args:
        plan: The infeasible plan.
        goal: Goal specification with constraints.
        meta: CSP metadata from the validation run.

    Returns:
        An :class:`InfeasibilityExplanation` describing the conflict,
        or ``None`` if the plan is not infeasible (no hard violations).
    """
    hard_constraints = [c for c in goal.constraints if c.level == "hard"]
    if not hard_constraints:
        return None

    totals = compute_resource_totals(plan.actions)
    violated = [c for c in hard_constraints if _is_violated(c, totals)]
    if not violated:
        return None

    violated_tuple = tuple(violated)
    shortfalls = _build_shortfalls(totals, violated_tuple)
    return InfeasibilityExplanation(
        conflicting_constraints=violated_tuple,
        resource_shortfalls=shortfalls,
        suggestion=_build_suggestion(shortfalls, violated_tuple),
    )


def _format_shortfall_facts(shortfalls: tuple[ResourceShortfall, ...]) -> list[str]:
    """Describe violated bounds factually without advising constraint changes."""
    facts: list[str] = []
    for sf in shortfalls:
        if sf.available_max is not None:
            facts.append(
                f"Resource '{sf.key}' uses {sf.required:.4g} vs hard limit "
                f"{sf.available_max:.4g} (overrun: {sf.overrun:.4g})."
            )
        elif sf.available_min is not None:
            facts.append(
                f"Resource '{sf.key}' uses {sf.required:.4g} vs hard minimum "
                f"{sf.available_min:.4g} (shortfall: {sf.overrun:.4g})."
            )
    return facts


def explain_candidate_exhaustion(
    plan: Plan,
    goal: GoalSpec,
    *,
    plans_evaluated: int,
    max_alternatives: int,
) -> InfeasibilityExplanation:
    """Build an honest explanation when alternative enumeration hit its cap.

    Unlike :func:`explain_infeasibility`, this does not claim the goal is
    globally infeasible or advise weakening constraints: it reports how many
    candidates were checked and advises raising ``max_alternatives`` (while
    still recording the primary plan's concrete resource shortfalls).
    """
    hard_constraints = [c for c in goal.constraints if c.level == "hard"]
    totals = compute_resource_totals(plan.actions)
    violated = tuple(c for c in hard_constraints if _is_violated(c, totals))
    shortfalls = _build_shortfalls(totals, violated)

    noun = "candidate" if plans_evaluated == 1 else "candidates"
    parts = [
        f"No plan among the {plans_evaluated} {noun} explored fits the goal's "
        f"hard constraints (enumeration stopped at "
        f"max_alternatives={max_alternatives}; a feasible plan may still exist). "
        "Raise max_alternatives (e.g. via "
        "TwoPhasePipelineStrategy(max_alternatives=...)) or set "
        "GoalPolicy(on_infeasible='execute') to run the primary plan anyway."
    ]
    facts = _format_shortfall_facts(shortfalls)
    if facts:
        parts.append("Primary plan violation(s): " + " ".join(facts))

    return InfeasibilityExplanation(
        conflicting_constraints=violated,
        resource_shortfalls=shortfalls,
        suggestion=" ".join(parts),
    )


@dataclass(frozen=True, slots=True)
class NoPlanExplanation:
    """Explanation of why A* could not find a valid plan.

    Attributes:
        unreachable_conditions: Goal conditions that no available action can
            produce as an effect.  These keys can never be set regardless of
            action ordering.
        missing_preconditions: Preconditions required by available actions
            that neither appear in the start state nor can be produced by any
            other action.  These create unsatisfiable prerequisite chains.
        suggestion: Human-readable explanation and corrective advice.
        reachable_plan: When the static checks find nothing wrong, the action
            names of the plan A* finds over the full action set (``()`` when
            the goal already holds at the start), or ``None`` when there is
            none.  Also ``None`` when a static cause was found.
    """

    unreachable_conditions: tuple[str, ...]
    missing_preconditions: tuple[str, ...]
    suggestion: str
    reachable_plan: tuple[str, ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain dict safe for storage in :class:`~langgoap.graph.state.GoapState`."""
        return {
            "unreachable_conditions": list(self.unreachable_conditions),
            "missing_preconditions": list(self.missing_preconditions),
            "suggestion": self.suggestion,
            "reachable_plan": (
                None if self.reachable_plan is None else list(self.reachable_plan)
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NoPlanExplanation:
        """Reconstruct from the dict produced by :meth:`to_dict`."""
        reachable = data.get("reachable_plan")
        return cls(
            unreachable_conditions=tuple(data.get("unreachable_conditions", [])),
            missing_preconditions=tuple(data.get("missing_preconditions", [])),
            suggestion=data.get("suggestion", ""),
            reachable_plan=None if reachable is None else tuple(reachable),
        )


#: Wall-clock budget for the A* search :func:`explain_no_plan` runs when its
#: static checks find nothing.  The planner node calls it after its own search
#: failed, possibly on a time budget, so this one must not be unbounded; any
#: complete plan answers the question, and anytime A* finds one early.
EXPLAIN_SEARCH_BUDGET_MS = 1000.0


def explain_no_plan(
    start: PlanningState | Mapping[str, Any],
    goal: GoalSpec,
    actions: list[ActionSpec],
    *,
    search_budget_ms: float | None = EXPLAIN_SEARCH_BUDGET_MS,
) -> NoPlanExplanation:
    """Explain why A* could not find a valid plan.

    Performs a lightweight static analysis of the action set to surface two
    categories of failure:

    1. **Unreachable conditions** — goal conditions whose required value the
       start state does not hold and no action produces.  They can *never*
       be met regardless of ordering, so the root cause is a missing action
       or a typo in the goal.
    2. **Missing preconditions** — precondition values that actions require
       but that neither hold in the start state nor are produced by any
       other action.  These create unsatisfiable prerequisite chains.

    Comparisons are value-aware: ``x=False`` is not satisfied by an action
    that sets ``x=True``, and ``0``/``""`` count as present.

    When neither is found, A* is run over the full action set, within
    *search_budget_ms*.  A goal that plans is reported as reachable, with the
    plan in :attr:`NoPlanExplanation.reachable_plan`: a run that ended
    without a plan then failed for another reason (blacklisted actions,
    constraints, a strategy's search limits).

    Args:
        start: The initial world state from which A* searched: a
            :class:`PlanningState` or a plain ``dict``, as :func:`plan`
            accepts.
        goal: Goal specification whose conditions A* failed to satisfy.
        actions: The full set of actions A* had available.
        search_budget_ms: Wall-clock budget for that search
            (:data:`EXPLAIN_SEARCH_BUDGET_MS` by default); ``None`` searches
            without a limit.

    Returns:
        A :class:`NoPlanExplanation` with categorised unreachable conditions,
        missing preconditions, and a human-readable suggestion.
    """
    # Static picture of what the action set can establish.  Values matter:
    # an action that sets ``x=True`` does not make ``x=False`` reachable,
    # and a start value of ``0`` or ``""`` is present, not absent (#63).
    # ``Inc`` / ``Dec`` count in their direction from the start (#157).
    effects_on: dict[str, list[Any]] = {}
    dynamic_keys: set[str] = set()
    required: list[tuple[str, Any]] = []
    for a in actions:
        if a.has_dynamic_effects:
            dynamic_keys.update(str(k) for k in (a.effect_keys or ()))
        else:
            for k, v in a.effects.items():  # type: ignore[union-attr]
                effects_on.setdefault(str(k), []).append(v)
        required.extend((str(k), v) for k, v in a.preconditions.items())
    if not isinstance(start, PlanningState):
        start = PlanningState.from_dict(dict(start))
    start_dict = start.as_context()

    def unavailable(key: str, value: Any) -> bool:
        """``key=value`` is neither held at the start nor producible by any action."""
        if key in dynamic_keys:
            return False
        if callable(value) and not isinstance(value, Predicate):
            # Opaque callables cannot be matched statically: fall back to
            # key presence.
            return key not in start_dict and key not in effects_on
        if condition_met(start_dict, key, value):
            return False
        held = (True, start_dict[key]) if key in start_dict else (False, None)
        return not can_reach(value, effects_on.get(key, ()), start=held)

    unreachable: list[str] = sorted(
        str(key)
        for key, value in goal.conditions.items()
        if unavailable(str(key), value)
    )
    missing: list[str] = sorted(
        {key for key, value in required if unavailable(key, value)}
    )

    reachable: tuple[str, ...] | None = None
    if not unreachable and not missing:
        from langgoap.planner.astar import plan

        found = plan(start, goal, actions, time_budget_ms=search_budget_ms)
        if found is not None:
            reachable = tuple(found.action_names)

    # Name predicates by what they ask ("wait_minutes >= 20"), not by key,
    # with what the actions can do to the key ("wait_minutes += 5").
    predicates = [
        _describe_unmet(str(k), v, effects_on.get(str(k), ()))
        for k, v in goal.conditions.items()
        if str(k) in unreachable
        and (
            isinstance(v, Predicate)
            or any(isinstance(e, NumericEffect) for e in effects_on.get(str(k), ()))
        )
    ]
    suggestion = _build_no_plan_suggestion(
        unreachable, missing, reachable, search_budget_ms
    )
    if predicates:
        suggestion += f" Unmet condition(s): {'; '.join(predicates)}."
    return NoPlanExplanation(
        unreachable_conditions=tuple(unreachable),
        missing_preconditions=tuple(missing),
        suggestion=suggestion,
        reachable_plan=reachable,
    )


def _describe_unmet(key: str, condition: Any, effects: Iterable[Any]) -> str:
    """``"x >= 20 (actions: x += 5)"``: a condition and what can change its key."""
    changes = sorted({describe_effect(key, e) for e in effects})
    if not changes:
        return f"{describe_condition(key, condition)} (no action sets {key})"
    return f"{describe_condition(key, condition)} (actions: {', '.join(changes)})"


def _build_no_plan_suggestion(
    unreachable: list[str],
    missing: list[str],
    reachable: tuple[str, ...] | None = None,
    search_budget_ms: float | None = None,
) -> str:
    """Assemble the human-readable suggestion for ``explain_no_plan``."""
    if reachable == ():
        return "The goal conditions already hold in the start state."
    if reachable is not None:
        return (
            f"The goal is reachable with this action set: A* finds the plan "
            f"{list(reachable)}. If a run ended without a plan, the cause lies "
            f"elsewhere: blacklisted actions, the goal's constraints or the "
            f"strategy's search limits."
        )
    parts: list[str] = []
    if unreachable:
        parts.append(
            f"Goal condition(s) {unreachable} cannot be produced by any "
            f"available action. Add an action whose effects include these "
            f"keys, or check for typos in the goal conditions."
        )
    if missing:
        parts.append(
            f"Precondition(s) {missing} are required by available actions "
            f"but cannot be established from the current world state or by "
            f"any other action. Check the action dependency chain."
        )
    if not parts:
        within = (
            f" within {search_budget_ms:g} ms" if search_budget_ms is not None else ""
        )
        parts.append(
            "The goal conditions appear theoretically reachable but A* found "
            f"no valid action ordering{within}. This may indicate circular precondition "
            "dependencies or conflicting action effects. Review action "
            "preconditions and effects for internal consistency."
        )
    return " ".join(parts)


__all__ = [
    "InfeasibilityExplanation",
    "NoPlanExplanation",
    "ResourceShortfall",
    "explain_infeasibility",
    "explain_no_plan",
    "EXPLAIN_SEARCH_BUDGET_MS",
]
