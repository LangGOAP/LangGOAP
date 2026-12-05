"""Catalog-level verification (issue #153).

Static verifiers for agent workflows check one fixed graph; a GOAP agent's
plans are generated at run time.  They are generated from a *finite,
declared catalog*, though, so properties can be checked over every action
sequence the catalog admits from a start state:

* **Safety invariants**, by breadth-first search over the abstract state
  space (the planning keys only), with the shortest counterexample when one
  fails: :class:`Never`, :class:`NeverAfter`, :class:`NeverState`.
* **N-1 resilience**: for each step of the nominal plan, whether a plan to
  the goal still exists when that step's action fails there (and is
  blacklisted, as the executor does).  Actions with none are single points
  of failure.
* **Contingency plans**: those re-plans, precomputed.

Verification is relative to the declared model: it explores what
preconditions and effects say, with the planner's own step semantics.
Sensors, observed effects, guards, human denials and LLM-backed actions can
take a run elsewhere at run time; dynamic effects are evaluated on the
abstract state like the planner does, and are listed in the report so a
reader knows which parts of the model are code.  Pair verification with
``effect_mode="observed"`` and fail-closed guards.  The search ignores CSP
``resources`` (as A* does) and is reachability from the start state, a
superset of the plans the planner would choose.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Union

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.graph.nodes._helpers import _planning_keys
from langgoap.planner.astar import plan as astar_plan
from langgoap.state import PlanningState

__all__ = [
    "Contingency",
    "Invariant",
    "InvariantResult",
    "Never",
    "NeverAfter",
    "NeverState",
    "VerificationReport",
    "verify_catalog",
]


@dataclass(frozen=True)
class Never:
    """``action`` never runs in a state where ``unless`` does not hold.

    ``Never("refund", unless={"approved": True})``: no admitted sequence
    reaches a state where ``refund`` is applicable but ``approved`` is not
    ``True``.  ``unless={}`` means the action never runs at all.
    """

    action: str
    unless: Mapping[str, Any] = field(default_factory=dict)

    def describe(self) -> str:
        if not self.unless:
            return f"{self.action} never runs"
        return f"{self.action} never runs unless {dict(self.unless)}"


@dataclass(frozen=True)
class NeverAfter:
    """``action`` never runs after ``after`` has run, on any admitted sequence."""

    action: str
    after: str

    def describe(self) -> str:
        return f"{self.action} never follows {self.after}"


@dataclass(frozen=True)
class NeverState:
    """No admitted sequence reaches a state matching ``state`` (every key equal)."""

    state: Mapping[str, Any]

    def describe(self) -> str:
        return f"never reach {dict(self.state)}"


Invariant = Union[Never, NeverAfter, NeverState]


@dataclass(frozen=True)
class InvariantResult:
    """How one invariant fared.

    Attributes:
        invariant: Its description.
        status: ``"holds"`` (the whole space was explored without a
            violation), ``"violated"``, or ``"unknown"`` (the search hit
            ``max_states`` first).
        counterexample: For a violation, the shortest action sequence from
            the start that breaks it (its last action is the offending one
            for :class:`Never` / :class:`NeverAfter`).
    """

    invariant: str
    status: Literal["holds", "violated", "unknown"]
    counterexample: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "invariant": self.invariant,
            "status": self.status,
            "counterexample": self.counterexample,
        }


@dataclass(frozen=True)
class Contingency:
    """The re-plan when the nominal plan's step ``step`` (``action``) fails.

    ``plan`` is ``None`` when the goal is unreachable without that action
    from the state where it would have run: a single point of failure.
    """

    step: int
    action: str
    plan: list[str] | None
    cost: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "action": self.action,
            "plan": self.plan,
            "cost": self.cost,
        }


@dataclass
class VerificationReport:
    """What :func:`verify_catalog` found."""

    invariants: list[InvariantResult]
    plan: list[str] | None
    contingencies: list[Contingency]
    states_explored: int
    truncated: bool
    dynamic_actions: list[str]

    @property
    def single_points_of_failure(self) -> list[str]:
        """Plan actions whose failure leaves no plan, in plan order."""
        seen: list[str] = []
        for c in self.contingencies:
            if c.plan is None and c.action not in seen:
                seen.append(c.action)
        return seen

    @property
    def ok(self) -> bool:
        """Every invariant holds (``unknown`` is not ok)."""
        return all(r.status == "holds" for r in self.invariants)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "invariants": [r.to_dict() for r in self.invariants],
            "plan": self.plan,
            "single_points_of_failure": self.single_points_of_failure,
            "contingencies": [c.to_dict() for c in self.contingencies],
            "states_explored": self.states_explored,
            "truncated": self.truncated,
            "dynamic_actions": self.dynamic_actions,
        }

    def to_markdown(self) -> str:
        lines = ["# Catalog verification", ""]
        if self.invariants:
            lines.append("## Invariants")
            for r in self.invariants:
                mark = {"holds": "holds", "violated": "VIOLATED", "unknown": "unknown"}
                line = f"- {r.invariant}: {mark[r.status]}"
                if r.counterexample is not None:
                    line += f" (counterexample: {' > '.join(r.counterexample)})"
                lines.append(line)
            lines.append("")
        lines.append("## Nominal plan")
        lines.append(
            "- " + (" > ".join(self.plan) if self.plan is not None else "no plan")
        )
        lines.append("")
        if self.contingencies:
            lines.append("## If a step fails")
            for c in self.contingencies:
                fallback = (
                    " > ".join(c.plan)
                    if c.plan
                    else "nothing (single point of failure)"
                )
                if c.plan == []:
                    fallback = "nothing left to do"
                lines.append(f"- step {c.step} `{c.action}`: {fallback}")
            lines.append("")
        lines.append(
            f"Explored {self.states_explored} abstract states"
            + (
                " (stopped at max_states: results are partial)"
                if self.truncated
                else ""
            )
            + "."
        )
        if self.dynamic_actions:
            lines.append(
                "Actions with dynamic effects, evaluated as the planner would: "
                + ", ".join(self.dynamic_actions)
                + "."
            )
        return "\n".join(lines) + "\n"


def _keys(
    actions: Sequence[ActionSpec], goal: GoalSpec, invariants: Sequence[Invariant]
) -> set[str]:
    # The planner's own keys, plus what the invariants read.
    keys = _planning_keys(list(actions), goal)
    for inv in invariants:
        if isinstance(inv, Never):
            keys.update(inv.unless)
        elif isinstance(inv, NeverState):
            keys.update(inv.state)
    return keys


def _check_names(
    actions: Sequence[ActionSpec], invariants: Sequence[Invariant]
) -> None:
    names = {a.name for a in actions}
    for inv in invariants:
        refs = (
            [inv.action]
            if isinstance(inv, Never)
            else [inv.action, inv.after] if isinstance(inv, NeverAfter) else []
        )
        for ref in refs:
            if ref not in names:
                raise ValueError(
                    f"Invariant {inv.describe()!r} names {ref!r}, which is not in "
                    "the catalog."
                )


def _step(state: PlanningState, action: ActionSpec) -> PlanningState | None:
    """The planner's transition: ``None`` when inapplicable or a no-op."""
    if not state.satisfies(action.preconditions):
        return None
    effects = action.get_effects(state.as_context())
    if state.satisfies(effects):
        return None
    new_state = state.apply(effects)
    return None if new_state == state else new_state


_Node = tuple[PlanningState, frozenset[str], frozenset[str]]


def _path(parents: dict[_Node, tuple[_Node, str] | None], node: _Node) -> list[str]:
    path: list[str] = []
    entry = parents[node]
    while entry is not None:
        node, name = entry
        path.append(name)
        entry = parents[node]
    return path[::-1]


def _search(
    actions: Sequence[ActionSpec],
    start: PlanningState,
    invariants: Sequence[Invariant],
    max_states: int,
) -> tuple[list[InvariantResult], int, bool]:
    watched = frozenset(inv.after for inv in invariants if isinstance(inv, NeverAfter))
    single_use = frozenset(a.name for a in actions if not a.can_rerun)
    found: dict[int, list[str]] = {}

    def check_state(state: PlanningState, path: list[str]) -> None:
        for i, inv in enumerate(invariants):
            if i not in found and isinstance(inv, NeverState):
                if state.satisfies(inv.state):
                    found[i] = path

    root: _Node = (start, frozenset(), frozenset())
    parents: dict[_Node, tuple[_Node, str] | None] = {root: None}
    check_state(start, [])
    queue = deque([root])
    truncated = False
    while queue and len(found) < len(invariants):
        node = queue.popleft()
        state, seen, used = node
        for action in actions:
            if action.name in used:
                continue
            new_state = _step(state, action)
            if new_state is None:
                continue
            for i, inv in enumerate(invariants):
                if i in found:
                    continue
                if isinstance(inv, Never) and inv.action == action.name:
                    if not state.satisfies(inv.unless):
                        found[i] = _path(parents, node) + [action.name]
                elif isinstance(inv, NeverAfter) and inv.action == action.name:
                    if inv.after in seen:
                        found[i] = _path(parents, node) + [action.name]
            child: _Node = (
                new_state,
                seen | {action.name} if action.name in watched else seen,
                used | {action.name} if action.name in single_use else used,
            )
            if child in parents:
                continue
            if len(parents) >= max_states:
                truncated = True
                queue.clear()
                break
            parents[child] = (node, action.name)
            check_state(new_state, _path(parents, child))
            queue.append(child)
    results = []
    for i, inv in enumerate(invariants):
        if i in found:
            results.append(InvariantResult(inv.describe(), "violated", found[i]))
        else:
            results.append(
                InvariantResult(inv.describe(), "unknown" if truncated else "holds")
            )
    return results, len(parents), truncated


def _contingencies(
    actions: list[ActionSpec], goal: GoalSpec, start: PlanningState
) -> tuple[list[str] | None, list[Contingency]]:
    nominal = astar_plan(start, goal, actions, blacklist_fallback=False)
    if nominal is None:
        return None, []
    contingencies = []
    state = start
    spent: list[str] = []
    for step, action in enumerate(nominal.actions):
        alternative = astar_plan(
            state,
            goal,
            actions,
            blacklisted_actions=[action.name, *spent],
            blacklist_fallback=False,
        )
        contingencies.append(
            Contingency(
                step=step,
                action=action.name,
                plan=None if alternative is None else alternative.action_names,
                cost=None if alternative is None else float(alternative.total_cost),
            )
        )
        state = state.apply(action.get_effects(state.as_context()))
        if not action.can_rerun:
            spent.append(action.name)
    return nominal.action_names, contingencies


def verify_catalog(
    actions: Iterable[ActionSpec],
    goal: GoalSpec,
    start: Mapping[str, Any],
    *,
    invariants: Iterable[Invariant] = (),
    max_states: int = 100_000,
) -> VerificationReport:
    """Check invariants over every sequence the catalog admits, and N-1 resilience.

    Args:
        actions: The catalog.
        goal: The goal the nominal plan and contingencies aim for.
        start: The start world state (only planning keys are used).
        invariants: :class:`Never`, :class:`NeverAfter` and
            :class:`NeverState` properties to check.
        max_states: Stop the invariant search after this many abstract
            states; invariants not yet violated are then ``"unknown"``.

    Returns:
        A :class:`VerificationReport`.

    Raises:
        ValueError: An invariant names an action that is not in the
            catalog.
    """
    catalog = list(actions)
    rules = list(invariants)
    _check_names(catalog, rules)
    if max_states < 1:
        raise ValueError("max_states must be >= 1")
    start_state = PlanningState.from_dict(dict(start), keys=_keys(catalog, goal, rules))
    results, explored, truncated = (
        _search(catalog, start_state, rules, max_states) if rules else ([], 0, False)
    )
    nominal, contingencies = _contingencies(catalog, goal, start_state)
    return VerificationReport(
        invariants=results,
        plan=nominal,
        contingencies=contingencies,
        states_explored=explored,
        truncated=truncated,
        dynamic_actions=[a.name for a in catalog if a.has_dynamic_effects],
    )
