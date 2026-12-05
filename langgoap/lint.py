"""Domain lint: modeling mistakes found before a run (issue #151).

Writing preconditions and effects is the real cost of adopting GOAP, and its
mistakes are silent: a precondition nothing produces or a misspelt goal key
surfaces as a ``no_plan`` at run time, a typo in a per-tool map is ignored.
:func:`validate_domain` checks an action catalog (and optionally a goal and
start state) statically and returns :class:`LintFinding` objects; the
``langgoap lint`` command prints them with CI-friendly exit codes.

The checks are conservative: matching is the planner's equality on values,
a dynamic effect is assumed to produce any value for its ``effect_keys``,
and without a start state a fact nothing produces is at most a warning,
since the start state (or a sensor) may seed it.  Only declared effects
produce facts for goals and preconditions, as in the planner; a tool's
``result_key`` output reaches the world state at run time, so it counts
only as a source of tool arguments.
"""

from __future__ import annotations

import enum
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec, MultiGoal
from langgoap.predicates import (
    Predicate,
    condition_implies,
    condition_met,
    describe_condition,
    is_satisfiable,
    is_satisfiable_when_present,
    satisfied_by,
    strict_key,
)

__all__ = ["LintFinding", "LintSeverity", "validate_domain"]


class LintSeverity(str, enum.Enum):
    """How much a :class:`LintFinding` matters."""

    #: The domain cannot work as written (``langgoap lint`` exits 1).
    ERROR = "error"
    #: Very likely a mistake (exits 1 under ``--strict``).
    WARNING = "warning"
    #: Worth knowing; often intended.
    INFO = "info"


_ORDER = {LintSeverity.ERROR: 0, LintSeverity.WARNING: 1, LintSeverity.INFO: 2}


@dataclass(frozen=True)
class LintFinding:
    """One problem :func:`validate_domain` found.

    Attributes:
        code: A stable, kebab-case identifier, e.g. ``"unreachable-goal"``.
        severity: A :class:`LintSeverity`.
        message: What is wrong and what to do about it.
        actions: The action names involved, most relevant first.
        keys: The state keys (or map keys) involved.
    """

    code: str
    severity: LintSeverity
    message: str
    actions: tuple[str, ...] = ()
    keys: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """A JSON-native form, for editors, CI and the CLI's ``--format json``."""
        return {
            "code": self.code,
            "severity": self.severity.value,
            "message": self.message,
            "actions": list(self.actions),
            "keys": list(self.keys),
        }


_ANY = object()  # a dynamic effect: some value, unknown until run time


def validate_domain(
    actions: Iterable[ActionSpec],
    goal: GoalSpec | MultiGoal | None = None,
    world_state: Mapping[str, Any] | None = None,
    *,
    tool_maps: Mapping[str, Mapping[str, Any]] | None = None,
) -> list[LintFinding]:
    """Check an action catalog for modeling mistakes; errors first.

    Args:
        actions: The catalog.
        goal: A goal to check for reachability (every sub-goal of a
            :class:`~langgoap.goals.MultiGoal`).
        world_state: The start state.  When given, a fact it holds counts as
            produced and a fact nothing produces is a warning; when omitted,
            only a note, since the start state may seed it.
        tool_maps: The per-tool maps given to
            :func:`~langgoap.create_goap_agent`, by parameter name
            (``{"effects": {...}, "costs": {...}}``); a key that names no
            action is an error.

    Finding codes: ``duplicate-action``, ``unknown-tool-key``,
    ``unsatisfiable-predicate`` (errors);
    ``unreachable-goal`` (an error with a start state, else a warning);
    ``unproducible-precondition``, ``unprovided-tool-argument`` (warnings
    with a start state, else info); ``dominated-action``,
    ``undeclared-cost-keys`` (warnings); ``unused-effect``,
    ``dynamic-effects`` (info).
    """
    catalog = list(actions)
    known = world_state is not None
    start = dict(world_state or {})
    produced = _produced(catalog)
    results = _result_keys(catalog)
    findings: list[LintFinding] = []

    for name, count in Counter(a.name for a in catalog).items():
        if count > 1:
            findings.append(
                LintFinding(
                    "duplicate-action",
                    LintSeverity.ERROR,
                    f"{count} actions are named {name!r}. Blacklists, failure "
                    "counts and history are keyed by name, so the planner would "
                    "plan one and the executor run another.",
                    (name,),
                )
            )

    def holds(key: str, cond: Any) -> bool:
        if known:
            if condition_met(start, key, cond):
                return True
        elif isinstance(cond, Predicate) and cond.holds(False, None):
            # Holds when the key is unset (e.g. Absent(), Not(True),
            # closed-world None); no action can produce absence.
            return True
        return _can_produce(produced, key, cond)

    for action in catalog:
        unsat = [k for k, v in action.preconditions.items() if not is_satisfiable(v)]
        if unsat:
            desc = ", ".join(
                describe_condition(k, action.preconditions[k]) for k in unsat
            )
            findings.append(
                LintFinding(
                    "unsatisfiable-predicate",
                    LintSeverity.ERROR,
                    f"Action {action.name!r} has unsatisfiable precondition(s) "
                    f"({desc}) that can never hold for any state.",
                    (action.name,),
                    tuple(unsat),
                )
            )
        unsat_set = set(unsat)
        missing = [
            k
            for k, v in action.preconditions.items()
            if k not in unsat_set and not holds(k, v)
        ]
        if missing:
            findings.append(
                LintFinding(
                    "unproducible-precondition",
                    LintSeverity.WARNING if known else LintSeverity.INFO,
                    f"Action {action.name!r} needs "
                    f"{ {k: action.preconditions[k] for k in missing} !r}, which no "
                    "action produces"
                    + (
                        " and the start state does not hold: it can never run."
                        if known
                        else ": only the start state can supply it."
                    ),
                    (action.name,),
                    tuple(missing),
                )
            )

    goal_keys: set[str] = set()
    for sub in _sub_goals(goal):
        goal_keys.update(sub.conditions)
        unsat = [k for k, v in sub.conditions.items() if not is_satisfiable(v)]
        if unsat:
            desc = ", ".join(describe_condition(k, sub.conditions[k]) for k in unsat)
            findings.append(
                LintFinding(
                    "unsatisfiable-predicate",
                    LintSeverity.ERROR,
                    f"Goal has unsatisfiable condition(s) ({desc}) that can "
                    "never hold for any state.",
                    (),
                    tuple(unsat),
                )
            )
        unsat_set = set(unsat)
        unreachable = [
            k
            for k, v in sub.conditions.items()
            if k not in unsat_set and not holds(k, v)
        ]
        if unreachable:
            findings.append(
                LintFinding(
                    "unreachable-goal",
                    LintSeverity.ERROR if known else LintSeverity.WARNING,
                    f"Goal condition(s) { {k: sub.conditions[k] for k in unreachable} !r} "
                    "are set by no action"
                    + (
                        " and do not hold in the start state."
                        if known
                        else ", so the goal holds only if the start state (or a "
                        "sensor) already satisfies it."
                    )
                    + " Check the key names against the actions' effects.",
                    (),
                    tuple(unreachable),
                )
            )

    consumed = set(goal_keys)
    for action in catalog:
        consumed.update(action.preconditions)
        consumed.update(action.cost_keys or ())
        consumed.update(_tool_args(action))
    for action in catalog:
        unused = sorted(action.effect_key_set() - consumed)
        if unused:
            findings.append(
                LintFinding(
                    "unused-effect",
                    LintSeverity.INFO,
                    f"Action {action.name!r} sets {unused!r}, which no "
                    "precondition, goal, cost or tool argument reads.",
                    (action.name,),
                    tuple(unused),
                )
            )

    findings.extend(_dominated(catalog))

    for action in catalog:
        if callable(action.cost) and action.cost_keys is None:
            findings.append(
                LintFinding(
                    "undeclared-cost-keys",
                    LintSeverity.WARNING,
                    f"Action {action.name!r} has a callable cost without "
                    "cost_keys: it is asked at every node the search evaluates "
                    "and turns off the A* heuristic. Declare the keys it reads "
                    "(cost_keys=() when none the search changes); read live "
                    "data with a sensor.",
                    (action.name,),
                )
            )
        if action.has_dynamic_effects:
            findings.append(
                LintFinding(
                    "dynamic-effects",
                    LintSeverity.INFO,
                    f"Action {action.name!r} has dynamic effects, which turn off "
                    "relevance pruning and the backward plan shortener for "
                    "every planning call it is relevant to.",
                    (action.name,),
                    tuple(sorted(action.effect_key_set())),
                )
            )

    for action in catalog:
        args = _tool_args(action, required_only=True)
        unprovided = [
            k for k in args if k not in start and k not in produced and k not in results
        ]
        if unprovided:
            findings.append(
                LintFinding(
                    "unprovided-tool-argument",
                    LintSeverity.WARNING if known else LintSeverity.INFO,
                    f"Tool {action.name!r} takes {unprovided!r}, which no action "
                    "produces (as an effect or result_key)"
                    + (
                        " and the start state does not hold: the tool will be "
                        "called without it."
                        if known
                        else ": only the start state can supply it."
                    ),
                    (action.name,),
                    tuple(unprovided),
                )
            )

    names = {a.name for a in catalog}
    for map_name, per_tool in (tool_maps or {}).items():
        unknown = sorted(k for k in per_tool if k not in names)
        if unknown:
            findings.append(
                LintFinding(
                    "unknown-tool-key",
                    LintSeverity.ERROR,
                    f"{map_name}= has entries for {unknown!r}, which name no "
                    f"tool (tools: {sorted(names)!r}); they would be ignored.",
                    (),
                    tuple(unknown),
                )
            )

    findings.sort(key=lambda f: _ORDER[f.severity])
    return findings


def _produced(catalog: list[ActionSpec]) -> dict[str, list[Any]]:
    """Every value each declared effect can set a key to; ``_ANY`` if dynamic."""
    produced: dict[str, list[Any]] = {}
    for action in catalog:
        if action.has_dynamic_effects:
            for key in action.effect_key_set():
                produced.setdefault(key, []).append(_ANY)
        else:
            for key, value in action.effects.items():  # type: ignore[union-attr]
                produced.setdefault(key, []).append(value)
    return produced


def _result_keys(catalog: list[ActionSpec]) -> set[str]:
    """The ``result_key`` each tool stores its output in (``goapify_tool`` metadata).

    The planner does not see these: they feed tool arguments, not goals or
    preconditions.
    """
    keys = ((a.metadata or {}).get("result_key") for a in catalog)
    return {k for k in keys if isinstance(k, str)}


def _can_produce(produced: Mapping[str, list[Any]], key: str, cond: Any) -> bool:
    can_present: bool | None = None
    for v in produced.get(key, ()):
        if v is _ANY:
            if can_present is None:
                can_present = is_satisfiable_when_present(cond)
            if can_present:
                return True
        elif satisfied_by(cond, v):
            return True
    return False


def _sub_goals(goal: GoalSpec | MultiGoal | None) -> list[GoalSpec]:
    if goal is None:
        return []
    if isinstance(goal, MultiGoal):
        return list(goal.goals)
    return [goal]


def _tool_args(action: ActionSpec, *, required_only: bool = False) -> list[str]:
    """The argument names a tool-backed action passes (``goapify_tool`` metadata)."""
    args = (action.metadata or {}).get("args")
    if not isinstance(args, Mapping):
        return []
    return [
        str(name)
        for name, schema in args.items()
        if not required_only
        or not (isinstance(schema, Mapping) and "default" in schema)
    ]


#: Fields besides effects, preconditions and cost that can make the dearer of
#: two otherwise equal actions the right one (scheduling, retries, the
#: utility strategy, run-time checks); dominance needs them equal.
_RUNTIME_FIELDS = (
    "duration",
    "qos",
    "max_retries",
    "can_rerun",
    "read_only",
    "utility",
    "observe",
    "effect_validator",
)


def _preconditions_weaker_or_equal(
    winner_pre: Mapping[str, Any], loser_pre: Mapping[str, Any]
) -> bool:
    """True when every state satisfying *loser_pre* also satisfies *winner_pre*."""
    for key, w_cond in winner_pre.items():
        if key not in loser_pre:
            return False
        if not condition_implies(loser_pre[key], w_cond):
            return False
    return True


def _effects_equal(
    a_eff: Mapping[str, Any], b_eff: Mapping[str, Any], *, strict: bool
) -> bool:
    if len(a_eff) != len(b_eff) or a_eff.keys() != b_eff.keys():
        return False
    if strict:
        return all(strict_key(a_eff[k]) == strict_key(b_eff[k]) for k in a_eff)
    return dict(a_eff) == dict(b_eff)


def _dominated(catalog: list[ActionSpec]) -> list[LintFinding]:
    """Actions another one beats outright: same effects, fewer needs, cheaper.

    Only an action with the *same* effects (keys and values) can dominate:
    an extra effect may overwrite a fact a goal or later precondition needs,
    so a cheaper superset is not always the better choice.  Actions with
    dynamic effects or costs, waits, resources or human approval are left
    out, and every field in :data:`_RUNTIME_FIELDS` must match.  Guards are
    configured on the graph, not the action, so lint cannot see them.
    """
    strict_effects = any(a._has_predicates for a in catalog)
    plain = [
        a
        for a in catalog
        if not a.has_dynamic_effects
        and not callable(a.cost)
        and not a.is_wait
        and not a.resources
        and not a.require_human_approval
    ]
    findings: list[LintFinding] = []
    for loser in plain:
        loser_effects = dict(loser.effects)  # type: ignore[arg-type]
        if not loser_effects:
            continue
        winners = [
            winner
            for winner in plain
            if winner is not loser
            and winner.name != loser.name
            and float(winner.cost) < float(loser.cost)  # type: ignore[arg-type]
            and _effects_equal(
                winner.effects, loser_effects, strict=strict_effects  # type: ignore[arg-type]
            )
            and _preconditions_weaker_or_equal(
                winner.preconditions, loser.preconditions
            )
            and all(getattr(winner, f) == getattr(loser, f) for f in _RUNTIME_FIELDS)
        ]
        if winners:
            best = min(winners, key=lambda w: float(w.cost))  # type: ignore[arg-type]
            findings.append(
                LintFinding(
                    "dominated-action",
                    LintSeverity.WARNING,
                    f"Action {loser.name!r} (cost {loser.cost}) is never "
                    f"planned while {best.name!r} (cost {best.cost}) is "
                    "available: it has the same effects, needs no more and "
                    "costs less. Remove it, or give it the precondition, "
                    "effect or cost that makes it the right choice somewhere; "
                    "as a fallback it runs only once the cheaper action has "
                    "failed and been blacklisted.",
                    (loser.name, best.name),
                )
            )
    return findings
