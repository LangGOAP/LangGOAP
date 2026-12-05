"""Domain lint: modeling mistakes found before a run (issue #151).

Writing preconditions and effects is the real cost of adopting GOAP, and its
mistakes are silent: a precondition nothing produces or a misspelt goal key
surfaces as a ``no_plan`` at run time, a typo in a per-tool map is ignored.
:func:`validate_domain` checks an action catalog (and optionally a goal and
start state) statically and returns :class:`LintFinding` objects; the
``langgoap lint`` command prints them with CI-friendly exit codes.

The checks are conservative: matching is the planner's equality on values,
a dynamic effect is assumed to produce any value for its ``effect_keys``,
and without a start state a fact nothing produces is only noted, since the
start state may seed it.
"""

from __future__ import annotations

import enum
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec, MultiGoal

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

    Finding codes: ``duplicate-action``, ``unreachable-goal``,
    ``unknown-tool-key`` (errors); ``unproducible-precondition``,
    ``unprovided-tool-argument`` (warnings with a start state, else info);
    ``dominated-action``, ``undeclared-cost-keys`` (warnings);
    ``unused-effect``, ``dynamic-effects`` (info).
    """
    catalog = list(actions)
    known = world_state is not None
    start = dict(world_state or {})
    produced = _produced(catalog)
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

    def holds(key: str, value: Any) -> bool:
        return (key in start and start[key] == value) or _can_produce(
            produced, key, value
        )

    for action in catalog:
        missing = [k for k, v in action.preconditions.items() if not holds(k, v)]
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
        unreachable = [k for k, v in sub.conditions.items() if not holds(k, v)]
        if unreachable:
            findings.append(
                LintFinding(
                    "unreachable-goal",
                    LintSeverity.ERROR,
                    f"Goal condition(s) { {k: sub.conditions[k] for k in unreachable} !r} "
                    "are set by no action"
                    + (
                        " and do not hold in the start state."
                        if known
                        else ", so the goal holds only if the start state already "
                        "satisfies it."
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
        unprovided = [k for k in args if k not in start and k not in produced]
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
    """Every value each key can be set to; ``_ANY`` for a dynamic effect or result."""
    produced: dict[str, list[Any]] = {}
    for action in catalog:
        if action.has_dynamic_effects:
            for key in action.effect_key_set():
                produced.setdefault(key, []).append(_ANY)
        else:
            for key, value in action.effects.items():  # type: ignore[union-attr]
                produced.setdefault(key, []).append(value)
        result_key = (action.metadata or {}).get("result_key")
        if isinstance(result_key, str):
            produced.setdefault(result_key, []).append(_ANY)
    return produced


def _can_produce(produced: Mapping[str, list[Any]], key: str, value: Any) -> bool:
    return any(v is _ANY or v == value for v in produced.get(key, ()))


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


def _dominated(catalog: list[ActionSpec]) -> list[LintFinding]:
    """Actions another one beats on every count: more effects, fewer needs, cheaper."""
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
            and loser_effects.items() <= dict(winner.effects).items()  # type: ignore[arg-type]
            and dict(winner.preconditions).items() <= dict(loser.preconditions).items()
            and (winner.can_rerun or not loser.can_rerun)
        ]
        if winners:
            best = min(winners, key=lambda w: float(w.cost))  # type: ignore[arg-type]
            findings.append(
                LintFinding(
                    "dominated-action",
                    LintSeverity.WARNING,
                    f"Action {loser.name!r} (cost {loser.cost}) can never be "
                    f"chosen: {best.name!r} (cost {best.cost}) needs no more and "
                    "does at least as much. Remove it, or give it the "
                    "precondition, effect or cost that makes it the right "
                    "choice somewhere.",
                    (loser.name, best.name),
                )
            )
    return findings
