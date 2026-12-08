"""Empirical calibration: frozen cost tables and transition models from real runs (#161).

Declared costs and effects are guesses.  Real runs say what each action
costs, how long it takes, how often it fails and what it actually does:

* :class:`CalibrationTracer` records one observation per action attempt
  (optionally per state features, ``by=("region",)``), in memory and, with
  ``path=``, as JSON lines, and with ``store=``, in a LangGraph ``BaseStore``
  that :func:`load_observations` reads back (#253).
  :func:`observations_from_langsmith` reads the same observations from the
  action runs a :class:`~langgoap.tracing.langsmith.LangSmithTracer` sent.  What an attempt *costs* is an explicit,
  measured metric (``cost="duration_ms"``, the delta of a world-state key
  such as ``"total_cost_usd"``, or a callable): never the declared cost,
  which would only feed the planner its own guess back;
* :func:`build_snapshot` (or :meth:`CalibrationTracer.snapshot`) aggregates
  observations into a :class:`CalibrationSnapshot`: frozen, versioned by a
  hash of its planning-relevant content, chained to the snapshot it
  replaces, and diffable against it;
* :meth:`CalibrationSnapshot.apply_costs` returns the actions with measured
  costs (a frozen per-feature cost function when ``by`` is set), and
  :meth:`CalibrationSnapshot.transition_model` an
  :class:`EmpiricalTransitionModel` for MCTS.

Snapshots, never live updates, keep planning reproducible: a run planned
with snapshot ``v`` plans the same way tomorrow.  ``langgoap calibrate``
builds one from observation files and prints the diff against the previous
snapshot, from observation files or a store.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import random
import threading
import uuid
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeGuard, Union

from langgraph.store.base import BaseStore, GetOp

from langgoap.actions import ActionSpec
from langgoap.changepoint import STREAMS, ChangeWatch
from langgoap.graph.state import ActionResult
from langgoap.planner.transitions import DivergencePolicy
from langgoap.tracing._context import current_thread_id
from langgoap.tracing.null import NullTracer
from langgoap.types import FailureKind

__all__ = [
    "ActionStats",
    "CalibrationDiff",
    "CalibrationSnapshot",
    "CalibrationTracer",
    "CostMetric",
    "DURATION_MS",
    "DEFAULT_NAMESPACE",
    "EmpiricalTransitionModel",
    "aload_observations",
    "build_snapshot",
    "load_observations",
    "observations_from_langsmith",
]

#: The failure rate above which ``account_for_failures`` stops inflating a
#: cost further (an action that always fails would cost infinity).
_MAX_FAILURE_RATE = 0.99

#: The cost metric that records how long each attempt's ``execute`` ran
#: (:attr:`langgoap.ActionResult.duration_ms`).
DURATION_MS = "duration_ms"

#: What an attempt costs: :data:`DURATION_MS`, the name of a numeric
#: world-state key whose change over the attempt is its cost (for example
#: ``"total_cost_usd"`` or ``"total_tokens"``, which
#: :class:`~langgoap.callbacks.CostAccumulator` keeps), or a callable
#: ``(record, state_before) -> float | None`` given the attempt's
#: :class:`~langgoap.ActionResult` and the world state it started in.
CostMetric = Union[str, Callable[[ActionResult, Mapping[str, Any]], Union[float, None]]]

logger = logging.getLogger(__name__)


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _freeze(value: Any) -> Any:
    """Undo JSON's tuple-to-list conversion, recursively, so values stay hashable."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, dict):
        return {k: _freeze(v) for k, v in value.items()}
    return value


def _context_values(context: Mapping[str, Any], by: Sequence[str]) -> tuple[Any, ...]:
    return tuple(_freeze(context.get(k)) for k in by)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile of an already sorted, non-empty sequence."""
    rank = max(1, math.ceil(q * len(sorted_values)))
    return sorted_values[rank - 1]


@dataclass(frozen=True)
class ActionStats:
    """What the observations say about one action (in one feature context).

    Attributes:
        attempts: Attempts observed.
        failures: Attempts that failed.
        mean_cost: Mean measured cost per attempt, failed attempts
            included (a failure spends time and tokens too), over the
            attempts the snapshot's cost metric produced a value for;
            ``None`` when it produced none or the snapshot has no metric.
        mean_duration_ms: Mean wall-clock duration, when the tracer timed
            the attempts (descriptive: not part of the version).
        p50_duration_ms: Median duration.
        p95_duration_ms: 95th percentile duration.
        outcome_counts: ``(canonical JSON of the effect keys' values after
            a success, count)``, most frequent first.
    """

    attempts: int
    failures: int
    mean_cost: float | None
    mean_duration_ms: float | None = None
    p50_duration_ms: float | None = None
    p95_duration_ms: float | None = None
    outcome_counts: tuple[tuple[str, int], ...] = ()

    @property
    def failure_rate(self) -> float:
        return self.failures / self.attempts if self.attempts else 0.0

    @property
    def outcomes(self) -> list[tuple[dict[str, Any], int]]:
        """The observed outcomes as ``(effect values, count)``."""
        return [(_freeze(json.loads(o)), n) for o, n in self.outcome_counts]

    def planning_content(self) -> dict[str, Any]:
        """The fields that change how a planner would use these statistics."""
        return {
            "attempts": self.attempts,
            "failures": self.failures,
            "mean_cost": self.mean_cost,
            "outcomes": [list(o) for o in self.outcome_counts],
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.planning_content(),
            "mean_duration_ms": self.mean_duration_ms,
            "p50_duration_ms": self.p50_duration_ms,
            "p95_duration_ms": self.p95_duration_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionStats:
        return cls(
            attempts=int(data["attempts"]),
            failures=int(data["failures"]),
            mean_cost=data.get("mean_cost"),
            mean_duration_ms=data.get("mean_duration_ms"),
            p50_duration_ms=data.get("p50_duration_ms"),
            p95_duration_ms=data.get("p95_duration_ms"),
            outcome_counts=tuple((str(o), int(n)) for o, n in data.get("outcomes", ())),
        )

    @classmethod
    def of(
        cls,
        observations: Sequence[Mapping[str, Any]],
        *,
        with_cost: bool = True,
        since: Mapping[str, datetime] | None = None,
    ) -> ActionStats:
        """Aggregate observations of one action.

        ``with_cost=False`` ignores recorded costs (a snapshot without a
        cost metric has no costs).  ``since`` maps a stream
        (``"failure"``, ``"cost"`` or ``"duration_ms"``) to the moment its
        statistics start: attempts, failures and outcomes follow
        ``"failure"``, the mean cost ``"cost"``, durations
        ``"duration_ms"``.
        """
        cuts = since or {}
        tried = _window(observations, cuts.get("failure"))
        failures = sum(1 for o in tried if not o.get("success"))
        costs = (
            [
                float(o["cost"])
                for o in _window(observations, cuts.get("cost"))
                if o.get("cost") is not None
            ]
            if with_cost
            else []
        )
        durations = sorted(
            float(o["duration_ms"])
            for o in _window(observations, cuts.get("duration_ms"))
            if o.get("duration_ms") is not None
        )
        outcomes = Counter(
            _canonical(o["outcome"])
            for o in tried
            if o.get("success") and o.get("outcome") is not None
        )
        return cls(
            attempts=len(tried),
            failures=failures,
            # fsum: the mean, and with it the version, must not depend on
            # the order the observations were read in.
            mean_cost=math.fsum(costs) / len(costs) if costs else None,
            mean_duration_ms=sum(durations) / len(durations) if durations else None,
            p50_duration_ms=_percentile(durations, 0.5) if durations else None,
            p95_duration_ms=_percentile(durations, 0.95) if durations else None,
            outcome_counts=tuple(
                sorted(outcomes.items(), key=lambda item: (-item[1], item[0]))
            ),
        )


@dataclass(frozen=True)
class CalibrationDiff:
    """How a snapshot differs from the previous one.

    Attributes:
        added: Actions observed now but not before.
        removed: Actions observed before but not now.
        changed: Action-wide statistics that changed, ``{action: {field:
            (old, new)}}``.
        contexts_added: Per-feature contexts (labelled ``action [key=value,
            ...]``) observed now but not before.
        contexts_removed: Contexts observed before but not now.
        contexts_changed: Per-context statistics that changed.
        settings: Changes of ``by`` or ``cost_metric``, ``{name: (old, new)}``.
    """

    added: list[str]
    removed: list[str]
    changed: dict[str, dict[str, tuple[Any, Any]]]
    contexts_added: list[str] = field(default_factory=list)
    contexts_removed: list[str] = field(default_factory=list)
    contexts_changed: dict[str, dict[str, tuple[Any, Any]]] = field(
        default_factory=dict
    )
    settings: dict[str, tuple[Any, Any]] = field(default_factory=dict)

    @property
    def is_empty(self) -> bool:
        return not (
            self.added
            or self.removed
            or self.changed
            or self.contexts_added
            or self.contexts_removed
            or self.contexts_changed
            or self.settings
        )

    def to_markdown(self) -> str:
        lines = ["# Calibration diff", ""]
        if self.is_empty:
            return "\n".join(lines + ["No change.", ""])
        for setting, (old, new) in self.settings.items():
            lines.append(f"- {setting}: {old!r} -> {new!r}")
        for name in self.added:
            lines.append(f"- `{name}`: new")
        for name in self.removed:
            lines.append(f"- `{name}`: no longer observed")
        for name, fields in self.changed.items():
            lines.append(f"- `{name}`: {_describe(fields)}")
        for label in self.contexts_added:
            lines.append(f"- `{label}`: new")
        for label in self.contexts_removed:
            lines.append(f"- `{label}`: no longer observed")
        for label, fields in self.contexts_changed.items():
            lines.append(f"- `{label}`: {_describe(fields)}")
        return "\n".join(lines) + "\n"


def _describe(fields: Mapping[str, tuple[Any, Any]]) -> str:
    return ", ".join(f"{k} {old!r} -> {new!r}" for k, (old, new) in fields.items())


def _stats_changes(new: ActionStats, old: ActionStats) -> dict[str, tuple[Any, Any]]:
    fields: dict[str, tuple[Any, Any]] = {}
    for attr in ("attempts", "failures", "mean_cost", "mean_duration_ms"):
        if getattr(new, attr) != getattr(old, attr):
            fields[attr] = (getattr(old, attr), getattr(new, attr))
    if round(new.failure_rate, 4) != round(old.failure_rate, 4):
        fields["failure_rate"] = (
            round(old.failure_rate, 4),
            round(new.failure_rate, 4),
        )
    if new.outcome_counts != old.outcome_counts:
        fields["outcomes"] = (old.outcomes, new.outcomes)
    return fields


_ContextKey = tuple[str, tuple[Any, ...]]


def _context_sort_key(key: _ContextKey) -> str:
    """A total order over context keys whatever their values' types."""
    return _canonical([key[0], list(key[1])])


@dataclass(frozen=True)
class CalibrationSnapshot:
    """A frozen, versioned aggregate of action observations.

    Attributes:
        version: Hash of the planning-relevant content (attempts, failures,
            costs, outcomes, ``by``, ``cost_metric``): equal data, equal
            version.
        parent_version: The version of the snapshot this one replaces.
        by: The state features statistics are also kept per.
        actions: Action-wide statistics, by action name.
        contexts: Statistics per ``(action, values of by)``.
        cost_metric: The name of the metric the costs measure
            (``"duration_ms"``, a world-state key, or a callable's name);
            ``None`` when no cost was recorded.
        created_at: When it was built (ISO 8601, not compared).
    """

    version: str
    parent_version: str | None
    by: tuple[str, ...]
    actions: Mapping[str, ActionStats]
    contexts: Mapping[_ContextKey, ActionStats]
    cost_metric: str | None = None
    created_at: str = field(default="", compare=False)

    def stats(
        self, action: str, context: Mapping[str, Any] | None = None
    ) -> ActionStats:
        """The statistics for *action* in *context*, else action-wide.

        Raises:
            KeyError: The action was never observed.
        """
        if action not in self.actions:
            raise KeyError(f"no observations of {action!r} in this snapshot")
        if context is not None and self.by:
            key = (action, _context_values(context, self.by))
            if key in self.contexts:
                return self.contexts[key]
        return self.actions[action]

    def context_label(self, key: _ContextKey) -> str:
        """``action [key=value, ...]`` for a key of :attr:`contexts`."""
        name, values = key
        pairs = ", ".join(f"{k}={v!r}" for k, v in zip(self.by, values))
        return f"{name} [{pairs}]"

    # -- planner inputs ---------------------------------------------------

    def cost_table(self) -> dict[str, float]:
        """Measured mean cost per attempt, per action (actions with none omitted)."""
        return {
            name: s.mean_cost
            for name, s in self.actions.items()
            if s.mean_cost is not None
        }

    def apply_costs(
        self, actions: Iterable[ActionSpec], *, account_for_failures: bool = False
    ) -> list[ActionSpec]:
        """*actions* with their measured costs.

        The cost is the mean measured cost per attempt, failed attempts
        included.  ``account_for_failures`` turns it into the expected
        cost per *success*: with independent retries an action succeeding
        with probability ``p`` takes ``1 / p`` attempts on average, so the
        cost is divided by ``1 - failure rate`` (the rate capped at 0.99,
        so an action that never succeeded costs 100 times its mean attempt
        instead of infinity).  With ``by``, an action observed in several
        contexts gets a frozen cost function over those keys, falling back
        to its action-wide cost.

        An action the snapshot never saw keeps its declared cost; so does
        one the metric never produced a value for, with a warning.  The
        calibrated costs are in the metric's unit (milliseconds, dollars,
        tokens), so calibrate every action a plan compares, or declare the
        others in the same unit.

        Raises:
            ValueError: The snapshot has no cost metric, so it says nothing
                about costs.
        """
        if self.cost_metric is None:
            raise ValueError(
                "this snapshot recorded no cost metric, so it has no costs to "
                "apply: record one with CalibrationTracer(cost='duration_ms' or "
                "a world-state key such as 'total_cost_usd'), or pass "
                "cost_metric= to build_snapshot"
            )
        out = []
        unmeasured = []
        for action in actions:
            stats = self.actions.get(action.name)
            if stats is None:
                out.append(action)
                continue
            if stats.mean_cost is None:
                unmeasured.append(action.name)
                out.append(action)
                continue

            default = _expected_cost(stats, stats.mean_cost, account_for_failures)
            table = {
                values: _expected_cost(s, stats.mean_cost, account_for_failures)
                for (name, values), s in self.contexts.items()
                if name == action.name
            }
            if self.by and table:
                out.append(
                    dataclasses.replace(
                        action,
                        cost=_TableCost(self.by, table, default),
                        cost_keys=frozenset(self.by),
                    )
                )
            else:
                out.append(dataclasses.replace(action, cost=default, cost_keys=None))
        if unmeasured:
            logger.warning(
                "calibration snapshot %s has no %r measurement for %s: "
                "keeping the declared cost",
                self.version,
                self.cost_metric,
                ", ".join(sorted(unmeasured)),
            )
        return out

    def transition_model(self) -> EmpiricalTransitionModel:
        """An MCTS transition model that samples the observed outcomes."""
        return EmpiricalTransitionModel(self)

    # -- comparison, persistence --------------------------------------------

    def diff(self, previous: CalibrationSnapshot) -> CalibrationDiff:
        """What changed since *previous*: settings, actions and contexts."""
        settings: dict[str, tuple[Any, Any]] = {}
        if self.by != previous.by:
            settings["by"] = (list(previous.by), list(self.by))
        if self.cost_metric != previous.cost_metric:
            settings["cost_metric"] = (previous.cost_metric, self.cost_metric)

        added = sorted(set(self.actions) - set(previous.actions))
        removed = sorted(set(previous.actions) - set(self.actions))
        changed: dict[str, dict[str, tuple[Any, Any]]] = {}
        for name in sorted(set(self.actions) & set(previous.actions)):
            fields = _stats_changes(self.actions[name], previous.actions[name])
            if fields:
                changed[name] = fields

        new_keys, old_keys = set(self.contexts), set(previous.contexts)
        contexts_changed: dict[str, dict[str, tuple[Any, Any]]] = {}
        for key in sorted(new_keys & old_keys, key=_context_sort_key):
            fields = _stats_changes(self.contexts[key], previous.contexts[key])
            if fields:
                contexts_changed[self.context_label(key)] = fields
        return CalibrationDiff(
            added,
            removed,
            changed,
            contexts_added=[
                self.context_label(k)
                for k in sorted(new_keys - old_keys, key=_context_sort_key)
            ],
            contexts_removed=[
                previous.context_label(k)
                for k in sorted(old_keys - new_keys, key=_context_sort_key)
            ],
            contexts_changed=contexts_changed,
            settings=settings,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "parent_version": self.parent_version,
            "created_at": self.created_at,
            "by": list(self.by),
            "cost_metric": self.cost_metric,
            "actions": {name: s.to_dict() for name, s in self.actions.items()},
            "contexts": [
                {
                    "action": name,
                    "context": dict(zip(self.by, values)),
                    "stats": s.to_dict(),
                }
                for (name, values), s in self.contexts.items()
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CalibrationSnapshot:
        """Rebuild a snapshot; refuses one whose content no longer matches its version."""
        by = tuple(data.get("by") or ())
        cost_metric = data.get("cost_metric")
        actions = {n: ActionStats.from_dict(s) for n, s in data["actions"].items()}
        contexts = {
            (str(c["action"]), _context_values(c["context"], by)): (
                ActionStats.from_dict(c["stats"])
            )
            for c in data.get("contexts") or ()
        }
        version = _version(by, cost_metric, actions, contexts)
        if version != data["version"]:
            raise ValueError(
                f"snapshot content hashes to {version}, not its recorded version "
                f"{data['version']}: it was edited after it was built"
            )
        return cls(
            version=version,
            parent_version=data.get("parent_version"),
            by=by,
            actions=MappingProxyType(actions),
            contexts=MappingProxyType(contexts),
            cost_metric=cost_metric,
            created_at=str(data.get("created_at") or ""),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))

    @classmethod
    def load(cls, path: str | Path) -> CalibrationSnapshot:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_markdown(self) -> str:
        metric = f"`{self.cost_metric}`" if self.cost_metric else "none recorded"
        lines = [
            f"# Calibration snapshot {self.version}",
            "",
            f"Cost metric: {metric} (mean per attempt, failures included).",
            "",
            "| action | attempts | failure rate | mean cost | p50 ms | p95 ms |",
            "|---|---|---|---|---|---|",
        ]
        for name, s in sorted(self.actions.items()):
            lines.append(
                f"| {name} | {s.attempts} | {s.failure_rate:.0%} | "
                f"{_fmt(s.mean_cost)} | {_fmt(s.p50_duration_ms)} | "
                f"{_fmt(s.p95_duration_ms)} |"
            )
        return "\n".join(lines) + "\n"


def _expected_cost(stats: ActionStats, fallback: float, with_retries: bool) -> float:
    """Mean cost per attempt (else *fallback*), per success if asked."""
    cost = stats.mean_cost if stats.mean_cost is not None else fallback
    if with_retries:
        cost /= 1.0 - min(stats.failure_rate, _MAX_FAILURE_RATE)
    return cost


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


@dataclass(frozen=True)
class _TableCost:
    """A frozen cost function: the measured cost for the action's context."""

    by: tuple[str, ...]
    table: Mapping[tuple[Any, ...], float]
    default: float

    def __call__(self, world_state: dict[str, Any]) -> float:
        return self.table.get(_context_values(world_state, self.by), self.default)


def _version(
    by: tuple[str, ...],
    cost_metric: str | None,
    actions: Mapping[str, ActionStats],
    contexts: Mapping[_ContextKey, ActionStats],
) -> str:
    content = {
        "by": list(by),
        "cost_metric": cost_metric,
        "actions": {n: s.planning_content() for n, s in sorted(actions.items())},
        # Sorted by canonical JSON: context values may mix types (``None``
        # from a run without the feature next to strings), which ``<``
        # cannot order.
        "contexts": [
            [key[0], list(key[1]), contexts[key].planning_content()]
            for key in sorted(contexts, key=_context_sort_key)
        ],
    }
    return hashlib.sha256(_canonical(content).encode()).hexdigest()[:12]


def _resolve_metric(
    observations: Sequence[Mapping[str, Any]], explicit: str | None
) -> str | None:
    recorded = {
        str(o["cost_metric"]) for o in observations if o.get("cost_metric") is not None
    }
    if len(recorded) > 1:
        raise ValueError(
            f"observations measure cost with different metrics {sorted(recorded)}: "
            "build one snapshot per metric"
        )
    if explicit is not None:
        if recorded and recorded != {explicit}:
            raise ValueError(
                f"observations measure cost as {recorded.pop()!r}, not {explicit!r}"
            )
        return explicit
    return recorded.pop() if recorded else None


def build_snapshot(
    observations: Iterable[Mapping[str, Any]],
    *,
    by: Sequence[str] = (),
    previous: CalibrationSnapshot | None = None,
    cost_metric: str | None = None,
    since: Mapping[tuple[str, str], datetime | str] | None = None,
) -> CalibrationSnapshot:
    """Aggregate observations (as :class:`CalibrationTracer` records them).

    Each observation is a mapping with ``action``, ``success`` and,
    optionally, ``cost``, ``cost_metric``, ``duration_ms``, ``context``
    (values of the ``by`` keys), ``outcome`` (the effect keys' values
    after a success) and ``recorded_at``.

    ``cost_metric`` names what ``cost`` measures; by default it is the one
    the observations record.  Without either, costs are ignored and the
    snapshot has none.

    ``since`` gives one stream of one action a window of its own:
    ``{(action, stream): moment}`` keeps only that stream's observations
    recorded at or after *moment*, for the action-wide statistics and every
    context.  The streams are ``"failure"`` (attempts, failures and
    outcomes), ``"cost"`` and ``"duration_ms"``.  After a price change,
    the costs then start at the change while the failure record keeps its
    whole history; :meth:`~langgoap.changepoint.ChangeWatch.since` gives
    the windows its alerts imply.  An action (or context) with nothing in
    any of its windows is left out, as if never observed.

    Raises:
        ValueError: The observations record several cost metrics, or one
            other than ``cost_metric``; a window names an unknown stream or
            a moment without a time zone; or an observation of a windowed
            action has no ``recorded_at``.
    """
    obs_list = list(observations)
    metric = _resolve_metric(obs_list, cost_metric)
    windows = _windows(since)
    for obs in obs_list:
        if str(obs["action"]) in windows and not obs.get("recorded_at"):
            raise ValueError(
                f"an observation of {obs['action']!r} has no recorded_at, so it "
                "cannot be placed in a since= window"
            )
    by_keys = tuple(by)
    per_action: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    per_context: dict[_ContextKey, list[Mapping[str, Any]]] = defaultdict(list)
    for obs in obs_list:
        name = str(obs["action"])
        per_action[name].append(obs)
        if by_keys:
            context = obs.get("context") or {}
            if not isinstance(context, Mapping):
                raise ValueError(
                    f"an observation of {name!r} has a context that is not a "
                    f"mapping: {context!r}"
                )
            per_context[(name, _context_values(context, by_keys))].append(obs)
    with_cost = metric is not None
    actions = {
        name: ActionStats.of(obs, with_cost=with_cost, since=windows.get(name))
        for name, obs in sorted(per_action.items())
        if _in_some_window(obs, windows.get(name))
    }
    contexts = {
        key: ActionStats.of(obs, with_cost=with_cost, since=windows.get(key[0]))
        for key, obs in per_context.items()
        if _in_some_window(obs, windows.get(key[0]))
    }
    return CalibrationSnapshot(
        version=_version(by_keys, metric, actions, contexts),
        parent_version=previous.version if previous is not None else None,
        by=by_keys,
        actions=MappingProxyType(actions),
        contexts=MappingProxyType(contexts),
        cost_metric=metric,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


class EmpiricalTransitionModel:
    """Sample an action's outcome from what was observed (for MCTS rollouts).

    ``expected`` is the declared effects, so A*, CSP and tree expansion are
    unchanged.  ``sample`` draws among the observed outcomes in proportion
    to how often each was seen, with a failure drawn as no change at all;
    an action the snapshot never saw samples its declared effects.  With
    ``by`` set, the statistics of the state's context are used when there
    are any.
    """

    divergence_policy: DivergencePolicy | None = None

    def __init__(self, snapshot: CalibrationSnapshot) -> None:
        self.snapshot = snapshot

    def expected(
        self, state: Mapping[str, Any], action: ActionSpec
    ) -> Mapping[str, Any]:
        return action.get_effects(dict(state))

    def sample(
        self, state: Mapping[str, Any], action: ActionSpec, rng: random.Random
    ) -> Mapping[str, Any]:
        if action.name not in self.snapshot.actions:
            return action.get_effects(dict(state))
        stats = self.snapshot.stats(action.name, state)
        weighted = [(o, n) for o, n in stats.outcomes] + [({}, stats.failures)]
        total = sum(n for _, n in weighted)
        if total == 0:
            return action.get_effects(dict(state))
        pick = rng.random() * total
        for outcome, count in weighted:
            pick -= count
            if pick < 0:
                return outcome
        return weighted[-1][0]


def _metric_name(cost: CostMetric | None, cost_name: str | None) -> str | None:
    if cost is None:
        if cost_name is not None:
            raise ValueError("cost_name= names a cost metric: pass cost= as well")
        return None
    if isinstance(cost, str):
        if cost_name is not None and cost_name != cost:
            raise ValueError(
                f"cost={cost!r} is its own name; cost_name= is for callables"
            )
        return cost
    if not callable(cost):
        raise TypeError(
            "cost must be 'duration_ms', a world-state key or a callable, "
            f"got {type(cost).__name__}"
        )
    if cost_name is not None:
        return cost_name
    return str(getattr(cost, "__qualname__", None) or type(cost).__qualname__)


def _key_delta(
    key: str, before: Mapping[str, Any], after: Mapping[str, Any]
) -> float | None:
    """How much a numeric world-state key grew over the attempt.

    A key missing after the attempt, or not numeric, measures nothing
    (``None``); one absent before the attempt counts from zero, as
    accumulators such as :class:`~langgoap.callbacks.CostAccumulator` do.
    """
    end = after.get(key)
    start = before.get(key, 0)
    if not (_is_number(end) and _is_number(start)):
        return None
    return float(end) - float(start)


#: Failures decided before ``execute`` ran: they say nothing about the action.
_NOT_ATTEMPTED = frozenset({FailureKind.GUARD_DENIED, FailureKind.HUMAN_DENIED})

#: Where :class:`CalibrationTracer` keeps observations in a store by default.
DEFAULT_NAMESPACE: tuple[str, ...] = ("langgoap", "calibration")

#: Observation keys read per ``store.batch`` call.  langgraph-redis answers
#: the gets of one namespace with a single RediSearch query, which returns at
#: most ten documents and drops the rest without a word: more than ten keys a
#: call would lose observations there.
_READ_CHUNK = 10

#: Tries to add a writer to the registry before giving up (see
#: :meth:`CalibrationTracer._register`).
_REGISTER_TRIES = 5


def _measure(
    cost: CostMetric | None,
    record: Any,
    before: Mapping[str, Any],
    duration: float | None,
) -> float | None:
    if cost is None:
        return None
    if cost == DURATION_MS:
        return duration
    if isinstance(cost, str):
        return _key_delta(cost, before, record.state_after)
    value = cost(record, before)
    return None if value is None else float(value)


def _observation(
    record: Any,
    *,
    by: Sequence[str],
    cost: CostMetric | None,
    cost_name: str | None,
    thread_id: str | None,
    recorded_at: str,
) -> dict[str, Any] | None:
    """The observation of one attempt, or ``None`` when the action never ran."""
    if record.failure_kind in _NOT_ATTEMPTED:
        return None
    before = dict(record.state_before)
    duration = record.duration_ms
    outcome = None
    keys = getattr(record, "effect_keys", None)
    if record.success and keys is not None:
        after = record.state_after
        outcome = {
            key: after[key] if key in after else before.get(key) for key in sorted(keys)
        }
    return {
        "thread_id": thread_id,
        "action": record.action_name,
        "success": bool(record.success),
        "cost": _measure(cost, record, before, duration),
        "cost_metric": cost_name,
        "duration_ms": duration,
        "context": {k: before.get(k) for k in by},
        "outcome": outcome,
        "error": record.error,
        "recorded_at": recorded_at,
    }


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CalibrationTracer(NullTracer):
    """Record one observation per action attempt, for :func:`build_snapshot`.

    Safe to share between concurrent runs and the parallel executor: the
    bookkeeping and the file are guarded by a lock.

    Everything an observation needs is on the attempt's
    :class:`~langgoap.ActionResult`, so the tracer listens to
    ``on_action_complete`` alone: the state the attempt ran in and the one
    it left, ``duration_ms``, which the executor measures around
    ``execute`` itself, and ``effect_keys``, the action's declared keys the
    recorded ``outcome`` is made of (#233).  An approval's wait for the
    operator is therefore not part of an action's duration, and an attempt
    resumed in another process, by a fresh tracer that never heard
    ``on_action_start``, is recorded in full.  A record without
    ``effect_keys`` (built by hand) records ``outcome`` as ``None``.

    Args:
        by: State features to keep statistics per, read from the world state
            the attempt ran in.
        path: Append every observation to this JSON-lines file as well.
        max_observations: Keep at most this many in memory (oldest dropped).
        cost: What an attempt costs (see :data:`CostMetric`):
            ``"duration_ms"`` for the time its ``execute`` ran
            (:attr:`langgoap.ActionResult.duration_ms`), a world-state
            key for that key's growth over the attempt, a callable
            ``(record, state_before) -> float | None``, or ``None`` (the
            default) to record no cost.  Failed attempts are measured too.
            A guard or an operator turning the action down is not an
            attempt (the action never ran) and is not recorded.
        cost_name: The name a callable ``cost`` is recorded under (default:
            its ``__qualname__``).
        store: Write every observation to this LangGraph ``BaseStore`` as
            well, for :func:`load_observations`: the history a deployment
            already keeps, shared by every process that writes to it.
        namespace: Where in *store* (default :data:`DEFAULT_NAMESPACE`).
        watch: A :class:`~langgoap.changepoint.ChangeWatch` to hand every
            observation to, so a change in an action's failures, costs or
            durations raises an alert saying when it began (rebuild the
            snapshot from ``load_observations(store, since=alert.since)``).
            It is called outside the tracer's lock, so its ``on_change`` may
            call :meth:`snapshot`.

    In a store, each tracer writes its observations under keys of its own
    (``(*namespace, "obs", <writer>)``, numbered from zero), so recording an
    attempt is one ``put`` and concurrent writers never touch the same item.
    A registry item (``(*namespace)``, key ``"writers"``) lists the writers,
    so a reader needs only ``get`` (never ``search()``, which some stores
    serve only with an embedder, as for
    :class:`~langgoap.history.StoreExecutionHistory`).  A tracer adds itself
    to the registry once, on its first observation, and reads it back to
    confirm, since two processes starting together could each overwrite
    the other's entry.
    """

    def __init__(
        self,
        *,
        by: Sequence[str] = (),
        path: str | Path | None = None,
        max_observations: int = 100_000,
        cost: CostMetric | None = None,
        cost_name: str | None = None,
        store: BaseStore | None = None,
        namespace: Sequence[str] = DEFAULT_NAMESPACE,
        watch: ChangeWatch | None = None,
    ) -> None:
        self.by = tuple(by)
        self.watch = watch
        self.path = Path(path) if path is not None else None
        self.max_observations = max_observations
        self.cost = cost
        self.cost_name = _metric_name(cost, cost_name)
        self.store = store
        self.namespace = tuple(namespace)
        self.observations: deque[dict[str, Any]] = deque(maxlen=max_observations)
        self._lock = threading.Lock()
        self._writer = uuid.uuid4().hex
        self._next_key = 0
        self._registered = False

    def on_action_complete(self, result: Any) -> None:
        stored = self._record(result)
        if self.store is None or not stored:
            return
        if not self._registered:
            self._register()
        for key, value in stored:
            self.store.put(self._obs_namespace, key, value)

    async def aon_action_complete(self, result: Any) -> None:
        stored = self._record(result)
        if self.store is None or not stored:
            return
        if not self._registered:
            await self._aregister()
        for key, value in stored:
            await self.store.aput(self._obs_namespace, key, value)

    @property
    def _obs_namespace(self) -> tuple[str, ...]:
        return (*self.namespace, "obs", self._writer)

    def _record(self, result: Any) -> list[tuple[str, dict[str, Any]]]:
        """Observe *result*'s records; return those to store, with their keys."""
        records = result.get("execution_history") if isinstance(result, dict) else None
        thread = current_thread_id()
        stored: list[tuple[str, dict[str, Any]]] = []
        observed: list[dict[str, Any]] = []
        for record in records or ():
            observation = _observation(
                record,
                by=self.by,
                cost=self.cost,
                cost_name=self.cost_name,
                thread_id=thread,
                recorded_at=_now(),
            )
            if observation is None:
                continue
            line = _canonical(observation) + "\n"
            observed.append(observation)
            with self._lock:
                self.observations.append(observation)
                if self.path is not None:
                    with self.path.open("a", encoding="utf-8") as sink:
                        sink.write(line)
                if self.store is not None:
                    stored.append((_obs_key(self._next_key), {_OBS_FIELD: line}))
                    self._next_key += 1
        if self.watch is not None:
            for observation in observed:
                self.watch.observe(observation)
        return stored

    def _register(self) -> None:
        store = self.store
        assert store is not None
        for _ in range(_REGISTER_TRIES):
            writers = _writers(store.get(self.namespace, _REGISTRY_KEY))
            if self._writer in writers:
                self._registered = True
                return
            store.put(
                self.namespace, _REGISTRY_KEY, {"writers": [*writers, self._writer]}
            )
        self._warn_unregistered()

    async def _aregister(self) -> None:
        store = self.store
        assert store is not None
        for _ in range(_REGISTER_TRIES):
            writers = _writers(await store.aget(self.namespace, _REGISTRY_KEY))
            if self._writer in writers:
                self._registered = True
                return
            await store.aput(
                self.namespace, _REGISTRY_KEY, {"writers": [*writers, self._writer]}
            )
        self._warn_unregistered()

    def _warn_unregistered(self) -> None:
        # Tried again on the next observation; its observations are stored
        # all the same and become readable once the entry sticks.
        logger.warning(
            "CalibrationTracer could not add writer %s to the registry at %r "
            "after %d tries; will try again on the next observation",
            self._writer,
            self.namespace,
            _REGISTER_TRIES,
        )

    def snapshot(
        self, previous: CalibrationSnapshot | None = None
    ) -> CalibrationSnapshot:
        """A snapshot of everything observed so far."""
        with self._lock:
            observations = list(self.observations)
        return build_snapshot(
            observations, by=self.by, previous=previous, cost_metric=self.cost_name
        )

    def clear(self) -> None:
        """Forget the observations kept in memory (the file and store keep theirs)."""
        with self._lock:
            self.observations.clear()


#: The registry item, in the tracer's namespace, listing its writers.
_REGISTRY_KEY = "writers"

#: An observation is stored as its canonical JSON line (as in the
#: ``path=`` file), not as a JSON object: a store may not give a number back
#: exactly (RedisJSON keeps 16 significant digits), and a cost or outcome a
#: digit off would give the snapshot another version.
_OBS_FIELD = "observation"


def _obs_key(number: int) -> str:
    return f"{number:012d}"


def _writers(item: Any) -> list[str]:
    value = getattr(item, "value", None) if item is not None else None
    if not isinstance(value, Mapping):
        return []
    return [str(w) for w in value.get("writers", ())]


def _since(since: datetime | str | None) -> datetime | None:
    return None if since is None else _aware(since)


def _aware(since: datetime | str) -> datetime:
    moment = datetime.fromisoformat(since) if isinstance(since, str) else since
    if moment.tzinfo is None:
        raise ValueError(
            f"since={since!r} has no time zone; observations are recorded in UTC"
        )
    return moment


def _windows(
    since: Mapping[tuple[str, str], datetime | str] | None,
) -> dict[str, dict[str, datetime]]:
    """``{(action, stream): moment}`` as ``{action: {stream: moment}}``."""
    windows: dict[str, dict[str, datetime]] = defaultdict(dict)
    for (action, stream), moment in (since or {}).items():
        if stream not in STREAMS:
            raise ValueError(
                f"unknown stream {stream!r} in since=; choose from {', '.join(STREAMS)}"
            )
        windows[action][stream] = _aware(moment)
    return dict(windows)


def _window(
    observations: Sequence[Mapping[str, Any]], since: datetime | None
) -> Sequence[Mapping[str, Any]]:
    """*observations* recorded at or after *since* (all of them without)."""
    if since is None:
        return observations
    return [
        o for o in observations if datetime.fromisoformat(o["recorded_at"]) >= since
    ]


def _in_some_window(
    observations: Sequence[Mapping[str, Any]], windows: Mapping[str, datetime] | None
) -> bool:
    """Whether any observation falls in the window of at least one stream."""
    if not windows or set(STREAMS) - set(windows):
        return bool(observations)
    start = min(windows.values())
    return any(datetime.fromisoformat(o["recorded_at"]) >= start for o in observations)


def _keep(
    observations: list[dict[str, Any]], since: datetime | None
) -> list[dict[str, Any]]:
    """*observations* recorded at or after *since*, oldest first."""
    if since is not None:
        observations = [
            o
            for o in observations
            if o.get("recorded_at") is not None
            and datetime.fromisoformat(o["recorded_at"]) >= since
        ]
    return sorted(observations, key=lambda o: str(o.get("recorded_at") or ""))


def _chunk_ops(namespace: tuple[str, ...], start: int) -> list[GetOp]:
    return [GetOp(namespace, _obs_key(n)) for n in range(start, start + _READ_CHUNK)]


def _found(items: Sequence[Any]) -> list[dict[str, Any]]:
    return [json.loads(item.value[_OBS_FIELD]) for item in items if item is not None]


def load_observations(
    store: BaseStore,
    namespace: Sequence[str] = DEFAULT_NAMESPACE,
    *,
    since: datetime | str | None = None,
) -> list[dict[str, Any]]:
    """The observations :class:`CalibrationTracer` wrote to *store*, oldest first.

    Feed them to :func:`build_snapshot`.  Each writer's observations are
    read with ``store.batch`` of ``get`` operations, :data:`_READ_CHUNK` keys
    at a time, until a whole chunk comes back empty; so a write that failed
    leaves a gap the reader steps over.

    Args:
        store: The store the tracers wrote to.
        namespace: The tracers' ``namespace``.
        since: Keep only observations recorded at or after this time (a
            time-zone-aware ``datetime`` or ISO 8601 string).
    """
    ns = tuple(namespace)
    moment = _since(since)
    observations: list[dict[str, Any]] = []
    for writer in _writers(store.get(ns, _REGISTRY_KEY)):
        obs_ns = (*ns, "obs", writer)
        start = 0
        while True:
            found = _found(store.batch(_chunk_ops(obs_ns, start)))
            if not found:
                break
            observations.extend(found)
            start += _READ_CHUNK
    return _keep(observations, moment)


async def aload_observations(
    store: BaseStore,
    namespace: Sequence[str] = DEFAULT_NAMESPACE,
    *,
    since: datetime | str | None = None,
) -> list[dict[str, Any]]:
    """Async :func:`load_observations`."""
    ns = tuple(namespace)
    moment = _since(since)
    observations: list[dict[str, Any]] = []
    for writer in _writers(await store.aget(ns, _REGISTRY_KEY)):
        obs_ns = (*ns, "obs", writer)
        start = 0
        while True:
            found = _found(await store.abatch(_chunk_ops(obs_ns, start)))
            if not found:
                break
            observations.extend(found)
            start += _READ_CHUNK
    return _keep(observations, moment)


#: The name prefix of the action runs :class:`~langgoap.tracing.langsmith.LangSmithTracer` sends.
_LANGSMITH_ACTION_PREFIX = "goap_action:"


def observations_from_langsmith(
    client: Any,
    project_name: str,
    *,
    by: Sequence[str] = (),
    cost: CostMetric | None = None,
    cost_name: str | None = None,
    since: datetime | str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Observations from the action runs a ``LangSmithTracer`` sent to *project_name*.

    Each ``goap_action:<name>`` run carries the state the action started in
    (``inputs["state"]``) and the attempt's ``ActionResult`` (``outputs
    ["result"]``), so it gives the same observation
    :class:`CalibrationTracer` would have recorded, measured with the same
    *by*, *cost* and *cost_name*.  A run still open, or one sent before
    LangSmith action runs carried ``effect_keys``, records ``outcome`` as
    ``None``; runs a guard or an operator turned down are skipped.

    Args:
        client: A ``langsmith.Client``.
        project_name: The project the tracer sent runs to.
        since: Only runs started at or after this time.
        limit: At most this many runs.
    """
    moment = _since(since)
    metric = _metric_name(cost, cost_name)
    observations: list[dict[str, Any]] = []
    runs = client.list_runs(
        project_name=project_name, run_type="tool", start_time=moment, limit=limit
    )
    for run in runs:
        name = str(getattr(run, "name", "") or "")
        if not name.startswith(_LANGSMITH_ACTION_PREFIX):
            continue
        outputs = getattr(run, "outputs", None) or {}
        result = outputs.get("result")
        if not isinstance(result, Mapping):
            continue  # still running, or not an action run
        inputs = getattr(run, "inputs", None) or {}
        record = ActionResult(
            action_name=str(
                result.get("action_name") or name[len(_LANGSMITH_ACTION_PREFIX) :]
            ),
            success=bool(result.get("success")),
            state_before=dict(inputs.get("state") or {}),
            state_after=dict(result.get("state_after") or {}),
            error=result.get("error"),
            failure_kind=result.get("failure_kind"),
            duration_ms=result.get("duration_ms"),
            effect_keys=result.get("effect_keys"),
        )
        started = getattr(run, "start_time", None)
        if isinstance(started, datetime) and started.tzinfo is None:
            started = started.replace(tzinfo=timezone.utc)  # LangSmith reports UTC
        observation = _observation(
            record,
            by=tuple(by),
            cost=cost,
            cost_name=metric,
            thread_id=_run_thread_id(run),
            recorded_at=(
                started.isoformat() if isinstance(started, datetime) else _now()
            ),
        )
        if observation is not None:
            observations.append(observation)
    return _keep(observations, None)


def _run_thread_id(run: Any) -> str | None:
    metadata = (getattr(run, "extra", None) or {}).get("metadata") or {}
    thread = metadata.get("thread_id")
    return None if thread is None else str(thread)
