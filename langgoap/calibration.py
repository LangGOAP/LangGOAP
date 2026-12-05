"""Empirical calibration: frozen cost tables and transition models from real runs (#161).

Declared costs and effects are guesses.  Real runs say what each action
costs, how long it takes, how often it fails and what it actually does:

* :class:`CalibrationTracer` records one observation per action attempt
  (optionally per state features, ``by=("region",)``), in memory and, with
  ``path=``, as JSON lines.  What an attempt *costs* is an explicit,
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
snapshot.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import logging
import math
import random
import threading
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any, TypeGuard, Union

from langgoap.actions import ActionSpec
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
    "EmpiricalTransitionModel",
    "build_snapshot",
]

#: The failure rate above which ``account_for_failures`` stops inflating a
#: cost further (an action that always fails would cost infinity).
_MAX_FAILURE_RATE = 0.99

#: The cost metric that records each attempt's measured wall-clock time.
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
        cls, observations: Sequence[Mapping[str, Any]], *, with_cost: bool = True
    ) -> ActionStats:
        """Aggregate observations of one action.

        ``with_cost=False`` ignores recorded costs (a snapshot without a
        cost metric has no costs).
        """
        failures = sum(1 for o in observations if not o.get("success"))
        costs = (
            [float(o["cost"]) for o in observations if o.get("cost") is not None]
            if with_cost
            else []
        )
        durations = sorted(
            float(o["duration_ms"])
            for o in observations
            if o.get("duration_ms") is not None
        )
        outcomes = Counter(
            _canonical(o["outcome"])
            for o in observations
            if o.get("success") and o.get("outcome") is not None
        )
        return cls(
            attempts=len(observations),
            failures=failures,
            mean_cost=sum(costs) / len(costs) if costs else None,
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
) -> CalibrationSnapshot:
    """Aggregate observations (as :class:`CalibrationTracer` records them).

    Each observation is a mapping with ``action``, ``success`` and,
    optionally, ``cost``, ``cost_metric``, ``duration_ms``, ``context``
    (values of the ``by`` keys) and ``outcome`` (the effect keys' values
    after a success).

    ``cost_metric`` names what ``cost`` measures; by default it is the one
    the observations record.  Without either, costs are ignored and the
    snapshot has none.

    Raises:
        ValueError: The observations record several cost metrics, or one
            other than ``cost_metric``.
    """
    obs_list = list(observations)
    metric = _resolve_metric(obs_list, cost_metric)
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
        name: ActionStats.of(obs, with_cost=with_cost)
        for name, obs in sorted(per_action.items())
    }
    contexts = {
        key: ActionStats.of(obs, with_cost=with_cost)
        for key, obs in per_context.items()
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


def _attempt_key(action_name: str) -> tuple[Any, ...]:
    """Identify an attempt between its start and completion hooks.

    Both hooks run in the same OS thread (sync) or task (async) of the same
    graph run, so this tells concurrent attempts of the same action apart
    even when the runs share no ``thread_id``.
    """
    try:
        task: int | None = id(asyncio.current_task())
    except RuntimeError:  # no running event loop: the sync path
        task = None
    return (current_thread_id(), threading.get_ident(), task, action_name)


#: Failures decided before ``execute`` ran: they say nothing about the action.
_NOT_ATTEMPTED = frozenset({FailureKind.GUARD_DENIED, FailureKind.HUMAN_DENIED})


class CalibrationTracer(NullTracer):
    """Record one observation per action attempt, for :func:`build_snapshot`.

    Safe to share between concurrent runs and the parallel executor: the
    bookkeeping and the file are guarded by a lock.

    Args:
        by: State features to keep statistics per, read from the world state
            when the attempt starts.
        path: Append every observation to this JSON-lines file as well.
        max_observations: Keep at most this many in memory (oldest dropped).
        cost: What an attempt costs (see :data:`CostMetric`):
            ``"duration_ms"`` for its measured wall-clock time, a world-state
            key for that key's growth over the attempt, a callable
            ``(record, state_before) -> float | None``, or ``None`` (the
            default) to record no cost.  Failed attempts are measured too.
            A guard or an operator turning the action down is not an
            attempt (the action never ran) and is not recorded.
        cost_name: The name a callable ``cost`` is recorded under (default:
            its ``__qualname__``).
    """

    def __init__(
        self,
        *,
        by: Sequence[str] = (),
        path: str | Path | None = None,
        max_observations: int = 100_000,
        cost: CostMetric | None = None,
        cost_name: str | None = None,
    ) -> None:
        self.by = tuple(by)
        self.path = Path(path) if path is not None else None
        self.max_observations = max_observations
        self.cost = cost
        self.cost_name = _metric_name(cost, cost_name)
        self.observations: deque[dict[str, Any]] = deque(maxlen=max_observations)
        self._started: dict[tuple[Any, ...], tuple[float, dict[str, Any]]] = {}
        self._specs: dict[str, ActionSpec] = {}
        self._lock = threading.Lock()

    def on_action_start(self, action: Any, state: Any) -> None:
        world = dict(state or {})
        key = _attempt_key(action.name)
        with self._lock:
            self._specs[action.name] = action
            self._started[key] = (time.perf_counter(), world)

    def on_action_complete(self, result: Any) -> None:
        records = result.get("execution_history") if isinstance(result, dict) else None
        for record in records or ():
            self._observe(record)

    async def aon_action_start(self, action: Any, state: Any) -> None:
        self.on_action_start(action, state)

    async def aon_action_complete(self, result: Any) -> None:
        self.on_action_complete(result)

    def _measure(
        self, record: Any, before: Mapping[str, Any], duration: float | None
    ) -> float | None:
        if self.cost is None:
            return None
        if self.cost == DURATION_MS:
            return duration
        if isinstance(self.cost, str):
            return _key_delta(self.cost, before, record.state_after)
        value = self.cost(record, before)
        return None if value is None else float(value)

    def _observe(self, record: Any) -> None:
        thread = current_thread_id()
        attempt = _attempt_key(record.action_name)
        with self._lock:
            started = self._started.pop(attempt, None)
            spec = self._specs.get(record.action_name)
        if record.failure_kind in _NOT_ATTEMPTED:
            return
        before = started[1] if started is not None else dict(record.state_before)
        duration = (
            (time.perf_counter() - started[0]) * 1000 if started is not None else None
        )
        outcome = None
        if record.success and spec is not None:
            after = record.state_after
            outcome = {
                key: after[key] if key in after else before.get(key)
                for key in sorted(spec.effect_key_set())
            }
        observation = {
            "thread_id": thread,
            "action": record.action_name,
            "success": bool(record.success),
            "cost": self._measure(record, before, duration),
            "cost_metric": self.cost_name,
            "duration_ms": duration,
            "context": {k: before.get(k) for k in self.by},
            "outcome": outcome,
            "error": record.error,
        }
        line = _canonical(observation) + "\n"
        with self._lock:
            self.observations.append(observation)
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as sink:
                    sink.write(line)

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
        with self._lock:
            self.observations.clear()
            self._started.clear()
