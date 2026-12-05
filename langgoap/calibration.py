"""Empirical calibration: frozen cost tables and transition models from real runs (#161).

Declared costs and effects are guesses.  Real runs say what each action
costs, how long it takes, how often it fails and what it actually does:

* :class:`CalibrationTracer` records one observation per action attempt
  (optionally per state features, ``by=("region",)``), in memory and, with
  ``path=``, as JSON lines;
* :func:`build_snapshot` (or :meth:`CalibrationTracer.snapshot`) aggregates
  observations into a :class:`CalibrationSnapshot`: frozen, versioned by a
  hash of its planning-relevant content, chained to the snapshot it
  replaces, and diffable against it;
* :meth:`CalibrationSnapshot.apply_costs` returns the actions with observed
  costs (a frozen per-feature cost function when ``by`` is set), and
  :meth:`CalibrationSnapshot.transition_model` an
  :class:`EmpiricalTransitionModel` for MCTS.

Snapshots, never live updates, keep planning reproducible: a run planned
with snapshot ``v`` plans the same way tomorrow.  ``langgoap calibrate``
builds one from observation files and prints the diff against the previous
snapshot.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Any

from langgoap.actions import ActionSpec
from langgoap.planner.transitions import DivergencePolicy
from langgoap.tracing._context import current_thread_id
from langgoap.tracing.null import NullTracer

__all__ = [
    "ActionStats",
    "CalibrationDiff",
    "CalibrationSnapshot",
    "CalibrationTracer",
    "EmpiricalTransitionModel",
    "build_snapshot",
]

#: The failure rate above which ``account_for_failures`` stops inflating a
#: cost further (an action that always fails would cost infinity).
_MAX_FAILURE_RATE = 0.99


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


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
        mean_cost: Mean realised cost of the successful attempts, if any
            recorded one.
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
        return [(json.loads(o), n) for o, n in self.outcome_counts]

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
    def of(cls, observations: Sequence[Mapping[str, Any]]) -> ActionStats:
        """Aggregate observations of one action."""
        failures = sum(1 for o in observations if not o.get("success"))
        costs = [
            float(o["cost"])
            for o in observations
            if o.get("success") and o.get("cost") is not None
        ]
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
    """How a snapshot differs from the previous one."""

    added: list[str]
    removed: list[str]
    changed: dict[str, dict[str, tuple[Any, Any]]]

    def to_markdown(self) -> str:
        lines = ["# Calibration diff", ""]
        if not (self.added or self.removed or self.changed):
            return "\n".join(lines + ["No change.", ""])
        for name in self.added:
            lines.append(f"- `{name}`: new")
        for name in self.removed:
            lines.append(f"- `{name}`: no longer observed")
        for name, fields in self.changed.items():
            parts = ", ".join(
                f"{k} {old!r} -> {new!r}" for k, (old, new) in fields.items()
            )
            lines.append(f"- `{name}`: {parts}")
        return "\n".join(lines) + "\n"


_ContextKey = tuple[str, tuple[Any, ...]]


@dataclass(frozen=True)
class CalibrationSnapshot:
    """A frozen, versioned aggregate of action observations.

    Attributes:
        version: Hash of the planning-relevant content (attempts, failures,
            costs, outcomes, ``by``): equal data, equal version.
        parent_version: The version of the snapshot this one replaces.
        by: The state features statistics are also kept per.
        actions: Action-wide statistics, by action name.
        contexts: Statistics per ``(action, values of by)``.
        created_at: When it was built (ISO 8601, not compared).
    """

    version: str
    parent_version: str | None
    by: tuple[str, ...]
    actions: Mapping[str, ActionStats]
    contexts: Mapping[_ContextKey, ActionStats]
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
            key = (action, tuple(context.get(k) for k in self.by))
            if key in self.contexts:
                return self.contexts[key]
        return self.actions[action]

    # -- planner inputs ---------------------------------------------------

    def cost_table(self) -> dict[str, float]:
        """Observed mean cost per action (actions with no costed success omitted)."""
        return {
            name: s.mean_cost
            for name, s in self.actions.items()
            if s.mean_cost is not None
        }

    def apply_costs(
        self, actions: Iterable[ActionSpec], *, account_for_failures: bool = False
    ) -> list[ActionSpec]:
        """*actions* with their observed costs.

        An action never observed (or never with a cost) keeps its own.
        With ``by``, an action observed in several contexts gets a frozen
        cost function over those keys, falling back to its action-wide
        cost.  ``account_for_failures`` divides each cost by ``1 - failure
        rate`` (the expected cost including retries), capped at a failure
        rate of 0.99.
        """
        out = []
        for action in actions:
            stats = self.actions.get(action.name)
            if stats is None or stats.mean_cost is None:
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
        return out

    def transition_model(self) -> EmpiricalTransitionModel:
        """An MCTS transition model that samples the observed outcomes."""
        return EmpiricalTransitionModel(self)

    # -- comparison, persistence --------------------------------------------

    def diff(self, previous: CalibrationSnapshot) -> CalibrationDiff:
        """What changed since *previous*, action by action."""
        added = sorted(set(self.actions) - set(previous.actions))
        removed = sorted(set(previous.actions) - set(self.actions))
        changed: dict[str, dict[str, tuple[Any, Any]]] = {}
        for name in sorted(set(self.actions) & set(previous.actions)):
            new, old = self.actions[name], previous.actions[name]
            fields = {}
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
            if fields:
                changed[name] = fields
        return CalibrationDiff(added, removed, changed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "parent_version": self.parent_version,
            "created_at": self.created_at,
            "by": list(self.by),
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
        actions = {n: ActionStats.from_dict(s) for n, s in data["actions"].items()}
        contexts = {
            (str(c["action"]), tuple(c["context"].get(k) for k in by)): (
                ActionStats.from_dict(c["stats"])
            )
            for c in data.get("contexts") or ()
        }
        version = _version(by, actions, contexts)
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
            created_at=str(data.get("created_at") or ""),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))

    @classmethod
    def load(cls, path: str | Path) -> CalibrationSnapshot:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_markdown(self) -> str:
        lines = [
            f"# Calibration snapshot {self.version}",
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
    """Observed mean cost (else *fallback*), divided by the success rate if asked."""
    cost = stats.mean_cost if stats.mean_cost is not None else fallback
    if with_retries:
        cost /= 1.0 - min(stats.failure_rate, _MAX_FAILURE_RATE)
    return cost


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:g}"


@dataclass(frozen=True)
class _TableCost:
    """A frozen cost function: the observed cost for the action's context."""

    by: tuple[str, ...]
    table: Mapping[tuple[Any, ...], float]
    default: float

    def __call__(self, world_state: dict[str, Any]) -> float:
        return self.table.get(tuple(world_state.get(k) for k in self.by), self.default)


def _version(
    by: tuple[str, ...],
    actions: Mapping[str, ActionStats],
    contexts: Mapping[_ContextKey, ActionStats],
) -> str:
    content = {
        "by": list(by),
        "actions": {n: s.planning_content() for n, s in sorted(actions.items())},
        "contexts": sorted(
            [n, list(v), s.planning_content()] for (n, v), s in contexts.items()
        ),
    }
    return hashlib.sha256(_canonical(content).encode()).hexdigest()[:12]


def build_snapshot(
    observations: Iterable[Mapping[str, Any]],
    *,
    by: Sequence[str] = (),
    previous: CalibrationSnapshot | None = None,
) -> CalibrationSnapshot:
    """Aggregate observations (as :class:`CalibrationTracer` records them).

    Each observation is a mapping with ``action``, ``success`` and,
    optionally, ``cost``, ``duration_ms``, ``context`` (values of the
    ``by`` keys) and ``outcome`` (the effect keys' values after a success).
    """
    by_keys = tuple(by)
    per_action: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    per_context: dict[_ContextKey, list[Mapping[str, Any]]] = defaultdict(list)
    for obs in observations:
        name = str(obs["action"])
        per_action[name].append(obs)
        if by_keys:
            context = obs.get("context") or {}
            per_context[(name, tuple(context.get(k) for k in by_keys))].append(obs)
    actions = {name: ActionStats.of(obs) for name, obs in sorted(per_action.items())}
    contexts = {key: ActionStats.of(obs) for key, obs in per_context.items()}
    return CalibrationSnapshot(
        version=_version(by_keys, actions, contexts),
        parent_version=previous.version if previous is not None else None,
        by=by_keys,
        actions=MappingProxyType(actions),
        contexts=MappingProxyType(contexts),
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


class CalibrationTracer(NullTracer):
    """Record one observation per action attempt, for :func:`build_snapshot`.

    Args:
        by: State features to keep statistics per, read from the world state
            when the attempt starts.
        path: Append every observation to this JSON-lines file as well.
        max_observations: Keep at most this many in memory (oldest dropped).
    """

    def __init__(
        self,
        *,
        by: Sequence[str] = (),
        path: str | Path | None = None,
        max_observations: int = 100_000,
    ) -> None:
        self.by = tuple(by)
        self.path = Path(path) if path is not None else None
        self.max_observations = max_observations
        self.observations: list[dict[str, Any]] = []
        self._started: dict[tuple[str | None, str], tuple[float, dict[str, Any]]] = {}
        self._specs: dict[str, ActionSpec] = {}

    def on_action_start(self, action: Any, state: Any) -> None:
        self._specs[action.name] = action
        world = dict(state or {})
        self._started[(current_thread_id(), action.name)] = (time.perf_counter(), world)

    def on_action_complete(self, result: Any) -> None:
        records = result.get("execution_history") if isinstance(result, dict) else None
        for record in records or ():
            self._observe(record)

    async def aon_action_start(self, action: Any, state: Any) -> None:
        self.on_action_start(action, state)

    async def aon_action_complete(self, result: Any) -> None:
        self.on_action_complete(result)

    def _observe(self, record: Any) -> None:
        thread = current_thread_id()
        started = self._started.pop((thread, record.action_name), None)
        before = started[1] if started is not None else dict(record.state_before)
        duration = (
            (time.perf_counter() - started[0]) * 1000 if started is not None else None
        )
        outcome = None
        spec = self._specs.get(record.action_name)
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
            "cost": record.cost,
            "duration_ms": duration,
            "context": {k: before.get(k) for k in self.by},
            "outcome": outcome,
            "error": record.error,
        }
        self.observations.append(observation)
        if len(self.observations) > self.max_observations:
            del self.observations[0]
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as sink:
                sink.write(_canonical(observation) + "\n")

    def snapshot(
        self, previous: CalibrationSnapshot | None = None
    ) -> CalibrationSnapshot:
        """A snapshot of everything observed so far."""
        return build_snapshot(self.observations, by=self.by, previous=previous)

    def clear(self) -> None:
        self.observations.clear()
        self._started.clear()
