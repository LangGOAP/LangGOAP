"""What-if simulation through the real runtime (#272).

A team running an agent wants answers before production gives them: what a
supplier's 2.5x price rise does to the cost of a resolved request, what a
peak-season surcharge or a tool failing a third of the time does, or which
of two catalogs copes better.  The catalog plus a model of what each action
really does is a *digital twin* of the agent's workflow, and this module
runs it:

* :class:`Twin` is the ground truth the planner never sees: for each action,
  an :class:`ActionTruth` (failure rate, cost, latency, outcomes).  By
  default the declared world (never fails, costs what it declares, does what
  it declares); :meth:`Twin.from_snapshot` builds one from a
  :class:`~langgoap.calibration.CalibrationSnapshot` of real runs.
* :class:`Scenario` changes that world with deltas: :class:`PriceChange`,
  :class:`FailureRate`, :class:`Latency`, :class:`SetFact`,
  :class:`RandomFact`.  A price change is *unknown* by default (only what
  is paid changes) or ``known=True`` (also a world-state fact,
  ``price_factor.<action>``, that the planner's cost for that action reads
  through ``cost_keys``, as a sensor or a price feed would provide it).
* :class:`Policy` is what is being compared: catalog changes, graph
  options, and optionally recalibration from what the policy observed.
* :func:`simulate` / :func:`asimulate` run every scenario x policy x seed
  through a compiled :class:`~langgoap.GoapGraph`: planner, executor,
  observer, replanning, guards and termination policies all behave as in
  production; only the action bodies are simulated.  Draws use **common
  random numbers**: the same (seed, run, action, attempt) draws the same
  outcome under every scenario and policy, so differences between them are
  theirs, not chance's.
* :class:`SimulationReport` summarises cost per success (mean, p50, p95,
  CVaR), success rate and latency, compares two configurations with a
  paired bootstrap over seeds, and counts the plans chosen.
* :func:`price_break_even` finds the price at which the planner stops
  choosing an action.

Like :func:`~langgoap.fuzz.fuzz_domain`, waits and human approvals are
settled at once, so what is simulated is the planner's handling of the
world, not a person's response time.  Nothing here calls a model: the
twin's numbers stand in for the actions' work.
"""

from __future__ import annotations

import dataclasses
import math
import random
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Union

from langchain_core.runnables import RunnableConfig

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.graph.builder import GoapGraph
from langgoap.planner.strategy import AStarStrategy, PlanningStrategy
from langgoap.predicates import condition_met
from langgoap.state import PlanningState
from langgoap.tracing.multi import MultiTracer
from langgoap.tracing.null import NullTracer

if TYPE_CHECKING:
    from langgoap.calibration import CalibrationSnapshot

__all__ = [
    "ActionTruth",
    "BreakEven",
    "Comparison",
    "Delta",
    "FailureRate",
    "Latency",
    "Policy",
    "PriceChange",
    "RandomFact",
    "RunRecord",
    "SIMULATED_EPOCH",
    "Scenario",
    "SetFact",
    "SimulatedFailure",
    "SimulationReport",
    "SummaryRow",
    "Twin",
    "asimulate",
    "price_break_even",
    "simulate",
]

#: The world-state key a known price change sets for ``action``.
PRICE_FACTOR_KEY = "price_factor.{action}"

#: Where the simulated clock of observations' ``recorded_at`` starts.
SIMULATED_EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _simulated_time(run: int, attempt: int) -> str:
    """Run *run*'s *attempt*-th attempt on the simulated clock."""
    moment = SIMULATED_EPOCH + timedelta(minutes=run, seconds=attempt)
    return moment.isoformat()


class SimulatedFailure(RuntimeError):
    """What a simulated action raises when the twin draws a failure."""


# ---------------------------------------------------------------------------
# The twin
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActionTruth:
    """What really happens when an action runs.

    Attributes:
        failure_rate: Probability that an attempt fails (it is still paid
            for, and takes its latency).
        cost: What one attempt costs; ``None`` for the action's declared
            cost in the current state.
        latency_ms: How long one attempt takes (simulated, not slept).
        outcomes: ``(effects, weight)`` pairs a success draws from; empty
            for the action's declared effects.
    """

    failure_rate: float = 0.0
    cost: float | None = None
    latency_ms: float = 0.0
    outcomes: tuple[tuple[Mapping[str, Any], float], ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.failure_rate <= 1.0:
            raise ValueError(f"failure_rate must be in [0, 1], got {self.failure_rate}")
        if self.cost is not None and self.cost < 0:
            raise ValueError(f"cost must be >= 0, got {self.cost}")
        if self.latency_ms < 0:
            raise ValueError(f"latency_ms must be >= 0, got {self.latency_ms}")
        if any(weight < 0 for _, weight in self.outcomes):
            raise ValueError("outcome weights must be >= 0")


TruthSource = Union[ActionTruth, Callable[[Mapping[str, Any]], ActionTruth]]


class Twin:
    """The ground truth of a simulation, per action.

    An action's truth comes from, in order: ``truths`` (an
    :class:`ActionTruth`, or a function of the state returning one), the
    calibration snapshot (its statistics in the state's context, else
    action-wide), and otherwise the declared world: never fails, costs what
    it declares, does what it declares, takes no time.
    """

    def __init__(
        self,
        truths: Mapping[str, TruthSource] | None = None,
        *,
        snapshot: CalibrationSnapshot | None = None,
    ) -> None:
        self.truths: dict[str, TruthSource] = dict(truths or {})
        self.snapshot = snapshot

    @classmethod
    def from_snapshot(
        cls,
        snapshot: CalibrationSnapshot,
        truths: Mapping[str, TruthSource] | None = None,
    ) -> Twin:
        """A twin that replays what a calibration snapshot observed.

        Failure rate, mean cost per attempt, mean duration and the observed
        outcomes come from the snapshot (per context when it has one for the
        state); ``truths`` override actions.
        """
        return cls(truths, snapshot=snapshot)

    def truth(self, action: ActionSpec, state: Mapping[str, Any]) -> ActionTruth:
        source = self.truths.get(action.name)
        if source is not None:
            return source if isinstance(source, ActionTruth) else source(state)
        if self.snapshot is not None and action.name in self.snapshot.actions:
            stats = self.snapshot.stats(action.name, state)
            return ActionTruth(
                failure_rate=stats.failure_rate,
                cost=stats.mean_cost,
                latency_ms=stats.mean_duration_ms or 0.0,
                outcomes=tuple((o, float(n)) for o, n in stats.outcomes),
            )
        return ActionTruth()


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------


def _names(actions: str | Iterable[str]) -> frozenset[str]:
    return frozenset([actions] if isinstance(actions, str) else actions)


@dataclass(frozen=True)
class Delta:
    """A change to the simulated world, active for runs ``[start, end)``.

    ``when`` restricts it to states meeting those conditions (plain values
    or predicates, as in preconditions).
    """

    start: int = 0
    end: int | None = None
    when: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.start < 0:
            raise ValueError(f"start must be >= 0, got {self.start}")
        if self.end is not None and self.end <= self.start:
            raise ValueError(f"end ({self.end}) must be after start ({self.start})")

    def active(self, run: int, state: Mapping[str, Any]) -> bool:
        if run < self.start or (self.end is not None and run >= self.end):
            return False
        return all(condition_met(state, k, v) for k, v in self.when.items())

    def actions(self) -> frozenset[str]:
        """The actions this delta names (checked against the catalog)."""
        return frozenset()

    def facts(
        self, run: int, rng: random.Random, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        """World-state facts this delta sets at the start of *run*."""
        return {}

    def apply(
        self, truth: ActionTruth, action: str, state: Mapping[str, Any], run: int
    ) -> ActionTruth:
        """*truth* as this delta changes it for one attempt of *action*."""
        return truth


@dataclass(frozen=True)
class PriceChange(Delta):
    """Multiply what an action costs by ``factor``.

    ``known=False`` (the default): only what is paid changes; the planner
    keeps planning with the costs it has, as when a supplier raises prices
    without notice.  ``known=True``: the run also starts with the fact
    ``price_factor.<action> = factor`` in its world state, and the action's
    planning cost is multiplied by it (read through ``cost_keys``), as when
    the change is announced and entered, by a sensor or a price feed.
    """

    target: str | Iterable[str] = ""
    factor: float = 1.0
    known: bool = False

    def __init__(
        self,
        target: str | Iterable[str],
        factor: float,
        *,
        start: int = 0,
        end: int | None = None,
        when: Mapping[str, Any] | None = None,
        known: bool = False,
    ) -> None:
        object.__setattr__(self, "target", _names(target))
        object.__setattr__(self, "factor", float(factor))
        object.__setattr__(self, "known", known)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "when", dict(when or {}))
        Delta.__post_init__(self)
        if not self.factor > 0:
            raise ValueError(f"factor must be > 0, got {factor}")

    def actions(self) -> frozenset[str]:
        return frozenset(self.target)

    def facts(
        self, run: int, rng: random.Random, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        if not (self.known and self.active(run, state)):
            return {}
        return {
            PRICE_FACTOR_KEY.format(action=a): self.factor for a in sorted(self.target)
        }

    def apply(
        self, truth: ActionTruth, action: str, state: Mapping[str, Any], run: int
    ) -> ActionTruth:
        if action not in self.target or not self.active(run, state):
            return truth
        return dataclasses.replace(truth, cost=(truth.cost or 0.0) * self.factor)


@dataclass(frozen=True)
class FailureRate(Delta):
    """Set an action's failure rate (a tool degrading, an outage at 1.0)."""

    target: str | Iterable[str] = ""
    rate: float = 0.0

    def __init__(
        self,
        target: str | Iterable[str],
        rate: float,
        *,
        start: int = 0,
        end: int | None = None,
        when: Mapping[str, Any] | None = None,
    ) -> None:
        object.__setattr__(self, "target", _names(target))
        object.__setattr__(self, "rate", float(rate))
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "when", dict(when or {}))
        Delta.__post_init__(self)
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError(f"rate must be in [0, 1], got {rate}")

    def actions(self) -> frozenset[str]:
        return frozenset(self.target)

    def apply(
        self, truth: ActionTruth, action: str, state: Mapping[str, Any], run: int
    ) -> ActionTruth:
        if action not in self.target or not self.active(run, state):
            return truth
        return dataclasses.replace(truth, failure_rate=self.rate)


@dataclass(frozen=True)
class Latency(Delta):
    """Multiply an action's latency by ``factor`` and add ``add_ms``."""

    target: str | Iterable[str] = ""
    factor: float = 1.0
    add_ms: float = 0.0

    def __init__(
        self,
        target: str | Iterable[str],
        factor: float = 1.0,
        *,
        add_ms: float = 0.0,
        start: int = 0,
        end: int | None = None,
        when: Mapping[str, Any] | None = None,
    ) -> None:
        object.__setattr__(self, "target", _names(target))
        object.__setattr__(self, "factor", float(factor))
        object.__setattr__(self, "add_ms", float(add_ms))
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "when", dict(when or {}))
        Delta.__post_init__(self)
        if self.factor < 0 or self.add_ms < 0:
            raise ValueError("factor and add_ms must be >= 0")

    def actions(self) -> frozenset[str]:
        return frozenset(self.target)

    def apply(
        self, truth: ActionTruth, action: str, state: Mapping[str, Any], run: int
    ) -> ActionTruth:
        if action not in self.target or not self.active(run, state):
            return truth
        return dataclasses.replace(
            truth, latency_ms=truth.latency_ms * self.factor + self.add_ms
        )


@dataclass(frozen=True)
class SetFact(Delta):
    """Set a world-state fact for runs ``[start, end)`` (a peak season, a
    closed warehouse): what the planner and conditioned deltas see."""

    key: str = ""
    value: Any = None

    def __init__(
        self, key: str, value: Any, *, start: int = 0, end: int | None = None
    ) -> None:
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "when", {})
        Delta.__post_init__(self)

    def facts(
        self, run: int, rng: random.Random, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {self.key: self.value} if self.active(run, state) else {}


@dataclass(frozen=True)
class RandomFact(Delta):
    """Draw a world-state fact per run.

    ``choices`` a probability (the fact is ``True`` that often, else
    ``False``) or a mapping of values to weights.  The draw depends only on
    (seed, run, key), so every scenario and policy sees the same peaks.
    """

    key: str = ""
    choices: float | Mapping[Any, float] = 0.5

    def __init__(
        self,
        key: str,
        choices: float | Mapping[Any, float],
        *,
        start: int = 0,
        end: int | None = None,
    ) -> None:
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "when", {})
        Delta.__post_init__(self)
        if isinstance(choices, Mapping):
            if (
                not choices
                or any(w < 0 for w in choices.values())
                or not sum(choices.values()) > 0
            ):
                raise ValueError(
                    "choices must map values to non-negative weights, not all 0"
                )
            object.__setattr__(self, "choices", dict(choices))
        else:
            if not 0.0 <= float(choices) <= 1.0:
                raise ValueError(f"a probability must be in [0, 1], got {choices}")
            object.__setattr__(self, "choices", float(choices))

    def facts(
        self, run: int, rng: random.Random, state: Mapping[str, Any]
    ) -> dict[str, Any]:
        if not self.active(run, state):
            return {}
        if isinstance(self.choices, Mapping):
            values = list(self.choices)
            return {self.key: rng.choices(values, [self.choices[v] for v in values])[0]}
        return {self.key: rng.random() < self.choices}


@dataclass(frozen=True)
class Scenario:
    """A named set of deltas to the simulated world."""

    name: str
    deltas: Sequence[Delta] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "deltas", tuple(self.deltas))


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

Recalibrate = Callable[[list[ActionSpec], list[dict[str, Any]]], list[ActionSpec]]


@dataclass(frozen=True)
class Policy:
    """One configuration under comparison.

    Attributes:
        name: Its name in the report.
        prepare: Turns the catalog into this policy's (costs, actions).
        graph_kwargs: ``GoapGraph`` arguments (strategy, guards, termination
            policies, ``max_actions``, a tracer, ...).
        recalibrate_every: Every this many runs, call ``recalibrate``.
        recalibrate: ``(actions, observations) -> actions``.  Observations
            are what this policy saw so far in this seed, one per attempt,
            in the shape :func:`~langgoap.calibration.build_snapshot` takes
            (``action``, ``success``, ``cost`` with ``cost_metric``
            ``"simulated_cost"``, ``duration_ms``, ``context``, ``outcome``,
            plus ``run``), so ``build_snapshot(obs).apply_costs(actions)``
            is today's calibration.  ``recorded_at`` is a simulated clock
            (one minute per run from :data:`SIMULATED_EPOCH`, one second
            per attempt within it), so the same seed gives the same times
            and ``build_snapshot(since=...)`` windows and
            :meth:`~langgoap.changepoint.ChangeWatch.since` work as on
            recorded runs.
        calibrate_by: State keys recorded as each observation's ``context``.

    Under a *known* :class:`PriceChange`, observed costs already include the
    factor and the planner multiplies by it again; a recalibrating policy
    there should divide the factor back out of each observation's cost.
    """

    name: str
    prepare: Callable[[list[ActionSpec]], list[ActionSpec]] | None = None
    graph_kwargs: Mapping[str, Any] = field(default_factory=dict)
    recalibrate_every: int | None = None
    recalibrate: Recalibrate | None = None
    calibrate_by: Sequence[str] = ()

    def __post_init__(self) -> None:
        if (self.recalibrate_every is None) != (self.recalibrate is None):
            raise ValueError("recalibrate_every and recalibrate go together")
        if self.recalibrate_every is not None and self.recalibrate_every < 1:
            raise ValueError("recalibrate_every must be >= 1")
        object.__setattr__(self, "calibrate_by", tuple(self.calibrate_by))


# ---------------------------------------------------------------------------
# Records and the report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunRecord:
    """One simulated run."""

    scenario: str
    policy: str
    seed: int
    run: int
    success: bool
    status: str
    cost: float
    latency_ms: float
    attempts: int
    failures: int
    executed: tuple[str, ...]
    first_plan: tuple[str, ...] | None
    facts: Mapping[str, Any]


@dataclass(frozen=True)
class SummaryRow:
    """Aggregates for one (scenario, policy), over the selected runs."""

    scenario: str
    policy: str
    runs: int
    success_rate: float
    cost_per_success: float
    mean_cost: float
    p50_cost: float
    p95_cost: float
    cvar95_cost: float
    latency_p95_ms: float
    mean_attempts: float


@dataclass(frozen=True)
class Comparison:
    """``a - b`` on a metric, paired by seed, with a bootstrap interval."""

    metric: str
    difference: float
    low: float
    high: float
    seeds: int
    confidence: float


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return math.nan
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _cvar(values: Sequence[float], q: float) -> float:
    """Mean of the worst ``1 - q`` share of *values* (at least one)."""
    ordered = sorted(values, reverse=True)
    if not ordered:
        return math.nan
    tail = max(1, math.ceil((1.0 - q) * len(ordered)))
    return statistics.fmean(ordered[:tail])


#: The metrics :meth:`SimulationReport.compare` accepts.
METRICS = frozenset(
    {
        "success_rate",
        "cost_per_success",
        "mean_cost",
        "p50_cost",
        "p95_cost",
        "cvar95_cost",
        "latency_p95_ms",
        "mean_attempts",
    }
)


def _metrics(records: Sequence[RunRecord]) -> dict[str, float]:
    costs = [r.cost for r in records]
    wins = sum(r.success for r in records)
    return {
        "runs": float(len(records)),
        "success_rate": wins / len(records),
        "cost_per_success": math.fsum(costs) / wins if wins else math.inf,
        "mean_cost": statistics.fmean(costs),
        "p50_cost": _percentile(costs, 0.5),
        "p95_cost": _percentile(costs, 0.95),
        "cvar95_cost": _cvar(costs, 0.95),
        "latency_p95_ms": _percentile([r.latency_ms for r in records], 0.95),
        "mean_attempts": statistics.fmean(r.attempts for r in records),
    }


@dataclass(frozen=True)
class SimulationReport:
    """Every run of a simulation, and what to make of them."""

    records: tuple[RunRecord, ...]

    def select(
        self,
        *,
        scenario: str | None = None,
        policy: str | None = None,
        seed: int | None = None,
        runs: Iterable[int] | None = None,
    ) -> list[RunRecord]:
        """The records matching every given field (``runs``: a window)."""
        window = None if runs is None else set(runs)
        return [
            r
            for r in self.records
            if (scenario is None or r.scenario == scenario)
            and (policy is None or r.policy == policy)
            and (seed is None or r.seed == seed)
            and (window is None or r.run in window)
        ]

    def _pairs(self) -> list[tuple[str, str]]:
        return list(dict.fromkeys((r.scenario, r.policy) for r in self.records))

    def summary(self, *, runs: Iterable[int] | None = None) -> list[SummaryRow]:
        """One row per (scenario, policy), over all seeds and the window."""
        window = None if runs is None else list(runs)
        rows = []
        for scenario, policy in self._pairs():
            chosen = self.select(scenario=scenario, policy=policy, runs=window)
            if not chosen:
                continue
            m = _metrics(chosen)
            rows.append(
                SummaryRow(
                    scenario=scenario,
                    policy=policy,
                    runs=len(chosen),
                    success_rate=m["success_rate"],
                    cost_per_success=m["cost_per_success"],
                    mean_cost=m["mean_cost"],
                    p50_cost=m["p50_cost"],
                    p95_cost=m["p95_cost"],
                    cvar95_cost=m["cvar95_cost"],
                    latency_p95_ms=m["latency_p95_ms"],
                    mean_attempts=m["mean_attempts"],
                )
            )
        return rows

    def compare(
        self,
        a: tuple[str, str],
        b: tuple[str, str],
        *,
        metric: str = "cost_per_success",
        runs: Iterable[int] | None = None,
        confidence: float = 0.95,
        resamples: int = 10_000,
        seed: int | None = 0,
    ) -> Comparison:
        """``a - b`` on *metric*, per seed, with a percentile bootstrap.

        *a* and *b* are ``(scenario, policy)``.  Each seed's runs give one
        value per configuration; the difference is the mean over seeds of
        their per-seed differences, and the interval resamples seeds.
        Paired seeds share their random numbers, so the interval reflects
        the configurations, not luck.
        """
        if metric not in METRICS:
            raise ValueError(
                f"unknown metric {metric!r}; one of {', '.join(sorted(METRICS))}"
            )
        window = None if runs is None else list(runs)
        seeds = sorted({r.seed for r in self.records})
        diffs = []
        for s in seeds:
            ra = self.select(scenario=a[0], policy=a[1], seed=s, runs=window)
            rb = self.select(scenario=b[0], policy=b[1], seed=s, runs=window)
            if ra and rb:
                diffs.append(_metrics(ra)[metric] - _metrics(rb)[metric])
        if not diffs:
            raise ValueError(f"no seed has runs of both {a} and {b}")
        rng = random.Random(seed)
        means = sorted(
            statistics.fmean(rng.choice(diffs) for _ in diffs) for _ in range(resamples)
        )
        tail = (1.0 - confidence) / 2
        return Comparison(
            metric=metric,
            difference=statistics.fmean(diffs),
            low=_percentile(means, tail),
            high=_percentile(means, 1.0 - tail),
            seeds=len(diffs),
            confidence=confidence,
        )

    def plans(
        self,
        *,
        scenario: str | None = None,
        policy: str | None = None,
        runs: Iterable[int] | None = None,
    ) -> Counter[tuple[str, ...] | None]:
        """How often each first plan was chosen."""
        return Counter(
            r.first_plan
            for r in self.select(scenario=scenario, policy=policy, runs=runs)
        )

    def to_rows(self) -> list[dict[str, Any]]:
        """Plain dicts (one per run), for a DataFrame or CSV."""
        rows = []
        for r in self.records:
            row = dataclasses.asdict(r)
            row["executed"] = " > ".join(r.executed)
            row["first_plan"] = " > ".join(r.first_plan) if r.first_plan else None
            row["facts"] = dict(r.facts)
            rows.append(row)
        return rows

    def to_markdown(self, *, runs: Iterable[int] | None = None) -> str:
        lines = [
            "| scenario | policy | runs | success | cost/success | mean cost | "
            "p50 | p95 | CVaR95 | latency p95 ms |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in self.summary(runs=runs):
            lines.append(
                f"| {row.scenario} | {row.policy} | {row.runs} | "
                f"{row.success_rate:.1%} | {row.cost_per_success:.6g} | "
                f"{row.mean_cost:.6g} | {row.p50_cost:.6g} | {row.p95_cost:.6g} | "
                f"{row.cvar95_cost:.6g} | {row.latency_p95_ms:.6g} |"
            )
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

StartState = Union[Mapping[str, Any], Callable[[int, random.Random], Mapping[str, Any]]]


def _rng(*parts: Any) -> random.Random:
    # Seeding with a string is deterministic across processes (it is hashed
    # with SHA-512, not with the salted ``hash``).
    return random.Random("|".join(str(p) for p in parts))


class _Run:
    """What one run's simulated actions record."""

    def __init__(self, seed: int, run: int) -> None:
        self.seed = seed
        self.run = run
        self.counts: Counter[str] = Counter()
        self.attempts: list[tuple[str, bool, float, float]] = []
        self.observations: list[dict[str, Any]] = []
        self.first_plan: tuple[str, ...] | None = None


class _FirstPlan(NullTracer):
    def __init__(self, holder: list[_Run]) -> None:
        self.holder = holder

    def on_plan_complete(self, plan: Any, duration_ms: float) -> None:
        current = self.holder[0]
        if current.first_plan is None:
            current.first_plan = tuple(plan.action_names)

    async def aon_plan_complete(self, plan: Any, duration_ms: float) -> None:
        self.on_plan_complete(plan, duration_ms)


def _scaled(
    action: ActionSpec,
    factor: Callable[[dict[str, Any]], float],
    reads: frozenset[str] = frozenset(),
) -> ActionSpec:
    """*action* with its planning cost multiplied by ``factor(state)``.

    ``reads`` are the state keys ``factor`` reads; they join the action's
    ``cost_keys``, unless it had none declared for a cost function (it
    reads unknown keys, and stays that way).
    """

    def cost(world_state: dict[str, Any]) -> float:
        return action.get_cost(world_state) * factor(world_state)

    if action.cost_keys is None and callable(action.cost):
        keys = None
    else:
        keys = frozenset(action.cost_keys or ()) | reads
    return dataclasses.replace(action, cost=cost, cost_keys=keys)


def _known_price(action: ActionSpec) -> ActionSpec:
    """*action* with its planning cost multiplied by its price-factor fact."""
    key = PRICE_FACTOR_KEY.format(action=action.name)
    return _scaled(action, lambda ws: float(ws.get(key, 1.0)), frozenset({key}))


class _Simulation:
    """One (scenario, policy, seed): its graph, its runs, its observations."""

    def __init__(
        self,
        catalog: list[ActionSpec],
        goal: Any,
        start: StartState,
        twin: Twin,
        scenario: Scenario,
        policy: Policy,
        seed: int,
        max_actions: int,
    ) -> None:
        self.catalog = catalog
        self.goal = goal
        self.start = start
        self.twin = twin
        self.scenario = scenario
        self.policy = policy
        self.seed = seed
        self.max_actions = max_actions
        self.originals = {a.name: a for a in catalog}
        self.priced = frozenset(
            name
            for d in scenario.deltas
            if isinstance(d, PriceChange) and d.known
            for name in d.target
        )
        self.current: list[_Run] = [_Run(seed, -1)]
        self.observations: list[dict[str, Any]] = []
        self.actions = (
            policy.prepare(list(catalog)) if policy.prepare else list(catalog)
        )
        self.graph = self._graph()

    def _graph(self) -> GoapGraph:
        actions = [
            self._simulated(_known_price(a) if a.name in self.priced else a)
            for a in self.actions
        ]
        kwargs = {"max_actions": self.max_actions, **dict(self.policy.graph_kwargs)}
        tap = _FirstPlan(self.current)
        user = kwargs.pop("tracer", None)
        kwargs["tracer"] = MultiTracer([user, tap]) if user is not None else tap
        return GoapGraph(actions, **kwargs)

    def _simulated(self, action: ActionSpec) -> ActionSpec:
        original = self.originals.get(action.name, action)
        twin, deltas, current = self.twin, self.scenario.deltas, self.current
        by = self.policy.calibrate_by

        def execute(world_state: dict[str, Any]) -> dict[str, Any]:
            run = current[0]
            k = run.counts[action.name]
            run.counts[action.name] += 1
            rng = _rng(run.seed, run.run, action.name, k)
            state = dict(world_state)
            truth = twin.truth(original, state)
            if truth.cost is None:
                truth = dataclasses.replace(truth, cost=original.get_cost(state))
            for delta in deltas:
                truth = delta.apply(truth, action.name, state, run.run)
            failed = rng.random() < truth.failure_rate
            cost = float(truth.cost or 0.0)
            if failed:
                effects: dict[str, Any] = {}
            elif truth.outcomes:
                values = [dict(o) for o, _ in truth.outcomes]
                effects = rng.choices(values, [w for _, w in truth.outcomes])[0]
            else:
                effects = dict(original.get_effects(state))
            recorded_at = _simulated_time(run.run, len(run.attempts))
            run.attempts.append((action.name, not failed, cost, truth.latency_ms))
            run.observations.append(
                {
                    "action": action.name,
                    "success": not failed,
                    "cost": cost,
                    "cost_metric": "simulated_cost",
                    "duration_ms": truth.latency_ms,
                    "context": {key: state.get(key) for key in by},
                    "outcome": effects if not failed else None,
                    "run": run.run,
                    "recorded_at": recorded_at,
                }
            )
            if failed:
                raise SimulatedFailure(f"{action.name} failed (simulated)")
            return effects

        execute.__name__ = action.name
        return dataclasses.replace(
            action,
            execute=execute,
            aexecute=None,
            is_wait=False,
            on_resume=None,
            wait_payload=None,
            require_human_approval=False,
        )

    def begin(self, run: int) -> tuple[dict[str, Any], dict[str, Any], RunnableConfig]:
        """Recalibrate if due; the run's start state, facts and config."""
        policy = self.policy
        if (
            policy.recalibrate is not None
            and policy.recalibrate_every
            and run > 0
            and run % policy.recalibrate_every == 0
        ):
            self.actions = list(
                policy.recalibrate(list(self.actions), list(self.observations))
            )
            self.graph = self._graph()
        state = dict(
            self.start(run, _rng(self.seed, run, "start"))
            if callable(self.start)
            else self.start
        )
        facts: dict[str, Any] = {}
        for delta in self.scenario.deltas:
            key = getattr(delta, "key", type(delta).__name__)
            facts.update(
                delta.facts(run, _rng(self.seed, run, "fact", key), {**state, **facts})
            )
        state.update(facts)
        self.current[0] = _Run(self.seed, run)
        thread = f"sim-{self.scenario.name}-{policy.name}-{self.seed}-{run}"
        config: RunnableConfig = {"configurable": {"thread_id": thread}}
        return state, facts, config

    def finish(
        self, run: int, facts: dict[str, Any], result: Mapping[str, Any]
    ) -> RunRecord:
        current = self.current[0]
        self.observations.extend(current.observations)
        status = str(result.get("status"))
        return RunRecord(
            scenario=self.scenario.name,
            policy=self.policy.name,
            seed=self.seed,
            run=run,
            success=status == "goal_achieved",
            status=status,
            cost=math.fsum(c for _, _, c, _ in current.attempts),
            latency_ms=math.fsum(t for _, _, _, t in current.attempts),
            attempts=len(current.attempts),
            failures=sum(1 for _, ok, _, _ in current.attempts if not ok),
            executed=tuple(name for name, _, _, _ in current.attempts),
            first_plan=current.first_plan,
            facts=dict(facts),
        )


def _setup(
    actions: Iterable[ActionSpec],
    scenarios: Sequence[Scenario] | None,
    policies: Sequence[Policy] | None,
    seeds: int | Iterable[int],
    runs: int,
) -> tuple[list[ActionSpec], list[Scenario], list[Policy], list[int]]:
    catalog = list(actions)
    names = {a.name for a in catalog}
    scenario_list = list(scenarios) if scenarios else [Scenario("baseline")]
    policy_list = list(policies) if policies else [Policy("default")]
    for kind, items in (("scenario", scenario_list), ("policy", policy_list)):
        seen = [i.name for i in items]
        if len(set(seen)) != len(seen):
            raise ValueError(f"{kind} names must be unique, got {seen}")
    for scenario in scenario_list:
        for delta in scenario.deltas:
            unknown = sorted(delta.actions() - names)
            if unknown:
                raise ValueError(
                    f"scenario {scenario.name!r} names actions not in the catalog: "
                    f"{', '.join(unknown)}"
                )
    seed_list = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
    if not seed_list:
        raise ValueError("at least one seed is needed")
    if runs < 1:
        raise ValueError("runs must be >= 1")
    return catalog, scenario_list, policy_list, seed_list


def simulate(
    actions: Iterable[ActionSpec],
    goal: GoalSpec | Any,
    *,
    start: StartState,
    twin: Twin | None = None,
    scenarios: Sequence[Scenario] | None = None,
    policies: Sequence[Policy] | None = None,
    runs: int = 100,
    seeds: int | Iterable[int] = 10,
    max_actions: int = 50,
) -> SimulationReport:
    """Run every scenario x policy x seed through a compiled ``GoapGraph``.

    Args:
        actions: The catalog.
        goal: The goal of every run (anything ``GoapGraph.invoke`` takes).
        start: The world at the start of a run, or ``(run, rng) -> world``
            (the rng depends only on seed and run, so every scenario and
            policy starts the same run alike).
        twin: What actions really do; the declared world by default.
        scenarios: The worlds to compare; one unchanged ``"baseline"`` by
            default.
        policies: The configurations to compare; one ``"default"`` by
            default.
        runs: Runs per (scenario, policy, seed).  Runs are sequential, so a
            delta with ``start=`` or a recalibrating policy sees time pass.
        seeds: How many seeds (``range(n)``) or which.
        max_actions: ``GoapGraph(max_actions=...)`` unless a policy's
            ``graph_kwargs`` say otherwise.

    Returns:
        A :class:`SimulationReport` with one :class:`RunRecord` per run.
    """
    catalog, scenario_list, policy_list, seed_list = _setup(
        actions, scenarios, policies, seeds, runs
    )
    world = twin or Twin()
    records: list[RunRecord] = []
    for scenario in scenario_list:
        for policy in policy_list:
            for seed in seed_list:
                sim = _Simulation(
                    catalog, goal, start, world, scenario, policy, seed, max_actions
                )
                for run in range(runs):
                    state, facts, config = sim.begin(run)
                    result = sim.graph.invoke(goal, state, config)
                    records.append(sim.finish(run, facts, result))
    return SimulationReport(tuple(records))


async def asimulate(
    actions: Iterable[ActionSpec],
    goal: GoalSpec | Any,
    *,
    start: StartState,
    twin: Twin | None = None,
    scenarios: Sequence[Scenario] | None = None,
    policies: Sequence[Policy] | None = None,
    runs: int = 100,
    seeds: int | Iterable[int] = 10,
    max_actions: int = 50,
) -> SimulationReport:
    """Async :func:`simulate`: the same runs through ``GoapGraph.ainvoke``.

    Runs stay sequential within a (scenario, policy, seed), since each sees
    the ones before it (deltas over time, recalibration); the records equal
    :func:`simulate`'s.
    """
    catalog, scenario_list, policy_list, seed_list = _setup(
        actions, scenarios, policies, seeds, runs
    )
    world = twin or Twin()
    records: list[RunRecord] = []
    for scenario in scenario_list:
        for policy in policy_list:
            for seed in seed_list:
                sim = _Simulation(
                    catalog, goal, start, world, scenario, policy, seed, max_actions
                )
                for run in range(runs):
                    state, facts, config = sim.begin(run)
                    result = await sim.graph.ainvoke(goal, state, config)
                    records.append(sim.finish(run, facts, result))
    return SimulationReport(tuple(records))


# ---------------------------------------------------------------------------
# Break-even
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BreakEven:
    """The price factor at which the planner stops choosing an action.

    ``factor`` is ``None`` when the plan does not change within the range;
    ``below`` / ``above`` are the plans just under and over it (the plans at
    the range's ends when there is no break-even).
    """

    action: str
    factor: float | None
    below: tuple[str, ...] | None
    above: tuple[str, ...] | None


def price_break_even(
    actions: Iterable[ActionSpec],
    goal: GoalSpec,
    start: Mapping[str, Any],
    action: str,
    *,
    low: float = 1.0,
    high: float = 10.0,
    tolerance: float = 1e-4,
    strategy: PlanningStrategy | None = None,
) -> BreakEven:
    """Bisect the price factor of *action* at which it leaves the plan.

    The planner plans from *start* with *action*'s cost multiplied by the
    factor; :attr:`BreakEven.factor` is where *action* stops appearing in
    the plan, to within *tolerance*.  Deterministic planning only: it asks
    the planner, it runs nothing.
    """
    catalog = list(actions)
    if action not in {a.name for a in catalog}:
        raise ValueError(f"{action!r} is not in the catalog")
    if not 0 < low < high:
        raise ValueError("need 0 < low < high")
    planner = strategy or AStarStrategy()
    state = PlanningState.from_dict(dict(start))

    def plan_at(factor: float) -> tuple[str, ...] | None:
        scaled = [
            _scaled(a, lambda ws: factor) if a.name == action else a for a in catalog
        ]
        result = planner.plan(state, goal, scaled)
        return None if result is None else tuple(result.action_names)

    below, above = plan_at(low), plan_at(high)

    def uses(names: tuple[str, ...] | None) -> bool:
        return names is not None and action in names

    if not uses(below) or uses(above):
        return BreakEven(action, None, below, above)
    lo, hi = low, high
    while hi - lo > tolerance:
        mid = (lo + hi) / 2
        names = plan_at(mid)
        if uses(names):
            lo, below = mid, names
        else:
            hi, above = mid, names
    return BreakEven(action, (lo + hi) / 2, below, above)
