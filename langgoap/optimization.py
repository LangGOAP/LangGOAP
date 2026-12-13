"""Multi-objective search over deployment knobs, in the simulator (#272).

Which provider an action calls, how many retries it gets, the cost
weights, ``max_replans``, the strategy: these knobs trade success against
dollars against latency, and the right setting depends on the world.
:func:`optimize` searches them over :func:`~langgoap.simulation.simulate`,
so most trials cost nothing, and returns the **Pareto front** of what it
found.  Confirm the front live; do not ship a trial the simulator merely
liked.

The search follows what makes such studies trustworthy:

* **A fixed evaluation set.** Every trial runs the same goal, start
  states, scenarios and seeds, with common random numbers, so trials are
  compared on the same draws.
* **Several objectives, not a weighted sum.** Each objective has a
  direction (:data:`OBJECTIVES`); budgets are constraints ("at most $0.05
  per success", "at least 90% success"), not weights.
* **Replication.** Each trial runs several seeds and reports a bootstrap
  interval per objective.
* **Provenance.** Each trial records its seeds, the catalog's hash, the
  calibration snapshot version and the sampler seed; with ``storage=``
  every trial is saved as it finishes, and a study resumes where it
  stopped.

The sampler is Optuna's multi-objective TPE (Ozaki et al., 2022), with
constraints handled as in Optuna's constrained TPE; install the
``optimize`` extra (``pip install langgoap[optimize]``).  The search space
is written define-by-run: ``space(trial)`` asks the Optuna trial for
values and returns the :class:`~langgoap.simulation.Policy` they describe,
so a knob can depend on another.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import warnings
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

from langgoap._sansio import Steps, drive_async, drive_sync, ok
from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.simulation import (
    Policy,
    RunRecord,
    Scenario,
    SimulationReport,
    StartState,
    Twin,
    _metrics,
    asimulate,
    simulate,
)

if TYPE_CHECKING:
    import optuna

__all__ = [
    "OBJECTIVES",
    "OptimizationReport",
    "TrialResult",
    "aoptimize",
    "catalog_hash",
    "dominates",
    "optimize",
]

#: The metrics a search can optimise, with their direction.
OBJECTIVES: Mapping[str, Literal["minimize", "maximize"]] = {
    "success_rate": "maximize",
    "cost_per_success": "minimize",
    "mean_cost": "minimize",
    "p95_cost": "minimize",
    "cvar95_cost": "minimize",
    "latency_p95_ms": "minimize",
    "mean_attempts": "minimize",
}

DEFAULT_OBJECTIVES = ("success_rate", "cost_per_success", "latency_p95_ms")

#: Bootstrap resamples behind each trial's intervals.
_RESAMPLES = 1000
_ATTR = "langgoap"

Space = Callable[["optuna.Trial"], Policy]


@dataclass(frozen=True)
class TrialResult:
    """One configuration, as the simulator measured it.

    Attributes:
        number: The trial's number in the study.
        params: The knob values the sampler chose.
        metrics: Every metric of :data:`OBJECTIVES`, over all of the
            trial's runs (every scenario and seed).
        intervals: For each objective, a 95% bootstrap interval over seeds.
        feasible: Whether every budget is met.
        violations: For each budget, how far past it the trial is (0 when
            met).
        seeds: The seeds every trial of the study ran.
        catalog: :func:`catalog_hash` of the catalog searched.
        snapshot: The calibration snapshot version the twin came from, if
            given.
        sampler_seed: The sampler's seed.
    """

    number: int
    params: Mapping[str, Any]
    metrics: Mapping[str, float]
    intervals: Mapping[str, tuple[float, float]]
    feasible: bool
    violations: Mapping[str, float]
    seeds: tuple[int, ...]
    catalog: str
    snapshot: str | None
    sampler_seed: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "number": self.number,
            "params": dict(self.params),
            "metrics": dict(self.metrics),
            "intervals": {k: list(v) for k, v in self.intervals.items()},
            "feasible": self.feasible,
            "violations": dict(self.violations),
            "seeds": list(self.seeds),
            "catalog": self.catalog,
            "snapshot": self.snapshot,
            "sampler_seed": self.sampler_seed,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TrialResult:
        return cls(
            number=int(data["number"]),
            params=dict(data["params"]),
            metrics={k: float(v) for k, v in data["metrics"].items()},
            intervals={
                k: (float(lo), float(hi)) for k, (lo, hi) in data["intervals"].items()
            },
            feasible=bool(data["feasible"]),
            violations={k: float(v) for k, v in data["violations"].items()},
            seeds=tuple(int(s) for s in data["seeds"]),
            catalog=str(data["catalog"]),
            snapshot=data.get("snapshot"),
            sampler_seed=int(data["sampler_seed"]),
        )


@dataclass(frozen=True)
class OptimizationReport:
    """Every trial of a study, its Pareto front, and the hand baseline.

    Attributes:
        objectives: The objectives searched, in order.
        budgets: The constraints, ``{metric: bound}``: an upper bound for a
            minimised metric, a lower bound for a maximised one.
        trials: Every completed trial, in order (resumed ones included).
        baseline: The hand configuration, measured on the same runs, when
            one was given.
    """

    objectives: tuple[str, ...]
    budgets: Mapping[str, float]
    trials: tuple[TrialResult, ...]
    baseline: TrialResult | None = None
    front: tuple[TrialResult, ...] = field(init=False)

    def __post_init__(self) -> None:
        feasible = [t for t in self.trials if t.feasible]
        front = tuple(
            t
            for t in feasible
            if not any(
                dominates(o.metrics, t.metrics, self.objectives) for o in feasible
            )
        )
        object.__setattr__(self, "front", front)

    def beats_baseline(self) -> list[TrialResult]:
        """The front's trials that dominate the baseline: at least as good
        on every objective and better on one."""
        if self.baseline is None:
            raise ValueError("no baseline was measured: pass baseline= to optimize")
        return [
            t
            for t in self.front
            if dominates(t.metrics, self.baseline.metrics, self.objectives)
        ]

    def to_markdown(self) -> str:
        head = " | ".join(self.objectives)
        lines = [
            "# Optimization report",
            "",
            f"{len(self.trials)} trials, {len(self.front)} on the front "
            "(feasible and not dominated); brackets are 95% intervals over seeds.",
            "",
            f"| trial | front | params | {head} |",
            "|---|---|---|" + "---|" * len(self.objectives),
        ]
        rows = list(self.trials) + ([self.baseline] if self.baseline else [])
        for t in rows:
            name = "baseline" if t is self.baseline else str(t.number)
            mark = "yes" if t in self.front else ("" if t.feasible else "infeasible")
            cells = " | ".join(
                f"{t.metrics[o]:.4g} [{t.intervals[o][0]:.4g}, {t.intervals[o][1]:.4g}]"
                for o in self.objectives
            )
            params = ", ".join(f"{k}={v!r}" for k, v in t.params.items())
            lines.append(f"| {name} | {mark} | {params} | {cells} |")
        return "\n".join(lines) + "\n"


def dominates(
    a: Mapping[str, float], b: Mapping[str, float], objectives: Sequence[str]
) -> bool:
    """Whether ``a`` is at least as good as ``b`` on every objective and
    strictly better on one (each in its :data:`OBJECTIVES` direction)."""
    better = False
    for name in objectives:
        sign = 1.0 if OBJECTIVES[name] == "maximize" else -1.0
        x, y = sign * a[name], sign * b[name]
        if x < y:
            return False
        if x > y:
            better = True
    return better


def catalog_hash(actions: Iterable[ActionSpec]) -> str:
    """Hash planning semantics and runtime hooks declared by a catalog.

    The digest covers names, conditions, effects, costs, executors,
    validators, approval, retry, resource, and duration metadata. Callables
    are represented by qualified name, not implementation bytes; pair the
    catalog digest with a code revision or source digest for provenance.
    """

    def describe(value: Any) -> Any:
        if callable(value):
            return f"{getattr(value, '__module__', '')}.{getattr(value, '__qualname__', type(value).__name__)}"
        if isinstance(value, Mapping):
            return {str(k): describe(v) for k, v in sorted(value.items(), key=str)}
        return repr(value)

    content = [
        {
            "name": a.name,
            "preconditions": describe(a.preconditions),
            "effects": describe(a.effects),
            "effect_keys": sorted(a.effect_keys or ()),
            "cost": describe(a.cost),
            "cost_keys": None if a.cost_keys is None else sorted(a.cost_keys),
            "execute": describe(a.execute),
            "aexecute": describe(a.aexecute),
            "effect_validator": describe(a.effect_validator),
            "max_retries": a.max_retries,
            "require_human_approval": describe(a.require_human_approval),
            "resources": describe(a.resources),
            "duration": describe(a.duration),
        }
        for a in sorted(actions, key=lambda a: a.name)
    ]
    blob = json.dumps(content, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


# -- the search, written once for both drivers -------------------------------


@dataclass(frozen=True)
class _Simulate:
    """A request: run these policies through the simulator."""

    policies: tuple[Policy, ...]


def _check(objectives: Sequence[str], budgets: Mapping[str, float]) -> None:
    for name in (*objectives, *budgets):
        if name not in OBJECTIVES:
            raise ValueError(
                f"unknown objective {name!r}; choose from {', '.join(OBJECTIVES)}"
            )
    if not objectives:
        raise ValueError("give at least one objective")


def _violations(
    metrics: Mapping[str, float], budgets: Mapping[str, float]
) -> dict[str, float]:
    out = {}
    for name, bound in budgets.items():
        value = metrics[name]
        gap = bound - value if OBJECTIVES[name] == "maximize" else value - bound
        out[name] = max(0.0, gap) if not math.isnan(gap) else math.inf
    return out


def _intervals(
    records: Sequence[RunRecord], objectives: Sequence[str], seeds: Sequence[int]
) -> dict[str, tuple[float, float]]:
    """A 95% percentile bootstrap over seeds: resample whole seeds, so a
    seed's runs stay together."""
    by_seed = {s: [r for r in records if r.seed == s] for s in seeds}
    rng = random.Random(0)
    draws: dict[str, list[float]] = {o: [] for o in objectives}
    for _ in range(_RESAMPLES):
        chosen = [r for _ in seeds for r in by_seed[rng.choice(list(seeds))]]
        m = _metrics(chosen)
        for o in objectives:
            draws[o].append(m[o])
    out = {}
    for o in objectives:
        values = sorted(draws[o])
        out[o] = (
            values[int(0.025 * len(values))],
            values[int(0.975 * len(values)) - 1],
        )
    return out


def _measure(
    report: SimulationReport,
    policy: str,
    objectives: Sequence[str],
    budgets: Mapping[str, float],
    seeds: tuple[int, ...],
    provenance: Mapping[str, Any],
    number: int,
    params: Mapping[str, Any],
) -> TrialResult:
    records = report.select(policy=policy)
    metrics = {k: v for k, v in _metrics(records).items() if k in OBJECTIVES}
    violations = _violations(metrics, budgets)
    return TrialResult(
        number=number,
        params=dict(params),
        metrics=metrics,
        intervals=_intervals(records, objectives, seeds),
        feasible=not any(violations.values()),
        violations=violations,
        seeds=seeds,
        catalog=provenance["catalog"],
        snapshot=provenance["snapshot"],
        sampler_seed=provenance["sampler_seed"],
    )


def _optimize_steps(
    study: optuna.Study,
    space: Space,
    objectives: tuple[str, ...],
    budgets: Mapping[str, float],
    trials: int,
    seeds: tuple[int, ...],
    provenance: Mapping[str, Any],
    baseline: Policy | None,
    on_trial: Callable[[TrialResult], None] | None,
) -> Steps[OptimizationReport]:
    import optuna

    done = [
        TrialResult.from_dict(t.user_attrs[_ATTR])
        for t in study.get_trials(
            deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)
        )
        if _ATTR in t.user_attrs
    ]
    for _ in range(trials):
        trial = study.ask()
        try:
            policy = space(trial)
        except optuna.TrialPruned:
            study.tell(trial, state=optuna.trial.TrialState.PRUNED)
            continue
        name = f"trial-{trial.number}"
        outcome = yield _Simulate((replace(policy, name=name),))
        if outcome.error is not None:
            study.tell(trial, state=optuna.trial.TrialState.FAIL)
            raise outcome.error
        result = _measure(
            ok(outcome), name, objectives, budgets, seeds, provenance,
            trial.number, trial.params,
        )  # fmt: skip
        trial.set_user_attr(_ATTR, result.to_dict())
        study.tell(trial, [result.metrics[o] for o in objectives])
        done.append(result)
        if on_trial is not None:
            on_trial(result)
    measured = None
    if baseline is not None:
        name = f"baseline-{baseline.name}"
        report = ok((yield _Simulate((replace(baseline, name=name),))))
        measured = _measure(
            report, name, objectives, budgets, seeds, provenance, -1,
            {"policy": baseline.name},
        )  # fmt: skip
    return OptimizationReport(objectives, dict(budgets), tuple(done), measured)


def _constraints(budgets: Mapping[str, float]) -> Callable[[Any], Sequence[float]]:
    names = sorted(budgets)

    def constraints(trial: Any) -> Sequence[float]:
        # Optuna: a value <= 0 is met.
        result = trial.user_attrs.get(_ATTR)
        if result is None:
            return [math.inf for _ in names]
        return [
            v if math.isfinite(v) else 1e300
            for v in (result["violations"][n] for n in names)
        ]

    return constraints


def _study(
    objectives: tuple[str, ...],
    budgets: Mapping[str, float],
    sampler_seed: int,
    storage: Any,
    study_name: str | None,
) -> optuna.Study:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError(
            "optimize needs Optuna: pip install 'langgoap[optimize]'"
        ) from exc
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():
        # constraints_func is marked experimental in Optuna 4.
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(
            seed=sampler_seed,
            multivariate=True,
            constraints_func=_constraints(budgets) if budgets else None,
        )
    return optuna.create_study(
        directions=[OBJECTIVES[o] for o in objectives],
        sampler=sampler,
        storage=storage,
        study_name=study_name,
        load_if_exists=study_name is not None,
    )


def _prepare(
    actions: Iterable[ActionSpec],
    objectives: Sequence[str],
    budgets: Mapping[str, float] | None,
    seeds: int | Iterable[int],
    snapshot_version: str | None,
    sampler_seed: int,
) -> tuple[
    list[ActionSpec], tuple[str, ...], dict[str, float], tuple[int, ...], dict[str, Any]
]:
    catalog = list(actions)
    objective_list = tuple(objectives)
    budget_map = dict(budgets or {})
    _check(objective_list, budget_map)
    seed_list = tuple(range(seeds)) if isinstance(seeds, int) else tuple(seeds)
    provenance = {
        "catalog": catalog_hash(catalog),
        "snapshot": snapshot_version,
        "sampler_seed": sampler_seed,
    }
    return catalog, objective_list, budget_map, seed_list, provenance


def optimize(
    actions: Iterable[ActionSpec],
    goal: GoalSpec | Any,
    space: Space,
    *,
    start: StartState,
    twin: Twin | None = None,
    scenarios: Sequence[Scenario] | None = None,
    objectives: Sequence[str] = DEFAULT_OBJECTIVES,
    budgets: Mapping[str, float] | None = None,
    trials: int = 30,
    runs: int = 50,
    seeds: int | Iterable[int] = 5,
    sampler_seed: int = 0,
    baseline: Policy | None = None,
    storage: Any = None,
    study_name: str | None = None,
    snapshot_version: str | None = None,
    on_trial: Callable[[TrialResult], None] | None = None,
    max_actions: int = 50,
) -> OptimizationReport:
    """Search deployment knobs in the simulator; return the Pareto front.

    Args:
        actions: The catalog.
        goal: The goal of every run.
        space: ``space(trial) -> Policy``: asks the Optuna trial for knob
            values (``trial.suggest_categorical(...)``, ``suggest_int``,
            ``suggest_float``) and returns the policy they describe.  Raise
            ``optuna.TrialPruned`` to skip a combination.
        start, twin, scenarios, runs, max_actions: As for
            :func:`~langgoap.simulation.simulate`; every trial runs all of
            them, and its metrics pool every scenario.
        objectives: Metrics of :data:`OBJECTIVES` to optimise, each in its
            direction.
        budgets: Constraints, ``{metric: bound}``: an upper bound for a
            minimised metric, a lower bound for a maximised one.  A trial
            past one is infeasible and never on the front.
        trials: New trials to run (a resumed study keeps its old ones).
        seeds: How many seeds (``range(n)``) or which; every trial runs the
            same ones, with common random numbers.
        sampler_seed: The TPE sampler's seed: equal arguments, equal search.
        baseline: A hand configuration, measured on the same runs, to
            compare the front against
            (:meth:`OptimizationReport.beats_baseline`).
        storage: An Optuna storage (``"sqlite:///study.db"``, a journal
            storage, ...): each trial is saved as it finishes.  With
            ``study_name`` the study resumes from it.
        study_name: The study's name in ``storage``.
        snapshot_version: The calibration snapshot the twin came from,
            recorded with each trial.
        on_trial: Called with each :class:`TrialResult` as it finishes.

    Raises:
        ValueError: An unknown objective or budget.
        ImportError: Optuna is not installed (the ``optimize`` extra).
    """
    catalog, objective_list, budget_map, seed_list, provenance = _prepare(
        actions, objectives, budgets, seeds, snapshot_version, sampler_seed
    )
    study = _study(objective_list, budget_map, sampler_seed, storage, study_name)

    def run(request: _Simulate) -> SimulationReport:
        return simulate(
            catalog, goal, start=start, twin=twin, scenarios=scenarios,
            policies=request.policies, runs=runs, seeds=seed_list,
            max_actions=max_actions,
        )  # fmt: skip

    steps = _optimize_steps(
        study, space, objective_list, budget_map, trials, seed_list, provenance,
        baseline, on_trial,
    )  # fmt: skip
    return drive_sync(steps, run)


async def aoptimize(
    actions: Iterable[ActionSpec],
    goal: GoalSpec | Any,
    space: Space,
    *,
    start: StartState,
    twin: Twin | None = None,
    scenarios: Sequence[Scenario] | None = None,
    objectives: Sequence[str] = DEFAULT_OBJECTIVES,
    budgets: Mapping[str, float] | None = None,
    trials: int = 30,
    runs: int = 50,
    seeds: int | Iterable[int] = 5,
    sampler_seed: int = 0,
    baseline: Policy | None = None,
    storage: Any = None,
    study_name: str | None = None,
    snapshot_version: str | None = None,
    on_trial: Callable[[TrialResult], None] | None = None,
    max_actions: int = 50,
) -> OptimizationReport:
    """Async :func:`optimize`: trials run through
    :func:`~langgoap.simulation.asimulate`; the report equals
    :func:`optimize`'s."""
    catalog, objective_list, budget_map, seed_list, provenance = _prepare(
        actions, objectives, budgets, seeds, snapshot_version, sampler_seed
    )
    study = _study(objective_list, budget_map, sampler_seed, storage, study_name)

    def run(request: _Simulate) -> Awaitable[SimulationReport]:
        return asimulate(
            catalog, goal, start=start, twin=twin, scenarios=scenarios,
            policies=request.policies, runs=runs, seeds=seed_list,
            max_actions=max_actions,
        )  # fmt: skip

    steps = _optimize_steps(
        study, space, objective_list, budget_map, trials, seed_list, provenance,
        baseline, on_trial,
    )  # fmt: skip
    return await drive_async(steps, run)
