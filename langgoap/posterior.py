"""Posterior calibration: what the observations say, with how sure they are.

:class:`~langgoap.calibration.CalibrationSnapshot` keeps point estimates:
a failure rate of 0 after nine clean runs, 1 after two failed ones.  A
:class:`BayesianSnapshot` keeps posteriors over the same observations, under
the same freeze, version and diff contract:

* **failure rates**: Beta, with partial pooling across contexts.  A context
  starts from what the action's *other* contexts say, worth ``pooling``
  pseudo-observations, then adds its own counts (empirical-Bayes shrinkage,
  Gelman et al., *Bayesian Data Analysis*, ch. 5);
* **outcomes**: Dirichlet over the observed outcomes, pooled the same way;
* **costs and durations**: lognormal, with a Normal-inverse-gamma posterior
  on the log scale (Murphy, 2007, "Conjugate Bayesian analysis of the
  Gaussian distribution"), pooled the same way.

They serve three uses (#272): credible intervals in reports
(:meth:`BayesianSnapshot.to_markdown`), risk-averse costs
(``apply_costs(statistic="q95")``, a quantile of the posterior over each
action's expected cost) and posterior draws in MCTS rollouts
(:meth:`BayesianSnapshot.transition_model`).  Default planning keeps the
point snapshot: no pre-registered study has yet shown posterior costs to
plan better as defaults.  Reach for this one when the evidence is thin and
a bad surprise costs more than a missed bargain.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from langgoap.actions import ActionSpec
from langgoap.calibration import (
    CalibrationDiff,
    _canonical,
    _context_sort_key,
    _context_values,
    _ContextKey,
    _freeze,
    _in_some_window,
    _resolve_metric,
    _TableCost,
    _window,
    _windows,
)
from langgoap.planner.transitions import DivergencePolicy

__all__ = [
    "ActionPosterior",
    "BayesianSnapshot",
    "PosteriorTransitionModel",
    "Priors",
    "build_bayesian_snapshot",
]

logger = logging.getLogger(__name__)

#: Monte Carlo draws behind a cost quantile, from a fixed seed so equal
#: posteriors give equal quantiles.
_DRAWS = 4000
_SEED = 0
#: As for the point snapshot: an action that always fails costs 100 times
#: an attempt per success, not infinity.
_MAX_FAILURE_RATE = 0.99

_NIG = tuple[float, float, float, float]


@dataclass(frozen=True)
class Priors:
    """The priors a :class:`BayesianSnapshot` starts from.

    Attributes:
        failure: Beta ``(alpha, beta)`` on an action's failure rate, before
            any observation (``(1, 1)``: uniform).
        outcome: Dirichlet concentration given to each observed outcome of
            an action.
        pooling: Pseudo-observations a context borrows from the action's
            other contexts for its failure rate and outcomes; for log cost
            and log duration it is the most a context borrows, less when
            the contexts' means spread more than their noise explains.
        log_variance: Prior guess at the variance of log cost (and log
            duration); ``0.1`` is a spread of about 30%.
        kappa: Pseudo-observations behind the prior mean of log cost, which
            is centred on the data, so a small value lets the data decide.
    """

    failure: tuple[float, float] = (1.0, 1.0)
    outcome: float = 0.5
    pooling: float = 5.0
    log_variance: float = 0.1
    kappa: float = 0.01

    def __post_init__(self) -> None:
        a, b = self.failure
        if not (a > 0 and b > 0):
            raise ValueError("the failure prior's alpha and beta must be > 0")
        if self.pooling <= 0:
            raise ValueError("pooling must be > 0 pseudo-observations")
        if not (self.outcome > 0 and self.log_variance > 0 and self.kappa > 0):
            raise ValueError("outcome, log_variance and kappa must be > 0")
        object.__setattr__(self, "failure", (float(a), float(b)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "failure": list(self.failure),
            "outcome": self.outcome,
            "pooling": self.pooling,
            "log_variance": self.log_variance,
            "kappa": self.kappa,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Priors:
        a, b = data["failure"]
        return cls(
            failure=(a, b),
            outcome=data["outcome"],
            pooling=data["pooling"],
            log_variance=data["log_variance"],
            kappa=data["kappa"],
        )


@dataclass(frozen=True)
class ActionPosterior:
    """The posterior for one action (in one context).

    Attributes:
        attempts: Attempts observed.
        failures: Attempts that failed.
        failure: Beta ``(alpha, beta)`` posterior on the failure rate.
        outcome_alphas: Dirichlet ``(canonical JSON of the outcome, alpha)``
            over the observed outcomes, largest first.
        log_cost: Normal-inverse-gamma ``(mu, kappa, alpha, beta)`` on log
            cost; ``None`` when no cost was recorded or one was not
            positive (a lognormal has no room for a free attempt).
        costs: Costs observed.
        log_duration: As ``log_cost``, for durations in milliseconds.
        durations: Durations observed.
    """

    attempts: int
    failures: int
    failure: tuple[float, float]
    outcome_alphas: tuple[tuple[str, float], ...] = ()
    log_cost: _NIG | None = None
    costs: int = 0
    log_duration: _NIG | None = None
    durations: int = 0

    @property
    def failure_rate(self) -> float:
        """The posterior mean failure rate."""
        a, b = self.failure
        return a / (a + b)

    def failure_interval(self, level: float = 0.9) -> tuple[float, float]:
        """The central credible interval of the failure rate (exact)."""
        tail = (1.0 - level) / 2.0
        a, b = self.failure
        return _beta_quantile(tail, a, b), _beta_quantile(1.0 - tail, a, b)

    def outcome_probabilities(self) -> list[tuple[dict[str, Any], float]]:
        """The posterior mean probability of each observed outcome, given
        a success."""
        total = sum(alpha for _, alpha in self.outcome_alphas)
        return [
            (_freeze(json.loads(o)), alpha / total) for o, alpha in self.outcome_alphas
        ]

    def cost_quantile(self, q: float, *, per_success: bool = False) -> float:
        """A quantile of the posterior over the expected cost per attempt
        (``exp(mu + sigma**2 / 2)``), or per success with ``per_success``
        (each draw divided by one minus a drawn failure rate)."""
        if self.log_cost is None:
            raise ValueError(
                "no cost model: no cost was recorded, or one was not positive "
                "(the cost posterior is lognormal)"
            )
        draws = self._cost_draws_per_success if per_success else self._cost_draws
        return _quantile(draws, q)

    def duration_quantile(self, q: float) -> float:
        """A quantile of the posterior over the expected duration (ms)."""
        if self.log_duration is None:
            raise ValueError(
                "no duration model: none recorded, or one was not positive"
            )
        return _quantile(_lognormal_mean_draws(self.log_duration), q)

    @cached_property
    def _cost_draws(self) -> list[float]:
        assert self.log_cost is not None
        return _lognormal_mean_draws(self.log_cost)

    @cached_property
    def _cost_draws_per_success(self) -> list[float]:
        assert self.log_cost is not None
        rng = random.Random(_SEED + 1)
        a, b = self.failure
        return sorted(
            cost / (1.0 - min(rng.betavariate(a, b), _MAX_FAILURE_RATE))
            for cost in _lognormal_mean_draws(self.log_cost, ordered=False)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempts": self.attempts,
            "failures": self.failures,
            "failure": list(self.failure),
            "outcomes": [list(o) for o in self.outcome_alphas],
            "log_cost": None if self.log_cost is None else list(self.log_cost),
            "costs": self.costs,
            "log_duration": (
                None if self.log_duration is None else list(self.log_duration)
            ),
            "durations": self.durations,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionPosterior:
        def nig(value: Any) -> _NIG | None:
            if value is None:
                return None
            mu, kappa, alpha, beta = (float(v) for v in value)
            return (mu, kappa, alpha, beta)

        a, b = data["failure"]
        return cls(
            attempts=int(data["attempts"]),
            failures=int(data["failures"]),
            failure=(float(a), float(b)),
            outcome_alphas=tuple((str(o), float(n)) for o, n in data["outcomes"]),
            log_cost=nig(data.get("log_cost")),
            costs=int(data.get("costs", 0)),
            log_duration=nig(data.get("log_duration")),
            durations=int(data.get("durations", 0)),
        )


@dataclass(frozen=True)
class BayesianSnapshot:
    """A frozen, versioned set of posteriors over action observations.

    The posterior counterpart of
    :class:`~langgoap.calibration.CalibrationSnapshot`, built by
    :func:`build_bayesian_snapshot` from the same observations.

    Attributes:
        version: Hash of the content (posteriors, priors, ``by``,
            ``cost_metric``): equal data and priors, equal version.
        parent_version: The version of the snapshot this one replaces.
        by: The state features posteriors are also kept per.
        priors: The priors they start from.
        actions: Action-wide posteriors, by action name.
        contexts: Posteriors per ``(action, values of by)``.
        cost_metric: What the costs measure; ``None`` when none recorded.
        created_at: When it was built (ISO 8601, not compared).
    """

    version: str
    parent_version: str | None
    by: tuple[str, ...]
    priors: Priors
    actions: Mapping[str, ActionPosterior]
    contexts: Mapping[_ContextKey, ActionPosterior]
    cost_metric: str | None = None
    created_at: str = field(default="", compare=False)

    def posterior(
        self, action: str, context: Mapping[str, Any] | None = None
    ) -> ActionPosterior:
        """The posterior for *action* in *context*, else action-wide.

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
        name, values = key
        pairs = ", ".join(f"{k}={v!r}" for k, v in zip(self.by, values))
        return f"{name} [{pairs}]"

    # -- planner inputs ---------------------------------------------------

    def apply_costs(
        self,
        actions: Iterable[ActionSpec],
        *,
        statistic: str = "median",
        account_for_failures: bool = False,
    ) -> list[ActionSpec]:
        """*actions* with costs read off their posteriors.

        ``statistic`` is ``"median"`` or a quantile ``"qNN"`` of the
        posterior over each action's expected cost: ``"q95"`` is a
        risk-averse cost, which a well-measured action barely moves and a
        thinly measured one pays for its doubt.  ``account_for_failures``
        takes the quantile of the cost per success, each posterior draw
        divided by one minus a drawn failure rate.  With ``by``, an action
        observed in several contexts gets a frozen cost function over those
        keys.  An action never observed keeps its declared cost; so does
        one without a cost model, with a warning.

        Raises:
            ValueError: The snapshot has no cost metric, or the statistic
                is neither ``"median"`` nor ``"qNN"``.
        """
        q = _statistic(statistic)
        if self.cost_metric is None:
            raise ValueError(
                "this snapshot recorded no cost metric, so it has no costs to "
                "apply (see build_snapshot's cost_metric=)"
            )
        out = []
        unmodelled = []
        for action in actions:
            post = self.actions.get(action.name)
            if post is None:
                out.append(action)
                continue
            if post.log_cost is None:
                unmodelled.append(action.name)
                out.append(action)
                continue
            default = post.cost_quantile(q, per_success=account_for_failures)
            table = {
                values: (
                    p.cost_quantile(q, per_success=account_for_failures)
                    if p.log_cost is not None
                    else default
                )
                for (name, values), p in self.contexts.items()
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
        if unmodelled:
            logger.warning(
                "posterior snapshot %s has no positive-cost model for %s: "
                "keeping the declared cost",
                self.version,
                ", ".join(sorted(unmodelled)),
            )
        return out

    def transition_model(self) -> PosteriorTransitionModel:
        """An MCTS transition model that draws from the posteriors."""
        return PosteriorTransitionModel(self)

    # -- comparison, persistence ------------------------------------------

    def diff(self, previous: BayesianSnapshot) -> CalibrationDiff:
        """What changed since *previous*: settings, actions and contexts."""
        settings: dict[str, tuple[Any, Any]] = {}
        if self.by != previous.by:
            settings["by"] = (list(previous.by), list(self.by))
        if self.cost_metric != previous.cost_metric:
            settings["cost_metric"] = (previous.cost_metric, self.cost_metric)
        if self.priors != previous.priors:
            settings["priors"] = (previous.priors.to_dict(), self.priors.to_dict())
        changed = {
            name: fields
            for name in sorted(set(self.actions) & set(previous.actions))
            if (fields := _changes(self.actions[name], previous.actions[name]))
        }
        new_keys, old_keys = set(self.contexts), set(previous.contexts)
        contexts_changed = {
            self.context_label(key): fields
            for key in sorted(new_keys & old_keys, key=_context_sort_key)
            if (fields := _changes(self.contexts[key], previous.contexts[key]))
        }
        return CalibrationDiff(
            sorted(set(self.actions) - set(previous.actions)),
            sorted(set(previous.actions) - set(self.actions)),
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
            "priors": self.priors.to_dict(),
            "cost_metric": self.cost_metric,
            "actions": {n: p.to_dict() for n, p in self.actions.items()},
            "contexts": [
                {
                    "action": name,
                    "context": dict(zip(self.by, values)),
                    "posterior": p.to_dict(),
                }
                for (name, values), p in self.contexts.items()
            ],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BayesianSnapshot:
        """Rebuild a snapshot; refuses one whose content no longer matches
        its version."""
        by = tuple(data.get("by") or ())
        priors = Priors.from_dict(data["priors"])
        metric = data.get("cost_metric")
        actions = {n: ActionPosterior.from_dict(p) for n, p in data["actions"].items()}
        contexts = {
            (str(c["action"]), _context_values(c["context"], by)): (
                ActionPosterior.from_dict(c["posterior"])
            )
            for c in data.get("contexts") or ()
        }
        version = _version(by, priors, metric, actions, contexts)
        if version != data["version"]:
            raise ValueError(
                f"snapshot content hashes to {version}, not its recorded version "
                f"{data['version']}: it was edited after it was built"
            )
        return cls(
            version=version,
            parent_version=data.get("parent_version"),
            by=by,
            priors=priors,
            actions=MappingProxyType(actions),
            contexts=MappingProxyType(contexts),
            cost_metric=metric,
            created_at=str(data.get("created_at") or ""),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True))

    @classmethod
    def load(cls, path: str | Path) -> BayesianSnapshot:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def to_markdown(self, level: float = 0.9) -> str:
        """Posterior means with central credible intervals."""
        pct = f"{level:.0%}"
        metric = f"`{self.cost_metric}`" if self.cost_metric else "none recorded"
        tail = (1.0 - level) / 2.0
        lines = [
            f"# Posterior calibration snapshot {self.version}",
            "",
            f"Cost metric: {metric}; brackets are {pct} credible intervals, the "
            "cost is the posterior median of the expected cost per attempt.",
            "",
            "| action | attempts | failure rate | cost |",
            "|---|---|---|---|",
        ]
        for name, p in sorted(self.actions.items()):
            lo, hi = p.failure_interval(level)
            cost = "-"
            if p.log_cost is not None:
                cost = (
                    f"{p.cost_quantile(0.5):.4g} [{p.cost_quantile(tail):.4g}, "
                    f"{p.cost_quantile(1.0 - tail):.4g}]"
                )
            lines.append(
                f"| {name} | {p.attempts} | {p.failure_rate:.0%} "
                f"[{lo:.0%}, {hi:.0%}] | {cost} |"
            )
        return "\n".join(lines) + "\n"


class PosteriorTransitionModel:
    """Sample an action's outcome from the posteriors (for MCTS rollouts).

    Each sample draws a failure rate from its Beta and outcome
    probabilities from their Dirichlet, then the outcome: a failure is no
    change at all.  One draw per step is the posterior predictive, so a
    failure never observed is still drawn now and then, and a rare
    outcome is not taken at its raw frequency.  (BAMCP, Guez, Silver and
    Dayan 2012, draws one model per simulation instead; the transition
    model protocol samples per step.)  ``expected`` is the declared
    effects, so A*, CSP and tree expansion are unchanged; an action the
    snapshot never saw, or saw succeed without a recorded outcome, samples
    its declared effects.
    """

    divergence_policy: DivergencePolicy | None = None

    def __init__(self, snapshot: BayesianSnapshot) -> None:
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
        post = self.snapshot.posterior(action.name, state)
        a, b = post.failure
        if rng.random() < rng.betavariate(a, b):
            return {}
        if not post.outcome_alphas:
            return action.get_effects(dict(state))
        weights = [rng.gammavariate(alpha, 1.0) for _, alpha in post.outcome_alphas]
        pick = rng.random() * sum(weights)
        for (outcome, _), weight in zip(post.outcome_alphas, weights):
            pick -= weight
            if pick < 0:
                return dict(_freeze(json.loads(outcome)))
        return dict(_freeze(json.loads(post.outcome_alphas[-1][0])))


# -- building ---------------------------------------------------------------


@dataclass(frozen=True)
class _Sufficient:
    """What one group of observations contributes."""

    attempts: int
    failures: int
    outcomes: Counter[str]
    log_costs: tuple[float, ...] | None  # None: some cost was not positive
    log_durations: tuple[float, ...] | None

    @classmethod
    def of(
        cls,
        observations: Sequence[Mapping[str, Any]],
        with_cost: bool,
        since: Mapping[str, datetime] | None,
    ) -> _Sufficient:
        cuts = since or {}
        tried = _window(observations, cuts.get("failure"))
        costs = (
            [
                float(o["cost"])
                for o in _window(observations, cuts.get("cost"))
                if o.get("cost") is not None
            ]
            if with_cost
            else []
        )
        durations = [
            float(o["duration_ms"])
            for o in _window(observations, cuts.get("duration_ms"))
            if o.get("duration_ms") is not None
        ]
        return cls(
            attempts=len(tried),
            failures=sum(1 for o in tried if not o.get("success")),
            outcomes=Counter(
                _canonical(o["outcome"])
                for o in tried
                if o.get("success") and o.get("outcome") is not None
            ),
            log_costs=_logs(costs),
            log_durations=_logs(durations),
        )

    def minus(self, other: _Sufficient) -> _Sufficient:
        """The action's other contexts: this group less *other*'s data."""

        def rest(
            mine: tuple[float, ...] | None, theirs: tuple[float, ...] | None
        ) -> tuple[float, ...] | None:
            if mine is None or theirs is None:
                return None
            left = Counter(mine)
            left.subtract(Counter(theirs))
            return tuple(sorted(left.elements()))

        return _Sufficient(
            self.attempts - other.attempts,
            self.failures - other.failures,
            self.outcomes - other.outcomes,
            rest(self.log_costs, other.log_costs),
            rest(self.log_durations, other.log_durations),
        )


def _logs(values: Sequence[float]) -> tuple[float, ...] | None:
    if any(v <= 0 or not math.isfinite(v) for v in values):
        return None
    return tuple(sorted(math.log(v) for v in values))


def _nig(
    logs: tuple[float, ...] | None,
    mu0: float | None,
    kappa0: float,
    alpha0: float,
    beta0: float,
) -> _NIG | None:
    """The Normal-inverse-gamma posterior after *logs* (Murphy, 2007, eq.
    85-89); ``mu0=None`` centres the prior on the data."""
    if not logs:
        return None
    n = len(logs)
    mean = math.fsum(logs) / n
    ss = math.fsum((x - mean) ** 2 for x in logs)
    centre = mean if mu0 is None else mu0
    kappa = kappa0 + n
    return (
        (kappa0 * centre + n * mean) / kappa,
        kappa,
        alpha0 + n / 2.0,
        beta0 + ss / 2.0 + kappa0 * n * (mean - centre) ** 2 / (2.0 * kappa),
    )


def _action_posterior(data: _Sufficient, priors: Priors) -> ActionPosterior:
    a0, b0 = priors.failure
    vague = (priors.kappa, 1.0, priors.log_variance)
    return ActionPosterior(
        attempts=data.attempts,
        failures=data.failures,
        failure=(a0 + data.failures, b0 + data.attempts - data.failures),
        outcome_alphas=_alphas(
            {o: priors.outcome for o in data.outcomes}, data.outcomes
        ),
        log_cost=_nig(data.log_costs, None, *vague),
        costs=len(data.log_costs or ()),
        log_duration=_nig(data.log_durations, None, *vague),
        durations=len(data.log_durations or ()),
    )


def _context_posterior(
    data: _Sufficient,
    others: _Sufficient,
    priors: Priors,
    weights: tuple[float, float],
) -> ActionPosterior:
    """A context's posterior, from a prior worth ``priors.pooling``
    observations of what the action's other contexts say (``weights`` for
    log cost and log duration, see :func:`_borrowing`)."""
    k = priors.pooling
    # With no other context, this borrows the plain prior.
    rest = _action_posterior(others, priors)
    m = rest.failure_rate
    shares = dict(_outcome_shares(rest))
    prior_alphas = {o: k * s for o, s in shares.items()} or {
        o: priors.outcome for o in data.outcomes
    }

    def pooled(
        logs: tuple[float, ...] | None, borrowed: _NIG | None, weight: float
    ) -> _NIG | None:
        if borrowed is None:
            return _nig(logs, None, priors.kappa, 1.0, priors.log_variance)
        mu, _, alpha, beta = borrowed
        return _nig(logs, mu, weight, 1.0, beta / alpha)

    return ActionPosterior(
        attempts=data.attempts,
        failures=data.failures,
        failure=(k * m + data.failures, k * (1.0 - m) + data.attempts - data.failures),
        outcome_alphas=_alphas(prior_alphas, data.outcomes),
        log_cost=pooled(data.log_costs, rest.log_cost, weights[0]),
        costs=len(data.log_costs or ()),
        log_duration=pooled(data.log_durations, rest.log_duration, weights[1]),
        durations=len(data.log_durations or ()),
    )


def _borrowing(groups: Sequence[tuple[float, ...] | None], cap: float) -> float:
    """Pseudo-observations a context's log-scale mean borrows from the
    others: ``within / between`` variance, the shrinkage weight of a normal
    hierarchical model with the between-context variance estimated by
    moments (as in James-Stein estimation), at most ``cap``.  Contexts that
    clearly differ borrow little; ones that agree borrow up to ``cap``."""
    usable = [g for g in groups if g]
    if len(usable) < 2:
        return cap
    means = [math.fsum(g) / len(g) for g in usable]
    centre = math.fsum(means) / len(means)
    spread = math.fsum((m - centre) ** 2 for m in means) / (len(means) - 1)
    residual = [x - m for g, m in zip(usable, means) for x in g]
    dof = len(residual) - len(usable)
    if dof <= 0:
        return cap
    within = math.fsum(r * r for r in residual) / dof
    between = spread - math.fsum(within / len(g) for g in usable) / len(usable)
    if between <= 0:
        return cap
    return min(cap, within / between)


def _outcome_shares(post: ActionPosterior) -> list[tuple[str, float]]:
    total = sum(alpha for _, alpha in post.outcome_alphas)
    return [(o, alpha / total) for o, alpha in post.outcome_alphas]


def _alphas(
    prior: Mapping[str, float], counts: Counter[str]
) -> tuple[tuple[str, float], ...]:
    alphas = {o: prior.get(o, 0.0) + counts.get(o, 0) for o in {*prior, *counts}}
    return tuple(sorted(alphas.items(), key=lambda item: (-item[1], item[0])))


def build_bayesian_snapshot(
    observations: Iterable[Mapping[str, Any]],
    *,
    by: Sequence[str] = (),
    priors: Priors | None = None,
    previous: BayesianSnapshot | None = None,
    cost_metric: str | None = None,
    since: Mapping[tuple[str, str], datetime | str] | None = None,
) -> BayesianSnapshot:
    """Posteriors over observations (as
    :class:`~langgoap.calibration.CalibrationTracer` records them).

    Takes the observations, ``by``, ``cost_metric`` and ``since`` windows
    :func:`~langgoap.calibration.build_snapshot` takes, and the
    :class:`Priors` to start from.

    Raises:
        ValueError: As for :func:`~langgoap.calibration.build_snapshot`.
    """
    priors = priors or Priors()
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
    whole = {
        name: _Sufficient.of(obs, with_cost, windows.get(name))
        for name, obs in sorted(per_action.items())
        if _in_some_window(obs, windows.get(name))
    }
    actions = {name: _action_posterior(data, priors) for name, data in whole.items()}
    grouped: dict[str, dict[_ContextKey, _Sufficient]] = defaultdict(dict)
    for key, obs in per_context.items():
        if key[0] in whole and _in_some_window(obs, windows.get(key[0])):
            grouped[key[0]][key] = _Sufficient.of(obs, with_cost, windows.get(key[0]))
    contexts = {}
    for name, groups in grouped.items():
        weights = (
            _borrowing([g.log_costs for g in groups.values()], priors.pooling),
            _borrowing([g.log_durations for g in groups.values()], priors.pooling),
        )
        for key, data in groups.items():
            contexts[key] = _context_posterior(
                data, whole[name].minus(data), priors, weights
            )
    return BayesianSnapshot(
        version=_version(by_keys, priors, metric, actions, contexts),
        parent_version=previous.version if previous is not None else None,
        by=by_keys,
        priors=priors,
        actions=MappingProxyType(actions),
        contexts=MappingProxyType(contexts),
        cost_metric=metric,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


# -- helpers ------------------------------------------------------------------


def _version(
    by: tuple[str, ...],
    priors: Priors,
    cost_metric: str | None,
    actions: Mapping[str, ActionPosterior],
    contexts: Mapping[_ContextKey, ActionPosterior],
) -> str:
    content = {
        "kind": "posterior",
        "by": list(by),
        "priors": priors.to_dict(),
        "cost_metric": cost_metric,
        "actions": {n: p.to_dict() for n, p in sorted(actions.items())},
        "contexts": [
            [key[0], list(key[1]), contexts[key].to_dict()]
            for key in sorted(contexts, key=_context_sort_key)
        ],
    }
    return hashlib.sha256(_canonical(content).encode()).hexdigest()[:12]


def _changes(new: ActionPosterior, old: ActionPosterior) -> dict[str, tuple[Any, Any]]:
    fields: dict[str, tuple[Any, Any]] = {}
    for attr in ("attempts", "failures", "costs"):
        if getattr(new, attr) != getattr(old, attr):
            fields[attr] = (getattr(old, attr), getattr(new, attr))
    if round(new.failure_rate, 4) != round(old.failure_rate, 4):
        fields["failure_rate"] = (
            round(old.failure_rate, 4),
            round(new.failure_rate, 4),
        )
    medians = [
        None if p.log_cost is None else round(p.cost_quantile(0.5), 6)
        for p in (old, new)
    ]
    if medians[0] != medians[1]:
        fields["cost_median"] = (medians[0], medians[1])
    if new.outcome_alphas != old.outcome_alphas:
        fields["outcomes"] = (old.outcome_alphas, new.outcome_alphas)
    return fields


_QUANTILE = re.compile(r"q(\d{1,2})")


def _statistic(statistic: str) -> float:
    if statistic == "median":
        return 0.5
    match = _QUANTILE.fullmatch(statistic)
    if match is None or int(match.group(1)) == 0:
        raise ValueError(
            f"unknown statistic {statistic!r}: use 'median' or a quantile "
            "'q01'..'q99' (the posterior mean of a lognormal's mean is infinite "
            "under this prior, so there is no 'mean')"
        )
    return int(match.group(1)) / 100.0


def _lognormal_mean_draws(nig: _NIG, *, ordered: bool = True) -> list[float]:
    """Seeded draws of ``exp(mu + sigma**2 / 2)`` from the posterior."""
    mu_n, kappa, alpha, beta = nig
    rng = random.Random(_SEED)
    draws = []
    for _ in range(_DRAWS):
        variance = beta / rng.gammavariate(alpha, 1.0)
        mu = rng.gauss(mu_n, math.sqrt(variance / kappa))
        draws.append(math.exp(mu + variance / 2.0))
    return sorted(draws) if ordered else draws


def _quantile(sorted_draws: Sequence[float], q: float) -> float:
    if not 0.0 < q < 1.0:
        raise ValueError(f"a quantile is in (0, 1), got {q!r}")
    rank = max(1, math.ceil(q * len(sorted_draws)))
    return sorted_draws[rank - 1]


def _beta_cf(x: float, a: float, b: float) -> float:
    """The continued fraction of the incomplete beta (modified Lentz,
    Numerical Recipes, 3rd ed., section 6.4)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (
            m * (b - m) * x / ((qam + m2) * (a + m2)),
            -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2)),
        ):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _beta_cdf(x: float, a: float, b: float) -> float:
    """The regularized incomplete beta function ``I_x(a, b)``."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log1p(-x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _beta_cf(x, a, b) / a
    return 1.0 - front * _beta_cf(1.0 - x, b, a) / b


def _beta_quantile(p: float, a: float, b: float) -> float:
    """The *p* quantile of Beta(a, b), by bisection on the exact CDF."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2.0
        if _beta_cdf(mid, a, b) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0
