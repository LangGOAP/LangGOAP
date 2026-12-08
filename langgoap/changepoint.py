"""Notice when an action's world changes, so calibration starts afresh (#272).

A :class:`~langgoap.calibration.CalibrationSnapshot` built over all history,
or over a fixed window, lags behind a change: a supplier raises its price, a
tool's failure rate doubles, a provider's latency triples at peak.  In a
simulated price shock that lag was where the money went.  This module watches
each action's streams of observations and says *when* the change happened, so
the next snapshot is built from the observations since then
(``load_observations(store, since=alert.since)``) and someone reviews the
change, as with :mod:`langgoap.drift`.

It is Bayesian online change-point detection (Adams & MacKay, 2007): after
every observation, a posterior over the *run length*, the number of
observations since the last change, under a constant hazard
(``1 / expected_run_length``).  Conjugate models give the predictive density
for each run length in closed form:

* :class:`BernoulliModel` (Beta prior) for failures;
* :class:`StudentTModel` (Normal-Gamma prior, Student-t predictive),
  optionally on log values, for costs and latencies.

:class:`ChangeDetector` raises a :class:`ChangePoint` when the posterior
probability that a new segment began after the current one's start (by at
least ``min_separation`` observations) reaches ``threshold``.  The probability
of run length 0 alone would not do: under a constant hazard it equals the
hazard and carries no information about the data.  :class:`ChangeWatch`
keeps one detector per (action, stream, context) and turns change points
into :class:`ChangeAlert` s that name where to recalibrate from;
``CalibrationTracer(watch=...)`` feeds it every observation it records.

Everything is pure Python in log space; a detector's memory and time per
observation are bounded by ``max_run_length``.  The recursion is tested
against the exact posterior over segmentations; the port follows the
recursion and conventions of ``hildensia/bayesian_changepoint_detection``.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Generic, Protocol, TypeVar

__all__ = [
    "BernoulliModel",
    "ChangeAlert",
    "ChangeDetector",
    "ChangePoint",
    "ChangeWatch",
    "ConjugateModel",
    "STREAMS",
    "StudentTModel",
]

_LOG_PI = math.log(math.pi)

S = TypeVar("S")


class ConjugateModel(Protocol[S]):
    """A conjugate model: per-run-length state, predictive, update."""

    def first(self, x: float) -> S:
        """The prior: a segment with no observations yet (it may read the
        detector's first observation *x*, to centre itself)."""
        ...

    def log_predictive(self, state: S, x: float) -> float:
        """Log density (or probability) of *x* given a segment's state."""
        ...

    def update(self, state: S, x: float) -> S:
        """The state after one more observation *x*."""
        ...

    def check(self, x: float) -> float:
        """*x* as the model reads it; raise ``ValueError`` if it cannot."""
        ...


@dataclass(frozen=True)
class BernoulliModel:
    """Beta-Bernoulli: observations are 0 or 1 (1 = the attempt failed).

    The predictive probability of a 1 in a segment with ``k`` ones in ``n``
    observations is ``(alpha + k) / (alpha + beta + n)``.
    """

    alpha: float = 1.0
    beta: float = 1.0

    def __post_init__(self) -> None:
        if not (self.alpha > 0 and self.beta > 0):
            raise ValueError("alpha and beta must be > 0")

    def first(self, x: float) -> tuple[float, float]:
        return (self.alpha, self.beta)

    def log_predictive(self, state: tuple[float, float], x: float) -> float:
        a, b = state
        return math.log((a if x else b) / (a + b))

    def update(self, state: tuple[float, float], x: float) -> tuple[float, float]:
        a, b = state
        return (a + 1.0, b) if x else (a, b + 1.0)

    def check(self, x: float) -> float:
        if x not in (0, 1):
            raise ValueError(f"a Bernoulli observation is 0 or 1, got {x!r}")
        return float(x)


@dataclass(frozen=True)
class StudentTModel:
    """Normal-Gamma prior on mean and precision; Student-t predictive.

    With ``log=True`` the model is on ``log(x)`` (positive values only),
    which suits costs and latencies: a price rise is a shift, whatever the
    price.  ``mu=None`` centres the prior on the first observation, so the
    prior needs no knowledge of the scale; ``beta / alpha`` is the prior
    guess at the variance (on the log scale with ``log=True``: the default
    ``0.1`` is a spread of about 30%).  Keep that guess at least as wide as
    the stream's real noise: a prior narrower than the noise makes a fresh
    segment fit any chance cluster of similar values better than the long
    run does, and raises false changes.

    The predictive for a segment with posterior ``(mu, kappa, alpha, beta)``
    is Student-t with ``2 alpha`` degrees of freedom, location ``mu`` and
    scale ``sqrt(beta (kappa + 1) / (alpha kappa))`` (Murphy, 2007).
    """

    mu: float | None = None
    kappa: float = 1.0
    alpha: float = 1.0
    beta: float = 0.1
    log: bool = False

    def __post_init__(self) -> None:
        if not (self.kappa > 0 and self.alpha > 0 and self.beta > 0):
            raise ValueError("kappa, alpha and beta must be > 0")

    def first(self, x: float) -> tuple[float, float, float, float]:
        mu = x if self.mu is None else self.mu
        return (mu, self.kappa, self.alpha, self.beta)

    def log_predictive(
        self, state: tuple[float, float, float, float], x: float
    ) -> float:
        mu, kappa, alpha, beta = state
        df = 2.0 * alpha
        scale = math.sqrt(beta * (kappa + 1.0) / (alpha * kappa))
        z = (x - mu) / scale
        return (
            math.lgamma((df + 1.0) / 2.0)
            - math.lgamma(df / 2.0)
            - 0.5 * (_LOG_PI + math.log(df))
            - math.log(scale)
            - (df + 1.0) / 2.0 * math.log1p(z * z / df)
        )

    def update(
        self, state: tuple[float, float, float, float], x: float
    ) -> tuple[float, float, float, float]:
        mu, kappa, alpha, beta = state
        kappa_1 = kappa + 1.0
        return (
            (kappa * mu + x) / kappa_1,
            kappa_1,
            alpha + 0.5,
            beta + kappa * (x - mu) ** 2 / (2.0 * kappa_1),
        )

    def check(self, x: float) -> float:
        value = float(x)
        if not math.isfinite(value):
            raise ValueError(f"observations must be finite, got {x!r}")
        if self.log:
            if value <= 0:
                raise ValueError(f"log=True needs positive observations, got {x!r}")
            return math.log(value)
        return value


@dataclass(frozen=True)
class ChangePoint:
    """A detected change.

    Attributes:
        start: Index (from 0, in the detector's stream) of the first
            observation of the new segment.
        detected_at: Index of the observation that tipped the posterior.
        probability: Posterior probability that a segment began after the
            previous one's start (by at least ``min_separation``).
    """

    start: int
    detected_at: int
    probability: float


def _logsumexp(values: Sequence[float]) -> float:
    top = max(values)
    if top == -math.inf:
        return top
    return top + math.log(math.fsum(math.exp(v - top) for v in values))


class ChangeDetector(Generic[S]):
    """Bayesian online change-point detection on one stream.

    ``run_length_posterior[i]`` is the posterior probability that the last
    ``i + 1`` observations form the current segment (run lengths from 1 to
    ``min(observations, max_run_length)``).  Past that bound the longest
    bucket stands for "at least ``max_run_length``": a run that outgrows it
    merges into it.  That bucket is never counted as a change.

    Args:
        model: The conjugate model of one segment.
        expected_run_length: The hazard's reciprocal: the prior expectation
            of observations between changes.
        threshold: The posterior probability of a new segment at which to
            raise a :class:`ChangePoint`.
        min_separation: A new segment must start at least this many
            observations after the current one's start.
        max_run_length: The longest run length kept.
    """

    def __init__(
        self,
        model: ConjugateModel[S],
        *,
        expected_run_length: float = 250.0,
        threshold: float = 0.9,
        min_separation: int = 5,
        max_run_length: int = 500,
    ) -> None:
        if not expected_run_length > 1.0:
            raise ValueError("expected_run_length must be > 1")
        if not 0.0 < threshold <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        if min_separation < 1:
            raise ValueError("min_separation must be >= 1")
        if max_run_length < 1:
            raise ValueError("max_run_length must be >= 1")
        self.model = model
        self.threshold = threshold
        self.min_separation = min_separation
        self.max_run_length = max_run_length
        hazard = 1.0 / expected_run_length
        self._log_h = math.log(hazard)
        self._log_1mh = math.log1p(-hazard)
        self._log_r: list[float] = []  # index i: run length i + 1
        self._states: list[S] = []
        self._prior: S | None = None
        self.observations = 0
        #: Index of the first observation of the current segment.
        self.segment_start = 0

    @property
    def run_length_posterior(self) -> tuple[float, ...]:
        return tuple(math.exp(v) for v in self._log_r)

    def update(self, x: float) -> ChangePoint | None:
        """Take one observation; a :class:`ChangePoint` if it tips the posterior."""
        value = self.model.check(x)
        model = self.model
        if self._prior is None:
            self._prior = model.first(value)
            self._log_r = [0.0]
            self._states = [model.update(self._prior, value)]
            self.observations = 1
            return None
        prior = self._prior
        grow = [
            lr + self._log_1mh + model.log_predictive(s, value)
            for lr, s in zip(self._log_r, self._states)
        ]
        fresh = self._log_h + model.log_predictive(prior, value)
        log_r = [fresh, *grow]
        states = [model.update(prior, value)]
        states.extend(model.update(s, value) for s in self._states)
        if len(log_r) > self.max_run_length:
            # Merge the run that outgrew the bound into the longest bucket,
            # which then means "at least max_run_length", keeping the state
            # of whichever carries more mass.  (Dropping it and
            # renormalising, as the reference implementation does, hands the
            # no-change hypothesis's mass to the short runs at the boundary
            # and raises a false change there.)
            k = self.max_run_length - 1
            keep = k if log_r[k] >= log_r[k + 1] else k + 1
            merged = _logsumexp([log_r[k], log_r[k + 1]])
            states[k] = states[keep]
            log_r[k] = merged
            del log_r[k + 1 :]
            del states[k + 1 :]
        total = _logsumexp(log_r)
        self._log_r = [v - total for v in log_r]
        self._states = states
        self.observations += 1
        return self._detect()

    def _detect(self) -> ChangePoint | None:
        t = self.observations
        # Run length r means the segment starts at index t - r; a change
        # after the current segment's start needs r <= t - start - sep.
        # The longest bucket stands for "at least that long": never a change.
        horizon = min(
            t - self.segment_start - self.min_separation, self.max_run_length - 1
        )
        if horizon < 1:
            return None
        head = self._log_r[:horizon]
        probability = math.exp(_logsumexp(head))
        if probability < self.threshold:
            return None
        best = max(range(len(head)), key=head.__getitem__)
        start = t - (best + 1)
        self.segment_start = start
        return ChangePoint(start=start, detected_at=t - 1, probability=probability)


#: The streams :class:`ChangeWatch` can watch in an observation.
STREAMS = ("failure", "cost", "duration_ms")


@dataclass(frozen=True)
class ChangeAlert:
    """A change in one stream of one action's observations.

    Attributes:
        action: The action.
        stream: ``"failure"``, ``"cost"`` or ``"duration_ms"``.
        context: The ``by`` values the stream is kept for (empty without).
        start: Index of the new segment's first observation in this stream.
        detected_at: Index of the observation that tipped the posterior.
        probability: The posterior probability of the change.
        first: The new segment's first observation.
        since: Its ``recorded_at`` (``None`` if it has none): pass it to
            :func:`~langgoap.calibration.load_observations` to recalibrate
            from the change on.
        before: Mean of the stream over the previous segment (as far back
            as the watch remembers); the failure rate for ``"failure"``.
        after: Mean of the stream since the change.
    """

    action: str
    stream: str
    context: Mapping[str, Any]
    start: int
    detected_at: int
    probability: float
    first: Mapping[str, Any]
    since: str | None
    before: float
    after: float


@dataclass
class _Stream:
    detector: ChangeDetector[Any]
    history: deque[tuple[int, Mapping[str, Any], float]]


def _default_model(stream: str) -> ConjugateModel[Any]:
    return BernoulliModel() if stream == "failure" else StudentTModel(log=True)


@dataclass
class ChangeWatch:
    """One :class:`ChangeDetector` per (action, stream, context).

    Feed it observations as :class:`~langgoap.calibration.CalibrationTracer`
    records them (``CalibrationTracer(watch=...)`` does) or as
    :func:`~langgoap.calibration.load_observations` returns them.  Costs and
    durations are watched on the log scale, so values that are not positive
    are skipped, as are observations without the stream's value.

    Args:
        by: Context keys to keep separate streams for (an observation's
            ``context``); usually the tracer's ``by``.
        streams: Which of :data:`STREAMS` to watch.
        models: A model per stream, overriding the defaults
            (:class:`BernoulliModel` for failures, ``StudentTModel(log=True)``
            for costs and durations).
        expected_run_length, threshold, min_separation, max_run_length:
            Each detector's settings (see :class:`ChangeDetector`).
        on_change: Called with every alert, for instance to page someone or
            to rebuild a snapshot.

    Thread-safe: observations are taken one at a time.
    """

    by: Sequence[str] = ()
    streams: Sequence[str] = STREAMS
    models: Mapping[str, ConjugateModel[Any]] = field(default_factory=dict)
    expected_run_length: float = 250.0
    threshold: float = 0.9
    min_separation: int = 5
    max_run_length: int = 500
    on_change: Callable[[ChangeAlert], Any] | None = None
    alerts: list[ChangeAlert] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        unknown = sorted(set(self.streams) - set(STREAMS))
        if unknown:
            raise ValueError(
                f"unknown streams {', '.join(unknown)}; choose from {', '.join(STREAMS)}"
            )
        self.by = tuple(self.by)
        self.streams = tuple(self.streams)
        self._streams: dict[tuple[str, str, tuple[Any, ...]], _Stream] = {}
        self._lock = threading.Lock()
        # Validate the settings once, not on the first observation.
        ChangeDetector(
            BernoulliModel(),
            expected_run_length=self.expected_run_length,
            threshold=self.threshold,
            min_separation=self.min_separation,
            max_run_length=self.max_run_length,
        )

    def observe(self, observation: Mapping[str, Any]) -> list[ChangeAlert]:
        """Take one observation; the alerts it raised (usually none)."""
        action = observation.get("action")
        if action is None:
            return []
        context = observation.get("context") or {}
        values = tuple(context.get(k) for k in self.by)
        raised = []
        with self._lock:
            for stream in self.streams:
                value = _value(observation, stream)
                if value is None:
                    continue
                key = (str(action), stream, values)
                state = self._streams.get(key)
                if state is None:
                    state = self._streams[key] = self._new(stream)
                alert = self._take(state, key, observation, value)
                if alert is not None:
                    raised.append(alert)
                    self.alerts.append(alert)
        for alert in raised:
            if self.on_change is not None:
                self.on_change(alert)
        return raised

    def observe_all(
        self, observations: Iterable[Mapping[str, Any]]
    ) -> list[ChangeAlert]:
        """:meth:`observe` each, oldest first; every alert raised."""
        return [a for o in observations for a in self.observe(o)]

    def since(self) -> dict[tuple[str, str], str]:
        """Where each changed stream's current segment starts.

        ``{(action, stream): recorded_at}``, the latest alert's
        :attr:`ChangeAlert.since` per action and stream, in the form
        :func:`~langgoap.calibration.build_snapshot` takes as ``since=``: a
        cost change then cuts the costs and keeps the failure history.  A
        change in one context cuts the stream in every context of the
        action, since snapshot windows are per action.  Alerts without a
        ``recorded_at`` are left out.
        """
        cuts: dict[tuple[str, str], str] = {}
        with self._lock:
            alerts = list(self.alerts)
        for alert in alerts:
            if alert.since is None:
                continue
            key = (alert.action, alert.stream)
            if key not in cuts or _moment(alert.since) > _moment(cuts[key]):
                cuts[key] = alert.since
        return cuts

    def _new(self, stream: str) -> _Stream:
        model = self.models.get(stream) or _default_model(stream)
        detector: ChangeDetector[Any] = ChangeDetector(
            model,
            expected_run_length=self.expected_run_length,
            threshold=self.threshold,
            min_separation=self.min_separation,
            max_run_length=self.max_run_length,
        )
        return _Stream(detector, deque(maxlen=self.max_run_length + 1))

    def _take(
        self,
        state: _Stream,
        key: tuple[str, str, tuple[Any, ...]],
        observation: Mapping[str, Any],
        value: float,
    ) -> ChangeAlert | None:
        index = state.detector.observations
        previous = state.detector.segment_start
        point = state.detector.update(value)
        state.history.append((index, observation, value))
        if point is None:
            return None
        before = [v for i, _, v in state.history if previous <= i < point.start]
        after = [v for i, _, v in state.history if i >= point.start]
        first = next(o for i, o, _ in state.history if i == point.start)
        action, stream, values = key
        return ChangeAlert(
            action=action,
            stream=stream,
            context=dict(zip(self.by, values)),
            start=point.start,
            detected_at=point.detected_at,
            probability=point.probability,
            first=first,
            since=first.get("recorded_at"),
            before=math.fsum(before) / len(before) if before else math.nan,
            after=math.fsum(after) / len(after),
        )


def _moment(recorded_at: str) -> datetime:
    return datetime.fromisoformat(recorded_at)


def _value(observation: Mapping[str, Any], stream: str) -> float | None:
    if stream == "failure":
        success = observation.get("success")
        return None if success is None else float(not success)
    raw = observation.get(stream)
    if raw is None:
        return None
    value = float(raw)
    return value if value > 0 and math.isfinite(value) else None
