"""Bayesian online change-point detection (Adams & MacKay, 2007), #272.

The recursion is checked against the exact posterior over segmentations,
computed by enumerating every segmentation of a short series with the
closed-form segment marginals (Beta-Bernoulli; Normal-Gamma, Murphy 2007),
the oracle ``hildensia/bayesian_changepoint_detection``'s tests use.
"""

from __future__ import annotations

import itertools
import math
import random
from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from langgoap.changepoint import (
    BernoulliModel,
    ChangeAlert,
    ChangeDetector,
    ChangeWatch,
    StudentTModel,
)

LOG_2PI = math.log(2 * math.pi)


def _logsumexp(values: list[float]) -> float:
    top = max(values)
    if top == -math.inf:
        return top
    return top + math.log(sum(math.exp(v - top) for v in values))


def bernoulli_marginal(xs: list[int], a: float, b: float) -> float:
    k, n = sum(xs), len(xs)
    return (
        math.lgamma(a + k)
        + math.lgamma(b + n - k)
        - math.lgamma(a + b + n)
        - (math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    )


def normal_gamma_marginal(
    xs: list[float], mu0: float, kappa0: float, alpha0: float, beta0: float
) -> float:
    n = len(xs)
    mean = sum(xs) / n
    ss = sum((x - mean) ** 2 for x in xs)
    kappa_n = kappa0 + n
    beta_n = beta0 + ss / 2 + kappa0 * n * (mean - mu0) ** 2 / (2 * kappa_n)
    alpha_n = alpha0 + n / 2
    return (
        math.lgamma(alpha_n)
        - math.lgamma(alpha0)
        + alpha0 * math.log(beta0)
        - alpha_n * math.log(beta_n)
        + 0.5 * (math.log(kappa0) - math.log(kappa_n))
        - n / 2 * LOG_2PI
    )


def exact_run_length_posterior(
    xs: list[Any], marginal: Any, hazard: float
) -> list[float]:
    """P(run length = r | xs) by enumerating every segmentation.

    Under a constant hazard each of the transitions between observations is
    a change (probability ``hazard``) or not; the current run length is the
    length of the last segment.
    """
    t = len(xs)
    weights = [-math.inf] * (t + 1)
    for bits in itertools.product([0, 1], repeat=t - 1):
        starts = [0] + [i + 1 for i in range(t - 1) if bits[i]]
        ends = starts[1:] + [t]
        lp = sum(marginal(xs[s:e]) for s, e in zip(starts, ends))
        k = len(starts) - 1
        lp += k * math.log(hazard) + (t - 1 - k) * math.log1p(-hazard)
        r = t - starts[-1]
        weights[r] = _logsumexp([weights[r], lp])
    total = _logsumexp(weights)
    return [math.exp(w - total) for w in weights]


class TestTheRecursionIsExact:
    @pytest.mark.parametrize("seed", range(3))
    def test_bernoulli_matches_enumeration(self, seed: int) -> None:
        rng = random.Random(seed)
        xs = [int(rng.random() < 0.3) for _ in range(5)] + [
            int(rng.random() < 0.8) for _ in range(4)
        ]
        detector = ChangeDetector(
            BernoulliModel(alpha=1.0, beta=1.0), expected_run_length=4.0
        )

        for x in xs:
            detector.update(x)

        expected = exact_run_length_posterior(
            xs, lambda seg: bernoulli_marginal(seg, 1.0, 1.0), 0.25
        )
        assert detector.run_length_posterior == pytest.approx(expected[1:], abs=1e-12)

    @pytest.mark.parametrize("seed", range(3))
    def test_student_t_matches_enumeration(self, seed: int) -> None:
        rng = random.Random(seed)
        xs = [rng.gauss(0.0, 1.0) for _ in range(5)] + [
            rng.gauss(3.0, 1.0) for _ in range(4)
        ]
        detector = ChangeDetector(
            StudentTModel(mu=0.0, kappa=1.0, alpha=1.0, beta=1.0),
            expected_run_length=5.0,
        )

        for x in xs:
            detector.update(x)

        expected = exact_run_length_posterior(
            xs, lambda seg: normal_gamma_marginal(seg, 0.0, 1.0, 1.0, 1.0), 0.2
        )
        assert detector.run_length_posterior == pytest.approx(expected[1:], abs=1e-10)

    def test_the_log_transform_is_the_model_on_log_values(self) -> None:
        xs = [0.010, 0.011, 0.009, 0.025, 0.026]
        on_logs = ChangeDetector(StudentTModel(mu=-4.6, beta=0.05, log=True))
        plain = ChangeDetector(StudentTModel(mu=-4.6, beta=0.05))

        for x in xs:
            on_logs.update(x)
            plain.update(math.log(x))

        assert on_logs.run_length_posterior == pytest.approx(plain.run_length_posterior)


class TestDetection:
    def test_a_price_jump_is_detected_within_a_few_observations(self) -> None:
        rng = random.Random(0)
        detector = ChangeDetector(StudentTModel(log=True), expected_run_length=200.0)
        prices = [0.010 * rng.uniform(0.97, 1.03) for _ in range(100)]
        prices += [0.025 * rng.uniform(0.97, 1.03) for _ in range(50)]

        alerts = [a for a in (detector.update(p) for p in prices) if a is not None]

        assert len(alerts) == 1
        (alert,) = alerts
        assert alert.start == 100
        assert alert.detected_at - alert.start <= 5
        assert alert.probability >= 0.9

    def test_a_failure_rate_shift_is_detected(self) -> None:
        rng = random.Random(1)
        detector = ChangeDetector(BernoulliModel(), expected_run_length=300.0)
        xs = [int(rng.random() < 0.05) for _ in range(300)]
        xs += [int(rng.random() < 0.5) for _ in range(150)]

        alerts = [a for a in (detector.update(x) for x in xs) if a is not None]

        assert len(alerts) == 1
        assert abs(alerts[0].start - 300) <= 15
        assert alerts[0].detected_at < 360

    def test_a_stationary_stream_raises_no_alert(self) -> None:
        for seed in range(5):
            rng = random.Random(seed)
            failures = ChangeDetector(BernoulliModel(), expected_run_length=300.0)
            costs = ChangeDetector(StudentTModel(log=True), expected_run_length=300.0)
            for _ in range(1000):
                assert failures.update(int(rng.random() < 0.2)) is None
                assert costs.update(math.exp(rng.gauss(-4.6, 0.2))) is None

    def test_two_changes_give_two_alerts(self) -> None:
        detector = ChangeDetector(
            StudentTModel(log=True, beta=0.01), expected_run_length=100.0
        )
        prices = [0.01] * 60 + [0.03] * 60 + [0.01] * 60

        alerts = [a for a in (detector.update(p) for p in prices) if a is not None]

        assert [a.start for a in alerts] == [60, 120]
        assert detector.segment_start == 120

    def test_a_bounded_run_length_still_detects_late_changes(self) -> None:
        detector = ChangeDetector(
            StudentTModel(log=True), expected_run_length=200.0, max_run_length=50
        )
        prices = [0.01] * 400 + [0.03] * 20

        alerts = [a for a in (detector.update(p) for p in prices) if a is not None]

        assert len(detector.run_length_posterior) == 50
        assert [a.start for a in alerts] == [400]

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"expected_run_length": 1.0},
            {"threshold": 0.0},
            {"threshold": 1.5},
            {"min_separation": 0},
            {"max_run_length": 0},
        ],
    )
    def test_bad_settings_are_refused(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError):
            ChangeDetector(BernoulliModel(), **kwargs)

    @pytest.mark.parametrize(
        "make",
        [
            lambda: BernoulliModel(alpha=0.0),
            lambda: StudentTModel(kappa=0.0),
            lambda: StudentTModel(alpha=-1.0),
            lambda: StudentTModel(beta=0.0),
        ],
    )
    def test_bad_priors_are_refused(self, make: Any) -> None:
        with pytest.raises(ValueError):
            make()

    def test_bad_values_are_refused(self) -> None:
        with pytest.raises(ValueError):
            ChangeDetector(BernoulliModel()).update(2)
        with pytest.raises(ValueError):
            ChangeDetector(StudentTModel(log=True)).update(0.0)
        with pytest.raises(ValueError):
            ChangeDetector(StudentTModel()).update(math.nan)


def _obs(
    action: str,
    i: int,
    *,
    success: bool = True,
    cost: float | None = None,
    duration_ms: float | None = None,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    at = datetime(2026, 12, 1, tzinfo=timezone.utc) + timedelta(minutes=i)
    out: dict[str, Any] = {
        "action": action,
        "success": success,
        "recorded_at": at.isoformat(),
    }
    if cost is not None:
        out["cost"] = cost
    if duration_ms is not None:
        out["duration_ms"] = duration_ms
    if context is not None:
        out["context"] = context
    return out


class TestChangeWatch:
    def test_an_alert_names_the_stream_and_where_to_recalibrate_from(self) -> None:
        watch = ChangeWatch()
        observations = [_obs("lookup", i, cost=0.01) for i in range(80)]
        observations += [_obs("lookup", 80 + i, cost=0.025) for i in range(10)]

        alerts = [a for o in observations for a in watch.observe(o)]

        (alert,) = alerts
        assert isinstance(alert, ChangeAlert)
        assert (alert.action, alert.stream, alert.context) == ("lookup", "cost", {})
        assert alert.since == observations[80]["recorded_at"]
        assert alert.first == observations[80]
        assert alert.before == pytest.approx(0.01)
        assert alert.after == pytest.approx(0.025)
        assert watch.alerts == [alert]

    def test_streams_are_watched_separately_per_action_and_context(self) -> None:
        watch = ChangeWatch(by=("peak",))
        alerts = []
        for i in range(200):
            peak = i % 2 == 0
            # Only off-peak latency changes, from observation 100 on.
            slow = (not peak) and i >= 100
            alerts += watch.observe(
                _obs(
                    "a", i, duration_ms=900.0 if slow else 200.0, context={"peak": peak}
                )
            )
            alerts += watch.observe(_obs("b", i, duration_ms=200.0))

        (alert,) = alerts
        assert (alert.action, alert.stream, alert.context) == (
            "a",
            "duration_ms",
            {"peak": False},
        )
        assert alert.since == _obs("a", 101)["recorded_at"]

    def test_failures_are_watched(self) -> None:
        rng = random.Random(3)
        watch = ChangeWatch(streams=("failure",))
        alerts = []
        for i in range(500):
            rate = 0.05 if i < 250 else 0.6
            alerts += watch.observe(_obs("pay", i, success=rng.random() >= rate))

        (alert,) = alerts
        assert alert.stream == "failure"
        assert alert.before < 0.1 < 0.4 < alert.after

    def test_the_callback_hears_every_alert(self) -> None:
        heard: list[ChangeAlert] = []
        watch = ChangeWatch(on_change=heard.append)

        for i in range(60):
            watch.observe(_obs("x", i, cost=0.01 if i < 40 else 0.05))

        assert heard == watch.alerts and len(heard) == 1

    def test_observations_without_a_stream_value_are_skipped(self) -> None:
        watch = ChangeWatch()

        assert watch.observe(_obs("x", 0)) == []
        assert watch.observe({"action": "x", "success": True, "cost": 0.0}) == []
        assert watch.observe({"action": "x", "success": True, "cost": None}) == []

    def test_unknown_streams_are_refused(self) -> None:
        with pytest.raises(ValueError, match="tokens"):
            ChangeWatch(streams=("tokens",))

    def test_since_gives_the_latest_change_per_action_and_stream(self) -> None:
        watch = ChangeWatch(by=("peak",), streams=("cost", "duration_ms"))
        for i in range(300):
            peak = i % 2 == 0
            # Off-peak costs change at 80 and peak costs at 160; one action's
            # durations change at 200.  Another action never changes.
            if peak:
                cost = 0.01 if i < 160 else 0.05
            else:
                cost = 0.01 if i < 80 else 0.03
            watch.observe(
                _obs("a", i, cost=cost, duration_ms=200.0, context={"peak": peak})
            )
            watch.observe(
                _obs("b", i, cost=0.02, duration_ms=200.0 if i < 200 else 800.0)
            )

        starts = sorted((a.action, a.stream, a.since) for a in watch.alerts)
        assert starts == [
            ("a", "cost", _obs("a", 81)["recorded_at"]),
            ("a", "cost", _obs("a", 160)["recorded_at"]),
            ("b", "duration_ms", _obs("b", 200)["recorded_at"]),
        ]
        assert watch.since() == {
            ("a", "cost"): _obs("a", 160)["recorded_at"],
            ("b", "duration_ms"): _obs("b", 200)["recorded_at"],
        }

    def test_since_is_empty_without_alerts_and_skips_untimed_ones(self) -> None:
        watch = ChangeWatch(streams=("cost",))
        assert watch.since() == {}
        for i in range(60):
            watch.observe(
                {"action": "x", "success": True, "cost": 0.01 if i < 40 else 0.05}
            )
        assert len(watch.alerts) == 1 and watch.alerts[0].since is None
        assert watch.since() == {}


class TestChangeWatchOptions:
    def test_observe_all_takes_a_history_oldest_first(self) -> None:
        history = [_obs("x", i, cost=0.01 if i < 50 else 0.04) for i in range(70)]

        alerts = ChangeWatch().observe_all(history)

        assert [a.since for a in alerts] == [history[50]["recorded_at"]]

    def test_a_stream_uses_the_model_it_is_given(self) -> None:
        seen: list[float] = []

        class Spy(StudentTModel):
            def check(self, x: float) -> float:
                seen.append(x)
                return super().check(x)

        watch = ChangeWatch(
            streams=("cost", "duration_ms"), models={"cost": Spy(log=False)}
        )

        watch.observe(_obs("x", 0, cost=0.5, duration_ms=200.0))

        # The override sees raw costs; durations keep the default model.
        assert seen == [0.5]
