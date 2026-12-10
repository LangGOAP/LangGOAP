"""BayesianSnapshot: posterior calibration beside the point estimates (#272)."""

from __future__ import annotations

import json
import logging
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.calibration import build_snapshot
from langgoap.posterior import BayesianSnapshot, Priors, build_bayesian_snapshot


def _obs(
    action: str,
    success: bool,
    cost: float | None = None,
    *,
    context: dict[str, Any] | None = None,
    outcome: dict[str, Any] | None = None,
    duration_ms: float | None = None,
) -> dict[str, Any]:
    o: dict[str, Any] = {"action": action, "success": success}
    if cost is not None:
        o.update(cost=cost, cost_metric="usd")
    if context is not None:
        o["context"] = context
    if outcome is not None:
        o["outcome"] = outcome
    if duration_ms is not None:
        o["duration_ms"] = duration_ms
    return o


def _lognormal(action: str, n: int, mu: float, sigma: float, seed: int) -> list[Any]:
    rng = random.Random(seed)
    return [_obs(action, True, math.exp(rng.gauss(mu, sigma))) for _ in range(n)]


class TestFailureRate:
    def test_the_posterior_is_beta_on_the_counts(self) -> None:
        snap = build_bayesian_snapshot([_obs("a", False)] * 2 + [_obs("a", True)] * 8)
        post = snap.posterior("a")
        assert post.failure == (3.0, 9.0)
        assert post.failure_rate == pytest.approx(0.25)

    def test_no_failure_seen_is_not_a_zero_rate(self) -> None:
        observations = [_obs("a", True)] * 9
        assert build_snapshot(observations).stats("a").failure_rate == 0.0
        post = build_bayesian_snapshot(observations).posterior("a")
        assert post.failure_rate == pytest.approx(1 / 11)

    def test_the_credible_interval_is_exact(self) -> None:
        # Beta(1, 10): the CDF is 1 - (1 - x)^10, so quantiles are closed form.
        post = build_bayesian_snapshot([_obs("a", True)] * 9).posterior("a")
        lo, hi = post.failure_interval(0.9)
        assert lo == pytest.approx(1 - 0.95 ** (1 / 10), abs=1e-9)
        assert hi == pytest.approx(1 - 0.05 ** (1 / 10), abs=1e-9)

    def test_the_interval_narrows_with_evidence(self) -> None:
        few = build_bayesian_snapshot([_obs("a", False)] + [_obs("a", True)] * 4)
        many = build_bayesian_snapshot([_obs("a", False)] * 20 + [_obs("a", True)] * 80)
        (a, b), (c, d) = (
            few.posterior("a").failure_interval(),
            many.posterior("a").failure_interval(),
        )
        assert d - c < b - a

    def test_the_prior_is_configurable(self) -> None:
        snap = build_bayesian_snapshot([_obs("a", True)], priors=Priors(failure=(2, 2)))
        assert snap.posterior("a").failure == (2.0, 3.0)


class TestPooling:
    def _observations(self) -> list[dict[str, Any]]:
        north = [_obs("ship", False, context={"region": "north"})] * 8 + [
            _obs("ship", True, context={"region": "north"})
        ] * 190
        south = [_obs("ship", False, context={"region": "south"})] * 2
        return north + south

    def test_a_sparse_context_borrows_from_the_others(self) -> None:
        snap = build_bayesian_snapshot(self._observations(), by=["region"])
        # Prior from the other contexts: (1 + 8) / (2 + 198), five
        # pseudo-observations of it, then two failures.
        m = 9 / 200
        south = snap.posterior("ship", {"region": "south"})
        assert south.failure == pytest.approx((5 * m + 2, 5 * (1 - m)))
        assert south.failure_rate == pytest.approx((5 * m + 2) / 7)
        # Two failures out of two: the point estimate says always.
        point = build_snapshot(self._observations(), by=["region"])
        assert point.stats("ship", {"region": "south"}).failure_rate == 1.0

    def test_more_pooling_pulls_harder(self) -> None:
        weak = build_bayesian_snapshot(
            self._observations(), by=["region"], priors=Priors(pooling=1)
        )
        strong = build_bayesian_snapshot(
            self._observations(), by=["region"], priors=Priors(pooling=50)
        )
        south = {"region": "south"}
        assert (
            strong.posterior("ship", south).failure_rate
            < weak.posterior("ship", south).failure_rate
        )

    def test_an_unseen_context_falls_back_to_the_action(self) -> None:
        snap = build_bayesian_snapshot(self._observations(), by=["region"])
        assert snap.posterior("ship", {"region": "east"}) == snap.posterior("ship")

    def test_pooling_must_be_positive(self) -> None:
        with pytest.raises(ValueError, match="pooling"):
            Priors(pooling=0)


class TestOutcomes:
    def test_the_dirichlet_adds_the_counts_to_the_prior(self) -> None:
        observations = [_obs("look", True, outcome={"found": True})] * 3 + [
            _obs("look", True, outcome={"found": False})
        ]
        post = build_bayesian_snapshot(observations).posterior("look")
        assert post.outcome_alphas == (
            (('{"found":true}'), 3.5),
            ('{"found":false}', 1.5),
        )
        assert post.outcome_probabilities() == [
            ({"found": True}, pytest.approx(0.7)),
            ({"found": False}, pytest.approx(0.3)),
        ]


class TestCosts:
    def test_the_cost_posterior_recovers_a_lognormal_mean(self) -> None:
        snap = build_bayesian_snapshot(_lognormal("a", 400, 0.0, 0.5, seed=1))
        true_mean = math.exp(0.5**2 / 2)
        post = snap.posterior("a")
        assert post.cost_quantile(0.5) == pytest.approx(true_mean, rel=0.05)
        assert post.cost_quantile(0.05) < true_mean < post.cost_quantile(0.95)

    def test_the_cost_interval_narrows_with_evidence(self) -> None:
        few = build_bayesian_snapshot(_lognormal("a", 5, 0.0, 0.5, seed=2))
        many = build_bayesian_snapshot(_lognormal("a", 500, 0.0, 0.5, seed=2))

        def width(s: BayesianSnapshot) -> float:
            p = s.posterior("a")
            return p.cost_quantile(0.95) - p.cost_quantile(0.05)

        assert width(many) < width(few) / 3

    def test_quantiles_are_deterministic(self) -> None:
        observations = _lognormal("a", 20, 1.0, 0.3, seed=3)
        one = build_bayesian_snapshot(observations).posterior("a")
        two = build_bayesian_snapshot(list(reversed(observations))).posterior("a")
        assert one.cost_quantile(0.95) == two.cost_quantile(0.95)

    def test_a_non_positive_cost_leaves_the_cost_unmodelled(self) -> None:
        snap = build_bayesian_snapshot([_obs("a", True, 0.0), _obs("a", True, 1.0)])
        assert snap.posterior("a").log_cost is None
        with pytest.raises(ValueError, match="positive"):
            snap.posterior("a").cost_quantile(0.5)

    def test_durations_are_modelled_too(self) -> None:
        snap = build_bayesian_snapshot(
            [_obs("a", True, duration_ms=100.0), _obs("a", True, duration_ms=120.0)]
        )
        assert snap.posterior("a").duration_quantile(0.5) == pytest.approx(110, rel=0.1)


def _cheap_but_unsure() -> list[dict[str, Any]]:
    """`risky` looks cheaper on three noisy runs; `steady` is known well."""
    risky = [_obs("risky", True, c) for c in (0.4, 1.0, 1.9)]
    steady = _lognormal("steady", 300, math.log(1.3), 0.05, seed=4)
    return risky + steady


ACTIONS = [
    ActionSpec("risky", {}, {"shipped": True}, cost=1.0),
    ActionSpec("steady", {}, {"shipped": True}, cost=1.0),
    ActionSpec("never_seen", {}, {"other": True}, cost=7.0),
]


class TestApplyCosts:
    def test_the_median_and_a_risk_averse_quantile_choose_differently(self) -> None:
        snap = build_bayesian_snapshot(_cheap_but_unsure())
        goal = GoalSpec({"shipped": True})
        median = snap.apply_costs(ACTIONS)
        careful = snap.apply_costs(ACTIONS, statistic="q95")
        risky = {a.name: a.cost for a in median}["risky"]
        assert risky < {a.name: a.cost for a in median}["steady"]
        assert {a.name: a.cost for a in careful}["risky"] > risky
        assert GoapGraph(median).invoke(goal, {})["plan"].action_names == ["risky"]
        assert GoapGraph(careful).invoke(goal, {})["plan"].action_names == ["steady"]

    def test_an_unseen_action_keeps_its_cost(self) -> None:
        snap = build_bayesian_snapshot(_cheap_but_unsure())
        costs = {a.name: a.cost for a in snap.apply_costs(ACTIONS)}
        assert costs["never_seen"] == 7.0

    def test_failures_inflate_the_cost_per_success(self) -> None:
        observations = [_obs("a", s, 1.0) for s in [True] * 6 + [False] * 4]
        snap = build_bayesian_snapshot(observations)
        action = [ActionSpec("a", {}, {"x": True})]
        (plain,) = snap.apply_costs(action)
        (inflated,) = snap.apply_costs(action, account_for_failures=True)
        # Beta(5, 7): the cost per success is about 1 / (1 - 0.4) per attempt.
        assert inflated.cost == pytest.approx(plain.cost / (1 - 0.41), rel=0.05)

    def test_contexts_give_a_frozen_cost_function(self) -> None:
        observations = [
            _obs("a", True, 1.0, context={"region": "n"}),
            _obs("a", True, 1.1, context={"region": "n"}),
            _obs("a", True, 5.0, context={"region": "s"}),
            _obs("a", True, 5.5, context={"region": "s"}),
        ]
        snap = build_bayesian_snapshot(observations, by=["region"])
        (a,) = snap.apply_costs([ActionSpec("a", {}, {"x": True})])
        assert a.cost_keys == frozenset({"region"})
        assert callable(a.cost)
        assert a.cost({"region": "n"}) < a.cost({"region": "s"})

    def test_without_a_metric_there_are_no_costs(self) -> None:
        snap = build_bayesian_snapshot([_obs("a", True)])
        with pytest.raises(ValueError, match="no cost metric"):
            snap.apply_costs(ACTIONS)

    def test_an_unknown_statistic_is_refused(self) -> None:
        snap = build_bayesian_snapshot(_cheap_but_unsure())
        with pytest.raises(ValueError, match="statistic"):
            snap.apply_costs(ACTIONS, statistic="mean")

    def test_an_unmodelled_cost_is_kept_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        snap = build_bayesian_snapshot([_obs("a", True, 0.0)])
        with caplog.at_level(logging.WARNING):
            (a,) = snap.apply_costs([ActionSpec("a", {}, {"x": True}, cost=2.0)])
        assert a.cost == 2.0
        assert "no positive" in caplog.text


class TestTransitionModel:
    def test_samples_follow_the_posterior_predictive(self) -> None:
        observations = [_obs("look", True, outcome={"found": True})] * 6 + [
            _obs("look", False)
        ] * 2
        model = build_bayesian_snapshot(observations).transition_model()
        action = ActionSpec("look", {}, {"found": True})
        rng = random.Random(0)
        counts = Counter(
            json.dumps(dict(model.sample({}, action, rng))) for _ in range(20000)
        )
        # Predictive failure: Beta(3, 7) mean 0.3.
        assert counts["{}"] / 20000 == pytest.approx(0.3, abs=0.015)
        assert model.expected({}, action) == {"found": True}

    def test_a_failure_never_seen_can_still_be_drawn(self) -> None:
        model = build_bayesian_snapshot(
            [_obs("a", True, outcome={"x": True})] * 9
        ).transition_model()
        action = ActionSpec("a", {}, {"x": True})
        rng = random.Random(1)
        draws = [dict(model.sample({}, action, rng)) for _ in range(4000)]
        assert draws.count({}) / 4000 == pytest.approx(1 / 11, abs=0.02)

    def test_an_unseen_action_samples_its_declared_effects(self) -> None:
        model = build_bayesian_snapshot([_obs("a", True)]).transition_model()
        other = ActionSpec("b", {}, {"y": 1})
        assert model.sample({}, other, random.Random(0)) == {"y": 1}


class TestContract:
    def test_the_version_ignores_order_and_follows_content(self) -> None:
        observations = _cheap_but_unsure()
        one = build_bayesian_snapshot(observations)
        assert one.version == build_bayesian_snapshot(observations[::-1]).version
        assert one.version != build_bayesian_snapshot(observations[:-1]).version
        assert (
            one.version
            != build_bayesian_snapshot(observations, priors=Priors(pooling=9)).version
        )

    def test_round_trip_and_tamper_check(self, tmp_path: Path) -> None:
        snap = build_bayesian_snapshot(
            _cheap_but_unsure() + [_obs("x", True, 1.0, context={"r": "n"})], by=["r"]
        )
        path = tmp_path / "posterior.json"
        snap.save(path)
        assert BayesianSnapshot.load(path) == snap
        data = json.loads(path.read_text())
        data["actions"]["risky"]["failures"] = 3
        with pytest.raises(ValueError, match="edited"):
            BayesianSnapshot.from_dict(data)

    def test_parent_and_diff(self) -> None:
        first = build_bayesian_snapshot([_obs("a", True, 1.0)] * 10)
        second = build_bayesian_snapshot(
            [_obs("a", True, 1.0)] * 10 + [_obs("a", False, 1.0)] * 5, previous=first
        )
        assert second.parent_version == first.version
        diff = second.diff(first)
        assert set(diff.changed["a"]) >= {"attempts", "failures", "failure_rate"}
        assert first.diff(first).is_empty

    def test_markdown_reports_credible_intervals(self) -> None:
        md = build_bayesian_snapshot(_cheap_but_unsure()).to_markdown()
        assert "| risky | 3 | 20% [" in md
        assert "90% credible" in md

    def test_point_estimates_agree_with_the_point_snapshot(self) -> None:
        observations = _cheap_but_unsure()
        point = build_snapshot(observations)
        post = build_bayesian_snapshot(observations)
        for name in ("risky", "steady"):
            assert post.posterior(name).attempts == point.stats(name).attempts
            assert post.posterior(name).failures == point.stats(name).failures

    def test_an_unknown_action_is_a_key_error(self) -> None:
        with pytest.raises(KeyError, match="no observations"):
            build_bayesian_snapshot([_obs("a", True)]).posterior("b")


class TestCostPooling:
    def _region(self, region: str, costs: list[float]) -> list[dict[str, Any]]:
        return [_obs("a", True, c, context={"region": region}) for c in costs]

    def test_contexts_that_clearly_differ_borrow_little(self) -> None:
        snap = build_bayesian_snapshot(
            self._region("n", [1.0, 1.1, 0.95]) + self._region("s", [5.0, 5.5, 5.2]),
            by=["region"],
        )
        north = snap.posterior("a", {"region": "n"}).cost_quantile(0.5)
        assert north == pytest.approx(1.02, rel=0.1)

    def test_a_noisy_sparse_context_is_pulled_toward_agreeing_ones(self) -> None:
        rng = random.Random(5)
        many = [
            obs
            for r in ("a", "b", "c", "d")
            for obs in self._region(
                r, [math.exp(rng.gauss(0.0, 0.5)) for _ in range(40)]
            )
        ]
        snap = build_bayesian_snapshot(many + self._region("e", [3.0]), by=["region"])
        lone = snap.posterior("a", {"region": "e"}).cost_quantile(0.5)
        assert 1.2 < lone < 3.0


class TestExactness:
    def test_beta_quantiles_are_symmetric_and_centred(self) -> None:
        even = build_bayesian_snapshot([_obs("a", False), _obs("a", True)])
        lo, hi = even.posterior("a").failure_interval(0.5)  # Beta(2, 2)
        assert (lo + hi) == pytest.approx(1.0, abs=1e-9)
        skew = build_bayesian_snapshot([_obs("a", False)] * 2 + [_obs("a", True)] * 8)
        flip = build_bayesian_snapshot([_obs("a", False)] * 8 + [_obs("a", True)] * 2)
        a_lo, a_hi = skew.posterior("a").failure_interval()
        b_lo, b_hi = flip.posterior("a").failure_interval()
        assert (a_lo, a_hi) == pytest.approx((1 - b_hi, 1 - b_lo), abs=1e-9)

    def test_a_since_window_restarts_the_cost_stream_only(self) -> None:
        def at(minute: int, **kw: Any) -> dict[str, Any]:
            return {
                **_obs("a", **kw),
                "recorded_at": f"2026-01-01T00:{minute:02d}:00+00:00",
            }

        observations = [at(m, success=m % 5 != 0, cost=1.0) for m in range(30)] + [
            at(m, success=True, cost=3.0) for m in range(30, 40)
        ]
        snap = build_bayesian_snapshot(
            observations, since={("a", "cost"): "2026-01-01T00:30:00+00:00"}
        )
        post = snap.posterior("a")
        assert post.attempts == 40 and post.failures == 6
        assert post.costs == 10
        assert post.cost_quantile(0.5) == pytest.approx(3.0, rel=0.05)
