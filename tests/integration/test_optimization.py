"""Multi-objective search over deployment knobs, in the simulator (#272)."""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import pytest

optuna = pytest.importorskip("optuna")

from langgoap import ActionSpec, GoalSpec  # noqa: E402
from langgoap.optimization import (  # noqa: E402
    OBJECTIVES,
    OptimizationReport,
    aoptimize,
    catalog_hash,
    dominates,
    optimize,
)
from langgoap.simulation import ActionTruth, Policy, Twin  # noqa: E402

GOAL = GoalSpec(conditions={"answered": True})
START = {"answered": False}


def providers() -> list[ActionSpec]:
    """Two interchangeable providers: cheap and flaky, dear and steady."""
    return [
        ActionSpec("answer_fast", {"answered": False}, {"answered": True}, cost=0.010),
        ActionSpec(
            "answer_strong", {"answered": False}, {"answered": True}, cost=0.030
        ),
    ]


TWIN = Twin(
    truths={
        "answer_fast": ActionTruth(failure_rate=0.4, latency_ms=100.0),
        "answer_strong": ActionTruth(failure_rate=0.02, latency_ms=800.0),
    }
)


def _dearer(name: str, cost: float) -> Any:
    def prepare(actions: list[ActionSpec]) -> list[ActionSpec]:
        return [
            dataclasses.replace(a, cost=cost) if a.name == name else a for a in actions
        ]

    return prepare


def space(trial: Any) -> Policy:
    """A conditional space: which provider to plan with first, and, only
    when it is the flaky one, how many attempts a run may make."""
    prefer = trial.suggest_categorical("prefer", ["fast", "strong"])
    if prefer == "fast":
        max_actions = trial.suggest_int("max_actions", 1, 3)
        return Policy("p", graph_kwargs={"max_actions": max_actions})
    return Policy(
        "p", prepare=_dearer("answer_fast", 0.05), graph_kwargs={"max_actions": 1}
    )


def _run(**kwargs: Any) -> OptimizationReport:
    options: dict[str, Any] = dict(
        start=START, twin=TWIN, trials=8, runs=40, seeds=3, sampler_seed=7
    )
    options.update(kwargs)
    return optimize(providers(), GOAL, space, **options)


@pytest.fixture(scope="module")
def default() -> OptimizationReport:
    """The default search, shared by the tests that only read it."""
    return _run()


class TestDominance:
    def test_a_higher_latency_is_worse(self) -> None:
        """Every objective has the right direction: a configuration that is
        slower and otherwise equal never wins (an inverted latency term
        prefers slower configurations)."""
        objectives = ("success_rate", "cost_per_success", "latency_p95_ms")
        quick = {"success_rate": 0.9, "cost_per_success": 1.0, "latency_p95_ms": 100}
        slow = {**quick, "latency_p95_ms": 900}
        assert dominates(quick, slow, objectives)
        assert not dominates(slow, quick, objectives)

    def test_success_is_maximised_and_costs_minimised(self) -> None:
        assert OBJECTIVES["success_rate"] == "maximize"
        assert OBJECTIVES["cost_per_success"] == "minimize"
        objectives = ("success_rate", "cost_per_success")
        assert dominates(
            {"success_rate": 1.0, "cost_per_success": 1.0},
            {"success_rate": 0.5, "cost_per_success": 1.0},
            objectives,
        )

    def test_equal_is_not_domination(self) -> None:
        same = {"success_rate": 1.0}
        assert not dominates(same, same, ("success_rate",))

    def test_an_unknown_objective_is_refused(self) -> None:
        with pytest.raises(ValueError, match="unknown objective"):
            _run(objectives=("speed",))


class TestTheSearch:
    def test_the_front_is_the_non_dominated_feasible_trials(
        self, default: OptimizationReport
    ) -> None:
        report = default
        objectives = report.objectives
        assert report.front
        for a in report.front:
            assert a.feasible
            assert not any(
                dominates(b.metrics, a.metrics, objectives) for b in report.front
            )
        for t in report.trials:
            if t.feasible and t not in report.front:
                assert any(
                    dominates(f.metrics, t.metrics, objectives) for f in report.front
                )

    def test_every_trial_runs_the_same_seeds_and_records_provenance(self) -> None:
        report = _run(snapshot_version="abc123")
        assert {t.seeds for t in report.trials} == {(0, 1, 2)}
        assert {t.catalog for t in report.trials} == {catalog_hash(providers())}
        assert {t.snapshot for t in report.trials} == {"abc123"}
        assert {t.sampler_seed for t in report.trials} == {7}
        assert [t.number for t in report.trials] == list(range(8))

    def test_the_same_sampler_seed_gives_the_same_search(
        self, default: OptimizationReport
    ) -> None:
        one, two = default, _run()
        assert [t.params for t in one.trials] == [t.params for t in two.trials]
        assert [t.metrics for t in one.trials] == [t.metrics for t in two.trials]

    def test_conditional_knobs_appear_only_when_they_apply(self) -> None:
        report = _run(trials=12)
        for t in report.trials:
            assert ("max_actions" in t.params) == (t.params["prefer"] == "fast")

    def test_intervals_bracket_the_estimate(self, default: OptimizationReport) -> None:
        for t in default.trials:
            for name in t.intervals:
                low, high = t.intervals[name]
                value = t.metrics[name]
                if math.isfinite(value):
                    assert low <= value <= high

    def test_a_budget_is_a_constraint_not_a_weight(self) -> None:
        report = _run(budgets={"cost_per_success": 0.025})
        dear = [t for t in report.trials if t.params["prefer"] == "strong"]
        assert dear, "the sampler should try the steady provider"
        for t in dear:
            assert not t.feasible
            assert t.violations["cost_per_success"] > 0
            assert t not in report.front

    def test_a_minimum_success_rate_is_a_budget_too(self) -> None:
        report = _run(budgets={"success_rate": 0.9})
        for t in report.trials:
            assert t.feasible == (t.metrics["success_rate"] >= 0.9)

    def test_the_front_beats_a_hand_configuration(self) -> None:
        hand = Policy(
            "hand",
            prepare=_dearer("answer_fast", 0.05),
            graph_kwargs={"max_actions": 1},
        )
        report = _run(objectives=("success_rate", "cost_per_success"), baseline=hand)
        assert report.baseline is not None
        better = report.beats_baseline()
        assert better
        for t in better:
            assert dominates(t.metrics, report.baseline.metrics, report.objectives)

    def test_the_report_renders(self, default: OptimizationReport) -> None:
        md = default.to_markdown()
        assert "| trial |" in md and "front" in md


class TestPersistence:
    def test_a_study_resumes_from_its_storage(self, tmp_path: Path) -> None:
        storage = f"sqlite:///{tmp_path / 'study.db'}"
        first = _run(trials=4, storage=storage, study_name="s")
        second = _run(trials=3, storage=storage, study_name="s")
        assert len(second.trials) == 7
        assert second.trials[:4] == first.trials

    def test_each_trial_is_reported_as_it_finishes(self) -> None:
        seen: list[int] = []
        _run(trials=3, on_trial=lambda t: seen.append(t.number))
        assert seen == [0, 1, 2]


class TestAsync:
    async def test_async_gives_the_same_report(self) -> None:
        sync = _run(trials=4)
        options: dict[str, Any] = dict(
            start=START, twin=TWIN, trials=4, runs=40, seeds=3, sampler_seed=7
        )
        async_ = await aoptimize(providers(), GOAL, space, **options)
        assert async_.trials == sync.trials


class TestEdges:
    def test_a_pruned_combination_is_skipped(self) -> None:
        def no_strong(trial: Any) -> Policy:
            policy = space(trial)
            if trial.params["prefer"] == "strong":
                raise optuna.TrialPruned()
            return policy

        report = optimize(
            providers(), GOAL, no_strong, start=START, twin=TWIN, trials=8, runs=10,
            seeds=2, sampler_seed=7,
        )  # fmt: skip
        assert report.trials
        assert all(t.params["prefer"] == "fast" for t in report.trials)

    def test_a_failing_simulation_raises_and_marks_the_trial(
        self, tmp_path: Path
    ) -> None:
        def broken(actions: list[ActionSpec]) -> list[ActionSpec]:
            raise RuntimeError("bad knob")

        storage = f"sqlite:///{tmp_path / 'study.db'}"
        with pytest.raises(RuntimeError, match="bad knob"):
            optimize(
                providers(), GOAL, lambda trial: Policy("p", prepare=broken),
                start=START, twin=TWIN, trials=2, runs=2, seeds=1,
                storage=storage, study_name="s",
            )  # fmt: skip
        study = optuna.load_study(study_name="s", storage=storage)
        assert [t.state for t in study.trials] == [optuna.trial.TrialState.FAIL]
