"""What-if simulation through the real runtime (#272).

A *twin* says what really happens when an action runs (its failure rate,
cost, latency and outcome), scenarios change that world, and every run goes
through a compiled ``GoapGraph``: the planner, executor, observer and
replanning behave as in production, only the action bodies are simulated.
"""

from __future__ import annotations

import dataclasses
import math
from datetime import datetime, timedelta
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec
from langgoap.calibration import build_snapshot
from langgoap.changepoint import ChangeWatch
from langgoap.simulation import (
    SIMULATED_EPOCH,
    ActionTruth,
    FailureRate,
    Latency,
    Policy,
    PriceChange,
    RandomFact,
    RunRecord,
    Scenario,
    SetFact,
    SimulationReport,
    Twin,
    asimulate,
    price_break_even,
    simulate,
)
from langgoap.tracing.null import NullTracer

GOAL = GoalSpec(conditions={"answered": True})
START = {"answered": False}


def providers(fast: float = 0.010, strong: float = 0.030) -> list[ActionSpec]:
    """Two interchangeable providers (or carriers): cheap and dear."""
    return [
        ActionSpec(
            name="answer_fast",
            preconditions={"answered": False},
            effects={"answered": True},
            cost=fast,
        ),
        ActionSpec(
            name="answer_strong",
            preconditions={"answered": False},
            effects={"answered": True},
            cost=strong,
        ),
    ]


def first_choices(report: SimulationReport, **where: Any) -> list[str | None]:
    """The first action of each run's first plan, in run order."""
    return [r.first_plan[0] if r.first_plan else None for r in report.select(**where)]


class TestTheDeclaredWorld:
    def test_every_run_succeeds_at_the_declared_cost(self) -> None:
        report = simulate(providers(), GOAL, start=START, runs=5, seeds=2)

        assert len(report.records) == 10
        for record in report.records:
            assert record.success and record.status == "goal_achieved"
            assert record.executed == ("answer_fast",)
            assert record.cost == pytest.approx(0.010)
            assert record.attempts == 1
        (row,) = report.summary()
        assert row.success_rate == 1.0
        assert row.cost_per_success == pytest.approx(0.010)

    def test_a_run_is_a_real_graph_run_with_replanning(self) -> None:
        twin = Twin(truths={"answer_fast": ActionTruth(failure_rate=1.0)})

        report = simulate(providers(), GOAL, start=START, twin=twin, runs=3, seeds=1)

        for record in report.records:
            assert record.success
            assert record.executed == ("answer_fast", "answer_strong")
            assert record.failures == 1
            # A failed attempt is paid for too.
            assert record.cost == pytest.approx(0.040)

    def test_a_run_that_cannot_succeed_is_recorded_as_failed(self) -> None:
        twin = Twin(
            truths={
                "answer_fast": ActionTruth(failure_rate=1.0),
                "answer_strong": ActionTruth(failure_rate=1.0),
            }
        )

        report = simulate(providers(), GOAL, start=START, twin=twin, runs=2, seeds=1)

        assert {r.success for r in report.records} == {False}
        (row,) = report.summary()
        assert row.success_rate == 0.0
        assert math.isinf(row.cost_per_success)

    def test_a_truth_can_depend_on_the_state(self) -> None:
        def fast(state: dict[str, Any]) -> ActionTruth:
            return ActionTruth(failure_rate=1.0 if state.get("peak") else 0.0)

        report = simulate(
            providers(),
            GOAL,
            start=lambda run, rng: {**START, "peak": run % 2 == 1},
            twin=Twin(truths={"answer_fast": fast}),
            runs=4,
            seeds=1,
        )

        assert [r.failures for r in report.records] == [0, 1, 0, 1]

    def test_sampled_outcomes_are_applied_as_effects(self) -> None:
        actions = [
            ActionSpec(
                name="classify",
                preconditions={"category": None},
                effects={"category": "billing"},
                cost=1.0,
            ),
            ActionSpec(
                name="refund",
                preconditions={"category": "billing"},
                effects={"answered": True},
                cost=1.0,
            ),
            ActionSpec(
                name="escalate",
                preconditions={"category": "other"},
                effects={"answered": True},
                cost=5.0,
            ),
        ]
        twin = Twin(
            truths={
                "classify": ActionTruth(
                    outcomes=(
                        ({"category": "billing"}, 1.0),
                        ({"category": "other"}, 1.0),
                    )
                )
            }
        )

        report = simulate(
            actions,
            GOAL,
            start={"answered": False, "category": None},
            twin=twin,
            runs=40,
            seeds=1,
        )

        executed = {r.executed for r in report.records}
        assert executed == {("classify", "refund"), ("classify", "escalate")}
        assert all(r.success for r in report.records)


class TestScenarios:
    def test_an_unknown_price_change_changes_spend_not_plans(self) -> None:
        rise = Scenario("rise", [PriceChange("answer_fast", factor=3.5, start=5)])

        report = simulate(
            providers(), GOAL, start=START, scenarios=[rise], runs=10, seeds=1
        )

        assert set(first_choices(report)) == {"answer_fast"}
        costs = [r.cost for r in report.records]
        assert costs[:5] == pytest.approx([0.010] * 5)
        assert costs[5:] == pytest.approx([0.035] * 5)

    def test_a_known_price_change_switches_the_plan_when_it_starts(self) -> None:
        rise = Scenario(
            "rise", [PriceChange("answer_fast", factor=3.5, start=5, known=True)]
        )

        report = simulate(
            providers(), GOAL, start=START, scenarios=[rise], runs=10, seeds=1
        )

        assert first_choices(report) == ["answer_fast"] * 5 + ["answer_strong"] * 5
        assert [r.cost for r in report.records][5:] == pytest.approx([0.030] * 5)

    def test_a_known_price_change_is_a_fact_in_the_world_state(self) -> None:
        rise = Scenario("rise", [PriceChange("answer_fast", factor=2.0, known=True)])

        report = simulate(
            providers(), GOAL, start=START, scenarios=[rise], runs=1, seeds=1
        )

        (record,) = report.records
        assert record.facts == {"price_factor.answer_fast": 2.0}

    def test_deltas_can_be_conditioned_on_facts(self) -> None:
        peak = Scenario(
            "peak",
            [
                RandomFact("peak", 0.5),
                FailureRate("answer_fast", 1.0, when={"peak": True}),
            ],
        )

        report = simulate(
            providers(), GOAL, start=START, scenarios=[peak], runs=60, seeds=1
        )

        for record in report.records:
            assert record.failures == (1 if record.facts["peak"] else 0)
        assert 10 < sum(r.facts["peak"] for r in report.records) < 50

    def test_set_fact_holds_for_its_window(self) -> None:
        season = Scenario("season", [SetFact("peak_season", True, start=2, end=4)])

        report = simulate(
            providers(), GOAL, start=START, scenarios=[season], runs=6, seeds=1
        )

        assert [r.facts.get("peak_season", False) for r in report.records] == [
            False,
            False,
            True,
            True,
            False,
            False,
        ]

    def test_latency_is_simulated_and_summarised(self) -> None:
        twin = Twin(truths={"answer_fast": ActionTruth(latency_ms=100.0)})
        slow = Scenario("slow", [Latency("answer_fast", factor=3.0)])

        report = simulate(
            providers(),
            GOAL,
            start=START,
            twin=twin,
            scenarios=[Scenario("base"), slow],
            runs=4,
            seeds=1,
        )

        by_name = {row.scenario: row for row in report.summary()}
        assert by_name["base"].latency_p95_ms == pytest.approx(100.0)
        assert by_name["slow"].latency_p95_ms == pytest.approx(300.0)

    def test_scenarios_and_policies_see_the_same_luck(self) -> None:
        # Common random numbers: the same (seed, run, action, attempt) draws
        # the same outcome whichever scenario or policy is running, so a
        # difference between them is the scenario's, not chance's.
        twin = Twin(truths={"answer_fast": ActionTruth(failure_rate=0.4)})
        unrelated = Scenario("unrelated", [Latency("answer_strong", factor=2.0)])

        report = simulate(
            providers(),
            GOAL,
            start=START,
            twin=twin,
            scenarios=[Scenario("base"), unrelated],
            policies=[Policy("a"), Policy("b")],
            runs=30,
            seeds=2,
        )

        def outcomes(scenario: str, policy: str) -> list[tuple[str, ...]]:
            return [r.executed for r in report.select(scenario=scenario, policy=policy)]

        base = outcomes("base", "a")
        assert outcomes("base", "b") == base
        assert outcomes("unrelated", "a") == base
        assert 0 < sum(len(e) == 2 for e in base) < len(base)

    def test_deltas_naming_unknown_actions_are_refused(self) -> None:
        with pytest.raises(ValueError, match="answer_slow"):
            simulate(
                providers(),
                GOAL,
                start=START,
                scenarios=[Scenario("x", [PriceChange("answer_slow", factor=2.0)])],
                runs=1,
                seeds=1,
            )

    @pytest.mark.parametrize(
        "make",
        [
            lambda: PriceChange("answer_fast", factor=0.0),
            lambda: FailureRate("answer_fast", 1.5),
            lambda: Latency("answer_fast", factor=-1.0),
            lambda: RandomFact("peak", 2.0),
            lambda: PriceChange("answer_fast", factor=2.0, start=5, end=5),
        ],
    )
    def test_bad_deltas_are_refused_when_built(self, make: Any) -> None:
        with pytest.raises(ValueError):
            make()


class TestPolicies:
    def test_a_policy_can_change_the_catalog(self) -> None:
        def prefer_strong(actions: list[ActionSpec]) -> list[ActionSpec]:
            return [
                dataclasses.replace(a, cost=0.001) if a.name == "answer_strong" else a
                for a in actions
            ]

        report = simulate(
            providers(),
            GOAL,
            start=START,
            policies=[Policy("default"), Policy("strong", prepare=prefer_strong)],
            runs=3,
            seeds=1,
        )

        assert set(first_choices(report, policy="default")) == {"answer_fast"}
        assert set(first_choices(report, policy="strong")) == {"answer_strong"}

    def test_a_recalibrating_policy_learns_from_what_it_observed(self) -> None:
        # The cheap provider fails 90% of the time; recalibrating every 10
        # runs from today's calibration snapshot learns to avoid it.
        twin = Twin(truths={"answer_fast": ActionTruth(failure_rate=0.9)})

        def recalibrate(
            actions: list[ActionSpec], observations: list[dict[str, Any]]
        ) -> list[ActionSpec]:
            snapshot = build_snapshot(observations)
            return snapshot.apply_costs(actions, account_for_failures=True)

        report = simulate(
            providers(),
            GOAL,
            start=START,
            twin=twin,
            policies=[Policy("learn", recalibrate_every=10, recalibrate=recalibrate)],
            runs=30,
            seeds=1,
        )

        choices = first_choices(report)
        assert choices[0] == "answer_fast"
        assert set(choices[10:]) == {"answer_strong"}

    def test_observations_carry_a_simulated_clock(self) -> None:
        seen: list[list[dict[str, Any]]] = []

        def recalibrate(
            actions: list[ActionSpec], observations: list[dict[str, Any]]
        ) -> list[ActionSpec]:
            seen.append(observations)
            return actions

        twin = Twin(truths={"answer_fast": ActionTruth(failure_rate=0.5)})
        policy = Policy("look", recalibrate_every=1, recalibrate=recalibrate)
        report = simulate(
            providers(),
            GOAL,
            start=START,
            twin=twin,
            policies=[policy],
            runs=20,
            seeds=2,
        )
        again = simulate(
            providers(),
            GOAL,
            start=START,
            twin=twin,
            policies=[policy],
            runs=20,
            seeds=2,
        )

        assert report.records == again.records
        last = seen[18]  # seed 0, before run 19
        times = [datetime.fromisoformat(o["recorded_at"]) for o in last]
        assert times == sorted(times) and len(set(times)) == len(times)
        assert times[0] == SIMULATED_EPOCH
        assert all(
            SIMULATED_EPOCH + timedelta(minutes=o["run"])
            <= t
            < SIMULATED_EPOCH + timedelta(minutes=o["run"] + 1)
            for o, t in zip(last, times)
        )
        # The same seed gives the same clock.
        assert seen[18] == seen[18 + 2 * 19]

    def test_a_change_window_from_the_watch_cuts_the_simulated_history(self) -> None:
        # The cheap provider fails 30% of the time and its price quadruples
        # at run 40, unannounced: 0.040 / 0.7 per success is then dearer
        # than the strong provider.  A policy that recalibrates from the
        # watch's windows switches within a few runs; one over all history
        # still averages the old price in at run 45.
        twin = Twin(truths={"answer_fast": ActionTruth(failure_rate=0.3)})
        scenario = Scenario("rise", [PriceChange("answer_fast", 4.0, start=40)])

        def watching(windowed: bool) -> Policy:
            watch = ChangeWatch(streams=("failure", "cost"))
            fed = [0]

            def recalibrate(
                actions: list[ActionSpec], observations: list[dict[str, Any]]
            ) -> list[ActionSpec]:
                watch.observe_all(observations[fed[0] :])
                fed[0] = len(observations)
                since = watch.since() if windowed else None
                snapshot = build_snapshot(observations, since=since)
                return snapshot.apply_costs(providers(), account_for_failures=True)

            name = "windowed" if windowed else "all history"
            return Policy(name, recalibrate_every=1, recalibrate=recalibrate)

        report = simulate(
            providers(),
            GOAL,
            start=START,
            twin=twin,
            scenarios=[scenario],
            policies=[watching(True), watching(False)],
            runs=70,
            seeds=1,
        )

        windowed = first_choices(report, policy="windowed")
        stale = first_choices(report, policy="all history")
        assert set(windowed[:40]) == {"answer_fast"}
        assert set(windowed[50:]) == {"answer_strong"}
        # About 57 attempts at 0.010, then about 7 at 0.040: 0.019 per success.
        assert stale[45] == "answer_fast"

    def test_policies_get_their_own_graph_options(self) -> None:
        # One replan at most: when the fallback also fails, the run ends.
        twin = Twin(
            truths={
                "answer_fast": ActionTruth(failure_rate=1.0),
                "answer_strong": ActionTruth(failure_rate=1.0),
            }
        )

        report = simulate(
            providers(),
            GOAL,
            start=START,
            twin=twin,
            policies=[Policy("capped", graph_kwargs={"max_actions": 1})],
            runs=1,
            seeds=1,
        )

        (record,) = report.records
        assert record.attempts == 1 and not record.success


class TestCalibratedTwin:
    def test_a_twin_from_a_snapshot_reproduces_what_was_observed(self) -> None:
        observations = [
            {
                "action": "answer_fast",
                "success": i % 4 != 0,
                "cost": 0.012,
                "cost_metric": "usd",
                "duration_ms": 200.0,
            }
            for i in range(100)
        ] + [
            {
                "action": "answer_strong",
                "success": True,
                "cost": 0.031,
                "cost_metric": "usd",
                "duration_ms": 900.0,
            }
            for _ in range(20)
        ]
        twin = Twin.from_snapshot(build_snapshot(observations))

        report = simulate(providers(), GOAL, start=START, twin=twin, runs=400, seeds=1)

        failure_share = sum(r.failures for r in report.records) / len(report.records)
        assert failure_share == pytest.approx(0.25, abs=0.06)
        ok = [r for r in report.records if r.failures == 0]
        assert ok[0].cost == pytest.approx(0.012)
        assert ok[0].latency_ms == pytest.approx(200.0)

    def test_a_context_in_the_snapshot_is_used_for_matching_states(self) -> None:
        observations = [
            {
                "action": "answer_fast",
                "success": not peak,
                "cost": 0.01,
                "cost_metric": "usd",
                "context": {"peak": peak},
            }
            for peak in (True, False)
            for _ in range(10)
        ]
        twin = Twin.from_snapshot(build_snapshot(observations, by=("peak",)))

        report = simulate(
            providers(),
            GOAL,
            start=lambda run, rng: {**START, "peak": run % 2 == 0},
            twin=twin,
            runs=6,
            seeds=1,
        )

        assert [r.failures for r in report.records] == [1, 0, 1, 0, 1, 0]


class TestReport:
    def _records(self) -> list[RunRecord]:
        def record(
            policy: str, seed: int, run: int, cost: float, ok: bool
        ) -> RunRecord:
            return RunRecord(
                scenario="s",
                policy=policy,
                seed=seed,
                run=run,
                success=ok,
                status="goal_achieved" if ok else "failed",
                cost=cost,
                latency_ms=10.0 * (run + 1),
                attempts=1,
                failures=0 if ok else 1,
                executed=("x",),
                first_plan=("x",),
                facts={},
            )

        out = []
        for seed in range(4):
            for run in range(10):
                out.append(record("a", seed, run, float(run + 1), True))
                out.append(record("b", seed, run, float(run + 1) + 0.5, run != 9))
        return out

    def test_summary_statistics(self) -> None:
        report = SimulationReport(tuple(self._records()))

        rows = {row.policy: row for row in report.summary()}
        a, b = rows["a"], rows["b"]
        assert a.runs == 40 and a.success_rate == 1.0
        assert a.mean_cost == pytest.approx(5.5)
        assert a.cost_per_success == pytest.approx(5.5)
        assert a.p50_cost == pytest.approx(5.5)
        # Linear interpolation over the 40 sorted run costs (four of each
        # 1..10): position 0.95 * 39 = 37.05 falls among the 10s.
        assert a.p95_cost == pytest.approx(10.0)
        # CVaR 95%: the mean of the worst 5% of runs (2 of 40, both cost 10).
        assert a.cvar95_cost == pytest.approx(10.0)
        assert b.success_rate == pytest.approx(0.9)
        assert b.cost_per_success == pytest.approx(6.0 * 40 / 36)

    def test_runs_select_a_window(self) -> None:
        report = SimulationReport(tuple(self._records()))

        (row,) = [r for r in report.summary(runs=range(0, 5)) if r.policy == "a"]

        assert row.runs == 20 and row.mean_cost == pytest.approx(3.0)

    def test_compare_is_paired_by_seed(self) -> None:
        report = SimulationReport(tuple(self._records()))

        diff = report.compare(("s", "b"), ("s", "a"), metric="mean_cost", seed=0)

        assert diff.difference == pytest.approx(0.5)
        # Every seed differs by exactly 0.5, so the interval is a point.
        assert diff.low == pytest.approx(0.5) and diff.high == pytest.approx(0.5)
        assert diff.seeds == 4

    def test_plans_counts_first_plans(self) -> None:
        report = simulate(providers(), GOAL, start=START, runs=3, seeds=2)

        assert report.plans() == {("answer_fast",): 6}

    def test_markdown_and_rows(self) -> None:
        report = simulate(providers(), GOAL, start=START, runs=2, seeds=1)

        markdown = report.to_markdown()
        assert "| scenario | policy |" in markdown and "baseline" in markdown
        rows = report.to_rows()
        assert rows[0]["executed"] == "answer_fast" and rows[0]["success"] is True


class TestAsync:
    async def test_async_runs_give_the_same_records(self) -> None:
        twin = Twin(
            truths={"answer_fast": ActionTruth(failure_rate=0.5, latency_ms=50.0)}
        )
        peak = Scenario(
            "peak",
            [
                RandomFact("peak", 0.3),
                PriceChange("answer_fast", 2.0, known=True, when={"peak": True}),
            ],
        )
        kwargs: dict[str, Any] = dict(
            start=START, twin=twin, scenarios=[peak], runs=20, seeds=2
        )

        sync_report = simulate(providers(), GOAL, **kwargs)
        async_report = await asimulate(providers(), GOAL, **kwargs)

        assert async_report.records == sync_report.records


class TestWaitsAndApprovals:
    def test_approvals_are_settled_at_once(self) -> None:
        actions = [
            dataclasses.replace(providers()[0], require_human_approval=True),
            providers()[1],
        ]

        report = simulate(actions, GOAL, start=START, runs=2, seeds=1)

        assert all(r.success and r.executed == ("answer_fast",) for r in report.records)


class TestBreakEven:
    def test_the_price_at_which_the_plan_changes(self) -> None:
        # answer_fast stops being chosen once 0.010 * factor exceeds 0.030.
        result = price_break_even(providers(), GOAL, START, "answer_fast", high=10.0)

        assert result.factor == pytest.approx(3.0, abs=1e-3)
        assert result.below == ("answer_fast",)
        assert result.above == ("answer_strong",)

    def test_no_break_even_in_range(self) -> None:
        result = price_break_even(providers(), GOAL, START, "answer_fast", high=2.0)

        assert result.factor is None
        assert result.below == result.above == ("answer_fast",)


class TestAuditGaps:
    def test_a_calibrated_twin_replays_observed_outcomes(self) -> None:
        actions = [
            ActionSpec(
                name="classify",
                preconditions={"category": None},
                effects={"category": "billing"},
                cost=1.0,
            ),
            ActionSpec(
                name="refund",
                preconditions={"category": "billing"},
                effects={"answered": True},
                cost=1.0,
            ),
            ActionSpec(
                name="escalate",
                preconditions={"category": "other"},
                effects={"answered": True},
                cost=5.0,
            ),
        ]
        observations = [
            {
                "action": "classify",
                "success": True,
                "cost": 1.0,
                "cost_metric": "usd",
                "outcome": {"category": c},
            }
            for c in ["billing"] * 3 + ["other"]
        ]
        twin = Twin.from_snapshot(build_snapshot(observations))

        report = simulate(
            actions,
            GOAL,
            start={"answered": False, "category": None},
            twin=twin,
            runs=200,
            seeds=1,
        )

        escalated = sum(r.executed[-1] == "escalate" for r in report.records)
        assert escalated / 200 == pytest.approx(0.25, abs=0.08)

    def test_a_tracer_in_graph_kwargs_still_sees_the_runs(self) -> None:
        class Plans(NullTracer):
            def __init__(self) -> None:
                self.plans: list[list[str]] = []

            def on_plan_complete(self, plan: Any, duration_ms: float) -> None:
                self.plans.append(plan.action_names)

        mine = Plans()
        report = simulate(
            providers(),
            GOAL,
            start=START,
            policies=[Policy("traced", graph_kwargs={"tracer": mine})],
            runs=3,
            seeds=1,
        )

        assert mine.plans == [["answer_fast"]] * 3
        assert report.plans() == {("answer_fast",): 3}

    def test_compare_refuses_an_unknown_metric(self) -> None:
        report = simulate(providers(), GOAL, start=START, runs=1, seeds=1)

        with pytest.raises(ValueError, match="unknown metric"):
            report.compare(
                ("baseline", "default"), ("baseline", "default"), metric="profit"
            )


class TestPriceShockStudy:
    """The drift study in miniature: a cheap supplier's price rises mid-run.

    Learning the rise from observations takes recalibrations; entering it
    as a fact (an announced change) switches the plan at once.  The full
    pre-registered study (30 seeds x 600 runs) found the known-fact arm
    within 1% of the oracle in the 100 runs after the shock.
    """

    SHOCK = 40

    def _recalibrate(self, divide_known: bool) -> Any:
        def recalibrate(
            actions: list[ActionSpec], obs: list[dict[str, Any]]
        ) -> list[ActionSpec]:
            recent = [
                dict(o) for o in obs if o["run"] >= max(o["run"] for o in obs) - 30
            ]
            if divide_known:
                for o in recent:
                    if o["action"] == "answer_fast" and o["run"] >= self.SHOCK:
                        o["cost"] /= 5.0
            return build_snapshot(recent).apply_costs(
                providers(), account_for_failures=True
            )

        return recalibrate

    def test_a_known_rise_costs_less_than_learning_it(self) -> None:
        twin = Twin(truths={"answer_fast": ActionTruth(failure_rate=0.1)})

        def run(known: bool) -> SimulationReport:
            rise = PriceChange("answer_fast", 5.0, start=self.SHOCK, known=known)
            return simulate(
                providers(),
                GOAL,
                start=START,
                twin=twin,
                scenarios=[Scenario("rise", [rise])],
                policies=[
                    Policy(
                        "window",
                        recalibrate_every=20,
                        recalibrate=self._recalibrate(divide_known=known),
                    )
                ],
                runs=80,
                seeds=3,
            )

        unknown, known = run(False), run(True)
        after = range(self.SHOCK, self.SHOCK + 20)

        (u,) = unknown.summary(runs=after)
        (k,) = known.summary(runs=after)
        assert k.cost_per_success < u.cost_per_success
        assert set(first_choices(known, runs=after)) == {"answer_strong"}
        assert set(first_choices(unknown, runs=after)) == {"answer_fast"}
        # Once the window has seen the rise, both arms agree.
        late = range(70, 80)
        assert set(first_choices(unknown, runs=late)) == {"answer_strong"}

    def test_carriers_with_a_peak_season_surcharge(self) -> None:
        # The same domain in a distribution chain: ground freight is cheap
        # until the carrier's peak-season surcharge, announced in advance.
        carriers = [
            ActionSpec(
                name="ship_ground",
                preconditions={"shipped": False},
                effects={"shipped": True},
                cost=8.0,
            ),
            ActionSpec(
                name="ship_express",
                preconditions={"shipped": False},
                effects={"shipped": True},
                cost=20.0,
            ),
        ]
        season = Scenario(
            "peak season",
            [
                SetFact("peak_season", True, start=10, end=20),
                PriceChange("ship_ground", 3.0, known=True, when={"peak_season": True}),
            ],
        )

        report = simulate(
            carriers,
            GoalSpec(conditions={"shipped": True}),
            start={"shipped": False},
            scenarios=[season],
            runs=30,
            seeds=1,
        )

        choices = first_choices(report)
        assert choices[:10] == ["ship_ground"] * 10
        assert choices[10:20] == ["ship_express"] * 10
        assert choices[20:] == ["ship_ground"] * 10
        assert price_break_even(
            carriers,
            GoalSpec(conditions={"shipped": True}),
            {"shipped": False},
            "ship_ground",
        ).factor == pytest.approx(2.5, abs=1e-3)
