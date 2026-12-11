"""Search and live-check a provider policy on the research-agent screencast.

Run with ``OPENAI_API_KEY`` and ``TAVILY_API_KEY`` in ``.env``::

    uv run python -m examples.screencast.research_agent.optimize_live

The simulation is deterministic and cheap. Only after it finds a policy that
dominates the hand-set Tavily preference does this script make live calls. The
live comparison uses the same ticker cohort and reports completion, measured
USD, token use, search calls, and wall time. It does not claim answer accuracy.
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics
from typing import Any, Literal

import langgoap
from langgoap import ActionSpec, GoalPolicy, GoalSpec
from langgoap.optimization import OptimizationReport, optimize
from langgoap.simulation import ActionTruth, FailureRate, Policy, Scenario, Twin
from langgoap.types import ReplanStrategy

from examples.screencast.research_agent import langgoap_planned, langgraph_routed
from examples.screencast.research_agent.shared import TICKERS

GOAL = GoalSpec(
    conditions={"summary_ready": True},
    policy=GoalPolicy(replan_strategy=ReplanStrategy.ON_DEVIATION),
)
START: dict[str, Any] = {}


def _catalog() -> list[ActionSpec]:
    """Compact planning catalog matching the live agent's action chain."""
    return [
        ActionSpec("search_all_via_tavily", {}, {"snippets_ready": True}, cost=1.0),
        ActionSpec("search_all_via_ddg", {}, {"snippets_ready": True}, cost=3.0),
        ActionSpec(
            "extract_all_earnings",
            {"snippets_ready": True},
            {"earnings_ready": True},
            cost=1.0,
        ),
        ActionSpec(
            "compare_all_to_consensus",
            {"earnings_ready": True},
            {"consensus_compared": True},
            cost=1.0,
        ),
        ActionSpec(
            "synthesize_summary",
            {"consensus_compared": True},
            {"summary_ready": True},
            cost=1.0,
        ),
    ]


def _provider_policy(provider: Literal["tavily", "ddg"], name: str) -> Policy:
    def prepare(actions: list[ActionSpec]) -> list[ActionSpec]:
        return [
            (
                dataclasses.replace(
                    action,
                    cost=(1.0 if action.name.endswith(provider) else 3.0),
                )
                if action.name in {"search_all_via_tavily", "search_all_via_ddg"}
                else action
            )
            for action in actions
        ]

    return Policy(name, prepare=prepare)


def _space(trial: Any) -> Policy:
    provider = trial.suggest_categorical("preferred_search", ["tavily", "ddg"])
    return _provider_policy(provider, "candidate")


HAND = _provider_policy("tavily", "hand_tavily")
SCENARIOS = (
    Scenario("normal"),
    Scenario("tavily_outage", (FailureRate("search_all_via_tavily", 1.0),)),
)

# Per ticker, based on the existing screencast's measured Tavily price. Search
# latency and failure are held equal: the simulator only gives DDG the known
# direct-cost advantage, so the candidate must earn its result by avoiding the
# paid provider and by surviving the outage scenario.
_COHORT_SIZE = 3
TWIN = Twin(
    truths={
        "search_all_via_tavily": ActionTruth(
            cost=0.008 * _COHORT_SIZE, latency_ms=1_000
        ),
        "search_all_via_ddg": ActionTruth(cost=0.0, latency_ms=1_000),
        "extract_all_earnings": ActionTruth(
            cost=0.0005 * _COHORT_SIZE, latency_ms=1_000
        ),
        "compare_all_to_consensus": ActionTruth(
            cost=0.0005 * _COHORT_SIZE, latency_ms=1_000
        ),
        "synthesize_summary": ActionTruth(cost=0.0005, latency_ms=1_000),
    }
)


def find_candidate() -> OptimizationReport:
    """Run the fixed-seed simulation; return a report with a dominating front."""
    report = optimize(
        _catalog(),
        GOAL,
        _space,
        start=START,
        twin=TWIN,
        scenarios=SCENARIOS,
        trials=8,
        runs=40,
        seeds=3,
        sampler_seed=17,
        baseline=HAND,
    )
    if not report.beats_baseline():
        raise RuntimeError("simulation found no front candidate that beats hand config")
    return report


def main() -> None:
    # Simulated failure warnings are expected in the outage scenario.
    langgoap.set_log_level("CRITICAL")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="Paired live runs per configuration (three-ticker cohort).",
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")

    report = find_candidate()
    candidate = report.beats_baseline()[0]
    provider = str(candidate.params["preferred_search"])
    tickers = list(TICKERS[:_COHORT_SIZE])

    print("## Simulated selection")
    print(report.to_markdown())
    print(f"Selected policy: preferred_search={provider}; live cohort={tickers}")

    hand_runs = []
    candidate_runs = []
    for repetition in range(1, args.repetitions + 1):
        print(f"## Live paired run {repetition}/{args.repetitions}: hand baseline")
        hand = langgraph_routed.run(tickers=tickers)
        hand_runs.append(hand)
        _print_run(hand)

        print(f"## Live paired run {repetition}/{args.repetitions}: selected policy")
        candidate_run = langgoap_planned.run(tickers=tickers, preferred_search=provider)
        candidate_runs.append(candidate_run)
        _print_run(candidate_run)

    print("## Live aggregate")
    _print_aggregate("hand_tavily", hand_runs)
    _print_aggregate(f"langgoap_{provider}", candidate_runs)
    print(
        "live_dominates_hand_on_success_cost_and_elapsed="
        f"{_live_dominates(candidate_runs, hand_runs)}"
    )


def _print_run(result: Any) -> None:
    meter = result.cost_summary
    print(
        f"{result.name}: status={result.status}; "
        f"goal={bool(result.summary_text)}; "
        f"cost_usd={meter['total_cost_usd']:.6f}; "
        f"tokens={meter['total_tokens']}; "
        f"llm_calls={meter['llm_call_count']}; "
        f"tavily_calls={meter['tavily_call_count']}; "
        f"ddg_calls={meter['ddg_call_count']}; "
        f"elapsed_s={result.elapsed_s:.2f}"
    )
    if result.error:
        print(f"error={result.error}")


def _print_aggregate(name: str, results: list[Any]) -> None:
    successes = [
        result.status in {"ok", "goal_achieved"} and bool(result.summary_text)
        for result in results
    ]
    costs = [float(result.cost_summary["total_cost_usd"]) for result in results]
    elapsed = [float(result.elapsed_s) for result in results]
    per_success = [cost for cost, success in zip(costs, successes) if success]
    print(
        f"{name}: runs={len(results)}; success_rate={sum(successes)/len(successes):.3f}; "
        f"mean_cost_per_success_usd="
        f"{statistics.fmean(per_success) if per_success else float('inf'):.6f}; "
        f"mean_elapsed_s={statistics.fmean(elapsed):.2f}; "
        f"max_elapsed_s={max(elapsed):.2f}"
    )


def _live_dominates(candidate: list[Any], baseline: list[Any]) -> bool:
    """Check live success, cost, and worst observed elapsed time together."""
    candidate_success = sum(
        result.status in {"ok", "goal_achieved"} and bool(result.summary_text)
        for result in candidate
    ) / len(candidate)
    baseline_success = sum(
        result.status in {"ok", "goal_achieved"} and bool(result.summary_text)
        for result in baseline
    ) / len(baseline)
    candidate_cost = statistics.fmean(
        float(result.cost_summary["total_cost_usd"]) for result in candidate
    )
    baseline_cost = statistics.fmean(
        float(result.cost_summary["total_cost_usd"]) for result in baseline
    )
    candidate_worst_elapsed = max(result.elapsed_s for result in candidate)
    baseline_worst_elapsed = max(result.elapsed_s for result in baseline)
    return (
        candidate_success >= baseline_success
        and candidate_cost <= baseline_cost
        and candidate_worst_elapsed <= baseline_worst_elapsed
        and (
            candidate_success > baseline_success
            or candidate_cost < baseline_cost
            or candidate_worst_elapsed < baseline_worst_elapsed
        )
    )


if __name__ == "__main__":
    main()
