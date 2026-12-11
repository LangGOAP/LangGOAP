"""Search and live-check a provider policy on the research-agent screencast.

Run with ``OPENAI_API_KEY`` and ``TAVILY_API_KEY`` in ``.env``::

    uv run python -m examples.screencast.research_agent.optimize_live

The script first measures provider wait time with search-only calls, then uses
those measurements in a deterministic simulation. It compares the selected
front policy with the hand-set Tavily preference on the same live cohort. It
reports completion and operational metrics, not answer accuracy.
"""

from __future__ import annotations

import argparse
import dataclasses
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from langchain_openai import ChatOpenAI

import langgoap
from examples.screencast.research_agent import langgoap_planned, langgraph_routed
from examples.screencast.research_agent.shared import (
    TICKERS,
    CostMeter,
    build_research_tools,
)
from langgoap import ActionSpec, GoalPolicy, GoalSpec
from langgoap.optimization import OptimizationReport, optimize
from langgoap.simulation import ActionTruth, FailureRate, Policy, Scenario, Twin
from langgoap.types import ReplanStrategy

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

# Provider latency is filled from live search-only calibration in ``main``.
_COHORT_SIZE = 3


def _twin(search_latency_ms: dict[str, float]) -> Twin:
    return Twin(
        truths={
            "search_all_via_tavily": ActionTruth(
                cost=0.008 * _COHORT_SIZE,
                latency_ms=search_latency_ms["tavily"],
            ),
            "search_all_via_ddg": ActionTruth(
                cost=0.0, latency_ms=search_latency_ms["ddg"]
            ),
            "extract_all_earnings": ActionTruth(
                cost=0.0005 * _COHORT_SIZE, latency_ms=1_000
            ),
            "compare_all_to_consensus": ActionTruth(
                cost=0.0005 * _COHORT_SIZE, latency_ms=1_000
            ),
            "synthesize_summary": ActionTruth(cost=0.0005, latency_ms=1_000),
        }
    )


def find_candidate(twin: Twin) -> OptimizationReport:
    """Run fixed-seed simulation using live-calibrated provider latencies."""
    report = optimize(
        _catalog(),
        GOAL,
        _space,
        start=START,
        twin=twin,
        scenarios=SCENARIOS,
        trials=8,
        runs=40,
        seeds=3,
        sampler_seed=17,
        baseline=HAND,
    )
    if not any(t.params.get("preferred_search") == "ddg" for t in report.front):
        raise RuntimeError("DDG policy is not on the calibrated simulated Pareto front")
    return report


def _calibrate_search_latency(
    tickers: list[str],
) -> tuple[dict[str, float], float]:
    """Measure provider action latency without making model calls."""
    meter = CostMeter(world_state={})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = build_research_tools(llm=llm, meter=meter).callables
    latency_ms: dict[str, float] = {}
    for provider, name in (
        ("tavily", "tavily_search"),
        ("ddg", "duckduckgo_search"),
    ):
        started = time.monotonic()
        if provider == "ddg":
            with ThreadPoolExecutor(max_workers=min(3, len(tickers))) as pool:
                list(pool.map(tools[name], tickers))
        else:
            for ticker in tickers:
                tools[name](ticker)
        latency_ms[provider] = (time.monotonic() - started) * 1_000
    return latency_ms, float(meter.snapshot()["total_cost_usd"])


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

    tickers = list(TICKERS[:_COHORT_SIZE])
    search_latency_ms, calibration_cost = _calibrate_search_latency(tickers)
    twin = _twin(search_latency_ms)
    report = find_candidate(twin)
    candidate = next(
        t for t in report.front if t.params.get("preferred_search") == "ddg"
    )
    provider = str(candidate.params["preferred_search"])

    print("## Live search calibration (provider wait only)")
    print(
        f"Tavily={search_latency_ms['tavily']:.0f} ms; "
        f"DDG={search_latency_ms['ddg']:.0f} ms; "
        f"sample={len(tickers)} requests/provider; "
        f"metered search cost=${calibration_cost:.4f}"
    )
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
