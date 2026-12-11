"""Search and live-check a provider policy on the research-agent screencast.

Run with ``OPENAI_API_KEY`` and ``TAVILY_API_KEY`` in ``.env``::

    uv run python -m examples.screencast.research_agent.optimize_live

The script calibrates provider latency plus LLM extraction at several bounded
worker counts, then simulates provider, comparison, and extraction choices. It compares the selected front policy with the
hand-set Tavily/LLM baseline. Its EPS consistency score checks verdicts and
deltas against extracted values; a separate cited reference benchmark checks
the extracted EPS values and derived verdict.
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
EXTRACTION_WORKERS = (1, 2, 4)


def _extraction_action_name(workers: int) -> str:
    return f"extract_all_earnings_workers_{workers}"


def _catalog() -> list[ActionSpec]:
    """Compact planning catalog matching the live agent's action chain."""
    return [
        ActionSpec("search_all_via_tavily", {}, {"snippets_ready": True}, cost=1.0),
        ActionSpec("search_all_via_ddg", {}, {"snippets_ready": True}, cost=3.0),
        *[
            ActionSpec(
                _extraction_action_name(workers),
                {"snippets_ready": True},
                {"earnings_ready": True},
                cost=1.0,
            )
            for workers in EXTRACTION_WORKERS
        ],
        ActionSpec(
            "compare_all_to_consensus",
            {"earnings_ready": True},
            {"consensus_compared": True},
            cost=1.0,
        ),
        ActionSpec(
            "compare_all_deterministically",
            {"earnings_ready": True},
            {"consensus_compared": True},
            cost=3.0,
        ),
        ActionSpec(
            "synthesize_summary",
            {"consensus_compared": True},
            {"summary_ready": True},
            cost=1.0,
        ),
    ]


def _provider_policy(
    provider: Literal["tavily", "ddg"],
    comparison_mode: Literal["llm", "deterministic"],
    name: str,
    extraction_workers: int = 1,
) -> Policy:
    def prepare(actions: list[ActionSpec]) -> list[ActionSpec]:
        prepared: list[ActionSpec] = []
        selected_comparison = (
            "compare_all_to_consensus"
            if comparison_mode == "llm"
            else "compare_all_deterministically"
        )
        for action in actions:
            if action.name in {"search_all_via_tavily", "search_all_via_ddg"}:
                cost = 1.0 if action.name.endswith(provider) else 3.0
                prepared.append(dataclasses.replace(action, cost=cost))
            elif action.name in {
                "compare_all_to_consensus",
                "compare_all_deterministically",
            }:
                cost = 1.0 if action.name == selected_comparison else 3.0
                prepared.append(dataclasses.replace(action, cost=cost))
            elif action.name.startswith("extract_all_earnings_workers_"):
                selected_extraction = _extraction_action_name(extraction_workers)
                cost = 1.0 if action.name == selected_extraction else 3.0
                prepared.append(dataclasses.replace(action, cost=cost))
            else:
                prepared.append(action)
        return prepared

    return Policy(name, prepare=prepare)


def _space(trial: Any) -> Policy:
    provider = trial.suggest_categorical("preferred_search", ["tavily", "ddg"])
    comparison_mode = trial.suggest_categorical(
        "comparison_mode", ["llm", "deterministic"]
    )
    extraction_workers = trial.suggest_categorical(
        "extraction_workers", list(EXTRACTION_WORKERS)
    )
    return _provider_policy(provider, comparison_mode, "candidate", extraction_workers)


HAND = _provider_policy("tavily", "llm", "hand_tavily")
SCENARIOS = (
    Scenario("normal"),
    Scenario("tavily_outage", (FailureRate("search_all_via_tavily", 1.0),)),
)

# Provider latency is filled from live search-only calibration in ``main``.
_COHORT_SIZE = 3


def _twin(calibration: dict[str, float]) -> Twin:
    return Twin(
        truths={
            "search_all_via_tavily": ActionTruth(
                cost=0.008 * _COHORT_SIZE,
                latency_ms=calibration["tavily_ms"],
            ),
            "search_all_via_ddg": ActionTruth(
                cost=0.0, latency_ms=calibration["ddg_ms"]
            ),
            **{
                _extraction_action_name(workers): ActionTruth(
                    cost=calibration[f"extract_{workers}_cost"],
                    latency_ms=calibration[f"extract_{workers}_ms"],
                )
                for workers in EXTRACTION_WORKERS
            },
            "compare_all_to_consensus": ActionTruth(
                cost=calibration["compare_cost"],
                latency_ms=calibration["compare_ms"],
            ),
            "compare_all_deterministically": ActionTruth(cost=0.0, latency_ms=1.0),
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
        trials=16,
        runs=40,
        seeds=3,
        sampler_seed=17,
        baseline=HAND,
    )
    if not any(
        t.params.get("preferred_search") == "ddg"
        and t.params.get("comparison_mode") == "deterministic"
        for t in report.front
    ):
        raise RuntimeError(
            "DDG with deterministic comparison is not on the calibrated front"
        )
    return report


def _calibrate_search_latency(
    tickers: list[str],
) -> tuple[dict[str, float], float]:
    """Calibrate search and model-action latency on the live cohort."""
    meter = CostMeter(world_state={})
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    tools = build_research_tools(llm=llm, meter=meter).callables
    calibration: dict[str, float] = {}
    ddg_snippets: dict[str, Any] = {}
    for provider, name in (
        ("tavily", "tavily_search"),
        ("ddg", "duckduckgo_search"),
    ):
        started = time.monotonic()
        if provider == "ddg":
            with ThreadPoolExecutor(max_workers=min(3, len(tickers))) as pool:
                ddg_snippets = dict(zip(tickers, pool.map(tools[name], tickers)))
        else:
            for ticker in tickers:
                tools[name](ticker)
        calibration[f"{provider}_ms"] = (time.monotonic() - started) * 1_000

    for workers in EXTRACTION_WORKERS:
        before = float(meter.snapshot()["total_cost_usd"])
        started = time.monotonic()
        earnings = _extract_batch(
            tickers, ddg_snippets, tools["extract_earnings"], workers
        )
        calibration[f"extract_{workers}_ms"] = (time.monotonic() - started) * 1_000
        after_extract = float(meter.snapshot()["total_cost_usd"])
        calibration[f"extract_{workers}_cost"] = after_extract - before

    started = time.monotonic()
    for ticker in tickers:
        tools["compare_to_consensus"](ticker, earnings[ticker])
    calibration["compare_ms"] = (time.monotonic() - started) * 1_000
    after_compare = float(meter.snapshot()["total_cost_usd"])
    calibration["compare_cost"] = after_compare - after_extract
    return calibration, after_compare


def _extract_batch(
    tickers: list[str],
    snippets: dict[str, Any],
    extract: Any,
    workers: int,
) -> dict[str, dict[str, Any]]:
    """Extract a cohort with the same bounded worker semantics as the live agent."""
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 1:
        raise ValueError("workers must be a positive integer")
    if not tickers:
        return {}
    if workers == 1:
        return {ticker: extract(ticker, snippets[ticker]) for ticker in tickers}
    with ThreadPoolExecutor(max_workers=min(workers, len(tickers))) as pool:
        earnings = pool.map(lambda ticker: extract(ticker, snippets[ticker]), tickers)
        return dict(zip(tickers, earnings))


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
    calibration, calibration_cost = _calibrate_search_latency(tickers)
    twin = _twin(calibration)
    report = find_candidate(twin)
    candidate = next(
        t
        for t in report.front
        if t.params.get("preferred_search") == "ddg"
        and t.params.get("comparison_mode") == "deterministic"
    )
    provider = str(candidate.params["preferred_search"])
    comparison_mode = candidate.params["comparison_mode"]
    extraction_workers = int(candidate.params["extraction_workers"])

    print("## Live action calibration")
    print(
        f"Tavily={calibration['tavily_ms']:.0f} ms; "
        f"DDG parallel={calibration['ddg_ms']:.0f} ms; "
        + "; ".join(
            f"extract×{workers}={calibration[f'extract_{workers}_ms']:.0f} ms/"
            f"${calibration[f'extract_{workers}_cost']:.4f}"
            for workers in EXTRACTION_WORKERS
        )
        + "; "
        f"compare={calibration['compare_ms']:.0f} ms; "
        f"search requests/provider={len(tickers)}; "
        f"total calibration cost=${calibration_cost:.4f}"
    )
    print("## Simulated selection")
    print(report.to_markdown())
    print(
        f"Selected policy: preferred_search={provider}; "
        f"comparison_mode={comparison_mode}; extraction_workers={extraction_workers}; "
        f"live cohort={tickers}"
    )

    hand_runs = []
    candidate_runs = []
    for repetition in range(1, args.repetitions + 1):
        print(f"## Live paired run {repetition}/{args.repetitions}: hand baseline")
        hand = langgraph_routed.run(tickers=tickers)
        hand_runs.append(hand)
        _print_run(hand)

        print(f"## Live paired run {repetition}/{args.repetitions}: selected policy")
        candidate_run = langgoap_planned.run(
            tickers=tickers,
            preferred_search=provider,
            comparison_mode=comparison_mode,
            extraction_workers=extraction_workers,
        )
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
    extraction_elapsed = (result.stage_elapsed_s or {}).get("extraction")
    if extraction_elapsed is not None:
        print(f"extraction_elapsed_s={extraction_elapsed:.2f}")
    if result.quality_metrics is not None:
        quality = result.quality_metrics
        print(
            "EPS comparison consistency: "
            f"{quality['consistent_findings']}/{quality['scorable_findings']}"
        )
        accuracy = quality["factual_accuracy"]
        print(
            "EPS reference accuracy: "
            f"{accuracy['eps_pairs_correct']}/{accuracy['scorable_findings']} value pairs; "
            f"verdicts={accuracy['correct_verdicts']}/{accuracy['verdict_scorable_findings']}; "
            f"benchmark={accuracy['benchmark_version']}"
        )
    if result.error:
        print(f"error={result.error}")


def _print_aggregate(name: str, results: list[Any]) -> None:
    successes = [_is_success(result) for result in results]
    costs = [float(result.cost_summary["total_cost_usd"]) for result in results]
    elapsed = [float(result.elapsed_s) for result in results]
    per_success = [cost for cost, success in zip(costs, successes) if success]
    accuracy = [
        (result.quality_metrics or {}).get("factual_accuracy", {}) for result in results
    ]
    scored_pairs = sum(item.get("scorable_findings", 0) for item in accuracy)
    correct_pairs = sum(item.get("eps_pairs_correct", 0) for item in accuracy)
    scored_verdicts = sum(item.get("verdict_scorable_findings", 0) for item in accuracy)
    correct_verdicts = sum(item.get("correct_verdicts", 0) for item in accuracy)
    print(
        f"{name}: runs={len(results)}; success_rate={sum(successes) / len(successes):.3f}; "
        f"mean_cost_per_success_usd="
        f"{statistics.fmean(per_success) if per_success else float('inf'):.6f}; "
        f"mean_elapsed_s={statistics.fmean(elapsed):.2f}; "
        f"max_elapsed_s={max(elapsed):.2f}; "
        f"EPS_pair_accuracy={correct_pairs}/{scored_pairs}; "
        f"verdict_accuracy={correct_verdicts}/{scored_verdicts}"
    )


def _live_dominates(candidate: list[Any], baseline: list[Any]) -> bool:
    """Check live success, cost, and worst observed elapsed time together."""
    candidate_success = sum(_is_success(result) for result in candidate) / len(
        candidate
    )
    baseline_success = sum(_is_success(result) for result in baseline) / len(baseline)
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


def _is_success(result: Any) -> bool:
    quality = result.quality_metrics or {}
    accuracy = quality.get("factual_accuracy", {})
    return (
        result.status in {"ok", "goal_achieved"}
        and bool(result.summary_text)
        and quality.get("scorable_findings") == _COHORT_SIZE
        and quality.get("consistent_findings") == _COHORT_SIZE
        and accuracy.get("scorable_findings") == _COHORT_SIZE
        and accuracy.get("eps_pairs_correct") == _COHORT_SIZE
        and accuracy.get("verdict_scorable_findings") == _COHORT_SIZE
        and accuracy.get("correct_verdicts") == _COHORT_SIZE
    )


if __name__ == "__main__":
    main()
