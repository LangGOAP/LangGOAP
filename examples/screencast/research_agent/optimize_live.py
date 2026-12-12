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
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from langchain_openai import ChatOpenAI

import langgoap
from examples.screencast.research_agent import langgoap_planned, langgraph_routed
from examples.screencast.research_agent.live_evaluation import run_paired_evaluation
from examples.screencast.research_agent.shared import (
    TICKERS,
    CostMeter,
    build_research_tools,
)
from examples.screencast.research_agent.shared.eps_benchmark import BENCHMARK_VERSION
from langgoap import ActionSpec, GoalPolicy, GoalSpec
from langgoap.optimization import OptimizationReport, catalog_hash, optimize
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
                cost=calibration.get("ddg_cost", 0.0),
                latency_ms=calibration["ddg_ms"],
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
    tavily_snippets: dict[str, Any] = {}
    tavily_cost_before = float(meter.snapshot()["total_cost_usd"])
    for provider, name in (
        ("tavily", "tavily_search"),
        ("ddg", "duckduckgo_search"),
    ):
        started = time.monotonic()
        if provider == "tavily":
            for ticker in tickers:
                tavily_snippets[ticker] = tools[name](ticker)
            calibration["tavily_ms"] = (time.monotonic() - started) * 1_000
            calibration["tavily_cost"] = float(meter.snapshot()["total_cost_usd"])
            calibration["tavily_cost"] -= tavily_cost_before
        else:
            def search_ddg(ticker: str) -> tuple[str, Any | None]:
                try:
                    return ticker, tools["duckduckgo_search"](ticker)
                except Exception:  # noqa: BLE001 - record provider/network failures
                    return ticker, None

            with ThreadPoolExecutor(max_workers=min(3, len(tickers))) as pool:
                results = list(pool.map(search_ddg, tickers))
            ddg_snippets = {
                ticker: snippet
                for ticker, snippet in results
                if snippet is not None
            }
            failures = len(tickers) - len(ddg_snippets)
            calibration["ddg_failures"] = float(failures)
            calibration["ddg_cost"] = calibration["tavily_cost"] if failures else 0.0
            if failures:
                # The planner retries the full search action through Tavily
                # after a DDG action failure. Reuse calibrated Tavily results
                # here rather than making extra paid calls just for extraction.
                ddg_snippets = tavily_snippets
        calibration[f"{provider}_ms"] = (time.monotonic() - started) * 1_000
        if provider == "ddg" and failures:
            calibration["ddg_ms"] += calibration["tavily_ms"]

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
        default=10,
        help="Paired live runs per configuration (three-ticker cohort).",
    )
    parser.add_argument(
        "--max-spend-usd",
        type=float,
        default=2.0,
        help="Total evaluation spend cap, including calibration.",
    )
    parser.add_argument(
        "--pair-reserve-usd",
        type=float,
        default=0.30,
        help="Spend reserved before starting each baseline/candidate pair.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("research/live-evaluations"),
        help="Directory where paired JSONL records and summary JSON are written.",
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    if not math.isfinite(args.max_spend_usd) or args.max_spend_usd <= 0:
        parser.error("--max-spend-usd must be positive")
    if not math.isfinite(args.pair_reserve_usd) or args.pair_reserve_usd <= 0:
        parser.error("--pair-reserve-usd must be positive")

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
        f"DDG path={calibration['ddg_ms']:.0f} ms; "
        f"DDG failures={int(calibration['ddg_failures'])}/{len(tickers)}; "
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

    summary = run_paired_evaluation(
        baseline=lambda: langgraph_routed.run(tickers=tickers),
        candidate=lambda: langgoap_planned.run(
            tickers=tickers,
            preferred_search=provider,
            comparison_mode=comparison_mode,
            extraction_workers=extraction_workers,
        ),
        output_dir=args.output_dir,
        cohort=tickers,
        model="gpt-4o-mini",
        baseline_policy={
            "graph": "hand_routed",
            "search": "tavily",
            "comparison": "llm",
            "extraction_workers": 1,
        },
        candidate_policy={
            "search": provider,
            "comparison": comparison_mode,
            "extraction_workers": extraction_workers,
        },
        catalog_hash=catalog_hash(_catalog()),
        benchmark_version=BENCHMARK_VERSION,
        repetitions=args.repetitions,
        max_spend_usd=args.max_spend_usd,
        pair_reserve_usd=args.pair_reserve_usd,
        initial_spend_usd=calibration_cost,
    )
    print("## Budgeted paired evaluation")
    print(f"Results: {summary['summary_path']}")
    print(
        f"Completed pairs: {summary['completed_pairs']}/{summary['requested_pairs']}; "
        f"spend=${summary['total_measured_spend_usd']:.4f}/"
        f"${summary['max_spend_usd']:.2f}; stop={summary['stopped_reason']}"
    )
    print(
        f"Pareto gate: {summary['pareto_gate']['status']} — {summary['pareto_gate']['reason']}"
    )


if __name__ == "__main__":
    main()
