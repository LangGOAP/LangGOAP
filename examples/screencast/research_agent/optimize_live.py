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
import hashlib
import json
import math
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from langchain_openai import ChatOpenAI

import langgoap
from examples.screencast.research_agent import langgoap_planned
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


def _scenarios(ddg_failure_rate: float) -> tuple[Scenario, ...]:
    return (
        Scenario("normal"),
        Scenario("tavily_outage", (FailureRate("search_all_via_tavily", 1.0),)),
        Scenario(
            "ddg_calibrated_failure_rate",
            (
                FailureRate(
                    "search_all_via_ddg",
                    ddg_failure_rate,
                ),
            ),
        ),
    )


# Provider latency is filled from live search-only calibration in ``main``.
_COHORT_SIZE = 3


def _twin(calibration: dict[str, float]) -> Twin:
    return Twin(
        truths={
            "search_all_via_tavily": ActionTruth(
                cost=calibration["tavily_cost"],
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
            "compare_all_deterministically": ActionTruth(
                cost=0.0,
                latency_ms=calibration["compare_deterministic_ms"],
            ),
            "synthesize_summary": ActionTruth(
                cost=calibration["synthesize_cost"],
                latency_ms=calibration["synthesize_ms"],
            ),
        }
    )


def find_candidate(
    twin: Twin,
    *,
    ddg_failure_rate: float,
    storage: str,
    snapshot_version: str,
    study_name: str,
) -> OptimizationReport:
    """Run fixed-seed simulation using live-calibrated provider latencies."""
    report = optimize(
        _catalog(),
        GOAL,
        _space,
        start=START,
        twin=twin,
        scenarios=_scenarios(ddg_failure_rate),
        trials=16,
        runs=40,
        seeds=3,
        sampler_seed=17,
        baseline=HAND,
        storage=storage,
        study_name=study_name,
        snapshot_version=snapshot_version,
    )
    return report


def _live_catalog_hash(
    tickers: list[str],
    *,
    provider: Literal["tavily", "ddg"],
    comparison_mode: Literal["llm", "deterministic"],
    extraction_workers: int,
) -> str:
    """Hash the executable LangGOAP action schema for one live arm."""
    no_op = lambda *args, **kwargs: None
    functions = {
        name: no_op
        for name in (
            "tavily_search",
            "duckduckgo_search",
            "extract_earnings",
            "compare_to_consensus",
            "synthesize_summary",
        )
    }
    actions = langgoap_planned.build_actions(
        tickers,
        functions,
        preferred_search=provider,
        comparison_mode=comparison_mode,
        extraction_workers=extraction_workers,
    )
    return catalog_hash(actions)


def _trial_live_catalog_hash(tickers: list[str], trial: Any) -> str:
    params = trial.params
    return _live_catalog_hash(
        tickers,
        provider=params.get("preferred_search", "tavily"),
        comparison_mode=params.get("comparison_mode", "llm"),
        extraction_workers=int(params.get("extraction_workers", 1)),
    )


def _code_provenance() -> dict[str, str]:
    """Identify the committed revision and exact experiment implementation."""
    root = Path(__file__).resolve().parents[3]
    files = sorted((root / "langgoap").rglob("*.py")) + sorted(
        (root / "examples/screencast/research_agent").rglob("*.py")
    )
    files.extend((root / "pyproject.toml", root / "uv.lock"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unavailable"
    return {"git_commit": commit, "code_sha256": digest.hexdigest()}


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
                ticker: snippet for ticker, snippet in results if snippet is not None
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
    started = time.monotonic()
    for ticker in tickers:
        langgoap_planned._compare_eps(ticker, earnings[ticker])
    calibration["compare_deterministic_ms"] = (time.monotonic() - started) * 1_000
    before_synthesis = float(meter.snapshot()["total_cost_usd"])
    started = time.monotonic()
    tools["synthesize_summary"]([earnings[ticker] for ticker in tickers])
    calibration["synthesize_ms"] = (time.monotonic() - started) * 1_000
    total_cost = float(meter.snapshot()["total_cost_usd"])
    calibration["synthesize_cost"] = total_cost - before_synthesis
    return calibration, total_cost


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


def _accuracy_diagnostics(pairs_path: Path) -> list[str]:
    """Summarize scoreability and cited hosts by arm and ticker for audit logs."""
    stats: dict[tuple[str, str], dict[str, Any]] = {}
    with pairs_path.open(encoding="utf-8") as pairs_file:
        for line in pairs_file:
            pair = json.loads(line)
            for arm in ("baseline", "candidate"):
                for finding in pair.get(arm, {}).get("citation_checks", []):
                    ticker = str(finding.get("ticker") or "unknown")
                    values = stats.setdefault(
                        (arm, ticker),
                        {
                            "findings": 0,
                            "scorable": 0,
                            "matched_urls": 0,
                            "eps_values": set(),
                            "hosts": set(),
                            "cited_urls": set(),
                            "reference_urls": set(),
                        },
                    )
                    values["findings"] += 1
                    values["scorable"] += int(bool(finding.get("scorable")))
                    values["matched_urls"] += int(
                        bool(finding.get("matching_reference_urls"))
                    )
                    values["eps_values"].add(
                        (
                            finding.get("quarter"),
                            finding.get("eps_basis"),
                            finding.get("eps_reported"),
                            finding.get("eps_consensus"),
                        )
                    )
                    values["hosts"].update(
                        urlsplit(str(url)).netloc.lower()
                        for url in finding.get("cited_urls", [])
                        if urlsplit(str(url)).netloc
                    )
                    values["cited_urls"].update(
                        str(url) for url in finding.get("cited_urls", []) if url
                    )
                    values["reference_urls"].update(
                        str(url) for url in finding.get("reference_urls", []) if url
                    )

    lines: list[str] = []
    for (arm, ticker), values in sorted(stats.items()):
        eps_records = [
            {
                "quarter": quarter,
                "basis": basis,
                "reported": reported,
                "consensus": consensus,
            }
            for quarter, basis, reported, consensus in sorted(
                values["eps_values"], key=str
            )
        ]
        lines.append(
            f"{arm} {ticker}: {values['scorable']}/{values['findings']} scorable; "
            f"{values['matched_urls']}/{values['findings']} with a reference URL; "
            f"EPS records={eps_records!r}; cited hosts={sorted(values['hosts'])!r}"
            f"; cited URLs={sorted(values['cited_urls'])!r}; "
            f"reference URLs={sorted(values['reference_urls'])!r}"
        )
    return lines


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
        default=Path("examples/screencast/research_agent/evaluations"),
        help="Directory where immutable optimization and paired-run evidence is written.",
    )
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")
    if not math.isfinite(args.max_spend_usd) or args.max_spend_usd <= 0:
        parser.error("--max-spend-usd must be positive")
    if not math.isfinite(args.pair_reserve_usd) or args.pair_reserve_usd <= 0:
        parser.error("--pair-reserve-usd must be positive")

    tickers = list(TICKERS[:_COHORT_SIZE])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    calibration, calibration_cost = _calibrate_search_latency(tickers)
    twin = _twin(calibration)
    snapshot_version = (
        "live-calibration-"
        + hashlib.sha256(
            json.dumps(calibration, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()[:16]
    )
    study_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    study_name = f"research-agent-{study_stamp}-{snapshot_version[-8:]}"
    storage_path = (args.output_dir / f"{study_name}.sqlite3").resolve()
    report = find_candidate(
        twin,
        ddg_failure_rate=calibration["ddg_failures"] / len(tickers),
        storage=f"sqlite:///{storage_path}",
        snapshot_version=snapshot_version,
        study_name=study_name,
    )
    eligible = report.beats_baseline()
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
    code_provenance = _code_provenance()

    def trial_evidence(trial: Any) -> dict[str, Any]:
        return {
            **trial.to_dict(),
            "simulation_catalog_hash": trial.catalog,
            "live_catalog_hash": _trial_live_catalog_hash(tickers, trial),
            **code_provenance,
        }

    if not eligible:
        baseline_live_hash = _live_catalog_hash(
            tickers,
            provider="tavily",
            comparison_mode="llm",
            extraction_workers=1,
        )
        optimizer_artifact = {
            "schema_version": "langgoap-optimization-evidence-v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "snapshot_version": snapshot_version,
            "simulation_catalog_hash": (
                report.trials[0].catalog if report.trials else None
            ),
            "trials": [trial_evidence(trial) for trial in report.trials],
            "baseline": trial_evidence(report.baseline) if report.baseline else None,
            "front": [trial_evidence(trial) for trial in report.front],
            "eligible_front": [],
            "selected_trial": None,
            "calibration": calibration,
            "calibration_cost_usd": calibration_cost,
            "live_catalog_hashes": {"baseline": baseline_live_hash},
            "selection": "no simulated front trial dominates the hand policy",
            **code_provenance,
        }
        optimizer_path = args.output_dir / f"{study_name}-optimization.json"
        optimizer_path.write_text(
            json.dumps(optimizer_artifact, indent=2, sort_keys=True, allow_nan=False)
            + "\n",
            encoding="utf-8",
        )
        print(f"No eligible live candidate; optimization evidence: {optimizer_path}")
        return

    candidate = min(
        eligible,
        key=lambda trial: (
            trial.metrics["latency_p95_ms"],
            trial.metrics["cost_per_success"],
            trial.number,
        ),
    )
    provider = str(candidate.params["preferred_search"])
    comparison_mode = candidate.params["comparison_mode"]
    extraction_workers = int(candidate.params["extraction_workers"])
    print(
        f"Selected policy: preferred_search={provider}; "
        f"comparison_mode={comparison_mode}; extraction_workers={extraction_workers}; "
        f"live cohort={tickers}"
    )

    baseline_live_hash = _live_catalog_hash(
        tickers,
        provider="tavily",
        comparison_mode="llm",
        extraction_workers=1,
    )
    candidate_live_hash = _live_catalog_hash(
        tickers,
        provider=provider,  # type: ignore[arg-type] -- optimizer categorical space
        comparison_mode=comparison_mode,  # type: ignore[arg-type]
        extraction_workers=extraction_workers,
    )
    optimizer_artifact = {
        "schema_version": "langgoap-optimization-evidence-v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "snapshot_version": snapshot_version,
        "simulation_catalog_hash": report.trials[0].catalog if report.trials else None,
        "trials": [trial_evidence(trial) for trial in report.trials],
        "baseline": trial_evidence(report.baseline) if report.baseline else None,
        "front": [trial_evidence(trial) for trial in report.front],
        "eligible_front": [trial_evidence(trial) for trial in eligible],
        "selected_trial": trial_evidence(candidate),
        "calibration": calibration,
        "calibration_cost_usd": calibration_cost,
        "live_catalog_hashes": {
            "baseline": baseline_live_hash,
            "candidate": candidate_live_hash,
        },
        **code_provenance,
    }
    optimizer_path = args.output_dir / f"{study_name}-optimization.json"
    optimizer_path.write_text(
        json.dumps(optimizer_artifact, indent=2, sort_keys=True, allow_nan=False)
        + "\n",
        encoding="utf-8",
    )
    live_catalog_pair_hash = hashlib.sha256(
        json.dumps(
            {"baseline": baseline_live_hash, "candidate": candidate_live_hash},
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    summary = run_paired_evaluation(
        baseline=lambda: langgoap_planned.run(
            tickers=tickers,
            preferred_search="tavily",
            comparison_mode="llm",
            extraction_workers=1,
        ),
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
            "graph": "langgoap_planned",
            "search": "tavily",
            "comparison": "llm",
            "extraction_workers": 1,
        },
        candidate_policy={
            "search": provider,
            "comparison": comparison_mode,
            "extraction_workers": extraction_workers,
        },
        catalog_hash=live_catalog_pair_hash,
        benchmark_version=BENCHMARK_VERSION,
        provenance={
            **code_provenance,
            "snapshot_version": snapshot_version,
            "simulation_catalog_hash": optimizer_artifact["simulation_catalog_hash"],
            "live_catalog_hashes": optimizer_artifact["live_catalog_hashes"],
            "optimizer_evidence_path": str(optimizer_path),
            "optimizer_storage_path": str(storage_path),
            "selected_trial": candidate.to_dict(),
        },
        repetitions=args.repetitions,
        max_spend_usd=args.max_spend_usd,
        pair_reserve_usd=args.pair_reserve_usd,
        initial_spend_usd=calibration_cost,
    )
    print("## Budgeted paired evaluation")
    print(f"Optimization evidence: {optimizer_path}")
    print(f"Results: {summary['summary_path']}")
    print(
        f"Completed pairs: {summary['completed_pairs']}/{summary['requested_pairs']}; "
        f"spend=${summary['total_measured_spend_usd']:.4f}/"
        f"${summary['max_spend_usd']:.2f}; stop={summary['stopped_reason']}"
    )
    print("Factual accuracy diagnostics:")
    for line in _accuracy_diagnostics(Path(summary["pairs_path"])):
        print(f"- {line}")
    print(
        f"Pareto gate: {summary['pareto_gate']['status']} — {summary['pareto_gate']['reason']}"
    )


if __name__ == "__main__":
    main()
