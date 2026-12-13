"""Budget-reserved, paired live policy evaluation for the research screencast."""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from examples.screencast.research_agent.shared import RunResult

_SCHEMA_VERSION = "langgoap-live-evaluation-v2"
_DEFAULT_RESAMPLES = 2_000
_MIN_COMPARABLE_PAIRS = 10


def run_paired_evaluation(
    *,
    baseline: Callable[[], RunResult],
    candidate: Callable[[], RunResult],
    output_dir: Path,
    cohort: Sequence[str],
    model: str,
    baseline_policy: Mapping[str, Any],
    candidate_policy: Mapping[str, Any],
    catalog_hash: str,
    benchmark_version: str,
    provenance: Mapping[str, Any] | None = None,
    repetitions: int = 10,
    max_spend_usd: float,
    pair_reserve_usd: float,
    initial_spend_usd: float = 0.0,
    seed: int = 17,
    resamples: int = _DEFAULT_RESAMPLES,
) -> dict[str, Any]:
    """Run matched baseline/candidate pairs, reserving a full pair before each.

    ``initial_spend_usd`` accounts for live calibration performed before the
    evaluator starts. ``pair_reserve_usd`` is a conservative reservation: a
    pair is never started unless that full amount remains under the total cap.
    The evaluator stops after any pair whose measured spend exceeds its
    reservation, so it will not begin another pair over budget.

    Only structured run metadata and quality results are persisted; prompts,
    summaries, API keys, and environment variables are never written.
    """
    _validate_positive_finite("max_spend_usd", max_spend_usd)
    _validate_positive_finite("pair_reserve_usd", pair_reserve_usd)
    _validate_nonnegative_finite("initial_spend_usd", initial_spend_usd)
    if repetitions < 1:
        raise ValueError("repetitions must be at least 1")
    if resamples < 100:
        raise ValueError("resamples must be at least 100")

    configuration = {
        "schema_version": _SCHEMA_VERSION,
        "cohort": list(cohort),
        "model": model,
        "baseline_policy": dict(baseline_policy),
        "candidate_policy": dict(candidate_policy),
        "catalog_hash": catalog_hash,
        "benchmark_version": benchmark_version,
        "max_spend_usd": max_spend_usd,
        "pair_reserve_usd": pair_reserve_usd,
        "requested_pairs": repetitions,
        "pair_order_policy": "alternate baseline-first and candidate-first",
        "bootstrap_seed": seed,
        "provenance": dict(provenance or {}),
    }
    config_json = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
    signature = hashlib.sha256(config_json.encode()).hexdigest()
    evaluation_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{signature[:10]}-{uuid.uuid4().hex[:6]}"
    run_dir = output_dir / f"evaluation-{evaluation_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    pairs_path = run_dir / "pairs.jsonl"
    summary_path = run_dir / "summary.json"

    pairs: list[dict[str, Any]] = []
    spent = initial_spend_usd
    stopped_reason = "requested_pairs_completed"
    incomplete_pair = False

    with pairs_path.open("w", encoding="utf-8") as records:
        for pair_index in range(1, repetitions + 1):
            if spent + pair_reserve_usd > max_spend_usd + 1e-12:
                stopped_reason = "insufficient_budget_for_next_pair"
                break

            record: dict[str, Any] = {
                "schema_version": _SCHEMA_VERSION,
                "evaluation_id": evaluation_id,
                "configuration_signature": signature,
                "pair_index": pair_index,
                "pair_reserve_usd": pair_reserve_usd,
                "run_order": [],
                "provenance": dict(provenance or {}),
                "baseline": None,
                "candidate": None,
                "complete": False,
                "error": None,
            }
            try:
                order = (
                    (
                        ("baseline", baseline),
                        ("candidate", candidate),
                    )
                    if pair_index % 2
                    else (
                        ("candidate", candidate),
                        ("baseline", baseline),
                    )
                )
                for name, run in order:
                    result = run()
                    record[name] = _serialize_run(result)
                    record["run_order"].append(name)
                    spent += _run_cost(result)
                record["complete"] = True
            except Exception as exc:  # noqa: BLE001 - persist pair failures safely.
                # Do not persist exception text: clients may include request
                # payloads or credentials in their error messages.
                record["error"] = type(exc).__name__
                incomplete_pair = True
                stopped_reason = "incomplete_pair"

            record["measured_pair_spend_usd"] = _record_cost(record)
            record["cumulative_spend_usd"] = spent
            records.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
            records.flush()
            pairs.append(record)

            if incomplete_pair:
                break
            if spent > max_spend_usd + 1e-12:
                stopped_reason = "measured_pair_exceeded_reservation"
                break

    summary = {
        "schema_version": _SCHEMA_VERSION,
        "evaluation_id": evaluation_id,
        "configuration_signature": signature,
        "configuration": configuration,
        "pairs_path": str(pairs_path),
        "summary_path": str(summary_path),
        "requested_pairs": repetitions,
        "completed_pairs": sum(pair["complete"] for pair in pairs),
        "incomplete_pairs": sum(not pair["complete"] for pair in pairs),
        "initial_spend_usd": initial_spend_usd,
        "calibration_spend_usd": initial_spend_usd,
        "measured_pair_spend_usd": sum(
            pair["measured_pair_spend_usd"] for pair in pairs
        ),
        "total_measured_spend_usd": spent,
        "max_spend_usd": max_spend_usd,
        "stopped_reason": stopped_reason,
        "baseline": _aggregate(pairs, "baseline"),
        "candidate": _aggregate(pairs, "candidate"),
        "paired_differences": _paired_differences(
            pairs, seed=seed, resamples=resamples
        ),
    }
    summary["pareto_gate"] = _pareto_gate(summary["paired_differences"])
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def _serialize_run(result: RunResult) -> dict[str, Any]:
    quality = result.quality_metrics or {}
    accuracy = quality.get("factual_accuracy") or {}
    return {
        "status": result.status,
        "success": _success(result),
        "cost_usd": _run_cost(result),
        "tokens": int(result.cost_summary.get("total_tokens", 0)),
        "llm_calls": int(result.cost_summary.get("llm_call_count", 0)),
        "elapsed_s": float(result.elapsed_s),
        "stage_elapsed_s": dict(result.stage_elapsed_s or {}),
        # Concurrent provider calls' durations sum wall time across workers;
        # stage_elapsed_s holds the corresponding end-to-end wall duration.
        "provider_search_cumulative_call_s": dict(
            result.cost_summary.get("search_elapsed_s", {})
        ),
        "provider_call_counts": {
            "tavily_search": int(result.cost_summary.get("tavily_call_count", 0)),
            "tavily_extract_urls": int(
                result.cost_summary.get("tavily_extract_url_count", 0)
            ),
            "ddg_search": int(result.cost_summary.get("ddg_call_count", 0)),
        },
        "path_taken": list(result.path_taken or []),
        # Exception messages and raw finding/evidence payloads are unnecessary
        # for policy comparison and may contain provider response details.
        "error": "run_failed" if result.error else None,
        "quality": {
            key: quality.get(key)
            for key in (
                "scorable_findings",
                "unscorable_findings",
                "consistent_findings",
                "consistency_rate",
            )
        },
        "citation_checks": [
            {
                "ticker": item.get("ticker"),
                "quarter": item.get("quarter"),
                "eps_basis": item.get("eps_basis"),
                "eps_reported": item.get("eps_reported"),
                "eps_consensus": item.get("eps_consensus"),
                "verdict": item.get("verdict"),
                "scorable": bool(item.get("scorable")),
                "reported_eps_correct": bool(item.get("reported_eps_correct")),
                "consensus_eps_correct": bool(item.get("consensus_eps_correct")),
                "eps_pair_correct": bool(item.get("eps_pair_correct")),
                "verdict_correct": item.get("verdict_correct"),
                "cited_urls": [
                    str(evidence.get("url"))
                    for evidence in item.get("evidence", [])
                    if isinstance(evidence, Mapping) and evidence.get("url")
                ],
                "matching_reference_urls": [
                    str(evidence.get("url"))
                    for evidence in item.get("matched_reference_evidence", [])
                    if isinstance(evidence, Mapping) and evidence.get("url")
                ],
                "reference_urls": [
                    str(source.get("url"))
                    for source in item.get("reference_sources", [])
                    if isinstance(source, Mapping) and source.get("url")
                ],
            }
            for item in accuracy.get("findings", [])
        ],
        # No returned findings means no correct findings; keeping this as
        # None would drop the run from the paired accuracy denominator.
        "eps_pair_accuracy": _accuracy_or_zero(accuracy.get("extraction_accuracy")),
        "verdict_accuracy": _accuracy_or_zero(accuracy.get("verdict_accuracy")),
        "eps_scorable_findings": int(accuracy.get("scorable_findings", 0)),
    }


def _success(result: RunResult) -> bool:
    return result.status in {"ok", "goal_achieved"} and bool(result.summary_text)


def _accuracy_or_zero(value: Any) -> float:
    """Use zero for missing/invalid accuracy so failed scoring cannot vanish."""
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or not 0.0 <= value <= 1.0
    ):
        return 0.0
    return float(value)


def _run_cost(result: RunResult) -> float:
    cost = float(result.cost_summary.get("total_cost_usd", 0.0))
    if not math.isfinite(cost) or cost < 0:
        raise ValueError("run cost must be a finite nonnegative number")
    return cost


def _record_cost(record: Mapping[str, Any]) -> float:
    return sum(
        float(record[policy]["cost_usd"])
        for policy in ("baseline", "candidate")
        if record.get(policy) is not None
    )


def _aggregate(pairs: Sequence[Mapping[str, Any]], policy: str) -> dict[str, Any]:
    runs = [pair[policy] for pair in pairs if pair.get("complete")]
    if not runs:
        return {
            "runs": 0,
            "success_rate": None,
            "mean_cost_usd": None,
            "mean_cost_per_success_usd": None,
            "factual_accuracy": None,
            "verdict_accuracy": None,
            "p95_elapsed_s": None,
        }
    success_rate = statistics.fmean(float(run["success"]) for run in runs)
    costs = [float(run["cost_usd"]) for run in runs]
    successful_costs = [cost for run, cost in zip(runs, costs) if run["success"]]
    factual = [run["eps_pair_accuracy"] for run in runs]
    factual = [float(value) for value in factual if value is not None]
    verdicts = [run["verdict_accuracy"] for run in runs]
    verdicts = [float(value) for value in verdicts if value is not None]
    elapsed = [float(run["elapsed_s"]) for run in runs]
    return {
        "runs": len(runs),
        "success_rate": success_rate,
        "mean_cost_usd": statistics.fmean(costs),
        "mean_cost_per_success_usd": (
            statistics.fmean(successful_costs) if successful_costs else None
        ),
        "factual_accuracy": statistics.fmean(factual) if factual else None,
        "verdict_accuracy": statistics.fmean(verdicts) if verdicts else None,
        "p95_elapsed_s": _percentile(elapsed, 0.95),
    }


def _paired_differences(
    pairs: Sequence[Mapping[str, Any]], *, seed: int, resamples: int
) -> dict[str, Any]:
    complete = [pair for pair in pairs if pair.get("complete")]
    metrics: dict[str, tuple[list[float], list[float], str]] = {
        "success_rate": (
            [float(pair["candidate"]["success"]) for pair in complete],
            [float(pair["baseline"]["success"]) for pair in complete],
            "higher",
        ),
        "mean_cost_usd": (
            [float(pair["candidate"]["cost_usd"]) for pair in complete],
            [float(pair["baseline"]["cost_usd"]) for pair in complete],
            "lower",
        ),
        "factual_accuracy": (
            [pair["candidate"]["eps_pair_accuracy"] for pair in complete],
            [pair["baseline"]["eps_pair_accuracy"] for pair in complete],
            "higher",
        ),
        "verdict_accuracy": (
            [pair["candidate"]["verdict_accuracy"] for pair in complete],
            [pair["baseline"]["verdict_accuracy"] for pair in complete],
            "higher",
        ),
    }
    output: dict[str, Any] = {}
    for offset, (name, (candidate_values, baseline_values, direction)) in enumerate(
        metrics.items()
    ):
        comparable = [
            (float(candidate), float(baseline))
            for candidate, baseline in zip(candidate_values, baseline_values)
            if candidate is not None and baseline is not None
        ]
        differences = [candidate - baseline for candidate, baseline in comparable]
        output[name] = {
            "direction": direction,
            "comparable_pairs": len(differences),
            "candidate_minus_baseline_mean": (
                statistics.fmean(differences) if differences else None
            ),
            "ci95": _bootstrap_mean_ci(
                differences, seed=seed + offset, resamples=resamples
            ),
        }

    factual = output["factual_accuracy"]
    factual["candidate_scorable_findings"] = sum(
        int(pair["candidate"].get("eps_scorable_findings", 0)) for pair in complete
    )
    factual["baseline_scorable_findings"] = sum(
        int(pair["baseline"].get("eps_scorable_findings", 0)) for pair in complete
    )
    factual["comparable_scorable_findings"] = sum(
        len(_matched_scorable_findings(pair)) for pair in complete
    )

    candidate_elapsed = [float(pair["candidate"]["elapsed_s"]) for pair in complete]
    baseline_elapsed = [float(pair["baseline"]["elapsed_s"]) for pair in complete]
    latency_differences = _bootstrap_percentile_difference_ci(
        candidate_elapsed,
        baseline_elapsed,
        percentile=0.95,
        seed=seed + len(metrics),
        resamples=resamples,
    )
    output["p95_elapsed_s"] = {
        "direction": "lower",
        "comparable_pairs": len(complete),
        "candidate_minus_baseline_mean": (
            _percentile(candidate_elapsed, 0.95) - _percentile(baseline_elapsed, 0.95)
            if complete
            else None
        ),
        "ci95": latency_differences,
    }
    return output


def _pareto_gate(differences: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    required = (
        "success_rate",
        "factual_accuracy",
        "mean_cost_usd",
        "p95_elapsed_s",
    )
    insufficient = [
        key
        for key in required
        if differences.get(key, {}).get("ci95") is None
        or differences.get(key, {}).get("comparable_pairs", 0) < _MIN_COMPARABLE_PAIRS
    ]
    factual = differences.get("factual_accuracy", {})
    accuracy_coverage_insufficient = (
        factual.get("candidate_scorable_findings", 0) < _MIN_COMPARABLE_PAIRS
        or factual.get("baseline_scorable_findings", 0) < _MIN_COMPARABLE_PAIRS
        or factual.get("comparable_scorable_findings", 0) < _MIN_COMPARABLE_PAIRS
    )
    if accuracy_coverage_insufficient and "factual_accuracy" not in insufficient:
        insufficient.append("factual_accuracy")
    if insufficient:
        return {
            "dominates": False,
            "status": "inconclusive",
            "minimum_comparable_pairs": _MIN_COMPARABLE_PAIRS,
            "insufficient_evidence": insufficient,
            "reason": (
                "need at least "
                f"{_MIN_COMPARABLE_PAIRS} comparable pairs with confidence intervals for: "
                + ", ".join(insufficient)
                + (
                    "; factual accuracy also requires at least "
                    f"{_MIN_COMPARABLE_PAIRS} scorable findings in each arm and "
                    "matched scorable findings across arms"
                    if accuracy_coverage_insufficient
                    else ""
                )
            ),
        }
    no_regression = True
    improvement = False
    regressions: list[str] = []
    improvements: list[str] = []
    uncertain: list[str] = []
    for key in required:
        low, high = differences[key]["ci95"]
        if differences[key]["direction"] == "higher":
            regressed = high < 0.0
            improved = low > 0.0
            noninferior = low >= 0.0
        else:
            regressed = low > 0.0
            improved = high < 0.0
            noninferior = high <= 0.0
        no_regression &= not regressed
        improvement |= improved
        if regressed:
            regressions.append(key)
        if improved:
            improvements.append(key)
        if not regressed and not noninferior:
            uncertain.append(key)
    dominates = bool(no_regression and improvement and not uncertain)
    if regressions:
        status = "fail"
        reason = "candidate regresses on: " + ", ".join(regressions)
    elif uncertain:
        status = "inconclusive"
        reason = "non-regression is unproven for: " + ", ".join(uncertain)
    elif dominates:
        status = "pass"
        reason = "candidate is noninferior on all measured objectives and improves at least one"
    else:
        status = "fail"
        reason = "no measured objective has a proven improvement"
    return {
        "dominates": dominates,
        "status": status,
        "regressions": regressions,
        "improvements": improvements,
        "uncertain": uncertain,
        "minimum_comparable_pairs": _MIN_COMPARABLE_PAIRS,
        "reason": reason,
    }


def _matched_scorable_findings(pair: Mapping[str, Any]) -> set[tuple[str, str]]:
    """Count only ticker/quarter facts scoreable from both policy arms."""

    def keys(policy: str) -> set[tuple[str, str]]:
        return {
            (str(item.get("ticker", "")), str(item.get("quarter", "")))
            for item in pair[policy].get("citation_checks", [])
            if item.get("scorable")
        }

    return keys("candidate") & keys("baseline")


def _bootstrap_mean_ci(
    differences: Sequence[float], *, seed: int, resamples: int
) -> list[float] | None:
    if not differences:
        return None
    if len(differences) == 1:
        value = float(differences[0])
        return [value, value]
    rng = random.Random(seed)
    means = [
        statistics.fmean(rng.choices(differences, k=len(differences)))
        for _ in range(resamples)
    ]
    return [_percentile(means, 0.025), _percentile(means, 0.975)]


def _bootstrap_percentile_difference_ci(
    candidate: Sequence[float],
    baseline: Sequence[float],
    *,
    percentile: float,
    seed: int,
    resamples: int,
) -> list[float] | None:
    if not candidate:
        return None
    if len(candidate) == 1:
        return [candidate[0] - baseline[0], candidate[0] - baseline[0]]
    rng = random.Random(seed)
    deltas: list[float] = []
    for _ in range(resamples):
        indices = [rng.randrange(len(candidate)) for _ in candidate]
        deltas.append(
            _percentile([candidate[i] for i in indices], percentile)
            - _percentile([baseline[i] for i in indices], percentile)
        )
    return [_percentile(deltas, 0.025), _percentile(deltas, 0.975)]


def _percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    if not 0.0 <= percentile <= 1.0:
        raise ValueError("percentile must be in [0, 1]")
    if len(ordered) == 1:
        return float(ordered[0])
    position = percentile * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower
    return float(ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction)


def _validate_positive_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number")


def _validate_nonnegative_finite(name: str, value: float) -> None:
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a nonnegative finite number")
