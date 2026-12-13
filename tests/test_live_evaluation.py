"""Offline coverage for the reusable live-pair evaluator."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from examples.screencast.research_agent.live_evaluation import (
    _pareto_gate,
    _serialize_run,
    run_paired_evaluation,
)


def _run(*, elapsed: float = 1.0, accuracy: float = 1.0, cost: float = 0.1):
    return SimpleNamespace(
        name="fake",
        status="ok",
        cost_summary={
            "total_cost_usd": cost,
            "total_tokens": 12,
            "llm_call_count": 1,
            "tavily_call_count": 1,
            "tavily_extract_url_count": 3,
            "ddg_call_count": 0,
            "search_elapsed_s": {"ddg": 2.0, "tavily": 0.5},
        },
        summary_text="private generated summary",
        elapsed_s=elapsed,
        error=None,
        path_taken=["search", "synthesize"],
        stage_elapsed_s={"search": elapsed / 2},
        quality_metrics={
            "scorable_findings": 1,
            "consistent_findings": 1,
            "consistency_rate": 1.0,
            "factual_accuracy": {
                "extraction_accuracy": accuracy,
                "verdict_accuracy": accuracy,
                "scorable_findings": 1,
                "findings": [
                    {
                        "ticker": "AAPL",
                        "quarter": "FY2026 Q4",
                        "eps_basis": "GAAP diluted",
                        "eps_reported": 2.1,
                        "eps_consensus": 1.99,
                        "verdict": "beat",
                        "scorable": True,
                        "reported_eps_correct": True,
                        "consensus_eps_correct": True,
                        "eps_pair_correct": True,
                        "verdict_correct": True,
                        "evidence": [{"url": "https://example.test/source"}],
                        "matched_reference_evidence": [
                            {"url": "https://example.test/source"}
                        ],
                        "private_text": "private provider text",
                    }
                ],
            },
        },
    )


def _kwargs(tmp_path: Path, **overrides):
    args = {
        "baseline": lambda: _run(),
        "candidate": lambda: _run(elapsed=0.5),
        "output_dir": tmp_path,
        "cohort": ["A", "B"],
        "model": "test-model",
        "baseline_policy": {"search": "hand"},
        "candidate_policy": {"search": "optimized"},
        "catalog_hash": "abc123",
        "benchmark_version": "fixture-v1",
        "provenance": {"code_sha256": "abc"},
        "repetitions": 10,
        "max_spend_usd": 5.0,
        "pair_reserve_usd": 0.3,
        "resamples": 100,
    }
    args.update(overrides)
    return args


def test_stops_before_starting_pair_without_full_reservation(tmp_path: Path) -> None:
    calls = []
    summary = run_paired_evaluation(
        **_kwargs(
            tmp_path,
            baseline=lambda: calls.append("baseline") or _run(),
            candidate=lambda: calls.append("candidate") or _run(),
            initial_spend_usd=0.8,
            max_spend_usd=1.0,
            pair_reserve_usd=0.3,
        )
    )

    assert calls == []
    assert summary["completed_pairs"] == 0
    assert summary["stopped_reason"] == "insufficient_budget_for_next_pair"
    assert summary["pareto_gate"]["status"] == "inconclusive"


def test_empty_findings_count_as_incorrect_instead_of_unpaired() -> None:
    failed = _run(accuracy=0.0)
    failed.quality_metrics["factual_accuracy"] = {
        "extraction_accuracy": None,
        "verdict_accuracy": None,
        "scorable_findings": 0,
        "unscorable_findings": 0,
        "findings": [],
    }

    serialized = _serialize_run(failed)

    assert serialized["eps_pair_accuracy"] == 0.0
    assert serialized["verdict_accuracy"] == 0.0


def test_incomplete_pair_is_persisted_and_stops_following_pairs(tmp_path: Path) -> None:
    calls = []

    def fail_with_secret():
        calls.append("candidate")
        raise RuntimeError("credential=do-not-persist")

    summary = run_paired_evaluation(
        **_kwargs(
            tmp_path,
            baseline=lambda: calls.append("baseline") or _run(),
            candidate=fail_with_secret,
        )
    )

    pair_lines = Path(summary["pairs_path"]).read_text().splitlines()
    record = json.loads(pair_lines[0])
    assert calls == ["baseline", "candidate"]
    assert summary["incomplete_pairs"] == 1
    assert summary["stopped_reason"] == "incomplete_pair"
    assert record["complete"] is False
    assert record["error"] == "RuntimeError"
    assert record["run_order"] == ["baseline"]
    assert "do-not-persist" not in pair_lines[0]


def test_records_are_serializable_comparable_and_exclude_prompt_text(
    tmp_path: Path,
) -> None:
    first = run_paired_evaluation(**_kwargs(tmp_path))
    second = run_paired_evaluation(**_kwargs(tmp_path, initial_spend_usd=0.01))

    assert first["configuration_signature"] == second["configuration_signature"]
    assert first["evaluation_id"] != second["evaluation_id"]
    assert first["completed_pairs"] == 10
    record = json.loads(Path(first["pairs_path"]).read_text().splitlines()[0])
    serialized = json.dumps(record)
    assert record["baseline"]["cost_usd"] == pytest.approx(0.1)
    assert record["baseline"]["eps_pair_accuracy"] == 1.0
    assert record["baseline"]["eps_scorable_findings"] == 1
    citation = record["baseline"]["citation_checks"][0]
    assert citation["eps_reported"] == 2.1
    assert citation["eps_consensus"] == 1.99
    assert citation["eps_pair_correct"] is True
    assert "private generated summary" not in serialized
    assert "private provider text" not in serialized
    assert "api_key" not in serialized.lower()
    assert record["baseline"]["provider_search_cumulative_call_s"] == {
        "ddg": 2.0,
        "tavily": 0.5,
    }
    assert record["baseline"]["provider_call_counts"] == {
        "tavily_search": 1,
        "tavily_extract_urls": 3,
        "ddg_search": 0,
    }
    summary_on_disk = json.loads(Path(first["summary_path"]).read_text())
    assert summary_on_disk["configuration"]["benchmark_version"] == "fixture-v1"
    assert summary_on_disk["configuration"]["catalog_hash"] == "abc123"
    assert summary_on_disk["configuration"]["provenance"]["code_sha256"] == "abc"
    assert record["run_order"] == ["baseline", "candidate"]
    second_record = json.loads(Path(first["pairs_path"]).read_text().splitlines()[1])
    assert second_record["run_order"] == ["candidate", "baseline"]


def test_pareto_gate_requires_no_regression_and_an_improvement() -> None:
    def differences(
        *,
        success=(0.0, 0.0),
        accuracy=(0.0, 0.0),
        cost=(0.0, 0.0),
        latency=(-1.0, -0.5),
    ):
        return {
            "success_rate": {
                "direction": "higher",
                "comparable_pairs": 10,
                "ci95": list(success),
            },
            "factual_accuracy": {
                "direction": "higher",
                "comparable_pairs": 10,
                "ci95": list(accuracy),
                "candidate_scorable_findings": 10,
                "baseline_scorable_findings": 10,
                "comparable_scorable_findings": 10,
            },
            "mean_cost_usd": {
                "direction": "lower",
                "comparable_pairs": 10,
                "ci95": list(cost),
            },
            "p95_elapsed_s": {
                "direction": "lower",
                "comparable_pairs": 10,
                "ci95": list(latency),
            },
        }

    assert _pareto_gate(differences())["status"] == "pass"
    assert _pareto_gate(differences(accuracy=(-0.1, -0.01)))["status"] == "fail"
    regression = _pareto_gate(differences(latency=(0.01, 0.1)))
    assert regression["status"] == "fail"
    assert regression["regressions"] == ["p95_elapsed_s"]
    assert _pareto_gate({})["status"] == "inconclusive"


def test_pareto_gate_rejects_accuracy_with_no_scorable_findings() -> None:
    differences = {
        "success_rate": {"direction": "higher", "comparable_pairs": 10, "ci95": [0, 0]},
        "factual_accuracy": {
            "direction": "higher",
            "comparable_pairs": 10,
            "ci95": [0, 0],
            "candidate_scorable_findings": 0,
            "baseline_scorable_findings": 0,
            "comparable_scorable_findings": 0,
        },
        "mean_cost_usd": {
            "direction": "lower",
            "comparable_pairs": 10,
            "ci95": [-1, -1],
        },
        "p95_elapsed_s": {
            "direction": "lower",
            "comparable_pairs": 10,
            "ci95": [-1, -1],
        },
    }

    gate = _pareto_gate(differences)

    assert gate["status"] == "inconclusive"
    assert gate["insufficient_evidence"] == ["factual_accuracy"]


def test_pareto_gate_does_not_treat_a_zero_crossing_interval_as_noninferior() -> None:
    def metric(direction: str, ci: tuple[float, float], pairs: int = 10):
        return {
            "direction": direction,
            "comparable_pairs": pairs,
            "ci95": list(ci),
        }

    differences = {
        "success_rate": metric("higher", (0.0, 0.0)),
        "factual_accuracy": metric("higher", (0.5, 1.0)),
        "mean_cost_usd": metric("lower", (0.0, 0.0)),
        "p95_elapsed_s": metric("lower", (-0.8, 16.4)),
    }
    differences["factual_accuracy"].update(
        candidate_scorable_findings=10,
        baseline_scorable_findings=10,
        comparable_scorable_findings=10,
    )

    gate = _pareto_gate(differences)

    assert gate["status"] == "inconclusive"
    assert gate["dominates"] is False
    assert gate["uncertain"] == ["p95_elapsed_s"]


def test_pareto_gate_requires_ten_comparable_pairs_per_objective() -> None:
    def metric(direction: str, ci: tuple[float, float], pairs: int):
        return {
            "direction": direction,
            "comparable_pairs": pairs,
            "ci95": list(ci),
        }

    differences = {
        "success_rate": metric("higher", (0.0, 0.0), 2),
        "factual_accuracy": metric("higher", (1.0, 1.0), 1),
        "mean_cost_usd": metric("lower", (0.0, 0.0), 10),
        "p95_elapsed_s": metric("lower", (-0.8, 16.4), 2),
    }

    gate = _pareto_gate(differences)

    assert gate["status"] == "inconclusive"
    assert gate["dominates"] is False
    assert gate["insufficient_evidence"] == [
        "success_rate",
        "factual_accuracy",
        "p95_elapsed_s",
    ]


def test_percentile_uses_linear_interpolation_for_small_samples() -> None:
    from examples.screencast.research_agent.live_evaluation import _percentile

    assert _percentile([1.0, 10.0], 0.95) == pytest.approx(9.55)
