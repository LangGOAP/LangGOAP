"""Common ``RunResult`` returned by all four screencast versions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from examples.screencast.research_agent.shared.eps_benchmark import (
    BENCHMARK_VERSION,
    EPS_BENCHMARK,
)


def assess_eps_consistency(findings: list[dict[str, Any]]) -> dict[str, Any]:
    """Check that verdicts and deltas agree with the extracted EPS pair.

    This is a deterministic analysis-consistency check. It does not verify
    that the extracted EPS values match an external financial source.
    """
    scorable = 0
    consistent = 0
    for finding in findings:
        reported = finding.get("eps_reported")
        consensus = finding.get("eps_consensus")
        if (
            not isinstance(reported, (int, float))
            or isinstance(reported, bool)
            or not isinstance(consensus, (int, float))
            or isinstance(consensus, bool)
            or not math.isfinite(reported)
            or not math.isfinite(consensus)
        ):
            continue
        scorable += 1
        expected_delta = float(reported) - float(consensus)
        expected_verdict = (
            "beat" if expected_delta > 0 else "miss" if expected_delta < 0 else "inline"
        )
        actual_delta = finding.get("delta")
        if (
            finding.get("verdict") == expected_verdict
            and isinstance(actual_delta, (int, float))
            and math.isclose(actual_delta, expected_delta, rel_tol=0.0, abs_tol=1e-5)
        ):
            consistent += 1
    return {
        "finding_count": len(findings),
        "scorable_findings": scorable,
        "consistent_findings": consistent,
        "consistency_rate": consistent / scorable if scorable else 0.0,
    }


def assess_eps_accuracy(
    findings: list[dict[str, Any]], *, tolerance: float = 0.011
) -> dict[str, Any]:
    """Score extracted values and derived verdicts against frozen references.

    A cited URL must match one of the benchmark's frozen reference URLs. The
    strict accuracies use every finding as the denominator: missing or
    unscorable values count as incorrect rather than disappearing from the
    result. This is an evaluation set for the screencast, not a live financial
    data service.
    """
    scored: list[dict[str, Any]] = []
    for finding in findings:
        ticker = str(finding.get("ticker", "")).upper()
        quarter = finding.get("quarter")
        reference = (
            EPS_BENCHMARK.get((ticker, quarter)) if isinstance(quarter, str) else None
        )
        evidence = finding.get("source_evidence")
        valid_evidence = (
            [
                item
                for item in evidence or []
                if isinstance(item, dict)
                and all(item.get(key) for key in ("url", "title", "retrieved_at"))
            ]
            if isinstance(evidence, list)
            else []
        )
        reference_urls = {
            _canonical_url(str(source.get("url", "")))
            for source in (reference or {}).get("reference_sources", [])
            if source.get("url")
        }
        matched_evidence = [
            item
            for item in valid_evidence
            if _canonical_url(str(item["url"])) in reference_urls
        ]
        reported = finding.get("eps_reported")
        consensus = finding.get("eps_consensus")
        if (
            reference is None
            or finding.get("eps_basis") != reference["basis"]
            or not matched_evidence
            or not _valid_eps(reported)
            or not _valid_eps(consensus)
        ):
            scored.append(
                {
                    "ticker": ticker,
                    "quarter": quarter,
                    "eps_basis": finding.get("eps_basis"),
                    "eps_reported": reported,
                    "eps_consensus": consensus,
                    "verdict": finding.get("verdict"),
                    "scorable": False,
                    "reported_eps_correct": False,
                    "consensus_eps_correct": False,
                    "eps_pair_correct": False,
                    "verdict_scorable": False,
                    "verdict_correct": False,
                    "reason": (
                        "unknown reference, mismatched quarter/basis, missing valid EPS, "
                        "or no citation matching a benchmark source URL"
                    ),
                    "evidence": valid_evidence,
                    "matched_reference_evidence": matched_evidence,
                    "reference_sources": (reference or {}).get("reference_sources", []),
                }
            )
            continue

        reported_ok = _matches_eps(reported, reference["reported"], tolerance)
        consensus_ok = _matches_eps(consensus, reference["consensus"], tolerance)
        expected_delta = float(reference["reported"]) - float(reference["consensus"])
        expected_verdict = (
            "beat" if expected_delta > 0 else "miss" if expected_delta < 0 else "inline"
        )
        scored.append(
            {
                "ticker": ticker,
                "quarter": quarter,
                "eps_basis": finding.get("eps_basis"),
                "eps_reported": reported,
                "eps_consensus": consensus,
                "verdict": finding.get("verdict"),
                "scorable": True,
                "reported_eps_correct": reported_ok,
                "consensus_eps_correct": consensus_ok,
                "eps_pair_correct": reported_ok and consensus_ok,
                "verdict_scorable": reported_ok and consensus_ok,
                "verdict_correct": (
                    (finding.get("verdict") == expected_verdict)
                    if reported_ok and consensus_ok
                    else None
                ),
                "expected_verdict": expected_verdict,
                "reference_sources": reference["reference_sources"],
                "evidence": matched_evidence,
                "matched_reference_evidence": matched_evidence,
            }
        )

    scorable = [item for item in scored if item["scorable"]]
    verdict_scorable = [item for item in scorable if item["verdict_scorable"]]
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "finding_count": len(findings),
        "scorable_findings": len(scorable),
        "reported_eps_correct": sum(
            bool(item.get("reported_eps_correct")) for item in scorable
        ),
        "consensus_eps_correct": sum(
            bool(item.get("consensus_eps_correct")) for item in scorable
        ),
        "eps_pairs_correct": sum(
            bool(item.get("eps_pair_correct")) for item in scorable
        ),
        "verdict_scorable_findings": len(verdict_scorable),
        "correct_verdicts": sum(
            bool(item.get("verdict_correct")) for item in verdict_scorable
        ),
        "unscorable_findings": len(scored) - len(scorable),
        "extraction_accuracy": (
            sum(bool(item.get("eps_pair_correct")) for item in scored) / len(scored)
            if scored
            else None
        ),
        "scorable_extraction_accuracy": (
            sum(bool(item.get("eps_pair_correct")) for item in scorable) / len(scorable)
            if scorable
            else None
        ),
        "verdict_accuracy": (
            sum(bool(item.get("verdict_correct")) for item in scored) / len(scored)
            if scored
            else None
        ),
        "findings": scored,
    }


def _canonical_url(url: str) -> str:
    """Normalize only URL casing and a trailing path slash for citation checks."""
    parsed = urlsplit(url.strip())
    if not parsed.scheme or not parsed.netloc:
        return ""
    return urlunsplit(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/"),
            parsed.query,
            "",
        )
    )


def _matches_eps(value: Any, expected: object, tolerance: float) -> bool:
    return _valid_eps(value) and abs(float(value) - float(expected)) <= tolerance


def _valid_eps(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


@dataclass
class RunResult:
    """Outcome of one screencast version's run.

    Attributes:
        name: Stable identifier (``react_baseline``,
            ``langgraph_routed``, ``langgoap_planned``, ``disrupted``).
        status: ``ok`` on completion; ``error`` when an exception
            escaped; ``budget_exceeded`` when a hard cost cap fired;
            ``goal_not_reached`` when the GOAP loop ran out of replans.
        cost_summary: ``CostMeter.snapshot()`` result — USD, tokens,
            call counts.
        summary_text: The cohort summary the agent produced
            (empty when ``status != 'ok'``).
        elapsed_s: Wall-clock seconds.
        error: Exception summary when ``status == 'error'``.
        replans: How many times GOAP replanned during the run
            (``0`` for non-GOAP versions).
        path_taken: Action names executed in order
            (empty for ``react_baseline``).
        stage_elapsed_s: Wall-clock time per instrumented stage.
    """

    name: str
    status: str
    cost_summary: dict[str, Any]
    summary_text: str
    elapsed_s: float
    error: str | None = None
    replans: int = 0
    path_taken: list[str] | None = None
    quality_metrics: dict[str, Any] | None = None
    stage_elapsed_s: dict[str, float] = field(default_factory=dict)
