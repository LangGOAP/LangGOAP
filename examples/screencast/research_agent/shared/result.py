"""Common ``RunResult`` returned by all four screencast versions."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any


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
