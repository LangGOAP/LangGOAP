from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from examples.screencast.research_agent import optimize_live
from examples.screencast.research_agent.optimize_live import (
    EXTRACTION_WORKERS,
    GOAL,
    START,
    _accuracy_diagnostics,
    _catalog,
    _extract_batch,
    _extraction_action_name,
    _provider_policy,
    _space,
    _twin,
)
from langgoap.simulation import Scenario, simulate


def test_policy_and_twin_use_the_selected_worker_count() -> None:
    calibration = {
        "tavily_ms": 1.0,
        "tavily_cost": 0.024,
        "ddg_ms": 1.0,
        "ddg_failures": 1.0,
        "compare_cost": 0.0,
        "compare_ms": 1.0,
        "compare_deterministic_ms": 1.0,
        "synthesize_cost": 0.0005,
        "synthesize_ms": 1_000.0,
    }
    calibration.update(
        {
            f"extract_{workers}_{metric}": value
            for workers, latency, cost in (
                (1, 100.0, 0.03),
                (2, 40.0, 0.03),
                (4, 25.0, 0.03),
            )
            for metric, value in (("ms", latency), ("cost", cost))
        }
    )
    policy = _provider_policy("ddg", "deterministic", "workers_2", 2)
    prepared = policy.prepare(_catalog()) if policy.prepare else []
    selected = [
        a for a in prepared if a.name.startswith("extract_all_earnings_workers_")
    ]

    assert {a.name: a.cost for a in selected} == {
        _extraction_action_name(1): 3.0,
        _extraction_action_name(2): 1.0,
        _extraction_action_name(4): 3.0,
    }

    report = simulate(
        _catalog(),
        GOAL,
        start=START,
        twin=_twin(calibration),
        scenarios=[Scenario("normal")],
        policies=[policy],
        runs=1,
        seeds=1,
    )
    (record,) = report.records
    assert _extraction_action_name(2) in record.executed
    assert record.latency_ms == pytest.approx(1042.0)


def test_optimizer_search_space_includes_extraction_workers() -> None:
    suggested: list[str] = []

    class Trial:
        def suggest_categorical(self, name: str, choices: list[Any]) -> Any:
            suggested.append(name)
            return 2 if name == "extraction_workers" else choices[0]

    policy = _space(Trial())
    prepared = policy.prepare(_catalog()) if policy.prepare else []
    chosen = [
        action
        for action in prepared
        if action.name.startswith("extract_all_earnings_workers_")
        and action.cost == 1.0
    ]

    assert "extraction_workers" in suggested
    assert [action.name for action in chosen] == [_extraction_action_name(2)]


def test_extraction_batch_is_bounded_and_keeps_ticker_order() -> None:
    tickers = ["A", "B", "C", "D"]
    lock = threading.Lock()
    rendezvous = threading.Barrier(2)
    active = 0
    maximum = 0

    def extract(ticker: str, snippet: str) -> dict[str, str]:
        nonlocal active, maximum
        with lock:
            active += 1
            maximum = max(maximum, active)
        try:
            rendezvous.wait(timeout=2)
            return {"ticker": ticker, "snippet": snippet}
        finally:
            with lock:
                active -= 1

    result = _extract_batch(
        tickers,
        {ticker: f"snippet-{ticker}" for ticker in tickers},
        extract,
        workers=2,
    )

    assert maximum == 2
    assert list(result) == tickers
    assert [finding["ticker"] for finding in result.values()] == tickers


def test_extraction_batch_rejects_invalid_workers_and_accepts_empty_cohorts() -> None:
    for workers in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match="positive integer"):
            _extract_batch([], {}, lambda *_: {}, workers)  # type: ignore[arg-type]

    assert _extract_batch([], {}, lambda *_: {}, 2) == {}
    assert EXTRACTION_WORKERS == (1, 2, 4)


def test_accuracy_diagnostics_report_scoreability_values_and_cited_hosts(
    tmp_path: Any,
) -> None:
    pairs_path = tmp_path / "pairs.jsonl"
    pair = {
        "baseline": {
            "citation_checks": [
                {
                    "ticker": "AAPL",
                    "quarter": "FY2026 Q4",
                    "eps_basis": "GAAP diluted",
                    "eps_reported": 2.1,
                    "eps_consensus": None,
                    "scorable": False,
                    "matching_reference_urls": [],
                    "cited_urls": ["https://apnews.com/article/example"],
                    "reference_urls": ["https://apnews.com/article/reference"],
                }
            ]
        },
        "candidate": {
            "citation_checks": [
                {
                    "ticker": "AAPL",
                    "quarter": "FY2026 Q4",
                    "eps_basis": "GAAP diluted",
                    "eps_reported": 2.1,
                    "eps_consensus": 1.99,
                    "scorable": True,
                    "matching_reference_urls": ["https://apnews.com/article/example"],
                    "cited_urls": ["https://apnews.com/article/example"],
                }
            ]
        },
    }
    pairs_path.write_text(json.dumps(pair) + "\n", encoding="utf-8")

    lines = _accuracy_diagnostics(pairs_path)

    assert "baseline AAPL: 0/1 scorable; 0/1 with a reference URL" in lines[0]
    assert "'consensus': None" in lines[0]
    assert "cited hosts=['apnews.com']" in lines[0]
    assert "cited URLs=['https://apnews.com/article/example']" in lines[0]
    assert "reference URLs=['https://apnews.com/article/reference']" in lines[0]
    assert "candidate AAPL: 1/1 scorable; 1/1 with a reference URL" in lines[1]


def test_calibration_falls_back_to_tavily_when_ddg_has_no_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tickers = ["AAPL", "MSFT", "GOOG"]
    tavily_snippets = {ticker: {"snippet": f"tavily-{ticker}"} for ticker in tickers}

    class Meter:
        tavily_calls = 0

        def __init__(self, *, world_state: dict[str, Any]) -> None:
            pass

        def snapshot(self) -> dict[str, float]:
            return {"total_cost_usd": self.tavily_calls * 0.008}

    def tavily(ticker: str) -> dict[str, str]:
        Meter.tavily_calls += 1
        return tavily_snippets[ticker]

    def ddg(ticker: str) -> dict[str, str]:
        if ticker == "MSFT":
            raise RuntimeError("No results found.")
        return {"snippet": f"ddg-{ticker}"}

    tools = {
        "tavily_search": tavily,
        "duckduckgo_search": ddg,
        "extract_earnings": lambda ticker, snippet: {"ticker": ticker},
        "compare_to_consensus": lambda ticker, earnings: earnings,
        "synthesize_summary": lambda findings: "summary",
    }
    monkeypatch.setattr(optimize_live, "CostMeter", Meter)
    monkeypatch.setattr(optimize_live, "ChatOpenAI", lambda **_: object())
    monkeypatch.setattr(
        optimize_live,
        "build_research_tools",
        lambda **_: SimpleNamespace(callables=tools),
    )

    calibration, _ = optimize_live._calibrate_search_latency(tickers)

    assert calibration["ddg_failures"] == 1
    assert calibration["ddg_ms"] >= calibration["tavily_ms"]
    assert calibration["ddg_cost"] == calibration["tavily_cost"] == 0.024


def test_find_candidate_persists_snapshot_and_calibrated_failure_scenario(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    def fake_optimize(*args: Any, **kwargs: Any) -> object:
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(optimize_live, "optimize", fake_optimize)
    snapshot = "live-calibration-test"
    storage = "sqlite:////tmp/study.sqlite3"
    study = "study-123"

    optimize_live.find_candidate(
        _twin(
            {
                "tavily_ms": 10,
                "tavily_cost": 0.02,
                "ddg_ms": 20,
                "ddg_cost": 0,
                "compare_ms": 30,
                "compare_cost": 0.01,
                "compare_deterministic_ms": 1,
                "synthesize_ms": 100,
                "synthesize_cost": 0.001,
                "extract_1_ms": 40,
                "extract_2_ms": 20,
                "extract_4_ms": 10,
                "extract_1_cost": 0.001,
                "extract_2_cost": 0.001,
                "extract_4_cost": 0.001,
            }
        ),
        ddg_failure_rate=1 / 3,
        storage=storage,
        snapshot_version=snapshot,
        study_name=study,
    )

    assert captured["storage"] == storage
    assert captured["snapshot_version"] == snapshot
    assert captured["study_name"] == study
    assert [scenario.name for scenario in captured["scenarios"]] == [
        "normal",
        "tavily_outage",
        "ddg_calibrated_failure_rate",
    ]
    (ddg_failure,) = captured["scenarios"][-1].deltas
    assert ddg_failure.target == frozenset({"search_all_via_ddg"})
    assert ddg_failure.rate == pytest.approx(1 / 3)
