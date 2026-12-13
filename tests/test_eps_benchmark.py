from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from examples.screencast.research_agent.shared.cost_meter import CostMeter
from examples.screencast.research_agent.shared.eps_benchmark import (
    BENCHMARK_VERSION,
    EPS_BENCHMARK,
)
from examples.screencast.research_agent.shared.result import assess_eps_accuracy
from examples.screencast.research_agent.shared.tickers import TICKER_HINTS
from examples.screencast.research_agent.shared.tools import (
    _benchmark_domains,
    _earnings_search_query,
    _flatten_tavily,
    build_research_tools,
)


def _finding(**changes: Any) -> dict[str, Any]:
    finding: dict[str, Any] = {
        "ticker": "AAPL",
        "quarter": "FY2026 Q4",
        "eps_basis": "GAAP diluted",
        "eps_reported": 2.10,
        "eps_consensus": 1.99,
        "verdict": "beat",
        "source_evidence": [
            {
                "url": EPS_BENCHMARK[("AAPL", "FY2026 Q4")]["reference_sources"][0][
                    "url"
                ],
                "title": "Retrieved source",
                "retrieved_at": "2026-12-11T12:00:00+00:00",
            }
        ],
    }
    finding.update(changes)
    return finding


def test_scores_correct_eps_and_verdict_against_versioned_reference() -> None:
    score = assess_eps_accuracy([_finding()])

    assert score["benchmark_version"] == BENCHMARK_VERSION
    assert score["scorable_findings"] == 1
    assert score["eps_pairs_correct"] == 1
    assert score["verdict_accuracy"] == 1.0
    assert score["findings"][0]["eps_reported"] == 2.10
    assert score["findings"][0]["eps_consensus"] == 1.99
    assert score["findings"][0]["eps_pair_correct"] is True
    assert (
        score["findings"][0]["evidence"][0]["url"]
        == EPS_BENCHMARK[("AAPL", "FY2026 Q4")]["reference_sources"][0]["url"]
    )


def test_reports_wrong_extracted_value_and_wrong_verdict_separately() -> None:
    wrong_value = assess_eps_accuracy([_finding(eps_reported=9.99)])
    wrong_verdict = assess_eps_accuracy([_finding(verdict="miss")])

    assert wrong_value["reported_eps_correct"] == 0
    assert wrong_value["verdict_scorable_findings"] == 0
    assert wrong_verdict["eps_pairs_correct"] == 1
    assert wrong_verdict["correct_verdicts"] == 0


def test_wrong_quarter_basis_or_missing_reference_citation_is_unscorable() -> None:
    score = assess_eps_accuracy(
        [
            _finding(quarter="FY2025 Q1"),
            _finding(eps_basis="non-GAAP adjusted"),
            _finding(source_evidence=[]),
            _finding(
                source_evidence=[
                    {
                        "url": "https://example.test/unrelated",
                        "title": "Unrelated source",
                        "retrieved_at": "2026-12-11T12:00:00Z",
                    }
                ]
            ),
            _finding(eps_reported=None),
        ]
    )

    assert score["scorable_findings"] == 0
    assert score["unscorable_findings"] == 5
    assert score["extraction_accuracy"] == 0.0
    assert all(not item["scorable"] for item in score["findings"])


def test_search_provenance_survives_extraction(monkeypatch: Any) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    class FakeLLM:
        def invoke(self, prompt: str) -> Any:
            assert "FY2026 Q4" in prompt
            return SimpleNamespace(
                content=(
                    '{"eps_reported":2.10,"eps_consensus":1.99,'
                    '"quarter":"FY2026 Q4","eps_basis":"GAAP diluted"}'
                )
            )

    tools = build_research_tools(
        llm=FakeLLM(),  # type: ignore[arg-type]
        meter=CostMeter(world_state={}),
        offline_hints=TICKER_HINTS,
    ).callables

    search_result = tools["tavily_search"]("AAPL")
    finding = tools["extract_earnings"]("AAPL", search_result)

    assert search_result["source_evidence"]
    assert finding["source_evidence"] == search_result["source_evidence"]
    assert finding["ticker"] == "AAPL"


def test_live_query_pins_the_frozen_period_and_reference_urls() -> None:
    query = _earnings_search_query("MSFT")

    assert "FY2027 Q1" in query
    assert "FY2026 Q4" not in query
    assert "site:bbn.kiwoom.com" in query
    assert "site:www.microsoft.com" not in query
    assert _benchmark_domains("MSFT") == ["bbn.kiwoom.com"]
    assert "latest quarterly" in _earnings_search_query("NVDA")
    assert _benchmark_domains("NVDA") == []
    assert all(
        benchmark["accuracy_source"]
        in [source["url"] for source in benchmark["reference_sources"]]
        for benchmark in EPS_BENCHMARK.values()
    )


def test_flatten_tavily_includes_bounded_raw_page_content() -> None:
    flattened = _flatten_tavily(
        {
            "results": [
                {
                    "title": "Apple earnings",
                    "content": "EPS was $2.10 against $1.99 consensus.",
                    "raw_content": ("page text " + "x" * 2_000 + "must be truncated"),
                }
            ]
        }
    )

    assert "EPS was $2.10 against $1.99 consensus." in flattened
    assert "Page text: page text" in flattened
    assert "must be truncated" not in flattened


def test_tavily_search_requests_raw_markdown_for_frozen_sources(
    monkeypatch: Any,
) -> None:
    import tavily

    captured: dict[str, Any] = {}

    class FakeClient:
        def __init__(self, *, api_key: str) -> None:
            assert api_key == "test-key"

        def search(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {"results": []}

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(tavily, "TavilyClient", FakeClient)
    tools = build_research_tools(
        llm=object(),  # type: ignore[arg-type]
        meter=CostMeter(world_state={}),
    ).callables

    tools["tavily_search"]("AAPL")

    assert captured["include_raw_content"] == "markdown"
    assert captured["include_domains"] == ["apnews.com"]
    assert captured["include_domains_mode"] == "restrict"


def test_live_extraction_fetches_the_frozen_source_and_preserves_its_url(
    monkeypatch: Any,
) -> None:
    import tavily

    source_url = str(EPS_BENCHMARK[("AAPL", "FY2026 Q4")]["accuracy_source"])
    captured: dict[str, Any] = {}
    prompts: list[str] = []

    class FakeClient:
        def __init__(self, *, api_key: str) -> None:
            assert api_key == "test-key"

        def extract(self, **kwargs: Any) -> dict[str, Any]:
            captured.update(kwargs)
            return {
                "results": [
                    {
                        "url": source_url,
                        "raw_content": "FY2026 Q4 diluted EPS was $2.10.",
                    }
                ]
            }

    class FakeLLM:
        def invoke(self, prompt: str) -> Any:
            prompts.append(prompt)
            return SimpleNamespace(
                content=(
                    '{"eps_reported":2.10,"eps_consensus":1.99,'
                    '"quarter":"FY2026 Q4","eps_basis":"GAAP diluted"}'
                )
            )

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(tavily, "TavilyClient", FakeClient)
    meter = CostMeter(world_state={})
    tools = build_research_tools(llm=FakeLLM(), meter=meter).callables

    finding = tools["extract_earnings"](
        "AAPL", {"snippet": "Untrusted search snippet", "source_evidence": []}
    )

    assert captured["urls"] == [source_url]
    assert captured["extract_depth"] == "advanced"
    assert "FY2026 Q4" in captured["query"]
    assert "Trusted benchmark source text" in prompts[0]
    assert "FY2026 Q4 diluted EPS was $2.10" in prompts[0]
    assert finding["source_evidence"][0]["url"] == source_url
    assert meter.snapshot()["tavily_extract_url_count"] == 1
    assert meter.snapshot()["total_cost_usd"] == 0.0032


def test_live_extraction_without_trusted_source_keeps_search_evidence(
    monkeypatch: Any,
) -> None:
    import tavily

    source_url = str(EPS_BENCHMARK[("AAPL", "FY2026 Q4")]["accuracy_source"])

    class FakeClient:
        def __init__(self, *, api_key: str) -> None:
            pass

        def extract(self, **kwargs: Any) -> dict[str, Any]:
            return {"results": [], "failed_results": [{"url": source_url}]}

    class FakeLLM:
        def invoke(self, prompt: str) -> Any:
            return SimpleNamespace(
                content=(
                    '{"eps_reported":null,"eps_consensus":null,'
                    '"quarter":"FY2026 Q4","eps_basis":"unknown"}'
                )
            )

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(tavily, "TavilyClient", FakeClient)
    tools = build_research_tools(
        llm=FakeLLM(), meter=CostMeter(world_state={})
    ).callables
    search_evidence = [
        {
            "url": source_url,
            "title": "Search hit",
            "retrieved_at": "2026-12-13T00:00:00Z",
        }
    ]

    finding = tools["extract_earnings"](
        "AAPL", {"snippet": "Search snippet", "source_evidence": search_evidence}
    )

    assert finding["source_evidence"] == search_evidence
