"""Integration tests for the research-agent flagship screencast.

Two layers of coverage:

* **Mocked** (always runs in CI). Uses dependency-injected fake tool
  callables so the planner and the hand-wired graph execute end to
  end without hitting OpenAI or Tavily. Verifies the failure
  recovery behaviour that the screencast hangs its narrative on —
  Tavily blacklisted, planner replans through DuckDuckGo, goal
  achieved under the $2.00 cap.

* **Real-API** (auto-enabled when ``OPENAI_API_KEY`` and
  ``TAVILY_API_KEY`` are present — typically loaded from ``.env``
  by ``tests/conftest.py``). Runs all three agents against live
  OpenAI ``gpt-4o-mini`` + Tavily and asserts the GOAP version
  finishes under the $2.00 budget. Skipped when either key is
  missing.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import pytest

from examples.screencast.research_agent import (
    langgoap_planned,
    langgraph_routed,
)
from examples.screencast.research_agent.shared.cost_meter import CostMeter
from examples.screencast.research_agent.shared.tools import TavilyUnauthorized

SAMPLE_TICKERS = ["AAPL", "MSFT", "GOOG"]


def _fake_fns(
    *, tavily_raises: bool = False, ddg_raises: bool = False
) -> dict[str, Any]:
    """Build a fake-tools dict the run() seam accepts.

    When ``tavily_raises`` is ``True`` the Tavily callable raises
    :class:`TavilyUnauthorized` so the planner's observer blacklists
    it and replans through ``duckduckgo_search``.
    """

    def tavily(t: str) -> str:
        if tavily_raises:
            raise TavilyUnauthorized("TAVILY_API_KEY revoked (test)")
        return f"tavily snippet for {t}"

    def ddg(t: str) -> str:
        if ddg_raises:
            raise RuntimeError("DDG search timed out (test)")
        return f"ddg snippet for {t}"

    def extract(t: str, snippet: str) -> dict[str, Any]:
        return {
            "ticker": t,
            "eps_reported": 1.50,
            "eps_consensus": 1.40,
            "snippet_kind": "ddg" if snippet.startswith("ddg") else "tavily",
        }

    def compare(t: str, earnings: dict[str, Any]) -> dict[str, Any]:
        return {**earnings, "ticker": t, "verdict": "beat", "delta": 0.10}

    def synthesize(findings: list[dict[str, Any]]) -> str:
        return f"Cohort summary: {len(findings)} tickers, all beat consensus."

    return {
        "tavily_search": tavily,
        "duckduckgo_search": ddg,
        "extract_earnings": extract,
        "compare_to_consensus": compare,
        "synthesize_summary": synthesize,
    }


# ---------------------------------------------------------------------------
# Mocked path — always runs in CI
# ---------------------------------------------------------------------------


class TestLangGOAPHappyPath:
    """Version C on the happy path: tavily chosen, no replans, summary ready."""

    def test_finishes_via_tavily_under_budget(self) -> None:
        result = langgoap_planned.run(
            tickers=SAMPLE_TICKERS,
            _fns_override=_fake_fns(tavily_raises=False),
        )
        assert result.status == "goal_achieved"
        assert result.replans == 0
        assert result.path_taken is not None
        assert result.path_taken[0] == "search_all_via_tavily"
        assert "search_all_via_ddg" not in result.path_taken
        assert result.summary_text.startswith("Cohort summary:")
        assert set(result.stage_elapsed_s) == {
            "search",
            "extraction",
            "comparison",
            "synthesis",
        }
        assert all(value >= 0 for value in result.stage_elapsed_s.values())


class TestLangGOAPDisrupted:
    """Version C when Tavily fails: planner replans through DuckDuckGo."""

    def test_recovers_via_ddg_fallback(self) -> None:
        result = langgoap_planned.run(
            tickers=SAMPLE_TICKERS,
            _fns_override=_fake_fns(tavily_raises=True),
        )
        assert result.status == "goal_achieved"
        assert result.replans >= 1
        assert result.path_taken is not None
        assert "search_all_via_ddg" in result.path_taken
        assert result.path_taken[-1] == "synthesize_summary"
        assert result.summary_text.startswith("Cohort summary:")

    def test_recovers_via_tavily_when_bounded_ddg_retries_are_exhausted(self) -> None:
        result = langgoap_planned.run(
            tickers=SAMPLE_TICKERS,
            preferred_search="ddg",
            _fns_override=_fake_fns(ddg_raises=True),
        )
        assert result.status == "goal_achieved"
        assert result.replans >= 1
        assert result.path_taken is not None
        assert "search_all_via_tavily" in result.path_taken
        assert result.path_taken[-1] == "synthesize_summary"


class TestBoundedExtraction:
    def test_parallel_extraction_is_bounded_and_keeps_ticker_order(self) -> None:
        tickers = ["A", "B", "C", "D"]
        lock = threading.Lock()
        active = 0
        maximum = 0
        compared: list[str] = []

        def extract(ticker: str, snippet: str) -> dict[str, str]:
            nonlocal active, maximum
            with lock:
                active += 1
                maximum = max(maximum, active)
            # Complete in a different order from the input.
            time.sleep((ord("D") - ord(ticker)) * 0.005)
            with lock:
                active -= 1
            return {"ticker": ticker, "snippet": snippet}

        fns = _fake_fns()
        fns["extract_earnings"] = extract
        fns["compare_to_consensus"] = lambda ticker, result: (
            compared.append(ticker) or {**result, "verdict": "inline"}
        )
        result = langgoap_planned.run(
            tickers=tickers,
            extraction_workers=2,
            _fns_override=fns,
        )

        assert result.status == "goal_achieved"
        assert 1 < maximum <= 2
        assert compared == tickers
        assert result.stage_elapsed_s["extraction"] >= 0

    def test_extraction_worker_count_must_be_a_positive_integer(self) -> None:
        for workers in (0, -1, True, 1.5):
            with pytest.raises(ValueError, match="positive integer"):
                langgoap_planned.build_actions(
                    [], _fake_fns(), extraction_workers=workers
                )  # type: ignore[arg-type]

    def test_cost_meter_keeps_concurrent_llm_events(self) -> None:
        meter = CostMeter(world_state={})
        message = SimpleNamespace(
            usage_metadata={"input_tokens": 1000, "output_tokens": 500},
            response_metadata={"model_name": "gpt-4o-mini"},
        )
        response = SimpleNamespace(
            generations=[[SimpleNamespace(message=message)]], llm_output=None
        )
        calls = 24
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(
                pool.map(
                    lambda _: meter.llm_callback.on_llm_end(response), range(calls)
                )
            )

        snapshot = meter.snapshot()
        assert snapshot["llm_call_count"] == calls
        assert snapshot["total_tokens"] == 1500 * calls
        assert snapshot["total_cost_usd"] == pytest.approx(0.00045 * calls)
        llm_events = [delta for _, kind, delta in meter.events if kind == "llm"]
        assert len(llm_events) == calls
        assert sum(llm_events) == pytest.approx(snapshot["total_cost_usd"])


class TestHandWiredRouted:
    """Version B — hand-wired LangGraph baseline."""

    def test_happy_path_succeeds(self) -> None:
        result = langgraph_routed.run(
            tickers=SAMPLE_TICKERS,
            _fns_override=_fake_fns(tavily_raises=False),
        )
        assert result.status == "ok"
        assert result.summary_text.startswith("Cohort summary:")
        assert set(result.stage_elapsed_s) == {
            "search",
            "extraction",
            "comparison",
            "synthesis",
        }
        assert all(value >= 0 for value in result.stage_elapsed_s.values())

    def test_tavily_failure_breaks_the_graph(self) -> None:
        """Demonstrates the brittleness the screencast calls out."""
        result = langgraph_routed.run(
            tickers=SAMPLE_TICKERS,
            _fns_override=_fake_fns(tavily_raises=True),
        )
        assert result.status == "error"
        assert result.error is not None
        assert "TavilyUnauthorized" in result.error


# ---------------------------------------------------------------------------
# Live-API path — marked ``api``; runs when OPENAI_API_KEY and TAVILY_API_KEY are set
# ---------------------------------------------------------------------------


class TestDuckDuckGoRetries:
    """DuckDuckGo retries once, then lets the planner use its fallback."""

    @staticmethod
    def _flaky(failures: int) -> Any:
        calls: list[str] = []

        def text(query: str) -> list[dict[str, str]]:
            calls.append(query)
            if len(calls) <= failures:
                raise RuntimeError("No results found.")
            return [{"title": "AAPL", "body": "beat"}]

        return text, calls

    def test_retries_an_empty_answer(self) -> None:
        from examples.screencast.research_agent.shared.tools import ddg_text

        text, calls = self._flaky(failures=1)
        hits = ddg_text("q", attempts=2, text=text, sleep=lambda s: None)
        assert hits == [{"title": "AAPL", "body": "beat"}]
        assert len(calls) == 2

    def test_gives_up_after_the_last_attempt(self) -> None:
        from examples.screencast.research_agent.shared.tools import ddg_text

        text, calls = self._flaky(failures=10)
        with pytest.raises(RuntimeError, match="No results found"):
            ddg_text("q", text=text, sleep=lambda s: None)
        assert len(calls) == 1

    def test_backs_off_between_attempts(self) -> None:
        from examples.screencast.research_agent.shared.tools import ddg_text

        slept: list[float] = []
        text, _ = self._flaky(failures=2)
        with pytest.raises(RuntimeError, match="No results found"):
            ddg_text("q", attempts=2, text=text, sleep=slept.append)
        assert slept == [0.25]


_LIVE_REQUIRED_KEYS = ("OPENAI_API_KEY", "TAVILY_API_KEY")


@pytest.mark.api
@pytest.mark.skipif(
    not all(os.environ.get(k) for k in _LIVE_REQUIRED_KEYS),
    reason="Live demo requires OPENAI_API_KEY + TAVILY_API_KEY in the environment",
)
class TestLiveAPI:
    """Real OpenAI + Tavily run. Costs a few cents per execution."""

    def test_langgoap_under_budget(self) -> None:
        result = langgoap_planned.run(tickers=SAMPLE_TICKERS, cost_cap_usd=2.00)
        assert result.status == "goal_achieved"
        assert result.cost_summary["total_cost_usd"] < 2.00
        assert result.summary_text

    def test_langgoap_recovers_through_live_duckduckgo(self) -> None:
        """The screencast's disruption, live: Tavily revoked, DuckDuckGo real."""
        from examples.screencast.research_agent.disrupted import tavily_revoked

        with tavily_revoked():
            result = langgoap_planned.run(tickers=SAMPLE_TICKERS, cost_cap_usd=2.00)
        assert result.status == "goal_achieved"
        assert "search_all_via_ddg" in result.path_taken
        assert result.cost_summary["ddg_call_count"] == len(SAMPLE_TICKERS)
        assert result.summary_text
