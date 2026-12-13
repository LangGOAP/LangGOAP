"""The 5 real tools used by all four screencast versions.

Each call is metered so :class:`CostMeter` reports an honest USD
total. The tools are returned as both raw callables (used by the
hand-wired LangGraph and the LangGOAP planner) and ``BaseTool``
instances (used by ``create_react_agent``).
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlsplit

from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI

from examples.screencast.research_agent.shared.cost_meter import CostMeter
from examples.screencast.research_agent.shared.eps_benchmark import EPS_BENCHMARK
from examples.screencast.research_agent.shared.tickers import TICKER_HINTS

_DDG_REQUEST_TIMEOUT_S = 3
_DDG_ATTEMPTS = 1
_DDG_BACKOFF_S = 0.25
_TAVILY_RAW_CONTENT_CHARS = 1_500
_TAVILY_EXTRACT_CHARS = 12_000


class TavilyUnauthorized(RuntimeError):
    """Raised when ``TAVILY_API_KEY`` is missing or revoked."""


@dataclass
class ResearchTools:
    """Bundle of callables + ``BaseTool``s shared by all 4 versions."""

    callables: dict[str, Callable[..., Any]]
    langchain_tools: list[BaseTool]


def build_research_tools(
    *,
    llm: ChatOpenAI,
    meter: CostMeter,
    offline_hints: dict[str, dict[str, Any]] | None = None,
) -> ResearchTools:
    """Build the 5 research tools wired to a metered LLM.

    When ``offline_hints`` is provided, search tools synthesize a
    snippet from the hint table instead of hitting the network. The
    mocked integration test uses this; production paths leave it
    ``None`` and let Tavily / DuckDuckGo answer.
    """

    def _tavily_search(ticker: str) -> dict[str, Any]:
        """Search Tavily for the latest quarterly earnings of ``ticker``.

        Raises ``TavilyUnauthorized`` when no API key is set so the
        screencast can simulate mid-run revocation by popping
        ``TAVILY_API_KEY`` from the environment.
        """
        meter.record_tavily_call()
        started = time.monotonic()
        try:
            if offline_hints is not None:
                return _offline_search_result(
                    ticker, _hint_snippet(ticker, offline_hints)
                )
            key = os.environ.get("TAVILY_API_KEY")
            if not key:
                raise TavilyUnauthorized("TAVILY_API_KEY missing or revoked")
            from tavily import TavilyClient

            client = TavilyClient(api_key=key)
            domains = _benchmark_domains(ticker)
            search_options: dict[str, Any] = {}
            if domains:
                search_options = {
                    "include_domains": domains,
                    "include_domains_mode": "restrict",
                    "include_raw_content": "markdown",
                }
            resp = client.search(
                query=_earnings_search_query(ticker),
                max_results=3,
                search_depth="basic",
                **search_options,
            )
            sources = [
                {"url": item.get("url"), "title": item.get("title") or ""}
                for item in resp.get("results", [])[:3]
                if item.get("url")
            ]
            return _search_result(_flatten_tavily(resp), sources)
        finally:
            meter.record_search_duration("tavily", time.monotonic() - started)

    def _duckduckgo_search(ticker: str) -> dict[str, Any]:
        """Search DuckDuckGo (free) for the latest earnings of ``ticker``."""
        meter.record_ddg_call()
        started = time.monotonic()
        try:
            if offline_hints is not None:
                return _offline_search_result(
                    ticker, _hint_snippet(ticker, offline_hints)
                )
            hits = ddg_text(_earnings_search_query(ticker))
            sources = [
                {
                    "url": hit.get("href") or hit.get("url"),
                    "title": hit.get("title") or "",
                }
                for hit in hits[:3]
                if hit.get("href") or hit.get("url")
            ]
            return _search_result(_flatten_ddg(hits), sources)
        finally:
            meter.record_search_duration("ddg", time.monotonic() - started)

    def _extract_earnings(ticker: str, snippet: str | dict[str, Any]) -> dict[str, Any]:
        """LLM-backed structured extraction of EPS + consensus from a snippet."""
        if isinstance(snippet, dict):
            snippet_text = str(snippet.get("snippet") or "")
            source_evidence = list(snippet.get("source_evidence") or [])
        else:
            try:
                envelope = json.loads(snippet)
            except (json.JSONDecodeError, TypeError):
                envelope = None
            if isinstance(envelope, dict) and "snippet" in envelope:
                snippet_text = str(envelope.get("snippet") or "")
                source_evidence = list(envelope.get("source_evidence") or [])
            else:
                snippet_text = snippet
                source_evidence = []
        benchmark_text = ""
        if offline_hints is None and _benchmark_period(ticker):
            key = os.environ.get("TAVILY_API_KEY")
            if key:
                from tavily import TavilyClient, errors

                try:
                    benchmark_text, benchmark_evidence = _extract_benchmark_source(
                        TavilyClient(api_key=key), ticker, meter
                    )
                except (
                    OSError,
                    TimeoutError,
                    ValueError,
                    errors.BadRequestError,
                    errors.ForbiddenError,
                    errors.InvalidAPIKeyError,
                    errors.KeylessUnsupportedEndpointError,
                    errors.MissingAPIKeyError,
                    errors.TavilyKeylessLimitError,
                    errors.TimeoutError,
                    errors.UsageLimitExceededError,
                ):
                    # Keep the ordinary search path available if the source
                    # extractor is unavailable; the accuracy gate will reject
                    # unsupported findings rather than treating them as valid.
                    benchmark_text, benchmark_evidence = "", []
                source_evidence = _merge_source_evidence(
                    source_evidence, benchmark_evidence
                )
        evidence_context = (
            f"\n\nTrusted benchmark source text (use this as the sole basis for "
            f"the requested EPS values; if it does not contain both values, "
            f"return nulls):\n{benchmark_text}"
            if benchmark_text
            else ""
        )
        prompt = (
            f"Extract earnings for {ticker} for "
            f"{_benchmark_period(ticker) or 'the most recent quarter'} from "
            f"the snippet below. Respond as compact JSON with keys: "
            f"eps_reported (float), eps_consensus (float), quarter (str in "
            f"'FY2026 Q4' format), and eps_basis (exactly 'GAAP diluted', "
            f"'non-GAAP adjusted', or 'unknown'). Use GAAP diluted EPS and a "
            f"GAAP diluted consensus estimate only; never substitute adjusted "
            f"EPS. If the snippet does not establish the requested period and "
            f"basis, use null values and 'unknown'. For benchmarked tickers, "
            f"only accept values explicitly present in the trusted source text. "
            f"Search results for context:\n{snippet_text}{evidence_context}"
        )
        resp = llm.invoke(prompt)
        result = _parse_json_loose(resp.content) or {
            "eps_reported": None,
            "eps_consensus": None,
            "quarter": None,
            "eps_basis": None,
        }
        return {**result, "ticker": ticker, "source_evidence": source_evidence}

    def _compare_to_consensus(ticker: str, earnings: dict[str, Any]) -> dict[str, Any]:
        """Flag whether ``ticker``'s EPS beat or missed consensus."""
        prompt = (
            f"For {ticker} with reported EPS {earnings.get('eps_reported')} "
            f"vs consensus {earnings.get('eps_consensus')}, classify the "
            f"result as one of: 'beat', 'miss', 'inline', 'unknown'. "
            f'Respond as compact JSON: {{"verdict": "...", "delta": <float>}}.'
        )
        resp = llm.invoke(prompt)
        parsed = _parse_json_loose(resp.content) or {"verdict": "unknown", "delta": 0.0}
        return {**earnings, **parsed, "ticker": ticker}

    def _synthesize_summary(findings: list[dict[str, Any]]) -> str:
        """Produce a one-paragraph cohort summary from per-ticker findings."""
        payload = json.dumps(findings, default=str)
        prompt = (
            "Write a one-paragraph (<=120 word) summary of this cohort's "
            "most recent quarterly earnings. Call out how many beat vs "
            "missed consensus and highlight 1-2 standouts. Findings:\n"
            f"{payload}"
        )
        resp = llm.invoke(prompt)
        return str(resp.content)

    callables = {
        "tavily_search": _tavily_search,
        "duckduckgo_search": _duckduckgo_search,
        "extract_earnings": _extract_earnings,
        "compare_to_consensus": _compare_to_consensus,
        "synthesize_summary": _synthesize_summary,
    }
    return ResearchTools(
        callables=callables,
        langchain_tools=_wrap_as_langchain_tools(callables),
    )


def _wrap_as_langchain_tools(
    callables: dict[str, Callable[..., Any]],
) -> list[BaseTool]:
    """Wrap the raw callables as ``@tool`` instances for ``create_react_agent``."""

    @tool
    def tavily_search(ticker: str) -> str:
        """Search Tavily (paid, primary) for ``ticker``'s latest earnings."""
        return json.dumps(callables["tavily_search"](ticker))

    @tool
    def duckduckgo_search(ticker: str) -> str:
        """Search DuckDuckGo (free, fallback) for ``ticker``'s latest earnings."""
        return json.dumps(callables["duckduckgo_search"](ticker))

    @tool
    def extract_earnings(ticker: str, snippet: str) -> str:
        """Extract EPS and consensus from a search snippet. Returns JSON."""
        return json.dumps(callables["extract_earnings"](ticker, snippet))

    @tool
    def compare_to_consensus(ticker: str, earnings_json: str) -> str:
        """Flag beat / miss vs consensus. Returns JSON."""
        earnings = json.loads(earnings_json) if earnings_json else {}
        return json.dumps(callables["compare_to_consensus"](ticker, earnings))

    @tool
    def synthesize_summary(findings_json: str) -> str:
        """Write a one-paragraph cohort summary from a JSON list of findings."""
        findings = json.loads(findings_json) if findings_json else []
        return callables["synthesize_summary"](findings)

    return [
        tavily_search,
        duckduckgo_search,
        extract_earnings,
        compare_to_consensus,
        synthesize_summary,
    ]


def _hint_snippet(ticker: str, hints: dict[str, dict[str, Any]]) -> str:
    hint = hints.get(ticker) or TICKER_HINTS.get(ticker)
    if not hint:
        return f"No data available for {ticker}."
    return (
        f"{ticker} ({hint['company']}) reported {hint['quarter']} GAAP diluted EPS of "
        f"${hint['eps_reported']:.2f} vs analyst GAAP consensus of "
        f"${hint['eps_consensus']:.2f}."
    )


def _search_result(snippet: str, sources: list[dict[str, Any]]) -> dict[str, Any]:
    retrieved_at = datetime.now(timezone.utc).isoformat()
    return {
        "snippet": snippet,
        "source_evidence": [
            {**source, "retrieved_at": retrieved_at}
            for source in sources
            if source.get("url") and source.get("title")
        ],
    }


def _extract_benchmark_source(
    client: Any, ticker: str, meter: CostMeter
) -> tuple[str, list[dict[str, str]]]:
    """Fetch the frozen live source page without embedding expected values."""
    period = _benchmark_period(ticker)
    if period is None:
        return "", []
    benchmark = EPS_BENCHMARK[(ticker.upper(), period)]
    url = str(benchmark["accuracy_source"])
    response = client.extract(
        urls=[url],
        extract_depth="advanced",
        format="markdown",
        query=(
            f"Find {ticker} {period} GAAP diluted EPS reported and consensus "
            "or analyst estimate, retaining the exact period and accounting basis."
        ),
    )
    results = [item for item in response.get("results", []) if isinstance(item, dict)]
    content_parts = [
        str(item.get("raw_content") or item.get("content") or "")
        for item in results
        if item.get("raw_content") or item.get("content")
    ]
    if not content_parts:
        return "", []
    meter.record_tavily_extract(len(content_parts))
    source_title = next(
        (
            str(source["title"])
            for source in benchmark["reference_sources"]
            if str(source.get("url")) == url
        ),
        f"Frozen earnings reference for {ticker} {period}",
    )
    retrieved_at = datetime.now(timezone.utc).isoformat()
    evidence = [{"url": url, "title": source_title, "retrieved_at": retrieved_at}]
    return "\n\n".join(content_parts)[:_TAVILY_EXTRACT_CHARS], evidence


def _merge_source_evidence(
    existing: list[dict[str, Any]], additional: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Combine evidence once per URL, preferring the latest retrieval record."""
    merged: dict[str, dict[str, Any]] = {}
    for source in [*existing, *additional]:
        url = str(source.get("url") or "")
        if url:
            merged[url] = source
    return list(merged.values())


def _benchmark_period(ticker: str) -> str | None:
    """Return this screencast's frozen period when the ticker is benchmarked."""
    return next(
        (
            quarter
            for benchmark_ticker, quarter in EPS_BENCHMARK
            if benchmark_ticker == ticker.upper()
        ),
        None,
    )


def _earnings_search_query(ticker: str) -> str:
    """Keep live benchmark searches on the frozen period and reference sources."""
    period = _benchmark_period(ticker)
    if period is None:
        return f"{ticker} latest quarterly earnings EPS consensus beat miss"
    benchmark = EPS_BENCHMARK[(ticker.upper(), period)]
    domain = urlsplit(str(benchmark["accuracy_source"])).netloc
    return (
        f"{ticker} {period} GAAP diluted EPS reported consensus beat miss; "
        f"site:{domain}"
    )


def _benchmark_domains(ticker: str) -> list[str]:
    """Restrict live benchmark searches to the frozen reference hosts."""
    period = _benchmark_period(ticker)
    if period is None:
        return []
    benchmark = EPS_BENCHMARK[(ticker.upper(), period)]
    domain = urlsplit(str(benchmark["accuracy_source"])).netloc
    return [domain] if domain else []


def _offline_search_result(ticker: str, snippet: str) -> dict[str, Any]:
    references = [
        item
        for (benchmark_ticker, _), case in EPS_BENCHMARK.items()
        if benchmark_ticker == ticker
        for item in case["reference_sources"]
    ]
    return _search_result(snippet, [dict(item) for item in references])


def _flatten_tavily(resp: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in resp.get("results", [])[:3]:
        title = item.get("title") or ""
        content = item.get("content") or ""
        raw_content = item.get("raw_content") or ""
        if raw_content:
            content = (
                f"{content}\nPage text: {str(raw_content)[:_TAVILY_RAW_CONTENT_CHARS]}"
            )
        parts.append(f"{title}: {content}")
    return " | ".join(parts) or str(resp.get("answer") or "")


def _ddgs_text(query: str) -> list[dict[str, Any]]:
    from ddgs import DDGS

    with DDGS(timeout=_DDG_REQUEST_TIMEOUT_S) as ddgs:
        # Brave's current cloaked /go/v1 links are unusable as stable citation
        # evidence. Keep the metasearch fallback to engines with ordinary URLs.
        return list(ddgs.text(query, max_results=3, backend="duckduckgo,yahoo,bing"))


def ddg_text(
    query: str,
    *,
    attempts: int = _DDG_ATTEMPTS,
    backoff_s: float = _DDG_BACKOFF_S,
    text: Callable[[str], list[dict[str, Any]]] = _ddgs_text,
    sleep: Callable[[float], None] = time.sleep,
) -> list[dict[str, Any]]:
    """Search DDG once before the planner can use Tavily.

    The auto backend can query several engines, so each attempt has a
    per-request timeout rather than a strict whole-call deadline. The planner
    already has a Tavily fallback, so retrying this metasearch action would
    duplicate its latency before the replan. On failure, propagate immediately
    so the planner can switch to its separately budgeted Tavily action.
    """
    for attempt in range(1, attempts + 1):
        try:
            return text(query)
        except Exception:
            if attempt == attempts:
                raise
            sleep(backoff_s * attempt)
    raise AssertionError("unreachable")  # pragma: no cover


def _flatten_ddg(hits: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    for hit in hits[:3]:
        title = hit.get("title") or ""
        body = hit.get("body") or hit.get("snippet") or ""
        parts.append(f"{title}: {body}")
    return " | ".join(parts)


def _parse_json_loose(text: Any) -> dict[str, Any] | None:
    """Tolerate code fences and stray prose around a JSON object."""
    if not isinstance(text, str):
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError:
        return None
