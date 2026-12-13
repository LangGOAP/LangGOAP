"""Bounded latency behavior for live research search helpers."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import pytest

from examples.screencast.research_agent.shared.tools import _ddgs_text, ddg_text


def test_ddg_text_retries_once_with_short_backoff() -> None:
    calls = 0
    sleeps: list[float] = []
    expected = [{"title": "earnings", "body": "reported EPS"}]

    def flaky_text(_query: str) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("No results found.")
        return expected

    assert (
        ddg_text("AAPL earnings", attempts=2, text=flaky_text, sleep=sleeps.append)
        == expected
    )
    assert calls == 2
    assert sleeps == [0.25]


def test_ddg_text_propagates_after_two_bounded_attempts() -> None:
    calls = 0
    sleeps: list[float] = []

    def failing_text(_query: str) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        raise RuntimeError("No results found.")

    with pytest.raises(RuntimeError, match="No results found"):
        ddg_text("AAPL earnings", attempts=2, text=failing_text, sleep=sleeps.append)

    assert calls == 2
    assert sleeps == [0.25]


def test_ddg_text_uses_one_attempt_by_default() -> None:
    calls = 0

    def failing_text(_query: str) -> list[dict[str, Any]]:
        nonlocal calls
        calls += 1
        raise RuntimeError("No results found.")

    with pytest.raises(RuntimeError, match="No results found"):
        ddg_text("AAPL earnings", text=failing_text, sleep=lambda _: None)

    assert calls == 1


def test_ddgs_text_uses_direct_url_backends_and_a_request_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeDDGS:
        def __init__(self, *, timeout: int) -> None:
            assert timeout == 3

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def text(self, query: str, **kwargs: Any) -> list[dict[str, Any]]:
            calls.append((query, kwargs))
            return [{"title": "earnings"}]

    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS=FakeDDGS))

    assert _ddgs_text("AAPL earnings") == [{"title": "earnings"}]
    assert calls == [
        (
            "AAPL earnings",
            {"max_results": 3, "backend": "duckduckgo,yahoo,bing"},
        )
    ]
