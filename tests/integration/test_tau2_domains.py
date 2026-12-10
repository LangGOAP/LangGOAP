"""Distil τ²-bench airline and telecom conversations (#285).

Retail alone could hide domain-specific assumptions, so these fixtures add
two more tool sets from the same Exgentic agent-llm-traces dataset
(CDLA-Permissive-2.0; see ``tutorial_examples/data/README.md``). Each holds
five conversations, by Claude Opus 4.5 and Gemini 3 Pro on the Claude Code
harness. The expectations below were read off the raw spans, not off this
reader. Each domain's policy implies the dependencies asserted here: an
airline agent changes only a reservation it looked up, and a telecom agent
acts only on the customer's own lines and bills.
"""

from __future__ import annotations

import gzip
import json
from typing import Any

import pytest
from tutorial_examples.retail_support import DATA

from langgoap.distill import (
    RESPOND,
    ActionCandidate,
    Trace,
    distill_tool_actions,
    tool_steps,
    tools_from_genai,
    traces_from_genai,
)

#: τ²'s tools reach Claude Code through an MCP server named "environment".
MCP = "mcp__environment__"
#: The tool the agent talks to the customer through.
MESSAGE = MCP + "message"


def _dataset(domain: str) -> list[dict[str, Any]]:
    path = DATA / f"exgentic_tau2_{domain}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return list(json.load(f)["traces"])


def _spans(dataset: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [span for row in dataset for span in row["spans"]]


@pytest.fixture(scope="module", params=["airline", "telecom"])
def domain(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _traces(domain: str) -> dict[str, Trace]:
    return {t.run_id[-8:]: t for t in traces_from_genai(_spans(_dataset(domain)))}


def _env_tools(trace: Trace) -> list[str]:
    """The environment calls, without the customer channel."""
    return [
        s.tool.removeprefix(MCP)
        for s in tool_steps(trace, user_tools=(MESSAGE,))
        if s.tool.startswith(MCP)
    ]


def _candidates(domain: str) -> dict[str, ActionCandidate]:
    spans = _spans(_dataset(domain))
    found = distill_tool_actions(
        traces_from_genai(spans),
        user_tools=(MESSAGE,),
        tools=tools_from_genai(spans),
    )
    return {c.name.removeprefix(MCP): c for c in found}


def _sources(candidate: ActionCandidate, argument: str) -> dict[str, bool]:
    """Source tool -> whether it always supplied ``argument``."""
    assert candidate.tool is not None
    return {
        d.source.removeprefix(MCP): d.always
        for d in candidate.tool.dependencies
        if d.argument == argument
    }


class TestBothDomains:
    def test_one_trace_per_conversation(self, domain: str) -> None:
        dataset = _dataset(domain)
        assert sorted(_traces(domain)) == sorted(r["session_id"][-8:] for r in dataset)
        assert {m for r in dataset for m in r["models"]} == {
            "aws/claude-opus-4-5",
            "gcp/gemini-3-pro-preview",
        }

    def test_the_harness_closing_is_a_transient_failure(self, domain: str) -> None:
        """Claude Code's MCP connection closes on the agent's last message:
        a failure of the harness, not of the policy."""
        closings = [
            s
            for t in _traces(domain).values()
            for s in tool_steps(t, user_tools=(MESSAGE,))
            if s.error == "MCP error -32000: Connection closed"
        ]
        assert closings
        assert {(s.tool, s.error_kind) for s in closings} == {(RESPOND, "transient")}

    def test_the_tool_definitions_come_from_the_first_span(self, domain: str) -> None:
        tools = tools_from_genai(_spans(_dataset(domain)))
        names = {t["name"] for t in tools}
        assert MESSAGE in names
        assert all(t.get("description") for t in tools if t["name"].startswith(MCP))


class TestAirline:
    def test_the_calls_of_a_three_part_change(self) -> None:
        trace = _traces("airline")["0179d8ec"]
        assert _env_tools(trace) == [
            "get_user_details",
            "get_reservation_details",
            "get_reservation_details",
            "get_reservation_details",
            "get_reservation_details",
            "search_direct_flight",
            "search_direct_flight",
            "update_reservation_passengers",
            "update_reservation_flights",
            "update_reservation_baggages",
        ]
        updates = [
            s
            for s in tool_steps(trace, user_tools=(MESSAGE,))
            if s.tool.startswith(MCP + "update_reservation_")
        ]
        assert {s.args["reservation_id"] for s in updates} == {"FQ8APE"}
        assert all(s.error is None for s in updates)

    def test_an_insufficient_balance_is_a_refusal(self) -> None:
        trace = _traces("airline")["a0a2ae57"]
        first, second = [
            s
            for s in tool_steps(trace, user_tools=(MESSAGE,))
            if s.tool == MCP + "book_reservation"
        ]
        assert first.error == "Not enough balance in payment method gift_card_6136092"
        assert first.error_kind == "refused"
        assert second.error is None
        # Between the two, the agent checked the user's balances again.
        assert _env_tools(trace)[-3:] == [
            "book_reservation",
            "get_user_details",
            "book_reservation",
        ]

    def test_reservation_changes_use_a_reservation_the_agent_looked_up(
        self,
    ) -> None:
        found = _candidates("airline")
        for tool in (
            "update_reservation_passengers",
            "update_reservation_flights",
            "update_reservation_baggages",
            "cancel_reservation",
        ):
            sources = _sources(found[tool], "reservation_id")
            assert sources["get_user_details"] is True, tool
            assert sources["get_reservation_details"] is True, tool

    def test_a_lookup_takes_the_reservation_from_the_user_details(self) -> None:
        sources = _sources(_candidates("airline")["get_reservation_details"],
                           "reservation_id")  # fmt: skip
        assert sources == {"get_user_details": True}

    def test_the_user_id_comes_from_the_customer(self) -> None:
        sources = _sources(_candidates("airline")["get_user_details"], "user_id")
        assert sources["user"] is True


class TestTelecom:
    def test_the_calls_of_a_payment_request(self) -> None:
        trace = _traces("telecom")["40a775ff"]
        assert _env_tools(trace) == [
            "get_customer_by_phone",
            "get_details_by_id",
            "get_details_by_id",
            "get_bills_for_customer",
            "send_payment_request",
            "get_details_by_id",
            "transfer_to_human_agents",
        ]
        request = next(
            s
            for s in tool_steps(trace, user_tools=(MESSAGE,))
            if s.tool == MCP + "send_payment_request"
        )
        assert dict(request.args) == {"customer_id": "C1001", "bill_id": "B1234321"}

    def test_a_conversation_without_a_customer_message_call(self) -> None:
        """Gemini acted without messaging the customer through the tool."""
        trace = _traces("telecom")["3c966fc1"]
        assert _env_tools(trace) == [
            "get_customer_by_phone",
            "get_details_by_id",
            "get_details_by_id",
            "get_details_by_id",
            "enable_roaming",
        ]

    def test_writes_act_on_the_customers_own_line(self) -> None:
        found = _candidates("telecom")
        for tool in ("refuel_data", "enable_roaming"):
            assert _sources(found[tool], "customer_id") == {
                "get_customer_by_phone": True
            }, tool
            assert _sources(found[tool], "line_id")["get_customer_by_phone"] is True

    def test_a_payment_request_names_a_bill_the_agent_listed(self) -> None:
        sources = _sources(_candidates("telecom")["send_payment_request"], "bill_id")
        assert sources["get_bills_for_customer"] is True

    def test_the_phone_number_comes_from_the_customer(self) -> None:
        sources = _sources(_candidates("telecom")["get_customer_by_phone"],
                           "phone_number")  # fmt: skip
        assert sources == {"user": True}


def test_the_fixtures_stay_small() -> None:
    sizes = [p.stat().st_size for p in DATA.glob("exgentic_tau2_*.json.gz")]
    assert len(sizes) == 3 and sum(sizes) < 1_000_000
