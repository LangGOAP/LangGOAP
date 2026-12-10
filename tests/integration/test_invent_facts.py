"""Fact invention on real τ²-bench retail conversations (#270).

gpt-4.1 proposed the vocabulary and gpt-4o-mini judged the judged facts,
once; their answers are replayed from cassettes, so the test makes no
calls (an unrecorded request raises ``CassetteMiss``).  Re-record with
``python -m tutorial_examples.fact_invention``.

The checks hold the recording to the policy, not to itself: the
authentication fact is compared with the tool calls on every prefix of
every conversation, and the induced preconditions with the policy's rules.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from tutorial_examples import fact_invention as fi

from langgoap.distill import Trace, traces_from_genai
from langgoap.invent import (
    FactSpec,
    InventionReport,
    ainvent_facts,
    conversation_history,
    render_facts,
)

MCP = fi.MCP
AUTH_TOOLS = {MCP + "find_user_id_by_email", MCP + "find_user_id_by_name_zip"}


@pytest.fixture(scope="module")
def traces() -> list[Trace]:
    return traces_from_genai(fi.spans())


@pytest.fixture(scope="module")
def report(traces: list[Trace]) -> InventionReport:
    return fi.invent(*fi.replay_models(), traces=traces)


def _fact(report: InventionReport, name: str) -> FactSpec:
    return next(f for f in report.facts if f.name == name)


def _candidate(report: InventionReport, tool: str) -> Any:
    return next(c for c in report.candidates if c.name == MCP + tool)


class TestTheLoop:
    def test_one_counterexample_round_fixed_the_vocabulary(
        self, report: InventionReport
    ) -> None:
        first, second = report.rounds
        assert first.feedback and not second.feedback
        assert report.ok and report.best is second
        (status,) = [
            line for line in first.feedback if line.startswith("order_status:")
        ]
        # The labeller returned None before any order was seen.
        assert "returned None, not one of" in status

    def test_the_second_proposal_saw_the_first_and_its_problems(
        self, report: InventionReport
    ) -> None:
        # What was sent to the model, as the cassette recorded it.
        recorded = json.loads(fi.PROPOSER_CASSETTE.read_text())["interactions"]
        first, second = (i["request"][-1]["content"] for i in recorded)
        assert "Your previous vocabulary:" not in first
        assert "Your previous vocabulary:" in second
        assert all(line in second for line in report.rounds[0].feedback)
        assert render_facts(report.rounds[0].proposal.facts).strip() in second

    def test_the_gates_pass(self, report: InventionReport) -> None:
        replay = report.report.replay
        assert (replay.traces, replay.valid, replay.reproduced) == (7, 7, 7)
        assert report.report.ok


class TestTheFacts:
    def test_authentication_follows_the_lookups_everywhere(
        self, report: InventionReport, traces: list[Trace]
    ) -> None:
        fact = _fact(report, "user_authenticated")
        checked = 0
        for trace in traces:
            history = conversation_history(trace, user_tools=fi.USER_TOOLS)
            for cut in range(len(history) + 1):
                truth = any(
                    e["tool"] in AUTH_TOOLS and e["error"] is None
                    for e in history[:cut]
                )
                assert fact.label(history[:cut]) is truth
                checked += 1
        assert checked > 100

    def test_a_judged_fact_for_consent(self, report: InventionReport) -> None:
        assert _fact(report, "user_confirmed_action").judged


class TestTheCatalog:
    def test_writes_need_authentication_and_the_right_status(
        self, report: InventionReport
    ) -> None:
        cancel = _candidate(report, "cancel_pending_order")
        assert cancel.preconditions["user_authenticated"] is True
        assert cancel.preconditions["order_status"] == "pending"
        for tool, status in [
            ("return_delivered_order_items", "return requested"),
            ("exchange_delivered_order_items", "exchange requested"),
        ]:
            write = _candidate(report, tool)
            assert write.preconditions["user_authenticated"] is True
            assert write.preconditions["user_confirmed_action"] is True
            assert write.effects["order_status"] == status
        exchange = _candidate(report, "exchange_delivered_order_items")
        assert exchange.preconditions["order_status"] == "delivered"

    def test_the_unauthenticated_lookup_shows_as_a_missing_precondition(
        self, report: InventionReport
    ) -> None:
        # Gemini looked two orders up before authenticating (a1a7bb8c), so
        # induction, which learns what the agents did, cannot require it.
        lookup = _candidate(report, "get_order_details")
        assert "user_authenticated" not in lookup.preconditions
        (gemini,) = [
            t for t in report.best.labelled if str(t.run_id).endswith("a1a7bb8c")
        ]
        first = next(s for s in gemini.steps if s.node == MCP + "get_order_details")
        assert first.before["user_authenticated"] is False

    def test_harness_tools_are_not_actions(self, report: InventionReport) -> None:
        assert all(
            c.name.startswith(MCP) or c.name == "respond" for c in report.candidates
        )


async def test_async_gives_the_same_catalog(
    report: InventionReport, traces: list[Trace]
) -> None:
    proposer, judge = fi.replay_models()
    all_spans = fi.spans()
    tools = fi.environment_tools(all_spans)
    async_ = await ainvent_facts(
        proposer,
        traces,
        tools=tools,
        actions={str(t["name"]) for t in tools},
        policy=fi.policy(all_spans),
        judge=judge,
        rounds=2,
        user_tools=fi.USER_TOOLS,
    )
    assert async_.candidates == report.candidates


@pytest.mark.api
def test_live_invention_finds_authentication(traces: list[Trace]) -> None:
    """Fresh proposals from gpt-4.1 (judge gpt-4o-mini): some code fact
    must track authentication exactly, and the gates must explain the
    conversations."""
    from langchain_openai import ChatOpenAI

    report = fi.invent(
        ChatOpenAI(model="gpt-4.1", temperature=0),
        ChatOpenAI(model="gpt-4o-mini", temperature=0),
        traces=traces,
    )
    histories = [conversation_history(t, user_tools=fi.USER_TOOLS) for t in traces]

    def tracks_authentication(fact: FactSpec) -> bool:
        return not fact.judged and all(
            fact.label(h[:cut])
            is any(e["tool"] in AUTH_TOOLS and e["error"] is None for e in h[:cut])
            for h in histories
            for cut in range(len(h) + 1)
        )

    assert any(tracks_authentication(f) for f in report.facts)
    assert report.report.replay.valid >= 6
