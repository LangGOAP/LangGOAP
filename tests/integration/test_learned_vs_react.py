"""The ReAct support agent against the GOAP agent learned from its conversations.

Both ran on Claude Opus 5.5; every model call was recorded with LLMTivo
(``tutorial_examples/data/learned_vs_react``).  Replayed here with no key and
the network blocked: a call the recording does not hold, or one it holds
that goes unused, fails the test.  The retail tools really run, so each
outcome is judged by the database the agent left behind.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/tutorials"))

pytest.importorskip("llmtivo")

from tutorial_examples.learned_vs_react import (  # noqa: E402
    REQUESTS,
    SUMMARY,
    Outcome,
    ReplayError,
    compare,
    recorded,
    table,
)


@pytest.fixture(scope="module")
def outcomes() -> list[Outcome]:
    with pytest.MonkeyPatch.context() as patch:
        patch.delenv("ANTHROPIC_API_KEY", raising=False)
        return compare()


def _by(outcomes: list[Outcome], agent: str) -> dict[str, Outcome]:
    return {o.request: o for o in outcomes if o.agent == agent}


def test_both_agents_handle_every_request_correctly(outcomes: list[Outcome]) -> None:
    for o in outcomes:
        assert o.correct, (o.request, o.agent, o.changes)
    assert {o.request for o in outcomes} == set(REQUESTS)


def test_the_learned_agent_calls_the_model_once_per_request(
    outcomes: list[Outcome],
) -> None:
    learned, react = _by(outcomes, "learned GOAP"), _by(outcomes, "ReAct")
    for name in REQUESTS:
        assert learned[name].calls == 1
        assert react[name].calls >= 5
        assert learned[name].cost_usd < react[name].cost_usd / 2


def test_the_learned_goals_are_what_was_asked(outcomes: list[Outcome]) -> None:
    learned = _by(outcomes, "learned GOAP")
    assert learned["cancel_purifier"].detail["goal"] == {
        "order_status[#W3614011]": "cancelled",
        "order_cancel_reason[#W3614011]": "ordered by mistake",
    }
    # The model lists the items as the customer did; the tool stores them
    # sorted, and the goal is still met.
    two = learned["return_two_items"].detail
    assert json.loads(two["goal"]["order_return_items[#W5490111]"]) == [
        "4579334072",
        "1421289881",
    ]
    assert two["status"] == "goal_achieved"
    # A delivered order cannot be cancelled: the goal says what the customer
    # asked for, and the planner refuses it, changing nothing.
    refused = learned["cancel_delivered"]
    assert refused.detail["goal"]["order_status[#W5490111]"] == "cancelled"
    assert refused.detail["status"] == "no_plan"
    assert refused.changes == {}


def test_the_replay_reproduces_the_recorded_run(outcomes: list[Outcome]) -> None:
    recorded_run = json.loads(SUMMARY.read_text())
    keep = ("request", "agent", "calls", "input_tokens", "output_tokens", "changes")
    assert [{k: asdict(o)[k] for k in keep} for o in outcomes] == [
        {k: o[k] for k in keep} for o in recorded_run
    ]


def test_the_table_totals_each_agent(outcomes: list[Outcome]) -> None:
    text = table(outcomes)
    assert "| **total** | **ReAct** | 29 |" in text
    assert "| **total** | **learned GOAP** | 5 |" in text
    assert text.count("| yes |") == len(outcomes)


def test_a_replay_without_a_recording_fails() -> None:
    with pytest.raises(ReplayError, match="no recording"):
        with recorded("no-such-tape"):
            pass


def test_a_replay_that_asks_for_more_than_was_recorded_fails() -> None:
    from langchain_core.messages import HumanMessage
    from llmtivo.modes import FingerprintDrift
    from tutorial_examples.learned_vs_react import chat_model

    def ask() -> Any:
        return chat_model().invoke([HumanMessage("Something never recorded")])

    with pytest.raises(FingerprintDrift, match="the prompt changed"):
        with recorded("learned-cancel_tablet"):
            ask()
