"""A GOAP agent learned from a ReAct agent's recorded conversations.

The retail support agent (``tutorial_examples.retail_support``) handled four
conversations: it looked users and orders up, cancelled two orders and
returned an item.  ``learn_tool_catalog`` learns from them what each tool
needs and does, and which tool reads each kind of record.  The agent it
builds then reaches goals none of the conversations had (cancel another
order, return another item) by calling the same tools, with no model in
the loop.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap.distill import record_trace
from langgoap.graph.state import GoapResult
from langgoap.integrations.learned import learn_tool_catalog

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples/tutorials"))

from tutorial_examples.retail_support import (  # noqa: E402
    SCENARIOS,
    build_support_agent,
    load_db,
    replay_model,
    retail_tools,
    run_scenario,
)

RECORDS = {"order": "order_id", "user": "user_id"}


@pytest.fixture(scope="module")
def conversations() -> list[Any]:
    recorded = []
    for name in SCENARIOS:
        agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
        recorded.append(run_scenario(agent, name, run=record_trace))
    return recorded


def _catalog(conversations: list[Any], db: dict[str, Any]) -> Any:
    return learn_tool_catalog(conversations, retail_tools(db), records=RECORDS)


class TestLearning:
    def test_the_write_tools_have_what_they_need_and_do(
        self, conversations: list[Any]
    ) -> None:
        catalog = _catalog(conversations, load_db())
        cancel = catalog.candidate("cancel_pending_order")
        assert cancel.preconditions["order_status[order_id]"] == "pending"
        assert cancel.effects == {"order_status[order_id]": "cancelled"}
        assert cancel.from_arguments == {"order_cancel_reason[order_id]": "reason"}
        ret = catalog.candidate("return_delivered_order_items")
        assert ret.preconditions["order_status[order_id]"] == "delivered"
        assert ret.from_arguments == {
            "order_return_items[order_id]": "item_ids",
            "order_return_payment_method_id[order_id]": "payment_method_id",
        }

    def test_the_lookups_read_their_records(self, conversations: list[Any]) -> None:
        catalog = _catalog(conversations, load_db())
        assert catalog.readers == {
            "order": "get_order_details",
            "user": "get_user_details",
        }


class TestAgent:
    def test_it_cancels_an_order_no_conversation_cancelled(
        self, conversations: list[Any]
    ) -> None:
        db = load_db()
        goal = {
            "order_status[#W3586556]": "cancelled",
            "order_cancel_reason[#W3586556]": "ordered by mistake",
        }
        agent = _catalog(conversations, db).agent(goal)
        result = agent.invoke({})

        assert result["status"] == "goal_achieved"
        assert [a.action_name for a in GoapResult(result).history] == [
            "cancel_pending_order[order_id='#W3586556']"
        ]
        order = db["orders"]["#W3586556"]
        assert (order["status"], order["cancel_reason"]) == (
            "cancelled",
            "ordered by mistake",
        )
        assert db["orders"]["#W3614011"]["status"] == "pending"

    def test_it_returns_an_item_with_the_arguments_the_goal_gives(
        self, conversations: list[Any]
    ) -> None:
        db = load_db()
        goal = {
            "order_status[#W5605613]": "return requested",
            "order_return_items[#W5605613]": json.dumps(["7195021808"]),
            "order_return_payment_method_id[#W5605613]": "gift_card_8541487",
        }
        result = _catalog(conversations, db).agent(goal).invoke({})

        assert result["status"] == "goal_achieved"
        order = db["orders"]["#W5605613"]
        assert order["return_items"] == ["7195021808"]
        assert order["return_payment_method_id"] == "gift_card_8541487"

    def test_an_order_that_is_not_pending_is_not_cancelled(
        self, conversations: list[Any]
    ) -> None:
        """The sensor reads #W5605613 as delivered, so no plan cancels it."""
        db = load_db()
        before = json.dumps(db, sort_keys=True)
        goal = {
            "order_status[#W5605613]": "cancelled",
            "order_cancel_reason[#W5605613]": "no longer needed",
        }
        result = _catalog(conversations, db).agent(goal).invoke({})

        assert result["status"] != "goal_achieved"
        assert result["world_state"]["order_status[#W5605613]"] == "delivered"
        assert json.dumps(db, sort_keys=True) == before

    def test_a_tool_that_refuses_fails_the_action_and_changes_nothing(
        self, conversations: list[Any]
    ) -> None:
        """PayPal is not the order's original method, so the tool refuses.
        Nothing in the catalog says so: the tool is the authority."""
        db = load_db()
        goal = {
            "order_status[#W5605613]": "return requested",
            "order_return_items[#W5605613]": json.dumps(["7195021808"]),
            "order_return_payment_method_id[#W5605613]": "paypal_6228291",
        }
        result = _catalog(conversations, db).agent(goal).invoke({})

        assert result["status"] != "goal_achieved"
        assert db["orders"]["#W5605613"]["status"] == "delivered"
        (failed,) = [r for r in GoapResult(result).history if not r.success]
        assert "original payment method" in (failed.error or "")

    def test_a_goal_without_a_value_the_tool_needs_has_no_plan(
        self, conversations: list[Any]
    ) -> None:
        """``cancel_pending_order`` needs a reason, and only the goal can
        give it, so cancelling without one is not an action."""
        catalog = _catalog(conversations, load_db())
        assert catalog.actions({"order_status[#W3586556]": "cancelled"}) == []

    def test_sync_and_async_agree(self, conversations: list[Any]) -> None:
        goal = {
            "order_status[#W3586556]": "cancelled",
            "order_cancel_reason[#W3586556]": "no longer needed",
        }
        sync_db, async_db = load_db(), load_db()
        sync = _catalog(conversations, sync_db).agent(goal).invoke({})
        async_result = asyncio.run(
            _catalog(conversations, async_db).agent(goal).ainvoke({})
        )
        assert sync["status"] == async_result["status"] == "goal_achieved"
        assert sync["world_state"] == async_result["world_state"]
        assert sync_db == async_db
