"""How a learned catalog's actions call their tools."""

from __future__ import annotations

from typing import Any

from langchain_core.tools import tool

from langgoap.distill import ActionCandidate
from langgoap.integrations.learned import ToolCatalog

calls: list[dict[str, Any]] = []


@tool
def return_items(
    order_id: str, item_ids: list[str] | None = None, note: str = ""
) -> dict[str, Any]:
    """Return items of an order."""
    calls.append({"order_id": order_id, "item_ids": item_ids, "note": note})
    return {"order_id": order_id, "status": "returned", "returned": item_ids}


@tool
def cancel(order_id: str, reason: str) -> dict[str, Any]:
    """Cancel an order."""
    return {"order_id": order_id, "status": "cancelled", "reason": reason}


def _catalog(candidate: ActionCandidate, *tools: Any) -> ToolCatalog:
    return ToolCatalog(
        candidates=(candidate,),
        tools={t.name: t for t in tools},
        records={"order": "order_id"},
        fields={"order": ("reason", "returned", "status")},
    )


def test_an_optional_list_argument_copied_as_json_is_decoded() -> None:
    candidate = ActionCandidate(
        "return_items",
        {"order_status[order_id]": "delivered"},
        {"order_status[order_id]": "returned"},
        from_arguments={"order_returned[order_id]": "item_ids"},
    )
    catalog = _catalog(candidate, return_items)
    goal = {"order_status[#1]": "returned", "order_returned[#1]": '["a", "b"]'}
    (action,) = catalog.actions(goal)

    calls.clear()
    facts = action.execute({})  # type: ignore[misc]
    assert calls == [{"order_id": "#1", "item_ids": ["a", "b"], "note": ""}]
    assert facts == {
        "order_reason[#1]": None,
        "order_returned[#1]": '["a", "b"]',
        "order_status[#1]": "returned",
    }


def test_a_call_missing_a_required_argument_is_not_an_action() -> None:
    candidate = ActionCandidate(
        "cancel",
        {"order_status[order_id]": "pending"},
        {"order_status[order_id]": "cancelled"},
        from_arguments={"order_reason[order_id]": "reason"},
    )
    catalog = _catalog(candidate, cancel)
    assert catalog.actions({"order_status[#1]": "cancelled"}) == []
    (action,) = catalog.actions(
        {"order_status[#1]": "cancelled", "order_reason[#1]": "duplicate"}
    )
    assert (action.metadata or {})["arguments"] == {
        "order_id": "#1",
        "reason": "duplicate",
    }


def test_a_tool_not_given_is_not_an_action() -> None:
    candidate = ActionCandidate("cancel", {}, {"order_status[order_id]": "cancelled"})
    assert _catalog(candidate).actions({"order_status[#1]": "cancelled"}) == []


@tool
def get_order(order_id: str) -> dict[str, Any]:
    """Look an order up."""
    return {"order_id": order_id, "status": "pending"}


def _with_reader() -> ToolCatalog:
    candidate = ActionCandidate(
        "cancel",
        {"order_status[order_id]": "pending"},
        {"order_status[order_id]": "cancelled"},
        from_arguments={"order_reason[order_id]": "reason"},
    )
    return ToolCatalog(
        candidates=(candidate,),
        tools={t.name: t for t in (cancel, get_order)},
        records={"order": "order_id"},
        fields={"order": ("reason", "returned", "status")},
        readers={"order": "get_order"},
    )


def test_read_looks_records_up_with_the_readers() -> None:
    facts = _with_reader().read({"order_id": ["#1", "#2"]})
    assert facts["order_status[#1]"] == facts["order_status[#2]"] == "pending"
    assert facts["order_reason[#1]"] is None


def test_the_interpreter_sees_every_action_on_the_records_read() -> None:
    from langgoap.testing import FakeStructuredModel

    catalog = _with_reader()
    facts = catalog.read({"order_id": ["#1"]})
    interpreter = catalog.interpreter(FakeStructuredModel(response=None), facts)
    system, _ = interpreter.build_messages("cancel it", facts)
    text = str(system.content)
    assert "cancel[order_id='#1']" in text
    assert "order_reason[#1] (the reason argument)" in text


def test_an_agent_takes_an_interpreted_goal() -> None:
    from langgoap import GoalSpec

    goal = GoalSpec({"order_status[#1]": "cancelled", "order_reason[#1]": "dup"})
    result = _with_reader().agent(goal).invoke({})
    assert result["status"] == "goal_achieved"
    assert result["world_state"]["order_reason[#1]"] == "dup"


ORDERS: dict[str, dict[str, Any]] = {}


@tool
def return_sorted(order_id: str, item_ids: list[str]) -> dict[str, Any]:
    """Return items of an order; the store keeps them sorted."""
    ORDERS[order_id] = {
        "order_id": order_id,
        "status": "returned",
        "returned": sorted(item_ids),
    }
    return ORDERS[order_id]


@tool
def read_order(order_id: str) -> dict[str, Any]:
    """Look an order up."""
    return ORDERS[order_id]


def _sorting_catalog() -> ToolCatalog:
    ORDERS["#1"] = {"order_id": "#1", "status": "delivered", "returned": None}
    candidate = ActionCandidate(
        "return_sorted",
        {"order_status[order_id]": "delivered", "order_returned[order_id]": None},
        {"order_status[order_id]": "returned"},
        from_arguments={"order_returned[order_id]": "item_ids"},
    )
    return ToolCatalog(
        candidates=(candidate,),
        tools={t.name: t for t in (return_sorted, read_order)},
        records={"order": "order_id"},
        fields={"order": ("returned", "status")},
        readers={"order": "read_order"},
    )


#: Compact JSON, as a model writes it, in the customer's order.
SORTED_GOAL = {"order_status[#1]": "returned", "order_returned[#1]": '["b","a"]'}


def test_a_list_goal_is_met_by_the_same_items_stored_in_another_order() -> None:
    """The tool keeps the items sorted; the goal is still met."""
    result = _sorting_catalog().agent(SORTED_GOAL).invoke({})
    assert result["status"] == "goal_achieved"
    assert ORDERS["#1"]["returned"] == ["a", "b"]
    assert [r["action_name"] for r in result["execution_history"]] == [
        "return_sorted[order_id='#1']"
    ]


async def test_the_async_agent_meets_a_reordered_list_goal_too() -> None:
    result = await _sorting_catalog().agent(SORTED_GOAL).ainvoke({})
    assert result["status"] == "goal_achieved"
    assert ORDERS["#1"]["returned"] == ["a", "b"]


def test_a_different_list_is_not_taken_for_the_one_asked() -> None:
    catalog = _sorting_catalog()
    ORDERS["#1"] = {"order_id": "#1", "status": "returned", "returned": ["a"]}
    (sensor,) = catalog.sensors(SORTED_GOAL)
    assert sensor.sense({})["order_returned[#1]"] == '["a"]'
