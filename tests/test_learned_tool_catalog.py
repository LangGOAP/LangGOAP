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
