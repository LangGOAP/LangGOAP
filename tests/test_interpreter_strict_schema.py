"""The goal interpreter on models whose structured output is strict.

Anthropic's structured outputs (``method="json_schema"``) close every object
in the schema, so an open ``conditions`` mapping admits no key and the goal
comes back empty.  Current Claude models also refuse forced tool calls, so
``function_calling`` only works when the model chooses to call the tool.
``conditions`` is therefore sent as a list of ``{key, value}`` pairs, and is
a mapping again once parsed.
"""

from __future__ import annotations

from typing import Any

import pytest
from pydantic import SecretStr

from langgoap import ActionSpec
from langgoap.interpreter import (
    InterpretedGoal,
    _default_structured_output_kwargs,
    build_action_catalog,
    to_goal_spec,
)


def _objects(schema: Any) -> list[dict[str, Any]]:
    """Every object schema in ``schema``, its definitions included."""
    found: list[dict[str, Any]] = []
    if isinstance(schema, dict):
        if schema.get("type") == "object":
            found.append(schema)
        for value in schema.values():
            found.extend(_objects(value))
    elif isinstance(schema, list):
        for value in schema:
            found.extend(_objects(value))
    return found


class TestSchema:
    def test_no_object_is_left_open(self) -> None:
        """An object with no ``properties`` (an open mapping) is what a
        strict schema closes to nothing."""
        schema = InterpretedGoal.model_json_schema()
        assert schema["properties"]["conditions"]["type"] == "array"
        for obj in _objects(schema):
            assert obj.get("properties"), obj

    def test_pairs_from_the_model_become_a_mapping(self) -> None:
        goal = InterpretedGoal.model_validate(
            {
                "conditions": [
                    {"key": "order_status[#W1]", "value": "cancelled"},
                    {"key": "refunded", "value": True},
                    {"key": "items", "value": 2},
                ]
            }
        )
        assert goal.conditions == {
            "order_status[#W1]": "cancelled",
            "refunded": True,
            "items": 2,
        }
        assert to_goal_spec(goal).conditions == goal.conditions

    def test_a_mapping_is_still_accepted(self) -> None:
        goal = InterpretedGoal(conditions={"report_done": True})
        assert goal.conditions == {"report_done": True}

    def test_a_key_given_twice_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="twice"):
            InterpretedGoal.model_validate(
                {
                    "conditions": [
                        {"key": "status", "value": "a"},
                        {"key": "status", "value": "b"},
                    ]
                }
            )


class TestProviderDetection:
    @pytest.mark.parametrize(
        "model",
        ["claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-4-6", "claude-opus-4-1"],
    )
    def test_claude_gets_structured_outputs(self, model: str) -> None:
        from langchain_anthropic import ChatAnthropic

        llm = ChatAnthropic(model=model, api_key=SecretStr("test"))  # type: ignore[call-arg]
        assert _default_structured_output_kwargs(llm) == {"method": "json_schema"}

    @pytest.mark.parametrize(
        "model", ["claude-3-5-haiku-latest", "claude-sonnet-4-20250514"]
    )
    def test_claude_before_structured_outputs_keeps_the_default(
        self, model: str
    ) -> None:
        from langchain_anthropic import ChatAnthropic

        llm = ChatAnthropic(model=model, api_key=SecretStr("test"))  # type: ignore[call-arg]
        assert _default_structured_output_kwargs(llm) == {}


def test_a_list_argument_is_shown_as_json() -> None:
    action = ActionSpec(
        "return_items[order_id='#W1']",
        {},
        {"order_status[#W1]": "return requested"},
        metadata={
            "args": {"item_ids": {"type": "array"}, "order_id": {"type": "string"}},
            "sets_from_arguments": {"order_return_items[#W1]": "item_ids"},
        },
    )
    assert "order_return_items[#W1] (the item_ids argument, a JSON list)" in (
        build_action_catalog([action])
    )


def test_the_prompt_asks_for_the_facts_set_from_arguments() -> None:
    from langgoap.interpreter import DEFAULT_SYSTEM_PROMPT

    assert "sets from its arguments" in DEFAULT_SYSTEM_PROMPT
    assert "compact JSON" in DEFAULT_SYSTEM_PROMPT


def test_the_prompt_leaves_what_is_possible_to_the_planner() -> None:
    from langgoap.interpreter import DEFAULT_SYSTEM_PROMPT

    assert "the planner decides what is possible" in DEFAULT_SYSTEM_PROMPT
    assert "never replace it" in DEFAULT_SYSTEM_PROMPT


def test_the_catalog_lists_facts_set_from_arguments() -> None:
    action = ActionSpec(
        "cancel_pending_order[order_id='#W1']",
        {"order_status[#W1]": "pending"},
        {"order_status[#W1]": "cancelled"},
        metadata={
            "sets_from_arguments": {
                "order_cancel_reason[#W1]": "reason",
                "order_address[#W1]": ["address1", "zip"],
            }
        },
    )
    catalog = build_action_catalog([action])
    assert (
        "Sets from its arguments: order_cancel_reason[#W1] (the reason argument), "
        "order_address[#W1] (a JSON object of address1, zip)" in catalog
    )
