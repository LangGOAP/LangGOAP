"""A ReAct customer-support agent over τ²-bench's retail domain.

The tools, their docstrings, the policy and the customer data are adapted
from `τ²-bench <https://github.com/sierra-research/tau2-bench>`_
(``src/tau2/domains/retail``, MIT License, Copyright (c) 2025 Sierra
Research).  Six of its fifteen tools are kept, and the database is cut to
three customers and their orders (``data/retail_db.json``).  The tools
return plain dicts instead of Pydantic models and raise ``ValueError``
exactly where the originals do.

The model calls are recorded once and replayed: :class:`CassetteChatModel`
answers each request from a JSON cassette, keyed on the conversation so
far, and fails loudly on a request it has no recording for.  Re-record
with ``python -m tutorial_examples.retail_support`` (needs
``OPENAI_API_KEY``).
"""

from __future__ import annotations

import copy
import hashlib
import json
import warnings
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    message_to_dict,
    messages_from_dict,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import BaseTool, tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode, create_react_agent
from langgraph.warnings import LangGraphDeprecatedSinceV10
from pydantic import ConfigDict, PrivateAttr

DATA = Path(__file__).parent / "data"
DB_PATH = DATA / "retail_db.json"
CASSETTE_PATH = DATA / "retail_support_cassette.json"

#: The retail policy, condensed from τ²-bench's ``policy.md``.  Its rule of
#: one tool call at a time is left out: looking up several orders at once
#: is the agent's choice here.
POLICY = """\
You are a retail customer-support agent. You can help users cancel pending
orders, return delivered orders, and answer questions about their own
profile and orders.

At the beginning of the conversation, authenticate the user by locating
their user id via email, or via first name, last name and zip code. Do this
even when the user already gives their user id.

You can only help one user per conversation, and must deny requests about
any other user.

Before an action that updates the database (cancel, return), list the
action details and obtain explicit user confirmation (yes). A user who has
already confirmed the exact action in their request has confirmed it.

Do not make up information not provided by the user or the tools.

A pending order can be cancelled; the reason must be either 'no longer
needed' or 'ordered by mistake'. A delivered order can be returned; the
refund goes to the original payment method or an existing gift card.
"""

#: The user's turns in each scenario, written from τ²-bench retail tasks
#: 13, 69, 66 and 11: what the simulated user says first (identity and
#: request in one message), then its answer to the agent's confirmation
#: question.
SCENARIOS: dict[str, tuple[str, ...]] = {
    "return_mouse": (
        "Hi, my email is mia.garcia2723@example.com. I want to return the "
        "gaming mouse I received, with the refund to my PayPal account.",
        "Yes, please go ahead with the return.",
    ),
    "cancel_laptop": (
        "Hello, I'm Emma Smith, zip code 10192. Please cancel my pending "
        "laptop order, I no longer need it.",
        "Yes, cancel the laptop order.",
    ),
    "cancel_luggage": (
        "I'm Aarav Lee, zip 85025. My email is aarav.lee1982@example.com. "
        "Cancel the whole order that has the luggage set in it, it was "
        "ordered by mistake.",
        "Yes, cancel the order with the luggage set.",
    ),
    "order_status": (
        "Hi, this is Mia Garcia, mia.garcia2723@example.com. What is the "
        "status of each of my orders?",
    ),
}


def load_db() -> dict[str, Any]:
    """A fresh copy of the trimmed retail database."""
    return json.loads(DB_PATH.read_text())


def retail_tools(db: dict[str, Any]) -> list[BaseTool]:
    """The six retail tools, reading and writing ``db`` in place."""

    def _order(order_id: str) -> dict[str, Any]:
        if order_id not in db["orders"]:
            raise ValueError("Order not found")
        return db["orders"][order_id]

    def _user(user_id: str) -> dict[str, Any]:
        if user_id not in db["users"]:
            raise ValueError("User not found")
        return db["users"][user_id]

    def _single(matches: list[str]) -> str:
        if len(matches) == 1:
            return matches[0]
        if matches:
            raise ValueError("User lookup is ambiguous")
        raise ValueError("User not found")

    @tool(parse_docstring=True)
    def find_user_id_by_email(email: str) -> str:
        """Find user id by email. If the user is not found, the function will return an error message.

        Args:
            email: The email of the user, such as 'something@example.com'.
        """
        wanted = email.strip().casefold()
        return _single(
            [
                uid
                for uid, user in db["users"].items()
                if user["email"].casefold() == wanted
            ]
        )

    @tool(parse_docstring=True)
    def find_user_id_by_name_zip(first_name: str, last_name: str, zip: str) -> str:
        """Find user id by first name, last name, and zip code. If the user is not found, the function will return an error message. By default, find user id by email, and only call this function if the user is not found by email or cannot remember email.

        Args:
            first_name: The first name of the customer, such as 'John'.
            last_name: The last name of the customer, such as 'Doe'.
            zip: The zip code of the customer, such as '12345'.
        """
        return _single(
            [
                uid
                for uid, user in db["users"].items()
                if user["name"]["first_name"].casefold() == first_name.casefold()
                and user["name"]["last_name"].casefold() == last_name.casefold()
                and user["address"]["zip"] == zip
            ]
        )

    @tool(parse_docstring=True)
    def get_user_details(user_id: str) -> dict[str, Any]:
        """Get the details of a user, including their orders.

        Args:
            user_id: The user id, such as 'sara_doe_496'.
        """
        return copy.deepcopy(_user(user_id))

    @tool(parse_docstring=True)
    def get_order_details(order_id: str) -> dict[str, Any]:
        """Get the status and details of an order.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
        """
        return copy.deepcopy(_order(order_id))

    @tool(parse_docstring=True)
    def cancel_pending_order(order_id: str, reason: str) -> dict[str, Any]:
        """Cancel a pending order. If the order is already processed or delivered, it cannot be cancelled. The agent needs to explain the cancellation detail and ask for explicit user confirmation (yes/no) to proceed. If the user confirms, the order status will be changed to 'cancelled' and the payment will be refunded. The function returns the order details after the cancellation.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
            reason: The reason for cancellation, which should be either 'no longer needed' or 'ordered by mistake'.
        """
        order = _order(order_id)
        if order["status"] != "pending":
            raise ValueError("Non-pending order cannot be cancelled")
        if reason not in {"no longer needed", "ordered by mistake"}:
            raise ValueError("Invalid reason")
        refunds = [
            {
                "transaction_type": "refund",
                "amount": payment["amount"],
                "payment_method_id": payment["payment_method_id"],
            }
            for payment in order["payment_history"]
        ]
        order["status"] = "cancelled"
        order["cancel_reason"] = reason
        order["payment_history"].extend(refunds)
        return copy.deepcopy(order)

    @tool(parse_docstring=True)
    def return_delivered_order_items(
        order_id: str, item_ids: list[str], payment_method_id: str
    ) -> dict[str, Any]:
        """Return some items of a delivered order. The order status will be changed to 'return requested'. The agent needs to explain the return detail and ask for explicit user confirmation (yes/no) to proceed. The user will receive follow-up email for how and where to return the item.

        Args:
            order_id: The order id, such as '#W0000000'. Be careful there is a '#' symbol at the beginning of the order id.
            item_ids: The item ids to be returned, each such as '1008292230'. There could be duplicate items in the list.
            payment_method_id: The payment method id to pay or receive refund for the item price difference, such as 'gift_card_0000000' or 'credit_card_0000000'. These can be looked up from the user or order details.
        """
        order = _order(order_id)
        if order["status"] != "delivered":
            raise ValueError("Non-delivered order cannot be returned")
        user = _user(order["user_id"])
        if payment_method_id not in user["payment_methods"]:
            raise ValueError("Payment method not found")
        method = user["payment_methods"][payment_method_id]
        if (
            method["source"] != "gift_card"
            and payment_method_id != order["payment_history"][0]["payment_method_id"]
        ):
            raise ValueError("Payment method should be the original payment method")
        all_item_ids = [item["item_id"] for item in order["items"]]
        for item_id in item_ids:
            if item_ids.count(item_id) > all_item_ids.count(item_id):
                raise ValueError("Some item not found")
        order["status"] = "return requested"
        order["return_items"] = sorted(item_ids)
        order["return_payment_method_id"] = payment_method_id
        return copy.deepcopy(order)

    return [
        find_user_id_by_email,
        find_user_id_by_name_zip,
        get_user_details,
        get_order_details,
        cancel_pending_order,
        return_delivered_order_items,
    ]


def build_support_agent(
    model: BaseChatModel,
    db: dict[str, Any] | None = None,
    checkpointer: Any = None,
) -> Any:
    """A ``create_react_agent`` over the retail tools.

    Tool errors come back to the model as error ``ToolMessage`` s, as
    τ²-bench's environment returns them, instead of ending the run.  Pass
    a ``checkpointer`` to hold a conversation over several turns.
    """
    tools = retail_tools(load_db() if db is None else db)
    # create_react_agent is deprecated for langchain.agents.create_agent,
    # which is not a dependency here; it is still the most common shape of
    # a ReAct agent in LangGraph code, so it is the one distilled.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", LangGraphDeprecatedSinceV10)
        return create_react_agent(
            model,
            ToolNode(tools, handle_tool_errors=True),
            prompt=POLICY,
            checkpointer=checkpointer,
        )


def run_scenario(
    agent: Any,
    name: str,
    run: Callable[[Any, dict[str, Any], dict[str, Any]], Any] | None = None,
) -> list[Any]:
    """Send each user turn of scenario ``name`` on one thread.

    ``agent`` needs a checkpointer.  ``run(agent, input, config)`` replaces
    ``agent.invoke`` (to record a trace per turn, say); its results come
    back in order.
    """
    config = {"configurable": {"thread_id": name}}
    results = []
    for text in SCENARIOS[name]:
        turn = {"messages": [HumanMessage(text)]}
        results.append(
            agent.invoke(turn, config) if run is None else run(agent, turn, config)
        )
    return results


# ---------------------------------------------------------------------------
# Recorded model calls
# ---------------------------------------------------------------------------


def _request_view(messages: Sequence[BaseMessage]) -> list[dict[str, Any]]:
    """The parts of a request that decide the answer (ids left out)."""
    view = []
    for m in messages:
        item: dict[str, Any] = {"type": m.type, "content": m.content}
        if isinstance(m, AIMessage) and m.tool_calls:
            item["tool_calls"] = [
                {"name": c["name"], "args": c["args"], "id": c["id"]}
                for c in m.tool_calls
            ]
        for attr in ("tool_call_id", "name", "status"):
            value = getattr(m, attr, None)
            if value is not None and not (attr == "status" and value == "success"):
                item[attr] = value
        view.append(item)
    return view


def _request_key(messages: Sequence[BaseMessage], tools: Iterable[str]) -> str:
    payload = {"messages": _request_view(messages), "tools": sorted(tools)}
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


class CassetteMiss(LookupError):
    """A request the cassette has no recorded answer for."""


class CassetteChatModel(BaseChatModel):
    """Replays recorded chat-model answers; records them when given a model.

    Replaying (``model=None``): each request is looked up by its key, the
    conversation so far and the bound tool names; an unknown request raises
    :class:`CassetteMiss`.  Recording: the request goes to ``model`` and
    the answer is kept; :meth:`save` writes the cassette.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    path: Path
    model: BaseChatModel | None = None
    tool_names: tuple[str, ...] = ()
    keep_requests: bool = True
    """Whether to save each request beside its answer (for review); the
    key alone is enough to replay."""
    _recorded: dict[str, dict[str, Any]] = PrivateAttr(default_factory=dict)
    _bound: Any = PrivateAttr(default=None)

    def model_post_init(self, context: Any) -> None:
        if self.model is None:
            data = json.loads(self.path.read_text())
            self._recorded = {i["key"]: i for i in data["interactions"]}

    @property
    def _llm_type(self) -> str:
        return "cassette"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> CassetteChatModel:
        names = tuple(convert_to_openai_tool(t)["function"]["name"] for t in tools)
        bound = self.model_copy(update={"tool_names": names})
        bound._recorded = self._recorded
        if self.model is not None:
            bound._bound = self.model.bind_tools(tools, **kwargs)
        return bound

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        key = _request_key(messages, self.tool_names)
        if self.model is None:
            if key not in self._recorded:
                raise CassetteMiss(
                    f"no recorded answer for this request ({len(messages)} "
                    "messages); re-record with "
                    "`python -m tutorial_examples.retail_support`"
                )
            answer = messages_from_dict([self._recorded[key]["response"]])[0]
        else:
            runnable = self._bound if self._bound is not None else self.model
            answer = runnable.invoke(messages)
            self._recorded[key] = {
                "key": key,
                **({"request": _request_view(messages)} if self.keep_requests else {}),
                "response": message_to_dict(_portable(answer)),
            }
        return ChatResult(generations=[ChatGeneration(message=answer)])

    def save(self) -> None:
        """Write the recorded interactions to :attr:`path`."""
        data = {"interactions": list(self._recorded.values())}
        self.path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def _portable(answer: BaseMessage) -> AIMessage:
    """The answer without provider metadata that changes run to run."""
    if not isinstance(answer, AIMessage):
        raise TypeError(f"expected an AIMessage, got {type(answer).__name__}")
    return AIMessage(
        content=answer.content,
        tool_calls=answer.tool_calls,
        id=answer.id,
    )


def replay_model(path: Path = CASSETTE_PATH) -> CassetteChatModel:
    """The recorded model for the support agent."""
    return CassetteChatModel(path=path)


def record(
    model: BaseChatModel,
    path: Path = CASSETTE_PATH,
    scenarios: Iterable[str] = SCENARIOS,
) -> CassetteChatModel:
    """Run every scenario against ``model`` and save what it answered."""
    cassette = CassetteChatModel(path=path, model=model)
    for name in scenarios:
        run_scenario(build_support_agent(cassette, checkpointer=InMemorySaver()), name)
    cassette.save()
    return cassette


if __name__ == "__main__":  # pragma: no cover - records with a real model
    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI

    load_dotenv()
    record(ChatOpenAI(model="gpt-4o-mini", temperature=0))
    print(f"recorded {CASSETTE_PATH}")
