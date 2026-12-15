"""A ReAct support agent against the GOAP agent learned from its conversations.

Both run on Claude Opus 5.5 over the retail tools of ``retail_support``:

* the **ReAct agent** decides every step with the model: it looks the
  customer and their orders up, asks to confirm, and calls the tool;
* the **learned agent** is :func:`~langgoap.integrations.learned.learn_tool_catalog`
  applied to the ReAct agent's own training conversations.  The application
  reads the signed-in customer's orders with the learned lookup tools (no
  model), one model call turns the request into a goal, and the plan calls
  the tools.

Every model call is recorded with LLMTivo, so the comparison replays offline
with no key.  To record it again with a real model::

    ANTHROPIC_API_KEY=... python -m tutorial_examples.learned_vs_react --record
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections.abc import Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_core.outputs import LLMResult
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import SecretStr

from langgoap.distill import record_trace
from langgoap.integrations.learned import ToolCatalog, learn_tool_catalog

from .retail_support import (
    SCENARIOS,
    build_support_agent,
    load_db,
    retail_tools,
    run_scenario,
)

MODEL = "claude-opus-5-5"
#: Claude Opus 5.5 list prices, USD per million tokens.
PRICE_PER_MTOK = {"input": 4.00, "output": 20.00}
RECORDS = {"order": "order_id", "user": "user_id"}
TAPES = Path(__file__).parent / "data" / "learned_vs_react"
SUMMARY = TAPES / "summary.json"
#: Tools whose effect is the point: they run on replay, against the database.
TOOL_NAMES = tuple(tool.name for tool in retail_tools(load_db()))
#: The order fields a request may change, and what the comparison checks.
WATCHED = ("status", "cancel_reason", "return_items", "return_payment_method_id")


@dataclass(frozen=True)
class Request:
    """A customer request: who is signed in, what they say, what is right."""

    user_id: str
    turns: tuple[str, ...]
    expected: Mapping[str, Mapping[str, Any]]


#: Requests none of the training conversations made, on orders they never
#: changed.  The last one asks for something the policy does not allow.
REQUESTS: dict[str, Request] = {
    "cancel_purifier": Request(
        "emma_smith_8564",
        (
            "Hi, I'm Emma Smith, zip code 10192. Please cancel my pending order "
            "with the air purifier in it, I ordered it by mistake.",
            "Yes, please cancel it.",
        ),
        {"#W3614011": {"status": "cancelled", "cancel_reason": "ordered by mistake"}},
    ),
    "cancel_tablet": Request(
        "aarav_lee_1982",
        (
            "This is Aarav Lee, aarav.lee6460@example.com. Cancel my tablet "
            "order, I no longer need it.",
            "Yes, go ahead.",
        ),
        {"#W3586556": {"status": "cancelled", "cancel_reason": "no longer needed"}},
    ),
    "return_two_items": Request(
        "mia_garcia_4516",
        (
            "Hello, Mia Garcia here, mia.garcia2723@example.com. I'd like to "
            "return the water bottle and the mechanical keyboard I received, "
            "refunded to the card I paid with.",
            "Yes, please go ahead with the return.",
        ),
        {
            "#W5490111": {
                "status": "return requested",
                "return_items": ["1421289881", "4579334072"],
                "return_payment_method_id": "credit_card_3124723",
            }
        },
    ),
    "return_camera": Request(
        "emma_smith_8564",
        (
            "Hi, Emma Smith, zip 10192. I want to return the digital camera I "
            "received, with the refund on my gift card.",
            "Yes, return it.",
        ),
        {
            "#W5605613": {
                "status": "return requested",
                "return_items": ["7195021808"],
                "return_payment_method_id": "gift_card_8541487",
            }
        },
    ),
    "cancel_delivered": Request(
        "mia_garcia_4516",
        (
            "Hi, I'm Mia Garcia, mia.garcia2723@example.com. Cancel my order "
            "with the water bottle, I no longer need it.",
            "Yes, cancel it.",
        ),
        {},
    ),
}


@dataclass
class Usage:
    """Model calls and tokens counted while a block ran."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cost_usd(self) -> float:
        return (
            self.input_tokens * PRICE_PER_MTOK["input"]
            + self.output_tokens * PRICE_PER_MTOK["output"]
        ) / 1_000_000


class _Counter(BaseCallbackHandler):
    def __init__(self, usage: Usage) -> None:
        self.usage = usage

    def on_llm_end(
        self, response: LLMResult, *, run_id: UUID, **kwargs: Any
    ) -> None:
        for generations in response.generations:
            for generation in generations:
                self.usage.calls += 1
                meta = getattr(getattr(generation, "message", None), "usage_metadata", None)
                if meta:
                    self.usage.input_tokens += meta["input_tokens"]
                    self.usage.output_tokens += meta["output_tokens"]


@dataclass
class Outcome:
    """One request handled by one agent."""

    request: str
    agent: str
    calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    changes: dict[str, dict[str, Any]]
    correct: bool
    detail: dict[str, Any] = field(default_factory=dict)


def chat_model(usage: Usage | None = None) -> Any:
    """Claude Opus 5.5, counting its calls into ``usage``.  A replay needs no
    key, so a placeholder stands in."""
    from langchain_anthropic import ChatAnthropic

    # ``model`` and ``max_tokens`` are pydantic aliases mypy does not see.
    return ChatAnthropic(  # type: ignore[call-arg]
        model=MODEL,
        max_tokens=16000,
        api_key=SecretStr(os.environ.get("ANTHROPIC_API_KEY", "replay")),
        callbacks=[_Counter(usage)] if usage is not None else None,
    )


class ReplayError(RuntimeError):
    """A replay asked for something its recording does not hold."""


@contextmanager
def recorded(name: str, *, record: bool | str = False) -> Iterator[None]:
    """Record the model calls of the block to tape ``name``, or answer them
    from it.  The retail tools always run, so the database really changes.

    A replay blocks the network, and raises :class:`ReplayError` when the
    block asks for a call the tape does not hold or leaves one unused.
    """
    from llmtivo import FileStore, Mode, Recorder
    from llmtivo.guard import blocked_network
    from llmtivo.langchain import patched_langchain

    store = FileStore(TAPES)
    if record == "missing":
        record = not store.exists(name)
    if not record and not store.exists(name):
        raise ReplayError(f"no recording named {name!r} in {TAPES}")
    recorder = Recorder(store, name, mode=Mode.RECORD if record else Mode.REPLAY)
    blocked: list[Exception] = []
    with ExitStack() as stack:
        if not record:
            stack.enter_context(
                blocked_network(on_block=lambda _, error: blocked.append(error))
            )
        stack.enter_context(patched_langchain(recorder, local_tools=TOOL_NAMES))
        yield
    if not record:
        if problems := [*recorder.violations, *blocked]:
            raise ReplayError(f"{name}: left the recording: {problems[0]}")
        if not recorder.all_played:
            raise ReplayError(f"{name}: {recorder.unplayed} recorded calls unused")


def changes(
    before: Mapping[str, Any], after: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """The watched order fields that differ between two databases."""
    found: dict[str, dict[str, Any]] = {}
    for order_id, order in after["orders"].items():
        old = before["orders"].get(order_id, {})
        diff = {f: order.get(f) for f in WATCHED if order.get(f) != old.get(f)}
        if diff:
            found[order_id] = diff
    return found


def training_conversations(*, record: bool | str = False) -> list[Any]:
    """The ReAct agent's four training conversations (``retail_support``)."""
    conversations = []
    for name in SCENARIOS:
        with recorded(f"train-{name}", record=record):
            agent = build_support_agent(chat_model(), checkpointer=InMemorySaver())
            conversations.append(run_scenario(agent, name, run=record_trace))
    return conversations


def run_react(name: str, *, record: bool | str = False) -> Outcome:
    """Request ``name`` handled by the ReAct agent."""
    request = REQUESTS[name]
    db = load_db()
    before = copy.deepcopy(db)
    usage = Usage()
    with recorded(f"react-{name}", record=record):
        agent = build_support_agent(
            chat_model(usage), db=db, checkpointer=InMemorySaver()
        )
        config = {"configurable": {"thread_id": name}}
        for text in request.turns:
            agent.invoke({"messages": [HumanMessage(text)]}, config)
    found = changes(before, db)
    return Outcome(
        name,
        "ReAct",
        usage.calls,
        usage.input_tokens,
        usage.output_tokens,
        usage.cost_usd,
        found,
        found == request.expected,
    )


def customer_context(catalog: ToolCatalog, user_id: str) -> tuple[dict[str, Any], str]:
    """What the application knows about the signed-in customer, read with the
    learned lookup tools: the facts, and a summary of their orders for the
    model.  No model is called."""
    facts = catalog.read({"user_id": [user_id]})
    orders = json.loads(facts[f"user_orders[{user_id}]"])
    facts.update(catalog.read({"order_id": orders}))
    methods = json.loads(facts[f"user_payment_methods[{user_id}]"])
    lines = [f"Signed-in customer: {user_id}", "Payment methods: " + ", ".join(methods)]
    for order_id in orders:
        items = json.loads(facts[f"order_items[{order_id}]"])
        paid = json.loads(facts[f"order_payment_history[{order_id}]"])[0]
        lines.append(
            f"Order {order_id} ({facts[f'order_status[{order_id}]']}, paid with "
            f"{paid['payment_method_id']}): "
            + "; ".join(f"{item['name']} (item {item['item_id']})" for item in items)
        )
    return facts, "\n".join(lines)


def run_learned(
    catalog_from: list[Any], name: str, *, record: bool | str = False
) -> Outcome:
    """Request ``name`` handled by the agent learned from ``catalog_from``."""
    request = REQUESTS[name]
    db = load_db()
    before = copy.deepcopy(db)
    catalog = learn_tool_catalog(catalog_from, retail_tools(db), records=RECORDS)
    usage = Usage()
    with recorded(f"learned-{name}", record=record):
        facts, context = customer_context(catalog, request.user_id)
        interpreter = catalog.interpreter(chat_model(usage), facts)
        text = context + "\n\nThe customer wrote:\n" + "\n".join(
            f"- {turn}" for turn in request.turns
        )
        goal = interpreter.interpret(text, world_state=facts)
        result = catalog.agent(goal).invoke({})
    found = changes(before, db)
    return Outcome(
        name,
        "learned GOAP",
        usage.calls,
        usage.input_tokens,
        usage.output_tokens,
        usage.cost_usd,
        found,
        found == request.expected,
        {
            "goal": dict(goal.conditions),
            "status": result["status"],
            "plan": [a["name"] for a in (result.get("plan") or {}).get("actions", [])],
        },
    )


def compare(*, record: str | None = None) -> list[Outcome]:
    """Every request through both agents.

    ``record="all"`` calls the model for everything; ``"learned"`` only for
    the learned agent's goals, replaying the ReAct agent's recordings;
    ``"missing"`` only for what has no recording yet.
    """
    react: bool | str = "missing" if record == "missing" else record == "all"
    learned: bool | str = (
        "missing" if record == "missing" else record in ("all", "learned")
    )
    conversations = training_conversations(record=react)
    outcomes = []
    for name in REQUESTS:
        outcomes.append(run_react(name, record=react))
        outcomes.append(run_learned(conversations, name, record=learned))
    return outcomes


def table(outcomes: Sequence[Outcome]) -> str:
    """The comparison as a Markdown table, with totals per agent."""
    rows = [
        "| request | agent | model calls | input tokens | output tokens | cost (USD) | correct |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for o in outcomes:
        rows.append(
            f"| {o.request} | {o.agent} | {o.calls} | {o.input_tokens:,} | "
            f"{o.output_tokens:,} | {o.cost_usd:.4f} | {'yes' if o.correct else 'NO'} |"
        )
    for agent in dict.fromkeys(o.agent for o in outcomes):
        mine = [o for o in outcomes if o.agent == agent]
        rows.append(
            f"| **total** | **{agent}** | {sum(o.calls for o in mine)} | "
            f"{sum(o.input_tokens for o in mine):,} | "
            f"{sum(o.output_tokens for o in mine):,} | "
            f"{sum(o.cost_usd for o in mine):.4f} | "
            f"{sum(o.correct for o in mine)}/{len(mine)} |"
        )
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record",
        choices=("all", "learned", "missing"),
        help="call the model and record it: for everything, for the learned "
        "agent only, or for what has no recording yet",
    )
    args = parser.parse_args()
    outcomes = compare(record=args.record)
    print(table(outcomes))
    if args.record:
        SUMMARY.write_text(
            json.dumps([asdict(o) for o in outcomes], indent=2, sort_keys=True) + "\n"
        )


if __name__ == "__main__":
    main()
