"""An event-driven order, end to end, on the API of issue #96.

A small delivery platform: the payment and the kitchen are waited for, the
kitchen may reject, a courier is dispatched, support approves a refund.  The
platform publishes events while actions run; the graph object routes them.
Nothing in the actions re-reads the platform: the sensor does.

The second half replays the incident scenario the published benchmark ran
(#168) without a model: seven orders, one thread each, and the same failure
kinds, so CI protects what the article claims.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel

from langgoap import ActionSpec, GoapGraph, NullTracer
from langgoap.tracing import current_thread_id
from tests.parity import Do, Notify, Resume, Start


class Platform:
    def __init__(self) -> None:
        self.orders: dict[str, dict[str, Any]] = {}
        self.listeners: list[Any] = []
        self.log: list[str] = []

    def place(self, order_id: str) -> None:
        self.orders[order_id] = {"paid": False, "kitchen": "idle", "courier": None}

    def publish(self, order_id: str, event: str) -> None:
        self.log.append(f"{order_id}:{event}")
        for listener in self.listeners:
            listener(order_id, event)

    def pay(self, order_id: str) -> None:
        self.orders[order_id]["paid"] = True
        self.publish(order_id, "payment.completed")

    def kitchen(self, order_id: str, status: str) -> None:
        self.orders[order_id]["kitchen"] = status
        self.publish(order_id, f"kitchen.{status}")

    def sense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        order = self.orders[world_state["order_id"]]
        return {
            "paid": order["paid"],
            "kitchen": order["kitchen"],
            "courier": order["courier"] is not None,
            "refunded": order.get("refunded", False),
        }


class Decisions(NullTracer):
    def __init__(self) -> None:
        self.by_thread: dict[str, list[str]] = {}

    def _note(self, text: str) -> None:
        self.by_thread.setdefault(str(current_thread_id()), []).append(text)

    def on_plan_complete(self, plan: Any, duration_ms: float) -> None:
        self._note("plan: " + " > ".join(a.name for a in plan.actions))

    def on_replan(
        self, reason: str, new_plan: Any, duration_ms: float | None = None
    ) -> None:
        assert duration_ms is not None
        self._note("replan: " + " > ".join(a.name for a in new_plan.actions))


def build(platform: Platform, tracer: Decisions) -> GoapGraph:
    def order_of(world_state: dict[str, Any]) -> dict[str, Any]:
        return platform.orders[world_state["order_id"]]

    def start_cooking(world_state: dict[str, Any]) -> None:
        # the kitchen starts as soon as it hears of the payment: an event inside an action
        platform.kitchen(world_state["order_id"], "cooking")

    def dispatch(world_state: dict[str, Any]) -> None:
        order_of(world_state)["courier"] = "c-1"

    def refund(world_state: dict[str, Any]) -> None:
        order_of(world_state)["refunded"] = True

    actions = [
        ActionSpec.wait("await_payment", {"paid": False}, {"paid": True}),
        ActionSpec(
            "send_to_kitchen",
            {"paid": True, "kitchen": "idle"},
            {"kitchen": "cooking"},
            execute=start_cooking,
        ),
        ActionSpec.wait("await_kitchen", {"kitchen": "cooking"}, {"kitchen": "ready"}),
        ActionSpec(
            "dispatch",
            {"kitchen": "ready"},
            {"courier": True, "settled": True},
            execute=dispatch,
        ),
        ActionSpec(
            "refund",
            {"kitchen": "rejected"},
            {"refunded": True, "settled": True},
            cost=10.0,
            execute=refund,
            require_human_approval=True,
        ),
    ]
    graph = GoapGraph(
        actions,
        goal={"settled": True},
        sensors=[
            platform.sense,
            lambda ws: {"settled": ws["courier"] or ws["refunded"]},
        ],
        effect_mode="observed",
        tracer=tracer,
        max_actions=20,
    )
    platform.listeners.append(lambda order_id, event: graph.notify(order_id, event))
    return graph


def test_two_orders_one_delivered_one_refunded() -> None:
    platform, tracer = Platform(), Decisions()
    graph = build(platform, tracer)
    for order_id in ("o-1", "o-2"):
        platform.place(order_id)
        graph.start({"order_id": order_id}, thread_id=order_id)
        assert graph.waiting(order_id)["action"] == "await_payment"  # type: ignore[index]

    platform.pay("o-1")  # wakes o-1; send_to_kitchen publishes kitchen.cooking mid-run
    assert graph.waiting("o-1")["action"] == "await_kitchen"  # type: ignore[index]
    assert graph.waiting("o-2")["action"] == "await_payment"  # type: ignore[index]

    platform.kitchen("o-1", "ready")
    assert graph.waiting("o-1") is None
    assert platform.orders["o-1"]["courier"] == "c-1"

    platform.pay("o-2")
    platform.kitchen("o-2", "rejected")
    waiting = graph.waiting("o-2")
    assert waiting is not None and waiting["type"] == "goap_action_approval"
    assert waiting["action"] == "refund"
    platform.publish("o-2", "noise")  # an event is not an answer
    assert graph.waiting("o-2")["type"] == "goap_action_approval"  # type: ignore[index]
    done = graph.resume(True, thread_id="o-2")
    assert done is not None and done["status"] == "goal_achieved"
    assert platform.orders["o-2"]["refunded"] is True

    assert tracer.by_thread["o-1"][0].startswith("plan: await_payment")
    assert any(
        line.startswith("replan:") and "refund" in line
        for line in tracer.by_thread["o-2"]
    )
    assert not any("refund" in line for line in tracer.by_thread["o-1"])


async def test_the_same_order_on_the_async_path() -> None:
    platform, tracer = Platform(), Decisions()
    graph = build(platform, tracer)
    platform.listeners.clear()  # events are delivered by hand on the async path
    platform.place("o-1")
    await graph.astart({"order_id": "o-1"}, thread_id="o-1")
    platform.pay("o-1")
    await graph.anotify("o-1")
    assert graph.waiting("o-1")["action"] == "await_kitchen"  # type: ignore[index]
    platform.kitchen("o-1", "ready")
    done = await graph.anotify("o-1")
    assert done is not None and done["status"] == "goal_achieved"


# ---------------------------------------------------------------------------
# The incident scenario (#168): seven orders, the failures of the article's
# benchmark, no model.  One thread per order; the outside world changes
# between steps and the platform's events are delivered with notify.
# ---------------------------------------------------------------------------


class Replacement(BaseModel):
    """What support approves when the kitchen fails: the dish to remake."""

    dish: str


class Incident:
    """The outside world of the incident: payment gateway, kitchen, couriers, roads.

    Every side effect is counted, so the test can assert none is repeated.
    """

    def __init__(self) -> None:
        self.orders: dict[str, dict[str, Any]] = {}
        self.gateway = "up"
        self.charges: Counter[str] = Counter()
        self.tickets: Counter[str] = Counter()
        self.replacements: dict[str, str] = {}
        self.couriers: Counter[str] = Counter()
        self.reroutes: Counter[str] = Counter()
        self.outage_on_charge: set[str] = set()
        self.courier_lost_on: set[str] = set()

    def place(self, order_id: str) -> None:
        self.orders[order_id] = {
            "paid": False,
            "kitchen": "idle",
            "courier": "none",
            "route": "open",
            "delivered": False,
        }

    def sense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        order = self.orders[world_state["order_id"]]
        return {**order, "gateway": self.gateway}

    # -- actions ---------------------------------------------------------
    def charge(self, ws: dict[str, Any]) -> None:
        order_id = ws["order_id"]
        if order_id in self.outage_on_charge:
            self.outage_on_charge.discard(order_id)
            self.gateway = "down"
            raise ConnectionError("payment gateway unavailable")
        self.charges[order_id] += 1
        self.orders[order_id]["paid"] = True

    def send_to_kitchen(self, ws: dict[str, Any]) -> None:
        self.tickets[ws["order_id"]] += 1
        self.orders[ws["order_id"]]["kitchen"] = "cooking"

    def remake(self, ws: dict[str, Any]) -> None:
        order_id = ws["order_id"]
        self.replacements[order_id] = ws["replacement"]["dish"]
        self.tickets[order_id] += 1
        self.orders[order_id]["kitchen"] = "cooking"

    def dispatch(self, ws: dict[str, Any]) -> None:
        self.couriers[ws["order_id"]] += 1
        self.orders[ws["order_id"]]["courier"] = "assigned"

    def reroute(self, ws: dict[str, Any]) -> None:
        self.reroutes[ws["order_id"]] += 1
        self.orders[ws["order_id"]]["route"] = "open"

    def deliver(self, ws: dict[str, Any]) -> None:
        order_id = ws["order_id"]
        if order_id in self.courier_lost_on:
            self.courier_lost_on.discard(order_id)
            self.orders[order_id]["courier"] = "lost"
            return
        self.orders[order_id]["delivered"] = True

    # -- the world changes ---------------------------------------------
    def kitchen(self, order_id: str, status: str) -> None:
        self.orders[order_id]["kitchen"] = status

    def close_road(self, order_id: str) -> None:
        self.orders[order_id]["route"] = "closed"

    def restore_gateway(self) -> None:
        self.gateway = "up"


def build_incident(world: Incident) -> GoapGraph:
    actions = [
        ActionSpec(
            "charge_card",
            {"paid": False, "gateway": "up"},
            {"paid": True},
            execute=world.charge,
            max_retries=2,  # a gateway outage is transient
        ),
        ActionSpec.wait("await_gateway", {"gateway": "down"}, {"gateway": "up"}),
        ActionSpec(
            "send_to_kitchen",
            {"paid": True, "kitchen": "idle"},
            {"kitchen": "cooking"},
            execute=world.send_to_kitchen,
        ),
        ActionSpec.wait("await_kitchen", {"kitchen": "cooking"}, {"kitchen": "ready"}),
        ActionSpec(
            "remake_order",
            {"kitchen": "failed"},
            {"kitchen": "cooking"},
            execute=world.remake,
            require_human_approval=Replacement,
            human_input_key="replacement",
        ),
        ActionSpec(
            "dispatch_courier",
            {"kitchen": "ready", "courier": "none"},
            {"courier": "assigned"},
            execute=world.dispatch,
        ),
        ActionSpec(
            "reassign_courier",
            {"courier": "lost"},
            {"courier": "assigned"},
            execute=world.dispatch,
        ),
        ActionSpec(
            "reroute",
            {"route": "closed"},
            {"route": "open"},
            cost=2.0,
            execute=world.reroute,
        ),
        ActionSpec(
            "deliver",
            {"courier": "assigned", "route": "open"},
            {"delivered": True},
            execute=world.deliver,
        ),
    ]
    return GoapGraph(
        actions,
        goal={"delivered": True},
        sensors=[world.sense],
        effect_mode="observed",
        # Road reports matter to every step: a closure is seen after any action.
        always_observe=("route",),
        checkpointer=InMemorySaver(),
        max_actions=30,
    )


ORDERS = [f"o-{n}" for n in range(1, 8)]


def _incident_steps(world: Incident, graph: GoapGraph) -> list[Any]:
    """The incident's timeline: seven orders and seven injected failures."""
    world.outage_on_charge.add("o-1")  # 1. payment gateway outage
    world.courier_lost_on.update({"o-4", "o-6"})  # 4., 6. courier lost

    steps: list[Any] = []
    for order_id in ORDERS:
        steps += [
            Do(lambda o=order_id: world.place(o)),
            Start({"order_id": order_id}, thread_id=order_id),
        ]

    def broadcast() -> list[Any]:
        # 7. weather: every waiting thread looks again (notify_all, #166).
        return [Notify("weather.storm", thread_id=o) for o in ORDERS]

    steps += [
        Do(world.restore_gateway),
        Notify("payment.gateway_up", thread_id="o-1"),
        *broadcast(),
        # 2. the kitchen fails o-2: support approves a replacement dish
        Do(lambda: world.kitchen("o-2", "failed")),
        Notify("kitchen.failed", thread_id="o-2"),
        Resume({"dish": "margherita"}, thread_id="o-2"),
        # 3. o-3's kitchen is slow: an event, nothing changed yet
        Notify("kitchen.slow", thread_id="o-3"),
        # 5. the road to o-5 closes while it cooks
        Do(lambda: world.close_road("o-5")),
    ]
    for order_id in ORDERS:
        steps += [
            Do(lambda o=order_id: world.kitchen(o, "ready")),
            Notify("kitchen.ready", thread_id=order_id),
        ]
    return steps


def test_the_incident_delivers_every_order_once(driver: Any) -> None:
    world = Incident()
    graph = build_incident(world)

    driver.run(graph, _incident_steps(world, graph))

    finals = {
        o: graph.compiled.get_state({"configurable": {"thread_id": o}}).values
        for o in ORDERS
    }
    for order_id, state in finals.items():
        assert state["status"] == "goal_achieved", (
            order_id,
            state.get("replan_reason"),
        )
        assert "max_replans_exceeded" not in str(state.get("replan_reason"))
        assert graph.waiting(order_id) is None
    assert all(world.orders[o]["delivered"] for o in ORDERS)

    # No side effect ran twice, and each failure cost exactly its remedy.
    assert world.charges == Counter({o: 1 for o in ORDERS})
    assert world.tickets == Counter({**{o: 1 for o in ORDERS}, "o-2": 2})
    assert world.replacements == {"o-2": "margherita"}
    assert world.couriers == Counter({**{o: 1 for o in ORDERS}, "o-4": 2, "o-6": 2})
    assert world.reroutes == Counter({"o-5": 1})

    # One re-plan per injected failure, of the kind it is; a slow kitchen and
    # the weather broadcast change nothing a plan depends on, so cost none.
    by_kind = {o: dict(finals[o].get("replan_counts_by_kind") or {}) for o in ORDERS}
    assert by_kind == {
        "o-1": {"failure": 1},  # the charge raised during the outage
        "o-2": {"unfavourable_deviation": 1},  # kitchen failed -> remake
        "o-3": {},  # slow kitchen: the wait keeps waiting
        "o-4": {"unfavourable_deviation": 1},  # courier lost -> reassign
        "o-5": {"unfavourable_deviation": 1},  # road closed -> reroute
        "o-6": {"unfavourable_deviation": 1},  # courier lost -> reassign
        "o-7": {},
    }
