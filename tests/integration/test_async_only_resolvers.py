"""Async-only condition resolvers are never skipped (#170).

A resolver fills in a precondition no action produces.  Before this fix a
resolver with only ``aresolve`` was skipped with a warning under the sync
driver while ``ainvoke`` ran it, so the same graph planned from different
facts depending on the driver: here, ``ainvoke`` learns the customer passed
KYC and wires the money, while ``invoke`` never asks and mails a cheque.

The sync path now raises ``TypeError`` instead, the same rule #125 applied to
guards and sensors.  A resolver that raises still leaves its key unknown,
which is safe: an absent key never matches a precondition.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.conditions import ConditionStatus, FunctionalConditionResolver

GOAL = GoalSpec(conditions={"sent": True})
START: dict[str, Any] = {"sent": False}

DRIVERS = ["sync", "async"]
EXECUTORS = ["sequential", "parallel"]


def _payment_actions(ran: list[str]) -> list[ActionSpec]:
    """Wiring is cheap but needs KYC; a cheque is dearer and needs nothing."""
    return [
        ActionSpec(
            "wire_money",
            {"sent": False, "kyc_passed": True},
            {"sent": True},
            cost=1,
            execute=lambda ws: ran.append("wire_money"),
        ),
        ActionSpec(
            "mail_cheque",
            {"sent": False},
            {"sent": True},
            cost=5,
            execute=lambda ws: ran.append("mail_cheque"),
        ),
    ]


def _run(graph: GoapGraph, driver: str, world: dict[str, Any] | None = None) -> Any:
    world = dict(START if world is None else world)
    if driver == "sync":
        return graph.invoke(GOAL, world)
    return asyncio.run(graph.ainvoke(GOAL, world))


def _kyc_answer(key: str) -> ConditionStatus:
    """The KYC service's answer: the customer has passed."""
    return ConditionStatus.TRUE if key == "kyc_passed" else ConditionStatus.UNKNOWN


class _AsyncKyc:
    """A KYC resolver with only an async client."""

    name = "kyc"

    async def aresolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        return _kyc_answer(key)


class _Kyc(_AsyncKyc):
    """The same service with a sync client as well."""

    def resolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        return _kyc_answer(key)


class _KycDown:
    name = "kyc_down"

    def resolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        raise RuntimeError("kyc service down")

    async def aresolve(self, key: str, world_state: dict[str, Any]) -> ConditionStatus:
        raise RuntimeError("kyc service down")


# ---------------------------------------------------------------------------
# An async-only resolver feeds planning under ainvoke
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("executor", EXECUTORS)
def test_an_async_only_resolver_feeds_planning_under_ainvoke(executor: str) -> None:
    ran: list[str] = []
    graph = GoapGraph(_payment_actions(ran), resolvers=[_AsyncKyc()], executor=executor)

    result = _run(graph, "async")

    assert result.status == "goal_achieved"
    assert ran == ["wire_money"]
    assert result.world_state["kyc_passed"] is True


# ---------------------------------------------------------------------------
# ...and is refused, not skipped, under the sync driver
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("executor", EXECUTORS)
def test_an_async_only_resolver_under_invoke_raises_instead_of_planning_without_it(
    executor: str,
) -> None:
    ran: list[str] = []
    graph = GoapGraph(_payment_actions(ran), resolvers=[_AsyncKyc()], executor=executor)

    with pytest.raises(TypeError, match=r"Resolver 'kyc' is async-only"):
        _run(graph, "sync")

    assert ran == []


def test_an_async_only_resolver_under_the_sync_thread_api_raises() -> None:
    ran: list[str] = []
    graph = GoapGraph(_payment_actions(ran), resolvers=[_AsyncKyc()], goal=GOAL)

    with pytest.raises(TypeError, match=r"Resolver 'kyc' is async-only"):
        graph.start(dict(START), thread_id="t1")

    assert ran == []


def test_an_async_only_resolver_is_refused_even_when_its_key_is_already_known() -> None:
    """The refusal depends on the graph, not on what the world state holds."""
    ran: list[str] = []
    graph = GoapGraph(_payment_actions(ran), resolvers=[_AsyncKyc()])

    with pytest.raises(TypeError, match=r"Resolver 'kyc' is async-only"):
        _run(graph, "sync", {"sent": False, "kyc_passed": True})

    assert ran == []


async def _kyc_lookup(key: str, world_state: dict[str, Any]) -> ConditionStatus:
    return _kyc_answer(key)


def test_a_functional_resolver_around_a_coroutine_feeds_planning_under_ainvoke() -> (
    None
):
    ran: list[str] = []
    resolver = FunctionalConditionResolver("kyc", _kyc_lookup)
    graph = GoapGraph(_payment_actions(ran), resolvers=[resolver])

    result = _run(graph, "async")

    assert ran == ["wire_money"]
    assert result.world_state["kyc_passed"] is True


def test_a_functional_resolver_around_a_coroutine_under_invoke_raises() -> None:
    """Before #170 its resolve() raised, was logged, and a cheque was mailed."""
    ran: list[str] = []
    resolver = FunctionalConditionResolver("kyc", _kyc_lookup)
    graph = GoapGraph(_payment_actions(ran), resolvers=[resolver])

    with pytest.raises(TypeError, match=r"Resolver 'kyc' is async-only"):
        _run(graph, "sync")

    assert ran == []


# ---------------------------------------------------------------------------
# Both drivers plan from the same facts
# ---------------------------------------------------------------------------


def test_a_resolver_with_both_methods_gives_both_drivers_the_same_plan() -> None:
    ran_sync: list[str] = []
    ran_async: list[str] = []

    sync_result = _run(
        GoapGraph(_payment_actions(ran_sync), resolvers=[_Kyc()]), "sync"
    )
    async_result = _run(
        GoapGraph(_payment_actions(ran_async), resolvers=[_Kyc()]), "async"
    )

    assert ran_sync == ran_async == ["wire_money"]
    assert sync_result.status == async_result.status == "goal_achieved"
    assert sync_result.world_state == async_result.world_state


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_resolver_that_raises_leaves_its_key_unknown(driver: str) -> None:
    """Unknown is the safe outcome: the KYC-gated action is not planned."""
    ran: list[str] = []
    graph = GoapGraph(_payment_actions(ran), resolvers=[_KycDown()])

    result = _run(graph, driver)

    assert result.status == "goal_achieved"
    assert ran == ["mail_cheque"]
    assert "kyc_passed" not in result.world_state


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_resolver_that_raises_falls_through_to_the_next_resolver(
    driver: str,
) -> None:
    ran: list[str] = []
    graph = GoapGraph(_payment_actions(ran), resolvers=[_KycDown(), _Kyc()])

    result = _run(graph, driver)

    assert ran == ["wire_money"]
    assert result.world_state["kyc_passed"] is True
