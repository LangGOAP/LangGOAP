"""Costs read the world state; sensors read the world (#139).

A cost function that calls a live service during search is asked at every
evaluation, forces the heuristic to zero, and makes the plan depend on what
the service said mid-search, so it cannot be reproduced from the checkpoint.
The pattern is a sensor that writes the reading into the world state and a
cost that reads it and declares ``cost_keys``.  The graph warns about an
undeclared callable cost, and ``strict_costs=True`` enforces the pattern.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from langgoap import ActionSpec, FunctionalSensor, GoalSpec, GoapGraph

GOAL = GoalSpec(conditions={"delivered": True})


class _Traffic:
    """A live service: its answer changes between calls."""

    def __init__(self, delay: float = 0.0) -> None:
        self.delay = delay
        self.calls = 0

    def get_traffic(self) -> float:
        self.calls += 1
        return self.delay + self.calls  # never the same twice


def _routes(highway_cost: Any, *, cost_keys: Any = None) -> list[ActionSpec]:
    return [
        ActionSpec(
            name="highway",
            effects={"delivered": True},
            cost=highway_cost,
            cost_keys=cost_keys,
            execute=lambda ws: {"delivered": True},
        ),
        ActionSpec(
            name="back_roads",
            effects={"delivered": True},
            cost=5.0,
            execute=lambda ws: {"delivered": True},
        ),
    ]


# --------------------------------------------------------------------------- the pattern


@pytest.mark.parametrize(("delay", "route"), [(0.0, "highway"), (9.0, "back_roads")])
def test_a_sensor_reads_the_world_and_the_cost_reads_the_state(
    driver: Any, delay: float, route: str
) -> None:
    traffic = _Traffic(delay)
    sensor = FunctionalSensor("traffic", lambda ws: {"route_delay": traffic.delay})
    actions = _routes(
        lambda ws: 1.0 + ws.get("route_delay", 0.0), cost_keys=("route_delay",)
    )

    graph = GoapGraph(actions, sensors=[sensor], strict_costs=True)
    result = driver.invoke(graph, GOAL, {})

    assert result.status == "goal_achieved"
    assert result.actions == [route]


# --------------------------------------------------------------------------- warning


def test_an_undeclared_callable_cost_is_named_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    def live_cost(ws: Any) -> float:
        return 1.0

    action = _routes(live_cost)[0]
    # A distinct name, so another test's warning for "highway" doesn't hide it.
    action = ActionSpec(
        name="calls_traffic_api", effects=action.effects, cost=live_cost
    )

    with caplog.at_level(logging.WARNING, logger="langgoap"):
        GoapGraph([action])
        GoapGraph([action])

    warnings = [r for r in caplog.records if "calls_traffic_api" in r.getMessage()]
    assert len(warnings) == 1
    message = warnings[0].getMessage()
    assert "cost_keys" in message and "sensor" in message


def test_declared_and_static_costs_are_not_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="langgoap"):
        GoapGraph(_routes(lambda ws: 1.0, cost_keys=()))
        GoapGraph(_routes(2.0))

    assert not [r for r in caplog.records if "cost_keys" in r.getMessage()]


# --------------------------------------------------------------------------- strict


def test_strict_costs_refuses_an_undeclared_callable_cost() -> None:
    with pytest.raises(ValueError, match="highway"):
        GoapGraph(_routes(lambda ws: 1.0), strict_costs=True)


def test_strict_costs_fails_a_cost_that_calls_a_live_service(driver: Any) -> None:
    from langgoap.planner.costs import NondeterministicCostError

    traffic = _Traffic()
    # Declares cost_keys, but still asks the service: the answer changes.
    actions = _routes(lambda ws: traffic.get_traffic(), cost_keys=())
    graph = GoapGraph(actions, strict_costs=True)

    with pytest.raises(NondeterministicCostError, match="highway"):
        driver.invoke(graph, GOAL, {})


def test_strict_costs_gives_cost_functions_a_read_only_state(driver: Any) -> None:
    def scribbles(ws: Any) -> float:
        ws["seen"] = True  # a cost must not change the state it is given
        return 1.0

    graph = GoapGraph(_routes(scribbles, cost_keys=()), strict_costs=True)

    with pytest.raises(TypeError):
        driver.invoke(graph, GOAL, {})


def test_without_strict_costs_a_live_cost_still_plans(driver: Any) -> None:
    traffic = _Traffic()
    graph = GoapGraph(_routes(lambda ws: traffic.get_traffic(), cost_keys=()))

    assert driver.invoke(graph, GOAL, {}).status == "goal_achieved"
