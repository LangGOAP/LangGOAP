"""End-to-end integration tests for planner heuristics and POR through GoapGraph (#156)."""

from __future__ import annotations

from typing import Any

import pytest

from langgoap import GoapGraph
from langgoap.planner.strategy import AnytimePlanningStrategy, AStarStrategy
from tests.benchmarks.classical_domains import (
    gripper,
    independent_chains,
    sussman_anomaly,
)


def _with_executors(actions: list[Any]) -> list[Any]:
    """Attach trivial declared-effect executors so actions run through GoapGraph."""
    return actions  # ActionSpec with execute=None applies declared effects


@pytest.mark.parametrize("heuristic", ["auto", "h_max", "lm_cut", "h_add", "h_ff"])
@pytest.mark.parametrize("por", [False, True])
def test_goap_graph_solves_sussman_anomaly_sync_and_async(
    driver: Any, heuristic: str, por: bool
) -> None:
    actions, goal, start = sussman_anomaly()
    graph = GoapGraph(
        _with_executors(actions),
        strategy=AStarStrategy(
            heuristic=heuristic,  # type: ignore[arg-type]
            partial_order_reduction=por,
        ),
    )
    result = driver.invoke(graph, goal, start.to_dict())
    assert result.succeeded
    assert result.world_state["on_a"] == "b"
    assert result.world_state["on_b"] == "c"
    assert result.world_state["on_c"] == "table"
    if heuristic in ("auto", "h_max", "lm_cut"):
        assert len(result.actions) == 6


def test_goap_graph_solves_7x5_chains_in_milliseconds(driver: Any) -> None:
    actions, goal, start = independent_chains(7, 5)
    graph = GoapGraph(
        actions,
        strategy=AStarStrategy(heuristic="lm_cut", partial_order_reduction=True),
    )
    result = driver.invoke(graph, goal, start.to_dict())
    assert result.succeeded
    assert len(result.actions) == 35
    assert result["plan"].metadata.nodes_explored <= 40


def test_goap_graph_anytime_solves_gripper(driver: Any) -> None:
    actions, goal, start = gripper(3)
    graph = GoapGraph(
        actions,
        strategy=AnytimePlanningStrategy(time_budget_ms=5_000),
    )
    result = driver.invoke(graph, goal, start.to_dict())
    assert result.succeeded
    assert all(result.world_state[f"ball_{i}"] == "room_b" for i in range(3))
