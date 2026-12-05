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


# --------------------------------------------------------------------------- auto


def _counting(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count relaxed-task compilations, pruner builds and prune calls."""
    from langgoap.planner import heuristics, por

    counts = {"relaxed": 0, "pruner": 0, "prune": 0}
    compile_ = heuristics.RelaxedTask.compile.__func__  # type: ignore[attr-defined]
    build = por.StubbornSetPruner.build.__func__  # type: ignore[attr-defined]
    prune = por.StubbornSetPruner.prune

    def counted_compile(cls: Any, *a: Any, **k: Any) -> Any:
        counts["relaxed"] += 1
        return compile_(cls, *a, **k)

    def counted_build(cls: Any, *a: Any, **k: Any) -> Any:
        counts["pruner"] += 1
        return build(cls, *a, **k)

    def counted_prune(self: Any, *a: Any, **k: Any) -> Any:
        counts["prune"] += 1
        return prune(self, *a, **k)

    monkeypatch.setattr(heuristics.RelaxedTask, "compile", classmethod(counted_compile))
    monkeypatch.setattr(por.StubbornSetPruner, "build", classmethod(counted_build))
    monkeypatch.setattr(por.StubbornSetPruner, "prune", counted_prune)
    return counts


@pytest.mark.parametrize("weight", [1.0, 2.0])
def test_auto_runs_a_small_search_exactly_as_the_classic_search(
    monkeypatch: pytest.MonkeyPatch, weight: float
) -> None:
    """Below the escalation budget, ``"auto"`` builds no relaxed task and no
    pruner: the search, its plan and its node count are the goal-count A*
    the planner always ran, so easy domains pay nothing for #156."""
    from langgoap.planner.astar import plan
    from tests.benchmarks.conftest import branching, layered_distractors, linear_chain

    for actions, goal, start in (
        linear_chain(50),
        layered_distractors(20, 5, 6),
        branching(depth=4, fan_out=2),
        gripper(4),
        sussman_anomaly(),
    ):
        classic = plan(
            start,
            goal,
            actions,
            heuristic="goal_count",
            partial_order_reduction=False,
            weight=weight,
        )
        counts = _counting(monkeypatch)
        auto = plan(start, goal, actions, weight=weight)
        monkeypatch.undo()
        assert classic is not None and auto is not None
        assert auto.action_names == classic.action_names
        assert auto.metadata.nodes_explored == classic.metadata.nodes_explored
        assert counts == {"relaxed": 0, "pruner": 0, "prune": 0}


def test_auto_escalates_a_large_search_and_stays_optimal() -> None:
    from langgoap.planner.astar import AUTO_ESCALATE_AFTER, plan

    actions, goal, start = independent_chains(6, 4)
    classic = plan(
        start, goal, actions, heuristic="goal_count", partial_order_reduction=False
    )
    auto = plan(start, goal, actions)
    assert classic is not None and auto is not None
    assert classic.metadata.nodes_explored > AUTO_ESCALATE_AFTER
    assert auto.total_cost == classic.total_cost
    # The budget spent, then a reduced search of a few dozen nodes.
    assert auto.metadata.nodes_explored < AUTO_ESCALATE_AFTER + 100


def test_partial_order_reduction_turns_itself_off_when_it_prunes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every action interferes with every other, so stubborn sets keep every
    applicable action: after a probe the search stops paying for them, and
    the plan is still optimal."""
    from langgoap import ActionSpec, GoalSpec
    from langgoap.planner.astar import POR_PROBE_EXPANSIONS, plan

    n = 12
    # All actions write the shared "slot" key, so every pair interferes;
    # reaching the goal needs every flag, so the search is large.
    actions = [
        ActionSpec(f"a{i}", {}, {f"f{i}": True, "slot": i}, cost=1.0 + i / 100)
        for i in range(n)
    ]
    goal = GoalSpec({**{f"f{i}": True for i in range(n)}, "slot": 0})
    classic = plan(
        {}, goal, actions, heuristic="goal_count", partial_order_reduction=False
    )
    counts = _counting(monkeypatch)
    reduced = plan(
        {}, goal, actions, heuristic="goal_count", partial_order_reduction=True
    )
    assert classic is not None and reduced is not None
    assert classic.metadata.nodes_explored > 4 * POR_PROBE_EXPANSIONS
    assert reduced.total_cost == pytest.approx(classic.total_cost)
    assert 0 < counts["prune"] <= POR_PROBE_EXPANSIONS
