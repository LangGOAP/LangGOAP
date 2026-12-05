"""Attaching a tracer keeps the configured strategy, under both drivers (#132).

``GoapPlanner`` hands its tracer to a strategy that has none, so search events
reach the graph's tracer (#63).  It used to do that by building a fresh
``AStarStrategy`` / ``TwoPhasePipelineStrategy``, which threw away a
subclass: its overridden ``plan`` was never called once any tracer was
attached.  And under ``ainvoke`` a strategy with ``aplan`` was never given the
tracer at all, so the same graph reported search events under ``invoke`` and
none under ``ainvoke``.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from langgoap import (
    ActionSpec,
    AnytimePlanningStrategy,
    AStarStrategy,
    GoalSpec,
    GoapGraph,
    MCTSStrategy,
    TwoPhasePipelineStrategy,
)
from langgoap.planner.mcts import MCTSExploration, MCTSTracingConfig
from langgoap.planner.repair import RepairStrategy
from langgoap.planner.strategy import LazyDecompositionStrategy
from langgoap.tracing import NullTracer

ACTIONS = [
    ActionSpec("fetch", {"fetched": False}, {"fetched": True}),
    ActionSpec("ship", {"fetched": True, "shipped": False}, {"shipped": True}),
]
GOAL = GoalSpec(conditions={"shipped": True})
START: dict[str, Any] = {"fetched": False, "shipped": False}

DRIVERS = ["sync", "async"]


class _SearchRecorder(NullTracer):
    """Counts completed searches."""

    def __init__(self) -> None:
        self.searches = 0

    def on_search_complete(self, *args: Any, **kwargs: Any) -> None:
        self.searches += 1

    async def aon_search_complete(self, *args: Any, **kwargs: Any) -> None:
        # MCTS's ``aplan`` reports through the async hooks under ``ainvoke``.
        self.searches += 1


def _graph(strategy: Any, tracer: Any) -> GoapGraph:
    # Search events are opt-in: ``record_expansions`` gates them.
    return GoapGraph(ACTIONS, strategy=strategy, tracer=tracer, record_expansions=True)


def _run(graph: GoapGraph, driver: str) -> Any:
    if driver == "sync":
        return graph.invoke(GOAL, dict(START))
    return asyncio.run(graph.ainvoke(GOAL, dict(START)))


class _CountingAStar(AStarStrategy):
    def __init__(self, calls: list[str], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls = calls

    def plan(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("plan")
        return super().plan(*args, **kwargs)


class _CountingPipeline(TwoPhasePipelineStrategy):
    def __init__(self, calls: list[str], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.calls = calls

    def plan(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("plan")
        return super().plan(*args, **kwargs)


class _AsyncAStar(_CountingAStar):
    """A strategy with ``aplan``: ``ainvoke`` must use it."""

    async def aplan(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("aplan")
        return self.plan(*args, **kwargs)


# ---------------------------------------------------------------------------
# A subclass's plan is still called once a tracer is attached
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strategy_cls", [_CountingAStar, _CountingPipeline])
@pytest.mark.parametrize("driver", DRIVERS)
def test_a_subclassed_strategy_still_plans_when_a_tracer_is_attached(
    driver: str, strategy_cls: type
) -> None:
    calls: list[str] = []
    tracer = _SearchRecorder()
    graph = _graph(strategy_cls(calls), tracer)

    result = _run(graph, driver)

    assert result.status == "goal_achieved"
    assert calls == ["plan"]
    assert tracer.searches >= 1


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_subclass_inside_a_wrapper_strategy_still_plans_with_a_tracer(
    driver: str,
) -> None:
    calls: list[str] = []
    tracer = _SearchRecorder()
    strategy = LazyDecompositionStrategy(lookahead=5, inner=_CountingAStar(calls))
    graph = _graph(strategy, tracer)

    result = _run(graph, driver)

    assert result.status == "goal_achieved"
    assert calls == ["plan"]
    assert tracer.searches >= 1


@pytest.mark.parametrize("with_tracer", [False, True])
@pytest.mark.parametrize("driver", DRIVERS)
def test_a_subclass_inside_the_anytime_strategy_still_plans(
    driver: str, with_tracer: bool
) -> None:
    """The anytime wrapper used to call A* directly, bypassing the subclass."""
    calls: list[str] = []
    tracer = _SearchRecorder() if with_tracer else None
    strategy = AnytimePlanningStrategy(1000.0, inner=_CountingAStar(calls))

    result = _run(_graph(strategy, tracer), driver)

    assert result.status == "goal_achieved"
    assert calls == ["plan"]
    if tracer is not None:
        assert tracer.searches >= 1


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_subclass_inside_the_repair_strategy_still_plans_on_a_replan(
    driver: str,
) -> None:
    """With no reusable prefix, repair used to return its own A* plan."""
    calls: list[str] = []

    def wire(ws: dict[str, Any]) -> None:
        raise RuntimeError("bank down")

    actions = [
        ActionSpec("wire", {"sent": False}, {"sent": True}, cost=1, execute=wire),
        ActionSpec("cheque", {"sent": False}, {"sent": True}, cost=5),
    ]
    strategy = RepairStrategy(inner=_CountingAStar(calls))
    graph = GoapGraph(actions, strategy=strategy, tracer=_SearchRecorder())
    goal = GoalSpec(conditions={"sent": True})

    if driver == "sync":
        result = graph.invoke(goal, {"sent": False})
    else:
        result = asyncio.run(graph.ainvoke(goal, {"sent": False}))

    assert result.status == "goal_achieved"
    assert calls == ["plan", "plan"]  # the first plan and the replan


# ---------------------------------------------------------------------------
# A strategy with aplan reports its search under ainvoke as under invoke
# ---------------------------------------------------------------------------


def test_a_strategy_with_aplan_reports_the_same_searches_under_both_drivers() -> None:
    sync_calls: list[str] = []
    async_calls: list[str] = []
    sync_tracer = _SearchRecorder()
    async_tracer = _SearchRecorder()

    _run(
        _graph(_AsyncAStar(sync_calls), sync_tracer),
        "sync",
    )
    _run(
        _graph(_AsyncAStar(async_calls), async_tracer),
        "async",
    )

    assert sync_calls == ["plan"]
    assert async_calls == ["aplan", "plan"]
    assert sync_tracer.searches >= 1
    assert async_tracer.searches == sync_tracer.searches


# ---------------------------------------------------------------------------
# Binding the tracer never changes the caller's strategy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("driver", DRIVERS)
def test_one_strategy_shared_by_two_graphs_reports_to_each_graphs_tracer(
    driver: str,
) -> None:
    calls: list[str] = []
    shared = _AsyncAStar(calls)
    first, second = _SearchRecorder(), _SearchRecorder()

    _run(_graph(shared, first), driver)
    after_first = first.searches
    _run(_graph(shared, second), driver)

    assert after_first >= 1
    assert first.searches == after_first  # the second graph did not report here
    assert second.searches == after_first
    assert shared._tracer is None  # the caller's object was not rebound


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_strategy_built_with_its_own_tracer_keeps_it(driver: str) -> None:
    calls: list[str] = []
    own, graphs = _SearchRecorder(), _SearchRecorder()
    strategy = _AsyncAStar(calls, tracer=own, record_expansions=True)

    _run(_graph(strategy, graphs), driver)

    assert own.searches >= 1
    assert graphs.searches == 0


# ---------------------------------------------------------------------------
# MCTS receives the graph's tracer too (#178)
# ---------------------------------------------------------------------------


def _mcts(**tracing: Any) -> MCTSStrategy:
    return MCTSStrategy(
        exploration=MCTSExploration(iterations=60, wall_clock_ms=5_000.0, seed=7),
        tracing=MCTSTracingConfig(**tracing),
    )


@pytest.mark.parametrize("driver", DRIVERS)
def test_mcts_reports_its_search_to_the_graphs_tracer(driver: str) -> None:
    tracer = _SearchRecorder()
    strategy = _mcts()

    result = _run(_graph(strategy, tracer), driver)

    assert result.status == "goal_achieved"
    assert tracer.searches >= 1
    assert strategy.tracing.tracer is None  # the caller's object was not rebound


@pytest.mark.parametrize("driver", DRIVERS)
def test_mcts_built_with_its_own_tracer_keeps_it(driver: str) -> None:
    own, graphs = _SearchRecorder(), _SearchRecorder()

    _run(_graph(_mcts(tracer=own, record_expansions=True), graphs), driver)

    assert own.searches >= 1
    assert graphs.searches == 0
