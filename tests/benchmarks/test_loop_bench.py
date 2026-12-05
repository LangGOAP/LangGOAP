"""End-to-end GOAP loop benchmarks.

Measures GoapGraph.invoke() — the complete plan→execute→observe cycle
including LangGraph node dispatch, state merging, and Command routing.

These are integration-level benchmarks: they show the overhead that users
actually experience, not just the planner in isolation.  LangGraph's own
graph compilation and state machinery is included in every measurement.

Scenarios
---------
Short plan (3 steps)   — baseline overhead per loop iteration
Long plan  (10 steps)  — checks executor + observer scaling with plan length
MultiGoal sequential   — 2, 4 sub-goals in order
MultiGoal any          — picks cheapest from 3 alternatives

All actions execute synchronously (no real I/O) by leaving execute=None,
which applies effects directly and returns ActionResult(success=True).
"""

from __future__ import annotations

import pytest

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.graph.builder import GoapGraph

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _chain_graph(n: int) -> tuple[GoapGraph, GoalSpec, dict]:
    """Return (graph, goal, world_state) for an n-step linear chain."""
    actions = [
        ActionSpec(
            name=f"step_{i}",
            preconditions={f"step_{i - 1}": True} if i > 0 else {},
            effects={f"step_{i}": True},
            cost=1.0,
        )
        for i in range(n)
    ]
    goal = GoalSpec(conditions={f"step_{n - 1}": True})
    return GoapGraph(actions=actions), goal, {}


# ---------------------------------------------------------------------------
# Single GoalSpec — baseline loop overhead
# ---------------------------------------------------------------------------


def test_bench_loop_3_steps(benchmark: object) -> None:
    """Full GoapGraph.invoke() for a 3-step linear plan."""
    graph, goal, ws = _chain_graph(3)
    result = benchmark(graph.invoke, goal=goal, world_state=ws)  # type: ignore[call-arg]
    assert result["status"] == "goal_achieved"


def test_bench_loop_10_steps(benchmark: object) -> None:
    """Full GoapGraph.invoke() for a 10-step linear plan."""
    graph, goal, ws = _chain_graph(10)
    result = benchmark(graph.invoke, goal=goal, world_state=ws)  # type: ignore[call-arg]
    assert result["status"] == "goal_achieved"


def test_bench_loop_20_steps(benchmark: object) -> None:
    """Full GoapGraph.invoke() for a 20-step linear plan."""
    graph, goal, ws = _chain_graph(20)
    result = benchmark(graph.invoke, goal=goal, world_state=ws)  # type: ignore[call-arg]
    assert result["status"] == "goal_achieved"


@pytest.mark.parametrize("steps", [60, 120])
def test_bench_loop_long(benchmark: object, steps: int) -> None:
    """Full GoapGraph.invoke() for a long linear plan.

    Every node rehydrates the state; anything rebuilt per node that grows
    with the plan or the history makes the run quadratic, and this is where
    it shows.
    """
    graph, goal, ws = _chain_graph(steps)
    result = benchmark(graph.invoke, goal=goal, world_state=ws)  # type: ignore[call-arg]
    assert result["status"] == "goal_achieved"


# ---------------------------------------------------------------------------
# MultiGoal sequential — sub-goal chaining overhead
# ---------------------------------------------------------------------------


def _sequential_multi_goal(n_subgoals: int) -> tuple[GoapGraph, object, dict]:
    """Return (graph, MultiGoal, world_state) for n sequential sub-goals.

    Each sub-goal is a 2-step chain independent of the others.
    """
    from langgoap.goals import MultiGoal

    all_actions: list[ActionSpec] = []
    sub_goals: list[GoalSpec] = []

    for g in range(n_subgoals):
        a0 = ActionSpec(
            name=f"sg{g}_step0",
            preconditions={},
            effects={f"sg{g}_ready": True},
            cost=1.0,
        )
        a1 = ActionSpec(
            name=f"sg{g}_step1",
            preconditions={f"sg{g}_ready": True},
            effects={f"sg{g}_done": True},
            cost=1.0,
        )
        all_actions.extend([a0, a1])
        sub_goals.append(GoalSpec(conditions={f"sg{g}_done": True}))

    goal = MultiGoal(goals=tuple(sub_goals), mode="sequential")
    return GoapGraph(actions=all_actions), goal, {}


@pytest.mark.parametrize("n", [2, 4])
def test_bench_loop_multigoal_sequential(benchmark: object, n: int) -> None:
    """GoapGraph.invoke() for a sequential MultiGoal with n 2-step sub-goals."""
    graph, goal, ws = _sequential_multi_goal(n)
    result = benchmark(graph.invoke, goal=goal, world_state=ws)  # type: ignore[call-arg]
    assert result["status"] == "goal_achieved"


# ---------------------------------------------------------------------------
# MultiGoal any — cheapest-pick selection overhead
# ---------------------------------------------------------------------------


def test_bench_loop_multigoal_any(benchmark: object) -> None:
    """GoapGraph.invoke() for any-mode MultiGoal with 3 alternatives.

    Sub-goal 0 is cheapest (1 step); sub-goals 1 and 2 require 2 steps.
    The planner must enumerate all three and commit to sub-goal 0.
    """
    from langgoap.goals import MultiGoal

    actions = [
        # sub-goal 0 — 1 step, cheapest
        ActionSpec(
            name="quick", preconditions={}, effects={"quick_done": True}, cost=1.0
        ),
        # sub-goal 1 — 2 steps
        ActionSpec(
            name="slow_a", preconditions={}, effects={"slow_ready": True}, cost=1.0
        ),
        ActionSpec(
            name="slow_b",
            preconditions={"slow_ready": True},
            effects={"slow_done": True},
            cost=1.0,
        ),
        # sub-goal 2 — 2 steps
        ActionSpec(
            name="alt_a", preconditions={}, effects={"alt_ready": True}, cost=1.0
        ),
        ActionSpec(
            name="alt_b",
            preconditions={"alt_ready": True},
            effects={"alt_done": True},
            cost=1.0,
        ),
    ]
    goal = MultiGoal(
        goals=(
            GoalSpec(conditions={"quick_done": True}),
            GoalSpec(conditions={"slow_done": True}),
            GoalSpec(conditions={"alt_done": True}),
        ),
        mode="any",
    )
    graph = GoapGraph(actions=actions)
    result = benchmark(graph.invoke, goal=goal, world_state={})  # type: ignore[call-arg]
    assert result["status"] == "goal_achieved"
    assert result["world_state"].get("quick_done") is True


# ---------------------------------------------------------------------------
# Checkpointed runs: the recorded steps behind at-most-once actions (#141)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("checkpointed", [False, True])
def test_bench_loop_10_steps_checkpointed(
    benchmark: object, checkpointed: bool
) -> None:
    """A 10-step plan with and without a checkpointer.

    With one, each action records its admission (guards, ``on_action_start``,
    the intent) as a LangGraph task, so a resume does not repeat it.  Without
    one nothing is recorded.  The difference is the per-action cost of that
    record on trivial actions.
    """
    from itertools import count

    from langgraph.checkpoint.memory import InMemorySaver

    graph, goal, ws = _chain_graph(10)
    compiled = graph.compile(checkpointer=InMemorySaver() if checkpointed else None)
    threads = count()

    def run() -> dict:
        config = {"configurable": {"thread_id": f"t{next(threads)}"}}
        return compiled.invoke(graph.initial_state(goal, ws), config)

    result = benchmark(run)  # type: ignore[operator]
    assert result["status"] == "goal_achieved"


# ---------------------------------------------------------------------------
# Strategy dispatch in the planner node, on both drivers (#146)
# ---------------------------------------------------------------------------


class _AsyncAStar:
    """A user strategy with ``aplan``: what ``ainvoke`` awaits instead of ``plan``."""

    def plan(self, start, goal, actions, **kwargs):  # type: ignore[no-untyped-def]
        from langgoap.planner.astar import plan

        return plan(start, goal, actions, **kwargs)

    async def aplan(self, start, goal, actions, **kwargs):  # type: ignore[no-untyped-def]
        return self.plan(start, goal, actions, **kwargs)


def _strategy(name: str) -> object:
    from langgoap.planner.repair import RepairStrategy
    from langgoap.planner.router import RuleBasedClassifier, StrategyRouter
    from langgoap.planner.strategy import AStarStrategy

    if name == "default":
        return None
    if name == "astar":
        return AStarStrategy()
    if name == "router":
        return StrategyRouter(
            strategies={"astar": AStarStrategy()}, classifier=RuleBasedClassifier()
        )
    if name == "repair":
        return RepairStrategy()
    return _AsyncAStar()


@pytest.mark.parametrize("driver", ["sync", "async"])
@pytest.mark.parametrize("strategy", ["default", "astar", "router", "repair", "aplan"])
def test_bench_loop_strategy_dispatch(
    benchmark: object, strategy: str, driver: str
) -> None:
    """A 10-step plan under each kind of strategy, with ``invoke`` and ``ainvoke``.

    The planner node runs the strategy once per planning round; the
    difference from ``default`` is the cost of dispatching to a configured
    strategy (and, for ``aplan`` under ``ainvoke``, of awaiting it).
    """
    import asyncio

    graph, goal, ws = _chain_graph(10)
    graph = GoapGraph(actions=graph.actions, strategy=_strategy(strategy))  # type: ignore[arg-type]
    if driver == "sync":
        result = benchmark(graph.invoke, goal=goal, world_state=ws)  # type: ignore[operator]
    else:
        loop = asyncio.new_event_loop()
        try:

            def run() -> dict:
                return loop.run_until_complete(graph.ainvoke(goal, ws))

            result = benchmark(run)  # type: ignore[operator]
        finally:
            loop.close()
    assert result["status"] == "goal_achieved"


@pytest.mark.parametrize("driver", ["sync", "async"])
@pytest.mark.parametrize("strategy", ["default", "astar", "router", "repair", "aplan"])
def test_bench_planner_node_dispatch(
    benchmark: object, strategy: str, driver: str
) -> None:
    """One planner-node pass (``GoapPlanner.__call__`` / ``acall``), no graph.

    Isolates the node's own overhead from LangGraph's: sensors and resolvers
    are absent, so what is measured is rehydration, the hooks, the strategy
    dispatch and a 10-step A* search.
    """
    import asyncio

    from langgoap.graph.nodes.planner import GoapPlanner

    graph, goal, ws = _chain_graph(10)
    node = GoapPlanner(graph.actions, strategy=_strategy(strategy))  # type: ignore[arg-type]
    state = graph.initial_state(goal, ws)
    if driver == "sync":
        update = benchmark(node, state)  # type: ignore[operator]
    else:
        loop = asyncio.new_event_loop()
        try:

            def run() -> dict:
                return loop.run_until_complete(node.acall(state))

            update = benchmark(run)  # type: ignore[operator]
        finally:
            loop.close()
    assert update["status"] == "executing"
