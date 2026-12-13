"""Planning strategies are step functions; the planner node has no thread bridge (#146).

A strategy that needs I/O (an ``aplan`` that awaits, a tracer's async search
hooks, a wrapped strategy's own I/O) yields it, and the planner node's sync or
async driver answers it.  Under ``ainvoke`` the whole planning pass runs on
the event loop: no worker thread, no ``run_coroutine_threadsafe``.  Wrappers
(router, lazy decomposition, repair, anytime) forward what the strategy they
wrap yields, so ``ainvoke`` awaits the ``aplan`` of a strategy inside a
router, and MCTS reports each expansion to the async hooks as it happens.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time
from typing import Any, Callable

import pytest

from langgoap import (
    ActionSpec,
    AnytimePlanningStrategy,
    AStarStrategy,
    GoalSpec,
    GoapGraph,
    MCTSStrategy,
    StrategyRouter,
)
from langgoap.planner.astar import plan as astar_plan
from langgoap.planner.mcts import (
    HeuristicRollout,
    MCTSExploration,
    MCTSReuseConfig,
    MCTSTracingConfig,
)
from langgoap.planner.repair import RepairStrategy
from langgoap.planner.steps import SteppedStrategy, strategy_steps
from langgoap.planner.strategy import LazyDecompositionStrategy
from langgoap.state import PlanningState
from langgoap.stuck import StuckHandlerResult
from tests.parity import DRIVERS, Driver


def _chain() -> tuple[list[ActionSpec], dict[str, Any], GoalSpec]:
    actions = [
        ActionSpec("fetch", {"fetched": False}, {"fetched": True}),
        ActionSpec("pack", {"fetched": True, "packed": False}, {"packed": True}),
        ActionSpec("ship", {"packed": True, "shipped": False}, {"shipped": True}),
    ]
    start = {"fetched": False, "packed": False, "shipped": False}
    return actions, start, GoalSpec(conditions={"shipped": True})


class _Recorded:
    """A user strategy with both entry points; each records that it ran."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.threads: list[int] = []

    def plan(
        self,
        start: Any,
        goal: Any,
        actions: Any,
        *,
        blacklisted_actions: Any = None,
        **repair: Any,
    ) -> Any:
        self.calls.append("plan")
        self.threads.append(threading.get_ident())
        return astar_plan(start, goal, actions, blacklisted_actions=blacklisted_actions)

    async def aplan(
        self,
        start: Any,
        goal: Any,
        actions: Any,
        *,
        blacklisted_actions: Any = None,
        **repair: Any,
    ) -> Any:
        await asyncio.sleep(0)
        self.calls.append("aplan")
        self.threads.append(threading.get_ident())
        return astar_plan(start, goal, actions, blacklisted_actions=blacklisted_actions)


class _PlainPlan:
    """A user strategy with only ``plan``."""

    def __init__(self) -> None:
        self.threads: list[int] = []

    def plan(self, start: Any, goal: Any, actions: Any, **kwargs: Any) -> Any:
        self.threads.append(threading.get_ident())
        return astar_plan(
            start, goal, actions, blacklisted_actions=kwargs.get("blacklisted_actions")
        )


class _AsyncOnlyLicense:
    """An async-only stuck handler: it used to force the core into a thread."""

    name = "license"

    def __init__(self) -> None:
        self.threads: list[int] = []

    async def ahandle_stuck(self, state: Any, reason: Any) -> StuckHandlerResult:
        await asyncio.sleep(0)
        self.threads.append(threading.get_ident())
        return StuckHandlerResult.replan(
            handler_name=self.name, message="ok", state_updates={"licensed": True}
        )


# --------------------------------------------------------------------------- no bridge


async def test_ainvoke_plans_on_the_event_loop_thread() -> None:
    """Strategy and stuck handler run on the loop's thread, never a worker."""
    strategy = _PlainPlan()
    handler = _AsyncOnlyLicense()
    publish = ActionSpec("publish", {"licensed": True}, {"published": True})
    graph = GoapGraph([publish], strategy=strategy, stuck_handlers=[handler])

    result = await graph.ainvoke(
        GoalSpec(conditions={"published": True}), {"licensed": False}
    )

    assert result.status == "goal_achieved"
    loop_thread = threading.get_ident()
    assert strategy.threads and set(strategy.threads) == {loop_thread}
    assert handler.threads == [loop_thread]


async def test_ainvoke_awaits_aplan_on_the_event_loop_thread() -> None:
    strategy = _Recorded()
    actions, start, goal = _chain()

    result = await GoapGraph(actions, strategy=strategy).ainvoke(goal, start)

    assert result.status == "goal_achieved"
    assert strategy.calls == ["aplan"]
    assert set(strategy.threads) == {threading.get_ident()}


# --------------------------------------------------------------------------- wrappers


WRAPPERS: dict[str, Callable[[Any], Any]] = {
    "router": lambda inner: StrategyRouter(
        strategies={"inner": inner}, classifier=lambda features: "inner"
    ),
    "lazy": lambda inner: LazyDecompositionStrategy(lookahead=5, inner=inner),
    "repair": lambda inner: RepairStrategy(inner),
    "nested": lambda inner: StrategyRouter(
        strategies={"inner": RepairStrategy(LazyDecompositionStrategy(inner=inner))},
        classifier=lambda features: "inner",
    ),
}


@pytest.mark.parametrize("wrapper", sorted(WRAPPERS))
@pytest.mark.parametrize("driver", DRIVERS)
def test_a_wrapper_runs_the_entry_point_of_the_strategy_it_wraps(
    wrapper: str, driver: str
) -> None:
    """``invoke`` calls the wrapped ``plan``; ``ainvoke`` awaits its ``aplan``."""
    inner = _Recorded()
    actions, start, goal = _chain()
    graph = GoapGraph(actions, strategy=WRAPPERS[wrapper](inner))

    result = Driver(driver).invoke(graph, goal, start)

    assert result.status == "goal_achieved"
    expected = "plan" if driver == "sync" else "aplan"
    assert inner.calls and set(inner.calls) == {expected}


class _MyAStar(AStarStrategy):
    """An A* subclass with ``aplan``: the anytime budget keeps it (#132)."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def plan(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("plan")
        return super().plan(*args, **kwargs)

    async def aplan(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append("aplan")
        return super().plan(*args, **kwargs)


@pytest.mark.parametrize("driver", DRIVERS)
def test_an_anytime_budget_runs_the_entry_point_of_its_inner_astar(
    driver: str,
) -> None:
    inner = _MyAStar()
    actions, start, goal = _chain()
    graph = GoapGraph(
        actions, strategy=AnytimePlanningStrategy(time_budget_ms=10_000, inner=inner)
    )

    result = Driver(driver).invoke(graph, goal, start)

    assert result.status == "goal_achieved"
    assert set(inner.calls) == {"plan" if driver == "sync" else "aplan"}


class _OverridesPlan(StrategyRouter):
    """A router subclass that overrides ``plan``: both drivers must call it."""

    def plan(self, *args: Any, **kwargs: Any) -> Any:
        self.overridden = getattr(self, "overridden", 0) + 1
        return super().plan(*args, **kwargs)


@pytest.mark.parametrize("driver", DRIVERS)
def test_an_overridden_plan_on_a_stepped_strategy_is_still_called(
    driver: str,
) -> None:
    actions, start, goal = _chain()
    router = _OverridesPlan(
        strategies={"astar": AStarStrategy()}, classifier=lambda features: "astar"
    )

    result = Driver(driver).invoke(GoapGraph(actions, strategy=router), goal, start)

    assert result.status == "goal_achieved"
    assert router.overridden == 1


# --------------------------------------------------------------------------- MCTS


class _CountingRollout:
    """Records each rollout in the shared log, then rolls out heuristically."""

    def __init__(self, log: list[str]) -> None:
        self._log = log
        self._inner = HeuristicRollout(max_depth=4)

    def rollout(
        self, *, state: PlanningState, goal: GoalSpec, actions: list[ActionSpec]
    ) -> float:
        self._log.append("rollout")
        return self._inner.rollout(state=state, goal=goal, actions=actions)


class _ExpansionLog:
    """A tracer with both hook prefixes, writing into the shared log."""

    def __init__(self, log: list[str]) -> None:
        self._log = log

    def on_search_expand(self, *args: Any) -> None:
        self._log.append("expand")

    async def aon_search_expand(self, *args: Any) -> None:
        await asyncio.sleep(0)
        self._log.append("expand")

    def on_search_complete(self, *args: Any) -> None:
        self._log.append("complete")

    async def aon_search_complete(self, *args: Any) -> None:
        self._log.append("complete")


@pytest.mark.parametrize("driver", DRIVERS)
def test_mcts_reports_each_expansion_as_it_happens(driver: str) -> None:
    """Under both drivers an expansion is reported before the next rollout."""
    log: list[str] = []
    strategy = MCTSStrategy(
        exploration=MCTSExploration(iterations=12, wall_clock_ms=0.0, seed=3),
        tracing=MCTSTracingConfig(tracer=_ExpansionLog(log), record_expansions=True),
        rollout_policy=_CountingRollout(log),
    )
    actions, start, goal = _chain()
    planning_state = PlanningState.from_dict(start)

    if driver == "sync":
        plan = strategy.plan(planning_state, goal, actions)
    else:
        plan = asyncio.run(strategy.aplan(planning_state, goal, actions))

    assert plan is not None
    assert log[-1] == "complete"
    assert log.count("rollout") == 12
    # Each expansion follows its own rollout, before the next one starts.
    for i, entry in enumerate(log[:-1]):
        if entry == "expand":
            assert log[i - 1] == "rollout", log


# --------------------------------------------------------------------------- user composites


class _CheapestOfTwo(SteppedStrategy):
    """A user composite: plans with both strategies, keeps the cheaper plan."""

    def __init__(self, first: Any, second: Any) -> None:
        self.first = first
        self.second = second

    def plan_steps(  # type: ignore[override]
        self, start: Any, goal: Any, actions: Any, **kwargs: Any
    ) -> Any:
        a = yield from strategy_steps(self.first, start, goal, actions, **kwargs)
        b = yield from strategy_steps(self.second, start, goal, actions, **kwargs)
        candidates = [p for p in (a, b) if p is not None]
        return min(candidates, key=lambda p: p.total_cost) if candidates else None


@pytest.mark.parametrize("driver", DRIVERS)
def test_a_user_composite_forwards_what_its_strategies_await(driver: str) -> None:
    first, second = _Recorded(), _Recorded()
    actions, start, goal = _chain()
    graph = GoapGraph(actions, strategy=_CheapestOfTwo(first, second))

    result = Driver(driver).invoke(graph, goal, start)

    assert result.status == "goal_achieved"
    expected = ["plan"] if driver == "sync" else ["aplan"]
    assert first.calls == expected and second.calls == expected


async def test_stepped_strategies_are_usable_outside_a_graph() -> None:
    """``plan`` and ``aplan`` drive the steps themselves."""
    actions, start, goal = _chain()
    inner = _Recorded()
    router = StrategyRouter(strategies={"x": inner}, classifier=lambda f: "x")
    planning_state = PlanningState.from_dict(start)

    sync_plan = router.plan(planning_state, goal, actions)
    async_plan = await router.aplan(planning_state, goal, actions)

    assert sync_plan is not None and async_plan is not None
    assert (
        sync_plan.action_names == async_plan.action_names == ["fetch", "pack", "ship"]
    )
    assert inner.calls == ["plan", "aplan"]


def test_a_strategy_error_propagates_unchanged() -> None:
    class Broken:
        def plan(self, *args: Any, **kwargs: Any) -> Any:
            raise LookupError("catalog offline")

    actions, start, goal = _chain()
    router = StrategyRouter(strategies={"x": Broken()}, classifier=lambda f: "x")

    with pytest.raises(LookupError, match="catalog offline"):
        GoapGraph(actions, strategy=router).invoke(goal, start)
    with pytest.raises(LookupError, match="catalog offline"):
        asyncio.run(GoapGraph(actions, strategy=router).ainvoke(goal, start))


# --------------------------------------------------------------------------- anytime black box


class _Slow:
    """A black-box strategy that blocks its thread, then plans with A*."""

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds

    def plan(self, start: Any, goal: Any, actions: Any, **kwargs: Any) -> Any:
        time.sleep(self.seconds)
        return astar_plan(
            start, goal, actions, blacklisted_actions=kwargs.get("blacklisted_actions")
        )


async def _ticks_while(work: Any) -> tuple[Any, int]:
    """Run ``work`` while a ticker task counts the 10 ms sleeps it gets through."""
    ticks = 0
    done = asyncio.Event()

    async def ticker() -> None:
        nonlocal ticks
        while not done.is_set():
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(ticker())
    try:
        result = await work
    finally:
        done.set()
        await task
    return result, ticks


async def test_an_anytime_black_box_does_not_block_the_event_loop() -> None:
    """The inner ``plan`` blocks its worker thread, never the loop."""
    actions, start, goal = _chain()
    strategy = AnytimePlanningStrategy(time_budget_ms=10_000, inner=_Slow(0.4))
    graph = GoapGraph(actions, strategy=strategy)

    result, ticks = await _ticks_while(graph.ainvoke(goal, start))

    assert result.status == "goal_achieved"
    assert ticks >= 10, f"the loop ran only {ticks} ticks during a 0.4 s search"


async def test_an_anytime_black_box_past_its_budget_leaves_the_loop_free() -> None:
    actions, start, goal = _chain()
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class Blocked:
        def plan(self, *args: Any, **kwargs: Any) -> Any:
            started.set()
            release.wait(timeout=5)
            finished.set()
            return astar_plan(*args[:3], **kwargs)

    strategy = AnytimePlanningStrategy(time_budget_ms=500, inner=Blocked())
    graph = GoapGraph(actions, strategy=strategy)

    try:
        with pytest.warns(RuntimeWarning, match="budget"):
            result, ticks = await _ticks_while(graph.ainvoke(goal, start))

        assert result.status == "no_plan"
        assert started.is_set()
        assert not finished.is_set(), "the black-box search should still be running"
        assert ticks >= 5, f"the loop ran only {ticks} ticks during a 0.5 s budget"
    finally:
        release.set()


@pytest.mark.parametrize("driver", DRIVERS)
def test_an_anytime_deadline_is_the_same_on_both_drivers(driver: str) -> None:
    actions, start, goal = _chain()
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    class Blocked:
        def plan(self, *args: Any, **kwargs: Any) -> Any:
            started.set()
            release.wait(timeout=5)
            finished.set()
            return astar_plan(*args[:3], **kwargs)

    strategy = AnytimePlanningStrategy(time_budget_ms=500, inner=Blocked())
    graph = GoapGraph(actions, strategy=strategy)

    try:
        with pytest.warns(RuntimeWarning, match="exceeded the 500 ms budget"):
            result = Driver(driver).invoke(graph, goal, start)

        assert result.status == "no_plan"
        assert started.is_set()
        assert not finished.is_set(), "both drivers should return while the search runs"
    finally:
        release.set()


def test_an_anytime_black_box_sees_the_callers_context() -> None:
    """The worker runs in a copy of the caller's context, on both paths."""
    marker: contextvars.ContextVar[str] = contextvars.ContextVar("marker")
    seen: list[str] = []

    class Peek:
        def plan(self, start: Any, goal: Any, actions: Any, **kwargs: Any) -> Any:
            seen.append(marker.get("unset"))
            return astar_plan(start, goal, actions)

    actions, start, goal = _chain()
    strategy = AnytimePlanningStrategy(time_budget_ms=5_000, inner=Peek())
    token = marker.set("caller")
    try:
        strategy.plan(PlanningState.from_dict(start), goal, actions)
        asyncio.run(strategy.aplan(PlanningState.from_dict(start), goal, actions))
    finally:
        marker.reset(token)
    assert seen == ["caller", "caller"]


# --------------------------------------------------------------------------- MCTS reuse state


class _Yielding:
    """Async search hooks that yield to the loop, so concurrent searches interleave."""

    async def aon_search_expand(self, *args: Any) -> None:
        await asyncio.sleep(0)

    async def aon_search_complete(self, *args: Any) -> None:
        await asyncio.sleep(0)


def _shared_mcts() -> MCTSStrategy:
    return MCTSStrategy(
        exploration=MCTSExploration(iterations=40, wall_clock_ms=0.0, seed=5),
        reuse=MCTSReuseConfig(reuse_tree=True, tree_reuse_decay=1.0),
        tracing=MCTSTracingConfig(tracer=_Yielding(), record_expansions=True),
    )


async def test_concurrent_mcts_episodes_keep_their_own_trees() -> None:
    """Two interleaved plan -> advance -> plan episodes on one instance.

    Each episode's second search must start from the carryover its own
    ``advance`` promoted, not from the other episode's.
    """
    strategy = _shared_mcts()
    actions, _, goal = _chain()
    by_name = {a.name: a for a in actions}

    async def episode(
        before: dict[str, Any], played: str, after: dict[str, Any]
    ) -> tuple[Any, Any]:
        first = await strategy.aplan(PlanningState.from_dict(before), goal, actions)
        assert first is not None and first.action_names[0] == played
        await asyncio.sleep(0)
        strategy.advance(by_name[played], PlanningState.from_dict(after))
        carryover = strategy._carryover_root
        await asyncio.sleep(0)
        await strategy.aplan(PlanningState.from_dict(after), goal, actions)
        return carryover, strategy._last_root

    (carry_a, root_a), (carry_b, root_b) = await asyncio.gather(
        episode(
            {"fetched": False, "packed": False, "shipped": False},
            "fetch",
            {"fetched": True, "packed": False, "shipped": False},
        ),
        episode(
            {"fetched": True, "packed": False, "shipped": False},
            "pack",
            {"fetched": True, "packed": True, "shipped": False},
        ),
    )

    assert carry_a is not None and carry_b is not None
    assert root_a is carry_a and root_b is carry_b
    # The caller's own task never searched.
    assert strategy._last_root is None


async def test_concurrent_ainvokes_sharing_an_mcts_with_tree_reuse() -> None:
    strategy = _shared_mcts()
    actions, start, goal = _chain()
    solo = GoapGraph(actions, strategy=_shared_mcts()).invoke(goal, start)
    graph = GoapGraph(actions, strategy=strategy)

    first, second = await asyncio.gather(
        graph.ainvoke(goal, dict(start)), graph.ainvoke(goal, dict(start))
    )

    expected = [h.action_name for h in solo["execution_history"]]
    for result in (first, second):
        assert result.status == "goal_achieved"
        assert [h.action_name for h in result["execution_history"]] == expected
    # The runs' search trees stayed in the runs: none leaked to the caller.
    assert strategy._last_root is None
    assert strategy._carryover_root is None
