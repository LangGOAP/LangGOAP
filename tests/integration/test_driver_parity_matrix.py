"""Every runtime feature behaves the same under ``invoke`` and ``ainvoke`` (#134).

Each scenario below is built twice, run once with the sync driver and once
with the async driver (``invoke`` / ``ainvoke``, and the thread API's
``start`` / ``notify`` / ``resume`` against ``astart`` / ``anotify`` /
``aresume``), and compared on everything a caller can observe, including the
sequence of tracer events.  Each also runs under both executors.

A scenario asserts what the run did as well, so a regression that changes
both drivers the same way is still caught.
"""

from __future__ import annotations

import asyncio
import itertools
from typing import Any, Callable, Literal

import pytest
from langgraph.checkpoint.memory import MemorySaver

from langgoap import (
    ActionQos,
    ActionSpec,
    AnytimePlanningStrategy,
    AStarStrategy,
    ConstraintSpec,
    FunctionalGuard,
    GoalPolicy,
    GoalSpec,
    GoapGraph,
    GuardResult,
    GuardSeverity,
    MCTSStrategy,
    StrategyRouter,
    TwoPhasePipelineStrategy,
)
from langgoap.conditions import ConditionStatus, FunctionalConditionResolver
from langgoap.planner.mcts import MCTSExploration, MCTSTracingConfig
from langgoap.planner.repair import RepairStrategy
from langgoap.planner.router import RuleBasedClassifier
from langgoap.planner.strategy import LazyDecompositionStrategy
from langgoap.planner.utility import UtilityStrategy
from langgoap.termination import MaxActionsPolicy
from langgoap.types import ReplanStrategy
from tests.parity import (
    Do,
    EventRecorder,
    Invoke,
    Notify,
    Resume,
    Run,
    Start,
    Step,
    assert_drivers_agree,
)

Executor = Literal["sequential", "parallel"]
EXECUTORS: list[Executor] = ["sequential", "parallel"]

Built = tuple[GoapGraph, list[Step]]
Scenario = Callable[[EventRecorder, Executor], Built]
Check = Callable[[Run, Executor], None]

SCENARIOS: dict[str, Scenario] = {}
CHECKS: dict[str, Check] = {}


def scenario(check: Check) -> Callable[[Scenario], Scenario]:
    """Register a scenario and what both drivers must have done."""

    def register(build: Scenario) -> Scenario:
        SCENARIOS[build.__name__] = build
        CHECKS[build.__name__] = check
        return build

    return register


def _goal(**conditions: Any) -> GoalSpec:
    return GoalSpec(conditions=conditions)


def _executed(run: Run) -> list[str]:
    return [h.action_name for h in run.result["execution_history"] if h.success]


def _status(expected: str) -> Check:
    def check(run: Run, executor: Executor) -> None:
        assert run.result.status == expected, run.result.status

    return check


def _ran(*names: str) -> Check:
    """Both drivers reached the goal by running exactly ``names``."""

    def check(run: Run, executor: Executor) -> None:
        assert run.result.status == "goal_achieved", run.result.status
        assert _executed(run) == list(names), _executed(run)

    return check


def _not_achieved(run: Run, executor: Executor) -> None:
    assert run.result.status != "goal_achieved"


def _a_wave_on_a_snapshot(run: Run, executor: Executor) -> None:
    assert sorted(_executed(run)) == ["a", "b"], _executed(run)
    saw = (run.result.world_state["a_saw"], run.result.world_state["b_saw"])
    if executor == "parallel":
        assert saw == (None, None), saw  # one wave, one snapshot (#129)
    else:
        assert saw == (None, "a"), saw


# --------------------------------------------------------------------------- plain runs


@scenario(_ran("fetch", "pack", "ship"))
def a_chain(tracer: EventRecorder, executor: Executor) -> Built:
    actions = [
        ActionSpec("fetch", {"fetched": False}, {"fetched": True}),
        ActionSpec("pack", {"fetched": True, "packed": False}, {"packed": True}),
        ActionSpec("ship", {"packed": True, "shipped": False}, {"shipped": True}),
    ]
    graph = GoapGraph(actions, tracer=tracer, executor=executor)
    start = {"fetched": False, "packed": False, "shipped": False}
    return graph, [Invoke(_goal(shipped=True), start)]


@scenario(_a_wave_on_a_snapshot)
def an_independent_wave(tracer: EventRecorder, executor: Executor) -> Built:
    def mk(me: str, other: str) -> Callable[[dict[str, Any]], dict[str, Any]]:
        return lambda ws: {
            f"{me}_done": True,
            f"{me}_note": me,
            f"{me}_saw": ws.get(f"{other}_note"),
        }

    actions = [
        ActionSpec("a", {"a_done": False}, {"a_done": True}, execute=mk("a", "b")),
        ActionSpec("b", {"b_done": False}, {"b_done": True}, execute=mk("b", "a")),
    ]
    graph = GoapGraph(actions, tracer=tracer, executor=executor)
    return graph, [
        Invoke(_goal(a_done=True, b_done=True), {"a_done": False, "b_done": False})
    ]


# --------------------------------------------------------------------------- failures


def _payment(ran: list[str], *, wire_raises: bool = False) -> list[ActionSpec]:
    def wire(ws: dict[str, Any]) -> None:
        ran.append("wire")
        if wire_raises:
            raise RuntimeError("bank down")

    return [
        ActionSpec("wire", {"sent": False}, {"sent": True}, cost=1, execute=wire),
        ActionSpec(
            "cheque",
            {"sent": False},
            {"sent": True},
            cost=5,
            execute=lambda ws: ran.append("cheque"),
        ),
    ]


@scenario(_ran("cheque"))
def a_failure_replans_to_the_alternative(
    tracer: EventRecorder, executor: Executor
) -> Built:
    graph = GoapGraph(_payment([], wire_raises=True), tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(sent=True), {"sent": False})]


def _retried_once(run: Run, executor: Executor) -> None:
    assert _executed(run) == ["flaky"], _executed(run)
    assert ("action_retry", "flaky") in run.events
    assert run.result["replan_count"] == 0


@scenario(_retried_once)
def a_retry_succeeds(tracer: EventRecorder, executor: Executor) -> Built:
    attempts = itertools.count()

    def flaky(ws: dict[str, Any]) -> None:
        if next(attempts) == 0:
            raise TimeoutError("transient")

    qos = ActionQos(max_attempts=2, backoff_initial_ms=0.0, jitter=0.0)
    action = ActionSpec(
        "flaky", {"done": False}, {"done": True}, execute=flaky, qos=qos
    )
    graph = GoapGraph([action], tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(done=True), {"done": False})]


def _retries_exhausted(run: Run, executor: Executor) -> None:
    assert run.result.status != "goal_achieved", run.result.status
    retries = [e for e in run.events if e[:2] == ("action_retry", "always_times_out")]
    assert len(retries) == 2, run.events  # 3 attempts, 2 retries, then a failure
    failed = [h for h in run.result["execution_history"] if not h.success]
    assert failed and failed[0].error == "still down", failed


@scenario(_retries_exhausted)
def retries_run_out(tracer: EventRecorder, executor: Executor) -> Built:
    def always(ws: dict[str, Any]) -> None:
        raise TimeoutError("still down")

    qos = ActionQos(max_attempts=3, backoff_initial_ms=0.0, jitter=0.0)
    action = ActionSpec(
        "always_times_out", {"done": False}, {"done": True}, execute=always, qos=qos
    )
    goal = GoalSpec(conditions={"done": True}, policy=GoalPolicy(max_replans=0))
    graph = GoapGraph([action], tracer=tracer, executor=executor)
    return graph, [Invoke(goal, {"done": False})]


def _not_retried(run: Run, executor: Executor) -> None:
    assert not any(e[0] == "action_retry" for e in run.events), run.events
    assert run.result.status != "goal_achieved", run.result.status
    failed = [h for h in run.result["execution_history"] if not h.success]
    assert failed and failed[0].error == "not transient", failed


@scenario(_not_retried)
def an_error_qos_does_not_retry(tracer: EventRecorder, executor: Executor) -> Built:
    def bad_input(ws: dict[str, Any]) -> None:
        raise ValueError("not transient")

    qos = ActionQos(
        max_attempts=3,
        backoff_initial_ms=0.0,
        jitter=0.0,
        idempotent=False,
        retryable_exceptions=(TimeoutError,),
    )
    action = ActionSpec(
        "validate", {"done": False}, {"done": True}, execute=bad_input, qos=qos
    )
    goal = GoalSpec(conditions={"done": True}, policy=GoalPolicy(max_replans=0))
    graph = GoapGraph([action], tracer=tracer, executor=executor)
    return graph, [Invoke(goal, {"done": False})]


def _paused_then_done(run: Run, executor: Executor) -> None:
    paused = run.outcomes[0].result
    assert paused.status != "goal_achieved", paused.status  # interrupted mid-action
    assert run.result.status == "goal_achieved", run.result.status
    assert run.result.world_state["answer"] == "42"


@scenario(_paused_then_done)
def an_action_that_interrupts(tracer: EventRecorder, executor: Executor) -> Built:
    from langgraph.types import interrupt

    def ask(ws: dict[str, Any]) -> dict[str, Any]:
        return {"asked": True, "answer": interrupt("what is the answer?")}

    action = ActionSpec("ask", {"asked": False}, {"asked": True}, execute=ask)
    graph = GoapGraph(
        [action],
        tracer=tracer,
        executor=executor,
        effect_mode="merged",
        goal={"asked": True},
        checkpointer=MemorySaver(),
    )
    return graph, [Start({"asked": False}), Resume("42")]


@scenario(_ran("publish"))
def a_stuck_handler_unblocks_planning(
    tracer: EventRecorder, executor: Executor
) -> Built:
    from langgoap.stuck import FunctionalStuckHandler, StuckHandlerResult

    handler = FunctionalStuckHandler(
        name="acquire_license",
        fn=lambda state, reason: StuckHandlerResult.replan(
            handler_name="acquire_license",
            message="acquired out-of-band",
            state_updates={"licensed": True},
        ),
    )
    publish = ActionSpec("publish", {"licensed": True}, {"published": True})
    graph = GoapGraph(
        [publish], tracer=tracer, executor=executor, stuck_handlers=[handler]
    )
    return graph, [Invoke(_goal(published=True), {"licensed": False})]


def _ran_out(run: Run, executor: Executor) -> None:
    # Only the outcome: replan accounting is being reworked (#127, #128).
    assert run.result.status == "failed", run.result.status
    assert _executed(run) == []


@scenario(_ran_out)
def replans_run_out(tracer: EventRecorder, executor: Executor) -> Built:
    def boom(ws: dict[str, Any]) -> None:
        raise RuntimeError("always")

    action = ActionSpec("boom", {"done": False}, {"done": True}, execute=boom)
    goal = GoalSpec(
        conditions={"done": True},
        policy=GoalPolicy(max_replans=1, blacklist_fallback=True),
    )
    graph = GoapGraph([action], tracer=tracer, executor=executor)
    return graph, [Invoke(goal, {"done": False})]


def _stopped_after_two(run: Run, executor: Executor) -> None:
    assert run.result.status == "terminated", run.result.status
    assert _executed(run) == ["s0", "s1"], _executed(run)


@scenario(_stopped_after_two)
def a_termination_policy_stops_the_run(
    tracer: EventRecorder, executor: Executor
) -> Built:
    actions = [
        ActionSpec(f"s{i}", {f"s{i - 1}": True} if i else {}, {f"s{i}": True})
        for i in range(4)
    ]
    graph = GoapGraph(
        actions,
        tracer=tracer,
        executor=executor,
        termination_policies=[MaxActionsPolicy(2)],
    )
    return graph, [Invoke(_goal(s3=True), {})]


@scenario(_not_achieved)
def an_effect_the_action_did_not_deliver(
    tracer: EventRecorder, executor: Executor
) -> Built:
    action = ActionSpec(
        "claim", {"done": False}, {"done": True}, execute=lambda ws: {"other": 1}
    )
    goal = GoalSpec(conditions={"done": True}, policy=GoalPolicy(max_replans=1))
    graph = GoapGraph([action], tracer=tracer, executor=executor)
    return graph, [Invoke(goal, {"done": False})]


# --------------------------------------------------------------------------- guards


def _deny_wire(action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
    passed = action.name != "wire"
    return GuardResult(passed=passed, message="limit", severity=GuardSeverity.BLOCK)


@scenario(_ran("cheque"))
def a_blocking_guard(tracer: EventRecorder, executor: Executor) -> Built:
    guard = FunctionalGuard("limits", _deny_wire)
    graph = GoapGraph(_payment([]), guards=[guard], tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(sent=True), {"sent": False})]


@scenario(_ran("cheque"))
def a_guard_that_raises(tracer: EventRecorder, executor: Executor) -> Built:
    def crash(action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
        if action.name == "wire":
            raise RuntimeError("limits service down")
        return GuardResult(passed=True, message="ok")

    guard = FunctionalGuard("limits", crash)
    graph = GoapGraph(_payment([]), guards=[guard], tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(sent=True), {"sent": False})]


@scenario(_ran("wire"))
def an_advisory_guard(tracer: EventRecorder, executor: Executor) -> Built:
    def warn(action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
        return GuardResult(passed=False, message="audit", severity=GuardSeverity.WARN)

    guard = FunctionalGuard("audit", warn)
    graph = GoapGraph(_payment([]), guards=[guard], tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(sent=True), {"sent": False})]


# --------------------------------------------------------------------------- sensors, resolvers


@scenario(_ran("cheque"))
def a_sensor_closes_a_route(tracer: EventRecorder, executor: Executor) -> Built:
    actions = [
        ActionSpec("wire", {"sent": False, "frozen": False}, {"sent": True}, cost=1),
        ActionSpec("cheque", {"sent": False}, {"sent": True}, cost=5),
    ]

    def bank(ws: dict[str, Any]) -> dict[str, Any]:
        return {"frozen": True}

    graph = GoapGraph(actions, sensors=[bank], tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(sent=True), {"sent": False, "frozen": False})]


def _kyc_actions() -> list[ActionSpec]:
    return [
        ActionSpec("wire", {"sent": False, "kyc": True}, {"sent": True}, cost=1),
        ActionSpec("cheque", {"sent": False}, {"sent": True}, cost=5),
    ]


@scenario(_ran("wire"))
def a_resolver_opens_a_route(tracer: EventRecorder, executor: Executor) -> Built:
    resolver = FunctionalConditionResolver(
        "kyc", lambda key, ws: ConditionStatus.TRUE if key == "kyc" else None
    )
    graph = GoapGraph(
        _kyc_actions(), resolvers=[resolver], tracer=tracer, executor=executor
    )
    return graph, [Invoke(_goal(sent=True), {"sent": False})]


@scenario(_ran("cheque"))
def a_resolver_that_raises(tracer: EventRecorder, executor: Executor) -> Built:
    def down(key: str, ws: dict[str, Any]) -> ConditionStatus:
        raise RuntimeError("kyc service down")

    resolver = FunctionalConditionResolver("kyc", down)
    graph = GoapGraph(
        _kyc_actions(), resolvers=[resolver], tracer=tracer, executor=executor
    )
    return graph, [Invoke(_goal(sent=True), {"sent": False})]


@scenario(_ran("deliver"))
def observed_effects(tracer: EventRecorder, executor: Executor) -> Built:
    world = {"delivered": False}

    def deliver(ws: dict[str, Any]) -> None:
        world["delivered"] = True

    action = ActionSpec(
        "deliver", {"delivered": False}, {"delivered": True}, execute=deliver
    )
    graph = GoapGraph(
        [action],
        sensors=[lambda ws: dict(world)],
        effect_mode="observed",
        tracer=tracer,
        executor=executor,
    )
    return graph, [Invoke(_goal(delivered=True), {"delivered": False})]


# --------------------------------------------------------------------------- planning


@scenario(_ran("near"))
def a_dynamic_cost(tracer: EventRecorder, executor: Executor) -> Built:
    actions = [
        ActionSpec(
            "far",
            {"there": False},
            {"there": True},
            cost=lambda ws: 10.0 if ws.get("traffic") else 1.0,
            cost_keys=frozenset({"traffic"}),
        ),
        ActionSpec("near", {"there": False}, {"there": True}, cost=3.0),
    ]
    graph = GoapGraph(actions, tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(there=True), {"there": False, "traffic": True})]


class _CustomAStar(AStarStrategy):
    """A subclassed strategy with ``aplan``: the tracer must not replace it (#132).

    Its ``plan`` leaves a marker in the event stream, so the check can see it
    ran; ``ainvoke`` goes through ``aplan``.
    """

    def __init__(self, recorder: EventRecorder) -> None:
        super().__init__()
        self.recorder = recorder

    def plan(self, *args: Any, **kwargs: Any) -> Any:
        self.recorder.events.append(("custom_plan",))
        return super().plan(*args, **kwargs)

    async def aplan(self, *args: Any, **kwargs: Any) -> Any:
        return self.plan(*args, **kwargs)


def _custom_planned_and_traced(run: Run, executor: Executor) -> None:
    assert _executed(run) == ["fetch", "ship"], _executed(run)
    assert ("custom_plan",) in run.events
    assert any(event[0] == "search_complete" for event in run.events)


@scenario(_custom_planned_and_traced)
def a_custom_strategy_with_search_tracing(
    tracer: EventRecorder, executor: Executor
) -> Built:
    actions = [
        ActionSpec("fetch", {"fetched": False}, {"fetched": True}),
        ActionSpec("ship", {"fetched": True, "shipped": False}, {"shipped": True}),
    ]
    graph = GoapGraph(
        actions,
        strategy=_CustomAStar(tracer),
        tracer=tracer,
        record_expansions=True,
        executor=executor,
    )
    return graph, [Invoke(_goal(shipped=True), {"fetched": False, "shipped": False})]


# --------------------------------------------------------------------------- strategies (#146)


def _chain() -> tuple[list[ActionSpec], dict[str, Any]]:
    actions = [
        ActionSpec("fetch", {"fetched": False}, {"fetched": True}),
        ActionSpec("pack", {"fetched": True, "packed": False}, {"packed": True}),
        ActionSpec("ship", {"packed": True, "shipped": False}, {"shipped": True}),
    ]
    return actions, {"fetched": False, "packed": False, "shipped": False}


def _mcts(tracer: EventRecorder | None = None) -> MCTSStrategy:
    """A seeded MCTS bounded by iterations only, so both drivers search alike."""
    return MCTSStrategy(
        exploration=MCTSExploration(iterations=60, wall_clock_ms=0.0, seed=7),
        tracing=MCTSTracingConfig(tracer=tracer, record_expansions=tracer is not None),
    )


def _searched_and_ran(*names: str) -> Check:
    """Ran ``names`` and reported the search (expansions and completion)."""

    def check(run: Run, executor: Executor) -> None:
        _ran(*names)(run, executor)
        assert any(e[0] == "search_expand" for e in run.events), run.events
        assert any(e[0] == "search_complete" for e in run.events), run.events

    return check


@scenario(_searched_and_ran("fetch", "pack", "ship"))
def an_mcts_search(tracer: EventRecorder, executor: Executor) -> Built:
    actions, start = _chain()
    graph = GoapGraph(
        actions,
        strategy=_mcts(),
        tracer=tracer,
        record_expansions=True,
        executor=executor,
    )
    return graph, [Invoke(_goal(shipped=True), start)]


def _routed_to(name: str, *ran: str) -> Check:
    def check(run: Run, executor: Executor) -> None:
        _ran(*ran)(run, executor)
        assert ("strategy_chosen", name) in run.events, run.events

    return check


@scenario(_routed_to("astar", "fetch", "pack", "ship"))
def a_router_picks_astar(tracer: EventRecorder, executor: Executor) -> Built:
    actions, start = _chain()
    router = StrategyRouter(
        strategies={
            "astar": AStarStrategy(),
            "mcts": _mcts(),
            "csp-pipeline": TwoPhasePipelineStrategy(),
        },
        classifier=RuleBasedClassifier(),
    )
    graph = GoapGraph(actions, strategy=router, tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(shipped=True), start)]


def _routed_to_mcts_and_searched(run: Run, executor: Executor) -> None:
    _routed_to("mcts", "fetch", "pack", "ship")(run, executor)
    assert any(e[0] == "search_expand" for e in run.events), run.events


@scenario(_routed_to_mcts_and_searched)
def a_router_dispatches_to_a_traced_mcts(
    tracer: EventRecorder, executor: Executor
) -> Built:
    actions, start = _chain()
    router = StrategyRouter(
        strategies={"astar": AStarStrategy(), "mcts": _mcts(tracer)},
        classifier=lambda features: "mcts",
    )
    graph = GoapGraph(actions, strategy=router, tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(shipped=True), start)]


@scenario(_searched_and_ran("fetch", "pack", "ship"))
def an_anytime_budget(tracer: EventRecorder, executor: Executor) -> Built:
    actions, start = _chain()
    graph = GoapGraph(
        actions,
        strategy=AnytimePlanningStrategy(time_budget_ms=10_000),
        tracer=tracer,
        record_expansions=True,
        executor=executor,
    )
    return graph, [Invoke(_goal(shipped=True), start)]


@scenario(_ran("fetch", "pack", "ship"))
def an_anytime_budget_around_a_black_box(
    tracer: EventRecorder, executor: Executor
) -> Built:
    actions, start = _chain()
    strategy = AnytimePlanningStrategy(
        time_budget_ms=10_000, inner=TwoPhasePipelineStrategy()
    )
    graph = GoapGraph(actions, strategy=strategy, tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(shipped=True), start)]


class _Stalled:
    """A black-box strategy that outlives any reasonable budget."""

    def plan(self, *args: Any, **kwargs: Any) -> Any:
        import time

        time.sleep(0.5)
        return None


@scenario(_status("no_plan"))
def an_anytime_budget_runs_out_on_a_black_box(
    tracer: EventRecorder, executor: Executor
) -> Built:
    actions, start = _chain()
    strategy = AnytimePlanningStrategy(time_budget_ms=50, inner=_Stalled())
    graph = GoapGraph(actions, strategy=strategy, tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(shipped=True), start)]


def _shipping(ran: list[str]) -> list[ActionSpec]:
    return [
        ActionSpec(
            "express",
            {"sent": False},
            {"sent": True},
            cost=1,
            resources={"budget": 10.0},
            execute=lambda ws: ran.append("express"),
        ),
        ActionSpec(
            "standard",
            {"sent": False},
            {"sent": True},
            cost=5,
            resources={"budget": 2.0},
            execute=lambda ws: ran.append("standard"),
        ),
    ]


@scenario(_ran("standard"))
def a_pipeline_under_a_hard_limit(tracer: EventRecorder, executor: Executor) -> Built:
    goal = GoalSpec(
        conditions={"sent": True},
        constraints=(ConstraintSpec(key="budget", max=5.0),),
    )
    graph = GoapGraph(
        _shipping([]),
        strategy=TwoPhasePipelineStrategy(),
        tracer=tracer,
        record_expansions=True,
        executor=executor,
    )
    return graph, [Invoke(goal, {"sent": False})]


@scenario(_ran("gather", "finish"))
def a_utility_strategy(tracer: EventRecorder, executor: Executor) -> Built:
    actions = [
        ActionSpec(
            "gather",
            {"gathered": False},
            {"gathered": True},
            utility=5.0,
            can_rerun=False,
        ),
        ActionSpec("idle", {}, {"idled": True}, utility=0.5),
        ActionSpec("finish", {"gathered": True}, {"done": True}, utility=9.0),
    ]
    goal = GoalSpec(
        conditions={"done": True},
        policy=GoalPolicy(replan_strategy=ReplanStrategy.EVERY_ACTION),
    )
    graph = GoapGraph(
        actions, strategy=UtilityStrategy(), tracer=tracer, executor=executor
    )
    return graph, [Invoke(goal, {"gathered": False, "done": False})]


@scenario(_ran("fetch", "pack", "ship"))
def a_lazy_decomposition(tracer: EventRecorder, executor: Executor) -> Built:
    actions, start = _chain()
    graph = GoapGraph(
        actions,
        strategy=LazyDecompositionStrategy(lookahead=1, inner=_mcts()),
        tracer=tracer,
        executor=executor,
    )
    return graph, [Invoke(_goal(shipped=True), start)]


@scenario(_ran("cheque"))
def a_repair_after_a_failure(tracer: EventRecorder, executor: Executor) -> Built:
    graph = GoapGraph(
        _payment([], wire_raises=True),
        strategy=RepairStrategy(),
        tracer=tracer,
        record_expansions=True,
        executor=executor,
    )
    return graph, [Invoke(_goal(sent=True), {"sent": False})]


class _AwaitingStrategy:
    """A user strategy that is not a step function: ``aplan`` really awaits.

    Both entry points leave the same marker, so the drivers must agree on
    the event stream whichever one ran.
    """

    def __init__(self, recorder: EventRecorder) -> None:
        self.recorder = recorder

    def plan(
        self,
        start: Any,
        goal: Any,
        actions: Any,
        *,
        blacklisted_actions: Any = None,
        **repair: Any,
    ) -> Any:
        from langgoap.planner.astar import plan as astar_plan

        self.recorder.events.append(("custom_plan",))
        return astar_plan(start, goal, actions, blacklisted_actions=blacklisted_actions)

    async def aplan(self, start: Any, goal: Any, actions: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0)
        return self.plan(start, goal, actions, **kwargs)


def _custom_ran(*names: str) -> Check:
    def check(run: Run, executor: Executor) -> None:
        _ran(*names)(run, executor)
        assert ("custom_plan",) in run.events, run.events

    return check


@scenario(_custom_ran("cheque"))
def a_custom_strategy_with_aplan_replans(
    tracer: EventRecorder, executor: Executor
) -> Built:
    graph = GoapGraph(
        _payment([], wire_raises=True),
        strategy=_AwaitingStrategy(tracer),
        tracer=tracer,
        executor=executor,
    )
    return graph, [Invoke(_goal(sent=True), {"sent": False})]


@scenario(_custom_ran("fetch", "pack", "ship"))
def a_custom_strategy_with_aplan_inside_wrappers(
    tracer: EventRecorder, executor: Executor
) -> Built:
    actions, start = _chain()
    router = StrategyRouter(
        strategies={
            "custom": RepairStrategy(
                LazyDecompositionStrategy(lookahead=2, inner=_AwaitingStrategy(tracer))
            )
        },
        classifier=lambda features: "custom",
    )
    graph = GoapGraph(actions, strategy=router, tracer=tracer, executor=executor)
    return graph, [Invoke(_goal(shipped=True), start)]


class _LicenseDesk:
    """A stuck handler with both entry points; ``ahandle_stuck`` really awaits."""

    name = "license_desk"

    def handle_stuck(self, state: Any, reason: Any) -> Any:
        from langgoap.stuck import StuckHandlerResult

        return StuckHandlerResult.replan(
            handler_name=self.name,
            message="licensed",
            state_updates={"licensed": True},
        )

    async def ahandle_stuck(self, state: Any, reason: Any) -> Any:
        await asyncio.sleep(0)
        return self.handle_stuck(state, reason)


@scenario(_custom_ran("publish"))
def a_custom_strategy_and_a_stuck_handler_that_await(
    tracer: EventRecorder, executor: Executor
) -> Built:
    publish = ActionSpec("publish", {"licensed": True}, {"published": True})
    graph = GoapGraph(
        [publish],
        strategy=_AwaitingStrategy(tracer),
        stuck_handlers=[_LicenseDesk()],
        tracer=tracer,
        executor=executor,
    )
    return graph, [Invoke(_goal(published=True), {"licensed": False})]


# --------------------------------------------------------------------------- threads


class _Shop:
    def __init__(self) -> None:
        self.kitchen = "cooking"

    def sense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        return {"kitchen": self.kitchen}


@scenario(_status("goal_achieved"))
def a_thread_waits_is_woken_and_approved(
    tracer: EventRecorder, executor: Executor
) -> Built:
    shop = _Shop()
    actions = [
        ActionSpec.wait("await_kitchen", {"kitchen": "cooking"}, {"kitchen": "ready"}),
        ActionSpec(
            "dispatch",
            {"kitchen": "ready"},
            {"delivered": True},
            require_human_approval=True,
        ),
    ]
    graph = GoapGraph(
        actions,
        goal={"delivered": True},
        sensors=[shop.sense],
        tracer=tracer,
        executor=executor,
    )

    def kitchen_ready() -> None:
        shop.kitchen = "ready"

    return graph, [
        Start(),
        Notify({"kind": "nothing changed"}),
        Do(kitchen_ready),
        Notify({"kind": "kitchen.ready"}),
        Resume(True),
    ]


@scenario(_not_achieved)
def an_operator_denies_approval(tracer: EventRecorder, executor: Executor) -> Built:
    action = ActionSpec(
        "refund", {"refunded": False}, {"refunded": True}, require_human_approval=True
    )
    goal = GoalSpec(conditions={"refunded": True}, policy=GoalPolicy(max_replans=0))
    graph = GoapGraph([action], goal=goal, tracer=tracer, executor=executor)
    return graph, [Start({"refunded": False}), Resume(False)]


# --------------------------------------------------------------------------- the matrix


# An anytime budget that runs out warns, under both drivers alike.
@pytest.mark.filterwarnings("ignore:AnytimePlanningStrategy:RuntimeWarning")
@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_both_drivers_agree(name: str, executor: Executor) -> None:
    def build(tracer: EventRecorder) -> Built:
        return SCENARIOS[name](tracer, executor)

    # Members of a parallel wave run concurrently under ainvoke, so their
    # events interleave; everything else must match event for event.
    run = assert_drivers_agree(build, ordered_events=executor == "sequential")

    CHECKS[name](run, executor)
