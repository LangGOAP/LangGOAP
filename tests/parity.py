"""Run one scenario through the sync and the async driver and compare (#134).

Each divergence between ``invoke`` and ``ainvoke`` fixed so far (#125, #129,
#132, #170) was a scenario someone had only run one way.  This module makes
running it both ways the default:

* a scenario is a graph plus a list of :data:`Step` s (``Invoke``, the thread
  API's ``Start`` / ``Notify`` / ``Resume``, and ``Do`` to change the outside
  world between them);
* :class:`Driver` runs the steps with the sync methods or, inside one event
  loop, with their async twins;
* :func:`assert_drivers_agree` builds the scenario twice, runs it once per
  driver and compares everything a caller can observe: status, history,
  world state, plan, replan count and reason, blacklist, failure counts,
  what each thread waits for, and the sequence of tracer events.

Use the ``driver`` fixture (``tests/conftest.py``) to run a test body under
each driver, and :func:`assert_drivers_agree` when the point is that the two
agree.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Union

from langgoap import ActionSpec, GoapGraph
from langgoap.graph.state import ActionResult
from langgoap.planner.types import Plan
from langgoap.tracing import NullTracer

# --------------------------------------------------------------------------- steps


@dataclass(frozen=True)
class Invoke:
    """``graph.invoke`` / ``graph.ainvoke``."""

    goal: Any = None
    world_state: dict[str, Any] | None = None
    config: dict[str, Any] | None = None


@dataclass(frozen=True)
class Start:
    """``graph.start`` / ``graph.astart``."""

    world_state: dict[str, Any] | None = None
    thread_id: str = "t"
    goal: Any = None
    fresh: bool = False


@dataclass(frozen=True)
class Notify:
    """``graph.notify`` / ``graph.anotify``."""

    event: Any = None
    thread_id: str = "t"


@dataclass(frozen=True)
class Resume:
    """``graph.resume`` / ``graph.aresume``."""

    value: Any = True
    thread_id: str = "t"


@dataclass(frozen=True)
class Do:
    """Change the outside world (a sensor's source) between two steps."""

    fn: Callable[[], None]


Step = Union[Invoke, Start, Notify, Resume, Do]


@dataclass
class Outcome:
    """What one step returned, and what its thread waited for afterwards."""

    result: Any
    waiting: dict[str, Any] | None = None


# --------------------------------------------------------------------------- drivers


def _thread_id(step: Step) -> str | None:
    return getattr(step, "thread_id", None)


def _waiting(graph: GoapGraph, step: Step) -> dict[str, Any] | None:
    thread_id = _thread_id(step)
    return graph.waiting(thread_id) if thread_id is not None else None


async def _awaiting(graph: GoapGraph, step: Step) -> dict[str, Any] | None:
    """The async driver asks ``awaiting``, as an async-only checkpointer needs."""
    thread_id = _thread_id(step)
    return await graph.awaiting(thread_id) if thread_id is not None else None


class Driver:
    """Runs a scenario's steps with the sync or the async graph methods."""

    def __init__(self, name: str) -> None:
        if name not in ("sync", "async"):
            raise ValueError(f"driver must be 'sync' or 'async', got {name!r}")
        self.name = name

    def __repr__(self) -> str:
        return f"Driver({self.name!r})"

    def invoke(
        self,
        graph: GoapGraph,
        goal: Any = None,
        world_state: Any = None,
        config: dict[str, Any] | None = None,
    ) -> Any:
        """Shorthand for a one-step scenario: run the graph to the end."""
        return self.run(graph, [Invoke(goal, world_state, config)])[0].result

    def invoke_nl(self, graph: GoapGraph, request: str, **kwargs: Any) -> Any:
        """``graph.invoke_nl`` / ``graph.ainvoke_nl``."""
        if self.name == "sync":
            return graph.invoke_nl(request, **kwargs)
        return asyncio.run(graph.ainvoke_nl(request, **kwargs))

    def invoke_compiled(
        self, compiled: Any, state: Any, config: Any = None, **kwargs: Any
    ) -> Any:
        """``compiled.invoke`` / ``compiled.ainvoke`` on a compiled graph."""
        if self.name == "sync":
            return compiled.invoke(state, config, **kwargs)
        return asyncio.run(compiled.ainvoke(state, config, **kwargs))

    def run(self, graph: GoapGraph, steps: list[Step]) -> list[Outcome]:
        if self.name == "sync":
            return [self._step_sync(graph, step) for step in steps]
        return asyncio.run(self._run_async(graph, steps))

    @staticmethod
    def _step_sync(graph: GoapGraph, step: Step) -> Outcome:
        result: Any = None
        if isinstance(step, Invoke):
            result = graph.invoke(_goal(step), _world(step), step.config)
        elif isinstance(step, Start):
            result = graph.start(
                _world(step), thread_id=step.thread_id, goal=step.goal, fresh=step.fresh
            )
        elif isinstance(step, Notify):
            result = graph.notify(step.thread_id, step.event)
        elif isinstance(step, Resume):
            result = graph.resume(step.value, thread_id=step.thread_id)
        else:
            step.fn()
        return Outcome(result, _waiting(graph, step))

    @staticmethod
    async def _run_async(graph: GoapGraph, steps: list[Step]) -> list[Outcome]:
        # One event loop for the whole scenario: the thread API serialises
        # runs per graph, and that machinery may be bound to the loop.
        outcomes = []
        for step in steps:
            result: Any = None
            if isinstance(step, Invoke):
                result = await graph.ainvoke(_goal(step), _world(step), step.config)
            elif isinstance(step, Start):
                result = await graph.astart(
                    _world(step),
                    thread_id=step.thread_id,
                    goal=step.goal,
                    fresh=step.fresh,
                )
            elif isinstance(step, Notify):
                result = await graph.anotify(step.thread_id, step.event)
            elif isinstance(step, Resume):
                result = await graph.aresume(step.value, thread_id=step.thread_id)
            else:
                step.fn()
            outcomes.append(Outcome(result, await _awaiting(graph, step)))
        return outcomes


def _goal(step: Invoke) -> Any:
    return step.goal


def _world(step: Invoke | Start) -> dict[str, Any] | None:
    # A fresh copy per run: a driver must never see the other's mutations.
    return dict(step.world_state) if step.world_state is not None else None


DRIVERS = ("sync", "async")


# --------------------------------------------------------------------------- tracer


@dataclass
class EventRecorder(NullTracer):
    """Records every tracer hook under one name, whichever driver called it.

    ``aon_action_start`` and ``on_action_start`` both record
    ``("action_start", <action name>)``: the drivers must emit the same
    events, not the same coroutine-ness.  Timings are dropped.
    """

    events: list[tuple[Any, ...]] = field(default_factory=list)

    def _add(self, *event: Any) -> None:
        self.events.append(event)

    # Hooks are defined below for both prefixes; see _install_hooks.


def _detail(hook: str, args: tuple[Any, ...]) -> tuple[Any, ...]:
    """The comparable part of a hook's arguments."""
    if hook in ("action_start", "action_retry"):
        return (args[0].name,) if isinstance(args[0], ActionSpec) else ()
    if hook == "action_complete":
        result = args[0]
        history = result.get("execution_history") or []
        last = history[-1] if history else None
        name = (
            last.action_name
            if isinstance(last, ActionResult)
            else (last or {}).get("action_name")
        )
        return (name, result.get("status"))
    if hook == "plan_start":
        return (args[2],)  # strategy name
    if hook in ("plan_complete", "replan"):
        plan = args[1] if hook == "replan" else args[0]
        names = tuple(plan.action_names) if isinstance(plan, Plan) else None
        return (args[0], names) if hook == "replan" else (names,)
    if hook in ("plan_failed", "strategy_chosen", "search_dead_end"):
        return (args[0],)
    if hook == "sensor_complete":
        # repr keeps the event hashable, so events compare as a multiset too.
        return (args[0], repr(sorted((args[1] or {}).items())))
    if hook == "search_complete":
        return (args[0], args[2])  # nodes explored, found
    return ()


_HOOKS = (
    "plan_start",
    "plan_complete",
    "plan_failed",
    "action_start",
    "action_complete",
    "action_retry",
    "strategy_chosen",
    "replan",
    "goal_achieved",
    "sensor_complete",
    "search_expand",
    "search_dead_end",
    "search_complete",
)


def _install_hooks() -> None:
    for hook in _HOOKS:

        def sync_hook(
            self: EventRecorder, *args: Any, _hook: str = hook, **kwargs: Any
        ) -> None:
            self._add(_hook, *_detail(_hook, args))

        async def async_hook(
            self: EventRecorder, *args: Any, _hook: str = hook, **kwargs: Any
        ) -> None:
            self._add(_hook, *_detail(_hook, args))

        setattr(EventRecorder, f"on_{hook}", sync_hook)
        setattr(EventRecorder, f"aon_{hook}", async_hook)


_install_hooks()


# --------------------------------------------------------------------------- compare


def observable(result: Any) -> dict[str, Any] | None:
    """Everything a caller can observe of one result, minus timing."""
    if result is None:
        return None
    history = [
        (
            (h.action_name, h.success, h.error)
            if isinstance(h, ActionResult)
            else (h["action_name"], h["success"], h["error"])
        )
        for h in result.get("execution_history", [])
    ]
    plan = result.get("plan")
    plan_names = (
        plan.action_names
        if isinstance(plan, Plan)
        else [a["name"] for a in plan["actions"]] if plan else None
    )
    goal = result.get("goal")
    return {
        "status": result.get("status"),
        "history": history,
        "world_state": result.get("world_state"),
        "plan": plan_names,
        "replan_count": result.get("replan_count"),
        "replan_reason": result.get("replan_reason"),
        "failure_replan_count": result.get("failure_replan_count"),
        "replan_kind": result.get("replan_kind"),
        "replan_counts_by_kind": result.get("replan_counts_by_kind"),
        "blacklisted_actions": result.get("blacklisted_actions"),
        "action_failure_counts": result.get("action_failure_counts"),
        "skipped_subgoals": result.get("skipped_subgoals"),
        "current_subgoal_index": result.get("current_subgoal_index"),
        "no_plan_explanation": result.get("no_plan_explanation"),
        "goal": goal.to_dict() if hasattr(goal, "to_dict") else goal,
    }


Scenario = Callable[[EventRecorder], tuple[GoapGraph, list[Step]]]


@dataclass
class Run:
    """One driver's run of a scenario."""

    outcomes: list[Outcome]
    events: list[tuple[Any, ...]]

    @property
    def result(self) -> Any:
        """The last step's result: usually the one a test asserts on."""
        return self.outcomes[-1].result


def run_scenario(scenario: Scenario, driver: Driver) -> Run:
    recorder = EventRecorder()
    graph, steps = scenario(recorder)
    return Run(driver.run(graph, steps), recorder.events)


def assert_drivers_agree(scenario: Scenario, *, ordered_events: bool = True) -> Run:
    """Run ``scenario`` under both drivers and assert they agree.

    ``scenario`` is called once per driver, so it must build fresh state
    (graph, outside world) each time.  With ``ordered_events=False`` the
    tracer events are compared as a multiset: members of a parallel wave
    run concurrently under ``ainvoke``, so their events interleave.

    Returns the sync run, for assertions on what both drivers did.
    """
    sync = run_scenario(scenario, Driver("sync"))
    async_ = run_scenario(scenario, Driver("async"))

    sync_steps = [(observable(o.result), o.waiting) for o in sync.outcomes]
    async_steps = [(observable(o.result), o.waiting) for o in async_.outcomes]
    assert async_steps == sync_steps
    if ordered_events:
        assert async_.events == sync.events
    else:
        assert Counter(async_.events) == Counter(sync.events)
    return sync
