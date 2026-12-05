"""Planning strategies as sans-IO step functions (#146).

A planning search is CPU-bound and stays plain code.  What a strategy may
need from outside, the I/O, is *yielded* instead of performed, and the
caller's driver (:func:`~langgoap._sansio.drive_sync` or
:func:`~langgoap._sansio.drive_async`) answers it:

* :class:`SearchEvent`: report a search event to a tracer, through its
  ``on_<name>`` hook on the sync path and its ``aon_<name>`` hook on the
  async path.
* :class:`RunStrategy`: run a strategy that is not a step function, through
  its ``plan`` on the sync path and, when it has one, its ``aplan`` on the
  async path.
* :class:`RunInWorker`: run a blocking callable in a worker thread and wait
  for it at most until a deadline, answered with a :class:`WorkerResult`.
  The sync path blocks on the thread; the async path awaits it, so the
  event loop keeps running other tasks meanwhile.

The contract a strategy implements is still
:class:`~langgoap.planner.strategy.PlanningStrategy`: a ``plan`` method,
plus an optional ``aplan`` coroutine that the async path awaits instead.
A strategy whose work interleaves with I/O, or that wraps other strategies,
subclasses :class:`SteppedStrategy` and implements :meth:`~SteppedStrategy.plan_steps`;
``plan`` and ``aplan`` are derived from it.  To run a strategy it wraps, a
step function writes ``plan = yield from strategy_steps(inner, ...)``, which
forwards the inner strategy's own requests, so the ``aplan`` of a strategy
inside a router is awaited under ``ainvoke``.

The graph's planner node runs every strategy through :func:`strategy_steps`,
so planning under ``ainvoke`` happens on the event loop with no thread
bridge; only the answers to the requests differ between the two paths.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Mapping

from langgoap._sansio import Steps, drive_async, drive_sync, ok

if TYPE_CHECKING:
    from langgoap.actions import ActionSpec
    from langgoap.goals import GoalSpec
    from langgoap.planner.types import Plan
    from langgoap.state import PlanningState


@dataclass(frozen=True)
class SearchEvent:
    """Report ``name`` to ``tracer``: ``on_<name>`` or ``aon_<name>``.

    A tracer without the hook is skipped, so a plain object that defines
    only some of the search hooks works on both paths.
    """

    tracer: Any
    name: str
    args: tuple[Any, ...] = ()


@dataclass(frozen=True)
class RunStrategy:
    """Run ``strategy``, which is not a step function, once.

    ``awaitable`` is ``True`` when the async path should await the
    strategy's ``aplan`` rather than call its ``plan``.
    """

    strategy: Any
    start: PlanningState
    goal: GoalSpec
    actions: list[ActionSpec]
    kwargs: Mapping[str, Any] = field(default_factory=dict)
    awaitable: bool = False


@dataclass(frozen=True)
class RunInWorker:
    """Call ``fn()`` in a worker thread, waiting at most ``timeout_s`` seconds.

    The answer is a :class:`WorkerResult`.  A call still running at the
    deadline is abandoned, not interrupted (Python cannot stop a thread):
    it finishes in the background and its result is dropped.  ``fn`` runs
    in a copy of the caller's context, so context variables (the run's
    config, ``strict_costs``) are seen in the thread.  An exception ``fn``
    raises before the deadline is the request's error.
    """

    fn: Callable[[], Any]
    timeout_s: float | None = None


@dataclass(frozen=True)
class WorkerResult:
    """What a :class:`RunInWorker` request produced by its deadline."""

    finished: bool
    value: Any = None


def _worker_pool() -> concurrent.futures.ThreadPoolExecutor:
    # One thread per call, so an abandoned call never delays another.
    return concurrent.futures.ThreadPoolExecutor(
        max_workers=1, thread_name_prefix="langgoap-worker"
    )


def _run_in_worker_sync(request: RunInWorker) -> WorkerResult:
    pool = _worker_pool()
    try:
        context = contextvars.copy_context()
        future = pool.submit(context.run, request.fn)
        done, _ = concurrent.futures.wait([future], timeout=request.timeout_s)
        if not done:
            return WorkerResult(finished=False)
        return WorkerResult(finished=True, value=future.result())
    finally:
        # Never block the caller on the worker; drop queued work.
        pool.shutdown(wait=False, cancel_futures=True)


async def _run_in_worker_async(request: RunInWorker) -> WorkerResult:
    pool = _worker_pool()
    try:
        context = contextvars.copy_context()
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(pool, context.run, request.fn)
        done, _ = await asyncio.wait({future}, timeout=request.timeout_s)
        if not done:
            # Detach: the thread runs on, and its outcome is never read.
            future.cancel()
            return WorkerResult(finished=False)
        return WorkerResult(finished=True, value=future.result())
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


class SteppedStrategy(ABC):
    """Base class for a strategy written as a step function.

    Implement :meth:`plan_steps`: a generator that yields
    :class:`SearchEvent` / :class:`RunStrategy` / :class:`RunInWorker`
    requests (directly, or
    through ``yield from strategy_steps(...)`` for a strategy it wraps) and
    returns the plan.  :meth:`plan` and :meth:`aplan` drive it.

    A subclass that overrides ``plan`` (or ``aplan``) is run through the
    override instead of its steps, so an overridden ``plan`` is always the
    one called (#132).
    """

    __slots__ = ()

    @abstractmethod
    def plan_steps(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Steps[Plan | None]:
        """Yield this strategy's I/O requests and return its plan."""

    def plan(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Plan | None:
        """Run :meth:`plan_steps`, answering its requests synchronously."""
        steps = self.plan_steps(
            start,
            goal,
            actions,
            blacklisted_actions=blacklisted_actions,
            prior_plan=prior_plan,
            current_step=current_step,
        )
        return drive_sync(steps, answer_sync)

    async def aplan(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Plan | None:
        """Run :meth:`plan_steps`, awaiting the answers to its requests."""
        steps = self.plan_steps(
            start,
            goal,
            actions,
            blacklisted_actions=blacklisted_actions,
            prior_plan=prior_plan,
            current_step=current_step,
        )
        result: Plan | None = await drive_async(steps, answer_async)
        return result


def strategy_steps(
    strategy: Any,
    start: PlanningState,
    goal: GoalSpec,
    actions: list[ActionSpec],
    **kwargs: Any,
) -> Steps[Plan | None]:
    """Run any strategy as steps: ``plan = yield from strategy_steps(...)``.

    A :class:`SteppedStrategy` that keeps the derived ``plan`` / ``aplan``
    has its :meth:`~SteppedStrategy.plan_steps` inlined; any other strategy
    becomes one :class:`RunStrategy` request.  ``kwargs`` are passed on as
    given (``blacklisted_actions``, and ``prior_plan`` / ``current_step``
    on a repair).
    """
    cls = type(strategy)
    stepped = isinstance(strategy, SteppedStrategy)
    own_plan = stepped and cls.plan is SteppedStrategy.plan
    own_aplan = stepped and cls.aplan is SteppedStrategy.aplan
    if own_plan and own_aplan:
        result: Plan | None = yield from strategy.plan_steps(
            start, goal, actions, **kwargs
        )
        return result
    # An ``aplan`` derived from steps would bypass an overridden ``plan``.
    awaitable = hasattr(strategy, "aplan") and not (stepped and own_aplan)
    request = RunStrategy(strategy, start, goal, actions, kwargs, awaitable)
    planned: Plan | None = ok((yield request))
    return planned


def _planning_kwargs(
    blacklisted_actions: list[str] | None,
    prior_plan: Plan | None,
    current_step: int,
) -> dict[str, Any]:
    """The keyword arguments a wrapper passes to the strategy it wraps.

    The repair kwargs go along only when there is a prior plan, so a user
    strategy whose ``plan`` predates them keeps working on initial plans.
    """
    kwargs: dict[str, Any] = {"blacklisted_actions": blacklisted_actions}
    if prior_plan is not None:
        kwargs["prior_plan"] = prior_plan
        kwargs["current_step"] = current_step
    return kwargs


def answer_sync(request: Any) -> Any:
    """Answer a strategy request on the sync path."""
    if isinstance(request, SearchEvent):
        hook = getattr(request.tracer, f"on_{request.name}", None)
        return hook(*request.args) if hook is not None else None
    if isinstance(request, RunStrategy):
        return request.strategy.plan(
            request.start, request.goal, request.actions, **request.kwargs
        )
    if isinstance(request, RunInWorker):
        return _run_in_worker_sync(request)
    raise TypeError(f"unknown planning request: {request!r}")


async def answer_async(request: Any) -> Any:
    """Answer a strategy request on the async path."""
    if isinstance(request, SearchEvent):
        hook = getattr(request.tracer, f"aon_{request.name}", None)
        return await hook(*request.args) if hook is not None else None
    if isinstance(request, RunStrategy):
        if request.awaitable:
            return await request.strategy.aplan(
                request.start, request.goal, request.actions, **request.kwargs
            )
        return request.strategy.plan(
            request.start, request.goal, request.actions, **request.kwargs
        )
    if isinstance(request, RunInWorker):
        return await _run_in_worker_async(request)
    raise TypeError(f"unknown planning request: {request!r}")


__all__ = [
    "RunInWorker",
    "RunStrategy",
    "SearchEvent",
    "SteppedStrategy",
    "WorkerResult",
    "strategy_steps",
]
