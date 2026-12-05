"""LangGraph executor node \u2014 runs the current action in the plan."""

from __future__ import annotations

import asyncio
import inspect
import random
import time
from dataclasses import dataclass
from typing import Any, Iterable

from langgraph.errors import GraphBubbleUp

from langgoap._sansio import Outcome, Steps, drive_async, drive_sync
from langgoap._worker import run_in_worker
from langgoap.actions import ActionSpec, ensure_unique_action_names
from langgoap.graph.nodes._execution import (
    HistoryState,
    Observation,
    StillWaiting,
    _build_failure,
    _build_guard_block,
    _build_success,
    _check_human_approval,
    _compact_history,
    _is_prepared,
    _planning_keys_for,
    _prepare_execution,
    _settle_wait,
    _still_waiting,
    _validate_history_state,
)
from langgoap.graph.nodes._helpers import logger
from langgoap.graph.state import GoapState, rehydrate_state, serialize_updates
from langgoap.guards import (
    ActionGuard,
    AsyncActionGuard,
    has_blocking_failure,
    run_guards_async,
    run_guards_sync,
)
from langgoap.planner.transitions import TransitionModel
from langgoap.sensors import AsyncSensor, Sensor
from langgoap.tracing import NullTracer, PlanningTracer, SafeTracerProxy


class GoapExecutor:
    """LangGraph node that executes the current action in the plan.

    Runs ``plan.actions[current_step]``, updates world_state with the
    action's effects, and appends to execution_history.

    Both sync (:meth:`__call__`) and async (:meth:`acall`) paths share the
    same pre-condition checks, result building, and failure handling via the
    module-level helpers :func:`_prepare_execution`, :func:`_apply_result`,
    :func:`_build_success`, and :func:`_build_failure`.

    Args:
        tracer: Optional :class:`PlanningTracer` invoked around each
            action execution.
        guards: Optional list of :class:`~langgoap.guards.ActionGuard` or
            :class:`~langgoap.guards.AsyncActionGuard` objects evaluated
            *before* each action executes.  A ``WARN``-severity failure is
            logged but execution continues.  A ``BLOCK``-severity failure
            aborts the action and immediately blacklists it (equivalent to
            ``max_retries + 1`` failures), triggering replanning via the
            observer.
        transition_model: Optional
            :class:`~langgoap.planner.transitions.TransitionModel` that
            drives runtime effects when an action's ``execute`` callable
            returns ``None`` (or is absent).  Dict returns from ``execute``
            remain authoritative.  Pair with a seeded ``rng`` for
            reproducible stochastic rollouts.
        rng: Optional ``random.Random`` forwarded to
            ``transition_model.sample``.  When omitted, a single
            ``random.Random()`` is created at construction time and
            reused for every action \u2014 callers who want true
            reproducibility should pass a seeded instance.  QoS back-off
            jitter uses a separate, unseeded stream, so retries never
            perturb the sampled effects.
        history_state: What each ``ActionResult`` keeps of the world state:
            ``"full"`` (default) both complete snapshots, ``"delta"`` only
            the keys the action changed with their prior values, or
            ``"planning"`` only planning-relevant keys.  Bounds checkpoint
            growth with rich world states (issue #74); the realised cost is
            recorded separately, so accounting is unaffected.
        sensors: The graph's sensors, asked after an action when
            ``effects="observed"`` and by every wait (issue #96).
        effects: ``"declared"`` (default) believes a returned dict, else the
            declared effects.  ``"merged"`` applies the declared effects and
            merges a returned dict on top.  ``"observed"`` does the same, then
            lets the sensors overrule them for the action's keys.
        always_observe: State keys read from the sensors after every action,
            besides each action's effect keys and ``ActionSpec.observe``.
    """

    def __init__(
        self,
        *,
        tracer: PlanningTracer | None = None,
        guards: list[ActionGuard | AsyncActionGuard] | None = None,
        transition_model: TransitionModel | None = None,
        rng: random.Random | None = None,
        actions: list[ActionSpec] | None = None,
        history_state: HistoryState = "full",
        sensors: list[Sensor | AsyncSensor] | None = None,
        effects: str = "declared",
        always_observe: Iterable[str] = (),
    ) -> None:
        self._history_state = _validate_history_state(history_state)
        # Wrap the tracer in SafeTracerProxy at construction so call
        # sites can invoke hooks directly (``self._tracer.on_X(...)``)
        # without per-call try/except scaffolding.  Idempotent if the
        # caller already passed a SafeTracerProxy.
        self._tracer: PlanningTracer = SafeTracerProxy(tracer or NullTracer())
        self._observation = Observation(
            sensors,
            effects=effects,
            always_observe=always_observe,
            tracer=self._tracer,
        )
        self._guards: list[ActionGuard | AsyncActionGuard] = guards or []
        self._transition_model: TransitionModel | None = transition_model
        self._rng: random.Random = rng if rng is not None else random.Random()
        # Back-off jitter draws from its own stream so a retry never shifts
        # the seeded ``transition_model.sample`` sequence (#64).
        self._backoff_rng = random.Random()
        # Optional source-of-truth action map for rebinding fields the
        # serializer cannot round-trip (callable execute, Pydantic
        # type references on require_human_approval, human_input_key
        # strings, qos).  Restored by :meth:`_rebind` before each
        # action runs.
        if actions:
            ensure_unique_action_names(actions)
        self._actions: dict[str, ActionSpec] = (
            {a.name: a for a in actions} if actions else {}
        )

    def _rebind(self, action: ActionSpec) -> ActionSpec:
        """Restore the live ``ActionSpec`` for ``action.name`` if known.

        Falls back to the supplied ``action`` when the executor was
        constructed without an action list (the legacy case).  Mirrors
        the planner-side rebind for fields the serializer drops on the
        way through msgpack.
        """
        return self._actions.get(action.name, action)

    def __call__(self, state: GoapState) -> dict[str, Any]:
        # Channel values are JSON-native: rehydrate on entry and
        # serialise the update on exit.
        return serialize_updates(
            self._call_typed(rehydrate_state(state, self._actions))
        )

    def _compact(self, result: dict[str, Any], state: GoapState) -> dict[str, Any]:
        """Apply ``history_state`` to the history entries of an update."""
        if self._history_state == "full":
            return result
        keys = (
            _planning_keys_for(state, state.get("plan"), self._actions.values())
            if self._history_state == "planning"
            else None
        )
        return _compact_history(result, self._history_state, keys)

    def _call_typed(self, state: GoapState) -> dict[str, Any]:
        return self._compact(self._run_sync(state), state)

    def _run_sync(self, state: GoapState) -> dict[str, Any]:
        prep = _prepare_execution(state)
        if isinstance(prep, dict):
            return prep
        world_state, plan_obj, current_step, action = prep
        action = self._rebind(action)
        try:
            result = drive_sync(
                self._act_steps(state, world_state, plan_obj, current_step, action),
                self._answer_sync,
            )
        except StillWaiting as still:
            # Nothing the wait watches has changed: no step, no record.  The
            # observer routes back to this step and the wait pauses again.
            return _still_waiting(still)
        return _settle_wait(action, result)

    def _act_steps(
        self,
        state: GoapState,
        world_state: dict[str, Any],
        plan_obj: Any,
        current_step: int,
        action: ActionSpec,
    ) -> Steps[dict[str, Any]]:
        """One action step, sans-IO: the sync and async paths both run this.

        Yields a request for everything that calls user code (tracer hooks,
        guards, the action itself, backoff sleeps, settling the observed
        effects) and receives its :class:`~langgoap._sansio.Outcome`; see
        :meth:`_answer_sync` / :meth:`_answer_async`.  The human-approval
        ``interrupt()`` is LangGraph's, the same on both paths, so it stays
        inline.
        """
        logger.debug(
            "Executing action %r (step %d/%d)",
            action.name,
            current_step + 1,
            len(plan_obj),
        )
        _ok((yield _TraceStart(action, world_state)))
        state_before = dict(world_state)

        # GuardRails: run all registered guards before executing.
        if self._guards:
            guard_results = _ok((yield _RunGuards(action, world_state)))
            if has_blocking_failure(guard_results):
                result = _build_guard_block(
                    action,
                    guard_results,
                    state_before,
                    world_state,
                    failure_counts=state.get("action_failure_counts", {}),
                )
                _ok((yield _TraceComplete(result)))
                return result

        # Human-in-the-loop gate: interrupt() raises GraphInterrupt on
        # first pass (checkpointer persists state); returns the resume
        # payload on the second pass.
        denial = _check_human_approval(
            action,
            world_state,
            state_before,
            failure_counts=state.get("action_failure_counts", {}),
        )
        if denial is not None:
            _ok((yield _TraceComplete(denial)))
            return denial
        # The state the action runs in includes the operator's answer (#75).
        state_before = dict(world_state)

        try:
            raw = None  # a wait sent back to its step after a resume: prepared
            if not _is_prepared(state, action):
                _ok((yield _Runnable(action)))
                raw = yield from _retry_steps(action, world_state, self._backoff_rng)
            returned_dict = _ok((yield _Settle(raw, action, world_state)))
            result = _build_success(
                action,
                current_step,
                state_before,
                world_state,
                check_effects=returned_dict,
            )
        except GraphBubbleUp:  # interrupt() inside an action: LangGraph pauses
            raise
        except StillWaiting:
            raise  # handled by _run_sync / _run_async
        except Exception as e:
            result = _build_failure(action, e, state_before, world_state)
        _ok((yield _TraceComplete(result)))
        return result

    def _answer_sync(self, request: Any) -> Any:
        """Answer one :meth:`_act_steps` request on the sync path."""
        if isinstance(request, _TraceStart):
            return self._tracer.on_action_start(request.action, request.world_state)
        if isinstance(request, _TraceComplete):
            return self._tracer.on_action_complete(request.result)
        if isinstance(request, _RunGuards):
            return run_guards_sync(self._guards, request.action, request.world_state)
        if isinstance(request, _Settle):
            return self._observation.settle_sync(
                request.raw,
                request.action,
                request.world_state,
                transition_model=self._transition_model,
                rng=self._rng,
            )
        return _answer_retry_sync(request, self._tracer)

    async def _answer_async(self, request: Any) -> Any:
        """Answer one :meth:`_act_steps` request on the async path."""
        if isinstance(request, _TraceStart):
            return await self._tracer.aon_action_start(
                request.action, request.world_state
            )
        if isinstance(request, _TraceComplete):
            return await self._tracer.aon_action_complete(request.result)
        if isinstance(request, _RunGuards):
            return await run_guards_async(
                self._guards, request.action, request.world_state
            )
        if isinstance(request, _Settle):
            return await self._observation.settle_async(
                request.raw,
                request.action,
                request.world_state,
                transition_model=self._transition_model,
                rng=self._rng,
            )
        return await _answer_retry_async(request, self._tracer)

    async def acall(self, state: GoapState) -> dict[str, Any]:
        """Async variant of the executor node.

        Uses :func:`async_execute_action` to resolve the best callable:
        1. ``action.aexecute`` (explicit async callable)
        2. ``action.execute`` if it is a coroutine function
        3. ``action.execute`` via ``loop.run_in_executor`` (sync in thread)
        4. No callable \u2014 declared effects applied
        """
        return serialize_updates(
            await self._acall_typed(rehydrate_state(state, self._actions))
        )

    async def _acall_typed(self, state: GoapState) -> dict[str, Any]:
        return self._compact(await self._run_async(state), state)

    async def _run_async(self, state: GoapState) -> dict[str, Any]:
        prep = _prepare_execution(state)
        if isinstance(prep, dict):
            return prep
        world_state, plan_obj, current_step, action = prep
        action = self._rebind(action)
        try:
            result = await drive_async(
                self._act_steps(state, world_state, plan_obj, current_step, action),
                self._answer_async,
            )
        except StillWaiting as still:
            return _still_waiting(still)  # see _run_sync
        return _settle_wait(action, result)


# --------------------------------------------------------------------------- requests
#
# What :meth:`GoapExecutor._act_steps` and :func:`_retry_steps` ask a driver
# to do.  Each is answered with an Outcome; see langgoap._sansio.


@dataclass(frozen=True)
class _TraceStart:
    action: ActionSpec
    world_state: dict[str, Any]


@dataclass(frozen=True)
class _TraceComplete:
    result: dict[str, Any]


@dataclass(frozen=True)
class _RunGuards:
    action: ActionSpec
    world_state: dict[str, Any]


@dataclass(frozen=True)
class _Runnable:
    """Can this path run the action at all?  Raises if not (never retried)."""

    action: ActionSpec


@dataclass(frozen=True)
class _Attempt:
    action: ActionSpec
    world_state: dict[str, Any]


@dataclass(frozen=True)
class _Retried:
    action: ActionSpec
    attempt: int
    error: Exception
    backoff_ms: float


@dataclass(frozen=True)
class _Sleep:
    seconds: float


@dataclass(frozen=True)
class _Settle:
    raw: Any
    action: ActionSpec
    world_state: dict[str, Any]


def _ok(outcome: Outcome) -> Any:
    """The outcome's value; its error is raised in the step function."""
    if outcome.error is not None:
        raise outcome.error
    return outcome.value


def _retry_steps(
    action: ActionSpec,
    world_state: dict[str, Any],
    rng: random.Random | None,
) -> Steps[Any]:
    """The retry loop dictated by ``action.qos``, sans-IO.

    When ``action.qos`` is ``None`` this is a single attempt.  Otherwise
    the action is attempted up to ``qos.max_attempts`` times; before each
    retry the tracer hears ``on_action_retry`` and the driver sleeps
    ``qos.compute_backoff_ms(attempt)``.  Returns the raw result of the
    successful attempt, or raises the last error.  An ``interrupt()`` in
    the action (``GraphBubbleUp``) is never retried.
    """
    qos = action.qos
    max_attempts = qos.max_attempts if qos is not None else 1
    backoff_rng = rng if rng is not None else random.Random()
    for attempt in range(1, max_attempts + 1):
        outcome = yield _Attempt(action, world_state)
        error = outcome.error
        if error is None:
            return outcome.value
        if (
            isinstance(error, GraphBubbleUp)
            or qos is None
            or not qos.should_retry(error, attempt)  # False on the last attempt
        ):
            raise error
        backoff_ms = qos.compute_backoff_ms(attempt, rng=backoff_rng)
        _ok((yield _Retried(action, attempt, error, backoff_ms)))
        _ok((yield _Sleep(backoff_ms / 1000.0)))
    raise AssertionError("unreachable: should_retry is False on the last attempt")


def _check_sync_runnable(action: ActionSpec) -> None:
    if action.aexecute is not None and action.execute is None:
        raise RuntimeError(
            f"Action {action.name!r} is async-only (aexecute is set, "
            "execute is None). Use GoapGraph.ainvoke() or "
            "compiled.ainvoke() to run async actions."
        )
    if action.execute is not None and inspect.iscoroutinefunction(action.execute):
        raise RuntimeError(
            f"Action {action.name!r} has an async execute callable. "
            "Use GoapGraph.ainvoke() or compiled.ainvoke() instead."
        )


def _answer_retry_sync(request: Any, tracer: PlanningTracer) -> Any:
    if isinstance(request, _Attempt):
        execute = request.action.execute
        return execute(request.world_state) if execute is not None else None
    if isinstance(request, _Retried):
        return tracer.on_action_retry(
            request.action, request.attempt, request.error, request.backoff_ms
        )
    if isinstance(request, _Sleep):
        return time.sleep(request.seconds)
    if isinstance(request, _Runnable):
        return _check_sync_runnable(request.action)
    raise TypeError(f"unknown executor request: {request!r}")


async def _answer_retry_async(request: Any, tracer: PlanningTracer) -> Any:
    if isinstance(request, _Attempt):
        return await async_execute_action(request.action, request.world_state)
    if isinstance(request, _Retried):
        return await tracer.aon_action_retry(
            request.action, request.attempt, request.error, request.backoff_ms
        )
    if isinstance(request, _Sleep):
        return await asyncio.sleep(request.seconds)
    if isinstance(request, _Runnable):
        return None  # every action can run on the async path
    raise TypeError(f"unknown executor request: {request!r}")


def _execute_with_retries_sync(
    action: ActionSpec,
    world_state: dict[str, Any],
    *,
    tracer: PlanningTracer,
    rng: random.Random | None,
) -> Any:
    """Run ``action`` with its QoS retry loop on the sync path.

    Raises ``RuntimeError`` (without retrying) for an action only the async
    path can run.  See :func:`_retry_steps`.
    """
    _check_sync_runnable(action)
    return drive_sync(
        _retry_steps(action, world_state, rng),
        lambda request: _answer_retry_sync(request, tracer),
    )


async def _execute_with_retries_async(
    action: ActionSpec,
    world_state: dict[str, Any],
    *,
    tracer: PlanningTracer,
    rng: random.Random | None,
) -> Any:
    """Async sibling of :func:`_execute_with_retries_sync`."""
    return await drive_async(
        _retry_steps(action, world_state, rng),
        lambda request: _answer_retry_async(request, tracer),
    )


async def async_execute_action(action: ActionSpec, world_state: dict[str, Any]) -> Any:
    """Resolve and await the best async callable for *action*.

    Resolution priority:
    1. ``action.aexecute`` \u2014 explicit async callable (highest priority)
    2. ``action.execute`` if it is a coroutine function
    3. ``action.execute`` run in the default thread-pool executor (sync \u2192 async)
    4. No callable \u2014 returns ``None``; caller applies declared effects

    This is a public helper so that advanced callers (e.g. custom executors,
    test utilities) can reuse the resolution logic without duplicating it.
    """
    if action.aexecute is not None:
        return await action.aexecute(world_state)
    if action.execute is not None:
        if inspect.iscoroutinefunction(action.execute):
            return await action.execute(world_state)
        return await run_in_worker(action.execute, world_state)
    return None


__all__ = ["GoapExecutor", "async_execute_action"]
