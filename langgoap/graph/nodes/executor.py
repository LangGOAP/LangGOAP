"""LangGraph executor node \u2014 runs the current action in the plan."""

from __future__ import annotations

import asyncio
import copy
import inspect
import random
import time
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from typing import (
    Any,
    Awaitable,
    Callable,
    Iterable,
    Iterator,
    Protocol,
    Sequence,
    TypeVar,
)

from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt

from langgoap._sansio import Batch, Steps, drive_async, drive_sync
from langgoap._worker import (
    await_with_deadline,
    call_with_deadline,
    run_in_daemon,
    run_in_worker,
)
from langgoap.actions import ActionContractError, ActionSpec, ensure_unique_action_names
from langgoap.callbacks import (
    LLM_ROLE_METADATA_KEY,
    LLMUsage,
    llm_role,
    llm_usage_scope,
)
from langgoap.goals import GoalSpec, MultiGoal
from langgoap.graph.nodes._execution import (
    OBSERVATION_REQUESTS,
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
    _SenseAll,
    _settle_wait,
    _still_waiting,
    _validate_history_state,
    warn_non_dict_return,
)
from langgoap.graph.nodes._helpers import (
    Hook,
    fire_hook_async,
    fire_hook_sync,
    logger,
    ok,
)
from langgoap.graph.nodes._injection import (
    call_with_injections,
    injections_for,
)
from langgoap.graph.nodes._once import arun_once, run_once
from langgoap.graph.state import GoapState, rehydrate_state, serialize_updates
from langgoap.guards import (
    ActionGuard,
    AsyncActionGuard,
    has_blocking_failure,
    run_guards_async,
    run_guards_sync,
)
from langgoap.idempotency import (
    attempt_key,
    check_outcome,
    human_outcome,
    idempotency_scope,
    reconcile_payload,
)
from langgoap.planner.transitions import TransitionModel
from langgoap.predicates import strict_equal
from langgoap.qos import ActionTimeoutError
from langgoap.sensors import AsyncSensor, Sensor
from langgoap.tracing import NullTracer, PlanningTracer, SafeTracerProxy
from langgoap.tracing._context import current_thread_id
from langgoap.types import FailureKind

R = TypeVar("R")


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
            ``"delta"`` (default) only the keys the action changed with
            their prior values, ``"full"`` both complete snapshots, or
            ``"planning"`` only planning-relevant keys.  Bounds checkpoint
            growth with rich world states (issue #74); the realised cost is
            recorded separately, so accounting is unaffected.
        sensors: The graph's sensors, asked after an action when
            ``effect_mode="observed"`` and by every wait (issue #96).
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
        history_state: HistoryState = "delta",
        sensors: list[Sensor | AsyncSensor] | None = None,
        effects: str = "declared",
        always_observe: Iterable[str] = (),
        strict_contracts: bool = False,
        goals: Sequence[GoalSpec | MultiGoal] = (),
    ) -> None:
        self._history_state = _validate_history_state(history_state)
        self._strict_contracts = strict_contracts
        # The graph's own goals, rebound by declarative form (#131).
        self._goals = tuple(goals)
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
            self._call_typed(
                rehydrate_state(state, self._actions, goals=self._goals, strict=True)
            )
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
        _log_step(action, current_step, plan_obj)
        try:
            result = drive_sync(
                act_steps(
                    self, state, world_state, current_step, action, at_most_once=True
                ),
                partial(answer_sync, self),
            )
        except StillWaiting as still:
            # Nothing the wait watches has changed: no step, no record.  The
            # observer routes back to this step and the wait pauses again.
            return _still_waiting(still)
        return _settle_wait(action, result)

    async def acall(self, state: GoapState) -> dict[str, Any]:
        """Async variant of the executor node.

        Uses :func:`async_execute_action` to resolve the best callable:
        1. ``action.aexecute`` (explicit async callable)
        2. ``action.execute`` if it is a coroutine function
        3. ``action.execute`` via ``loop.run_in_executor`` (sync in thread)
        4. No callable — declared effects applied
        """
        return serialize_updates(
            await self._acall_typed(
                rehydrate_state(state, self._actions, goals=self._goals, strict=True)
            )
        )

    async def _acall_typed(self, state: GoapState) -> dict[str, Any]:
        return self._compact(await self._run_async(state), state)

    async def _run_async(self, state: GoapState) -> dict[str, Any]:
        prep = _prepare_execution(state)
        if isinstance(prep, dict):
            return prep
        world_state, plan_obj, current_step, action = prep
        action = self._rebind(action)
        _log_step(action, current_step, plan_obj)
        try:
            result = await drive_async(
                act_steps(
                    self, state, world_state, current_step, action, at_most_once=True
                ),
                partial(answer_async, self),
            )
        except StillWaiting as still:
            return _still_waiting(still)  # see _run_sync
        return _settle_wait(action, result)


def _log_step(action: ActionSpec, current_step: int, plan_obj: Any) -> None:
    logger.debug(
        "Executing action %r (step %d/%d)", action.name, current_step + 1, len(plan_obj)
    )


class StepRunner(Protocol):
    """What :func:`act_steps` and its drivers need from an executor node."""

    _tracer: PlanningTracer
    _guards: list[ActionGuard | AsyncActionGuard]
    _observation: Observation
    _transition_model: TransitionModel | None
    _rng: random.Random
    _backoff_rng: random.Random
    _strict_contracts: bool


def act_steps(
    runner: StepRunner,
    state: GoapState,
    world_state: dict[str, Any],
    current_step: int,
    action: ActionSpec,
    *,
    at_most_once: bool,
) -> Steps[dict[str, Any]]:
    """One action step, sans-IO: both executors, sync and async, run this.

    Yields a request for everything that calls user code (tracer hooks,
    guards, the action itself and its ``reconcile``, backoff sleeps,
    settling the observed effects) and receives its
    :class:`~langgoap._sansio.Outcome`; see :func:`answer_sync` /
    :func:`answer_async`.  LangGraph's ``interrupt()`` (the approval gate, a
    human reconcile) is the same on both paths, so it stays inline.

    With *at_most_once* (the sequential executor, #141) the side-effecting
    steps are recorded so a resume replays them, the attempt's intent is
    recorded before ``execute``, an attempt a resume cut short is
    reconciled, and ``execute`` runs with its idempotency key.  A parallel
    wave runs its members concurrently, so it records none of them: a
    recorded step must never run concurrently with another.
    """
    # on_action_start and the guards run once per attempt, and the
    # attempt's intent is recorded before execute: a resume replays the
    # node from the top (#141).  An approval's interrupt() sits between
    # the two, so a gated action records its intent after the answer.
    key = _key_for(state, action) if at_most_once else None
    gated = bool(action.require_human_approval)
    fresh: list[bool] = []
    admit = _admit_steps(
        runner, action, world_state, fresh if at_most_once and not gated else None
    )
    guard_results = yield from _recorded(at_most_once, "goap_admit", admit)
    state_before = dict(world_state)

    if guard_results and has_blocking_failure(guard_results):
        result = _build_guard_block(
            action,
            guard_results,
            state_before,
            world_state,
            failure_counts=state.get("action_failure_counts", {}),
        )
        ok((yield Hook("action_complete", (result,))))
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
        ok((yield Hook("action_complete", (denial,))))
        return denial
    # The state the action runs in includes the operator's answer (#75).
    state_before = dict(world_state)
    if at_most_once and gated:
        yield from _recorded(True, "goap_intent", _intent_steps(fresh))

    # Times execute itself, from here on: the admission and an approval's
    # wait above are not the action's (#233).
    watch = _Stopwatch()
    llm_usage: dict[str, dict[str, Any]] | None = None
    try:
        if _is_prepared(state, action):
            # A wait sent back to its step after a resume: prepared already,
            # in an earlier step whose timing was never recorded.
            outcome: dict[str, Any] = {"outcome": "ran", "raw": None}
        else:
            run = _execute_steps(runner, action, world_state, key, not fresh, watch)
            # A wait pauses *after* its execute, so a resume replays it:
            # record the prepare step's outcome too.
            outcome = yield from _recorded(
                at_most_once and action.is_wait, "goap_execute", run
            )
        # A replayed outcome carries the timing and the model calls of the
        # run that recorded it.
        watch.elapsed_ms = outcome.get("duration_ms")
        llm_usage = outcome.get("llm_usage")
        _apply_changes(world_state, outcome)
        if outcome["outcome"] == "done":
            _assume_done(action, world_state, outcome)
            returned_dict = False
        else:
            returned_dict = yield from runner._observation.settle_steps(
                outcome["raw"],
                action,
                world_state,
                transition_model=runner._transition_model,
                rng=runner._rng,
            )
        result = _build_success(
            action,
            current_step,
            state_before,
            world_state,
            check_effects=returned_dict,
            failure_counts=state.get("action_failure_counts", {}),
            strict_contracts=runner._strict_contracts,
            duration_ms=watch.elapsed_ms,
        )
    except GraphBubbleUp:  # interrupt() inside an action: LangGraph pauses
        raise
    except ActionContractError:
        raise  # strict_contracts: a modeling error stops the run
    except StillWaiting:
        raise  # the node turns it into a step that changes nothing
    except Exception as e:
        result = _build_failure(
            action,
            e,
            state_before,
            world_state,
            (
                FailureKind.TIMEOUT
                if isinstance(e, ActionTimeoutError)
                else FailureKind.TRANSIENT
            ),
            duration_ms=watch.elapsed_ms,
        )
        llm_usage = watch.usage_dict()
    _record_usage(result, llm_usage)
    ok((yield Hook("action_complete", (result,))))
    return result


def _record_usage(
    result: dict[str, Any], llm_usage: dict[str, dict[str, Any]] | None
) -> None:
    """Put the attempt's model calls on the record it produced."""
    if llm_usage:
        for record in result.get("execution_history") or ():
            record.llm_usage = llm_usage


def _recorded(record: bool, name: str, steps: Steps[R]) -> Steps[R]:
    """*steps* as one recorded step (:class:`_Once`) if *record*, else inline."""
    if record:
        result: R = ok((yield _Once(name, steps)))
        return result
    return (yield from steps)


# -- at-most-once steps (#141) ---------------------------------------------


def _admit_steps(
    runner: StepRunner,
    action: ActionSpec,
    world_state: dict[str, Any],
    fresh: list[bool] | None,
) -> Steps[Any]:
    """``on_action_start`` and the guards; with *fresh*, also the intent."""
    if fresh is not None:
        _begin(fresh)
    ok((yield Hook("action_start", (action, world_state))))
    if not runner._guards:
        return []
    return ok((yield _RunGuards(action, world_state)))


def _execute_steps(
    runner: StepRunner,
    action: ActionSpec,
    world_state: dict[str, Any],
    key: str | None,
    resumed: bool,
    watch: _Stopwatch,
) -> Steps[dict[str, Any]]:
    """Run the action, or first reconcile an attempt a resume cut short.

    Returns the outcome to apply (see :func:`_ran` / :func:`_done`).  With a
    *key* every request is answered with it as the current idempotency key;
    without one (a parallel wave member) the action simply runs.  *watch*
    times each call of ``execute``.
    """
    if key is None:
        raw = yield from _run_steps(runner, action, world_state, watch)
        return {
            "outcome": "ran",
            "raw": raw,
            "duration_ms": watch.elapsed_ms,
            "llm_usage": watch.usage_dict(),
        }
    before = _snapshot(world_state, deep=action.is_wait)
    attempt = _attempt_steps(runner, action, world_state, key, resumed, watch)
    raw_or_done = yield from _in_scope(key, attempt)
    if isinstance(raw_or_done, _Reconciled):
        return _done(action, raw_or_done.sensed)
    return _ran(
        action, raw_or_done, before, world_state, watch.elapsed_ms, watch.usage_dict()
    )


def _attempt_steps(
    runner: StepRunner,
    action: ActionSpec,
    world_state: dict[str, Any],
    key: str,
    resumed: bool,
    watch: _Stopwatch,
) -> Steps[Any]:
    """The action's raw result, or :class:`_Reconciled` if it had completed."""
    if resumed and not _may_rerun(action):
        verdict, sensed = yield from _reconcile_steps(runner, action, world_state, key)
        if verdict == "done":
            return _Reconciled(sensed)
    return (yield from _run_steps(runner, action, world_state, watch))


def _run_steps(
    runner: StepRunner,
    action: ActionSpec,
    world_state: dict[str, Any],
    watch: _Stopwatch,
) -> Steps[Any]:
    """Run the action with its QoS retries; the raw result."""
    ok((yield _Runnable(action)))
    return (yield from _retry_steps(action, world_state, runner._backoff_rng, watch))


def _reconcile_steps(
    runner: StepRunner, action: ActionSpec, world_state: dict[str, Any], key: str
) -> Steps[tuple[str, dict[str, Any]]]:
    sensed: dict[str, Any] = {}
    if action.reconcile is not None:
        answer = ok((yield _Reconcile(action, dict(world_state))))
        verdict = check_outcome(action.name, answer)
    elif action.is_wait:
        verdict = "not_done"  # a wait's prepare step is run again
    else:
        if runner._observation.sensors:
            sensed = ok((yield _SenseAll(world_state)))
        verdict = _verdict_from_sensors(action, world_state, sensed)
    if verdict == "unknown":
        verdict = _ask_human(action.name, key)
    return verdict, sensed


# -- drivers -------------------------------------------------------------------


def answer_sync(runner: StepRunner, request: Any) -> Any:
    """Answer one :func:`act_steps` request on the sync path."""
    if isinstance(request, _Scoped):
        with idempotency_scope(request.key):
            return answer_sync(runner, request.request)
    if isinstance(request, _Once):
        # A fresh callable: LangGraph's task renames the function it wraps.
        drive = partial(drive_sync)
        return run_once(
            request.name, drive, request.steps, partial(answer_sync, runner)
        )
    if isinstance(request, Hook):
        return fire_hook_sync(runner._tracer, request)
    if isinstance(request, _RunGuards):
        return run_guards_sync(runner._guards, request.action, request.world_state)
    if isinstance(request, _Reconcile):
        return _reconcile_sync(request.action, request.world_state)
    if isinstance(request, OBSERVATION_REQUESTS):
        return runner._observation.answer_sync(request)
    if isinstance(request, _Attempt):
        execute = request.action.execute
        if execute is None:
            return None
        with llm_role(action_llm_role(request.action)), llm_usage_scope(request.usage):
            timeout_s = _timeout_of(request.action)
            if timeout_s is None:
                return call_with_injections(execute, request.world_state)
            # Read the runtime here, in the run's context.
            with _timed_state(request.world_state) as state:
                return call_with_deadline(
                    partial(execute, **injections_for(execute)),
                    state,
                    timeout_s=timeout_s,
                    on_timeout=partial(
                        ActionTimeoutError, request.action.name, timeout_s
                    ),
                )
    if isinstance(request, _Sleep):
        return time.sleep(request.seconds)
    if isinstance(request, _Runnable):
        return _check_sync_runnable(request.action)
    raise TypeError(f"unknown executor request: {request!r}")


async def answer_async(runner: StepRunner, request: Any) -> Any:
    """Answer one :func:`act_steps` request on the async path."""
    if isinstance(request, _Scoped):
        with idempotency_scope(request.key):
            return await answer_async(runner, request.request)
    if isinstance(request, _Once):
        drive = partial(drive_async)  # a fresh callable, as in answer_sync
        return await arun_once(
            request.name, drive, request.steps, partial(answer_async, runner)
        )
    if isinstance(request, Hook):
        return await fire_hook_async(runner._tracer, request)
    if isinstance(request, _RunGuards):
        return await run_guards_async(
            runner._guards, request.action, request.world_state
        )
    if isinstance(request, _Reconcile):
        return await _reconcile_async(request.action, request.world_state)
    if isinstance(request, OBSERVATION_REQUESTS):
        return await runner._observation.answer_async(request)
    if isinstance(request, _Attempt):
        with llm_role(action_llm_role(request.action)), llm_usage_scope(request.usage):
            timeout_s = _timeout_of(request.action)
            if timeout_s is None:
                return await async_execute_action(request.action, request.world_state)
            with _timed_state(request.world_state) as state:
                return await await_with_deadline(
                    _aexecute(request.action, state, run_in_daemon),
                    timeout_s=timeout_s,
                    on_timeout=partial(
                        ActionTimeoutError, request.action.name, timeout_s
                    ),
                )
    if isinstance(request, _Sleep):
        return await asyncio.sleep(request.seconds)
    if isinstance(request, _Runnable):
        return None  # every action can run on the async path
    raise TypeError(f"unknown executor request: {request!r}")


# --------------------------------------------------------------------------- requests
#
# What :func:`act_steps` and :func:`_retry_steps` ask a driver
# to do.  Each is answered with an Outcome; see langgoap._sansio.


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
    #: Counts the model calls the attempt makes (the driver opens the scope).
    usage: LLMUsage


@dataclass(frozen=True)
class _Sleep:
    seconds: float


@dataclass(frozen=True)
class _Reconcile:
    """Ask ``action.reconcile`` whether an interrupted attempt completed."""

    action: ActionSpec
    world_state: dict[str, Any]


@dataclass(frozen=True)
class _Scoped:
    """Answer ``request`` with ``key`` as the current idempotency key."""

    key: str
    request: Any


@dataclass(frozen=True)
class _Once:
    """Drive ``steps`` as one recorded step (see :func:`run_once`).

    A replay of the node gets the recorded result back and the steps do not
    run again.  The result must be plain data: it is checkpointed.
    """

    name: str
    steps: Steps[Any]


@dataclass(frozen=True)
class _Reconciled:
    """An interrupted attempt that had completed: what the sensors reported."""

    sensed: dict[str, Any]


def _in_scope(key: str, steps: Steps[R]) -> Steps[R]:
    """*steps*, each request answered inside ``idempotency_scope(key)``.

    The scope is entered by the driver around each call, never held open
    across a ``yield``: a context variable set in a suspended generator
    would leak into whatever the driver runs next.
    """
    try:
        request = next(steps)
        while True:
            wrapped: Any
            if isinstance(request, Batch):
                wrapped = Batch(_Scoped(key, r) for r in request)
            else:
                wrapped = _Scoped(key, request)
            request = steps.send((yield wrapped))
    except StopIteration as done:
        result: R = done.value
        return result


class _Stopwatch:
    """The time ``execute`` ran for one record, summed over its QoS tries (#233),
    and the model calls it made (``usage``, read into ``ActionResult.llm_usage``).

    ``elapsed_ms`` stays ``None`` until a try has been timed, so a record
    whose action never ran in this step says so instead of claiming zero.
    """

    __slots__ = ("elapsed_ms", "usage")

    def __init__(self) -> None:
        self.elapsed_ms: float | None = None
        self.usage = LLMUsage()

    def usage_dict(self) -> dict[str, dict[str, Any]] | None:
        """The counted calls, or ``None`` when there were none."""
        return self.usage.as_dict() or None

    def add(self, ms: float) -> None:
        self.elapsed_ms = (self.elapsed_ms or 0.0) + ms


def _intent_steps(fresh: list[bool]) -> Steps[bool]:
    """Record an attempt's intent (see :func:`_begin`); calls no user code."""
    yield from ()
    return _begin(fresh)


def _retry_steps(
    action: ActionSpec,
    world_state: dict[str, Any],
    rng: random.Random | None,
    watch: _Stopwatch,
) -> Steps[Any]:
    """The retry loop dictated by ``action.qos``, sans-IO.

    When ``action.qos`` is ``None`` this is a single attempt.  Otherwise
    the action is attempted up to ``qos.max_attempts`` times; before each
    retry the tracer hears ``on_action_retry`` and the driver sleeps
    ``qos.compute_backoff_ms(attempt)``.  Returns the raw result of the
    successful attempt, or raises the last error.  An ``interrupt()`` in
    the action (``GraphBubbleUp``) is never retried.

    *watch* adds up the time each attempt took, measured around the
    request: the driver answers it by calling ``execute``, and the
    generator resumes as soon as that returns.  The back-off sleeps and
    the retry hooks are separate requests, so they are not counted.
    """
    qos = action.qos
    max_attempts = qos.max_attempts if qos is not None else 1
    backoff_rng = rng if rng is not None else random.Random()
    for attempt in range(1, max_attempts + 1):
        started = time.perf_counter()
        outcome = yield _Attempt(action, world_state, watch.usage)
        watch.add((time.perf_counter() - started) * 1000.0)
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
        ok((yield Hook("action_retry", (action, attempt, error, backoff_ms))))
        ok((yield _Sleep(backoff_ms / 1000.0)))
    raise AssertionError("unreachable: should_retry is False on the last attempt")


@contextmanager
def _timed_state(world_state: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """A copy of *world_state* for a call that may outlive its deadline.

    An abandoned call keeps running, so it must not hold the run's dict.  A
    call that ends in time (returning or raising) gets its in-place changes
    copied back, as if it had been handed the dict itself.
    """
    state = dict(world_state)
    try:
        yield state
    except ActionTimeoutError:
        raise
    except BaseException:
        _write_back(world_state, state)
        raise
    _write_back(world_state, state)


def _write_back(world_state: dict[str, Any], state: dict[str, Any]) -> None:
    if state != world_state:
        world_state.clear()
        world_state.update(state)


def _timeout_of(action: ActionSpec) -> float | None:
    """``action.qos.timeout_s``: how long one attempt may run, if limited."""
    return action.qos.timeout_s if action.qos is not None else None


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


def _reconcile_sync(action: ActionSpec, world_state: dict[str, Any]) -> Any:
    """What ``action.reconcile`` answers, on the sync path."""
    reconcile = action.reconcile
    assert reconcile is not None  # only asked for an action that declares one
    if inspect.iscoroutinefunction(reconcile):
        raise RuntimeError(
            f"Action {action.name!r} has an async reconcile callable. "
            "Use GoapGraph.ainvoke() or compiled.ainvoke() instead."
        )
    return reconcile(world_state)


async def _reconcile_async(action: ActionSpec, world_state: dict[str, Any]) -> Any:
    """What ``action.reconcile`` answers, on the async path."""
    reconcile = action.reconcile
    assert reconcile is not None  # only asked for an action that declares one
    if inspect.iscoroutinefunction(reconcile):
        return await reconcile(world_state)
    return await run_in_worker(reconcile, world_state)


def _begin(fresh: list[bool]) -> bool:
    """Record an attempt's intent.

    Runs inside a recorded step, so it runs only the first time: a replay
    gets the recorded result back and *fresh* stays empty, which is how the
    executor knows it resumed into an attempt that had already begun.
    """
    fresh.append(True)
    return True


def _key_for(state: GoapState, action: ActionSpec) -> str:
    """The idempotency key of the attempt *state* is about to make."""
    attempt = len(state.get("execution_history") or ())
    return attempt_key(current_thread_id(), action.name, attempt)


def _may_rerun(action: ActionSpec) -> bool:
    """An idempotent action is re-run after an interruption, not reconciled."""
    return action.idempotent or (action.qos is not None and action.qos.idempotent)


def _verdict_from_sensors(
    action: ActionSpec, world_state: dict[str, Any], sensed: dict[str, Any]
) -> str:
    """``"done"`` when the sensors report every declared effect as holding.

    When no sensor reports some declared key there is no way to tell, and
    the action runs again: the behaviour before intents were recorded.
    """
    # Effects as computed from the state the action ran in: the sensed
    # post-action state would give a dynamic effect's *next* transition.
    declared = dict(action.get_effects(world_state))
    if declared and all(key in sensed for key in declared):
        if all(strict_equal(sensed[key], value) for key, value in declared.items()):
            logger.info(
                "Action %r completed before the run stopped (its effects hold); "
                "not running it again",
                action.name,
            )
            return "done"
        return "not_done"
    logger.info(
        "Action %r was interrupted and nothing recorded its result; no sensor "
        "reports its effects and it declares no reconcile, so it runs again",
        action.name,
    )
    return "not_done"


def _ask_human(action_name: str, key: str) -> str:
    """Pause until a human says whether the interrupted action completed."""
    payload = reconcile_payload(action_name, key)
    while True:
        verdict = human_outcome(interrupt(payload))
        if verdict is not None:
            return verdict
        payload = reconcile_payload(
            action_name, key, error="Answer 'done' or 'not_done'."
        )


def _ran(
    action: ActionSpec,
    raw: Any,
    before: dict[str, Any],
    world_state: dict[str, Any],
    duration_ms: float | None,
    llm_usage: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The recorded outcome of a run: plain data, so a replay can reuse it.

    ``changes`` / ``removed`` carry what ``execute`` did to the world state in
    place, which a replay that reuses the result would otherwise lose, and
    ``duration_ms`` how long it ran, which a replay cannot measure.  A
    return value that is neither a dict nor ``None`` is reported here and
    recorded as ``None``: it is ignored either way.
    """
    if raw is not None and not isinstance(raw, dict):
        warn_non_dict_return(action, raw)
        raw = None
    return {
        "outcome": "ran",
        "raw": raw,
        "changes": {
            k: v
            for k, v in world_state.items()
            if k not in before or _differs(before[k], v)
        },
        "removed": [k for k in before if k not in world_state],
        "duration_ms": duration_ms,
        "llm_usage": llm_usage,
    }


def _snapshot(world_state: dict[str, Any], *, deep: bool) -> dict[str, Any]:
    """The world state before ``execute``, to tell what it changed.

    A wait's outcome is recorded and replayed in place of running it again,
    so a list or dict its ``execute`` changes in place must show up as a
    change: its values are deep-copied (once per wait; ``GoapState`` holds
    JSON-like data, so the copy is cheap).  A value that cannot be copied is
    kept by reference; it could not be checkpointed either.  Any other
    action's outcome is applied back to the same dict and never replayed, so
    a shallow copy is enough there.
    """
    if not deep:
        return dict(world_state)
    snapshot: dict[str, Any] = {}
    for key, value in world_state.items():
        try:
            snapshot[key] = copy.deepcopy(value)
        except Exception:
            snapshot[key] = value
    return snapshot


def _differs(old: Any, new: Any) -> bool:
    """Whether *new* is a change from *old*; a failing ``!=`` counts as one."""
    if old is new:
        return False
    try:
        return not strict_equal(old, new)
    except Exception:
        return True


def _done(action: ActionSpec, sensed: dict[str, Any]) -> dict[str, Any]:
    return {"outcome": "done", "sensed": dict(sensed)}


def _apply_changes(world_state: dict[str, Any], outcome: dict[str, Any]) -> None:
    """Bring *world_state* to what the recorded run left it at."""
    for key in outcome.get("removed", ()):
        world_state.pop(key, None)
    world_state.update(outcome.get("changes") or {})


def _assume_done(
    action: ActionSpec, world_state: dict[str, Any], outcome: dict[str, Any]
) -> None:
    """An action reconciled as done: its declared effects, then what was sensed.

    The effects are computed from the state the action ran in, before the
    sensed post-action values are applied (which would make a dynamic effect
    apply twice), and sensed values win over declared ones: they are fresher.
    """
    declared = action.get_effects(world_state)
    world_state.update(declared)
    world_state.update(outcome.get("sensed") or {})


def action_llm_role(action: ActionSpec) -> str | None:
    """The role an action declares for its model calls (``metadata["llm_role"]``)."""
    role = (action.metadata or {}).get(LLM_ROLE_METADATA_KEY)
    return None if role is None else str(role)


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
    return await _aexecute(action, world_state, run_in_worker)


async def _aexecute(
    action: ActionSpec,
    world_state: dict[str, Any],
    run_sync: Callable[..., Awaitable[Any]],
) -> Any:
    """:func:`async_execute_action`, a sync ``execute`` run by *run_sync*."""
    if action.aexecute is not None:
        return await call_with_injections(action.aexecute, world_state)
    if action.execute is not None:
        if inspect.iscoroutinefunction(action.execute):
            return await call_with_injections(action.execute, world_state)
        # Read the runtime here, in the run's context, not in the worker.
        injected = injections_for(action.execute)
        return await run_sync(partial(action.execute, **injected), world_state)
    return None


__all__ = ["GoapExecutor", "async_execute_action"]
