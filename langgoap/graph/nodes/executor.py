"""LangGraph executor node \u2014 runs the current action in the plan."""

from __future__ import annotations

import asyncio
import copy
import functools
import inspect
import random
import time
from typing import Any, Iterable, Sequence

from langgraph.errors import GraphBubbleUp
from langgraph.types import interrupt

from langgoap._worker import run_in_worker
from langgoap.actions import ActionContractError, ActionSpec, ensure_unique_action_names
from langgoap.goals import GoalSpec, MultiGoal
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
    warn_non_dict_return,
)
from langgoap.graph.nodes._helpers import logger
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
from langgoap.sensors import AsyncSensor, Sensor
from langgoap.tracing import NullTracer, PlanningTracer, SafeTracerProxy
from langgoap.tracing._context import current_thread_id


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
        history_state: HistoryState = "full",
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
        try:
            result = self._act_sync(state, world_state, plan_obj, current_step, action)
        except StillWaiting as still:
            # Nothing the wait watches has changed: no step, no record.  The
            # observer routes back to this step and the wait pauses again.
            return _still_waiting(still)
        return _settle_wait(action, result)

    def _act_sync(
        self,
        state: GoapState,
        world_state: dict[str, Any],
        plan_obj: Any,
        current_step: int,
        action: ActionSpec,
    ) -> dict[str, Any]:
        logger.debug(
            "Executing action %r (step %d/%d)",
            action.name,
            current_step + 1,
            len(plan_obj),
        )

        # on_action_start and the guards run once per attempt, and the
        # attempt's intent is recorded before execute: a resume replays the
        # node from the top (#141).  An approval's interrupt() sits between
        # the two, so a gated action records its intent after the answer.
        key = _key_for(state, action)
        gated = bool(action.require_human_approval)
        fresh: list[bool] = []
        guard_results = run_once(
            "goap_admit",
            self._admit_sync,
            action,
            world_state,
            None if gated else fresh,
        )
        state_before = dict(world_state)

        if guard_results:
            if has_blocking_failure(guard_results):
                result = _build_guard_block(
                    action,
                    guard_results,
                    state_before,
                    world_state,
                    failure_counts=state.get("action_failure_counts", {}),
                )
                self._tracer.on_action_complete(result)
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
            self._tracer.on_action_complete(denial)
            return denial
        # The state the action runs in includes the operator's answer (#75).
        state_before = dict(world_state)
        if gated:
            run_once("goap_intent", _begin, fresh)

        try:
            if _is_prepared(state, action):
                # A wait sent back to its step after a resume: prepared already.
                outcome: dict[str, Any] = {"outcome": "ran", "raw": None}
            elif action.is_wait:
                # A wait pauses *after* its execute, so a resume replays it:
                # record the prepare step's outcome too.
                outcome = run_once(
                    "goap_execute",
                    self._execute_once_sync,
                    action,
                    world_state,
                    key,
                    not fresh,
                )
            else:
                outcome = self._execute_once_sync(action, world_state, key, not fresh)
            _apply_changes(world_state, outcome)
            if outcome["outcome"] == "done":
                _assume_done(action, world_state, outcome)
                returned_dict = False
            else:
                returned_dict = self._observation.settle_sync(
                    outcome["raw"],
                    action,
                    world_state,
                    transition_model=self._transition_model,
                    rng=self._rng,
                )
            result = _build_success(
                action,
                current_step,
                state_before,
                world_state,
                check_effects=returned_dict,
                failure_counts=state.get("action_failure_counts", {}),
                strict_contracts=self._strict_contracts,
            )
        except (
            GraphBubbleUp
        ):  # interrupt() inside an action: let LangGraph pause the graph
            raise
        except ActionContractError:
            raise  # strict_contracts: a modeling error stops the run
        except StillWaiting:
            raise  # handled by _run_sync
        except Exception as e:
            result = _build_failure(action, e, state_before, world_state)
        self._tracer.on_action_complete(result)
        return result

    # -- at-most-once steps (#141) ---------------------------------------

    def _admit_sync(
        self,
        action: ActionSpec,
        world_state: dict[str, Any],
        fresh: list[bool] | None,
    ) -> Any:
        """``on_action_start`` and the guards; with *fresh*, also the intent."""
        if fresh is not None:
            _begin(fresh)
        self._tracer.on_action_start(action, world_state)
        return (
            run_guards_sync(self._guards, action, world_state) if self._guards else []
        )

    async def _admit_async(
        self,
        action: ActionSpec,
        world_state: dict[str, Any],
        fresh: list[bool] | None,
    ) -> Any:
        if fresh is not None:
            _begin(fresh)
        await self._tracer.aon_action_start(action, world_state)
        if not self._guards:
            return []
        return await run_guards_async(self._guards, action, world_state)

    def _execute_once_sync(
        self,
        action: ActionSpec,
        world_state: dict[str, Any],
        key: str,
        resumed: bool,
    ) -> dict[str, Any]:
        before = _snapshot(world_state, deep=action.is_wait)
        with idempotency_scope(key):
            if resumed and not _may_rerun(action):
                verdict, sensed = self._reconcile_sync(action, world_state, key)
                if verdict == "done":
                    return _done(action, sensed)
            raw = _execute_with_retries_sync(
                action, world_state, tracer=self._tracer, rng=self._backoff_rng
            )
        return _ran(action, raw, before, world_state)

    async def _execute_once_async(
        self,
        action: ActionSpec,
        world_state: dict[str, Any],
        key: str,
        resumed: bool,
    ) -> dict[str, Any]:
        before = _snapshot(world_state, deep=action.is_wait)
        with idempotency_scope(key):
            if resumed and not _may_rerun(action):
                verdict, sensed = await self._reconcile_async(action, world_state, key)
                if verdict == "done":
                    return _done(action, sensed)
            raw = await _execute_with_retries_async(
                action, world_state, tracer=self._tracer, rng=self._backoff_rng
            )
        return _ran(action, raw, before, world_state)

    def _reconcile_sync(
        self, action: ActionSpec, world_state: dict[str, Any], key: str
    ) -> tuple[str, dict[str, Any]]:
        sensed: dict[str, Any] = {}
        if action.reconcile is not None:
            if inspect.iscoroutinefunction(action.reconcile):
                raise RuntimeError(
                    f"Action {action.name!r} has an async reconcile callable. "
                    "Use GoapGraph.ainvoke() or compiled.ainvoke() instead."
                )
            verdict = check_outcome(action.name, action.reconcile(dict(world_state)))
        elif action.is_wait:
            verdict = "not_done"  # a wait's prepare step is run again
        else:
            if self._observation.sensors:
                sensed = self._observation._sense_sync(world_state)
            verdict = _verdict_from_sensors(action, world_state, sensed)
        if verdict == "unknown":
            verdict = _ask_human(action.name, key)
        return verdict, sensed

    async def _reconcile_async(
        self, action: ActionSpec, world_state: dict[str, Any], key: str
    ) -> tuple[str, dict[str, Any]]:
        sensed: dict[str, Any] = {}
        if action.reconcile is not None:
            if inspect.iscoroutinefunction(action.reconcile):
                answer = await action.reconcile(dict(world_state))
            else:
                answer = await run_in_worker(action.reconcile, dict(world_state))
            verdict = check_outcome(action.name, answer)
        elif action.is_wait:
            verdict = "not_done"
        else:
            if self._observation.sensors:
                sensed = await self._observation._sense_async(world_state)
            verdict = _verdict_from_sensors(action, world_state, sensed)
        if verdict == "unknown":
            verdict = _ask_human(action.name, key)
        return verdict, sensed

    async def acall(self, state: GoapState) -> dict[str, Any]:
        """Async variant of the executor node.

        Uses :func:`async_execute_action` to resolve the best callable:
        1. ``action.aexecute`` (explicit async callable)
        2. ``action.execute`` if it is a coroutine function
        3. ``action.execute`` via ``loop.run_in_executor`` (sync in thread)
        4. No callable \u2014 declared effects applied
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
        try:
            result = await self._act_async(
                state, world_state, plan_obj, current_step, action
            )
        except StillWaiting as still:
            return _still_waiting(still)  # see _run_sync
        return _settle_wait(action, result)

    async def _act_async(
        self,
        state: GoapState,
        world_state: dict[str, Any],
        plan_obj: Any,
        current_step: int,
        action: ActionSpec,
    ) -> dict[str, Any]:
        logger.debug(
            "Executing action %r async (step %d/%d)",
            action.name,
            current_step + 1,
            len(plan_obj),
        )

        key = _key_for(state, action)
        gated = bool(action.require_human_approval)
        fresh: list[bool] = []
        guard_results = await arun_once(
            "goap_admit",
            self._admit_async,
            action,
            world_state,
            None if gated else fresh,
        )
        state_before = dict(world_state)

        if guard_results:
            if has_blocking_failure(guard_results):
                result = _build_guard_block(
                    action,
                    guard_results,
                    state_before,
                    world_state,
                    failure_counts=state.get("action_failure_counts", {}),
                )
                await self._tracer.aon_action_complete(result)
                return result

        denial = _check_human_approval(
            action,
            world_state,
            state_before,
            failure_counts=state.get("action_failure_counts", {}),
        )
        if denial is not None:
            await self._tracer.aon_action_complete(denial)
            return denial
        state_before = dict(world_state)  # includes the operator's answer (#75)
        if gated:
            await arun_once("goap_intent", _abegin, fresh)

        try:
            if _is_prepared(state, action):
                outcome: dict[str, Any] = {"outcome": "ran", "raw": None}
            elif action.is_wait:
                outcome = await arun_once(
                    "goap_execute",
                    self._execute_once_async,
                    action,
                    world_state,
                    key,
                    not fresh,
                )
            else:
                outcome = await self._execute_once_async(
                    action, world_state, key, not fresh
                )
            _apply_changes(world_state, outcome)
            if outcome["outcome"] == "done":
                _assume_done(action, world_state, outcome)
                returned_dict = False
            else:
                returned_dict = await self._observation.settle_async(
                    outcome["raw"],
                    action,
                    world_state,
                    transition_model=self._transition_model,
                    rng=self._rng,
                )
            result = _build_success(
                action,
                current_step,
                state_before,
                world_state,
                check_effects=returned_dict,
                failure_counts=state.get("action_failure_counts", {}),
                strict_contracts=self._strict_contracts,
            )
        except (
            GraphBubbleUp
        ):  # interrupt() inside an action: let LangGraph pause the graph
            raise
        except ActionContractError:
            raise  # strict_contracts: a modeling error stops the run
        except StillWaiting:
            raise  # handled by _run_async
        except Exception as e:
            result = _build_failure(action, e, state_before, world_state)
        await self._tracer.aon_action_complete(result)
        return result


def _begin(fresh: list[bool]) -> bool:
    """Record an attempt's intent.

    Runs inside a recorded step, so it runs only the first time: a replay
    gets the recorded result back and *fresh* stays empty, which is how the
    executor knows it resumed into an attempt that had already begun.
    """
    fresh.append(True)
    return True


async def _abegin(fresh: list[bool]) -> bool:
    return _begin(fresh)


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
        if all(sensed[key] == value for key, value in declared.items()):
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
) -> dict[str, Any]:
    """The recorded outcome of a run: plain data, so a replay can reuse it.

    ``changes`` / ``removed`` carry what ``execute`` did to the world state in
    place, which a replay that reuses the result would otherwise lose.  A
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
        return bool(old != new)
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


def _execute_with_retries_sync(
    action: ActionSpec,
    world_state: dict[str, Any],
    *,
    tracer: PlanningTracer,
    rng: random.Random | None,
) -> Any:
    """Run ``action`` with the sync retry loop dictated by ``action.qos``.

    When ``action.qos`` is ``None`` this is a single attempt — preserving
    the legacy non-retry semantics.  Otherwise the executor re-invokes
    the action up to ``qos.max_attempts`` times, sleeping
    ``qos.compute_backoff_ms(attempt)`` between attempts and emitting
    ``on_action_retry`` before each sleep.  Returns the raw result of
    the successful invocation, or re-raises the last exception when
    every attempt is exhausted.
    """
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

    qos = action.qos
    max_attempts = qos.max_attempts if qos is not None else 1
    backoff_rng = rng if rng is not None else random.Random()

    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            if action.execute is not None:
                return call_with_injections(action.execute, world_state)
            return None
        except (
            GraphBubbleUp
        ):  # interrupt() inside an action: let LangGraph pause the graph
            raise
        except Exception as exc:
            last_exc = exc
            if qos is None or not qos.should_retry(exc, attempt):
                raise
            backoff_ms = qos.compute_backoff_ms(attempt, rng=backoff_rng)
            tracer.on_action_retry(action, attempt, exc, backoff_ms)
            time.sleep(backoff_ms / 1000.0)
    assert last_exc is not None  # pragma: no cover - guarded by ActionQos validator
    raise last_exc


async def _execute_with_retries_async(
    action: ActionSpec,
    world_state: dict[str, Any],
    *,
    tracer: PlanningTracer,
    rng: random.Random | None,
) -> Any:
    """Async sibling of :func:`_execute_with_retries_sync`."""
    qos = action.qos
    max_attempts = qos.max_attempts if qos is not None else 1
    backoff_rng = rng if rng is not None else random.Random()

    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await async_execute_action(action, world_state)
        except (
            GraphBubbleUp
        ):  # interrupt() inside an action: let LangGraph pause the graph
            raise
        except Exception as exc:
            last_exc = exc
            if qos is None or not qos.should_retry(exc, attempt):
                raise
            backoff_ms = qos.compute_backoff_ms(attempt, rng=backoff_rng)
            await tracer.aon_action_retry(action, attempt, exc, backoff_ms)
            await asyncio.sleep(backoff_ms / 1000.0)
    assert last_exc is not None  # pragma: no cover - guarded by ActionQos validator
    raise last_exc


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
        return await call_with_injections(action.aexecute, world_state)
    if action.execute is not None:
        if inspect.iscoroutinefunction(action.execute):
            return await call_with_injections(action.execute, world_state)
        # Read the runtime here, in the run's context, not in the worker.
        injected = injections_for(action.execute)
        return await run_in_worker(
            functools.partial(action.execute, **injected), world_state
        )
    return None


__all__ = ["GoapExecutor", "async_execute_action"]
