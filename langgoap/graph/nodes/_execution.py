"""Shared execution helpers for the executor / parallel-executor nodes.

Pure functions that build executor result dicts (success, failure,
guard-block, human-approval-denied) and handle pre-execution
validation.  Kept module-private so the ``executor.py`` and
``parallel_executor.py`` modules do not have to import each other.
"""

from __future__ import annotations

import inspect
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal

from langgraph.errors import GraphInterrupt
from langgraph.types import interrupt

from langgoap._sansio import Steps
from langgoap.actions import ActionContractError, ActionSpec, wait_wakes_on
from langgoap.goals import GoalSpec, MultiGoal
from langgoap.graph.nodes._helpers import logger, ok
from langgoap.graph.state import (
    GUARD_BLOCKED_ERROR_PREFIX,
    HUMAN_APPROVAL_DENIED_ERROR_PREFIX,
    ActionResult,
    GoapState,
)
from langgoap.graph.stream_events import emit_stream_event
from langgoap.guards import GuardResult
from langgoap.planner.transitions import TransitionModel
from langgoap.planner.types import Plan
from langgoap.predicates import encode_conditions, resolve_effects, strict_equal
from langgoap.sensors import AsyncSensor, Sensor, run_sensors_async, run_sensors_sync
from langgoap.types import FailureKind


def _apply_result(
    raw_result: Any,
    action: ActionSpec,
    world_state: dict[str, Any],
    *,
    transition_model: TransitionModel | None = None,
    rng: random.Random | None = None,
) -> bool:
    """Merge an action's return value into world_state in place.

    If the callable returned a dict, its contents overwrite matching keys \u2014
    real runtime returns (LLM/tool outputs) stay authoritative.  Otherwise
    the executor falls back to either ``transition_model.sample`` (when
    provided) or ``action.get_effects`` (the pre-``TransitionModel``
    default).  Dynamic effects are resolved against ``world_state`` before
    merging in both paths.

    Returns:
        ``True`` when a user-returned dict was applied.  Only that case is
        checked against the declared effects by :func:`_build_success`
        (issue #31); effects the runtime applied itself are its own view.
    """
    if isinstance(raw_result, dict):
        # ``Inc`` / ``Dec`` in a returned dict count from the current value.
        world_state.update(resolve_effects(world_state, raw_result))
        return True
    if raw_result is not None:
        warn_non_dict_return(action, raw_result)
    if transition_model is not None:
        sample_rng = rng if rng is not None else random.Random()
        sampled = transition_model.sample(world_state, action, sample_rng)
        world_state.update(resolve_effects(world_state, sampled))
        return False
    world_state.update(action.get_effects(world_state))
    return False


def _pause(action: ActionSpec, payload: dict[str, Any]) -> Any:
    """``interrupt(payload)`` for a wait, streaming a ``wait`` event when it pauses.

    On a replay the interrupt returns the resume value instead of raising,
    so the event is written once per pause, not once per replay.
    """
    try:
        return interrupt(payload)
    except GraphInterrupt:
        emit_stream_event("wait", action=action.name, payload=dict(payload))
        raise


def warn_non_dict_return(action: ActionSpec, raw_result: Any) -> None:
    """Report an ``execute`` that returned neither a dict nor ``None``.

    ``None`` is the documented "apply the declared effects" return; anything
    else is almost certainly a mistake (a tool returning a string, a
    forgotten dict wrapper) and used to vanish silently (#64).
    """
    logger.warning(
        "Action %r execute() returned %s, not a dict; ignoring the value "
        "and applying the declared effects. Return a dict to update "
        "world_state, or None to apply the declared effects.",
        action.name,
        type(raw_result).__name__,
    )


EffectsMode = Literal["declared", "merged", "observed"]
EFFECTS_MODES: tuple[str, ...] = ("declared", "merged", "observed")
#: ``type`` of the interrupt payload a wait pauses the graph with.
WAIT_INTERRUPT = "goap_action_wait"
PRESENSED = "__langgoap_presensed__"
"""Key of a resume value carrying a wait's outcome sensed outside the graph (#116)."""


def _validate_effects_mode(value: str) -> EffectsMode:
    if value not in EFFECTS_MODES:
        raise ValueError(f"effect_mode must be one of {EFFECTS_MODES}, got {value!r}")
    return value  # type: ignore[return-value]


class StillWaiting(Exception):
    """A wait looked after a resume and nothing it watches has changed.

    Raised by :meth:`Observation.settle_steps` with the wait's name and the world state as the wait left it.  The executors
    turn it into :func:`_still_waiting`: no step is taken and nothing is
    recorded, so the observer routes back to the same step and the wait
    pauses again in a fresh task.  Looping on ``interrupt()`` inside one task
    would make LangGraph replay every earlier resume, because a resumed task
    re-runs from its first line: after N notifications that changed nothing,
    the next one would call ``on_resume`` and the sensors N + 1 times.
    """

    def __init__(self, action_name: str, world_state: dict[str, Any]) -> None:
        super().__init__(action_name)
        self.action_name = action_name
        self.world_state = world_state


def _still_waiting(still: StillWaiting) -> dict[str, Any]:
    """The executor update for a wait that looked and saw no change.

    ``prepared_wait`` tells the fresh task that the wait's ``execute`` has run,
    so it is not run again; the world state keeps what ``execute`` returned,
    so it reaches the final state however many notifications the wait sits
    through.
    """
    return {"world_state": still.world_state, "prepared_wait": still.action_name}


def _is_prepared(state: GoapState, action: ActionSpec) -> bool:
    """True when *action* is the wait ``prepared_wait`` names: skip its ``execute``."""
    return action.is_wait and state.get("prepared_wait") == action.name


def _settle_wait(action: ActionSpec, result: dict[str, Any]) -> dict[str, Any]:
    """Clear ``prepared_wait`` once a wait is over, whatever the outcome, so a
    later wait by the same name is prepared afresh."""
    if action.is_wait:
        return {**result, "prepared_wait": None}
    return result


class Observation:
    """What the executors do with an action's outcome (issue #96).

    * ``effect_mode="declared"`` (default): the pre-0.3.1 behaviour of
      :func:`_apply_result`: a returned dict is the truth, otherwise the
      declared effects are.
    * ``effect_mode="merged"`` (issue #97): the declared effects are applied and
      a returned dict is merged on top, so an action returns only what it
      adds or what differs.
    * ``effect_mode="observed"``: as ``"merged"``, then the sensors are asked and
      what they report for the action's keys wins.
    * a wait (``ActionSpec.wait``) pauses until a sensed value of one of its
      keys changes, whatever the mode.  Each resume runs ``on_resume`` and
      the sensors once; a resume that changed nothing raises
      :class:`StillWaiting`.

    The action's keys are its effect keys, ``ActionSpec.observe`` and the
    graph-level ``always_observe``.  Shared by the sequential and the parallel
    executor so the sync and async paths cannot diverge.
    """

    def __init__(
        self,
        sensors: list[Sensor | AsyncSensor] | None = None,
        *,
        effects: str = "declared",
        always_observe: Iterable[str] = (),
        tracer: Any = None,
    ) -> None:
        self.sensors: list[Sensor | AsyncSensor] = list(sensors or [])
        self.mode: EffectsMode = _validate_effects_mode(effects)
        if isinstance(always_observe, str):
            raise TypeError("always_observe must be an iterable of state keys")
        self.always_observe: tuple[str, ...] = tuple(always_observe)
        self._tracer = tracer

    def keys(self, action: ActionSpec) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (*action.effect_key_set(), *action.observe, *self.always_observe)
            )
        )

    # -- shared pieces ---------------------------------------------------

    def _assume(
        self,
        raw: Any,
        action: ActionSpec,
        world_state: dict[str, Any],
        transition_model: TransitionModel | None,
        rng: random.Random | None,
    ) -> None:
        """Declared effects first, then whatever the action itself reported."""
        _apply_result(
            None, action, world_state, transition_model=transition_model, rng=rng
        )
        if raw is not None:
            _apply_result(raw, action, world_state)

    @staticmethod
    def _wait_payload(action: ActionSpec) -> dict[str, Any]:
        return {
            "type": WAIT_INTERRUPT,
            "action": action.name,
            **dict(action.wait_payload or {}),
        }

    def changed(
        self, action: ActionSpec, world_state: dict[str, Any], sensed: dict[str, Any]
    ) -> dict[str, Any] | None:
        """The watched keys whose sensed value differs from *world_state*, or ``None``."""
        fresh = {k: sensed[k] for k in self.keys(action) if k in sensed}
        # Strict: a sensor reporting 1 where the state holds True is news.
        if any(not strict_equal(fresh[k], world_state.get(k)) for k in fresh):
            return fresh
        return None

    _changed = changed

    @staticmethod
    def presensed(resumed: Any) -> dict[str, Any] | None:
        """The outcome the thread API sensed before resuming, if the resume value carries one."""
        if isinstance(resumed, dict):
            pre = resumed.get(PRESENSED)
            if isinstance(pre, dict):
                return pre
        return None

    def look_sync(
        self, action: ActionSpec, world_state: dict[str, Any]
    ) -> dict[str, Any]:
        """Run the wait's ``on_resume`` on *world_state* in place, then the sensors.

        Returns what the sensors reported.  Used inside the executor on a resume and by
        the thread API before it decides whether to run the graph at all (#116).
        """
        if action.on_resume is not None:
            outcome = action.on_resume(world_state)
            if inspect.isawaitable(outcome):
                getattr(outcome, "close", lambda: None)()
                raise RuntimeError(
                    f"Wait {action.name!r} has an async on_resume. Use "
                    "GoapGraph.astart()/anotify() or compiled.ainvoke()."
                )
        return self._sense_sync(world_state)

    async def look_async(
        self, action: ActionSpec, world_state: dict[str, Any]
    ) -> dict[str, Any]:
        """Async sibling of :meth:`look_sync`."""
        if action.on_resume is not None:
            outcome = action.on_resume(world_state)
            if inspect.isawaitable(outcome):
                await outcome
        return await self._sense_async(world_state)

    def _sense_sync(self, world_state: dict[str, Any]) -> dict[str, Any]:
        sensed: dict[str, Any] = {}
        for name, updates in run_sensors_sync(self.sensors, dict(world_state)):
            if self._tracer is not None:
                self._tracer.on_sensor_complete(name, updates)
            sensed.update(updates)
        return sensed

    async def _sense_async(self, world_state: dict[str, Any]) -> dict[str, Any]:
        sensed: dict[str, Any] = {}
        for name, updates in await run_sensors_async(self.sensors, dict(world_state)):
            if self._tracer is not None:
                await self._tracer.aon_sensor_complete(name, updates)
            sensed.update(updates)
        return sensed

    def settle_steps(
        self,
        raw: Any,
        action: ActionSpec,
        world_state: dict[str, Any],
        *,
        transition_model: TransitionModel | None = None,
        rng: random.Random | None = None,
    ) -> Steps[bool]:
        """Bring ``world_state`` to the action's outcome, in place (#146).

        Written once for both drivers: it yields :class:`_Look` and
        :class:`_SenseAll` requests, answered by :meth:`answer_sync` or
        :meth:`answer_async`.  Returns ``True`` only when a returned dict was
        applied as the truth (``effect_mode="declared"``), the one case the
        default effect check covers.

        Dynamic effects and the transition model are called inline: both are
        sync-only APIs, called the same way under either driver.
        """
        if action.is_wait:
            if isinstance(raw, dict):
                world_state.update(resolve_effects(world_state, raw))
            # Raises on a task's first pass; returns the resume value after one.
            resumed = _pause(action, self._wait_payload(action))
            pre = self.presensed(resumed)
            if pre is not None:  # the thread API looked already (#116)
                for key in pre.get("removed", ()):
                    world_state.pop(key, None)
                world_state.update(pre["updates"])
                sensed = pre["sensed"]
            elif not wait_wakes_on(action, resumed):  # not an event it hears (#122)
                raise StillWaiting(action.name, world_state)
            else:
                sensed = ok((yield _Look(action, world_state)))
            fresh = self.changed(action, world_state, sensed)
            if fresh is None:
                raise StillWaiting(action.name, world_state)
            world_state.update(fresh)
            return False
        if self.mode == "declared":
            return _apply_result(
                raw, action, world_state, transition_model=transition_model, rng=rng
            )
        self._assume(raw, action, world_state, transition_model, rng)
        if self.mode == "observed":
            sensed = ok((yield _SenseAll(world_state)))
            world_state.update({k: sensed[k] for k in self.keys(action) if k in sensed})
        return False

    def answer_sync(self, request: Any) -> Any:
        """Answer one :meth:`settle_steps` request on the sync path."""
        if isinstance(request, _Look):
            return self.look_sync(request.action, request.world_state)
        if isinstance(request, _SenseAll):
            return self._sense_sync(request.world_state)
        raise TypeError(f"unknown observation request: {request!r}")

    async def answer_async(self, request: Any) -> Any:
        """Answer one :meth:`settle_steps` request on the async path."""
        if isinstance(request, _Look):
            return await self.look_async(request.action, request.world_state)
        if isinstance(request, _SenseAll):
            return await self._sense_async(request.world_state)
        raise TypeError(f"unknown observation request: {request!r}")


@dataclass(frozen=True)
class _Look:
    """Run a resumed wait's ``on_resume``, then the sensors."""

    action: ActionSpec
    world_state: dict[str, Any]


@dataclass(frozen=True)
class _SenseAll:
    """Run the sensors over ``world_state``; the reply is what they reported."""

    world_state: dict[str, Any]


#: The requests :class:`Observation` answers (:meth:`Observation.settle_steps`
#: yields them; the executor's reconcile asks for :class:`_SenseAll`).
OBSERVATION_REQUESTS = (_Look, _SenseAll)


def _build_success(
    action: ActionSpec,
    current_step: int,
    state_before: dict[str, Any],
    world_state: dict[str, Any],
    *,
    check_effects: bool = False,
    failure_counts: Mapping[str, int] | None = None,
    strict_contracts: bool = False,
    duration_ms: float | None = None,
) -> dict[str, Any]:
    """Build the success return dict for the executor.

    ``duration_ms`` is how long ``execute`` ran (see
    :attr:`ActionResult.duration_ms`); a rejected post-state keeps it too.

    Effects are validated when the action declares an ``effect_validator``
    (its verdict is final) or, with ``check_effects`` set because ``execute``
    returned a dict, by the default rule: the returned dict must set every
    declared effect key.  A returned dict is authoritative for the world
    state, so a declared effect it never sets is a no-op the planner would
    re-plan into until ``max_replans``; it is an ``action_failed`` instead
    (issue #31).  Opt out per action with
    ``effect_validator=lambda pre, post: True``.

    When validation rejects the post-state, the executor
    rolls the world state back to the snapshot taken before the action
    ran.  This is critical: a validator's purpose is to detect actions
    that did not actually accomplish what they claimed, and a rejection
    means the effects are *not trustworthy*.  Leaking the mutated
    world_state through would let the rejected action satisfy the
    planner's goal predicate (because the effect keys are already set),
    short-circuiting the blacklist + replan dance the validator was
    designed to trigger.  The mutated post-state is still exposed via
    ``ActionResult.state_after`` for diagnostics.
    """
    state_after = dict(world_state)
    rejected = False
    error = "Effect validation failed"
    kind = FailureKind.REJECTED
    if action.effect_validator is not None:
        rejected = not action.validate_effects(state_before, state_after)
    elif check_effects:
        # Default rule for a returned dict: every declared effect *key* must
        # be addressed.  Values may differ from the declaration (a declared
        # ``{"computed": 0}`` is a planning placeholder for a runtime
        # number); a value that drifts from the plan's expectation is the
        # observer's deviation check to handle, a key that is never set is
        # a no-op the planner would re-plan into forever (issue #31).
        expected = action.get_effects(state_before)
        missing = [k for k in expected if k not in state_after]
        if missing:
            # A broken contract is a modeling error, not a world failure:
            # the same code answers the same way, so it is never retried
            # (#137).
            rejected = True
            kind = FailureKind.CONTRACT_VIOLATION
            error = (
                "Effect validation failed: execute() returned a dict that does not "
                f"set the declared effect key(s) {missing!r}. Under "
                'effect_mode="declared" a returned dict replaces the declared '
                "effects: return them too, return None to apply the declaration, "
                'or use GoapGraph(effect_mode="merged") to apply the declared effects '
                "and merge the returned dict over them."
            )
            if strict_contracts:
                raise ActionContractError(f"Action {action.name!r}: {error}")
    if rejected:
        logger.warning("Action %r %s", action.name, error)
        failed: dict[str, Any] = {
            "status": "action_failed",
            "world_state": state_before,
            "execution_history": [
                ActionResult(
                    action_name=action.name,
                    success=False,
                    state_before=state_before,
                    state_after=state_after,
                    error=error,
                    failure_kind=kind,
                    duration_ms=duration_ms,
                    effect_keys=_effect_keys(action),
                )
            ],
        }
        if kind.is_decided:
            failed["action_failure_counts"] = _blacklisting_counts(
                action, failure_counts
            )
        return failed
    logger.debug("Action %r succeeded, world_state=%s", action.name, world_state)
    return {
        "world_state": world_state,
        "current_step": current_step + 1,
        "execution_history": [
            ActionResult(
                action_name=action.name,
                success=True,
                state_before=state_before,
                state_after=state_after,
                cost=_realised_cost(action, state_before),
                duration_ms=duration_ms,
                effect_keys=_effect_keys(action),
            )
        ],
    }


def _effect_keys(action: ActionSpec) -> tuple[str, ...]:
    """The keys the action declares it sets, for :attr:`ActionResult.effect_keys`."""
    return tuple(sorted(str(k) for k in action.effect_key_set()))


def _realised_cost(action: ActionSpec, state_before: Mapping[str, Any]) -> float | None:
    """The action's cost on the full pre-state, or ``None`` if it cannot be evaluated."""
    try:
        return float(action.get_cost(dict(state_before)))
    except Exception:  # a dynamic cost that needs keys this state lacks
        return None


HistoryState = Literal["full", "delta", "planning"]
HISTORY_STATES: tuple[str, ...] = ("full", "delta", "planning")


def _validate_history_state(value: str) -> HistoryState:
    if value not in HISTORY_STATES:
        raise ValueError(
            f"history_state must be one of {HISTORY_STATES}, got {value!r}"
        )
    return value  # type: ignore[return-value]


def _planning_keys_for(
    state: Mapping[str, Any], plan: Plan | None, known: Iterable[ActionSpec]
) -> set[str]:
    """Keys that preconditions, effects or the goal read: the ``"planning"`` subset."""
    actions = list(known) or (list(plan.actions) if plan is not None else [])
    keys: set[str] = set()
    for action in actions:
        keys.update(str(k) for k in action.preconditions)
        keys.update(str(k) for k in action.effect_key_set())
    goal = state.get("goal")
    goals = goal.goals if isinstance(goal, MultiGoal) else [goal]
    for g in goals:
        if isinstance(g, GoalSpec):
            keys.update(str(k) for k in g.conditions)
    return keys


def _compact_entry(
    entry: ActionResult, mode: HistoryState, planning_keys: set[str] | None
) -> ActionResult:
    before, after = entry.state_before, entry.state_after
    if mode == "delta":
        changed = {
            k: v
            for k, v in after.items()
            if k not in before or not strict_equal(before[k], v)
        }
        prior = {k: before[k] for k in changed if k in before}
    else:  # "planning"
        keys = planning_keys or set()
        changed = {k: v for k, v in after.items() if k in keys}
        prior = {k: v for k, v in before.items() if k in keys}
    return replace(entry, state_before=prior, state_after=changed)


def _compact_history(
    result: dict[str, Any], mode: HistoryState, planning_keys: set[str] | None
) -> dict[str, Any]:
    """Shrink the ``ActionResult`` snapshots in an executor update (issue #74).

    ``"full"`` returns ``result`` unchanged.  ``"delta"`` keeps the keys an
    action changed, with their prior values in ``state_before``;
    ``"planning"`` keeps the planning-relevant keys of both snapshots.  Only
    the history entries shrink; the ``world_state`` channel is untouched.
    """
    if mode == "full" or "execution_history" not in result:
        return result
    compacted = [
        _compact_entry(e, mode, planning_keys) for e in result["execution_history"]
    ]
    return {**result, "execution_history": compacted}


def _build_failure(
    action: ActionSpec,
    exc: Exception,
    state_before: dict[str, Any],
    world_state: dict[str, Any],
    kind: FailureKind = FailureKind.TRANSIENT,
    *,
    duration_ms: float | None = None,
) -> dict[str, Any]:
    """Build the failure return dict for the executor.

    ``state_before`` is the state the action ran in, so it includes a
    typed-form answer merged by the HITL gate; returning it as the
    ``world_state`` keeps that answer in the checkpoint after a failure
    instead of dropping it with the action's partial effects (#75).
    """
    logger.warning("Action %r failed: %s", action.name, exc)
    return {
        "status": "action_failed",
        "world_state": dict(state_before),
        "execution_history": [
            ActionResult(
                action_name=action.name,
                success=False,
                state_before=state_before,
                state_after=dict(world_state),
                error=str(exc),
                failure_kind=kind,
                duration_ms=duration_ms,
                effect_keys=_effect_keys(action),
            )
        ],
    }


def _blacklisting_counts(
    action: ActionSpec, failure_counts: Mapping[str, int] | None
) -> dict[str, int]:
    """Merge ``action`` at ``max_retries + 1`` into the existing counts.

    A policy decision (guard block, human denial, invalid form) must
    blacklist the action immediately, but it must not erase the retry
    budgets other actions have already spent (issue #33).
    """
    merged = dict(failure_counts or {})
    merged[action.name] = action.max_retries + 1
    return merged


def _build_guard_block(
    action: ActionSpec,
    guard_results: list[GuardResult],
    state_before: dict[str, Any],
    world_state: dict[str, Any],
    *,
    failure_counts: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Build a failure result dict for a BLOCK-severity guard failure.

    Immediately blacklists the action (failure_count = max_retries + 1) so
    the observer's blacklist logic trips on the first guard block regardless
    of ``action.max_retries``.  A guard block is a policy decision, not a
    transient flake, so retries would be wrong.
    """
    blocking = [r for r in guard_results if not r.passed]
    reason = (
        "; ".join(r.message for r in blocking)
        if blocking
        else GUARD_BLOCKED_ERROR_PREFIX
    )
    result = _build_failure(
        action,
        RuntimeError(f"{GUARD_BLOCKED_ERROR_PREFIX}: {reason}"),
        state_before,
        world_state,
        FailureKind.GUARD_DENIED,
    )
    result["action_failure_counts"] = _blacklisting_counts(action, failure_counts)
    return result


def _approval_decision(resume_value: Any) -> str:
    """Interpret a ``Command(resume=...)`` value for a boolean gate.

    A boolean gate asks a yes/no question, so only an explicit boolean is a
    decision:

    * ``True`` or ``{"approved": True, ...}`` -> ``"approved"``
    * ``False`` or ``{"approved": False, "reason": ...}`` -> ``"denied"``
    * anything else -> ``"invalid"``: ``None``, a string (``"no"`` used to
      count as approval), a number, a list, a dict without ``approved`` or
      with a non-boolean ``approved``.  The caller asks again.
    """
    if resume_value is True:
        return "approved"
    if resume_value is False:
        return "denied"
    if isinstance(resume_value, dict):
        approved = resume_value.get("approved")
        if approved is True:
            return "approved"
        if approved is False:
            return "denied"
    return "invalid"


_APPROVAL_SHAPE_ERROR = {
    "loc": [],
    "msg": "resume with True or False, or {'approved': bool, 'reason': str}",
    "type": "wrong_shape",
}


def _is_form_model(value: Any) -> bool:
    """Return True iff ``value`` is a Pydantic ``BaseModel`` subclass."""
    try:
        from pydantic import BaseModel
    except ImportError:  # pragma: no cover - Pydantic ships with LangChain
        return False
    return isinstance(value, type) and issubclass(value, BaseModel)


def _check_human_approval(
    action: ActionSpec,
    world_state: dict[str, Any],
    state_before: dict[str, Any],
    *,
    failure_counts: Mapping[str, int] | None = None,
) -> dict[str, Any] | None:
    """Gate execution behind a human-approval interrupt when required.

    Three modes (``ActionSpec.require_human_approval``):

    * ``False`` \u2014 no gate; returns ``None`` immediately.
    * ``True`` \u2014 boolean approve/deny gate.
    * Pydantic ``BaseModel`` subclass \u2014 typed-form gate; the interrupt
      payload includes the model's JSON schema; the resume payload is
      validated via ``Model.model_validate`` and merged into world
      state under :attr:`ActionSpec.human_input_key` (or the action's
      name when unset).
    """
    requirement = action.require_human_approval
    if not requirement:
        return None

    if _is_form_model(requirement):
        return _check_form_approval(
            action, world_state, state_before, failure_counts=failure_counts
        )

    payload: dict[str, Any] = {
        "type": "goap_action_approval",
        "action": action.name,
        "preconditions": encode_conditions(action.preconditions),
        "effects": dict(action.get_effects(world_state)),
        "world_state": dict(world_state),
        "attempt": 1,
    }
    while True:
        resume_value = interrupt(payload)
        decision = _approval_decision(resume_value)
        if decision != "invalid":
            break
        # Not an answer to a yes/no question: ask again and say why, rather
        # than guess.  Each round needs a human resume, so nothing loops on
        # its own.
        logger.info(
            "Action %r: approval answer %d not understood (%r); asking again",
            action.name,
            payload["attempt"],
            resume_value,
        )
        payload = {
            **payload,
            "attempt": payload["attempt"] + 1,
            "validation_errors": [dict(_APPROVAL_SHAPE_ERROR)],
            "rejected_payload": resume_value,
        }

    if decision == "approved":
        return None

    # Denied: build a failure result.  Pre-set the failure count to
    # max_retries + 1 so the observer's blacklist threshold trips on the
    # first denial regardless of max_retries (a human denial is a
    # deliberate decision, not a transient flake).
    reason = "denied by operator"
    if isinstance(resume_value, dict):
        reason = resume_value.get("reason", reason)
    result = _build_failure(
        action,
        RuntimeError(f"{HUMAN_APPROVAL_DENIED_ERROR_PREFIX}: {reason}"),
        state_before,
        world_state,
        FailureKind.HUMAN_DENIED,
    )
    result["action_failure_counts"] = _blacklisting_counts(action, failure_counts)
    return result


def _check_form_approval(
    action: ActionSpec,
    world_state: dict[str, Any],
    state_before: dict[str, Any],
    *,
    failure_counts: Mapping[str, int] | None = None,
) -> dict[str, Any] | None:
    """Typed-form HITL gate.  See :func:`_check_human_approval`.

    The resume value is interpreted as follows:

    * ``False`` or ``{"approved": False, "reason": ...}`` (when the model has
      no ``approved`` field) declines the form.  That is a decision, so it
      is recorded and blacklisted exactly like a denied boolean gate.
    * A dict (or model instance) that validates is the answer; it is stored
      under ``human_input_key`` and the action runs.
    * Anything else is an input error, not a decision: the operator is
      asked again and the new interrupt payload carries ``attempt``,
      ``validation_errors`` (``loc`` / ``msg`` / ``type`` per error) and
      ``rejected_payload``.  Each round needs a human resume, so nothing
      loops on its own.
    """
    from pydantic import BaseModel, ValidationError

    model_cls: type[BaseModel] = action.require_human_approval  # type: ignore[assignment]
    key = action.human_input_key or action.name
    existing = world_state.get(key)
    if existing is not None:
        # The operator already answered (earlier attempt of this action, or
        # a pre-filled world state).  Re-asking on every retry threw that
        # answer away (#75); an answer that still validates is reused and
        # only a missing or stale one prompts again.
        try:
            model_cls.model_validate(existing)
        except ValidationError:
            logger.info(
                "Action %r: stored %r answer no longer validates; asking again",
                action.name,
                key,
            )
        else:
            logger.info("Action %r: reusing the operator's %r answer", action.name, key)
            return None
    payload: dict[str, Any] = {
        "type": "goap_action_form",
        "action": action.name,
        "form_schema": model_cls.model_json_schema(),
        "model_name": model_cls.__name__,
        "preconditions": encode_conditions(action.preconditions),
        "effects": dict(action.get_effects(world_state)),
        "world_state": dict(world_state),
        "attempt": 1,
    }
    parsed: BaseModel
    while True:
        resume_value = interrupt(payload)
        if _is_form_denial(resume_value, model_cls):
            reason = "denied by operator"
            if isinstance(resume_value, dict):
                reason = resume_value.get("reason", reason)
            result = _build_failure(
                action,
                RuntimeError(f"{HUMAN_APPROVAL_DENIED_ERROR_PREFIX}: {reason}"),
                state_before,
                world_state,
                FailureKind.HUMAN_DENIED,
            )
            result["action_failure_counts"] = _blacklisting_counts(
                action, failure_counts
            )
            return result
        if isinstance(resume_value, BaseModel):
            parsed = resume_value
            break
        if isinstance(resume_value, dict):
            try:
                parsed = model_cls.model_validate(resume_value)
                break
            except ValidationError as exc:
                errors = [
                    {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]}
                    for e in exc.errors()
                ]
        else:
            errors = [
                {
                    "loc": [],
                    "msg": "form payload must be an object matching the schema",
                    "type": "wrong_shape",
                }
            ]
        logger.info(
            "Action %r: form submission %d rejected (%d error(s)); asking again",
            action.name,
            payload["attempt"],
            len(errors),
        )
        payload = {
            **payload,
            "attempt": payload["attempt"] + 1,
            "validation_errors": errors,
            "rejected_payload": resume_value,
        }

    # Approved: merge the validated form (as a JSON-friendly dict) into
    # world_state under human_input_key (default: action name).  Storing
    # the dict rather than the Pydantic instance keeps the value
    # round-trippable through any checkpointer serializer without
    # extra type registration.
    world_state[key] = parsed.model_dump(mode="json")
    return None


def _is_form_denial(resume_value: Any, model_cls: Any) -> bool:
    """``False``, or ``{"approved": False}`` when the form has no such field."""
    if resume_value is False:
        return True
    return (
        isinstance(resume_value, dict)
        and resume_value.get("approved") is False
        and "approved" not in getattr(model_cls, "model_fields", {})
    )


def _prepare_execution(
    state: GoapState,
) -> tuple[dict[str, Any], Plan, int, ActionSpec] | dict[str, Any]:
    """Validate executor pre-conditions and extract execution context.

    Returns either a ``(world_state, plan, step, action)`` tuple for the
    normal execution path, or a short-circuit result dict when the executor
    should return early without running any action.
    """
    status: str = state.get("status", "")
    plan_obj: Plan | None = state.get("plan")
    current_step: int = state.get("current_step", 0)
    world_state: dict[str, Any] = dict(state.get("world_state", {}))

    if status == "no_plan":
        return {}

    # Empty plan with no remaining steps \u2014 the planner returned a
    # zero-action Plan because the (sub-)goal was already satisfied
    # in the current world state.  Return a no-op update so the
    # observer can detect satisfaction and route accordingly;
    # emitting a ``"<none>"`` failure record here would clutter
    # execution history for legitimate pre-satisfied goals (notably
    # ``MultiGoal`` sub-goals that begin already met).
    if plan_obj is not None and len(plan_obj) == 0:
        return {}

    if plan_obj is None or current_step >= len(plan_obj):
        return {
            "status": "error",
            "execution_history": [
                ActionResult(
                    action_name="<none>",
                    success=False,
                    error="No action to execute",
                )
            ],
        }

    action = plan_obj.actions[current_step]
    return world_state, plan_obj, current_step, action


__all__ = [
    "_apply_result",
    "_build_success",
    "_build_failure",
    "_build_guard_block",
    "_approval_decision",
    "_check_human_approval",
    "_prepare_execution",
]
