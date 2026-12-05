"""Parallel-wave LangGraph executor node.

When a plan contains a sequence of actions whose preconditions /
effects do not interact, they form a *parallel wave* that can be
executed concurrently in the async path or sequentially-in-one-tick
in the sync path.

Both drivers give a wave the same meaning (#129):

* every member runs against the world state as it was at the start of the
  wave and never sees a sibling's writes;
* every member runs, even when a sibling fails; the first failure in plan
  order is reported and the completed siblings are kept (#16).  Every
  member that failed is recorded in ``execution_history`` and spends its
  own retry budget (#177); the reported failure is the wave's last record;
* actions whose declared effects touch the same key never share a wave, and
  two members that return different values for one key raise
  :class:`~langgraph.errors.InvalidUpdateError`, as LangGraph does for two
  parallel nodes writing one channel.  Readings of ``always_observe`` and
  per-action ``observe`` keys are observations, not writes: a sibling's
  write to the key wins, otherwise the last reading in plan order is kept.
"""

from __future__ import annotations

import asyncio
import random
from typing import Any, Iterable, Mapping, Sequence

from langgraph.errors import (
    ErrorCode,
    GraphBubbleUp,
    InvalidUpdateError,
    create_error_message,
)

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
)
from langgoap.graph.nodes._helpers import logger
from langgoap.graph.nodes.executor import (
    _execute_with_retries_async,
    _execute_with_retries_sync,
)
from langgoap.graph.state import (
    ActionResult,
    GoapState,
    rehydrate_state,
    serialize_updates,
)
from langgoap.guards import (
    ActionGuard,
    AsyncActionGuard,
    has_blocking_failure,
    run_guards_async,
    run_guards_sync,
)
from langgoap.planner.transitions import TransitionModel
from langgoap.planner.types import Plan
from langgoap.sensors import AsyncSensor, Sensor
from langgoap.tracing import NullTracer, PlanningTracer, SafeTracerProxy


def _pauses(action: ActionSpec) -> bool:
    """True for an action that interrupts the graph: an approval gate or a wait."""
    return bool(action.require_human_approval) or action.is_wait


def _find_parallel_group(
    plan_actions: tuple[ActionSpec, ...],
    current_step: int,
    deps: dict[int, list[int]] | None = None,
) -> list[int]:
    """Return the maximal set of plan indices that can run in parallel from *current_step*.

    Uses the CSP dependency graph: action j is added to the group as long as it
    does not depend (transitively or directly) on any action already in the
    group and declares no effect key a group member already writes.  The
    group always contains *current_step* as its first element.

    Args:
        plan_actions: All actions in the plan (full tuple, not a slice).
        current_step: Index of the first action to include.
        deps: Pre-computed dependency graph (output of
            :func:`~langgoap.planner.csp.build_dependency_graph`).  When
            ``None``, computed on-the-fly.  Pass this to avoid redundant
            graph construction across waves of the same plan.

    Returns:
        A list of action indices (all >= current_step) that can execute in
        parallel.  A single-element list means no parallelism is available at
        this step.
    """
    if current_step >= len(plan_actions):
        return []

    if deps is None:
        from langgoap.planner.csp import build_dependency_graph

        deps = build_dependency_graph(plan_actions)

    # A human-approval gate pauses the graph with ``interrupt()``, and so
    # does a wait.  Neither may share a wave: siblings launched alongside
    # would run their side effects before the interrupt and run them again
    # after resume.
    if _pauses(plan_actions[current_step]):
        return [current_step]

    group: list[int] = [current_step]
    group_set: set[int] = {current_step}
    # Keys the group's declared effects write: two writers of one key would
    # race, so the second starts the next wave instead (#129).
    written: set[str] = set(plan_actions[current_step].effect_key_set())

    for j in range(current_step + 1, len(plan_actions)):
        # Stop if j depends on any action already in the group.
        if any(d in group_set for d in deps[j]):
            break
        if _pauses(plan_actions[j]):
            break
        keys = plan_actions[j].effect_key_set()
        if keys & written:
            break
        group.append(j)
        group_set.add(j)
        written |= keys

    return group


def _abort_wave(
    failure: dict[str, Any],
    *,
    world_state: dict[str, Any],
    completed: list[ActionResult],
) -> dict[str, Any]:
    """Return a wave-level failure that keeps what the completed siblings did.

    ``failure`` is the per-action failure dict (``action_failed`` status,
    possibly with ``action_failure_counts`` from a guard block or HITL
    denial).  The returned dict carries the merged ``world_state`` with
    every completed sibling's effects applied and an ``execution_history``
    that lists the completed siblings before the failure record, so the
    planner sees them as executed (and auto-blacklists ``can_rerun=False``
    ones) instead of running them again on the next plan (issue #16).
    """
    out = dict(failure)
    out["world_state"] = world_state
    out["execution_history"] = list(completed) + list(
        failure.get("execution_history", [])
    )
    return out


def _delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Keys ``after`` added or changed relative to ``before``."""
    return {k: v for k, v in after.items() if k not in before or before[k] != v}


def _merge_wave(
    world_state: dict[str, Any],
    members: list[tuple[ActionSpec, dict[str, Any]]],
    *,
    always_observe: Iterable[str],
) -> tuple[dict[str, Any], list[ActionResult], list[tuple[ActionSpec, dict[str, Any]]]]:
    """Merge a wave's results, in plan order, into the wave-start state.

    Each member's *delta* is merged, never its full snapshot: a sibling's
    stale copy of a key must not overwrite another sibling's change.

    Returns:
        ``(merged_world, completed_history, failures)``, with ``failures``
        every failed member and its result, in plan order.

    Raises:
        InvalidUpdateError: Two successful members wrote different values to
            the same key.  Readings of observed keys are exempt and never
            overwrite a write.
    """
    merged = dict(world_state)
    completed: list[ActionResult] = []
    failures: list[tuple[ActionSpec, dict[str, Any]]] = []
    writers: dict[str, tuple[str, Any]] = {}
    shared_readings = set(always_observe)
    for action, result in members:
        delta = _delta(world_state, result.get("world_state", world_state))
        if result.get("status") == "action_failed":
            failures.append((action, result))
            # A failure's world_state is its pre-execution snapshot, which
            # carries a typed-form answer the HITL gate merged; keep it so the
            # operator is not asked again (#75).
            merged.update(delta)
            continue
        readings = shared_readings.union(action.observe)
        for key, value in delta.items():
            if key in readings:
                # A reading never overwrites a sibling's write: writes beat
                # readings whatever the plan order.
                if key not in writers:
                    merged[key] = value
                continue
            earlier = writers.get(key)
            if earlier is not None and earlier[1] != value:
                raise InvalidUpdateError(
                    create_error_message(
                        message=(
                            f"At key {key!r}: actions {earlier[0]!r} and "
                            f"{action.name!r} ran in the same parallel wave and "
                            f"wrote different values ({earlier[1]!r}, {value!r}). "
                            f"Declare {key!r} in both actions' effects so they "
                            f"run in separate waves, or use "
                            f'executor="sequential".'
                        ),
                        error_code=ErrorCode.INVALID_CONCURRENT_GRAPH_UPDATE,
                    )
                )
            writers[key] = (action.name, value)
            merged[key] = value
        completed.extend(result.get("execution_history", []))
    return merged, completed, failures


def _count_sibling_failures(
    siblings: list[tuple[ActionSpec, dict[str, Any]]],
    *,
    failure_counts: Mapping[str, int],
    blacklisted: Sequence[str],
) -> tuple[dict[str, int], list[str]]:
    """Spend each sibling failure's retry budget (#177).

    The wave's reported failure is counted by the observer, as a sequential
    step's is; the other members that failed in the same wave are counted
    here, each against its own ``max_retries``.  A policy decision (guard
    block, human denial) already carries its blacklisting count.
    """
    counts = dict(failure_counts)
    blacklist = list(blacklisted)
    for action, result in siblings:
        decided = result.get("action_failure_counts")
        if decided is not None and action.name in decided:
            # A block decides "at least max_retries + 1"; never lower a
            # count that is already past it (e.g. under blacklist_fallback).
            counts[action.name] = max(counts.get(action.name, 0), decided[action.name])
        else:
            counts[action.name] = counts.get(action.name, 0) + 1
        if counts[action.name] > action.max_retries and action.name not in blacklist:
            blacklist.append(action.name)
    return counts, blacklist


class ParallelGoapExecutor:
    """LangGraph node that executes independent plan actions in parallel.

    See :class:`~langgoap.graph.nodes.executor.GoapExecutor` for
    sequential semantics; this class differs only in detecting the
    maximal *parallel wave* starting at ``current_step`` and running
    its members concurrently in the async path.

    Args:
        tracer: Optional :class:`~langgoap.tracing.PlanningTracer` invoked for
            each action in the wave.
        guards: Optional list of :class:`~langgoap.guards.ActionGuard` /
            :class:`~langgoap.guards.AsyncActionGuard` evaluated before each
            action.  A ``BLOCK`` failure aborts that action and the whole wave.
        transition_model: Optional
            :class:`~langgoap.planner.transitions.TransitionModel` consumed
            when a wave action's ``execute`` callable returns ``None`` (or
            is absent).  Mirrors :class:`GoapExecutor` so direct users of
            this class get identical stochastic runtime semantics.
        rng: Optional ``random.Random`` forwarded to
            ``transition_model.sample``.  When omitted, a single
            ``random.Random()`` is created at construction time and
            reused across waves.  Back-off jitter uses a separate stream.
        history_state: See :class:`GoapExecutor`; applied to every record of
            a wave.
        sensors: See :class:`GoapExecutor`.
        effects: See :class:`GoapExecutor`.
        always_observe: See :class:`GoapExecutor`.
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
        # See ``GoapExecutor.__init__`` for the SafeTracerProxy rationale.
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
        # See ``GoapExecutor``: jitter must not consume the sampling stream.
        self._backoff_rng = random.Random()
        # Source-of-truth action map for rebinding fields the serializer
        # cannot round-trip (callable execute, qos, Pydantic
        # require_human_approval class refs, human_input_key strings).
        # See :class:`GoapExecutor._rebind` for the full rationale —
        # same pattern, applied per-action inside each parallel wave.
        if actions:
            ensure_unique_action_names(actions)
        self._actions: dict[str, ActionSpec] = (
            {a.name: a for a in actions} if actions else {}
        )
        # Cache the dependency graph by the plan's action-name signature
        # so it is computed once per plan rather than once per wave.  A
        # name tuple is used (not ``id(plan_actions)``) because Python
        # may reuse object addresses after garbage collection, which
        # would let a stale cache leak across distinct plans.
        self._dep_cache: tuple[tuple[str, ...], dict[int, list[int]]] | None = None

    def _rebind(self, action: ActionSpec) -> ActionSpec:
        """Restore the live ``ActionSpec`` for ``action.name`` if known."""
        return self._actions.get(action.name, action)

    def _get_deps(self, plan_actions: tuple[ActionSpec, ...]) -> dict[int, list[int]]:
        """Return the dependency graph, caching by action-name signature."""
        key = tuple(a.name for a in plan_actions)
        if self._dep_cache is not None and self._dep_cache[0] == key:
            return self._dep_cache[1]
        from langgoap.planner.csp import build_dependency_graph

        deps = build_dependency_graph(plan_actions)
        self._dep_cache = (key, deps)
        return deps

    # ------------------------------------------------------------------
    # Sync path
    # ------------------------------------------------------------------

    def __call__(self, state: GoapState) -> dict[str, Any]:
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
        return self._compact(self._run_wave_sync(state), state)

    def _run_wave_sync(self, state: GoapState) -> dict[str, Any]:
        prep = _prepare_execution(state)
        if isinstance(prep, dict):
            return prep
        world_state, plan_obj, current_step, first_action = prep
        try:
            result = self._act_wave_sync(state, world_state, plan_obj, current_step)
        except StillWaiting as still:
            # A wait runs alone in its wave.  Nothing it watches has changed:
            # no step, no record; the observer routes back and it pauses again.
            return _still_waiting(still)
        return _settle_wait(first_action, result)

    def _act_wave_sync(
        self,
        state: GoapState,
        world_state: dict[str, Any],
        plan_obj: Plan,
        current_step: int,
    ) -> dict[str, Any]:
        deps = self._get_deps(plan_obj.actions)
        group = _find_parallel_group(plan_obj.actions, current_step, deps)
        members = []
        for position, idx in enumerate(group, start=1):
            action = self._rebind(plan_obj.actions[idx])
            logger.debug(
                "ParallelExecutor: running action %r (wave idx %d/%d)",
                action.name,
                position,
                len(group),
            )
            members.append(
                (action, self._run_member_sync(state, world_state, action, idx))
            )
        return self._finish_wave(state, world_state, group, members)

    def _run_member_sync(
        self,
        state: GoapState,
        world_state: dict[str, Any],
        action: ActionSpec,
        idx: int,
    ) -> dict[str, Any]:
        """Run one wave member against its own copy of the wave-start state."""
        ws_snapshot = dict(world_state)
        self._tracer.on_action_start(action, ws_snapshot)
        state_before = dict(ws_snapshot)

        if self._guards:
            guard_results = run_guards_sync(self._guards, action, ws_snapshot)
            if has_blocking_failure(guard_results):
                result = _build_guard_block(
                    action,
                    guard_results,
                    state_before,
                    ws_snapshot,
                    failure_counts=state.get("action_failure_counts", {}),
                )
                self._tracer.on_action_complete(result)
                return result

        denial = _check_human_approval(
            action,
            ws_snapshot,
            state_before,
            failure_counts=state.get("action_failure_counts", {}),
        )
        if denial is not None:
            self._tracer.on_action_complete(denial)
            return denial
        state_before = dict(ws_snapshot)  # includes the operator's answer (#75)

        try:
            raw = (
                None  # a prepared wait, back at its step after a resume
                if _is_prepared(state, action)
                else _execute_with_retries_sync(
                    action,
                    ws_snapshot,
                    tracer=self._tracer,
                    rng=self._backoff_rng,
                )
            )
            returned_dict = self._observation.settle_sync(
                raw,
                action,
                ws_snapshot,
                transition_model=self._transition_model,
                rng=self._rng,
            )
            result = _build_success(
                action,
                idx,
                state_before,
                ws_snapshot,
                check_effects=returned_dict,
                failure_counts=state.get("action_failure_counts", {}),
                strict_contracts=self._strict_contracts,
            )
        except GraphBubbleUp:  # interrupt() inside an action: let LangGraph pause
            raise
        except ActionContractError:
            raise  # strict_contracts: a modeling error stops the run
        except StillWaiting:
            raise  # handled by _run_wave_sync
        except Exception as exc:
            result = _build_failure(action, exc, state_before, ws_snapshot)

        self._tracer.on_action_complete(result)
        return result

    def _finish_wave(
        self,
        state: GoapState,
        world_state: dict[str, Any],
        group: list[int],
        members: list[tuple[ActionSpec, dict[str, Any]]],
    ) -> dict[str, Any]:
        """Merge a wave's member results into the node's update (both drivers)."""
        merged_world, completed, failures = _merge_wave(
            world_state, members, always_observe=self._observation.always_observe
        )
        if failures:
            # Abort the wave but keep what the other members did, so the
            # planner does not run them again (issue #16).  The first failure
            # in plan order is the one the wave reports; every other member
            # that failed is recorded before it and spends its own retry
            # budget (#177), so the reported failure stays the last failed
            # record, where the observer reads it.
            (_, reported), siblings = failures[0], failures[1:]
            out = _abort_wave(
                reported,
                world_state=merged_world,
                completed=completed
                + [
                    record
                    for _, result in siblings
                    for record in result.get("execution_history", [])
                ],
            )
            if siblings:
                counts, blacklist = _count_sibling_failures(
                    siblings,
                    failure_counts=reported.get(
                        "action_failure_counts", state.get("action_failure_counts", {})
                    ),
                    blacklisted=state.get("blacklisted_actions", []),
                )
                out["action_failure_counts"] = counts
                out["blacklisted_actions"] = blacklist
            return out
        return {
            "world_state": merged_world,
            "current_step": max(group) + 1,
            "execution_history": completed,
        }

    # ------------------------------------------------------------------
    # Async path
    # ------------------------------------------------------------------

    async def acall(self, state: GoapState) -> dict[str, Any]:
        return serialize_updates(
            await self._acall_typed(
                rehydrate_state(state, self._actions, goals=self._goals, strict=True)
            )
        )

    async def _acall_typed(self, state: GoapState) -> dict[str, Any]:
        return self._compact(await self._run_wave_async(state), state)

    async def _run_wave_async(self, state: GoapState) -> dict[str, Any]:
        """Async variant \u2014 executes the wave actions concurrently via asyncio.gather."""
        prep = _prepare_execution(state)
        if isinstance(prep, dict):
            return prep
        world_state, plan_obj, current_step, first_action = prep
        try:
            result = await self._act_wave_async(
                state, world_state, plan_obj, current_step
            )
        except StillWaiting as still:
            return _still_waiting(still)  # see _run_wave_sync
        return _settle_wait(first_action, result)

    async def _act_wave_async(
        self,
        state: GoapState,
        world_state: dict[str, Any],
        plan_obj: Plan,
        current_step: int,
    ) -> dict[str, Any]:
        deps = self._get_deps(plan_obj.actions)
        group = _find_parallel_group(plan_obj.actions, current_step, deps)

        actions = [self._rebind(plan_obj.actions[idx]) for idx in group]
        results = await asyncio.gather(
            *(
                self._run_member_async(state, world_state, action, idx)
                for action, idx in zip(actions, group)
            )
        )
        return self._finish_wave(state, world_state, group, list(zip(actions, results)))

    async def _run_member_async(
        self,
        state: GoapState,
        world_state: dict[str, Any],
        action: ActionSpec,
        idx: int,
    ) -> dict[str, Any]:
        """Async sibling of :meth:`_run_member_sync`."""
        # Each parallel action gets a snapshot of the world-state as it
        # was at the start of this wave (independent actions don't see
        # each other's in-progress effects).
        ws_snapshot = dict(world_state)

        await self._tracer.aon_action_start(action, ws_snapshot)
        state_before = dict(ws_snapshot)

        if self._guards:
            guard_results = await run_guards_async(self._guards, action, ws_snapshot)
            if has_blocking_failure(guard_results):
                result = _build_guard_block(
                    action,
                    guard_results,
                    state_before,
                    ws_snapshot,
                    failure_counts=state.get("action_failure_counts", {}),
                )
                await self._tracer.aon_action_complete(result)
                return result

        denial = _check_human_approval(
            action,
            ws_snapshot,
            state_before,
            failure_counts=state.get("action_failure_counts", {}),
        )
        if denial is not None:
            await self._tracer.aon_action_complete(denial)
            return denial
        state_before = dict(ws_snapshot)  # includes the operator's answer (#75)

        try:
            raw = (
                None
                if _is_prepared(state, action)
                else await _execute_with_retries_async(
                    action,
                    ws_snapshot,
                    tracer=self._tracer,
                    rng=self._backoff_rng,
                )
            )
            returned_dict = await self._observation.settle_async(
                raw,
                action,
                ws_snapshot,
                transition_model=self._transition_model,
                rng=self._rng,
            )
            result = _build_success(
                action,
                idx,
                state_before,
                ws_snapshot,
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
            raise  # handled by _run_wave_async
        except Exception as exc:
            result = _build_failure(action, exc, state_before, ws_snapshot)

        await self._tracer.aon_action_complete(result)
        return result


__all__ = ["ParallelGoapExecutor", "_find_parallel_group"]
