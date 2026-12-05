"""LangGraph observer node \u2014 routes the graph after each action.

After each action execution the observer decides whether to:
  - end (goal achieved, replan budget exhausted, no plan, or hard fail),
  - re-enter the planner (replan), or
  - continue executing (more actions remain in the current plan).
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from langgoap.termination import TerminationPolicy

from langgraph.graph import END
from langgraph.types import Command

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec, MultiGoal
from langgoap.graph.nodes._helpers import _planning_keys, logger
from langgoap.graph.state import ActionResult, GoapState, rehydrate_state
from langgoap.graph.stream_events import emit_stream_event
from langgoap.history import (
    ExecutionRecord,
    StoreExecutionHistory,
    compute_goal_hash,
)
from langgoap.planner.types import Plan
from langgoap.predicates import condition_met
from langgoap.state import PlanningState
from langgoap.tracing import NullTracer, PlanningTracer, SafeTracerProxy
from langgoap.types import FailureKind, ReplanKind, ReplanStrategy


def _get_last_failed_result(state: GoapState) -> ActionResult | None:
    """Extract the last failed :class:`ActionResult` in ``execution_history``."""
    history: Sequence[ActionResult] = state.get("execution_history", [])
    for result in reversed(history):
        if not result.success:
            return result
    return None


def _get_last_failed_action(state: GoapState) -> str | None:
    """Extract the action name from the last failed ActionResult in history."""
    last = _get_last_failed_result(state)
    return last.action_name if last is not None else None


def _get_max_retries(action_name: str, actions: list[ActionSpec]) -> int:
    """Look up the max_retries value for *action_name*, defaulting to 0."""
    for action in actions:
        if action.name == action_name:
            return action.max_retries
    return 0


def _resolve_active_goal(state: GoapState) -> GoalSpec | None:
    """Resolve the goal that was active at termination (handles ``MultiGoal``).

    During compensation the state's goal is the safe goal; the run is still
    attributed to the goal it set out to achieve.
    """
    compensation = state.get("compensation")
    if compensation:
        return GoalSpec.from_dict(compensation["goal"])
    raw_goal = state.get("goal")
    if raw_goal is None:
        return None
    if isinstance(raw_goal, MultiGoal):
        idx = state.get("current_subgoal_index", 0)
        if idx >= len(raw_goal.goals):
            idx = len(raw_goal.goals) - 1
        return raw_goal.goals[idx]
    return raw_goal


def _outcome_from_status(status: str) -> str | None:
    """Map a terminal status string to an ``ExecutionRecord`` outcome, or ``None``."""
    if status == "goal_achieved":
        return "success"
    if status in {"failed", "no_plan", "error", "compensated"}:
        return "failed"
    return None


#: Terminal statuses that lose the goal and so trigger compensation.
_LOST_STATUSES = frozenset({"failed", "no_plan"})


def _compensate(
    state: GoapState, cmd: Command[str], actions: Sequence[ActionSpec]
) -> Command[str]:
    """Turn a lost run into a re-plan to the policy's ``safe_goal`` (#143).

    Outside compensation, a ``failed`` / ``no_plan`` end of a goal whose
    policy names a ``safe_goal`` that does not already hold becomes a
    re-plan to the safe goal, allowing only the actions that compensate one
    that ran (or any action, per ``compensate_with``).  During compensation,
    reaching the safe goal ends the run ``compensated``; losing it ends the
    run ``failed`` with a ``compensation_failed`` reason.
    """
    if cmd.goto != END:
        return cmd
    update = dict(cmd.update or {})
    status = update.get("status")
    compensation = state.get("compensation")
    if compensation:
        after = compensation["reason"]
        if status == "goal_achieved":
            update["status"] = "compensated"
            update["replan_reason"] = f"compensated after {after}"
            return Command(goto=END, update=update)
        if status in _LOST_STATUSES:
            why = update.get("replan_reason") or status
            update["status"] = "failed"
            update["replan_reason"] = f"compensation_failed ({why}) after {after}"
        return Command(goto=END, update=update)
    if status not in _LOST_STATUSES:
        return cmd
    goal = state.get("goal")
    if not isinstance(goal, GoalSpec) or goal.policy.safe_goal is None:
        return cmd
    safe = goal.policy.safe_goal
    if _is_goal_satisfied(safe, state.get("world_state", {})):
        return cmd  # nothing to undo: keep the original outcome
    reason = str(update.get("replan_reason") or status)
    allowed: list[str] | None = None
    if goal.policy.compensate_with == "compensating":
        ran = {r.action_name for r in state.get("execution_history", []) if r.success}
        allowed = sorted(a.name for a in actions if ran.intersection(a.compensates))
    logger.info(
        "Goal lost (%s): compensating towards %s", reason, dict(safe.conditions)
    )
    return Command(
        goto="planner",
        update={
            "goal": safe.to_dict(),
            "status": "compensating",
            "replan_reason": f"compensation: {reason}",
            "replan_kind": ReplanKind.COMPENSATION.value,
            # The abandoned goal's plan is no prior plan for the safe goal: a
            # repair strategy must not patch it.  The planner still counts
            # the round as a replan through ``replan_kind``.
            "plan": None,
            "current_step": 0,
            # The safe goal gets its own replan budget.
            "failure_replan_count": 0,
            "compensation": {
                "goal": goal.to_dict(),
                "status": status,
                "reason": reason,
                "allowed": allowed,
                "explanation": state.get("no_plan_explanation"),
            },
        },
    )


def _is_goal_satisfied(goal: GoalSpec, world_state: dict[str, Any]) -> bool:
    """Return True when every goal condition is present and equal in ``world_state``.

    ``k in world_state`` must be checked first because ``dict.get(k)`` returns
    ``None`` for missing keys, which would incorrectly satisfy a ``None``-valued
    goal condition when the key is simply absent.

    :class:`~langgoap.planner.utility.NirvanaGoal` instances are
    explicitly never satisfied — utility-AI agents drive themselves
    forward without a completion criterion and the loop ends only when
    the planner runs out of applicable actions.
    """
    from langgoap.planner.utility import is_nirvana

    if is_nirvana(goal):
        return False
    return all(condition_met(world_state, k, v) for k, v in goal.conditions.items())


def _route_multi_goal(
    raw_goal: MultiGoal, state: GoapState, world_state: dict[str, Any]
) -> Command[str] | None:
    """Advance ``MultiGoal`` bookkeeping; ``None`` means fall through to single-goal logic.

    In ``sequential`` mode, a satisfied sub-goal advances the index and
    resets per-sub-goal accounting (replan budget, blacklist, failure counts).
    In ``any`` mode, the planner already committed to a specific sub-goal via
    ``current_subgoal_index`` \u2014 satisfying it ends the run; we do not chase
    the remaining alternatives.
    """
    idx = state.get("current_subgoal_index", 0)
    # A sequential run that skipped unreachable stages (``on_infeasible=
    # "skip"``) did not achieve the composite goal; say so (issue #35).
    final_status = "partial" if state.get("skipped_subgoals") else "goal_achieved"
    if idx >= len(raw_goal.goals):
        return Command(goto=END, update={"status": final_status})
    current_sub = raw_goal.goals[idx]
    if not _is_goal_satisfied(current_sub, world_state):
        return None
    if raw_goal.mode == "sequential" and idx + 1 < len(raw_goal.goals):
        return Command(
            goto="planner",
            update={
                "current_subgoal_index": idx + 1,
                "plan": None,
                "current_step": 0,
                "replan_reason": "subgoal_achieved",
                "replan_kind": None,
                "replan_count": 0,
                "failure_replan_count": 0,
                "replan_counts_by_kind": {},
                "blacklisted_actions": [],
                "action_failure_counts": {},
            },
        )
    return Command(goto=END, update={"status": final_status})


def _route_replan_limit(
    goal: GoalSpec, state: GoapState, next_kind: ReplanKind
) -> Command[str] | None:
    """Emit a terminal ``failed`` command when the applicable replan cap is exhausted.

    Only failure-driven kinds count against ``GoalPolicy.max_replans``
    (issues #127, #128).  Favourable deviations can be capped separately
    via ``GoalPolicy.max_favourable_replans`` (0 = unlimited).
    """
    if next_kind.is_failure_driven:
        failure_count: int = state.get("failure_replan_count", 0)
        if goal.policy.max_replans > 0 and failure_count >= goal.policy.max_replans:
            return Command(
                goto=END,
                update={
                    "status": "failed",
                    "replan_reason": (
                        f"max_replans_exceeded ({goal.policy.max_replans})"
                    ),
                },
            )
    elif next_kind == ReplanKind.FAVOURABLE_DEVIATION:
        cap = goal.policy.max_favourable_replans
        if cap > 0:
            by_kind = state.get("replan_counts_by_kind") or {}
            fav_count = by_kind.get(ReplanKind.FAVOURABLE_DEVIATION.value, 0)
            if fav_count >= cap:
                return Command(
                    goto=END,
                    update={
                        "status": "failed",
                        "replan_reason": f"max_favourable_replans_exceeded ({cap})",
                    },
                )
    return None


class GoapObserver:
    """LangGraph node that decides the next step via Command routing.

    After each action execution, the observer checks:
    1. Goal achieved \u2192 END
    2. Action failed \u2192 replan
    3. EVERY_ACTION replan strategy \u2192 replan
    4. State deviation from expected \u2192 replan
    5. More actions remain \u2192 continue executing
    6. Plan exhausted but goal not met \u2192 replan

    Args:
        actions: The available action specs.  When provided, deviation
            detection compares only planning-relevant keys (those
            appearing in action preconditions/effects and goal
            conditions) rather than the entire world state.  This
            prevents non-planning data (document lists, LLM responses)
            from triggering spurious replanning.  ``max_retries`` for
            blacklisting is read from these specs first and from the specs
            carried by the plan otherwise, so a manual graph built without
            ``actions`` keeps its retry budgets.
        tracer: Optional :class:`PlanningTracer` invoked on terminal
            states (``on_goal_achieved`` / ``on_plan_failed``).
            **Known limitation:** mid-run ``MultiGoal``
            sub-goal completions do **not** emit tracer events \u2014 the
            tracer stays silent until the whole ``MultiGoal``
            terminates.  A future ``on_subgoal_achieved`` hook is out
            of scope for now.
        history: Optional :class:`StoreExecutionHistory` that records
            one :class:`ExecutionRecord` per terminal state so downstream
            analytics can query past runs by goal or by failing action.
            For ``MultiGoal`` runs the record captures the sub-goal
            that was active at termination.
    """

    def __init__(
        self,
        actions: list[ActionSpec] | None = None,
        *,
        tracer: PlanningTracer | None = None,
        history: StoreExecutionHistory | None = None,
        termination_policies: "list[TerminationPolicy] | None" = None,
        goals: Sequence[GoalSpec | MultiGoal] = (),
    ) -> None:
        self._actions = actions or []
        # The graph's own goals, rebound by declarative form (#131).
        self._goals = tuple(goals)
        self._actions_by_name = {a.name: a for a in self._actions}
        # See ``GoapExecutor.__init__`` for the SafeTracerProxy rationale.
        self._tracer: PlanningTracer = SafeTracerProxy(tracer or NullTracer())
        self._history = history
        self._termination_policies: list[TerminationPolicy] = (
            list(termination_policies) if termination_policies else []
        )

    def _consult_termination(self, state: GoapState) -> Command[str] | None:
        """Return a terminal Command if any policy fires, else ``None``.

        Each policy call is wrapped in try/except so a misbehaving
        user policy never crashes the observer — termination is a
        routing decision, not a place to leak exceptions.
        """
        for policy in self._termination_policies:
            try:
                decision = policy.should_terminate(state)
            except Exception as exc:
                logger.warning(
                    "Termination policy %r raised: %s — treating as no-op",
                    getattr(policy, "name", type(policy).__name__),
                    exc,
                )
                continue
            if decision is not None:
                logger.info(
                    "Early termination by %s: %s",
                    decision.policy_name,
                    decision.reason,
                )
                return Command(
                    goto=END,
                    update={
                        "status": "terminated",
                        "replan_reason": (f"{decision.policy_name}: {decision.reason}"),
                    },
                )
        return None

    def __call__(self, state: GoapState) -> Command[str]:
        state = rehydrate_state(state, self._actions, goals=self._goals, strict=True)
        cmd = _compensate(state, self._route(state), self._known_actions(state))
        self._fire_sync_tracer(state, cmd)
        self._maybe_record_sync(state, cmd)
        return cmd

    async def acall(self, state: GoapState) -> Command[str]:
        """Async variant \u2014 mirrors :meth:`__call__` but fires async hooks."""
        state = rehydrate_state(state, self._actions, goals=self._goals, strict=True)
        cmd = _compensate(state, self._route(state), self._known_actions(state))
        await self._fire_async_tracer(state, cmd)
        await self._maybe_record_async(state, cmd)
        return cmd

    def _known_actions(self, state: GoapState) -> list[ActionSpec]:
        """The observer's actions, else (a manual graph) the plan's."""
        if self._actions:
            return list(self._actions)
        plan_obj = state.get("plan")
        return list(plan_obj.actions) if plan_obj is not None else []

    def _fire_sync_tracer(self, state: GoapState, cmd: Command[str]) -> None:
        update = cmd.update or {}
        if cmd.goto == END:
            status = update.get("status")
            if status == "goal_achieved":
                self._tracer.on_goal_achieved(state.get("world_state", {}))
            elif status in {"failed", "no_plan", "error", "terminated", "compensated"}:
                reason = update.get("replan_reason") or status
                self._tracer.on_plan_failed(reason, 0.0)
                emit_stream_event("failed", status=status, reason=reason)

    async def _fire_async_tracer(self, state: GoapState, cmd: Command[str]) -> None:
        update = cmd.update or {}
        if cmd.goto == END:
            status = update.get("status")
            if status == "goal_achieved":
                await self._tracer.aon_goal_achieved(state.get("world_state", {}))
            elif status in {"failed", "no_plan", "error", "terminated", "compensated"}:
                reason = update.get("replan_reason") or status
                await self._tracer.aon_plan_failed(reason, 0.0)
                emit_stream_event("failed", status=status, reason=reason)

    def _build_record(
        self, state: GoapState, cmd: Command[str]
    ) -> ExecutionRecord | None:
        """Return an ``ExecutionRecord`` for a terminal command, or ``None``.

        Records are only built when the command routes to ``END`` with a
        non-trivial status \u2014 no record is emitted for intermediate
        observer decisions.  For ``MultiGoal`` runs, the record captures
        the sub-goal that was active at termination so downstream
        analytics can attribute success/failure correctly.
        """
        if cmd.goto != END:
            return None
        goal = _resolve_active_goal(state)
        if goal is None:
            return None
        outcome = _outcome_from_status((cmd.update or {}).get("status", "unknown"))
        if outcome is None:
            return None
        plan_obj: Plan | None = state.get("plan")
        # Realised figures come from the execution history, not from the
        # final plan: after replans the plan omits earlier executed steps
        # and never shows failures (issue #51).
        history: Sequence[ActionResult] = state.get("execution_history", [])
        successes = [h for h in history if h.success]
        failures = [h for h in history if not h.success]
        actual_cost = 0.0
        for entry in successes:
            if entry.cost is not None:
                # Recorded by the executor on the full pre-state (#74).
                actual_cost += entry.cost
                continue
            spec = self._actions_by_name.get(entry.action_name)
            if spec is not None:
                actual_cost += float(spec.get_cost(entry.state_before))
        return ExecutionRecord(
            goal_hash=compute_goal_hash(goal),
            goal_conditions=dict(goal.conditions),
            plan_actions=tuple(h.action_name for h in successes),
            expected_cost=plan_obj.total_cost if plan_obj else 0.0,
            actual_cost=actual_cost,
            outcome=outcome,
            replan_count=state.get("replan_count", 0),
            timestamp=datetime.now(timezone.utc),
            metadata={
                "failed_attempts": [
                    {"action": h.action_name, "error": h.error} for h in failures
                ],
                "final_plan": list(plan_obj.action_names) if plan_obj else [],
            },
            failed_actions=tuple(h.action_name for h in failures),
        )

    def _maybe_record_sync(self, state: GoapState, cmd: Command[str]) -> None:
        if self._history is None:
            return
        record = self._build_record(state, cmd)
        if record is None:
            return
        try:
            self._history.record(record)
        except Exception:  # pragma: no cover - defensive
            logger.exception("Failed to record execution history")

    async def _maybe_record_async(self, state: GoapState, cmd: Command[str]) -> None:
        if self._history is None:
            return
        record = self._build_record(state, cmd)
        if record is None:
            return
        try:
            await self._history.arecord(record)
        except Exception:  # pragma: no cover - defensive
            logger.exception("Failed to record execution history")

    def _route(self, state: GoapState) -> Command[str]:
        raw_goal: GoalSpec | MultiGoal | None = state.get("goal")
        world_state: dict[str, Any] = state.get("world_state", {})
        plan_obj: Plan | None = state.get("plan")
        current_step: int = state.get("current_step", 0)
        status: str = state.get("status", "")

        if raw_goal is None:
            return Command(
                goto=END,
                update={"status": "error", "replan_reason": "no goal specified"},
            )

        # Goal satisfaction is checked before termination policies: a run
        # that finishes on the very step that exhausts a cap has achieved
        # its goal, and reporting it as ``terminated`` forced users to set
        # every cap strictly above the plan length (issue #47).  A cap hit
        # while the goal is still open terminates as before.
        multi_cmd: Command[str] | None = None
        if isinstance(raw_goal, MultiGoal):
            multi_cmd = _route_multi_goal(raw_goal, state, world_state)
            if multi_cmd is not None and multi_cmd.goto == END:
                return multi_cmd
            goal = raw_goal.goals[state.get("current_subgoal_index", 0)]
        else:
            goal = raw_goal
            if _is_goal_satisfied(goal, world_state):
                return Command(goto=END, update={"status": "goal_achieved"})

        terminate_cmd = self._consult_termination(state)
        if terminate_cmd is not None:
            return terminate_cmd

        if multi_cmd is not None:
            # Sequential sub-goal satisfied: advance (the composite goal is
            # still open, so the cap check above applied first).
            return multi_cmd

        if status == "no_plan":
            # Reported before the replan budget: a final ``no_plan`` is a
            # planning outcome, not a ``max_replans_exceeded`` failure (#64).
            return Command(goto=END, update={"status": "no_plan"})

        never = goal.policy.replan_strategy == ReplanStrategy.NEVER

        if status == "action_failed":
            return self._route_action_failed(goal, state, never)

        # Check for state deviations before EVERY_ACTION's scheduled replan:
        # a step that lands on its expected state under EVERY_ACTION is a
        # scheduled replan (uncounted), whereas a step that stalled or drifted
        # is a real deviation (favourable or unfavourable) so stalling actions
        # are still bounded by max_replans.
        if (
            not never
            and plan_obj is not None
            and current_step > 0
            and current_step <= len(plan_obj.expected_states)
            and goal.policy.replan_strategy
            in (ReplanStrategy.ON_DEVIATION, ReplanStrategy.EVERY_ACTION)
        ):
            deviation_cmd = self._route_deviation_check(
                goal, state, plan_obj, world_state, current_step
            )
            if deviation_cmd is not None:
                return deviation_cmd

        if goal.policy.replan_strategy == ReplanStrategy.EVERY_ACTION:
            return Command(
                goto="planner",
                update={
                    "replan_reason": "every_action_replan",
                    "replan_kind": ReplanKind.SCHEDULED.value,
                },
            )

        if plan_obj is not None and current_step < len(plan_obj):
            return Command(goto="executor")

        if never:
            return Command(
                goto=END,
                update={"status": "failed", "replan_reason": "plan_exhausted"},
            )
        limit_cmd = _route_replan_limit(goal, state, ReplanKind.PLAN_EXHAUSTED)
        if limit_cmd is not None:
            return limit_cmd
        return Command(
            goto="planner",
            update={
                "replan_reason": "plan_exhausted",
                "replan_kind": ReplanKind.PLAN_EXHAUSTED.value,
            },
        )

    def _route_action_failed(
        self, goal: GoalSpec, state: GoapState, never: bool
    ) -> Command[str]:
        """Handle the ``action_failed`` status: blacklist + replan, or stop."""
        if never:
            # With NEVER, treat a failed action as a hard stop.
            return Command(
                goto=END,
                update={"status": "failed", "replan_reason": "action_failed"},
            )
        last_failed = _get_last_failed_result(state)
        failed_name = last_failed.action_name if last_failed is not None else None
        if failed_name is None:
            limit_cmd = _route_replan_limit(goal, state, ReplanKind.FAILURE)
            if limit_cmd is not None:
                return limit_cmd
            return Command(
                goto="planner",
                update={
                    "replan_reason": "action_failed",
                    "replan_kind": ReplanKind.FAILURE.value,
                },
            )
        counts = dict(state.get("action_failure_counts", {}))
        counts[failed_name] = counts.get(failed_name, 0) + 1
        blacklist = list(state.get("blacklisted_actions", []))
        # Specs given to the observer win; a manual graph that passed none
        # still gets the ``max_retries`` the plan's specs carry (#64).
        plan_obj = state.get("plan")
        known = list(self._actions) + (
            list(plan_obj.actions) if plan_obj is not None else []
        )
        max_retries = _get_max_retries(failed_name, known)
        blacklisted_now = False
        if counts[failed_name] > max_retries:
            blacklisted_now = True
            if failed_name not in blacklist:
                blacklist.append(failed_name)
        failure_kind = last_failed.failure_kind if last_failed is not None else None
        if failure_kind in (FailureKind.GUARD_DENIED, FailureKind.HUMAN_DENIED):
            kind = ReplanKind.DENIED
        elif failure_kind is FailureKind.CONTRACT_VIOLATION:
            kind = ReplanKind.CONTRACT_VIOLATION
        elif blacklisted_now:
            kind = ReplanKind.BLACKLIST
        else:
            kind = ReplanKind.FAILURE
        limit_cmd = _route_replan_limit(goal, state, kind)
        if limit_cmd is not None:
            return limit_cmd
        return Command(
            goto="planner",
            update={
                "replan_reason": "action_failed",
                "replan_kind": kind.value,
                "action_failure_counts": counts,
                "blacklisted_actions": blacklist,
            },
        )

    def _route_deviation_check(
        self,
        goal: GoalSpec,
        state: GoapState,
        plan_obj: Plan,
        world_state: dict[str, Any],
        current_step: int,
    ) -> Command[str] | None:
        """Return a replan command when planning-relevant state has deviated."""
        # Compare only planning-relevant keys so that changes to execution
        # context (documents, generations, etc.) don't trigger replanning.
        pkeys = _planning_keys(self._actions, goal)
        planning_state = PlanningState.from_dict(world_state, keys=pkeys)
        expected_raw = plan_obj.expected_states[current_step - 1]
        # Filter expected state to the same planning keys so
        # manually-constructed plans (e.g. in tests) don't cause
        # false deviations from non-planning keys.
        expected = PlanningState.from_dict(expected_raw.to_dict(), keys=pkeys)
        if planning_state != expected:
            # Check if the world skipped ahead to a later expected state along
            # the current plan (issue #128).  A deviation that also carries an
            # extra planning-key change is re-checked in GoapPlanner once the
            # new plan is computed (strict suffix of the remaining old plan),
            # provided failure_replan_count has not already reached max_replans.
            ahead = any(
                planning_state == PlanningState.from_dict(future.to_dict(), keys=pkeys)
                for future in plan_obj.expected_states[current_step:]
            )
            kind = (
                ReplanKind.FAVOURABLE_DEVIATION
                if ahead
                else ReplanKind.UNFAVOURABLE_DEVIATION
            )
            limit_cmd = _route_replan_limit(goal, state, kind)
            if limit_cmd is not None:
                return limit_cmd
            return Command(
                goto="planner",
                update={
                    "replan_reason": "state_deviation",
                    "replan_kind": kind.value,
                },
            )
        return None


__all__ = ["GoapObserver"]
