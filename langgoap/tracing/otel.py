"""An OpenTelemetry :class:`PlanningTracer` following the GenAI agent conventions (#147).

Span structure, per graph thread:

* ``invoke_workflow [name]``: one run, from its first planning round to the
  goal or a terminal failure.  Attributes: goal conditions, status, replan
  count.  Re-plans are ``langgoap.replan`` events; waits and approvals are
  ``langgoap.wait`` / ``langgoap.approval_requested`` events.
* ``plan [name]``: each planning round, a child of the workflow.  Strategy,
  plan actions and cost, nodes explored, the re-plan kind that caused it.
* ``execute_tool {action}``: each action, a child of the workflow.  Success,
  failure kind, in-executor retries (``langgoap.retry`` events), and
  ``langgoap.action.duration_ms``, how long ``execute`` itself ran
  (``ActionResult.duration_ms``, #233).  The span opens when the action is
  admitted, before its guards and an approval's ``interrupt()``, so a gated
  action's span also covers the operator's wait: read the attribute, not
  the span's length, for the action's own time.  An action that declares
  ``metadata["llm_role"]`` has it as ``langgoap.action.llm_role``, and the
  model calls it made (``ActionResult.llm_usage``) are
  ``langgoap.llm.{role}.calls`` / ``.tokens`` / ``.cost_usd``.

Every span is ``INTERNAL`` and carries the graph's ``thread_id`` as
``gen_ai.conversation.id`` when there is one.  Attribute names live in
:mod:`langgoap.tracing._otel_semconv`, pinned to one revision of the
(still *Development*) spec.

Requires ``opentelemetry-api`` (``pip install "langgoap[otel]"``); configure
an SDK and exporter as usual, or pass ``tracer_provider``.
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from langgoap.tracing import _otel_semconv as sc
from langgoap.tracing._context import current_thread_id
from langgoap.tracing.null import NullTracer

logger = logging.getLogger("langgoap.tracing.otel")

__all__ = ["OpenTelemetryTracer"]


@dataclass
class _Run:
    """The open spans of one thread's run."""

    workflow: Any
    plan: Any = None
    actions: dict[str, Any] = field(default_factory=dict)
    retries: dict[str, int] = field(default_factory=dict)
    last_error: dict[str, str] = field(default_factory=dict)
    replan_count: int = 0


class OpenTelemetryTracer(NullTracer):
    """Emit OpenTelemetry spans for the planning loop (see the module docstring).

    Args:
        tracer_provider: The provider to get a tracer from; the global one by
            default.
        workflow_name: A low-cardinality name for the workflow, recorded as
            ``gen_ai.agent.name`` and appended to span names.  The spec asks
            not to record framework defaults, so nothing is recorded without
            one.

    Spans of a run paused by a wait or a question stay open until the run
    resumes in this process; :meth:`close` ends whatever is still open.

    Runs are told apart by the graph's ``thread_id``, so runs that overlap in
    time on one tracer must each have their own.  Runs without one (and, on
    Python 3.10, every async run, where LangGraph cannot expose the run's
    config to the hooks) share a single slot: run those one at a time, or
    give each its own tracer.  No narrower scope is reliable: LangGraph gives
    each node a fresh context and run id, so nothing set in one node is seen
    by the next, and the async parallel executor fires each action's hooks
    from its own asyncio task.
    """

    def __init__(
        self, *, tracer_provider: Any = None, workflow_name: str | None = None
    ) -> None:
        try:
            from opentelemetry import trace
        except ImportError as exc:  # pragma: no cover - exercised without the extra
            raise ImportError(
                "OpenTelemetryTracer needs opentelemetry-api: "
                'pip install "langgoap[otel]"'
            ) from exc
        self._trace = trace
        provider = tracer_provider or trace.get_tracer_provider()
        from langgoap._version import __version__

        self._tracer = provider.get_tracer("langgoap", __version__)
        self._name = workflow_name
        self._runs: dict[str | None, _Run] = {}
        self._lock = threading.Lock()

    # -- helpers -----------------------------------------------------------

    def _span_name(self, operation: str) -> str:
        return f"{operation} {self._name}" if self._name else operation

    def _base(self, operation: str, thread: str | None) -> dict[str, Any]:
        attrs: dict[str, Any] = {sc.OPERATION_NAME: operation}
        if self._name:
            attrs[sc.AGENT_NAME] = self._name
        if thread is not None:
            attrs[sc.CONVERSATION_ID] = thread
        return attrs

    def _child(self, run: _Run, name: str, attrs: Mapping[str, Any]) -> Any:
        context = self._trace.set_span_in_context(run.workflow)
        return self._tracer.start_span(
            name,
            context=context,
            kind=self._trace.SpanKind.INTERNAL,
            attributes=dict(attrs),
        )

    def _run(self, thread: str | None) -> _Run | None:
        with self._lock:
            return self._runs.get(thread)

    def _guard(self, hook: str, func: Any, *args: Any) -> None:
        try:
            func(*args)
        except Exception:  # a tracer must never break the run
            logger.warning("OpenTelemetryTracer.%s failed", hook, exc_info=True)

    def _end_run(self, thread: str | None, status: str, error: str | None) -> None:
        with self._lock:
            run = self._runs.pop(thread, None)
        if run is None:
            return
        Status, StatusCode = self._trace.Status, self._trace.StatusCode
        for span in [*run.actions.values(), run.plan]:
            if span is not None:
                span.add_event(sc.EVENT_CLOSED, {sc.STATUS: status})
                span.end()
        run.workflow.set_attribute(sc.STATUS, status)
        run.workflow.set_attribute(sc.REPLAN_COUNT, run.replan_count)
        if error is None:
            run.workflow.set_status(Status(StatusCode.OK))
        else:
            run.workflow.set_attribute(sc.ERROR_TYPE, error)
            run.workflow.set_status(Status(StatusCode.ERROR, error))
        run.workflow.end()

    # -- planning ----------------------------------------------------------

    def on_plan_start(self, goal: Any, state: Any, strategy_name: str) -> None:
        self._guard("on_plan_start", self._plan_start, goal, strategy_name)

    def _plan_start(self, goal: Any, strategy_name: str) -> None:
        thread = current_thread_id()
        with self._lock:
            run = self._runs.get(thread)
            if run is None:
                attrs = self._base(sc.OP_INVOKE_WORKFLOW, thread)
                conditions = getattr(goal, "conditions", None)
                if conditions is not None:
                    attrs[sc.GOAL_CONDITIONS] = _json(dict(conditions))
                workflow = self._tracer.start_span(
                    self._span_name(sc.OP_INVOKE_WORKFLOW),
                    kind=self._trace.SpanKind.INTERNAL,
                    attributes=attrs,
                )
                run = self._runs[thread] = _Run(workflow)
        if run.plan is not None:
            run.plan.end()
        attrs = self._base(sc.OP_PLAN, thread)
        attrs[sc.PLAN_STRATEGY] = strategy_name
        run.plan = self._child(run, self._span_name(sc.OP_PLAN), attrs)

    def on_strategy_chosen(self, strategy_name: str) -> None:
        run = self._run(current_thread_id())
        if run is not None and run.plan is not None:
            self._guard(
                "on_strategy_chosen",
                run.plan.set_attribute,
                sc.PLAN_STRATEGY,
                strategy_name,
            )

    def on_replan(
        self,
        reason: str,
        plan: Any,
        duration_ms: float | None = None,
        kind: Any = None,
    ) -> None:
        # The planner reports a replacement plan through on_replan *instead
        # of* on_plan_complete, so this hook also completes the plan span.
        self._guard("on_replan", self._replan, reason, kind)
        self._guard("on_replan", self._plan_complete, plan, duration_ms)

    def _replan(self, reason: str, kind: Any) -> None:
        run = self._run(current_thread_id())
        if run is None:
            return
        run.replan_count += 1
        kind_value = str(getattr(kind, "value", kind)) if kind is not None else ""
        attrs = {sc.REPLAN_REASON: str(reason)}
        if kind_value:
            attrs[sc.REPLAN_KIND] = kind_value
        run.workflow.add_event(sc.EVENT_REPLAN, attrs)
        if run.plan is not None and kind_value:
            run.plan.set_attribute(sc.REPLAN_KIND, kind_value)

    def on_plan_complete(self, plan: Any, duration_ms: float) -> None:
        self._guard("on_plan_complete", self._plan_complete, plan, duration_ms)

    def _plan_complete(self, plan: Any, duration_ms: float | None) -> None:
        run = self._run(current_thread_id())
        if run is None or run.plan is None:
            return
        span, run.plan = run.plan, None
        if plan is not None:
            span.set_attribute(sc.PLAN_ACTIONS, list(getattr(plan, "action_names", [])))
            span.set_attribute(sc.PLAN_COST, float(getattr(plan, "total_cost", 0.0)))
            nodes = getattr(getattr(plan, "metadata", None), "nodes_explored", None)
            if nodes is not None:
                span.set_attribute(sc.PLAN_NODES_EXPLORED, int(nodes))
        if duration_ms is not None:
            span.set_attribute(sc.PLAN_DURATION_MS, float(duration_ms))
        span.set_status(self._trace.Status(self._trace.StatusCode.OK))
        span.end()

    def on_plan_failed(self, reason: str, duration_ms: float) -> None:
        self._guard("on_plan_failed", self._plan_failed, reason, duration_ms)

    def _plan_failed(self, reason: str, duration_ms: float | None) -> None:
        thread = current_thread_id()
        run = self._run(thread)
        if run is None:
            return
        if run.plan is not None:
            span, run.plan = run.plan, None
            span.set_attribute(sc.ERROR_TYPE, str(reason))
            if duration_ms is not None:
                span.set_attribute(sc.PLAN_DURATION_MS, float(duration_ms))
            span.set_status(
                self._trace.Status(self._trace.StatusCode.ERROR, str(reason))
            )
            span.end()
        self._end_run(thread, str(reason), str(reason))

    def on_goal_achieved(self, final_state: Any) -> None:
        self._guard(
            "on_goal_achieved",
            self._end_run,
            current_thread_id(),
            "goal_achieved",
            None,
        )

    # -- actions -----------------------------------------------------------

    def on_action_start(self, action: Any, state: Any) -> None:
        self._guard("on_action_start", self._action_start, action)

    def _action_start(self, action: Any) -> None:
        thread = current_thread_id()
        run = self._run(thread)
        if run is None:
            return
        name = str(getattr(action, "name", "") or "")
        previous = run.actions.pop(name, None)
        if previous is not None:
            # The task paused (a wait, a question) and LangGraph re-ran it.
            previous.set_attribute(sc.ACTION_INTERRUPTED, True)
            previous.end()
        if getattr(action, "is_wait", False):
            run.workflow.add_event(sc.EVENT_WAIT, {sc.TOOL_NAME: name})
        if getattr(action, "require_human_approval", False):
            run.workflow.add_event(sc.EVENT_APPROVAL, {sc.TOOL_NAME: name})
        attrs = self._base(sc.OP_EXECUTE_TOOL, thread)
        attrs[sc.TOOL_NAME] = name
        attrs[sc.TOOL_TYPE] = sc.TOOL_TYPE_FUNCTION
        description = (getattr(action, "metadata", None) or {}).get("description")
        if description:
            attrs[sc.TOOL_DESCRIPTION] = str(description)
        role = (getattr(action, "metadata", None) or {}).get("llm_role")
        if role is not None:
            attrs[sc.ACTION_LLM_ROLE] = str(role)
        run.retries[name] = 0
        run.last_error.pop(name, None)  # only this execution's retries count
        run.actions[name] = self._child(run, f"{sc.OP_EXECUTE_TOOL} {name}", attrs)

    def on_action_retry(
        self, action: Any, attempt: int, exception: BaseException, backoff_ms: float
    ) -> None:
        self._guard(
            "on_action_retry", self._retry, action, attempt, exception, backoff_ms
        )

    def _retry(
        self, action: Any, attempt: int, exception: BaseException, backoff_ms: float
    ) -> None:
        run = self._run(current_thread_id())
        name = str(getattr(action, "name", "") or "")
        if run is None or name not in run.actions:
            return
        run.retries[name] = run.retries.get(name, 0) + 1
        run.last_error[name] = type(exception).__name__
        run.actions[name].add_event(
            sc.EVENT_RETRY,
            {
                "attempt": int(attempt),
                sc.ERROR_TYPE: type(exception).__name__,
                "backoff_ms": float(backoff_ms),
            },
        )

    def on_action_complete(self, result: Any) -> None:
        self._guard("on_action_complete", self._action_complete, result)

    def _action_complete(self, result: Any) -> None:
        run = self._run(current_thread_id())
        if run is None:
            return
        for record in _records(result):
            name = str(getattr(record, "action_name", "") or "")
            span = run.actions.pop(name, None)
            if span is None:
                continue
            success = bool(getattr(record, "success", True))
            span.set_attribute(sc.ACTION_SUCCESS, success)
            span.set_attribute(sc.ACTION_RETRIES, run.retries.pop(name, 0))
            duration = getattr(record, "duration_ms", None)
            if duration is not None:
                span.set_attribute(sc.ACTION_DURATION_MS, float(duration))
            for role, totals in (getattr(record, "llm_usage", None) or {}).items():
                span.set_attribute(
                    sc.llm_usage_attribute(role, "calls"), int(totals.get("calls", 0))
                )
                span.set_attribute(
                    sc.llm_usage_attribute(role, "tokens"), int(totals.get("tokens", 0))
                )
                span.set_attribute(
                    sc.llm_usage_attribute(role, "cost_usd"),
                    float(totals.get("cost_usd", 0.0)),
                )
            if success:
                span.set_status(self._trace.Status(self._trace.StatusCode.OK))
            else:
                kind = getattr(record, "failure_kind", None)
                kind_value = str(getattr(kind, "value", kind)) if kind else None
                if kind_value:
                    span.set_attribute(sc.ACTION_FAILURE_KIND, kind_value)
                # ActionResult keeps only the message, so the exception class is
                # known only when an in-executor retry reported it.
                span.set_attribute(
                    sc.ERROR_TYPE,
                    run.last_error.pop(name, None) or kind_value or sc.ERROR_TYPE_OTHER,
                )
                error = str(getattr(record, "error", "") or "action failed")
                span.set_status(self._trace.Status(self._trace.StatusCode.ERROR, error))
            span.end()

    def on_sensor_complete(self, sensor_name: str, updates: Any) -> None:
        self._guard("on_sensor_complete", self._sensor_complete, sensor_name, updates)

    def _sensor_complete(self, sensor_name: str, updates: Any) -> None:
        run = self._run(current_thread_id())
        if run is None:
            return
        target = run.plan if run.plan is not None else run.workflow
        keys = sorted(str(k) for k in updates) if isinstance(updates, Mapping) else []
        target.add_event(sc.EVENT_SENSOR, {"name": str(sensor_name), "keys": keys})

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """End every span still open (runs paused in this process, for example)."""
        with self._lock:
            threads = list(self._runs)
        for thread in threads:
            self._guard("close", self._end_run, thread, "closed", "closed")

    # -- async hooks mirror the sync ones ------------------------------------

    async def aon_plan_start(self, goal: Any, state: Any, strategy_name: str) -> None:
        self.on_plan_start(goal, state, strategy_name)

    async def aon_plan_complete(self, plan: Any, duration_ms: float) -> None:
        self.on_plan_complete(plan, duration_ms)

    async def aon_plan_failed(self, reason: str, duration_ms: float) -> None:
        self.on_plan_failed(reason, duration_ms)

    async def aon_action_start(self, action: Any, state: Any) -> None:
        self.on_action_start(action, state)

    async def aon_action_complete(self, result: Any) -> None:
        self.on_action_complete(result)

    async def aon_action_retry(
        self, action: Any, attempt: int, exception: BaseException, backoff_ms: float
    ) -> None:
        self.on_action_retry(action, attempt, exception, backoff_ms)

    async def aon_strategy_chosen(self, strategy_name: str) -> None:
        self.on_strategy_chosen(strategy_name)

    async def aon_replan(
        self, reason: str, plan: Any, duration_ms: float | None = None, kind: Any = None
    ) -> None:
        self.on_replan(reason, plan, duration_ms=duration_ms, kind=kind)

    async def aon_goal_achieved(self, final_state: Any) -> None:
        self.on_goal_achieved(final_state)

    async def aon_sensor_complete(self, sensor_name: str, updates: Any) -> None:
        self.on_sensor_complete(sensor_name, updates)


def _records(result: Any) -> Iterable[Any]:
    """The action results in an executor update dict, or the result itself."""
    if isinstance(result, Mapping):
        return list(result.get("execution_history") or ())
    if hasattr(result, "action_name"):
        return [result]
    return []


def _json(value: Any) -> str:
    return json.dumps(value, default=repr, sort_keys=True)
