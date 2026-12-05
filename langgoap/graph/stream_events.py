"""Structured progress events on LangGraph's custom stream (issue #144).

The GOAP loop writes one dict per step of its progress through
``get_stream_writer()``, so a live UI reads them with
``compiled.stream(..., stream_mode="custom")`` (or ``astream``) instead of
scraping tracer logs::

    for chunk in compiled.stream(state, config, stream_mode="custom"):
        if isinstance(chunk, dict) and chunk.get("event") == "step_started":
            show_spinner(chunk["action"])

Every event carries ``event`` and ``thread_id``; the rest depends on it:

=================  ==========================================================
``plan_created``   ``actions``, ``cost``: a planning round's first plan
``replan``         ``actions``, ``cost``, ``kind`` (a ``ReplanKind`` value),
                   ``reason``
``step_started``   ``action``
``step_finished``  ``action``, ``success``, ``error`` (``None`` on success)
``wait``           ``action``, ``payload``: a wait paused the run
``goal_achieved``  (nothing else)
``failed``         ``status`` (``no_plan``, ``failed``, ...), ``reason``
=================  ==========================================================

Outside a streaming run the writer is a no-op, so the events cost nothing
when no one listens.  Actions can write their own chunks through
``runtime.stream_writer`` (take a ``runtime`` parameter).
"""

from __future__ import annotations

import logging
from typing import Any, TypedDict

from langgraph.config import get_stream_writer

from langgoap.tracing._context import current_thread_id
from langgoap.tracing.multi import MultiTracer
from langgoap.tracing.null import NullTracer

logger = logging.getLogger(__name__)

__all__ = ["STREAM_EVENTS", "GoapStreamEvent"]

#: The ``event`` values the loop writes.
STREAM_EVENTS: tuple[str, ...] = (
    "plan_created",
    "replan",
    "step_started",
    "step_finished",
    "wait",
    "goal_achieved",
    "failed",
)


class GoapStreamEvent(TypedDict, total=False):
    """The shape of a progress event (see the module docstring)."""

    event: str
    thread_id: str | None
    actions: list[str]
    cost: float
    kind: str | None
    reason: str | None
    action: str
    success: bool
    error: str | None
    payload: dict[str, Any]
    status: str


def emit_stream_event(event: str, **data: Any) -> None:
    """Write a progress event to the run's custom stream, if there is a run."""
    try:
        writer = get_stream_writer()
    except (RuntimeError, KeyError, AttributeError):
        return  # not inside a graph run (a node called directly)
    try:
        writer({"event": event, "thread_id": current_thread_id(), **data})
    except Exception:  # a broken stream consumer must not break the run
        logger.debug("could not write the %r stream event", event, exc_info=True)


def _plan_fields(plan: Any) -> dict[str, Any]:
    return {
        "actions": list(plan.action_names),
        "cost": float(plan.total_cost),
    }


class _StreamEventTracer(NullTracer):
    """Turns the planner and executor hooks into stream events."""

    def on_plan_complete(self, plan: Any, duration_ms: float) -> None:
        emit_stream_event("plan_created", **_plan_fields(plan))

    def on_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        kind_value = None if kind is None else str(getattr(kind, "value", kind))
        emit_stream_event(
            "replan", **_plan_fields(new_plan), kind=kind_value, reason=reason
        )

    def on_action_start(self, action: Any, state: Any) -> None:
        emit_stream_event("step_started", action=action.name)

    def on_action_complete(self, result: Any) -> None:
        records = result.get("execution_history") if isinstance(result, dict) else None
        for record in records or ():
            emit_stream_event(
                "step_finished",
                action=record.action_name,
                success=bool(record.success),
                error=record.error,
            )

    def on_goal_achieved(self, final_state: Any) -> None:
        emit_stream_event("goal_achieved")

    async def aon_plan_complete(self, plan: Any, duration_ms: float) -> None:
        self.on_plan_complete(plan, duration_ms)

    async def aon_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        self.on_replan(reason, new_plan, duration_ms, kind)

    async def aon_action_start(self, action: Any, state: Any) -> None:
        self.on_action_start(action, state)

    async def aon_action_complete(self, result: Any) -> None:
        self.on_action_complete(result)

    async def aon_goal_achieved(self, final_state: Any) -> None:
        self.on_goal_achieved(final_state)


def with_stream_events(tracer: Any) -> Any:
    """*tracer* (or none) plus the stream events, for the graph's nodes."""
    events = _StreamEventTracer()
    return events if tracer is None else MultiTracer([tracer, events])
