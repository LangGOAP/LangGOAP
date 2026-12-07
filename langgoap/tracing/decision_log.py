"""A tracer that writes one structured record per planning decision (#167).

Every planning round ends in a decision: a first plan, a replacement plan
(a re-plan, with its reason and kind), or no plan.  :class:`DecisionLogTracer`
records each as a JSON-native dict::

    {"seq": 3, "timestamp": "2026-12-04T10:15:02.120000+00:00",
     "thread_id": "order-7", "event": "replan", "reason": "action_failed:fetch",
     "kind": "failure", "strategy": "astar",
     "previous_actions": ["fetch", "report"], "actions": ["retry_fetch", "report"],
     "cost": 2.0, "duration_ms": 0.41, "llm_calls_by_role": {}}

and sends it to a JSONL file, a LangGraph ``BaseStore`` namespace
(``namespace + (thread_id,)``, keyed by ``seq``), and an in-memory list of
the most recent records.  The thread comes from the run's config
(:func:`~langgoap.tracing.current_thread_id`), so one tracer can serve many
threads.

``llm_calls_by_role`` holds the model calls the planning round made, by
role, as :class:`~langgoap.callbacks.CostAccumulator` counted them: a
sensor or a condition resolver that asks a model shows up here.  LangGOAP's
search makes none itself, so an empty dict is the expected value, and a
``decision`` entry means something asked a model what to do.
"""

from __future__ import annotations

import json
import logging
import threading
from collections import deque
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langgoap._worker import run_in_worker
from langgoap.callbacks import current_llm_usage
from langgoap.tracing._context import current_thread_id
from langgoap.tracing.null import NullTracer

logger = logging.getLogger("langgoap.tracing.decision_log")

__all__ = ["DecisionLogTracer"]

_NO_THREAD = "-"


def _round_usage() -> dict[str, dict[str, Any]]:
    """The model calls the planning round made so far (the planner's scope)."""
    usage = current_llm_usage()
    return {} if usage is None else usage.as_dict()


class DecisionLogTracer(NullTracer):
    """Record every plan, re-plan and failed planning round.

    Args:
        path: A JSONL file to append records to.
        store: A LangGraph ``BaseStore`` to put records in.
        namespace: The store namespace prefix; the thread id is appended
            (``"-"`` when the run has none).
        keep: How many recent records :attr:`records` holds.

    Writing never raises into the run: a failed write is logged.
    """

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        store: Any = None,
        namespace: Sequence[str] = ("langgoap", "decisions"),
        keep: int = 1000,
    ) -> None:
        self._path = Path(path) if path is not None else None
        self._store = store
        self._namespace = tuple(namespace)
        self._recent: deque[dict[str, Any]] = deque(maxlen=keep)
        self._lock = threading.Lock()
        self._seq = 0
        # thread -> what the open planning round knows so far
        self._open: dict[str | None, dict[str, Any]] = {}
        # thread -> the actions of the last plan decided for it
        self._last: dict[str | None, list[str]] = {}

    @property
    def records(self) -> list[dict[str, Any]]:
        """The most recent records, oldest first."""
        with self._lock:
            return list(self._recent)

    # -- building records ----------------------------------------------------

    def _start(self, strategy_name: str) -> None:
        with self._lock:
            self._open[current_thread_id()] = {"strategy": strategy_name}

    def _strategy(self, strategy_name: str) -> None:
        with self._lock:
            round_ = self._open.get(current_thread_id())
            if round_ is not None:
                round_["strategy"] = strategy_name

    def _decide(
        self,
        event: str,
        plan: Any,
        duration_ms: float | None,
        reason: str | None = None,
        kind: Any = None,
    ) -> dict[str, Any] | None:
        thread = current_thread_id()
        with self._lock:
            round_ = self._open.pop(thread, None)
            if round_ is None:
                # The observer reports a terminal failure through
                # on_plan_failed too; only planning rounds are decisions.
                if event == "no_plan":
                    self._last.pop(thread, None)
                    return None
                round_ = {}
            actions = list(plan.action_names) if plan is not None else None
            previous = self._last.get(thread)
            if actions is not None:
                self._last[thread] = actions
            self._seq += 1
            record = {
                "seq": self._seq,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "thread_id": thread,
                "event": event,
                "reason": reason,
                "kind": None if kind is None else str(getattr(kind, "value", kind)),
                "strategy": round_.get("strategy"),
                "previous_actions": previous,
                "actions": actions,
                "cost": None if plan is None else float(plan.total_cost),
                "duration_ms": None if duration_ms is None else float(duration_ms),
                "llm_calls_by_role": _round_usage(),
            }
            self._recent.append(record)
        return record

    def _run_over(self) -> None:
        with self._lock:
            thread = current_thread_id()
            self._last.pop(thread, None)
            self._open.pop(thread, None)

    # -- sinks ---------------------------------------------------------------

    def _append(self, line: str) -> None:
        assert self._path is not None
        with self._lock, self._path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _key(self, record: dict[str, Any]) -> tuple[tuple[str, ...], str]:
        thread = record["thread_id"]
        return (
            (*self._namespace, _NO_THREAD if thread is None else str(thread)),
            f"{record['seq']:010d}",
        )

    def _write(self, record: dict[str, Any] | None) -> None:
        if record is None:
            return
        try:
            if self._path is not None:
                self._append(json.dumps(record, default=repr))
            if self._store is not None:
                namespace, key = self._key(record)
                self._store.put(namespace, key, record)
        except Exception:
            logger.warning("DecisionLogTracer could not write a record", exc_info=True)

    async def _awrite(self, record: dict[str, Any] | None) -> None:
        if record is None:
            return
        try:
            if self._path is not None:
                await run_in_worker(self._append, json.dumps(record, default=repr))
            if self._store is not None:
                namespace, key = self._key(record)
                await self._store.aput(namespace, key, record)
        except Exception:
            logger.warning("DecisionLogTracer could not write a record", exc_info=True)

    def _safe_decide(self, *args: Any, **kwargs: Any) -> dict[str, Any] | None:
        try:
            return self._decide(*args, **kwargs)
        except Exception:
            logger.warning("DecisionLogTracer could not build a record", exc_info=True)
            return None

    # -- sync hooks ----------------------------------------------------------

    def on_plan_start(self, goal: Any, state: Any, strategy_name: str) -> None:
        self._start(strategy_name)

    def on_strategy_chosen(self, strategy_name: str) -> None:
        self._strategy(strategy_name)

    def on_plan_complete(self, plan: Any, duration_ms: float) -> None:
        self._write(self._safe_decide("plan", plan, duration_ms))

    def on_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        self._write(self._safe_decide("replan", new_plan, duration_ms, reason, kind))

    def on_plan_failed(self, reason: str, duration_ms: float) -> None:
        self._write(self._safe_decide("no_plan", None, duration_ms, reason))

    def on_goal_achieved(self, final_state: Any) -> None:
        self._run_over()

    # -- async hooks ---------------------------------------------------------

    async def aon_plan_start(self, goal: Any, state: Any, strategy_name: str) -> None:
        self._start(strategy_name)

    async def aon_strategy_chosen(self, strategy_name: str) -> None:
        self._strategy(strategy_name)

    async def aon_plan_complete(self, plan: Any, duration_ms: float) -> None:
        await self._awrite(self._safe_decide("plan", plan, duration_ms))

    async def aon_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        await self._awrite(
            self._safe_decide("replan", new_plan, duration_ms, reason, kind)
        )

    async def aon_plan_failed(self, reason: str, duration_ms: float) -> None:
        await self._awrite(self._safe_decide("no_plan", None, duration_ms, reason))

    async def aon_goal_achieved(self, final_state: Any) -> None:
        self._run_over()
