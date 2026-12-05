"""Execution history persistence on top of LangGraph ``BaseStore``.

Ships the long-deferred ``DESIGN.md`` §14.4.  ``StoreExecutionHistory``
records one :class:`ExecutionRecord` per planner-executor loop
completion and answers two queries:

* ``query_by_goal(goal_hash, limit)`` — most recent executions for a
  given goal
* ``query_failures(action_name)`` — recent executions in which
  ``action_name`` failed (whether the run ended failed or recovered via
  replanning)

Both queries and their async counterparts use **only** ``store.get()``
/ ``store.aget()``.  ``BaseStore.search()`` is *deliberately not
called* because ``AsyncPostgresStore`` and ``RedisStore`` interpret
``search`` as a vector-similarity query that requires an embedder —
forcing every history user to configure one would be unacceptable.

The implementation instead maintains two reverse indexes:

* goal index at ``("langgoap", "goal_index", goal_hash)`` → bounded
  newest-first list of execution UUIDs
* failure index at ``("langgoap", "failure_index", action_name)`` →
  same structure, populated for each distinct action that failed during
  the run (``ActionResult.success is False``)

Both indexes are bounded (``index_limit``, default 100) so their read
cost stays constant and their write cost is a single ``get`` + single
``put``.  Older IDs drop off the index but the underlying records are
left in the primary namespace, reachable via direct UUID lookup.

Trade-offs accepted in this design:

* **Read amplification** — two ``get()`` calls per returned record.
  Execution history is diagnostic, not a hot path.
* **Write amplification** — one primary write plus one or two index
  writes per record.
* **Race conditions** — concurrent writers to the same ``goal_hash``
  can lose an ID if they read-modify-write the index simultaneously.
  ``GoapObserver`` records exactly once at the end of the loop so the
  race window is small; a transactional index is future work.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Mapping

from langgraph.store.base import BaseStore

from langgoap.goals import GoalSpec
from langgoap.predicates import (
    canonical_condition,
    decode_conditions,
    encode_conditions,
)

_EXECUTIONS_NS = ("langgoap", "executions")
_GOAL_INDEX_NS = ("langgoap", "goal_index")
_FAILURE_INDEX_NS = ("langgoap", "failure_index")


def compute_goal_hash(goal: GoalSpec) -> str:
    """Return a stable short hash of a goal's conditions.

    The hash is deterministic across runs (unlike Python's built-in
    ``hash``) and short enough to read in logs.  It is the same key
    used by :class:`StoreExecutionHistory` to file records under its
    goal reverse-index, so callers can look up the history of a goal
    by passing the result to :meth:`StoreExecutionHistory.query_by_goal`.

    Example::

        history = StoreExecutionHistory(store)
        records = history.query_by_goal(compute_goal_hash(goal))
    """
    items = sorted((str(k), canonical_condition(v)) for k, v in goal.conditions.items())
    canonical = json.dumps(items, default=str, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


@dataclass(frozen=True, slots=True)
class ExecutionRecord:
    """One planner → executor → observer loop outcome.

    Attributes:
        goal_hash: Stable identifier for the goal (user-chosen or
            derived from ``GoalSpec``).
        goal_conditions: The goal's target condition dict, stored for
            later diagnostics.
        plan_actions: Names of the steps that executed successfully, in
            order, across every plan of the run.
        expected_cost: The plan's ``total_cost`` at planning time.
        actual_cost: Realised cost after execution: the sum of ``get_cost``
            over the successful steps in ``plan_actions`` (issue #51).
            Failed attempts are listed in ``metadata["failed_attempts"]``.
        outcome: One of ``"success"``, ``"failed"``,
            ``"partial"``.  Open string so new tracer implementations
            can introduce extra states without churning the schema.
        replan_count: Number of replans that happened during
            execution.
        timestamp: UTC timestamp at record creation.
        metadata: Optional free-form dict for tracer-specific extras
            (token counts, provider, model name, etc.).  Never
            required by the indexing code.
        failed_actions: Names of the steps that failed (``ActionResult.success``
            is ``False``), in execution order, across every plan of the run
            (issue #130).  Used by :class:`StoreExecutionHistory` to populate
            the failure reverse-index.
    """

    goal_hash: str
    goal_conditions: Mapping[str, Any]
    plan_actions: tuple[str, ...]
    expected_cost: float
    actual_cost: float
    outcome: str
    replan_count: int
    timestamp: datetime
    metadata: Mapping[str, Any] = field(default_factory=dict)
    failed_actions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a plain ``dict`` suitable for ``BaseStore.put``."""
        return {
            "goal_hash": self.goal_hash,
            "goal_conditions": encode_conditions(self.goal_conditions),
            "plan_actions": list(self.plan_actions),
            "expected_cost": self.expected_cost,
            "actual_cost": self.actual_cost,
            "outcome": self.outcome,
            "replan_count": self.replan_count,
            "timestamp": self.timestamp.isoformat(),
            "metadata": dict(self.metadata),
            "failed_actions": list(self.failed_actions),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionRecord:
        """Deserialise from the format produced by :meth:`to_dict`."""
        metadata = dict(data.get("metadata", {}))
        if "failed_actions" in data:
            failed_actions = tuple(data["failed_actions"])
        else:
            failed_actions = _failed_actions_from_metadata(metadata)
        return cls(
            goal_hash=data["goal_hash"],
            goal_conditions=decode_conditions(data.get("goal_conditions", {})),
            plan_actions=tuple(data.get("plan_actions", ())),
            expected_cost=float(data["expected_cost"]),
            actual_cost=float(data["actual_cost"]),
            outcome=data["outcome"],
            replan_count=int(data.get("replan_count", 0)),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            metadata=metadata,
            failed_actions=failed_actions,
        )


def _failed_actions_from_metadata(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    """Extract failed action names from ``metadata['failed_attempts']``, if present."""
    raw = metadata.get("failed_attempts")
    if not isinstance(raw, (list, tuple)):
        return ()
    names: list[str] = []
    for entry in raw:
        if isinstance(entry, Mapping):
            action = entry.get("action")
            if isinstance(action, str) and action:
                names.append(action)
    return tuple(names)


def _failed_actions_for_index(record: ExecutionRecord) -> tuple[str, ...]:
    """Return distinct failed action names to index for ``record`` (#130).

    Prefers the first-class :attr:`ExecutionRecord.failed_actions` field and
    falls back to ``metadata['failed_attempts']`` for records constructed
    directly without ``failed_actions``.  Never indexes ``plan_actions``
    (which hold successful steps).
    """
    names = record.failed_actions or _failed_actions_from_metadata(record.metadata)
    return tuple(dict.fromkeys(names))


def _item_value(item: Any) -> Any:
    """Unwrap ``BaseStore.get`` / ``aget`` return values.

    LangGraph's store protocol wraps values in a ``SearchItem`` /
    ``Item`` object with a ``.value`` attribute.  Some alternate
    implementations (and older versions) return the raw value
    directly.  Normalise both shapes.
    """
    if item is None:
        return None
    return getattr(item, "value", item)


class StoreExecutionHistory:
    """Execution history backed by a LangGraph :class:`BaseStore`.

    Args:
        store: Any ``BaseStore`` implementation.  ``get``/``put`` are
            the only methods invoked (plus ``aget``/``aput`` on the
            async path).  ``search()`` is **never** called — see
            module docstring for the rationale.
        index_limit: Maximum number of execution IDs kept in a single
            reverse-index entry.  Defaults to 100 which is enough
            for most diagnostic use cases without incurring
            large per-write overhead.

    Example::

        store = InMemoryStore()
        history = StoreExecutionHistory(store)
        history.record(ExecutionRecord(...))
        recent = history.query_by_goal("goal_abc", limit=5)
    """

    def __init__(self, store: BaseStore, *, index_limit: int = 100) -> None:
        self._store = store
        self._index_limit = index_limit

    @property
    def store(self) -> BaseStore:
        """The backing ``BaseStore``, for components that share it (e.g. reflections)."""
        return self._store

    @staticmethod
    def goal_hash_for(goal: GoalSpec) -> str:
        """Return the goal-index key this history would file ``goal`` under.

        Thin wrapper around :func:`compute_goal_hash` exposed as an
        instance-accessible helper so callers can write
        ``history.query_by_goal(history.goal_hash_for(goal))`` without
        importing the module-level function explicitly.
        """
        return compute_goal_hash(goal)

    # ------------------------------------------------------------------
    # Sync API
    # ------------------------------------------------------------------
    def record(self, record: ExecutionRecord) -> None:
        """Persist ``record`` and update the reverse indexes."""
        execution_id = uuid.uuid4().hex
        self._store.put(_EXECUTIONS_NS, execution_id, record.to_dict())
        self._push_id(_GOAL_INDEX_NS, record.goal_hash, execution_id)
        for action_name in _failed_actions_for_index(record):
            self._push_id(_FAILURE_INDEX_NS, action_name, execution_id)

    def query_by_goal(self, goal_hash: str, limit: int = 10) -> list[ExecutionRecord]:
        """Return up to ``limit`` most-recent records for ``goal_hash``."""
        ids = self._read_ids(_GOAL_INDEX_NS, goal_hash)
        return self._fetch_records(ids, limit)

    def query_failures(
        self, action_name: str, limit: int = 10
    ) -> list[ExecutionRecord]:
        """Return up to ``limit`` most-recent runs in which ``action_name`` failed."""
        ids = self._read_ids(_FAILURE_INDEX_NS, action_name)
        return self._fetch_records(
            ids,
            limit,
            predicate=lambda rec: action_name in _failed_actions_for_index(rec),
        )

    # ------------------------------------------------------------------
    # Async API (NL2: full parity with the sync methods)
    # ------------------------------------------------------------------
    async def arecord(self, record: ExecutionRecord) -> None:
        """Async variant of :meth:`record`."""
        execution_id = uuid.uuid4().hex
        await self._store.aput(_EXECUTIONS_NS, execution_id, record.to_dict())
        await self._apush_id(_GOAL_INDEX_NS, record.goal_hash, execution_id)
        for action_name in _failed_actions_for_index(record):
            await self._apush_id(_FAILURE_INDEX_NS, action_name, execution_id)

    async def aquery_by_goal(
        self, goal_hash: str, limit: int = 10
    ) -> list[ExecutionRecord]:
        """Async variant of :meth:`query_by_goal`."""
        ids = await self._aread_ids(_GOAL_INDEX_NS, goal_hash)
        return await self._afetch_records(ids, limit)

    async def aquery_failures(
        self, action_name: str, limit: int = 10
    ) -> list[ExecutionRecord]:
        """Async variant of :meth:`query_failures`."""
        ids = await self._aread_ids(_FAILURE_INDEX_NS, action_name)
        return await self._afetch_records(
            ids,
            limit,
            predicate=lambda rec: action_name in _failed_actions_for_index(rec),
        )

    # ------------------------------------------------------------------
    # Internal index helpers
    # ------------------------------------------------------------------
    def _read_ids(self, namespace: tuple[str, ...], key: str) -> list[str]:
        item = self._store.get(namespace, key)
        value = _item_value(item)
        if not value:
            return []
        return list(value.get("execution_ids", []))

    async def _aread_ids(self, namespace: tuple[str, ...], key: str) -> list[str]:
        item = await self._store.aget(namespace, key)
        value = _item_value(item)
        if not value:
            return []
        return list(value.get("execution_ids", []))

    def _bounded_id_list(self, ids: list[str], execution_id: str) -> list[str]:
        """Prepend ``execution_id`` and truncate to the index-limit window.

        Shared between sync and async push paths so the bounding logic
        (most-recent-first ordering, ``index_limit`` cap) cannot diverge
        across the two surfaces.
        """
        ids.insert(0, execution_id)
        if len(ids) > self._index_limit:
            ids = ids[: self._index_limit]
        return ids

    def _push_id(self, namespace: tuple[str, ...], key: str, execution_id: str) -> None:
        ids = self._bounded_id_list(self._read_ids(namespace, key), execution_id)
        self._store.put(namespace, key, {"execution_ids": ids})

    async def _apush_id(
        self, namespace: tuple[str, ...], key: str, execution_id: str
    ) -> None:
        ids = self._bounded_id_list(await self._aread_ids(namespace, key), execution_id)
        await self._store.aput(namespace, key, {"execution_ids": ids})

    def _fetch_records(
        self,
        ids: list[str],
        limit: int,
        *,
        predicate: Callable[[ExecutionRecord], bool] | None = None,
    ) -> list[ExecutionRecord]:
        results: list[ExecutionRecord] = []
        for execution_id in ids:
            if len(results) >= limit:
                break
            item = self._store.get(_EXECUTIONS_NS, execution_id)
            value = _item_value(item)
            if value is None:
                continue
            record = ExecutionRecord.from_dict(value)
            if predicate is not None and not predicate(record):
                continue
            results.append(record)
        return results

    async def _afetch_records(
        self,
        ids: list[str],
        limit: int,
        *,
        predicate: Callable[[ExecutionRecord], bool] | None = None,
    ) -> list[ExecutionRecord]:
        results: list[ExecutionRecord] = []
        for execution_id in ids:
            if len(results) >= limit:
                break
            item = await self._store.aget(_EXECUTIONS_NS, execution_id)
            value = _item_value(item)
            if value is None:
                continue
            record = ExecutionRecord.from_dict(value)
            if predicate is not None and not predicate(record):
                continue
            results.append(record)
        return results


__all__ = ["ExecutionRecord", "StoreExecutionHistory", "compute_goal_hash"]
