"""Checkpoint storage of a run, by length and ``history_state`` (#74, #142).

A chain of N one-step actions runs with a 10 kB document in the world state
under ``InMemorySaver``; the benchmark reports the bytes the saver holds at
the end (checkpoints, blobs and pending writes).  With ``execution_history``
on ``DeltaChannel`` a checkpoint stores only the entries its step appended,
so storage grows linearly with N instead of quadratically.

Measured (Python 3.13, LangGraph 1.2.24), total MB:

=====  ==================  ==================
steps  ``full`` before/now  ``delta`` before/now
=====  ==================  ==================
10     1.59 / 0.49          0.29 / 0.29
20     5.17 / 0.94          0.55 / 0.54
40     18.42 / 1.86         1.11 / 1.05
=====  ==================  ==================
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph

DOC = "x" * 10_000


def _bytes(obj: Any) -> int:
    if isinstance(obj, (bytes, bytearray)):
        return len(obj)
    if isinstance(obj, dict):
        return sum(_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_bytes(v) for v in obj)
    return 0


def _stored(saver: InMemorySaver) -> int:
    return sum(
        _bytes(dict(part)) for part in (saver.storage, saver.writes, saver.blobs)
    )


def _chain(n: int) -> list[ActionSpec]:
    return [
        ActionSpec(
            f"s{i}",
            {f"k{i}": True} if i else {},
            {f"k{i + 1}": True},
            execute=(lambda i: lambda ws: {f"k{i + 1}": True})(i),
        )
        for i in range(n)
    ]


def _run(n: int, history_state: str) -> int:
    saver = InMemorySaver()
    graph = GoapGraph(_chain(n), history_state=history_state, max_actions=n + 5)  # type: ignore[arg-type]
    compiled = graph.compile(checkpointer=saver)
    compiled.invoke(
        graph.initial_state(GoalSpec({f"k{n}": True}), {"doc": DOC}),
        {"configurable": {"thread_id": "t"}, "recursion_limit": 10 * n + 50},
    )
    return _stored(saver)


@pytest.mark.parametrize("history_state", ["full", "delta"])
@pytest.mark.parametrize("steps", [10, 20, 40])
def test_bench_checkpoint_storage(
    benchmark: Any, steps: int, history_state: str
) -> None:
    stored = benchmark.pedantic(
        _run, args=(steps, history_state), rounds=3, iterations=1
    )
    benchmark.extra_info["stored_mb"] = round(stored / 1e6, 3)


def test_storage_grows_linearly_with_the_run() -> None:
    # Quadratic growth would make 40 steps ~16x the storage of 10 steps.
    for history_state in ("full", "delta"):
        ratio = _run(40, history_state) / _run(10, history_state)
        assert ratio < 5.0, (history_state, ratio)
