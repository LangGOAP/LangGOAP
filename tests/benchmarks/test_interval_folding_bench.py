"""When interval folding pays (#157, phase 6).

``plan(..., fold_intervals=True)`` keys A*'s duplicate detection by the
interval each assigned number falls in between the constants the
conditions mention, so ``x = 21`` and ``x = 37`` are one state under
``x >= 20``.  It pays when actions assign many distinct numbers that no
condition tells apart (the setpoints below); it costs a little per node
when they do not (the flags).

Run with::

    pytest tests/benchmarks/test_interval_folding_bench.py --benchmark-only
"""

from __future__ import annotations

from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec
from langgoap.planner.astar import plan
from langgoap.predicates import Ge


def setpoints(
    n_keys: int, n_values: int
) -> tuple[list[ActionSpec], GoalSpec, dict[str, Any]]:
    """``n_keys`` dials, each set by ``n_values`` actions to a distinct number.

    ``finish`` needs every dial at ``>= 20``; the settings span ``0..39``,
    so half of them already qualify.  Unfolded, every combination of
    settings reachable within the optimal cost is a separate state.
    """
    actions = [
        ActionSpec(
            f"set_d{k}_{i}",
            {},
            {f"d{k}": i * 40 // n_values},
            cost=1.0,
        )
        for k in range(n_keys)
        for i in range(n_values)
    ]
    actions.append(
        ActionSpec("finish", {f"d{k}": Ge(20) for k in range(n_keys)}, {"done": True})
    )
    start = {f"d{k}": 0 for k in range(n_keys)}
    return actions, GoalSpec({"done": True}), start


def flags(n_keys: int) -> tuple[list[ActionSpec], GoalSpec, dict[str, Any]]:
    """Two values per key: nothing to fold, so folding is pure overhead."""
    actions = [ActionSpec(f"set_d{k}", {}, {f"d{k}": 25}) for k in range(n_keys)]
    actions.append(
        ActionSpec("finish", {f"d{k}": Ge(20) for k in range(n_keys)}, {"done": True})
    )
    start = {f"d{k}": 0 for k in range(n_keys)}
    return actions, GoalSpec({"done": True}), start


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("n_keys,n_values", [(2, 8), (3, 8), (3, 16)])
def test_bench_setpoints(
    benchmark: object, n_keys: int, n_values: int, fold: bool
) -> None:
    actions, goal, start = setpoints(n_keys, n_values)
    result = benchmark(
        plan, start, goal, actions, fold_intervals=fold  # type: ignore[call-arg]
    )
    assert result is not None
    assert len(result.actions) == n_keys + 1


@pytest.mark.parametrize("fold", [False, True])
@pytest.mark.parametrize("n_keys", [4, 8])
def test_bench_flags(benchmark: object, n_keys: int, fold: bool) -> None:
    actions, goal, start = flags(n_keys)
    result = benchmark(
        plan, start, goal, actions, fold_intervals=fold  # type: ignore[call-arg]
    )
    assert result is not None
    assert len(result.actions) == n_keys + 1
