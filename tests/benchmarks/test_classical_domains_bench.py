"""Classical STRIPS domain benchmarks comparing heuristics and POR (#156).

Run with::

    pytest tests/benchmarks/test_classical_domains_bench.py --benchmark-only
"""

from __future__ import annotations

import pytest

from langgoap.planner.astar import plan
from tests.benchmarks.classical_domains import (
    blocks_world,
    gripper,
    independent_chains,
    logistics,
    sussman_anomaly,
)


@pytest.mark.parametrize("n,length", [(4, 4), (6, 4), (7, 5)])
@pytest.mark.parametrize(
    "heuristic,por",
    [
        ("lm_cut", True),
        ("lm_cut", False),
        ("h_ff", False),
        ("h_add", False),
        ("goal_count", True),
    ],
)
def test_bench_independent_chains(
    benchmark: object, n: int, length: int, heuristic: str, por: bool
) -> None:
    actions, goal, start = independent_chains(n, length)
    result = benchmark(
        plan,  # type: ignore[call-arg]
        start,
        goal,
        actions,
        heuristic=heuristic,
        partial_order_reduction=por,
    )
    assert result is not None
    assert result.total_cost == pytest.approx(float(n * length))


@pytest.mark.parametrize(
    "heuristic,por",
    [
        ("goal_count", False),
        ("h_max", False),
        ("lm_cut", False),
        ("lm_cut", True),
        ("h_ff", False),
    ],
)
def test_bench_blocks_world_sussman(
    benchmark: object, heuristic: str, por: bool
) -> None:
    actions, goal, start = sussman_anomaly()
    result = benchmark(
        plan,  # type: ignore[call-arg]
        start,
        goal,
        actions,
        heuristic=heuristic,
        partial_order_reduction=por,
    )
    assert result is not None


@pytest.mark.parametrize(
    "heuristic,por",
    [
        ("goal_count", False),
        ("lm_cut", False),
        ("lm_cut", True),
        ("h_ff", False),
    ],
)
def test_bench_blocks_world_4(benchmark: object, heuristic: str, por: bool) -> None:
    actions, goal, start = blocks_world(
        [["a", "b", "c", "d"]],
        {"on_d": "table", "on_c": "d", "on_b": "c", "on_a": "b"},
    )
    result = benchmark(
        plan,  # type: ignore[call-arg]
        start,
        goal,
        actions,
        heuristic=heuristic,
        partial_order_reduction=por,
    )
    assert result is not None


@pytest.mark.parametrize("n_balls", [2, 3, 4])
@pytest.mark.parametrize(
    "heuristic,por",
    [
        ("goal_count", False),
        ("lm_cut", False),
        ("lm_cut", True),
        ("h_ff", False),
    ],
)
def test_bench_gripper(
    benchmark: object, n_balls: int, heuristic: str, por: bool
) -> None:
    actions, goal, start = gripper(n_balls)
    result = benchmark(
        plan,  # type: ignore[call-arg]
        start,
        goal,
        actions,
        heuristic=heuristic,
        partial_order_reduction=por,
    )
    assert result is not None


@pytest.mark.parametrize("n_packages", [1, 2])
@pytest.mark.parametrize(
    "heuristic,por",
    [
        ("goal_count", False),
        ("lm_cut", False),
        ("lm_cut", True),
        ("h_ff", False),
    ],
)
def test_bench_logistics(
    benchmark: object, n_packages: int, heuristic: str, por: bool
) -> None:
    actions, goal, start = logistics(n_cities=2, n_packages=n_packages)
    result = benchmark(
        plan,  # type: ignore[call-arg]
        start,
        goal,
        actions,
        heuristic=heuristic,
        partial_order_reduction=por,
    )
    assert result is not None
