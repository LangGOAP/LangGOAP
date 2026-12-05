"""Search heuristics on chain and classical STRIPS domains (#156).

``count`` is the default; ``hmax`` / ``lmcut`` are admissible, ``ff`` is
not.  The domain builders are shared with
``tests/integration/test_planner_heuristics.py``, which checks the plans.
"""

from __future__ import annotations

import pytest

from langgoap import plan
from tests.integration.test_planner_heuristics import blocks_world, chains, gripper

BLOCKS = ("a", "b", "c", "d")
BLOCKS_START = {"a": "b", "b": "c", "c": "d", "d": "table"}
BLOCKS_GOAL = {"d": "c", "c": "b", "b": "a"}


@pytest.mark.parametrize("heuristic", ["count", "hmax", "lmcut", "ff"])
@pytest.mark.parametrize("n,length", [(4, 4), (6, 4)])
def test_bench_chains(benchmark: object, heuristic: str, n: int, length: int) -> None:
    actions, goal = chains(n, length)
    result = benchmark(plan, {}, goal, actions, heuristic=heuristic)  # type: ignore[operator]
    assert result is not None and len(result.actions) == n * length


@pytest.mark.parametrize("heuristic", ["lmcut", "ff"])
def test_bench_chains_7x5(benchmark: object, heuristic: str) -> None:
    # The default takes seconds here (279,936 expansions); not benchmarked.
    actions, goal = chains(7, 5)
    result = benchmark(plan, {}, goal, actions, heuristic=heuristic)  # type: ignore[operator]
    assert result is not None and len(result.actions) == 35


@pytest.mark.parametrize("heuristic", ["count", "lmcut", "ff"])
def test_bench_gripper(benchmark: object, heuristic: str) -> None:
    actions, start, goal = gripper(4)
    result = benchmark(plan, start, goal, actions, heuristic=heuristic)  # type: ignore[operator]
    assert result is not None


@pytest.mark.parametrize("heuristic", ["count", "lmcut", "ff"])
def test_bench_blocks_world(benchmark: object, heuristic: str) -> None:
    actions, start, goal = blocks_world(BLOCKS, BLOCKS_START, BLOCKS_GOAL)
    result = benchmark(plan, start, goal, actions, heuristic=heuristic)  # type: ignore[operator]
    assert result is not None
