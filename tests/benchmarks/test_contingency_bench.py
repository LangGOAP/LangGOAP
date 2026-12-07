"""Replan latency with and without stored contingencies (#255).

The replan after step ``k`` of the nominal plan fails (and is blacklisted),
from the state the plan expected before that step:

* ``test_bench_replan_search``: what the planner pays today, an A* search;
* ``test_bench_replan_contingency``: :class:`ContingencyStrategy` with the
  contingency stored, one plan simulation;
* ``test_bench_first_plan_with_precompute``: what the store costs, the
  first plan plus one search per step.

Run with::

    pytest tests/benchmarks/test_contingency_bench.py --benchmark-only
"""

from __future__ import annotations

from typing import Any

import pytest

from langgoap.planner.contingency import ContingencyStrategy
from langgoap.planner.strategy import AStarStrategy
from tests.benchmarks.classical_domains import road_grid

SIZES = [6, 10, 14]


def _replan_case(n: int) -> tuple[Any, ...]:
    actions, goal, start = road_grid(n)
    nominal = AStarStrategy().plan(start, goal, actions)
    assert nominal is not None
    k = len(nominal.actions) // 2
    return actions, goal, start, nominal.expected_states[k - 1], nominal.actions[k].name


@pytest.mark.parametrize("n", SIZES)
def test_bench_replan_search(benchmark: Any, n: int) -> None:
    actions, goal, _, state, failed = _replan_case(n)
    strategy = AStarStrategy()

    result = benchmark(
        strategy.plan, state, goal, actions, blacklisted_actions=[failed]
    )

    assert result is not None


@pytest.mark.parametrize("n", SIZES)
def test_bench_replan_contingency(benchmark: Any, n: int) -> None:
    actions, goal, start, state, failed = _replan_case(n)
    strategy = ContingencyStrategy()
    strategy.plan(start, goal, actions)  # the nominal plan stores the contingencies
    expected = AStarStrategy().plan(state, goal, actions, blacklisted_actions=[failed])

    result = benchmark(
        strategy.plan, state, goal, actions, blacklisted_actions=[failed]
    )

    assert result is not None and expected is not None
    assert result.action_names == expected.action_names
    assert strategy.misses == 1  # every benchmarked call was a lookup


@pytest.mark.parametrize("n", SIZES)
def test_bench_first_plan_with_precompute(benchmark: Any, n: int) -> None:
    actions, goal, start, _, _ = _replan_case(n)
    strategy = ContingencyStrategy()

    def first_plan() -> Any:
        strategy.clear()
        return strategy.plan(start, goal, actions)

    assert benchmark(first_plan) is not None
