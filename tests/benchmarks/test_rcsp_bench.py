"""Benchmarks for resource-constrained search (#152).

The pipeline with a hard ``max`` limit, decided two ways:

* ``rcsp``: the resource-constrained label search (the default);
* ``enumeration``: the fallback it replaces (A* plan, CSP validation and
  up to ``max_alternatives`` enumerated alternatives), forced with
  ``max_labels=1``.

Two domains: #126's vendor catalog (one step, the plan that fits is far
from the cheapest) and a chain of stages each with a cheap, resource-heavy
option and a dearer, lean one (labels multiply with depth).  The
enumeration path is *not* equivalent: on these domains it reports
``NO_FEASIBLE_CANDIDATE`` where the search finds the plan, so the numbers
compare cost, not answers.
"""

from __future__ import annotations

from typing import Any

import pytest

from langgoap.actions import ActionSpec
from langgoap.goals import ConstraintSpec, GoalSpec
from langgoap.planner.pipeline import plan as pipeline_plan


def _vendors(n: int) -> tuple[list[ActionSpec], GoalSpec, dict[str, Any]]:
    actions = [
        ActionSpec(
            f"vendor{i}", {}, {"done": True}, cost=1 + i, resources={"usd": n - i}
        )
        for i in range(n)
    ]
    goal = GoalSpec({"done": True}, constraints=(ConstraintSpec("usd", max=5),))
    return actions, goal, {"done": False}


def _stages(n: int) -> tuple[list[ActionSpec], GoalSpec, dict[str, Any]]:
    actions: list[ActionSpec] = []
    for i in range(n):
        pre = {f"s{i - 1}": True} if i else {}
        actions.append(
            ActionSpec(
                f"fast{i}",
                pre,
                {f"s{i}": True},
                cost=1,
                resources={"hours": 1, "usd": 3},
            )
        )
        actions.append(
            ActionSpec(
                f"lean{i}",
                pre,
                {f"s{i}": True},
                cost=2,
                resources={"hours": 2, "usd": 1},
            )
        )
    goal = GoalSpec(
        {f"s{n - 1}": True},
        constraints=(
            ConstraintSpec("usd", max=float(2 * n)),
            ConstraintSpec("hours", max=float(2 * n)),
        ),
    )
    return actions, goal, {}


DOMAINS = {
    "vendors200": lambda: _vendors(200),
    "stages12": lambda: _stages(12),
}


@pytest.mark.parametrize("domain", sorted(DOMAINS))
@pytest.mark.parametrize("mode", ["rcsp", "enumeration"])
def test_pipeline_with_hard_limits(benchmark: Any, domain: str, mode: str) -> None:
    actions, goal, start = DOMAINS[domain]()
    kwargs: dict[str, Any] = {"max_labels": 1} if mode == "enumeration" else {}

    result = benchmark(pipeline_plan, start, goal, actions, **kwargs)

    assert result is not None and result.metadata.csp is not None
    if mode == "rcsp":
        assert result.metadata.csp.proven
