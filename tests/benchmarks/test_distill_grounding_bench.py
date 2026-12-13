"""Ground lifted catalogs at τ² fixture entity counts (#323).

Run with::

    uv run pytest tests/benchmarks/test_distill_grounding_bench.py --benchmark-only
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from langgoap.distill import (
    ActionCandidate,
    ground_catalog,
    tool_steps,
    traces_from_genai,
)
from langgoap.goals import GoalSpec
from langgoap.planner.astar import plan

_DATA = (
    Path(__file__).resolve().parents[2] / "examples/tutorials/tutorial_examples/data"
)


def _entity_ids(domain: str, argument: str) -> list[str]:
    with gzip.open(
        _DATA / f"exgentic_tau2_{domain}.json.gz", "rt", encoding="utf-8"
    ) as stream:
        dataset = json.load(stream)
    spans = [span for row in dataset["traces"] for span in row["spans"]]
    traces = traces_from_genai(spans)
    return sorted(
        {
            str(step.args[argument])
            for trace in traces
            for step in tool_steps(trace)
            if argument in step.args
        }
    )


@pytest.mark.parametrize(
    ("domain", "argument", "family"),
    [
        ("retail", "order_id", "order_status"),
        ("airline", "reservation_id", "reservation_status"),
    ],
)
def test_bench_ground_and_plan_at_tau2_fixture_entity_counts(
    benchmark: Any, domain: str, argument: str, family: str
) -> None:
    entities = _entity_ids(domain, argument)
    assert entities, f"no {argument} entities found in the {domain} τ² fixture"
    candidate = ActionCandidate(
        "complete_entity_task",
        {f"{family}[{argument}]": "pending"},
        {f"{family}[{argument}]": "complete"},
    )
    start = {f"{family}[{entity}]": "pending" for entity in entities}
    goal = GoalSpec({f"{family}[{entities[-1]}]": "complete"})

    def run() -> object:
        actions = ground_catalog([candidate], {family: argument}, {argument: entities})
        return plan(start, goal, actions)

    result = benchmark(run)
    assert result is not None
    assert len(result.actions) == 1
