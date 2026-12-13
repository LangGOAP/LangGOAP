"""Ground and plan hand-fact catalogs on the τ² retail/airline fixtures (#323).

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
    backfill,
    distill_actions,
    observed_records,
    replay_fidelity,
    traces_from_genai,
)

_DATA = (
    Path(__file__).resolve().parents[2] / "examples/tutorials/tutorial_examples/data"
)
_MCP_MESSAGE = "mcp__environment__message"


def _fixture(domain: str, kind: str, entity_key: str, family: str) -> tuple[Any, ...]:
    with gzip.open(_DATA / f"exgentic_tau2_{domain}.json.gz", "rt") as stream:
        rows = json.load(stream)["traces"]
    raw = traces_from_genai([span for row in rows for span in row["spans"]])
    traces = [
        backfill(
            observed_records(
                [trace],
                records={kind: entity_key},
                user_tools=(_MCP_MESSAGE,),
            )
        )
        for trace in raw
    ]
    candidates = distill_actions(traces, facts=[family])
    lifted_candidates = distill_actions(
        traces, facts=[family], families={family: entity_key}
    )
    entities = set()
    for trace in traces:
        for step in trace.steps:
            if entity_key in step.args:
                entities.add(str(step.args[entity_key]))
        for state in (trace.initial, trace.final):
            entities.update(
                key[len(f"{family}[") : -1]
                for key in state
                if key.startswith(f"{family}[") and key.endswith("]")
            )
    return traces, candidates, lifted_candidates, len(entities)


@pytest.mark.parametrize(
    ("domain", "kind", "entity_key", "family", "expected_traces", "expected_entities"),
    [
        ("retail", "order", "order_id", "order_status", 7, 14),
        ("airline", "reservation", "reservation_id", "reservation_status", 5, 14),
    ],
)
def test_bench_tau2_grounding_and_full_fixture_replay(
    benchmark: Any,
    domain: str,
    kind: str,
    entity_key: str,
    family: str,
    expected_traces: int,
    expected_entities: int,
) -> None:
    traces, flat_candidates, candidates, entity_count = _fixture(
        domain, kind, entity_key, family
    )
    assert len(traces) == expected_traces
    assert entity_count == expected_entities

    flat = replay_fidelity(flat_candidates, traces)
    lifted = replay_fidelity(candidates, traces, families={family: entity_key})
    assert (flat.valid, flat.reproduced) == (expected_traces, expected_traces)
    assert (lifted.valid, lifted.reproduced) == (flat.valid, flat.reproduced)

    benchmark.extra_info["fixture_entity_count"] = entity_count
    benchmark.extra_info["replayed_trace_count"] = expected_traces
    benchmark.extra_info["reproduced_trace_count"] = lifted.reproduced
    result = benchmark(
        replay_fidelity, candidates, traces, families={family: entity_key}
    )
    assert result.reproduced == expected_traces
