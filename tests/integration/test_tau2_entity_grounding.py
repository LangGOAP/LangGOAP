"""Ground hand-fact catalogs on the checked-in τ² conversation fixtures (#323)."""

from __future__ import annotations

import asyncio
import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from langgoap import GoalSpec, GoapGraph
from langgoap.distill import (
    backfill,
    distill_actions,
    ground_catalog,
    observed_records,
    replay_fidelity,
    traces_from_genai,
)

_DATA = (
    Path(__file__).resolve().parents[2] / "examples/tutorials/tutorial_examples/data"
)
_MCP_MESSAGE = "mcp__environment__message"


def _task_traces(domain: str, kind: str, entity_key: str) -> list[Any]:
    with gzip.open(_DATA / f"exgentic_tau2_{domain}.json.gz", "rt") as stream:
        rows = json.load(stream)["traces"]
    raw = traces_from_genai([span for row in rows for span in row["spans"]])
    return [
        backfill(
            observed_records(
                [trace],
                records={kind: entity_key},
                user_tools=(_MCP_MESSAGE,),
            )
        )
        for trace in raw
    ]


@pytest.mark.parametrize(
    ("domain", "kind", "entity_key", "family", "expected_traces"),
    [
        ("retail", "order", "order_id", "order_status", 7),
        ("airline", "reservation", "reservation_id", "reservation_status", 5),
    ],
)
def test_grounded_hand_fact_replay_matches_flat_catalog(
    domain: str,
    kind: str,
    entity_key: str,
    family: str,
    expected_traces: int,
) -> None:
    traces = _task_traces(domain, kind, entity_key)
    assert len(traces) == expected_traces

    # Keep this as the hand-fact status family. Other record fields include
    # request-specific item IDs and payment details, which are data values,
    # not reusable status predicates in the catalog.
    flat_candidates = distill_actions(traces, facts=[family])
    flat = replay_fidelity(flat_candidates, traces)
    lifted_candidates = distill_actions(
        traces, facts=[family], families={family: entity_key}
    )
    lifted = replay_fidelity(lifted_candidates, traces, families={family: entity_key})

    assert (flat.valid, flat.reproduced) == (expected_traces, expected_traces)
    assert (lifted.valid, lifted.reproduced) == (flat.valid, flat.reproduced)


@pytest.mark.parametrize(
    ("domain", "kind", "entity_key", "family"),
    [
        ("retail", "order", "order_id", "order_status"),
        ("airline", "reservation", "reservation_id", "reservation_status"),
    ],
)
def test_grounded_fixture_catalog_has_sync_async_parity(
    domain: str, kind: str, entity_key: str, family: str
) -> None:
    traces = _task_traces(domain, kind, entity_key)
    families = {family: entity_key}
    candidates = distill_actions(traces, facts=[family], families=families)
    entities = {
        str(step.args[entity_key])
        for trace in traces
        for step in trace.steps
        if entity_key in step.args
    }
    actions = ground_catalog(candidates, families, {entity_key: sorted(entities)})

    def changed_status(trace: Any) -> dict[str, Any]:
        return {
            key: value
            for key, value in trace.final.items()
            if key.startswith(f"{family}[") and trace.initial.get(key) != value
        }

    trace = next(trace for trace in traces if changed_status(trace))
    start = {
        key: value
        for key, value in trace.initial.items()
        if key.startswith(f"{family}[")
    }
    goal = GoalSpec(changed_status(trace))
    compiled = GoapGraph(actions, goal=goal).compile(checkpointer=False)
    sync = compiled.invoke({"world_state": start})
    async_result = asyncio.run(compiled.ainvoke({"world_state": start}))

    assert sync["status"] == async_result["status"] == "goal_achieved"
    assert sync["world_state"] == async_result["world_state"]
    assert [a["name"] for a in sync["plan"]["actions"]] == [
        a["name"] for a in async_result["plan"]["actions"]
    ]
