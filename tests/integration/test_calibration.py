"""Empirical calibration (#161).

Real runs say what actions cost, how long they take, how often they fail
and what they actually do.  ``CalibrationTracer`` records that per action
(optionally per state features); a ``CalibrationSnapshot`` freezes it under
a content-addressed version, diffs against the previous snapshot, and turns
into planner inputs: a cost table applied to the actions, and an
``EmpiricalTransitionModel`` for MCTS.  Snapshots, never live updates, keep
planning reproducible.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from langgoap import ActionSpec, GoalSpec, GoapGraph, MCTSStrategy
from langgoap.calibration import (
    CalibrationSnapshot,
    CalibrationTracer,
    EmpiricalTransitionModel,
    build_snapshot,
)
from langgoap.cli.main import cli
from langgoap.planner.transitions import assert_expected_matches_declared

GOAL = GoalSpec({"shipped": True})


def _actions(calls: Counter[str]) -> list[ActionSpec]:
    """Truck is declared cheap but is slow and flaky; drone is the reverse."""

    def truck(ws: dict[str, Any]) -> dict[str, Any]:
        calls["truck"] += 1
        if calls["truck"] % 3 == 0:  # every third attempt fails
            raise RuntimeError("breakdown")
        return {"shipped": True}

    def drone(ws: dict[str, Any]) -> dict[str, Any]:
        calls["drone"] += 1
        return {"shipped": True}

    return [
        ActionSpec(
            "truck",
            {},
            {"shipped": True},
            execute=truck,
            cost=lambda ws: 2.9 if ws.get("region") == "north" else 2.1,
            cost_keys=("region",),
            max_retries=1,
        ),
        ActionSpec("drone", {}, {"shipped": True}, execute=drone, cost=3.0),
    ]


def _observe(runs: int, *, by: tuple[str, ...] = (), path: Path | None = None) -> Any:
    calls: Counter[str] = Counter()
    actions = _actions(calls)
    tracer = CalibrationTracer(by=by, path=path)
    graph = GoapGraph(actions, tracer=tracer)
    for i in range(runs):
        region = "north" if i % 2 else "south"
        graph.invoke(GOAL, {"shipped": False, "region": region})
    return tracer, actions


def test_a_snapshot_aggregates_attempts_failures_costs_and_latency() -> None:
    tracer, actions = _observe(12)
    snapshot = tracer.snapshot()

    truck = snapshot.stats("truck")
    # Truck is planned every run (declared cheaper); a third of attempts fail.
    assert truck.attempts == 12 + truck.failures
    assert truck.failures >= 4
    assert truck.failure_rate == pytest.approx(truck.failures / truck.attempts)
    assert truck.mean_cost == pytest.approx(2.5)  # half north (2.9), half south (2.1)
    assert truck.mean_duration_ms is not None and truck.mean_duration_ms >= 0
    assert truck.outcomes == [({"shipped": True}, 12)]
    assert "drone" not in snapshot.actions  # never ran, so nothing to say


def test_per_feature_statistics_and_fallback() -> None:
    tracer, _ = _observe(12, by=("region",))
    snapshot = tracer.snapshot()

    assert snapshot.stats("truck", {"region": "north"}).mean_cost == pytest.approx(2.9)
    assert snapshot.stats("truck", {"region": "south"}).mean_cost == pytest.approx(2.1)
    # An unseen feature value falls back to the action-wide statistics.
    assert snapshot.stats("truck", {"region": "west"}).mean_cost == pytest.approx(2.5)


def test_versions_are_content_addressed_and_chained() -> None:
    first = _observe(6)[0].snapshot()
    again = _observe(6)[0].snapshot()
    more = _observe(9)[0].snapshot(previous=first)

    assert first.version == again.version
    assert more.version != first.version
    assert more.parent_version == first.version
    assert len(first.version) == 12


def test_the_diff_against_the_previous_snapshot() -> None:
    first = _observe(3)[0].snapshot()
    second = _observe(12)[0].snapshot(previous=first)

    diff = second.diff(first)
    assert diff.added == [] and diff.removed == []
    assert "truck" in diff.changed
    assert "attempts" in diff.changed["truck"]
    assert "truck" in diff.to_markdown()


def test_snapshots_save_load_and_are_frozen(tmp_path: Path) -> None:
    snapshot = _observe(6, by=("region",))[0].snapshot()
    path = tmp_path / "snap.json"
    snapshot.save(path)
    loaded = CalibrationSnapshot.load(path)

    assert loaded == snapshot
    assert loaded.version == snapshot.version
    with pytest.raises(AttributeError):
        loaded.version = "x"  # type: ignore[misc]
    json.loads(path.read_text())  # plain JSON on disk


def test_an_edited_snapshot_is_refused(tmp_path: Path) -> None:
    snapshot = _observe(6)[0].snapshot()
    data = snapshot.to_dict()
    data["actions"]["truck"]["mean_cost"] = 0.01  # someone "tunes" it by hand
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(data))

    with pytest.raises(ValueError, match="edited"):
        CalibrationSnapshot.load(path)


def test_observations_written_by_the_tracer_rebuild_the_same_snapshot(
    tmp_path: Path,
) -> None:
    path = tmp_path / "obs.jsonl"
    tracer, _ = _observe(6, by=("region",), path=path)

    rebuilt = build_snapshot(
        [json.loads(line) for line in path.read_text().splitlines()], by=("region",)
    )
    assert rebuilt == tracer.snapshot()


def test_applied_costs_change_the_plan() -> None:
    calls: Counter[str] = Counter()
    actions = _actions(calls)
    tracer, _ = _observe(12)
    snapshot = tracer.snapshot()

    calibrated = snapshot.apply_costs(actions, account_for_failures=True)
    truck = next(a for a in calibrated if a.name == "truck")
    # 2.5 observed, inflated by the expected retries: 2.5 / (1 - rate) > 3.
    rate = snapshot.stats("truck").failure_rate
    assert truck.cost == pytest.approx(2.5 / (1 - rate))
    assert next(a for a in calibrated if a.name == "drone").cost == 3.0  # unseen

    result = GoapGraph(calibrated).invoke(GOAL, {"shipped": False, "region": "south"})
    assert result["plan"].action_names == ["drone"]


def test_per_feature_costs_become_a_frozen_cost_function() -> None:
    calls: Counter[str] = Counter()
    tracer, _ = _observe(12, by=("region",))
    calibrated = tracer.snapshot().apply_costs(_actions(calls))
    truck = next(a for a in calibrated if a.name == "truck")

    assert truck.cost_keys == frozenset({"region"})
    assert truck.get_cost({"region": "north"}) == pytest.approx(2.9)
    assert truck.get_cost({"region": "south"}) == pytest.approx(2.1)
    assert truck.get_cost({"region": "west"}) == pytest.approx(2.5)


def test_the_empirical_transition_model_samples_what_was_seen() -> None:
    observations = (
        [{"action": "fetch", "success": True, "cost": 1.0, "outcome": {"data": "full"}}]
        * 7
        + [
            {
                "action": "fetch",
                "success": True,
                "cost": 1.0,
                "outcome": {"data": "partial"},
            }
        ]
        * 2
        + [{"action": "fetch", "success": False, "cost": None, "outcome": None}]
    )
    snapshot = build_snapshot(observations)
    fetch = ActionSpec("fetch", {}, {"data": "full"})
    other = ActionSpec("other", {}, {"x": True})
    model = snapshot.transition_model()

    assert isinstance(model, EmpiricalTransitionModel)
    assert_expected_matches_declared(model, state={}, action=fetch)
    rng = random.Random(0)
    draws = Counter(
        json.dumps(dict(model.sample({}, fetch, rng)), sort_keys=True)
        for _ in range(2000)
    )
    assert draws['{"data": "full"}'] / 2000 == pytest.approx(0.7, abs=0.04)
    assert draws['{"data": "partial"}'] / 2000 == pytest.approx(0.2, abs=0.04)
    assert draws["{}"] / 2000 == pytest.approx(0.1, abs=0.03)  # a failure does nothing
    assert dict(model.sample({}, other, rng)) == {"x": True}  # unseen: declared


def test_mcts_plans_with_the_empirical_model() -> None:
    observations = [
        {"action": "truck", "success": True, "cost": 2.0, "outcome": {"shipped": True}}
    ] + [{"action": "truck", "success": False, "cost": None, "outcome": None}] * 9
    model = build_snapshot(observations).transition_model()
    calls: Counter[str] = Counter()
    strategy = MCTSStrategy(transition_model=model)

    result = GoapGraph(_actions(calls), strategy=strategy).invoke(
        GOAL, {"shipped": False, "region": "south"}
    )
    assert result["status"] == "goal_achieved"


def test_the_cli_builds_and_diffs_a_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = tmp_path / "obs1.jsonl"
    second = tmp_path / "obs2.jsonl"
    _observe(3, path=first)
    _observe(12, path=second)
    runner = CliRunner()

    out1 = tmp_path / "snap1.json"
    r1 = runner.invoke(cli, ["calibrate", str(first), "-o", str(out1)])
    assert r1.exit_code == 0, r1.output
    out2 = tmp_path / "snap2.json"
    r2 = runner.invoke(
        cli, ["calibrate", str(second), "-o", str(out2), "--previous", str(out1)]
    )
    assert r2.exit_code == 0, r2.output
    assert "truck" in r2.output
    snap2 = CalibrationSnapshot.load(out2)
    assert snap2.parent_version == CalibrationSnapshot.load(out1).version
