"""Empirical calibration (#161).

Real runs say what actions cost, how long they take, how often they fail
and what they actually do.  ``CalibrationTracer`` records that per action
(optionally per state features), with the cost an explicit measured metric
(wall-clock time, the growth of a world-state key, or a callable), never
the declared cost; a ``CalibrationSnapshot`` freezes it under a
content-addressed version, diffs against the previous snapshot, and turns
into planner inputs: a cost table applied to the actions, and an
``EmpiricalTransitionModel`` for MCTS.  Snapshots, never live updates, keep
planning reproducible.
"""

from __future__ import annotations

import asyncio
import json
import random
import threading
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

import langgoap
from langgoap import (
    ActionResult,
    ActionSpec,
    FunctionalGuard,
    GoalSpec,
    GoapGraph,
    GuardResult,
    GuardSeverity,
    MCTSStrategy,
)
from langgoap.calibration import (
    DURATION_MS,
    CalibrationSnapshot,
    CalibrationTracer,
    EmpiricalTransitionModel,
    build_snapshot,
)
from langgoap.cli.main import cli
from langgoap.planner.transitions import assert_expected_matches_declared

GOAL = GoalSpec({"shipped": True})

#: What a truck attempt really spends, against its declared 2.9 / 2.1.
SPEND = {"north": 4.0, "south": 3.0}


def _actions(calls: Counter[str], *, delay: float = 0.0) -> list[ActionSpec]:
    """Truck is declared cheap but really spends more and is flaky."""

    def truck(ws: dict[str, Any]) -> dict[str, Any]:
        calls["truck"] += 1
        time.sleep(delay)
        # A failed attempt spends too: the money is gone before it breaks.
        ws["total_cost_usd"] = ws.get("total_cost_usd", 0.0) + SPEND[ws["region"]]
        if calls["truck"] % 3 == 0:  # every third attempt fails
            raise RuntimeError("breakdown")
        return {"shipped": True, "total_cost_usd": ws["total_cost_usd"]}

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


def _observe(
    runs: int,
    *,
    by: tuple[str, ...] = (),
    path: Path | None = None,
    cost: Any = "total_cost_usd",
    actions: list[ActionSpec] | None = None,
    delay: float = 0.0,
) -> Any:
    calls: Counter[str] = Counter()
    actions = actions if actions is not None else _actions(calls, delay=delay)
    tracer = CalibrationTracer(by=by, path=path, cost=cost)
    graph = GoapGraph(actions, tracer=tracer)
    for i in range(runs):
        region = "north" if i % 2 else "south"
        graph.invoke(GOAL, {"shipped": False, "region": region})
    return tracer, actions


def test_calibration_names_are_public() -> None:
    """Public from ``langgoap.calibration``, not the top level (#159's core)."""
    import langgoap.calibration as calibration

    for name in (
        "ActionStats",
        "CalibrationDiff",
        "CalibrationSnapshot",
        "CalibrationTracer",
        "CostMetric",
        "DURATION_MS",
        "EmpiricalTransitionModel",
        "build_snapshot",
    ):
        assert name in calibration.__all__
        assert name not in langgoap.__all__


def test_a_snapshot_aggregates_attempts_failures_costs_and_latency() -> None:
    tracer, _ = _observe(12)
    snapshot = tracer.snapshot()

    truck = snapshot.stats("truck")
    # Truck is planned every run (declared cheaper); a third of attempts fail.
    assert truck.attempts == 12 + truck.failures
    assert truck.failures >= 4
    assert truck.failure_rate == pytest.approx(truck.failures / truck.attempts)
    # The measured spend per attempt, failures included: 3.0 to 4.0, not the
    # declared 2.1 to 2.9.
    costs = [o["cost"] for o in tracer.observations]
    assert set(costs) == {3.0, 4.0}
    assert truck.mean_cost == pytest.approx(sum(costs) / len(costs))
    assert 3.0 < truck.mean_cost < 4.0
    assert snapshot.cost_metric == "total_cost_usd"
    assert truck.mean_duration_ms is not None and truck.mean_duration_ms >= 0
    assert truck.outcomes == [({"shipped": True}, 12)]
    assert "drone" not in snapshot.actions  # never ran, so nothing to say


def test_the_duration_metric_records_measured_wall_clock_time() -> None:
    tracer, _ = _observe(4, cost=DURATION_MS, delay=0.01)
    truck = tracer.snapshot().stats("truck")

    assert tracer.snapshot().cost_metric == "duration_ms"
    assert truck.mean_cost == pytest.approx(truck.mean_duration_ms)
    # The 10 ms sleep, not the declared 2.x. ``time.sleep`` can return a little
    # early on Windows, so the bound is 80% of the sleep.
    assert truck.mean_cost >= 8.0


def test_a_callable_metric_and_its_name() -> None:
    def spend(record: ActionResult, before: Any) -> float:
        return 10.0 if record.success else 1.0

    named = CalibrationTracer(cost=spend, cost_name="dollars")
    assert named.cost_name == "dollars"
    tracer, _ = _observe(6, cost=spend)
    snapshot = tracer.snapshot()

    assert snapshot.cost_metric == spend.__qualname__
    truck = snapshot.stats("truck")
    expected = (10.0 * (truck.attempts - truck.failures) + truck.failures) / (
        truck.attempts
    )
    assert truck.mean_cost == pytest.approx(expected)


def test_a_world_state_key_the_attempt_leaves_unset_records_no_cost() -> None:
    tracer, _ = _observe(3, cost="total_tokens")
    assert all(o["cost"] is None for o in tracer.observations)
    assert tracer.snapshot().stats("truck").mean_cost is None


def test_no_cost_metric_records_no_cost_and_apply_costs_refuses() -> None:
    calls: Counter[str] = Counter()
    tracer, actions = _observe(6, cost=None)
    snapshot = tracer.snapshot()

    assert snapshot.cost_metric is None
    assert all(o["cost"] is None for o in tracer.observations)
    assert snapshot.stats("truck").mean_cost is None
    with pytest.raises(ValueError, match="no cost metric"):
        snapshot.apply_costs(_actions(calls))
    # Costs in hand-written observations without a metric are ignored too.
    bare = build_snapshot([{"action": "a", "success": True, "cost": 1.0}])
    assert bare.cost_metric is None and bare.stats("a").mean_cost is None


def test_per_feature_statistics_and_fallback() -> None:
    tracer, _ = _observe(12, by=("region",))
    snapshot = tracer.snapshot()

    assert snapshot.stats("truck", {"region": "north"}).mean_cost == pytest.approx(4.0)
    assert snapshot.stats("truck", {"region": "south"}).mean_cost == pytest.approx(3.0)
    # An unseen feature value falls back to the action-wide statistics.
    assert snapshot.stats("truck", {"region": "west"}) == snapshot.stats("truck")


def test_versions_are_content_addressed_and_chained() -> None:
    first = _observe(6)[0].snapshot()
    again = _observe(6)[0].snapshot()
    more = _observe(9)[0].snapshot(previous=first)

    assert first.version == again.version
    assert more.version != first.version
    assert more.parent_version == first.version
    assert len(first.version) == 12


def test_the_cost_metric_is_part_of_the_version() -> None:
    observations = [{"action": "a", "success": True, "cost": 1.0}]
    usd = build_snapshot(observations, cost_metric="total_cost_usd")
    tokens = build_snapshot(observations, cost_metric="total_tokens")

    assert usd.version != tokens.version
    assert tokens.diff(usd).settings == {
        "cost_metric": ("total_cost_usd", "total_tokens")
    }
    assert "cost_metric" in tokens.diff(usd).to_markdown()
    assert "`total_tokens`" in tokens.to_markdown()


def test_observations_with_conflicting_cost_metrics_are_refused() -> None:
    mixed = [
        {"action": "a", "success": True, "cost": 1.0, "cost_metric": "duration_ms"},
        {"action": "a", "success": True, "cost": 2.0, "cost_metric": "total_tokens"},
    ]
    with pytest.raises(ValueError, match="different metrics"):
        build_snapshot(mixed)
    with pytest.raises(ValueError, match="not 'total_tokens'"):
        build_snapshot(mixed[:1], cost_metric="total_tokens")


def test_the_diff_against_the_previous_snapshot() -> None:
    first = _observe(3)[0].snapshot()
    second = _observe(12)[0].snapshot(previous=first)

    diff = second.diff(first)
    assert diff.added == [] and diff.removed == []
    assert "truck" in diff.changed
    assert "attempts" in diff.changed["truck"]
    assert "truck" in diff.to_markdown()


def test_the_diff_reports_context_only_changes() -> None:
    def obs(region: str, success: bool) -> dict[str, Any]:
        return {
            "action": "truck",
            "success": success,
            "cost": 1.0,
            "context": {"region": region},
        }

    before = build_snapshot(
        [obs("north", True), obs("south", False)], by=("region",), cost_metric="usd"
    )
    # Action-wide nothing moves (2 attempts, 1 failure, mean 1.0); per region
    # the failure moved from south to north, and east was seen for the first time.
    after = build_snapshot(
        [obs("north", False), obs("south", True)], by=("region",), cost_metric="usd"
    )
    assert after.version != before.version
    diff = after.diff(before)
    assert diff.changed == {}
    assert set(diff.contexts_changed) == {
        "truck [region='north']",
        "truck [region='south']",
    }
    assert diff.contexts_changed["truck [region='north']"]["failures"] == (0, 1)
    assert "No change" not in diff.to_markdown()
    assert "truck [region='north']" in diff.to_markdown()

    wider = build_snapshot(
        [obs("north", False), obs("south", True), obs("east", True)],
        by=("region",),
        cost_metric="usd",
    )
    assert wider.diff(after).contexts_added == ["truck [region='east']"]
    assert after.diff(wider).contexts_removed == ["truck [region='east']"]
    assert after.diff(after).is_empty
    assert "No change" in after.diff(after).to_markdown()


def test_snapshots_save_load_and_are_frozen(tmp_path: Path) -> None:
    snapshot = _observe(6, by=("region",))[0].snapshot()
    path = tmp_path / "snap.json"
    snapshot.save(path)
    loaded = CalibrationSnapshot.load(path)

    assert loaded == snapshot
    assert loaded.version == snapshot.version
    assert loaded.cost_metric == "total_cost_usd"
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

    relabelled = snapshot.to_dict()
    relabelled["cost_metric"] = "duration_ms"  # same numbers, another unit
    with pytest.raises(ValueError, match="edited"):
        CalibrationSnapshot.from_dict(relabelled)


def test_contexts_with_mixed_value_types_build_save_and_load(tmp_path: Path) -> None:
    # One run has no region: its context value is None, next to strings.
    observations = [
        {"action": "truck", "success": True, "cost": 1.0, "context": {"region": "eu"}},
        {"action": "truck", "success": True, "cost": 2.0, "context": {}},
        {"action": "truck", "success": False, "cost": 3.0, "context": {"region": 7}},
    ]
    snapshot = build_snapshot(observations, by=("region",), cost_metric="usd")
    assert snapshot.stats("truck", {}).mean_cost == 2.0
    assert CalibrationSnapshot.from_dict(snapshot.to_dict()) == snapshot

    calls: Counter[str] = Counter()
    tracer = CalibrationTracer(by=("region",), cost="total_cost_usd")
    graph = GoapGraph(_actions(calls), tracer=tracer)
    graph.invoke(GOAL, {"shipped": False, "region": "north"})
    graph.invoke(GOAL, {"shipped": False, "region": "south", "lane": 1})
    tracer.by = ("lane",)  # the first run had no lane
    graph.invoke(GOAL, {"shipped": False, "region": "south", "lane": 1})
    traced = tracer.snapshot()
    assert set(traced.contexts) == {("truck", (None,)), ("truck", (1,))}

    path = tmp_path / "obs.jsonl"
    path.write_text("\n".join(json.dumps(o) for o in observations))
    result = CliRunner().invoke(
        cli,
        [
            "calibrate",
            str(path),
            "-o",
            str(tmp_path / "s.json"),
            "--by",
            "region",
            "--cost-metric",
            "usd",
        ],
    )
    assert result.exit_code == 0, result.output
    assert CalibrationSnapshot.load(tmp_path / "s.json") == snapshot


def test_observations_written_by_the_tracer_rebuild_the_same_snapshot(
    tmp_path: Path,
) -> None:
    path = tmp_path / "obs.jsonl"
    tracer, _ = _observe(6, by=("region",), path=path)

    rebuilt = build_snapshot(
        [json.loads(line) for line in path.read_text().splitlines()], by=("region",)
    )
    assert rebuilt == tracer.snapshot()
    assert rebuilt.cost_metric == "total_cost_usd"  # read from the observations


def test_applied_costs_change_the_plan() -> None:
    calls: Counter[str] = Counter()
    actions = _actions(calls)
    tracer, _ = _observe(12)
    snapshot = tracer.snapshot()

    calibrated = snapshot.apply_costs(actions)
    truck = next(a for a in calibrated if a.name == "truck")
    mean = snapshot.stats("truck").mean_cost
    assert truck.cost == pytest.approx(mean)
    assert truck.cost > 3.0  # measured: dearer than the drone's 3.0
    assert next(a for a in calibrated if a.name == "drone").cost == 3.0  # unseen

    result = GoapGraph(calibrated).invoke(GOAL, {"shipped": False, "region": "south"})
    assert result["plan"].action_names == ["drone"]


def test_accounting_for_failures_gives_the_expected_cost_per_success() -> None:
    calls: Counter[str] = Counter()
    snapshot = _observe(12)[0].snapshot()
    stats = snapshot.stats("truck")

    calibrated = snapshot.apply_costs(_actions(calls), account_for_failures=True)
    truck = next(a for a in calibrated if a.name == "truck")
    # Mean spend per attempt (failures included) times attempts per success.
    assert truck.cost == pytest.approx(
        stats.mean_cost * stats.attempts / (stats.attempts - stats.failures)
    )


def test_an_action_that_always_failed_is_inflated_not_skipped() -> None:
    observations = [
        {"action": "flaky", "success": False, "cost": 2.0, "cost_metric": "usd"}
    ] * 5
    snapshot = build_snapshot(observations)
    flaky = ActionSpec("flaky", {}, {"done": True}, cost=1.0)

    (plain,) = snapshot.apply_costs([flaky])
    (inflated,) = snapshot.apply_costs([flaky], account_for_failures=True)
    assert plain.cost == pytest.approx(2.0)
    assert inflated.cost == pytest.approx(2.0 / (1 - 0.99))


def test_recalibrating_a_calibrated_run_does_not_compound() -> None:
    """Each cycle measures the actions again; it never feeds a cost back."""
    first = _observe(12)[0].snapshot()
    calls: Counter[str] = Counter()
    # Make the truck the only option so it keeps running under its new cost.
    truck_only = [
        a
        for a in first.apply_costs(_actions(calls), account_for_failures=True)
        if a.name == "truck"
    ]
    second = _observe(12, actions=truck_only)[0].snapshot(previous=first)

    assert second.stats("truck").mean_cost == pytest.approx(
        first.stats("truck").mean_cost
    )
    (again,) = second.apply_costs(truck_only, account_for_failures=True)
    (once,) = first.apply_costs(truck_only, account_for_failures=True)
    assert again.cost == pytest.approx(once.cost)


def test_per_feature_costs_become_a_frozen_cost_function() -> None:
    calls: Counter[str] = Counter()
    tracer, _ = _observe(12, by=("region",))
    snapshot = tracer.snapshot()
    calibrated = snapshot.apply_costs(_actions(calls))
    truck = next(a for a in calibrated if a.name == "truck")

    assert truck.cost_keys == frozenset({"region"})
    assert truck.get_cost({"region": "north"}) == pytest.approx(4.0)
    assert truck.get_cost({"region": "south"}) == pytest.approx(3.0)
    assert truck.get_cost({"region": "west"}) == pytest.approx(
        snapshot.stats("truck").mean_cost
    )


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


def test_tuple_effect_values_are_sampled_back_as_tuples(tmp_path: Path) -> None:
    def route(ws: dict[str, Any]) -> dict[str, Any]:
        return {"route": ("a", ("b", "c"))}

    spec = ActionSpec("route", {}, {"route": ("a", ("b", "c"))}, execute=route)
    path = tmp_path / "obs.jsonl"
    tracer = CalibrationTracer(path=path)
    GoapGraph([spec], tracer=tracer).invoke(GoalSpec({"route": ("a", ("b", "c"))}), {})

    loaded = build_snapshot([json.loads(line) for line in path.read_text().split()])
    for snapshot in (tracer.snapshot(), loaded):
        sampled = snapshot.transition_model().sample({}, spec, random.Random(0))
        assert sampled == {"route": ("a", ("b", "c"))}
        hash(sampled["route"])  # usable as a planning-state value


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


def test_a_guard_denial_is_not_an_attempt() -> None:
    """A blocked action never ran: it must not count as a failed attempt."""
    calls: Counter[str] = Counter()
    deny_truck = FunctionalGuard(
        "no_trucks",
        lambda action, ws: GuardResult(
            passed=action.name != "truck",
            message="trucks are grounded",
            severity=GuardSeverity.BLOCK,
        ),
    )
    tracer = CalibrationTracer(cost="total_cost_usd")
    graph = GoapGraph(_actions(calls), tracer=tracer, guards=[deny_truck])
    final = graph.invoke(GOAL, {"shipped": False, "region": "north"})

    assert final["status"] == "goal_achieved"
    assert calls["truck"] == 0
    assert [o["action"] for o in tracer.observations] == ["drone"]
    assert "truck" not in tracer.snapshot().actions


def test_the_tracer_keeps_the_latest_observations_in_a_bounded_deque() -> None:
    tracer, _ = _observe(6, cost=None)
    assert isinstance(tracer.observations, deque)
    small = CalibrationTracer(max_observations=3)
    for i in range(5):
        record = ActionResult(f"a{i}", success=True)
        small.on_action_complete({"execution_history": [record]})
    assert [o["action"] for o in small.observations] == ["a2", "a3", "a4"]


def test_concurrent_attempts_of_one_action_are_kept_apart() -> None:
    """Two runs without a thread_id run the same action at the same time.

    Each observation is read from its own record (state and measured
    duration), so overlapping attempts cannot borrow each other's clock.
    """
    tracer = CalibrationTracer(by=("region",), cost=DURATION_MS)
    both_started = threading.Barrier(2)

    def fetch(ws: dict[str, Any]) -> dict[str, Any]:
        both_started.wait()
        time.sleep(0.05 if ws["region"] == "south" else 0.0)
        return {"done": True}

    graph = GoapGraph(
        [ActionSpec("fetch", {}, {"done": True}, execute=fetch)], tracer=tracer
    )

    def attempt(region: str) -> None:
        graph.invoke(GoalSpec({"done": True}), {"done": False, "region": region})

    with ThreadPoolExecutor(2) as pool:
        list(pool.map(attempt, ["north", "south"]))

    by_region = {o["context"]["region"]: o for o in tracer.observations}
    assert set(by_region) == {"north", "south"}
    assert all(o["duration_ms"] is not None for o in by_region.values())
    assert by_region["south"]["duration_ms"] > by_region["north"]["duration_ms"]


def test_a_tracer_shared_by_concurrent_runs_records_every_attempt(
    tmp_path: Path,
) -> None:
    path = tmp_path / "obs.jsonl"
    tracer = CalibrationTracer(by=("region",), path=path, cost="total_cost_usd")

    def spend(ws: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.001)
        return {"shipped": True, "total_cost_usd": ws.get("total_cost_usd", 0) + 1}

    graph = GoapGraph(
        [ActionSpec("ship", {}, {"shipped": True}, execute=spend)], tracer=tracer
    )

    def run(i: int) -> None:
        graph.invoke(
            GOAL,
            {"shipped": False, "region": f"r{i % 4}"},
            config={"configurable": {"thread_id": f"t{i}"}},
        )

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(run, range(64)))

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(lines) == len(tracer.observations) == 64
    assert {o["thread_id"] for o in lines} == {f"t{i}" for i in range(64)}
    assert all(o["cost"] == 1.0 and o["duration_ms"] is not None for o in lines)
    assert tracer.snapshot().stats("ship").attempts == 64


async def test_async_parallel_waves_time_each_member() -> None:
    spent_ms: list[float] = []

    async def slow(ws: dict[str, Any]) -> dict[str, Any]:
        # Wait until 30 ms have really passed: on Windows one asyncio.sleep
        # can wake up a whole timer tick early (CI once measured 0.5 ms for
        # a 30 ms sleep), and the test is about the executor's clock.
        started = time.perf_counter()
        while time.perf_counter() - started < 0.03:
            await asyncio.sleep(0.005)
        spent_ms.append((time.perf_counter() - started) * 1000.0)
        return {"a": True}

    async def fast(ws: dict[str, Any]) -> dict[str, Any]:
        return {"b": True}

    tracer = CalibrationTracer(cost=DURATION_MS)
    graph = GoapGraph(
        [
            ActionSpec("slow", {}, {"a": True}, aexecute=slow),
            ActionSpec("fast", {}, {"b": True}, aexecute=fast),
        ],
        tracer=tracer,
        executor="parallel",
    )
    result = await graph.ainvoke(GoalSpec({"a": True, "b": True}), {})

    assert result["status"] == "goal_achieved"
    costs = {o["action"]: o["cost"] for o in tracer.observations}
    # The executor's measurement encloses the action's own.
    assert costs["slow"] >= spent_ms[0] >= 30.0
    assert costs["fast"] < costs["slow"]


def test_the_cli_builds_and_diffs_a_snapshot(tmp_path: Path) -> None:
    first = tmp_path / "obs1.jsonl"
    second = tmp_path / "obs2.jsonl"
    _observe(3, path=first)
    _observe(12, path=second)
    runner = CliRunner()

    out1 = tmp_path / "snap1.json"
    r1 = runner.invoke(cli, ["calibrate", str(first), "-o", str(out1)])
    assert r1.exit_code == 0, r1.output
    assert "Cost metric: `total_cost_usd`" in r1.output
    out2 = tmp_path / "snap2.json"
    r2 = runner.invoke(
        cli, ["calibrate", str(second), "-o", str(out2), "--previous", str(out1)]
    )
    assert r2.exit_code == 0, r2.output
    assert "truck" in r2.output
    snap2 = CalibrationSnapshot.load(out2)
    assert snap2.parent_version == CalibrationSnapshot.load(out1).version
    assert snap2.cost_metric == "total_cost_usd"


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("[1, 2]\n", "expected a JSON object"),
        ('{"success": true}\n', "missing field"),
        ('{"action": "a", "success": true, "cost": "x", "cost_metric": "m"}\n', "x"),
        ('{"action": "a", "success": true, "context": 3}\n', ""),
    ],
)
def test_the_cli_reports_bad_observations_without_a_traceback(
    tmp_path: Path, content: str, message: str
) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text(content)
    result = CliRunner().invoke(
        cli, ["calibrate", str(path), "-o", str(tmp_path / "s.json"), "--by", "k"]
    )
    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit), result.exception
    assert "Traceback" not in result.output
    assert message in result.output


# -- a window per (action, stream) ------------------------------------------


def _at(minute: int) -> str:
    return f"2026-12-08T10:{minute:02d}:00+00:00"


def _obs(
    minute: int,
    *,
    success: bool = True,
    cost: float = 1.0,
    duration: float = 100.0,
    action: str = "fetch",
    outcome: int = 1,
    peak: bool = False,
) -> dict[str, Any]:
    return {
        "action": action,
        "success": success,
        "cost": cost,
        "cost_metric": "usd",
        "duration_ms": duration,
        "context": {"peak": peak},
        "outcome": {"rows": outcome} if success else None,
        "recorded_at": _at(minute),
    }


#: Ten minutes of one action: the first five fail one in two, cost 1 and
#: take 100 ms, return 1 row; the last five always succeed, cost 3, take
#: 300 ms and return 2 rows.
SHIFTING = [_obs(m, success=m % 2 == 1) for m in range(5)] + [
    _obs(m, cost=3.0, duration=300.0, outcome=2) for m in range(5, 10)
]


def test_a_cost_window_cuts_only_the_cost() -> None:
    stats = build_snapshot(SHIFTING, since={("fetch", "cost"): _at(5)}).stats("fetch")
    assert stats.mean_cost == pytest.approx(3.0)
    assert (stats.attempts, stats.failures) == (10, 3)
    assert stats.mean_duration_ms == pytest.approx(200.0)
    assert dict((o["rows"], n) for o, n in stats.outcomes) == {1: 2, 2: 5}


def test_a_failure_window_cuts_reliability_and_outcomes() -> None:
    stats = build_snapshot(SHIFTING, since={("fetch", "failure"): _at(5)}).stats(
        "fetch"
    )
    assert (stats.attempts, stats.failures) == (5, 0)
    assert stats.outcomes == [({"rows": 2}, 5)]
    # The other streams keep all history.  The mean cost is over every
    # attempt, failures included.
    assert stats.mean_cost == pytest.approx(2.0)
    assert stats.mean_duration_ms == pytest.approx(200.0)


def test_a_duration_window_cuts_only_the_durations() -> None:
    stats = build_snapshot(
        SHIFTING,
        since={
            ("fetch", "duration_ms"): datetime(2026, 12, 8, 10, 5, tzinfo=timezone.utc)
        },
    ).stats("fetch")
    assert stats.mean_duration_ms == pytest.approx(300.0)
    assert stats.p95_duration_ms == pytest.approx(300.0)
    assert stats.mean_cost == pytest.approx(2.0)
    assert stats.attempts == 10


def test_windows_apply_to_contexts_and_other_actions_keep_all_history() -> None:
    observations = [
        {**o, "context": {"peak": o["recorded_at"] >= _at(5)}} for o in SHIFTING
    ] + [_obs(m, action="other", cost=7.0) for m in range(10)]
    snapshot = build_snapshot(
        observations, by=("peak",), since={("fetch", "cost"): _at(3)}
    )
    assert snapshot.stats("fetch", {"peak": False}).mean_cost == pytest.approx(1.0)
    assert snapshot.stats("fetch", {"peak": False}).attempts == 5
    assert snapshot.stats("fetch", {"peak": True}).mean_cost == pytest.approx(3.0)
    assert snapshot.stats("fetch").mean_cost == pytest.approx((2 * 1 + 5 * 3) / 7)
    assert snapshot.stats("other").attempts == 10


def test_an_action_with_nothing_in_any_window_is_left_out() -> None:
    later = _at(59)
    snapshot = build_snapshot(
        SHIFTING,
        since={
            ("fetch", stream): later for stream in ("failure", "cost", "duration_ms")
        },
    )
    assert "fetch" not in snapshot.actions
    with pytest.raises(KeyError):
        snapshot.stats("fetch")


def test_windows_change_the_version() -> None:
    whole = build_snapshot(SHIFTING)
    cut = build_snapshot(SHIFTING, since={("fetch", "cost"): _at(5)})
    assert whole.version != cut.version
    assert build_snapshot(SHIFTING, since={}).version == whole.version


@pytest.mark.parametrize(
    ("since", "observations", "message"),
    [
        ({("fetch", "latency"): _at(5)}, SHIFTING, "unknown stream 'latency'"),
        ({("fetch", "cost"): "2026-12-08T10:05:00"}, SHIFTING, "no time zone"),
        (
            {("fetch", "cost"): _at(5)},
            [{**SHIFTING[0], "recorded_at": None}],
            "has no recorded_at",
        ),
    ],
)
def test_bad_windows_are_refused(
    since: Any, observations: list[dict[str, Any]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        build_snapshot(observations, since=since)
