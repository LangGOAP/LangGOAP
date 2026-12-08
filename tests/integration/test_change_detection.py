"""Change detection on what CalibrationTracer records (#272).

A supplier's price rises partway through a stream of real graph runs.  The
tracer's watch notices the change and says when it began; rebuilding the
snapshot from the observations since then gives the new price at once,
where a snapshot over all history still averages the old one in.
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.store.memory import InMemoryStore

from langgoap import ActionSpec, GoalPolicy, GoalSpec, GoapGraph
from langgoap.calibration import CalibrationTracer, build_snapshot, load_observations
from langgoap.changepoint import ChangeAlert, ChangeWatch

GOAL = GoalSpec(conditions={"answered": True})
SHOCK = 60


def _graph(tracer: CalibrationTracer) -> GoapGraph:
    def answer(world_state: dict[str, Any]) -> dict[str, Any]:
        return {"answered": True}

    action = ActionSpec(
        name="answer",
        preconditions={"answered": False},
        effects={"answered": True},
        cost=0.01,
        execute=answer,
    )
    return GoapGraph([action], tracer=tracer)


def _tracer(
    store: InMemoryStore, price: dict[str, float], **watch: Any
) -> CalibrationTracer:
    return CalibrationTracer(
        cost=lambda record, before: price["now"],
        cost_name="usd",
        store=store,
        watch=ChangeWatch(streams=("cost",), **watch),
    )


def test_a_price_rise_is_found_and_recalibration_starts_from_it() -> None:
    store = InMemoryStore()
    price = {"now": 0.010}
    tracer = _tracer(store, price)
    graph = _graph(tracer)

    for run in range(SHOCK + 20):
        price["now"] = 0.010 if run < SHOCK else 0.025
        graph.invoke(GOAL, {"answered": False})

    assert tracer.watch is not None
    (alert,) = tracer.watch.alerts
    assert (alert.action, alert.stream) == ("answer", "cost")
    assert alert.start == SHOCK and alert.detected_at - SHOCK <= 5
    assert alert.before == pytest.approx(0.010) and alert.after == pytest.approx(0.025)

    everything = build_snapshot(load_observations(store))
    fresh = build_snapshot(load_observations(store, since=alert.since))
    assert everything.stats("answer").mean_cost == pytest.approx(
        (SHOCK * 0.010 + 20 * 0.025) / (SHOCK + 20)
    )
    assert fresh.stats("answer").mean_cost == pytest.approx(0.025)
    assert fresh.stats("answer").attempts == 20


def test_the_callback_may_read_the_tracer() -> None:
    # The watch is called outside the tracer's lock: a callback that
    # rebuilds the snapshot must not deadlock.
    price = {"now": 0.010}
    seen: list[float] = []
    tracer = CalibrationTracer(
        cost=lambda record, before: price["now"], cost_name="usd"
    )

    def on_change(alert: ChangeAlert) -> None:
        seen.append(tracer.snapshot().stats("answer").attempts)

    tracer.watch = ChangeWatch(streams=("cost",), on_change=on_change)
    graph = _graph(tracer)

    for run in range(40):
        price["now"] = 0.010 if run < 30 else 0.050
        graph.invoke(GOAL, {"answered": False})

    assert len(seen) == 1 and 30 < seen[0] <= 36


async def test_the_async_path_feeds_the_watch_too() -> None:
    store = InMemoryStore()
    price = {"now": 0.010}
    tracer = _tracer(store, price)
    graph = _graph(tracer)

    for run in range(SHOCK + 10):
        price["now"] = 0.010 if run < SHOCK else 0.025
        await graph.ainvoke(GOAL, {"answered": False})

    assert tracer.watch is not None
    assert [a.start for a in tracer.watch.alerts] == [SHOCK]


def test_a_cost_change_keeps_the_failure_history() -> None:
    # A flaky supplier (one attempt in five fails) raises its price.  The
    # cost alert says where the new price starts; the failure record never
    # changed, so it is kept whole.  Cutting everything at the alert would
    # relearn reliability from a handful of attempts.
    store = InMemoryStore()
    price = {"now": 0.010}
    attempt = {"n": 0}

    def answer(world_state: dict[str, Any]) -> dict[str, Any]:
        attempt["n"] += 1
        if attempt["n"] % 5 == 0:
            raise RuntimeError("supplier timeout")
        return {"answered": True}

    action = ActionSpec(
        name="answer",
        preconditions={"answered": False},
        effects={"answered": True},
        cost=0.01,
        execute=answer,
    )
    watch = ChangeWatch(streams=("failure", "cost"))
    tracer = CalibrationTracer(
        cost=lambda record, before: price["now"],
        cost_name="usd",
        store=store,
        watch=watch,
    )
    graph = GoapGraph([action], tracer=tracer)
    goal = GoalSpec(conditions={"answered": True}, policy=GoalPolicy(max_replans=3))

    for run in range(SHOCK + 20):
        price["now"] = 0.010 if run < SHOCK else 0.025
        graph.invoke(goal, {"answered": False})

    assert [(a.action, a.stream) for a in watch.alerts] == [("answer", "cost")]
    cuts = watch.since()
    assert set(cuts) == {("answer", "cost")}

    observations = load_observations(store)
    per_stream = build_snapshot(observations, since=cuts).stats("answer")
    cut_all = build_snapshot(
        load_observations(store, since=cuts[("answer", "cost")])
    ).stats("answer")

    assert per_stream.mean_cost == pytest.approx(0.025)
    assert per_stream.attempts == len(observations)
    assert per_stream.failure_rate == pytest.approx(0.2, abs=0.01)
    assert cut_all.mean_cost == pytest.approx(0.025)
    assert cut_all.attempts < per_stream.attempts / 3
