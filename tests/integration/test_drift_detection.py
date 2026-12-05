"""Drift detection: where observed effects deviate from declared ones (#163).

``detect_drift(histories, actions, by=...)`` compares, for every successful
execution of an action with static effects, the declared effects with the
world state after it ran, and aggregates the deviations per action, key and
context (the ``by`` keys read before the action ran).  ``DriftTracer``
collects the same thing live, across runs.  The report is for people to turn
into reviewed catalog changes; nothing is applied.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from langgoap import ActionSpec, FunctionalSensor, GoalSpec, GoapGraph
from langgoap.drift import DriftTracer, detect_drift

WEATHER = ["storm", "clear"] * 5  # ten runs
GOAL = GoalSpec({"driver_assigned": True})


class _Dispatch:
    """The outside world: in a storm, every other assignment does not stick.

    A storm run therefore fails once, re-plans and succeeds: ten storm
    executions, five of them drifting; five clear ones that never do.
    """

    def __init__(self) -> None:
        self.weather = "clear"
        self.storm_attempts = 0
        self.assigned = False

    def assign(self, ws: dict[str, Any]) -> None:
        if self.weather == "storm":
            self.storm_attempts += 1
            self.assigned = self.storm_attempts % 2 == 0  # odd attempts fail
        else:
            self.assigned = True

    def sense(self, ws: dict[str, Any]) -> dict[str, Any]:
        return {"driver_assigned": self.assigned, "weather": self.weather}


def _assign(dispatch: _Dispatch) -> ActionSpec:
    return ActionSpec(
        "assign_driver",
        {"driver_assigned": False},
        {"driver_assigned": True},
        execute=dispatch.assign,
    )


def _graph(dispatch: _Dispatch, **kwargs: Any) -> GoapGraph:
    # detect_drift reads the context keys from the recorded snapshots, which
    # the default history_state="delta" drops when an action leaves them be.
    kwargs.setdefault("history_state", "full")
    return GoapGraph(
        [_assign(dispatch)],
        sensors=[FunctionalSensor("dispatch", dispatch.sense)],
        effect_mode="observed",
        **kwargs,
    )


def _runs(driver: Any, graph: GoapGraph, dispatch: _Dispatch) -> list[Any]:
    results = []
    for weather in WEATHER:
        dispatch.weather, dispatch.assigned = weather, False
        results.append(driver.invoke(graph, GOAL, {"driver_assigned": False}))
    return results


def test_drift_is_found_in_the_context_it_happens(driver: Any) -> None:
    dispatch = _Dispatch()
    graph = _graph(dispatch)
    results = _runs(driver, graph, dispatch)

    report = detect_drift(results, graph.actions, by=("weather",))

    (finding,) = report.findings
    assert finding.action == "assign_driver"
    assert finding.key == "driver_assigned"
    assert finding.declared is True
    assert finding.context == {"weather": "storm"}
    assert (finding.drifted, finding.samples) == (5, 10)
    assert finding.rate == pytest.approx(0.5)
    assert finding.observed == {False: 5}


def test_without_a_context_the_rate_is_over_every_execution(driver: Any) -> None:
    dispatch = _Dispatch()
    graph = _graph(dispatch)

    (finding,) = detect_drift(_runs(driver, graph, dispatch), graph.actions).findings

    assert finding.context == {}
    assert (finding.drifted, finding.samples) == (5, 15)


def test_the_tracer_collects_the_same_drift_live(driver: Any) -> None:
    dispatch = _Dispatch()
    tracer = DriftTracer(by=("weather",))
    graph = _graph(dispatch, tracer=tracer)
    _runs(driver, graph, dispatch)

    (finding,) = tracer.report(graph.actions).findings

    assert finding.context == {"weather": "storm"}
    assert (finding.drifted, finding.samples) == (5, 10)


def test_the_tracer_sees_full_snapshots_under_compact_history(driver: Any) -> None:
    dispatch = _Dispatch()
    tracer = DriftTracer(by=("weather",))
    graph = _graph(dispatch, tracer=tracer, history_state="delta")
    _runs(driver, graph, dispatch)

    (finding,) = tracer.report(graph.actions).findings

    assert (finding.drifted, finding.samples) == (5, 10)


def test_thresholds_hide_rare_or_thin_drift(driver: Any) -> None:
    dispatch = _Dispatch()
    graph = _graph(dispatch)
    results = _runs(driver, graph, dispatch)

    assert (
        detect_drift(results, graph.actions, by=("weather",), min_rate=0.6).findings
        == []
    )
    assert (
        detect_drift(results, graph.actions, by=("weather",), min_samples=11).findings
        == []
    )


def test_the_report_reads_as_a_sentence_and_serialises(driver: Any) -> None:
    dispatch = _Dispatch()
    graph = _graph(dispatch)
    report = detect_drift(
        _runs(driver, graph, dispatch), graph.actions, by=("weather",)
    )

    text = report.to_markdown()
    assert (
        "`assign_driver` leaves `driver_assigned=False` instead of `True` "
        "in 50% of executions (5 of 10) when `weather='storm'`" in text
    )
    data = report.to_dict()
    assert json.loads(json.dumps(data)) == data


def test_failures_and_waits_are_not_drift() -> None:
    from langgoap import ActionResult

    failed = ActionResult("assign_driver", False, {"driver_assigned": False}, {})
    wait = ActionSpec.wait("await_driver", {}, {"driver_assigned": True})
    waited = ActionResult("await_driver", True, {}, {"driver_assigned": False})
    actions = [_assign(_Dispatch()), wait]

    assert detect_drift([[failed, waited]], actions).findings == []


def test_a_key_a_compact_snapshot_left_out_is_not_counted() -> None:
    from langgoap import ActionResult

    # history_state="delta": an unchanged key is absent from both snapshots.
    unknown = ActionResult("assign_driver", True, {}, {"log": "tried"})
    report = detect_drift([[unknown]], [_assign(_Dispatch())])

    assert report.findings == []
    assert report.unknown == {("assign_driver", "driver_assigned"): 1}


def _stock() -> ActionSpec:
    return ActionSpec("stock", {}, {"shelf": "full"}, execute=lambda ws: None)


def test_unhashable_observed_values_are_tallied() -> None:
    from langgoap import ActionResult

    # A sensor may report a list or dict where a scalar was declared; a
    # string that prints the same as a list stays a separate value.
    results = [
        ActionResult("stock", True, {}, {"shelf": ["a", "b"]}),
        ActionResult("stock", True, {}, {"shelf": ["a", "b"]}),
        ActionResult("stock", True, {}, {"shelf": {"a": 1}}),
        ActionResult("stock", True, {}, {"shelf": "['a', 'b']"}),
    ]

    (finding,) = detect_drift([results], [_stock()]).findings

    assert finding.drifted == 4
    assert sorted(finding.observed.values()) == [1, 1, 2]
    assert finding.sentence().startswith(
        "`stock` leaves `shelf=['a', 'b']` (or 2 other value(s)) instead of " "`'full'`"
    )
    observed = finding.to_dict()["observed"]
    assert {"value": "['a', 'b']", "count": 2} in observed
    assert json.loads(json.dumps(observed)) == observed


def test_a_removed_key_serialises_apart_from_an_explicit_none() -> None:
    from langgoap import ActionResult

    results = [
        ActionResult("stock", True, {"shelf": "empty"}, {}),  # removed it
        ActionResult("stock", True, {"shelf": "empty"}, {"shelf": None}),
    ]

    (finding,) = detect_drift([results], [_stock()], by=("aisle",)).findings

    data = finding.to_dict()
    assert {"value": None, "count": 1} in data["observed"]
    assert {"value": {"unset": True}, "count": 1} in data["observed"]
    assert data["context"] == {"aisle": {"unset": True}}
