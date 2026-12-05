"""An action's measured duration is the time its ``execute`` ran (#233).

The executor times ``execute`` / ``aexecute`` itself and records the result
as ``ActionResult.duration_ms``: JSON-native, so it is checkpointed with the
record and survives a resume in another process.  What it covers:

* every QoS try of the record, summed; never the back-off sleeps between
  them, the guards, ``on_action_start``, an approval's wait for the
  operator, nor the sensing that settles the effects;
* a failed attempt too (the time spent before it raised);
* for a wait, its prepare step (``execute``), never the pause.

``CalibrationTracer`` reads it from the record instead of starting a clock
in ``on_action_start``, which, since at-most-once execution (#141), runs
before the approval ``interrupt()``: a gated action's duration used to
include the operator's think time, and was ``None`` after a resume in a
fresh process that never saw ``on_action_start``.
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langgoap import (
    ActionQos,
    ActionResult,
    ActionSpec,
    FunctionalSensor,
    GoalSpec,
    GoapGraph,
)
from langgoap.calibration import DURATION_MS, CalibrationTracer
from langgoap.tracing._helpers import describe_result
from tests.parity import Notify, Resume, Start

#: How long each action's execute takes, and how long the operator thinks.
WORK_S = 0.03
DELAY_S = 0.4


#: ``time.sleep`` can return a little before the requested time (Windows
#: timer granularity measured 28.5 ms for a 30 ms sleep), so a lower bound
#: asserts that most of the sleep was measured; the upper bounds (the
#: operator's wait and the back-off are left out) carry the real claim.
SLEEP_SLACK = 0.8


def _ms(seconds: float) -> float:
    return seconds * 1000.0


def _at_least(seconds: float) -> float:
    """The smallest duration a sleep of *seconds* may be measured as."""
    return _ms(seconds) * SLEEP_SLACK


def _gated(*, name: str = "ship") -> ActionSpec:
    def ship(ws: dict[str, Any]) -> dict[str, Any]:
        time.sleep(WORK_S)
        return {"shipped": True}

    return ActionSpec(
        name,
        {"shipped": False},
        {"shipped": True},
        require_human_approval=True,
        execute=ship,
    )


def _graph(saver: InMemorySaver, tracer: CalibrationTracer) -> GoapGraph:
    return GoapGraph(
        [_gated()], goal={"shipped": True}, tracer=tracer, checkpointer=saver
    )


def _durations(result: Any) -> dict[str, float | None]:
    return {r.action_name: r.duration_ms for r in result.history}


# -- the issue: approval-gated actions ------------------------------------------


def test_a_gated_action_resumed_in_a_fresh_graph_measures_only_its_execution(
    driver: Any,
) -> None:
    """Approve after a delay in a fresh GoapGraph and tracer (another process)."""
    saver = InMemorySaver()
    first = CalibrationTracer(cost=DURATION_MS)
    driver.run(_graph(saver, first), [Start({"shipped": False}, thread_id="t")])
    assert list(first.observations) == []  # paused before running

    time.sleep(DELAY_S)  # the operator thinks
    resumed = CalibrationTracer(cost=DURATION_MS)
    (outcome,) = driver.run(_graph(saver, resumed), [Resume(True, thread_id="t")])

    assert outcome.result.status == "goal_achieved"
    (observation,) = resumed.observations
    assert observation["duration_ms"] is not None
    assert _at_least(WORK_S) <= observation["duration_ms"] < _ms(DELAY_S)
    assert observation["cost"] == observation["duration_ms"]
    # The checkpointed record carries the same measurement.
    assert _durations(outcome.result) == {"ship": observation["duration_ms"]}
    # The fresh tracer never heard on_action_start, yet records the outcome:
    # the record names the action's effect keys.
    assert observation["outcome"] == {"shipped": True}
    snapshot = resumed.snapshot()
    assert snapshot.stats("ship").outcomes == [({"shipped": True}, 1)]
    # The empirical model samples what was observed, not the declaration
    # (a spec declaring something else would otherwise be sampled back).
    model = snapshot.transition_model()
    declared_otherwise = ActionSpec("ship", {}, {"shipped": "declared"})
    rng = random.Random(0)
    assert all(
        model.sample({"shipped": False}, declared_otherwise, rng) == {"shipped": True}
        for _ in range(20)
    )


def test_a_gated_action_resumed_in_the_same_process_excludes_the_wait(
    driver: Any,
) -> None:
    saver = InMemorySaver()
    tracer = CalibrationTracer(cost=DURATION_MS)
    graph = _graph(saver, tracer)

    driver.run(graph, [Start({"shipped": False}, thread_id="t")])
    time.sleep(DELAY_S)
    driver.run(graph, [Resume(True, thread_id="t")])

    (observation,) = tracer.observations
    assert _at_least(WORK_S) <= observation["duration_ms"] < _ms(DELAY_S)
    stats = tracer.snapshot().stats("ship")
    assert stats.mean_duration_ms is not None
    assert stats.mean_duration_ms < _ms(DELAY_S)


# -- what the measurement covers ---------------------------------------------------


def test_a_plain_action_records_its_execution_time(driver: Any) -> None:
    def work(ws: dict[str, Any]) -> dict[str, Any]:
        time.sleep(WORK_S)
        return {"done": True}

    result = driver.invoke(
        GoapGraph([ActionSpec("work", {}, {"done": True}, execute=work)]),
        GoalSpec({"done": True}),
        {},
    )

    (record,) = result.history
    assert record.duration_ms is not None and record.duration_ms >= _at_least(WORK_S)


def test_an_async_action_records_its_execution_time() -> None:
    async def work(ws: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(WORK_S)
        return {"done": True}

    result = asyncio.run(
        GoapGraph([ActionSpec("work", {}, {"done": True}, aexecute=work)]).ainvoke(
            GoalSpec({"done": True}), {}
        )
    )

    (record,) = result.history
    assert record.duration_ms is not None and record.duration_ms >= _at_least(WORK_S)


def test_an_action_without_execute_records_a_near_zero_duration(driver: Any) -> None:
    result = driver.invoke(
        GoapGraph([ActionSpec("noop", {}, {"done": True})]),
        GoalSpec({"done": True}),
        {},
    )

    (record,) = result.history
    assert record.duration_ms is not None and 0.0 <= record.duration_ms < 100.0


def test_qos_retries_sum_their_tries_but_not_the_backoff(driver: Any) -> None:
    tries: list[int] = []
    backoff_ms = 300.0

    def flaky(ws: dict[str, Any]) -> dict[str, Any]:
        tries.append(1)
        time.sleep(WORK_S)
        if len(tries) < 3:
            raise TimeoutError("slow upstream")
        return {"done": True}

    action = ActionSpec(
        "flaky",
        {},
        {"done": True},
        execute=flaky,
        qos=ActionQos(
            max_attempts=3,
            backoff_initial_ms=backoff_ms,
            backoff_multiplier=1.0,
            jitter=0.0,
        ),
    )
    tracer = CalibrationTracer(cost=DURATION_MS)
    result = driver.invoke(
        GoapGraph([action], tracer=tracer), GoalSpec({"done": True}), {}
    )

    assert len(tries) == 3
    (record,) = result.history
    assert record.success
    assert record.duration_ms is not None
    # Three tries of WORK_S each; the two back-offs (600 ms) are not in it.
    assert 3 * _at_least(WORK_S) <= record.duration_ms < 2 * backoff_ms
    (observation,) = tracer.observations
    assert observation["duration_ms"] == record.duration_ms


def test_a_failed_attempt_records_the_time_spent_before_it_raised(
    driver: Any,
) -> None:
    def broken(ws: dict[str, Any]) -> dict[str, Any]:
        time.sleep(WORK_S)
        raise RuntimeError("boom")

    tracer = CalibrationTracer(cost=DURATION_MS)
    graph = GoapGraph(
        [
            ActionSpec("broken", {}, {"done": True}, execute=broken, cost=1.0),
            ActionSpec("backup", {}, {"done": True}, cost=5.0),
        ],
        tracer=tracer,
    )
    result = driver.invoke(graph, GoalSpec({"done": True}), {})

    failed = [r for r in result.history if not r.success]
    assert failed and all(r.duration_ms >= _at_least(WORK_S) for r in failed)
    observed = [o for o in tracer.observations if o["action"] == "broken"]
    assert observed and all(o["duration_ms"] >= _at_least(WORK_S) for o in observed)


def test_a_denied_action_never_ran_and_has_no_duration(driver: Any) -> None:
    saver = InMemorySaver()
    tracer = CalibrationTracer(cost=DURATION_MS)
    graph = _graph(saver, tracer)

    outcomes = driver.run(
        graph,
        [Start({"shipped": False}, thread_id="d"), Resume(False, thread_id="d")],
    )

    denials = [r for r in outcomes[-1].result.history if not r.success]
    assert denials and all(r.duration_ms is None for r in denials)
    assert list(tracer.observations) == []


def test_parallel_waves_time_each_member(driver: Any) -> None:
    def slow(ws: dict[str, Any]) -> dict[str, Any]:
        time.sleep(3 * WORK_S)
        return {"a": True}

    def fast(ws: dict[str, Any]) -> dict[str, Any]:
        return {"b": True}

    tracer = CalibrationTracer(cost=DURATION_MS)
    graph = GoapGraph(
        [
            ActionSpec("slow", {}, {"a": True}, execute=slow),
            ActionSpec("fast", {}, {"b": True}, execute=fast),
        ],
        tracer=tracer,
        executor="parallel",
    )
    result = driver.invoke(graph, GoalSpec({"a": True, "b": True}), {})

    assert result.status == "goal_achieved"
    durations = _durations(result)
    assert durations["slow"] >= _at_least(3 * WORK_S)
    assert durations["fast"] < _ms(3 * WORK_S)
    assert {o["action"]: o["duration_ms"] for o in tracer.observations} == durations


def test_a_parallel_member_failure_records_its_duration(driver: Any) -> None:
    def broken(ws: dict[str, Any]) -> dict[str, Any]:
        time.sleep(WORK_S)
        raise RuntimeError("boom")

    graph = GoapGraph(
        [
            ActionSpec("broken", {}, {"a": True}, execute=broken),
            ActionSpec("fine", {}, {"b": True}, execute=lambda ws: {"b": True}),
        ],
        executor="parallel",
    )
    result = driver.invoke(graph, GoalSpec({"a": True, "b": True}), {})

    failed = [r for r in result.history if r.action_name == "broken"]
    assert failed and all(not r.success for r in failed)
    assert all(
        r.duration_ms is not None and r.duration_ms >= _at_least(WORK_S) for r in failed
    )


def test_a_wait_measures_its_prepare_step_not_the_pause(driver: Any) -> None:
    world = {"paid": False}

    def prepare(ws: dict[str, Any]) -> None:
        time.sleep(WORK_S)

    wait = ActionSpec.wait(
        "await_pay", {"paid": False}, {"paid": True}, execute=prepare
    )
    graph = GoapGraph(
        [wait],
        goal={"paid": True},
        sensors=[FunctionalSensor("pay", lambda ws: {"paid": world["paid"]})],
        checkpointer=InMemorySaver(),
    )

    driver.run(graph, [Start({"paid": False}, thread_id="w")])
    time.sleep(DELAY_S)
    world["paid"] = True
    (outcome,) = driver.run(graph, [Notify(thread_id="w")])

    assert outcome.result.status == "goal_achieved"
    (record,) = outcome.result.history
    assert record.duration_ms is not None
    assert _at_least(WORK_S) <= record.duration_ms < _ms(DELAY_S)


def _wait_graph(saver: InMemorySaver, world: dict[str, bool]) -> GoapGraph:
    def prepare(ws: dict[str, Any]) -> None:
        time.sleep(WORK_S)

    wait = ActionSpec.wait(
        "await_pay", {"paid": False}, {"paid": True}, execute=prepare
    )
    return GoapGraph(
        [wait],
        goal={"paid": True},
        sensors=[FunctionalSensor("pay", lambda ws: {"paid": world["paid"]})],
        checkpointer=saver,
    )


def test_a_wait_notified_in_a_fresh_graph_keeps_its_prepare_time(
    driver: Any,
) -> None:
    """The prepare step's recorded outcome carries its timing across processes."""
    saver, world = InMemorySaver(), {"paid": False}
    driver.run(_wait_graph(saver, world), [Start({"paid": False}, thread_id="w")])
    time.sleep(DELAY_S)
    world["paid"] = True
    (outcome,) = driver.run(_wait_graph(saver, world), [Notify(thread_id="w")])

    (record,) = outcome.result.history
    assert record.duration_ms is not None
    assert _at_least(WORK_S) <= record.duration_ms < _ms(DELAY_S)


def test_a_wait_prepared_in_an_earlier_step_has_no_duration(driver: Any) -> None:
    """A raw resume that changed nothing ends the step with no record; the
    next step does not run the prepare step again, so it has nothing to time.

    (The thread API's ``notify`` looks first and does not run the graph when
    nothing changed, so this takes a resume sent to the compiled graph.)
    """
    saver, world = InMemorySaver(), {"paid": False}
    graph = _wait_graph(saver, world)
    driver.run(graph, [Start({"paid": False}, thread_id="w")])
    config = {"configurable": {"thread_id": "w"}}
    driver.invoke_compiled(graph.compiled, Command(resume=True), config)
    assert graph.waiting_action("w") == "await_pay"
    world["paid"] = True
    (outcome,) = driver.run(graph, [Notify(thread_id="w")])

    assert outcome.result.status == "goal_achieved"
    (record,) = outcome.result.history
    assert record.duration_ms is None


# -- the record ------------------------------------------------------------------


def test_the_duration_round_trips_and_older_records_have_none() -> None:
    record = ActionResult("a", success=True, duration_ms=12.5)
    assert ActionResult.from_dict(record.to_dict()).duration_ms == 12.5
    legacy = {"action_name": "a", "success": True}
    assert ActionResult.from_dict(legacy).duration_ms is None


def test_timing_does_not_make_two_records_unequal() -> None:
    assert ActionResult("a", success=True, duration_ms=1.0) == ActionResult(
        "a", success=True, duration_ms=2.0
    )


@pytest.mark.parametrize("history_state", ["delta", "planning"])
def test_compacted_history_keeps_the_duration(history_state: str) -> None:
    def work(ws: dict[str, Any]) -> dict[str, Any]:
        time.sleep(WORK_S)
        return {"done": True, "blob": "x" * 10}

    result = GoapGraph(
        [ActionSpec("work", {}, {"done": True}, execute=work)],
        history_state=history_state,
    ).invoke(GoalSpec({"done": True}), {"big": "y" * 10})

    (record,) = result.history
    assert record.duration_ms is not None and record.duration_ms >= _at_least(WORK_S)


@pytest.mark.parametrize("history_state", ["delta", "planning"])
def test_calibration_reads_the_full_record_whatever_the_history_keeps(
    driver: Any, history_state: str
) -> None:
    """The tracer's context and key deltas come from the record's states, which
    it hears before the history is compacted."""
    tracer = CalibrationTracer(by=("region",), cost="total_cost_usd")

    def work(ws: dict[str, Any]) -> dict[str, Any]:
        return {"done": True, "total_cost_usd": ws["total_cost_usd"] + 2.5}

    driver.invoke(
        GoapGraph(
            [ActionSpec("work", {}, {"done": True}, execute=work)],
            tracer=tracer,
            history_state=history_state,
        ),
        GoalSpec({"done": True}),
        {"region": "north", "total_cost_usd": 1.0},
    )

    (observation,) = tracer.observations
    assert observation["context"] == {"region": "north"}
    assert observation["cost"] == 2.5
    assert observation["duration_ms"] is not None


def test_the_tracer_takes_the_duration_from_the_record_alone() -> None:
    """No on_action_start needed: what a resumed process sees."""
    tracer = CalibrationTracer(cost=DURATION_MS)
    record = ActionResult("fetch", success=True, duration_ms=12.5)
    tracer.on_action_complete({"execution_history": [record]})
    untimed = ActionResult("fetch", success=True)
    tracer.on_action_complete({"execution_history": [untimed]})

    assert [o["duration_ms"] for o in tracer.observations] == [12.5, None]
    assert [o["cost"] for o in tracer.observations] == [12.5, None]


def test_traced_results_carry_the_duration() -> None:
    """LangSmith run outputs (and anything else using describe_result)."""
    described = describe_result(ActionResult("a", success=True, duration_ms=3.5))
    assert described["duration_ms"] == 3.5


def test_the_record_names_the_action_s_effect_keys(driver: Any) -> None:
    """Static and dynamic effects alike; JSON round trip; older records."""

    def label(ws: dict[str, Any]) -> dict[str, Any]:
        return {"label": "L-1"}

    result = driver.invoke(
        GoapGraph(
            [
                ActionSpec(
                    "pack",
                    {},
                    {"packed": True, "weight": 2},
                    execute=lambda ws: {"packed": True, "weight": 3},
                ),
                ActionSpec(
                    "label",
                    {"packed": True},
                    label,
                    effect_keys=frozenset({"label"}),
                ),
            ]
        ),
        GoalSpec({"label": "L-1"}),
        {},
    )

    assert {r.action_name: r.effect_keys for r in result.history} == {
        "pack": ("packed", "weight"),
        "label": ("label",),
    }
    pack = result.history[0]
    assert ActionResult.from_dict(pack.to_dict()).effect_keys == ("packed", "weight")
    legacy = ActionResult.from_dict({"action_name": "a", "success": True})
    assert legacy.effect_keys is None


def test_a_record_without_effect_keys_records_no_outcome() -> None:
    tracer = CalibrationTracer()
    tracer.on_action_complete(
        {"execution_history": [ActionResult("a", True, state_after={"x": 1})]}
    )
    tracer.on_action_complete(
        {
            "execution_history": [
                ActionResult("a", True, state_after={"x": 1}, effect_keys=("x",))
            ]
        }
    )

    assert [o["outcome"] for o in tracer.observations] == [None, {"x": 1}]
