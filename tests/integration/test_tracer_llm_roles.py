"""Model calls by role, as the tracers see them.

``CostAccumulator`` splits a run's model calls by role (#167): perception
(reading the world), language (writing for people) and decision (choosing
what to do).  These tests check that the split also reaches the record of
each action and every tracer, so the claim "the planner makes no decision
calls" can be read from a trace, not only from the dict an accumulator
writes to:

* each ``ActionResult`` carries ``llm_usage``, the calls made while its
  action ran, summed over its QoS tries;
* ``OpenTelemetryTracer`` puts the action's declared role and its usage on
  the ``execute_tool`` span;
* ``LangSmithTracer`` puts them in the action run's inputs and outputs;
* ``LoggingTracer`` logs them;
* ``DecisionLogTracer`` records the calls each planning round made.
"""

from __future__ import annotations

import logging
from typing import Any
from unittest.mock import MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from langgoap import ActionResult, ActionSpec, GoalSpec, GoapGraph
from langgoap.callbacks import CostAccumulator
from langgoap.qos import ActionQos
from langgoap.sensors import FunctionalSensor
from langgoap.tracing import (
    DecisionLogTracer,
    LangSmithTracer,
    LoggingTracer,
    OpenTelemetryTracer,
)

#: Every reply reports 10 input and 5 output tokens; priced below at
#: $1 per 1K input and $2 per 1K output tokens, a call costs $0.02.
CALL = {"tokens": 15, "cost_usd": 0.02}


class _Model(GenericFakeChatModel):
    """A LangChain chat model that reports token usage on every reply."""


def _model(n: int = 20) -> _Model:
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    return _Model(
        messages=iter([AIMessage("ok", usage_metadata=usage) for _ in range(n)])
    )


def _accumulator(totals: dict[str, Any]) -> CostAccumulator:
    return CostAccumulator(totals, default_input_price=1.0, default_output_price=2.0)


def _usage(calls: int) -> dict[str, Any]:
    return {
        "calls": calls,
        "tokens": calls * CALL["tokens"],
        "cost_usd": pytest.approx(calls * CALL["cost_usd"]),
    }


def _actions(model: _Model, acc: CostAccumulator) -> list[ActionSpec]:
    def read_note(ws: dict[str, Any]) -> dict[str, Any]:
        model.invoke("classify the note", config={"callbacks": [acc]})
        model.invoke("propose substitutes", config={"callbacks": [acc]})
        return {"note_read": True}

    async def aread_note(ws: dict[str, Any]) -> dict[str, Any]:
        await model.ainvoke("classify the note", config={"callbacks": [acc]})
        await model.ainvoke("propose substitutes", config={"callbacks": [acc]})
        return {"note_read": True}

    def notify(ws: dict[str, Any]) -> dict[str, Any]:
        model.invoke("write the message", config={"callbacks": [acc]})
        model.invoke(
            "check the reply",
            config={"callbacks": [acc], "metadata": {"llm_role": "perception"}},
        )
        return {"notified": True}

    async def anotify(ws: dict[str, Any]) -> dict[str, Any]:
        await model.ainvoke("write the message", config={"callbacks": [acc]})
        await model.ainvoke(
            "check the reply",
            config={"callbacks": [acc], "metadata": {"llm_role": "perception"}},
        )
        return {"notified": True}

    return [
        ActionSpec(
            "read_note",
            {},
            {"note_read": True},
            execute=read_note,
            aexecute=aread_note,
            metadata={"llm_role": "perception"},
        ),
        ActionSpec(
            "notify",
            {"note_read": True},
            {"notified": True},
            execute=notify,
            aexecute=anotify,
            metadata={"llm_role": "language"},
        ),
        ActionSpec(
            "archive",
            {"notified": True},
            {"archived": True},
            execute=lambda ws: {"archived": True},
        ),
    ]


GOAL = GoalSpec({"archived": True})


def _run(driver: Any, **graph_kwargs: Any) -> Any:
    acc = _accumulator({})
    graph = GoapGraph(_actions(_model(), acc), **graph_kwargs)
    result = driver.invoke(graph, GOAL, {})
    assert result.status == "goal_achieved"
    return result


# -- the action record --------------------------------------------------------


def test_each_action_record_carries_the_model_calls_it_made(driver: Any) -> None:
    result = _run(driver)

    usage = {r.action_name: r.llm_usage for r in result.history}
    assert usage == {
        "read_note": {"perception": _usage(2)},
        "notify": {"language": _usage(1), "perception": _usage(1)},
        "archive": None,
    }


def test_usage_is_summed_over_the_qos_tries_of_one_record(driver: Any) -> None:
    model = _model()
    acc = _accumulator({})
    tries = {"n": 0}

    def flaky(ws: dict[str, Any]) -> dict[str, Any]:
        model.invoke("look", config={"callbacks": [acc]})
        tries["n"] += 1
        if tries["n"] == 1:
            raise TimeoutError("slow upstream")
        return {"seen": True}

    action = ActionSpec(
        "look",
        {},
        {"seen": True},
        execute=flaky,
        metadata={"llm_role": "perception"},
        qos=ActionQos(max_attempts=2, backoff_initial_ms=0.0, jitter=0.0),
    )
    result = driver.invoke(GoapGraph([action]), GoalSpec({"seen": True}), {})

    assert result.status == "goal_achieved"
    (record,) = result.history
    assert record.llm_usage == {"perception": _usage(2)}


def test_a_failed_attempt_keeps_the_calls_it_made(driver: Any) -> None:
    model = _model()
    acc = _accumulator({})

    def broken(ws: dict[str, Any]) -> dict[str, Any]:
        model.invoke("try", config={"callbacks": [acc]})
        raise RuntimeError("upstream down")

    action = ActionSpec(
        "broken", {}, {"done": True}, execute=broken, metadata={"llm_role": "language"}
    )
    result = driver.invoke(GoapGraph([action]), GoalSpec({"done": True}), {})

    failures = [r for r in result.history if not r.success]
    assert failures
    assert all(r.llm_usage == {"language": _usage(1)} for r in failures)


def test_the_usage_survives_the_record_round_trip() -> None:
    record = ActionResult(
        "read_note", True, llm_usage={"perception": {"calls": 2, "tokens": 30}}
    )

    again = ActionResult.from_dict(record.to_dict())

    assert again.llm_usage == {"perception": {"calls": 2, "tokens": 30}}
    assert (
        ActionResult.from_dict({"action_name": "a", "success": True}).llm_usage is None
    )


def test_the_usage_does_not_make_two_records_of_one_outcome_differ() -> None:
    a = ActionResult("a", True, llm_usage={"language": {"calls": 1}})
    assert a == ActionResult("a", True)


# -- the tracers --------------------------------------------------------------


def test_the_otel_action_span_carries_the_role_and_the_usage(driver: Any) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))

    _run(driver, tracer=OpenTelemetryTracer(tracer_provider=provider))

    spans = {s.name: dict(s.attributes or {}) for s in exporter.get_finished_spans()}
    read_note = spans["execute_tool read_note"]
    assert read_note["langgoap.action.llm_role"] == "perception"
    assert read_note["langgoap.llm.perception.calls"] == 2
    assert read_note["langgoap.llm.perception.tokens"] == 30
    assert read_note["langgoap.llm.perception.cost_usd"] == pytest.approx(0.04)
    notify = spans["execute_tool notify"]
    assert notify["langgoap.action.llm_role"] == "language"
    assert notify["langgoap.llm.language.calls"] == 1
    assert notify["langgoap.llm.perception.calls"] == 1
    archive = spans["execute_tool archive"]
    assert not any(k.startswith("langgoap.llm.") for k in archive)
    assert "langgoap.action.llm_role" not in archive


def test_the_langsmith_action_run_carries_the_role_and_the_usage(driver: Any) -> None:
    client = MagicMock(name="langsmith.Client")

    _run(driver, tracer=LangSmithTracer(client=client, project_name="p"))

    runs = {
        c.kwargs["id"]: c.kwargs
        for c in client.create_run.call_args_list
        if c.kwargs.get("run_type") == "tool"
    }
    by_name = {kw["name"]: run_id for run_id, kw in runs.items()}
    read_id = by_name["goap_action:read_note"]
    assert runs[read_id]["inputs"]["action"]["llm_role"] == "perception"
    outputs = {
        c.args[0]: c.kwargs.get("outputs") for c in client.update_run.call_args_list
    }
    assert outputs[read_id]["result"]["llm_usage"] == {"perception": _usage(2)}


def test_the_logging_tracer_logs_the_role_and_the_usage(
    driver: Any, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="langgoap.tracing"):
        _run(driver, tracer=LoggingTracer())

    text = caplog.text
    assert "action_start name=read_note llm_role=perception" in text
    assert "action_start name=archive llm_role=None" in text
    assert "'perception': {'calls': 2" in text


def test_the_decision_log_records_the_model_calls_of_each_planning_round(
    driver: Any,
) -> None:
    model = _model()
    acc = _accumulator({})

    def read_inbox(ws: dict[str, Any]) -> dict[str, Any]:
        # A sensor reads the world before each planning round.
        model.invoke(
            "anything new?",
            config={"callbacks": [acc], "metadata": {"llm_role": "perception"}},
        )
        return {}

    log = DecisionLogTracer()
    graph = GoapGraph(
        _actions(_model(), acc),
        tracer=log,
        sensors=[FunctionalSensor("inbox", read_inbox)],
    )
    result = driver.invoke(graph, GOAL, {})

    assert result.status == "goal_achieved"
    (record,) = log.records
    assert record["event"] == "plan"
    assert record["llm_calls_by_role"] == {"perception": _usage(1)}


def test_a_planning_round_without_model_calls_records_none(driver: Any) -> None:
    log = DecisionLogTracer()

    _run(driver, tracer=log)

    assert [r["llm_calls_by_role"] for r in log.records] == [{}]


def test_each_member_of_a_parallel_wave_records_its_own_calls(driver: Any) -> None:
    model = _model()
    acc = _accumulator({})

    def asks(n: int, out: str) -> dict[str, Any]:
        def execute(ws: dict[str, Any]) -> dict[str, Any]:
            for _ in range(n):
                model.invoke(out, config={"callbacks": [acc]})
            return {out: True}

        async def aexecute(ws: dict[str, Any]) -> dict[str, Any]:
            for _ in range(n):
                await model.ainvoke(out, config={"callbacks": [acc]})
            return {out: True}

        return {"execute": execute, "aexecute": aexecute}

    actions = [
        ActionSpec(
            "look",
            {},
            {"seen": True},
            metadata={"llm_role": "perception"},
            **asks(1, "seen"),
        ),
        ActionSpec(
            "write",
            {},
            {"written": True},
            metadata={"llm_role": "language"},
            **asks(2, "written"),
        ),
    ]
    graph = GoapGraph(actions, executor="parallel")
    result = driver.invoke(graph, GoalSpec({"seen": True, "written": True}), {})

    assert result.status == "goal_achieved"
    usage = {r.action_name: r.llm_usage for r in result.history}
    assert usage == {
        "look": {"perception": _usage(1)},
        "write": {"language": _usage(2)},
    }
