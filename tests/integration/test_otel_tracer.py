"""OpenTelemetry spans following the GenAI agent conventions (#147).

``OpenTelemetryTracer`` maps the planning loop onto the GenAI semantic
conventions: a run is an ``invoke_workflow`` span, each planning round a
``plan`` span and each action an ``execute_tool`` span, all ``INTERNAL``,
with the thread id as ``gen_ai.conversation.id``.  Re-plans, retries,
waits and approvals are span events.  Tests read the spans from the SDK's
in-memory exporter.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import SpanKind, StatusCode

from langgoap import (
    ActionQos,
    ActionResult,
    ActionSpec,
    GoalPolicy,
    GoalSpec,
    GoapGraph,
)
from langgoap.tracing import OpenTelemetryTracer
from tests.parity import Resume, Start


@pytest.fixture
def spans() -> tuple[InMemorySpanExporter, TracerProvider]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return exporter, provider


def _named(finished: list[ReadableSpan], prefix: str) -> list[ReadableSpan]:
    return [s for s in finished if s.name.startswith(prefix)]


def _chain(**kw: Any) -> list[ActionSpec]:
    return [
        ActionSpec(
            "fetch", {}, {"data": True}, execute=lambda ws: {"data": True}, **kw
        ),
        ActionSpec(
            "report", {"data": True}, {"done": True}, execute=lambda ws: {"done": True}
        ),
    ]


GOAL = GoalSpec({"done": True})


def test_a_run_is_a_workflow_with_a_plan_and_tool_spans(
    driver: Any, spans: Any
) -> None:
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider, workflow_name="reporting")

    result = driver.invoke(GoapGraph(_chain(), tracer=tracer), GOAL, {})

    assert result.status == "goal_achieved"
    finished = exporter.get_finished_spans()
    (workflow,) = _named(finished, "invoke_workflow")
    (plan,) = _named(finished, "plan")
    tools = _named(finished, "execute_tool")

    assert workflow.name == "invoke_workflow reporting"
    assert workflow.kind is SpanKind.INTERNAL
    assert workflow.attributes["gen_ai.operation.name"] == "invoke_workflow"
    assert workflow.attributes["gen_ai.agent.name"] == "reporting"
    assert workflow.attributes["langgoap.status"] == "goal_achieved"
    assert workflow.attributes["langgoap.replan_count"] == 0
    assert workflow.status.status_code is StatusCode.OK

    assert plan.name == "plan reporting"
    assert plan.attributes["gen_ai.operation.name"] == "plan"
    assert tuple(plan.attributes["langgoap.plan.actions"]) == ("fetch", "report")
    assert plan.attributes["langgoap.plan.cost"] == 2.0
    assert plan.parent.span_id == workflow.context.span_id

    assert [t.name for t in tools] == ["execute_tool fetch", "execute_tool report"]
    for tool in tools:
        assert tool.attributes["gen_ai.operation.name"] == "execute_tool"
        assert tool.attributes["langgoap.action.success"] is True
        assert tool.parent.span_id == workflow.context.span_id


def test_without_a_name_no_agent_name_is_recorded(driver: Any, spans: Any) -> None:
    exporter, provider = spans
    driver.invoke(
        GoapGraph(_chain(), tracer=OpenTelemetryTracer(tracer_provider=provider)),
        GOAL,
        {},
    )

    (workflow,) = _named(exporter.get_finished_spans(), "invoke_workflow")
    assert workflow.name == "invoke_workflow"
    assert "gen_ai.agent.name" not in workflow.attributes


def test_a_failure_and_replan_are_recorded(driver: Any, spans: Any) -> None:
    exporter, provider = spans
    attempts: list[int] = []

    def flaky(ws: dict[str, Any]) -> dict[str, Any]:
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("down")
        return {"data": True}

    actions = [
        ActionSpec("fetch", {}, {"data": True}, execute=flaky, max_retries=1),
        *_chain()[1:],
    ]
    driver.invoke(
        GoapGraph(actions, tracer=OpenTelemetryTracer(tracer_provider=provider)),
        GOAL,
        {},
    )

    finished = exporter.get_finished_spans()
    failed, ok = _named(finished, "execute_tool fetch")
    assert failed.status.status_code is StatusCode.ERROR
    assert failed.attributes["langgoap.action.success"] is False
    # The result keeps only the message; with no retry to name the class,
    # error.type is the record's failure kind (#137).
    assert failed.attributes["error.type"] == "transient"
    assert ok.attributes["langgoap.action.success"] is True

    plans = _named(finished, "plan")
    assert len(plans) == 2
    assert plans[1].attributes["langgoap.replan.kind"] == "failure"
    # The replacement plan's span is completed, not left for the run to close.
    assert tuple(plans[1].attributes["langgoap.plan.actions"]) == ("fetch", "report")
    assert plans[1].status.status_code is StatusCode.OK
    assert not any(e.name == "langgoap.closed" for e in plans[1].events)
    (workflow,) = _named(finished, "invoke_workflow")
    assert workflow.attributes["langgoap.replan_count"] == 1
    assert any(e.name == "langgoap.replan" for e in workflow.events)


def test_no_plan_ends_the_workflow_with_an_error(driver: Any, spans: Any) -> None:
    exporter, provider = spans
    graph = GoapGraph(_chain(), tracer=OpenTelemetryTracer(tracer_provider=provider))

    driver.invoke(graph, GoalSpec({"impossible": True}), {})

    finished = exporter.get_finished_spans()
    (workflow,) = _named(finished, "invoke_workflow")
    (plan,) = _named(finished, "plan")
    assert workflow.status.status_code is StatusCode.ERROR
    assert workflow.attributes["error.type"] == "no_plan"
    assert plan.status.status_code is StatusCode.ERROR


def test_every_span_carries_the_thread_id(driver: Any, spans: Any) -> None:
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)
    graph = GoapGraph(_chain(), tracer=tracer, goal=GOAL, checkpointer=InMemorySaver())

    driver.run(graph, [Start({}, thread_id="order-7")])

    finished = exporter.get_finished_spans()
    assert finished
    assert {s.attributes["gen_ai.conversation.id"] for s in finished} == {"order-7"}


def test_an_approval_is_an_event_and_the_paused_action_is_closed(
    driver: Any, spans: Any
) -> None:
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)
    actions = [
        ActionSpec(
            "refund",
            {},
            {"refunded": True},
            require_human_approval=True,
            execute=lambda ws: {"refunded": True},
        )
    ]
    graph = GoapGraph(
        actions, tracer=tracer, goal={"refunded": True}, checkpointer=InMemorySaver()
    )

    driver.run(graph, [Start({}, thread_id="r"), Resume(True, thread_id="r")])

    finished = exporter.get_finished_spans()
    (workflow,) = _named(finished, "invoke_workflow")
    assert any(e.name == "langgoap.approval_requested" for e in workflow.events)
    refunds = _named(finished, "execute_tool refund")
    assert refunds[-1].attributes["langgoap.action.success"] is True
    assert all(s.end_time is not None for s in refunds)


def test_a_gated_tool_span_records_the_execution_time_not_the_wait(
    driver: Any, spans: Any
) -> None:
    """The span covers the operator's wait; the attribute does not (#233)."""
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)

    def refund(ws: dict[str, Any]) -> dict[str, Any]:
        time.sleep(0.02)
        return {"refunded": True}

    actions = [
        ActionSpec(
            "refund",
            {},
            {"refunded": True},
            require_human_approval=True,
            execute=refund,
        )
    ]
    graph = GoapGraph(
        actions, tracer=tracer, goal={"refunded": True}, checkpointer=InMemorySaver()
    )

    driver.run(graph, [Start({}, thread_id="r")])
    time.sleep(0.3)  # the operator thinks
    driver.run(graph, [Resume(True, thread_id="r")])

    (refund_span,) = [
        s
        for s in _named(exporter.get_finished_spans(), "execute_tool refund")
        if s.attributes.get("langgoap.action.success") is True
    ]
    measured = refund_span.attributes["langgoap.action.duration_ms"]
    span_ms = (refund_span.end_time - refund_span.start_time) / 1e6
    # Lower bounds are 80% of each sleep (20 ms of work, 300 ms of approval):
    # ``time.sleep`` can return a little early on Windows. The upper bound
    # carries the claim that the approval wait is not in the action's duration.
    assert 16.0 <= measured < 300.0
    assert span_ms >= 240.0  # the span itself spans the approval


def test_interleaved_threads_keep_separate_workflows(driver: Any, spans: Any) -> None:
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)
    actions = [
        *_chain(),
        ActionSpec(
            "approve",
            {"done": True},
            {"approved": True},
            require_human_approval=True,
            execute=lambda ws: {"approved": True},
        ),
    ]
    graph = GoapGraph(
        actions, tracer=tracer, goal={"approved": True}, checkpointer=InMemorySaver()
    )

    driver.run(
        graph,
        [
            Start({}, thread_id="a"),  # pauses on the approval
            Start({}, thread_id="b"),
            Resume(True, thread_id="b"),
            Resume(True, thread_id="a"),
        ],
    )

    workflows = _named(exporter.get_finished_spans(), "invoke_workflow")
    by_thread = {w.attributes["gen_ai.conversation.id"]: w for w in workflows}
    assert sorted(by_thread) == ["a", "b"]
    assert len(workflows) == 2
    for thread, workflow in by_thread.items():
        tools = [
            s
            for s in _named(exporter.get_finished_spans(), "execute_tool")
            if s.parent.span_id == workflow.context.span_id
        ]
        assert {s.attributes["gen_ai.conversation.id"] for s in tools} == {thread}
        assert workflow.attributes["langgoap.status"] == "goal_achieved"


def test_close_ends_spans_left_open(spans: Any) -> None:
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)
    tracer.on_plan_start(GOAL, {}, "astar")

    tracer.close()

    names = [s.name for s in exporter.get_finished_spans()]
    assert "plan" in names and "invoke_workflow" in names


def test_a_hook_never_raises(spans: Any) -> None:
    _, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)

    tracer.on_action_complete(object())  # nonsense input
    tracer.on_plan_complete(None, 1.0)  # no open plan


def test_an_in_executor_retry_names_the_exception(driver: Any, spans: Any) -> None:
    exporter, provider = spans

    def down(ws: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("slow")

    actions = [
        ActionSpec(
            "fetch",
            {},
            {"data": True},
            execute=down,
            qos=ActionQos(max_attempts=2, backoff_initial_ms=0, idempotent=True),
        ),
        *_chain()[1:],
    ]
    graph = GoapGraph(actions, tracer=OpenTelemetryTracer(tracer_provider=provider))
    goal = GoalSpec({"done": True}, policy=GoalPolicy(max_replans=1))
    driver.invoke(graph, goal, {})

    first = _named(exporter.get_finished_spans(), "execute_tool fetch")[0]
    assert [e.name for e in first.events] == ["langgoap.retry"]
    assert first.attributes["langgoap.action.retries"] == 1
    assert first.attributes["error.type"] == "TimeoutError"


def test_a_later_failure_is_not_named_after_an_earlier_retry(spans: Any) -> None:
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)
    fetch = _chain()[0]
    tracer.on_plan_start(GOAL, {}, "astar")

    # The first execution retries once on a timeout, then succeeds ...
    tracer.on_action_start(fetch, {})
    tracer.on_action_retry(fetch, 1, TimeoutError("slow"), 0.0)
    tracer.on_action_complete(ActionResult("fetch", True, {}, {"data": True}))
    # ... the next one fails without any retry.
    tracer.on_action_start(fetch, {})
    tracer.on_action_complete(ActionResult("fetch", False, {}, {}, error="refused"))

    first, second = _named(exporter.get_finished_spans(), "execute_tool fetch")
    assert first.attributes["langgoap.action.success"] is True
    assert second.attributes["langgoap.action.retries"] == 0
    # Not the earlier retry's TimeoutError: the record's own failure kind.
    assert second.attributes["error.type"] == "transient"


def test_a_failed_plan_span_records_its_duration(spans: Any) -> None:
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)
    tracer.on_plan_start(GOAL, {}, "astar")

    tracer.on_plan_failed("no_plan", 12.5)

    (plan,) = _named(exporter.get_finished_spans(), "plan")
    assert plan.status.status_code is StatusCode.ERROR
    assert plan.attributes["langgoap.plan.duration_ms"] == 12.5


def test_a_sensor_hook_never_raises_on_odd_updates(spans: Any) -> None:
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)
    tracer.on_plan_start(GOAL, {}, "astar")

    tracer.on_sensor_complete("mixed", {1: "a", "b": 2})  # keys do not sort

    tracer.close()
    (plan,) = _named(exporter.get_finished_spans(), "plan")
    (event,) = [e for e in plan.events if e.name == "langgoap.sensor"]
    assert sorted(event.attributes["keys"]) == ["1", "b"]


def test_concurrent_runs_with_their_own_thread_ids_stay_apart(spans: Any) -> None:
    # Spans are keyed on the graph's thread_id, so concurrent runs on one
    # tracer each need their own (see the OpenTelemetryTracer docstring).
    exporter, provider = spans
    tracer = OpenTelemetryTracer(tracer_provider=provider)
    both_running = threading.Barrier(2, timeout=10)

    def fetch(ws: dict[str, Any]) -> dict[str, Any]:
        both_running.wait()  # the two runs overlap here
        return {"data": True}

    actions = [ActionSpec("fetch", {}, {"data": True}, execute=fetch), *_chain()[1:]]
    graph = GoapGraph(actions, tracer=tracer)
    compiled = graph.compile(checkpointer=InMemorySaver())

    def run(thread: str) -> Any:
        config = {"configurable": {"thread_id": thread}}
        return compiled.invoke(graph.initial_state(GOAL, {}), config)

    with ThreadPoolExecutor(max_workers=2) as pool:
        runs = [pool.submit(run, t) for t in ("a", "b")]
        assert [r.result()["status"] for r in runs] == ["goal_achieved"] * 2

    finished = exporter.get_finished_spans()
    workflows = _named(finished, "invoke_workflow")
    by_thread = {w.attributes["gen_ai.conversation.id"]: w for w in workflows}
    assert sorted(by_thread) == ["a", "b"] and len(workflows) == 2
    for thread, workflow in by_thread.items():
        tools = [
            s.name
            for s in _named(finished, "execute_tool")
            if s.parent.span_id == workflow.context.span_id
        ]
        assert tools == ["execute_tool fetch", "execute_tool report"], thread
        assert workflow.attributes["langgoap.status"] == "goal_achieved"
