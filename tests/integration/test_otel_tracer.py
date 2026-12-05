"""OpenTelemetry spans following the GenAI agent conventions (#147).

``OpenTelemetryTracer`` maps the planning loop onto the GenAI semantic
conventions: a run is an ``invoke_workflow`` span, each planning round a
``plan`` span and each action an ``execute_tool`` span, all ``INTERNAL``,
with the thread id as ``gen_ai.conversation.id``.  Re-plans, retries,
waits and approvals are span events.  Tests read the spans from the SDK's
in-memory exporter.
"""

from __future__ import annotations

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
    ActionSpec,
    GoalPolicy,
    GoalSpec,
    GoapGraph,
    OpenTelemetryTracer,
)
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
    # error.type is the spec's fallback.
    assert failed.attributes["error.type"] == "_OTHER"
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
