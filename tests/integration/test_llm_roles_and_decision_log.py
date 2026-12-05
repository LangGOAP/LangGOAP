"""Model calls by role, and a log of planning decisions (#167).

LangGOAP's claim is that the planner makes no *decision* model calls: models
are used for perception (reading the world) and language (writing for
people), while the plan comes from search.  ``CostAccumulator`` now splits
its totals by role so that claim is measurable in any application:

* an action declares ``metadata={"llm_role": ...}`` and every model call
  made while it runs is attributed to that role;
* a single call can say otherwise with ``config={"metadata": {"llm_role": ...}}``;
* ``GoalInterpreter`` counts as ``decision``;
* anything else is ``unattributed``.

``DecisionLogTracer`` writes one structured record per plan and re-plan.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.callbacks import CostAccumulator, llm_role
from langgoap.interpreter import GoalInterpreter
from langgoap.tracing import DecisionLogTracer
from tests.parity import Start


class _Model(GenericFakeChatModel):
    """A LangChain chat model that reports token usage on every reply."""


def _model(n: int = 20) -> _Model:
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    return _Model(
        messages=iter([AIMessage("ok", usage_metadata=usage) for _ in range(n)])
    )


def _actions(model: _Model, totals: dict[str, Any]) -> list[ActionSpec]:
    acc = CostAccumulator(totals)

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
        # One call inside a language action that is really perception.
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
    ]


GOAL = GoalSpec({"notified": True})


def test_calls_are_split_by_the_role_their_action_declares(driver: Any) -> None:
    totals: dict[str, Any] = {}
    result = driver.invoke(GoapGraph(_actions(_model(), totals)), GOAL, {})

    assert result.status == "goal_achieved"
    by_role = totals["llm_calls_by_role"]
    assert {role: v["calls"] for role, v in by_role.items()} == {
        "perception": 3,
        "language": 1,
    }
    assert by_role["perception"]["tokens"] == 45
    assert totals["llm_call_count"] == 4
    assert "decision" not in by_role


def test_a_call_outside_any_role_is_unattributed() -> None:
    totals: dict[str, Any] = {}
    _model().invoke("hello", config={"callbacks": [CostAccumulator(totals)]})

    assert totals["llm_calls_by_role"]["unattributed"]["calls"] == 1


def test_the_context_manager_and_a_default_role() -> None:
    totals: dict[str, Any] = {}
    model = _model()
    with llm_role("language"):
        model.invoke("a", config={"callbacks": [CostAccumulator(totals)]})
    model.invoke(
        "b", config={"callbacks": [CostAccumulator(totals, default_role="perception")]}
    )

    by_role = totals["llm_calls_by_role"]
    assert by_role["language"]["calls"] == 1
    assert by_role["perception"]["calls"] == 1


class _StructuredModel(_Model):
    """A chat model whose structured output parses its own reply, so the
    interpreter's call goes through LangChain's callback machinery."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
        return self | RunnableLambda(
            lambda message: schema(conditions={"notified": True}, reasoning="ok")
        )


def test_the_goal_interpreter_counts_as_decision(driver: Any) -> None:
    totals: dict[str, Any] = {}
    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    model = _StructuredModel(
        messages=iter([AIMessage("{}", usage_metadata=usage)] * 2),
        callbacks=[CostAccumulator(totals)],
    )
    interpreter = GoalInterpreter(model, [], structured_output_kwargs={})

    with llm_role("perception"):  # the interpreter's own role wins inside it
        if driver.name == "sync":
            interpreter.interpret_raw("tell the customer")
        else:
            asyncio.run(interpreter.ainterpret_raw("tell the customer"))

    assert totals["llm_calls_by_role"] == {
        "decision": {"calls": 1, "tokens": 15, "cost_usd": 0.0}
    }


def test_the_summary_shows_calls_by_role(driver: Any) -> None:
    # The usual wiring: each action binds an accumulator to its world state,
    # so the totals travel with the run and reach the result.
    model = _model()

    def read_note(ws: dict[str, Any]) -> dict[str, Any]:
        for prompt in ("classify", "substitutes", "check"):
            model.invoke(prompt, config={"callbacks": [CostAccumulator(ws)]})
        return {"notified": True}

    actions = [
        ActionSpec(
            "read_note",
            {},
            {"notified": True},
            execute=read_note,
            metadata={"llm_role": "perception"},
        )
    ]

    text = driver.invoke(GoapGraph(actions), GOAL, {}).summary()

    assert "Model calls by role:" in text
    assert "  decision: 0 call(s)\n" in text
    assert "  perception: 3 call(s), 45 tokens" in text


# -- DecisionLogTracer --------------------------------------------------------


def _flaky_actions() -> list[ActionSpec]:
    calls: list[int] = []

    def fetch(ws: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("down")
        return {"data": True}

    return [
        ActionSpec("fetch", {}, {"data": True}, execute=fetch, max_retries=1),
        ActionSpec(
            "report", {"data": True}, {"done": True}, execute=lambda ws: {"done": True}
        ),
    ]


def test_one_record_per_plan_and_replan(driver: Any, tmp_path: Path) -> None:
    log = tmp_path / "decisions.jsonl"
    tracer = DecisionLogTracer(path=log)
    graph = GoapGraph(
        _flaky_actions(),
        tracer=tracer,
        goal={"done": True},
        checkpointer=InMemorySaver(),
    )

    driver.run(graph, [Start({}, thread_id="order-7")])

    records = [json.loads(line) for line in log.read_text().splitlines()]
    assert records == tracer.records
    first, second = records
    assert first["event"] == "plan"
    assert first["thread_id"] == "order-7"
    assert first["actions"] == ["fetch", "report"]
    assert first["previous_actions"] is None
    assert first["cost"] == 2.0
    assert first["duration_ms"] >= 0
    assert second["event"] == "replan"
    assert second["kind"] == "failure"
    assert second["reason"]
    assert second["previous_actions"] == ["fetch", "report"]
    assert second["actions"] == ["fetch", "report"]
    assert second["seq"] == first["seq"] + 1


def test_records_go_to_a_store_namespace(driver: Any) -> None:
    store = InMemoryStore()
    tracer = DecisionLogTracer(store=store, namespace=("audit", "plans"))
    graph = GoapGraph(
        _flaky_actions(),
        tracer=tracer,
        goal={"done": True},
        checkpointer=InMemorySaver(),
    )

    driver.run(graph, [Start({}, thread_id="t1")])

    items = store.search(("audit", "plans", "t1"))
    assert sorted(i.value["event"] for i in items) == ["plan", "replan"]


def test_no_plan_is_a_decision_too(driver: Any) -> None:
    tracer = DecisionLogTracer()
    driver.invoke(GoapGraph(_flaky_actions(), tracer=tracer), GoalSpec({"x": 1}), {})

    (record,) = tracer.records
    assert record["event"] == "no_plan"
    assert record["actions"] is None
    assert record["reason"] == "no_plan"


def test_threads_keep_their_own_previous_plan(driver: Any) -> None:
    tracer = DecisionLogTracer()
    actions = [
        ActionSpec("seed", {}, {"data": True}, execute=lambda ws: {"data": True}),
        ActionSpec(
            "report",
            {"data": True},
            {"done": True},
            require_human_approval=True,
            execute=lambda ws: {"done": True},
        ),
    ]
    graph = GoapGraph(
        actions, tracer=tracer, goal={"done": True}, checkpointer=InMemorySaver()
    )

    # Thread a is paused on the approval, with a plan, when b plans.
    driver.run(graph, [Start({}, thread_id="a"), Start({}, thread_id="b")])

    assert [(r["thread_id"], r["previous_actions"]) for r in tracer.records] == [
        ("a", None),
        ("b", None),
    ]


def test_roles_hold_under_the_parallel_executor(driver: Any) -> None:
    totals: dict[str, Any] = {}
    graph = GoapGraph(_actions(_model(), totals), executor="parallel")

    assert driver.invoke(graph, GOAL, {}).status == "goal_achieved"
    assert {r: v["calls"] for r, v in totals["llm_calls_by_role"].items()} == {
        "perception": 3,
        "language": 1,
    }


def test_calls_from_actions_in_the_same_parallel_wave_are_all_counted(
    driver: Any,
) -> None:
    # Neither action depends on the other, so both run in one wave and
    # their model calls reach the shared accumulator concurrently.
    totals: dict[str, Any] = {}
    acc = CostAccumulator(totals)
    calls = 25

    def caller(flag: str) -> tuple[Any, Any]:
        def run(ws: dict[str, Any]) -> dict[str, Any]:
            model = _model(calls)
            for _ in range(calls):
                model.invoke("x", config={"callbacks": [acc]})
            return {flag: True}

        async def arun(ws: dict[str, Any]) -> dict[str, Any]:
            model = _model(calls)
            for _ in range(calls):
                await model.ainvoke("x", config={"callbacks": [acc]})
            return {flag: True}

        return run, arun

    read, aread = caller("read")
    write, awrite = caller("written")
    actions = [
        ActionSpec(
            "read",
            {},
            {"read": True},
            execute=read,
            aexecute=aread,
            metadata={"llm_role": "perception"},
        ),
        ActionSpec(
            "write",
            {},
            {"written": True},
            execute=write,
            aexecute=awrite,
            metadata={"llm_role": "language"},
        ),
    ]
    graph = GoapGraph(actions, executor="parallel")
    result = driver.invoke(graph, GoalSpec({"read": True, "written": True}), {})

    assert result.status == "goal_achieved"
    assert {r: v["calls"] for r, v in totals["llm_calls_by_role"].items()} == {
        "perception": calls,
        "language": calls,
    }
    assert totals["llm_call_count"] == 2 * calls
    assert totals["total_tokens"] == 2 * calls * 15


def test_concurrent_callbacks_on_one_accumulator_lose_no_update() -> None:
    import sys
    import threading

    from langchain_core.outputs import ChatGeneration, LLMResult

    usage = {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
    response = LLMResult(
        generations=[[ChatGeneration(message=AIMessage("ok", usage_metadata=usage))]]
    )
    totals: dict[str, Any] = {}
    acc = CostAccumulator(totals, default_input_price=0.001)
    threads, per_thread = 8, 2000
    barrier = threading.Barrier(threads)

    def worker(i: int) -> None:
        with llm_role("perception" if i % 2 else "language"):
            barrier.wait()
            for _ in range(per_thread):
                acc.on_llm_end(response)

    # Switch threads as often as possible so an unlocked read-modify-write
    # of the totals interleaves.
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        pool = [threading.Thread(target=worker, args=(i,)) for i in range(threads)]
        for t in pool:
            t.start()
        for t in pool:
            t.join()
    finally:
        sys.setswitchinterval(interval)

    total = threads * per_thread
    assert totals["llm_call_count"] == total
    assert totals["total_tokens"] == total * 15
    by_role = totals["llm_calls_by_role"]
    assert by_role["perception"]["calls"] == total // 2
    assert by_role["language"]["calls"] == total // 2


def test_an_empty_role_in_run_metadata_falls_back_like_the_context_manager() -> None:
    totals: dict[str, Any] = {}
    acc = CostAccumulator(totals, default_role="perception")
    model = _model()
    model.invoke("a", config={"callbacks": [acc], "metadata": {"llm_role": ""}})
    with llm_role(""):
        model.invoke("b", config={"callbacks": [acc]})

    assert {r: v["calls"] for r, v in totals["llm_calls_by_role"].items()} == {
        "perception": 2
    }
