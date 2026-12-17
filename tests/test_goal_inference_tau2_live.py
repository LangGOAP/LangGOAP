"""Offline checks for the preregistered live τ² scorer."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from examples.tutorials.tutorial_examples.goal_inference_tau2_live import (
    PREREGISTRATION,
    _changed,
    _lc_messages,
    _observed_trace,
    _recorded_conversation,
    _ReplayError,
    _score,
    _TaskRun,
)
from langgoap.distill import ActionCandidate, Trace, TraceMismatchError
from langgoap.goal_inference import GoalCandidate, GoalReport


def test_preregistration_pins_twenty_distinct_tasks_and_source() -> None:
    prereg = json.loads(PREREGISTRATION.read_text())
    ids = prereg["sampling"]["task_ids"]
    assert len(ids) == len(set(ids)) == 20
    assert prereg["source"]["commit"] == "fc0055dc4e0a316c3f83133267fbd6faaa770992"
    assert prereg["source"]["tasks_blob"] == "e95a9f898b2d1f6568ea8faec78edc3767ce747d"
    assert (
        prereg["source"]["database_blob"] == "4d67b03b2d39ade5a7ab6facb2edd7ab3e013d48"
    )
    assert prereg["sampling"]["state_changing_reference_tasks"] == 15
    assert prereg["sampling"]["no_change_or_handoff_reference_tasks"] == 5


def test_amendment_names_the_data_families_before_any_valid_run() -> None:
    prereg = json.loads(PREREGISTRATION.read_text())
    (amendment,) = prereg["amendments"]
    assert amendment["date"] == "2026-12-15"
    assert prereg["acceptance"]["excluded_data_families"] == [
        "order_address",
        "order_items",
        "order_payment_history",
        "user_address",
    ]
    # The task sample, the bars and the other rules are unchanged.
    assert prereg["acceptance"]["precision_min"] == 0.9
    assert prereg["acceptance"]["recall_min"] == 0.9
    assert len(prereg["sampling"]["task_ids"]) == 20


def test_data_family_changes_leave_recall_but_stay_reported() -> None:
    run = _TaskRun(
        task_id="cancel",
        reference={
            "order_status[#1]": "cancelled",
            "order_payment_history[#1]": "[refund]",
            "user_payment_methods[u]": "{gift card: 10}",
        },
        observed={},
        executed={},
        trace=Trace({}, (), {}),
        status="completed",
        error=None,
        cost_usd=0.0,
        user_cost_usd=0.0,
        tau2_reward=1.0,
    )
    goal = GoalCandidate(
        conditions={"order_status[#1]": "cancelled"}, support=(0,), plannable=1.0
    )

    aggregate, (row,) = _score(
        [run], GoalReport((goal,), (), ()), data_families={"order_payment_history"}
    )

    # A family not named stays scored, even when it is missed.
    assert (aggregate["hits"], aggregate["reference_target_count"]) == (1, 2)
    assert aggregate["recall"] == 0.5
    assert aggregate["reference_data_target_count"] == 1
    assert row["reference_target_data"] == {"order_payment_history[#1]": "[refund]"}
    # The registered metric over every reference fact is still reported.
    assert aggregate["all_reference_recall"] == 1 / 3
    assert aggregate["all_reference_target_count"] == 3


def test_unscoreable_reference_facts_stay_in_the_recall_denominator() -> None:
    runs = [
        _TaskRun(
            task_id="first",
            reference={"order_status[#1]": "cancelled", "order_reason[#1]": "done"},
            observed={},
            executed={"order_status[#1]": "cancelled", "order_reason[#1]": "done"},
            trace=Trace({}, (), {}),
            status="completed",
            error=None,
            cost_usd=0.0,
            user_cost_usd=0.0,
            tau2_reward=1.0,
        ),
        _TaskRun(
            task_id="unscoreable",
            reference={"order_status[#2]": "cancelled"},
            observed={},
            executed={},
            trace=Trace({}, (), {}, error="no trace"),
            status="unscoreable",
            error="no trace",
            cost_usd=0.0,
            user_cost_usd=0.0,
            tau2_reward=None,
        ),
    ]
    goal = GoalCandidate(
        conditions={"order_status[#1]": "cancelled", "order_reason[#1]": "done"},
        support=(0,),
        plannable=1.0,
    )

    aggregate, _ = _score(runs, GoalReport((goal,), (), ()))

    assert aggregate["hits"] == 2
    assert aggregate["reference_target_count"] == 3
    assert aggregate["recall"] == 2 / 3
    assert aggregate["unscoreable_task_ids"] == ["unscoreable"]


def test_inferred_goal_on_no_change_task_fails_acceptance() -> None:
    run = _TaskRun(
        task_id="no-change",
        reference={},
        observed={},
        executed={},
        trace=Trace({}, (), {}),
        status="completed",
        error=None,
        cost_usd=0.0,
        user_cost_usd=0.0,
        tau2_reward=1.0,
    )
    goal = GoalCandidate(conditions={"order_status[#1]": "cancelled"}, support=(0,))

    aggregate, _ = _score([run], GoalReport((goal,), (), ()))

    assert aggregate["no_change_goal_task_ids"] == ["no-change"]
    assert aggregate["pass"] is False


def test_reference_fields_missing_from_catalog_remain_visible() -> None:
    run = _TaskRun(
        task_id="refund",
        reference={"order_status[#1]": "returned", "payment_history[#1]": "refund"},
        observed={},
        executed={},
        trace=Trace({}, (), {}),
        status="completed",
        error=None,
        cost_usd=0.0,
        user_cost_usd=0.0,
        tau2_reward=1.0,
    )
    catalog = [ActionCandidate("return_order", {}, {"order_status[#1]": "returned"})]

    _, rows = _score([run], GoalReport((), (), ()), catalog)

    assert rows[0]["reference_target_outside_catalog"] == {
        "payment_history[#1]": "refund"
    }


def test_state_deletions_are_counted_as_reference_changes() -> None:
    assert _changed({"order_note[#1]": "old"}, {}) == {"order_note[#1]": None}


def test_incomplete_twenty_task_run_cannot_pass_with_high_point_scores() -> None:
    runs = [
        _TaskRun(
            task_id=str(index),
            reference={f"order_status[#{index}]": "cancelled"},
            observed={},
            executed={},
            trace=(
                Trace({}, (), {}, error="run failed")
                if index == 19
                else Trace({}, (), {})
            ),
            status="unscoreable" if index == 19 else "completed",
            error="run failed" if index == 19 else None,
            cost_usd=0.0,
            user_cost_usd=0.0,
            tau2_reward=None,
        )
        for index in range(20)
    ]
    goals = tuple(
        GoalCandidate(
            conditions={f"order_status[#{index}]": "cancelled"},
            support=(index,),
            plannable=1.0,
        )
        for index in range(19)
    )

    aggregate, _ = _score(runs, GoalReport(goals, (), ()))

    assert aggregate["precision"] == 1.0
    assert aggregate["recall"] == 0.95
    assert aggregate["scoreable_task_count"] == 19
    assert aggregate["pass"] is False


@dataclass
class _Call:
    """The fields of a τ² ``ToolCall`` the harness reads."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class _Said:
    content: str | None = None
    tool_calls: list[_Call] | None = None


class _UserSaid(_Said):
    pass


class _SystemSaid(_Said):
    pass


@dataclass
class _Returned:
    id: str
    content: str
    error: bool = False


@dataclass
class _ReturnedMany:
    tool_messages: list[_Returned] = field(default_factory=list)


@pytest.fixture
def tau2_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stand in for τ²'s message classes; τ² is installed only for live runs."""
    module = ModuleType("tau2.data_model.message")
    for name, cls in {
        "AssistantMessage": _Said,
        "UserMessage": _UserSaid,
        "SystemMessage": _SystemSaid,
        "ToolMessage": _Returned,
        "MultiToolMessage": _ReturnedMany,
    }.items():
        setattr(module, name, cls)
    monkeypatch.setitem(sys.modules, "tau2", ModuleType("tau2"))
    monkeypatch.setitem(sys.modules, "tau2.data_model", ModuleType("tau2.data_model"))
    monkeypatch.setitem(sys.modules, "tau2.data_model.message", module)


def _conversation() -> list[Any]:
    order = {"order_id": "#1", "status": "pending"}
    other = {"order_id": "#2", "status": "delivered"}
    cancelled = {**order, "status": "cancelled", "cancel_reason": "no longer needed"}
    return [
        _UserSaid("yes"),
        _Said(
            tool_calls=[
                _Call("c0", "get_order_details", {"order_id": "#1"}),
                _Call("c1", "get_order_details", {"order_id": "#2"}),
            ]
        ),
        _ReturnedMany(
            [_Returned("c0", json.dumps(order)), _Returned("c1", json.dumps(other))]
        ),
        _Said("Cancel it?"),
        _UserSaid("yes"),
        _Said(tool_calls=[_Call("c2", "cancel_pending_order", {"order_id": "#1"})]),
        _Returned("c2", json.dumps(cancelled)),
        _Said("Done."),
    ]


@pytest.mark.usefixtures("tau2_messages")
def test_every_tool_call_of_a_conversation_is_observed() -> None:
    trace = _observed_trace(_conversation())
    assert [step.node for step in trace.steps] == [
        "get_order_details",
        "get_order_details",
        "cancel_pending_order",
    ]
    assert trace.final["order_status[#1]"] == "cancelled"
    assert trace.final["order_cancel_reason[#1]"] == "no longer needed"
    assert trace.final["order_status[#2]"] == "delivered"


@pytest.mark.usefixtures("tau2_messages")
def test_a_trace_reader_that_loses_calls_stops_the_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The live run of #322 read a trace that had lost most of the agent's
    calls and scored it.  The harness now checks the trace against the
    conversation it ran, so a reader that loses calls stops it (#341)."""
    import langgoap.distill as distill

    def text_only(message: Any) -> Any:  # the reader as it was before #322
        return (message.type, json.dumps(message.content, default=repr))

    monkeypatch.setattr(distill._Message, "key", property(text_only))
    with pytest.raises(TraceMismatchError, match="cancel_pending_order"):
        _observed_trace(_conversation())


@pytest.mark.usefixtures("tau2_messages")
def test_messages_have_unique_ids_that_stay_put_as_the_conversation_grows() -> None:
    conversation = _conversation()
    ids = [m.id for m in _lc_messages(conversation)]
    assert None not in ids and len(set(ids)) == len(ids) == 9
    assert [m.id for m in _lc_messages(conversation[:5])] == ids[:6]


class ModelResponse:
    """Stands in for LiteLLM's response class."""

    def __init__(self, **fields: Any) -> None:
        self.fields = fields

    def model_dump(self) -> dict[str, Any]:
        return self.fields


@pytest.fixture
def simulator(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """τ²'s LLM module: it holds its own reference to LiteLLM's ``completion``."""
    pytest.importorskip("llmtivo")
    litellm = ModuleType("litellm")
    setattr(litellm, "ModelResponse", ModelResponse)
    monkeypatch.setitem(sys.modules, "litellm", litellm)

    llm_utils = ModuleType("tau2.utils.llm_utils")

    def completion(*, model: str, messages: list[dict[str, str]]) -> ModelResponse:
        return ModelResponse(answer=f"user says: {messages[-1]['content']}")

    setattr(llm_utils, "completion", completion)
    utils = ModuleType("tau2.utils")
    setattr(utils, "llm_utils", llm_utils)
    monkeypatch.setitem(sys.modules, "tau2", ModuleType("tau2"))
    monkeypatch.setitem(sys.modules, "tau2.utils", utils)
    monkeypatch.setitem(sys.modules, "tau2.utils.llm_utils", llm_utils)
    return llm_utils


def _talk(simulator: ModuleType, agent_says: str, text: str = "hi") -> tuple[str, str]:
    """One exchange: the simulated user speaks, the agent answers."""
    from langchain_core.language_models import FakeListChatModel

    said = simulator.completion(
        model="user", messages=[{"role": "user", "content": text}]
    ).fields["answer"]
    return said, str(FakeListChatModel(responses=[agent_says]).invoke(said).content)


def test_a_recorded_conversation_replays_both_sides(
    simulator: ModuleType, tmp_path: Path
) -> None:
    with _recorded_conversation(tmp_path, "7", replay=False):
        recorded = _talk(simulator, "live answer")
    assert recorded == ("user says: hi", "live answer")
    assert (tmp_path / "task-7.jsonl.zst").is_file()

    def unreachable(**_: Any) -> None:
        raise AssertionError("the simulator was called during a replay")

    setattr(simulator, "completion", unreachable)
    with _recorded_conversation(tmp_path, "7", replay=True):
        assert _talk(simulator, "a different answer") == recorded


def test_a_conversation_that_fails_partway_is_kept(
    simulator: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="crash"):
        with _recorded_conversation(tmp_path, "7", replay=False):
            recorded = _talk(simulator, "live answer")
            raise RuntimeError("crash")
    with _recorded_conversation(tmp_path, "7", replay=True):
        assert _talk(simulator, "a different answer") == recorded


def test_a_replay_that_leaves_the_recording_is_an_error_even_if_swallowed(
    simulator: ModuleType, tmp_path: Path
) -> None:
    with _recorded_conversation(tmp_path, "7", replay=False):
        _talk(simulator, "live answer")
    # The harness turns a task's exceptions into an unscoreable task.
    with pytest.raises(_ReplayError, match="task 7 .*recording"):
        with _recorded_conversation(tmp_path, "7", replay=True):
            try:
                _talk(simulator, "live answer", text="something else")
            except Exception:
                pass
    with pytest.raises(_ReplayError, match="task 7 .*recording"):
        with _recorded_conversation(tmp_path, "7", replay=True):
            pass  # asks nothing, so the recording is not used up


def test_a_replay_that_leaves_the_recording_is_not_the_tasks_own_failure(
    simulator: ModuleType, tmp_path: Path
) -> None:
    with _recorded_conversation(tmp_path, "7", replay=False):
        _talk(simulator, "live answer")
    with pytest.raises(_ReplayError, match="task 7 .*recording"):
        with _recorded_conversation(tmp_path, "7", replay=True):
            _talk(simulator, "live answer", text="something else")


def test_a_replay_fails_the_way_the_recorded_run_did(
    simulator: ModuleType, tmp_path: Path
) -> None:
    for replay in (False, True):
        with pytest.raises(ValueError, match="out of steps"):
            with _recorded_conversation(tmp_path, "7", replay=replay):
                _talk(simulator, "live answer")
                raise ValueError("out of steps")


def test_a_replay_without_a_recording_is_an_error(
    simulator: ModuleType, tmp_path: Path
) -> None:
    with pytest.raises(_ReplayError, match="task 7"):
        with _recorded_conversation(tmp_path, "7", replay=True):
            pass
