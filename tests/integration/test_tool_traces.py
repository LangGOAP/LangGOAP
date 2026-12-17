"""Tool-level traces and actions for ReAct agents (#269).

A ReAct agent has two nodes, ``agent`` and ``tools``, and a ``messages``
list for state, so node-level distillation finds nothing to plan with.
``tool_steps`` reads such a trace as the tool calls in its messages, and
``distill_tool_actions`` turns them into one candidate per tool with the
evidence a reviewer needs: outcome classes, result shapes and data
dependencies found by matching argument values against earlier results.

The subject is a ``create_react_agent`` over six of τ²-bench's retail
tools (``tutorial_examples.retail_support``), running scenarios written
from τ²-bench retail tasks 13, 69, 66 and 11.  Its gpt-4o-mini calls were
recorded once and are replayed from a cassette, so every expectation below
is what the real model did.  The same traces are then read back from
LangSmith runs and from OpenTelemetry spans (#268), and must give the same
tool steps.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from tutorial_examples.retail_support import (
    SCENARIOS,
    CassetteMiss,
    build_support_agent,
    load_db,
    replay_model,
    retail_tools,
    run_scenario,
)

from langgoap.distill import (
    RESPOND,
    ActionCandidate,
    Trace,
    TraceMismatchError,
    check_tool_steps,
    distill_tool_actions,
    record_trace,
    render_catalog,
    tool_steps,
    traces_from_langsmith,
    traces_from_otel,
)
from tests.integration.test_trace_import import FakeLangSmith, _collect
from tests.integration.test_trace_import_otel import CONVENTIONS, Exporter


def _record(name: str) -> list[Trace]:
    agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
    return run_scenario(agent, name, run=record_trace)


@pytest.fixture(scope="module")
def traces() -> dict[str, list[Trace]]:
    """One trace per user turn, per scenario."""
    return {name: _record(name) for name in SCENARIOS}


def _all(traces: dict[str, list[Trace]]) -> list[Trace]:
    return [t for name in SCENARIOS for t in traces[name]]


def _calls(trace: Trace) -> list[tuple[str, dict[str, Any], int, int]]:
    return [(s.tool, dict(s.args), s.superstep, s.turn) for s in tool_steps(trace)]


# ---------------------------------------------------------------------------
# Tool steps
# ---------------------------------------------------------------------------


class TestToolSteps:
    def test_the_cassette_replays_the_recorded_agent(self) -> None:
        agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "t"}}
        with pytest.raises(CassetteMiss):
            agent.invoke({"messages": [HumanMessage("Something new")]}, config)

    def test_each_call_is_a_step_in_the_order_the_model_made_it(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        first, second = traces["cancel_luggage"]
        assert _calls(first) == [
            ("find_user_id_by_email", {"email": "aarav.lee1982@example.com"}, 0, 0),
            (
                "find_user_id_by_name_zip",
                {"first_name": "Aarav", "last_name": "Lee", "zip": "85025"},
                1,
                0,
            ),
            ("get_user_details", {"user_id": "aarav_lee_1982"}, 2, 0),
            ("get_order_details", {"order_id": "#W3361211"}, 3, 0),
            ("get_order_details", {"order_id": "#W3586556"}, 3, 0),
            (RESPOND, {}, 4, 0),
        ]
        # The second turn continues the thread: its own calls only, with
        # supersteps and turns counted over the whole conversation.
        assert _calls(second) == [
            (
                "cancel_pending_order",
                {"order_id": "#W3361211", "reason": "ordered by mistake"},
                5,
                1,
            ),
            (RESPOND, {}, 6, 1),
        ]

    def test_parallel_calls_share_a_superstep_and_a_position(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        steps = tool_steps(traces["cancel_laptop"][0])
        lookups = [s for s in steps if s.tool == "get_order_details"]
        assert [s.args["order_id"] for s in lookups] == [
            "#W2417020",
            "#W5605613",
            "#W3614011",
        ]
        assert len({(s.superstep, s.position) for s in lookups}) == 1
        assert len({s.call_id for s in lookups}) == 3

    def test_a_result_is_the_parsed_tool_output(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        steps = tool_steps(traces["return_mouse"][0])
        user = next(s for s in steps if s.tool == "get_user_details")
        assert user.error is None
        assert user.result["orders"] == ["#W5490111", "#W7387996"]
        found = next(s for s in steps if s.tool == "find_user_id_by_email")
        assert found.result == "mia_garcia_4516"

    def test_a_tool_error_is_an_outcome_with_a_kind(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        failed = tool_steps(traces["cancel_luggage"][0])[0]
        assert failed.error == "ValueError: User not found"
        assert failed.error_kind == "not_found"
        assert failed.result is None

    def test_the_final_answer_is_a_respond_step(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        answer = tool_steps(traces["cancel_laptop"][1])[-1]
        assert answer.tool == RESPOND
        assert "#W2417020" in answer.result
        assert answer.call_id is None

    def test_respond_steps_can_be_left_out(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        steps = tool_steps(traces["order_status"][0], respond=None)
        assert RESPOND not in {s.tool for s in steps}


# ---------------------------------------------------------------------------
# Argument provenance
# ---------------------------------------------------------------------------


def _sources(trace: Trace, tool: str) -> set[tuple[str, str, str | None]]:
    step = next(s for s in tool_steps(trace) if s.tool == tool)
    return {(src.argument, src.source, src.field) for src in step.sources}


class TestArgumentSources:
    def test_values_the_user_gave(self, traces: dict[str, list[Trace]]) -> None:
        first, second = traces["cancel_luggage"]
        assert _sources(first, "find_user_id_by_email") == {("email", "user", None)}
        # The zip is specific enough to match; names are not.
        assert _sources(first, "find_user_id_by_name_zip") == {("zip", "user", None)}
        assert ("reason", "user", None) in _sources(second, "cancel_pending_order")

    def test_values_an_earlier_tool_returned(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        first, second = traces["cancel_luggage"]
        assert _sources(first, "get_user_details") == {
            ("user_id", "find_user_id_by_name_zip", None)
        }
        assert _sources(first, "get_order_details") == {
            ("order_id", "get_user_details", "orders[]")
        }
        # A result from an earlier turn of the thread is a source too.
        assert _sources(second, "cancel_pending_order") == {
            ("order_id", "get_user_details", "orders[]"),
            ("order_id", "get_order_details", "order_id"),
            ("reason", "user", None),
        }

    def test_a_failed_call_is_no_source(self, traces: dict[str, list[Trace]]) -> None:
        first, _ = traces["cancel_luggage"]
        sources = {src.source for s in tool_steps(first) for src in s.sources}
        assert "find_user_id_by_email" not in sources

    def test_list_arguments_match_element_by_element(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        _, second = traces["return_mouse"]
        assert _sources(second, "return_delivered_order_items") == {
            ("order_id", "get_user_details", "orders[]"),
            ("order_id", "get_order_details", "order_id"),
            ("item_ids[]", "get_order_details", "items[].item_id"),
            ("item_ids[]", "get_order_details", "fulfillments[].item_ids[]"),
            (
                "payment_method_id",
                "get_user_details",
                "payment_methods.paypal_9497703.id",
            ),
            (
                "payment_method_id",
                "get_order_details",
                "payment_history[].payment_method_id",
            ),
        }


# ---------------------------------------------------------------------------
# Candidates
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def candidates(traces: dict[str, list[Trace]]) -> dict[str, ActionCandidate]:
    found = distill_tool_actions(_all(traces), tools=retail_tools(load_db()))
    return {c.name: c for c in found}


class TestToolCandidates:
    def test_one_candidate_per_tool_and_one_for_responding(
        self, candidates: dict[str, ActionCandidate]
    ) -> None:
        assert list(candidates) == [
            "find_user_id_by_email",
            "get_user_details",
            "get_order_details",
            RESPOND,
            "return_delivered_order_items",
            "find_user_id_by_name_zip",
            "cancel_pending_order",
        ]
        assert candidates["get_order_details"].observations == 9
        assert candidates[RESPOND].observations == 7

    def test_outcomes_and_errors_are_counted(
        self, candidates: dict[str, ActionCandidate]
    ) -> None:
        evidence = candidates["find_user_id_by_email"].tool
        assert evidence is not None
        assert evidence.outcomes == {"ok": 2, "not_found": 1}
        assert evidence.errors == {"ValueError: User not found": 1}

    def test_result_shapes(self, candidates: dict[str, ActionCandidate]) -> None:
        email = candidates["find_user_id_by_email"].tool
        cancel = candidates["cancel_pending_order"].tool
        assert email is not None and cancel is not None
        assert email.result_shapes == {"text": 2}
        (shape,) = cancel.result_shapes
        assert "cancel_reason" in shape and "status" in shape

    def test_data_dependencies(self, candidates: dict[str, ActionCandidate]) -> None:
        def deps(tool: str) -> dict[tuple[str, str], tuple[int, int]]:
            evidence = candidates[tool].tool
            assert evidence is not None
            return {
                (d.argument, d.source): (d.observed, d.calls)
                for d in evidence.dependencies
            }

        # Every order lookup used an id an earlier get_user_details returned.
        assert deps("get_order_details") == {("order_id", "get_user_details"): (9, 9)}
        # The user id came from whichever lookup found it.
        assert deps("get_user_details") == {
            ("user_id", "find_user_id_by_email"): (2, 4),
            ("user_id", "find_user_id_by_name_zip"): (2, 4),
        }
        cancel = deps("cancel_pending_order")
        assert cancel[("order_id", "get_order_details")] == (2, 2)
        assert cancel[("order_id", "get_user_details")] == (2, 2)
        evidence = candidates["get_order_details"].tool
        assert evidence is not None
        assert all(d.always for d in evidence.dependencies)

    def test_the_tool_contract_comes_from_the_tool(
        self, candidates: dict[str, ActionCandidate]
    ) -> None:
        evidence = candidates["cancel_pending_order"].tool
        assert evidence is not None
        assert evidence.description is not None
        assert evidence.description.startswith("Cancel a pending order.")
        assert evidence.args_schema is not None
        assert set(evidence.args_schema["properties"]) == {"order_id", "reason"}
        assert evidence.arguments == ("order_id", "reason")

    def test_without_tools_the_evidence_stands_alone(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        candidate, *_ = distill_tool_actions(_all(traces))
        assert candidate.tool is not None
        assert candidate.tool.description is None
        assert candidate.tool.args_schema is None
        assert candidate.tool.arguments == ("email",)

    def test_the_catalog_shows_contract_and_evidence(
        self, candidates: dict[str, ActionCandidate]
    ) -> None:
        source = render_catalog(list(candidates.values()))
        assert "Cancel a pending order." in source
        assert "order_id: string - The order id" in source
        assert "outcomes: ok 2, not_found 1" in source
        assert "order_id <- get_user_details.orders[] (9/9)" in source
        assert "name='cancel_pending_order'" in source
        namespace: dict[str, Any] = {}
        exec(compile(source, "catalog", "exec"), namespace)
        assert len(namespace["ACTIONS"]) == len(candidates)


# ---------------------------------------------------------------------------
# The same steps from telemetry (#268)
# ---------------------------------------------------------------------------


def _turns(name: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    config = {"configurable": {"thread_id": name}}
    return [({"messages": [HumanMessage(text)]}, config) for text in SCENARIOS[name]]


def _same_message_counts(imported: list[Trace], recorded: list[Trace]) -> None:
    def counts(trace: Trace) -> list[tuple[str, int]]:
        return [(s.node, len(s.before.get("messages", []))) for s in trace.steps]

    assert [counts(t) for t in imported] == [counts(t) for t in recorded]
    # Some step ran as Send tasks only (the parallel lookups).
    assert any(n == "tools" and k > 2 for t in imported for n, k in counts(t))


class TestFromTelemetry:
    def test_langsmith_runs_give_the_same_tool_steps(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        roots = []
        for name in SCENARIOS:
            agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
            roots += [_collect(agent, turn, config) for turn, config in _turns(name)]
        imported = traces_from_langsmith(FakeLangSmith("support", roots), "support")
        recorded = _all(traces)
        assert [tool_steps(t) for t in imported] == [tool_steps(t) for t in recorded]
        assert [c.tool for c in distill_tool_actions(imported)] == [
            c.tool for c in distill_tool_actions(recorded)
        ]

    @CONVENTIONS
    def test_otel_spans_give_the_same_tool_steps(
        self, export: Exporter, traces: dict[str, list[Trace]]
    ) -> None:
        spans = []
        for name in SCENARIOS:
            agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
            spans += export(agent, _turns(name))
        imported = traces_from_otel(spans)
        recorded = _all(traces)
        assert [tool_steps(t) for t in imported] == [tool_steps(t) for t in recorded]

    def test_parallel_tool_calls_see_the_whole_conversation(
        self, traces: dict[str, list[Trace]]
    ) -> None:
        """The tools step after a parallel tool call is a superstep of Send
        tasks only; its before is rebuilt with the messages reducer (#283)."""
        agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
        roots = [_collect(agent, t, c) for t, c in _turns("cancel_laptop")]
        imported = traces_from_langsmith(
            FakeLangSmith("s", roots), "s", keys=("messages",)
        )
        _same_message_counts(imported, traces["cancel_laptop"])

    @CONVENTIONS
    def test_otel_parallel_tool_calls_see_the_whole_conversation(
        self, export: Exporter, traces: dict[str, list[Trace]]
    ) -> None:
        agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
        imported = traces_from_otel(
            export(agent, _turns("cancel_laptop")), keys=("messages",)
        )
        _same_message_counts(imported, traces["cancel_laptop"])

    @CONVENTIONS
    def test_a_later_turn_starts_from_the_whole_conversation(
        self, export: Exporter, traces: dict[str, list[Trace]]
    ) -> None:
        agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
        _, second = traces_from_otel(
            export(agent, _turns("cancel_luggage")), keys=("messages",)
        )
        recorded = traces["cancel_luggage"][1]
        assert len(recorded.initial["messages"]) == 12
        assert len(second.initial["messages"]) == 12


# ---------------------------------------------------------------------------
# Checked against the live run (#341)
# ---------------------------------------------------------------------------


def _live_messages(agent: Any, name: str) -> list[Any]:
    """The conversation as the agent's checkpointer holds it: what the run
    did, read by no trace reader."""
    config = {"configurable": {"thread_id": name}}
    return list(agent.get_state(config).values["messages"])


class TestCheckedAgainstTheLiveRun:
    """Every way of reading a run gives back what the agent did, or says
    so loudly (suggested by Rithvik Duddupudi)."""

    @pytest.mark.parametrize("name", list(SCENARIOS))
    def test_a_recorded_trace_reads_as_the_live_run(self, name: str) -> None:
        agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
        *_, last = run_scenario(agent, name, run=record_trace)
        steps = check_tool_steps(last, _live_messages(agent, name))
        assert steps == tool_steps(last)

    @pytest.mark.parametrize("name", list(SCENARIOS))
    def test_langsmith_runs_read_as_the_live_run(self, name: str) -> None:
        agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
        roots = [_collect(agent, turn, config) for turn, config in _turns(name)]
        *_, last = traces_from_langsmith(FakeLangSmith("support", roots), "support")
        check_tool_steps(last, _live_messages(agent, name))

    @CONVENTIONS
    def test_otel_spans_read_as_the_live_run(self, export: Exporter) -> None:
        for name in SCENARIOS:
            agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
            *_, last = traces_from_otel(export(agent, _turns(name)))
            check_tool_steps(last, _live_messages(agent, name))

    def test_a_trace_that_lost_a_call_fails_loudly(self) -> None:
        agent = build_support_agent(replay_model(), checkpointer=InMemorySaver())
        *_, last = run_scenario(agent, "cancel_laptop", run=record_trace)
        lossy = Trace(last.initial, last.steps[:-2], last.final)
        with pytest.raises(TraceMismatchError):
            check_tool_steps(lossy, _live_messages(agent, "cancel_laptop"))


# ---------------------------------------------------------------------------
# A live model (re-records nothing; checks the recording is representative)
# ---------------------------------------------------------------------------


@pytest.mark.api
def test_a_live_model_shows_the_same_dependencies() -> None:
    from langchain_openai import ChatOpenAI

    traces = []
    for name in SCENARIOS:
        agent = build_support_agent(
            ChatOpenAI(model="gpt-4o-mini", temperature=0),
            checkpointer=InMemorySaver(),
        )
        traces += run_scenario(agent, name, run=record_trace)
    found = {c.name: c.tool for c in distill_tool_actions(traces)}
    lookups = found["get_order_details"]
    assert lookups is not None
    # The policy makes the agent find the user, then their orders: every
    # order id it looks up comes from the user's details.
    assert {(d.argument, d.source): d.always for d in lookups.dependencies}[
        ("order_id", "get_user_details")
    ]
    users = found["get_user_details"]
    assert users is not None
    assert {d.source for d in users.dependencies} <= {
        "find_user_id_by_email",
        "find_user_id_by_name_zip",
    }
