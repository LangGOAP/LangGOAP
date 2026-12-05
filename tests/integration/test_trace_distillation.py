"""Distil candidate ActionSpecs from StateGraph traces (#162).

Migrating an agent means writing its action model.  ``record_trace`` runs
a compiled ``StateGraph`` and keeps, for every node run, the state it saw
and the update it wrote.  ``distill_actions`` induces one candidate per
node, SAM-style (Stern & Juba 2017): preconditions are the facts that held
every time the node ran, effects what it wrote.  A node seen writing
several values of a fact is split into one action per observed outcome
(all-outcomes determinization, as in FF-Replan).  Free text and other data
are kept out of the planning model.

Nothing is applied: ``render_catalog`` writes proposed code, and
``replay_fidelity`` checks the model against traces, including held-out
ones, before a human reviews it.  The LLM call in the graph stays in its
node.
"""

from __future__ import annotations

import enum
import math
from typing import Any, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt

from langgoap import ActionSpec, GoalSpec, plan
from langgoap.distill import (
    ActionCandidate,
    Trace,
    TraceStep,
    arecord_trace,
    distill_actions,
    record_trace,
    render_catalog,
    replay_fidelity,
)


class Ticket(TypedDict, total=False):
    ticket: str
    category: str
    refunded: bool
    resolved: bool
    replied: bool
    reply: str
    notes: list[str]


def support_graph(llm: Any) -> Any:
    def classify(state: Ticket) -> dict[str, Any]:
        return {"category": "billing" if "refund" in state["ticket"] else "tech"}

    def refund(state: Ticket) -> dict[str, Any]:
        return {"refunded": True, "notes": ["refunded"]}

    def troubleshoot(state: Ticket) -> dict[str, Any]:
        return {"resolved": True}

    def reply(state: Ticket) -> dict[str, Any]:
        text = llm.invoke(f"Reply to: {state['ticket']}").content
        return {"reply": text, "replied": True}

    g = StateGraph(Ticket)
    g.add_node("classify", classify)
    g.add_node("refund", refund)
    g.add_node("troubleshoot", troubleshoot)
    g.add_node("reply", reply)
    g.add_edge(START, "classify")
    g.add_conditional_edges(
        "classify",
        lambda s: "refund" if s["category"] == "billing" else "troubleshoot",
        ["refund", "troubleshoot"],
    )
    g.add_edge("refund", "reply")
    g.add_edge("troubleshoot", "reply")
    g.add_edge("reply", END)
    return g.compile()


TICKETS = ["refund please", "app crashes", "refund my order", "cannot log in"]


@pytest.fixture
def traces() -> list[Any]:
    llm = FakeListChatModel(
        responses=[f"Dear customer #{i}, we are on it." for i in range(10)]
    )
    graph = support_graph(llm)
    return [record_trace(graph, {"ticket": t}) for t in TICKETS]


def by_name(candidates: list[Any]) -> dict[str, Any]:
    return {c.name: c for c in candidates}


class TestRecording:
    def test_a_trace_keeps_each_node_run(self, traces: list[Any]) -> None:
        first = traces[0]
        assert [s.node for s in first.steps] == ["classify", "refund", "reply"]
        assert first.steps[1].before["category"] == "billing"
        assert first.steps[1].update == {"refunded": True, "notes": ["refunded"]}
        assert first.final["replied"] is True

    async def test_async_recording_matches(self) -> None:
        llm = FakeListChatModel(responses=["ok"])
        trace = await arecord_trace(support_graph(llm), {"ticket": "app crashes"})
        assert [s.node for s in trace.steps] == ["classify", "troubleshoot", "reply"]


class TestInduction:
    def test_preconditions_and_effects(self, traces: list[Any]) -> None:
        c = by_name(distill_actions(traces))
        assert c["refund"].preconditions == {"category": "billing"}
        assert c["refund"].effects == {"refunded": True}
        assert c["troubleshoot"].preconditions == {"category": "tech"}
        assert c["troubleshoot"].effects == {"resolved": True}
        assert c["reply"].effects == {"replied": True}
        assert c["refund"].observations == 2

    def test_several_outcomes_are_kept_as_outcomes(self, traces: list[Any]) -> None:
        classify = by_name(distill_actions(traces))["classify"]
        assert classify.effects == {}
        assert sorted(o["category"] for o in classify.outcomes) == ["billing", "tech"]
        names = sorted(a.name for a in classify.determinized())
        assert names == ["classify[category='billing']", "classify[category='tech']"]

    def test_free_text_and_lists_are_data_not_facts(self, traces: list[Any]) -> None:
        c = by_name(distill_actions(traces))
        assert "reply" in c["reply"].data_keys  # never repeats: free text
        assert "notes" in c["refund"].data_keys  # unhashable
        assert "reply" not in c["reply"].effects

    def test_the_inputs_are_not_preconditions(self, traces: list[Any]) -> None:
        # "ticket" varies and no node writes it: not a planning fact.
        for candidate in distill_actions(traces):
            assert "ticket" not in candidate.preconditions


class TestGates:
    def test_the_model_replays_its_traces(self, traces: list[Any]) -> None:
        report = replay_fidelity(distill_actions(traces), traces)
        assert report.traces == 4
        assert report.valid == 4 and report.reproduced == 4
        assert report.problems == []
        assert report.ok

    def test_a_held_out_trace_exposes_missing_evidence(self, traces: list[Any]) -> None:
        # A different graph refunds without classifying first.
        g = StateGraph(Ticket)
        g.add_node("refund", lambda s: {"refunded": True})
        g.add_edge(START, "refund")
        g.add_edge("refund", END)
        held_out = record_trace(g.compile(), {"ticket": "refund"})

        report = replay_fidelity(distill_actions(traces), [held_out])
        assert report.valid == 0 and not report.ok
        assert any(
            "refund" in p and "category" in p for p in report.problems
        ), report.problems

    def test_rendered_catalog_is_valid_code_that_plans(self, traces: list[Any]) -> None:
        source = render_catalog(distill_actions(traces))
        namespace: dict[str, Any] = {}
        exec(compile(source, "catalog.py", "exec"), namespace)
        actions = namespace["ACTIONS"]
        assert all(isinstance(a, ActionSpec) for a in actions)
        assert "observed 2 times" in source
        assert "data, not planning facts" in source

        found = plan({}, GoalSpec({"refunded": True, "replied": True}), actions)
        assert found is not None
        names = found.action_names
        assert set(names) == {"classify[category='billing']", "refund", "reply"}
        assert names.index("classify[category='billing']") < names.index("refund")
        # "reply" runs after refund OR troubleshoot: a disjunction equality
        # conditions cannot express, so the induced reply has no
        # precondition and its position is free. Review has to add one.
        assert by_name(distill_actions(traces))["reply"].preconditions == {}


# -- review follow-ups ----------------------------------------------------------


class Review(TypedDict, total=False):
    doc: str
    approved: bool
    published: bool
    items: list[str]
    item_done: bool


def _approval_graph() -> Any:
    def judge(state: Review) -> dict[str, Any]:
        return {"approved": "good" in state["doc"]}

    g = StateGraph(Review)
    g.add_node("judge", judge)
    g.add_edge(START, "judge")
    g.add_edge("judge", END)
    return g.compile()


class Color(enum.Enum):
    RED = 1


class TestReviewFollowUps:
    def test_a_bool_seen_once_each_way_is_an_outcome_not_data(self) -> None:
        graph = _approval_graph()
        traces = [record_trace(graph, {"doc": d}) for d in ("good", "bad")]
        judge = by_name(distill_actions(traces))["judge"]
        assert judge.data_keys == ()
        assert sorted(o["approved"] for o in judge.outcomes) == [False, True]

    def test_an_interrupted_node_run_is_not_recorded(self) -> None:
        def ask(state: Review) -> dict[str, Any]:
            return {"approved": interrupt("approve?")}

        g = StateGraph(Review)
        g.add_node("ask", ask)
        g.add_edge(START, "ask")
        g.add_edge("ask", END)
        graph = g.compile(checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "t"}}

        paused = record_trace(graph, {"doc": "x"}, config)
        assert paused.steps == ()  # the interrupted run wrote nothing
        resumed = record_trace(graph, Command(resume=True), config)
        ask_candidate = by_name(distill_actions([paused, resumed]))["ask"]
        assert ask_candidate.effects == {"approved": True}
        assert ask_candidate.outcomes == ()

    def test_a_failed_node_run_is_recorded_not_lost(self) -> None:
        def boom(state: Review) -> dict[str, Any]:
            raise RuntimeError("upstream down")

        g = StateGraph(Review)
        g.add_node("judge", lambda s: {"approved": True})
        g.add_node("publish", boom)
        g.add_edge(START, "judge")
        g.add_edge("judge", "publish")
        g.add_edge("publish", END)

        trace = record_trace(g.compile(), {"doc": "x"})
        assert [s.node for s in trace.steps] == ["judge", "publish"]
        assert "upstream down" in (trace.steps[1].error or "")
        assert trace.error is not None and "upstream down" in trace.error
        candidates = distill_actions([trace])
        assert [c.name for c in candidates] == ["judge"]  # failures ignored
        assert replay_fidelity(candidates, [trace]).valid == 1

    def test_a_send_task_sees_the_graph_state_not_its_payload(self) -> None:
        def fan_out(state: Review) -> list[Send]:
            return [
                Send("work", {"item_done": False, "doc": i}) for i in state["items"]
            ]

        g = StateGraph(Review)
        g.add_node("start", lambda s: {"published": False})
        g.add_node("work", lambda s: {"published": True})
        g.add_edge(START, "start")
        g.add_conditional_edges("start", fan_out, ["work"])
        g.add_edge("work", END)

        trace = record_trace(g.compile(), {"items": ["a"]})
        work = next(s for s in trace.steps if s.node == "work")
        assert "item_done" not in work.before  # only the Send payload had it
        assert work.before["published"] is False

    def test_replay_rejects_unexplained_and_missing_writes(self) -> None:
        candidate = ActionCandidate("n", {}, {"done": True}, observations=1)
        # "other" is a fact (another node's effect) that n never wrote.
        sibling = ActionCandidate("m", {}, {"other": 7}, observations=1)
        extra = Trace({}, (TraceStep("n", {}, {"done": True, "other": 7}),), {})
        report = replay_fidelity([candidate, sibling], [extra])
        assert report.valid == 0 and not report.ok, report

        unset = ActionCandidate("n", {}, {"flag": None}, observations=1)
        silent = Trace({}, (TraceStep("n", {}, {}),), {})
        assert replay_fidelity([unset], [silent]).valid == 0

    def test_replay_does_not_treat_a_missing_key_as_none(self) -> None:
        needs_none = ActionCandidate("n", {"flag": None}, {"done": True})
        trace = Trace({}, (TraceStep("n", {}, {"done": True}),), {"done": True})
        report = replay_fidelity([needs_none], [trace])
        assert report.valid == 0, report
        assert any("flag" in p for p in report.problems), report.problems

    def test_outcome_names_tell_one_from_1(self) -> None:
        candidate = ActionCandidate(
            "n", {}, {}, outcomes=({"x": 1}, {"x": "1"}), observations=2
        )
        names = [a.name for a in candidate.determinized()]
        assert len(set(names)) == 2, names

    def test_rendered_values_that_are_not_literals_still_run(self) -> None:
        candidate = ActionCandidate(
            "n",
            {"color": Color.RED},
            {"score": math.inf, "pair": ("a", 1)},
            observations=1,
        )
        namespace: dict[str, Any] = {}
        exec(compile(render_catalog([candidate]), "catalog.py", "exec"), namespace)
        (action,) = namespace["ACTIONS"]
        assert action.preconditions == {"color": Color.RED}
        assert action.effects == {"score": math.inf, "pair": ("a", 1)}

    def test_a_value_with_no_source_form_is_refused(self) -> None:
        candidate = ActionCandidate("n", {"x": object()}, {}, observations=1)
        with pytest.raises(ValueError, match="'x'"):
            render_catalog([candidate])

    def test_replay_goal_keeps_a_none_written_to_an_unset_key(self) -> None:
        # flag starts unset and ends None: the planner must reach flag=None.
        # n cannot run (ready is never set), so the end is not reproducible.
        candidate = ActionCandidate("n", {"ready": True}, {"flag": None})
        trace = Trace({}, (TraceStep("n", {}, {"flag": None}),), {"flag": None})
        report = replay_fidelity([candidate], [trace])
        assert report.reproduced == 0, report
        assert any("'flag': None" in p for p in report.problems), report.problems

    def test_facts_override_removes_keys_from_data_keys(
        self, traces: list[Any]
    ) -> None:
        c = by_name(distill_actions(traces, facts={"reply", "replied"}))
        assert c["reply"].data_keys == ()
        assert {o["reply"] for o in c["reply"].outcomes} == {
            f"Dear customer #{i}, we are on it." for i in range(4)
        }
        assert "also writes data" not in render_catalog([c["reply"]])

    def test_failed_steps_do_not_count_toward_the_step_budget(self) -> None:
        prepare = ActionCandidate("prepare", {}, {"ready": True})
        finish = ActionCandidate("finish", {"ready": True}, {"done": True})
        # Two steps recorded, one failed: reaching done from an unready
        # start takes the planner two actions, more than the one that ran.
        trace = Trace(
            {},
            (
                TraceStep("prepare", {}, {}, error="boom"),
                TraceStep("finish", {}, {"done": True}),
            ),
            {"done": True},
        )
        report = replay_fidelity([prepare, finish], [trace])
        assert report.reproduced == 0, report
        assert any("recorded 1" in p for p in report.problems), report.problems
