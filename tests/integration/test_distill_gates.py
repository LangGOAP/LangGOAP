"""The gates a distilled catalog passes before it is trusted (#254).

``replay_fidelity`` checks candidates against traces.  ``check_distilled``
adds the domain lint (``validate_domain``) and, opt-in, property-based
fuzzing (``fuzz_domain``), each run per *scenario*: a trace's start facts
and the facts it changed (or a goal you give).

The lint gate reads several starts at once, so a warning that depends on
the start counts only when every start shows it: an action none of the
recorded starts lets run is dead, one only some starts reach is a branch.
``render_catalog`` can carry the findings in the file it writes.
"""

from __future__ import annotations

from typing import Any, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from langgoap import GoalSpec
from langgoap.distill import (
    DistillReport,
    check_distilled,
    distill_actions,
    record_trace,
    render_catalog,
)
from langgoap.lint import LintSeverity


class Ticket(TypedDict, total=False):
    ticket: str
    vip: bool
    category: str
    refunded: bool
    resolved: bool
    concierge: bool
    replied: bool
    reply: str


def support_graph(llm: Any) -> Any:
    """A support agent; a VIP flag in the input routes to a concierge.

    ``lookup`` writes ``vip=False`` for customers who arrive without the
    flag, so ``vip`` is a planning fact, but only an input ever sets it
    True: no node does.
    """

    def lookup(state: Ticket) -> dict[str, Any]:
        return {"vip": False}

    def classify(state: Ticket) -> dict[str, Any]:
        return {"category": "billing" if "refund" in state["ticket"] else "tech"}

    def refund(state: Ticket) -> dict[str, Any]:
        return {"refunded": True}

    def troubleshoot(state: Ticket) -> dict[str, Any]:
        return {"resolved": True}

    def concierge(state: Ticket) -> dict[str, Any]:
        return {"concierge": True}

    def reply(state: Ticket) -> dict[str, Any]:
        text = llm.invoke(f"Reply to: {state['ticket']}").content
        return {"reply": text, "replied": True}

    g = StateGraph(Ticket)
    for name, node in [
        ("lookup", lookup),
        ("classify", classify),
        ("refund", refund),
        ("troubleshoot", troubleshoot),
        ("concierge", concierge),
        ("reply", reply),
    ]:
        g.add_node(name, node)
    g.add_conditional_edges(
        START,
        lambda s: "concierge" if s.get("vip") else "lookup",
        ["concierge", "lookup"],
    )
    g.add_edge("concierge", "reply")
    g.add_edge("lookup", "classify")
    g.add_conditional_edges(
        "classify",
        lambda s: "refund" if s["category"] == "billing" else "troubleshoot",
        ["refund", "troubleshoot"],
    )
    g.add_edge("refund", "reply")
    g.add_edge("troubleshoot", "reply")
    g.add_edge("reply", END)
    return g.compile()


def _record(inputs: list[dict[str, Any]]) -> list[Any]:
    llm = FakeListChatModel(responses=[f"Dear customer #{i}." for i in range(20)])
    graph = support_graph(llm)
    return [record_trace(graph, i) for i in inputs]


TRAINING = [
    {"ticket": "refund please"},
    {"ticket": "app crashes"},
    {"ticket": "refund my order"},
    {"ticket": "cannot log in"},
    {"ticket": "where is my order", "vip": True},
]
#: No VIP among them: nothing these starts reach lets the concierge run.
HELD_OUT = [{"ticket": "refund twice"}, {"ticket": "screen is blank"}]


@pytest.fixture(scope="module")
def candidates() -> list[Any]:
    return distill_actions(_record(TRAINING))


class TestLintGate:
    def test_training_traces_pass_every_default_gate(
        self, candidates: list[Any]
    ) -> None:
        report = check_distilled(candidates, _record(TRAINING))

        assert isinstance(report, DistillReport)
        assert report.replay.ok
        assert report.failing_findings == []
        assert report.ok
        assert report.problems() == []

    def test_an_action_only_some_starts_reach_is_a_branch_not_dead(
        self, candidates: list[Any]
    ) -> None:
        # The VIP trace starts with vip=True: the concierge can run there.
        report = check_distilled(candidates, _record(TRAINING), fail_on="warning")

        codes = {(f.code, f.actions) for f in report.findings}
        assert ("unproducible-precondition", ("concierge",)) not in codes
        assert report.ok

    def test_an_action_no_start_lets_run_is_reported_dead(
        self, candidates: list[Any]
    ) -> None:
        report = check_distilled(candidates, _record(HELD_OUT))

        dead = [f for f in report.findings if f.code == "unproducible-precondition"]
        assert [f.actions for f in dead] == [("concierge",)]
        assert dead[0].severity is LintSeverity.WARNING
        assert "can never run" in dead[0].message
        assert report.replay.ok  # replay alone does not see it
        assert report.ok  # a warning, below the default fail_on
        strict = check_distilled(candidates, _record(HELD_OUT), fail_on="warning")
        assert not strict.ok
        assert any("concierge" in line for line in strict.problems())

    def test_a_goal_no_candidate_sets_fails_the_gate(
        self, candidates: list[Any]
    ) -> None:
        # The reply text is free text: data, not a fact any action sets.
        report = check_distilled(
            candidates, _record(TRAINING), goal=GoalSpec({"reply": "Dear customer"})
        )

        assert not report.ok
        (error,) = report.failing_findings
        assert error.code == "unreachable-goal"
        assert error.severity is LintSeverity.ERROR
        assert report.problems()[0].startswith("lint: [error] unreachable-goal")

    def test_lint_can_be_turned_off(self, candidates: list[Any]) -> None:
        report = check_distilled(candidates, _record(HELD_OUT), lint=False)
        assert report.findings == ()

    def test_a_replay_failure_fails_the_report(self) -> None:
        # Induced from tech tickets only: a refund trace is unexplained.
        tech_only = distill_actions(_record([{"ticket": "app crashes"}]))
        report = check_distilled(tech_only, _record([{"ticket": "refund please"}]))

        assert not report.replay.ok
        assert not report.ok
        assert any(line.startswith("replay: ") for line in report.problems())


class TestRenderedFindings:
    def test_the_catalog_says_what_it_failed(self, candidates: list[Any]) -> None:
        report = check_distilled(candidates, _record(HELD_OUT))
        source = render_catalog(candidates, report.findings)

        assert "# validate_domain found:" in source
        assert "# - [warning] unproducible-precondition: Action 'concierge'" in source
        namespace: dict[str, Any] = {}
        exec(source, namespace)  # still valid Python
        assert {a.name for a in namespace["ACTIONS"]} >= {"concierge", "reply"}

    def test_no_findings_no_comment(self, candidates: list[Any]) -> None:
        assert "validate_domain" not in render_catalog(candidates)


class _FailsAfterAFailure(InMemorySaver):
    """A checkpointer with a bug that only a failed step reaches."""

    def put(
        self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any
    ) -> Any:
        if checkpoint.get("channel_values", {}).get("status") == "action_failed":
            raise OSError("checkpoint write failed")
        return super().put(config, checkpoint, metadata, new_versions)


class TestFuzzGate:
    def test_a_sound_catalog_ends_truthfully_under_faults(
        self, candidates: list[Any]
    ) -> None:
        pytest.importorskip("hypothesis")
        report = check_distilled(
            candidates, _record(TRAINING), fuzz=True, fuzz_runs=15, fuzz_seed=4
        )

        # One fuzzed scenario per distinct (start, goal): billing, tech, VIP.
        assert len(report.fuzz) == 3
        assert all(r.runs == 15 for r in report.fuzz)
        assert sum(r.faults["raise"] + r.faults["timeout"] for r in report.fuzz) > 0
        assert report.fuzz_failures == ()
        assert report.ok

    def test_a_run_that_does_not_end_truthfully_fails_the_gate(
        self, candidates: list[Any]
    ) -> None:
        pytest.importorskip("hypothesis")
        report = check_distilled(
            candidates,
            _record(TRAINING[:1]),
            fuzz=True,
            fuzz_runs=40,
            fuzz_seed=4,
            fuzz_kwargs={
                "failures": 0.5,
                "drift": 0.0,
                "graph_kwargs": {"checkpointer": _FailsAfterAFailure()},
            },
        )

        assert not report.ok
        (failure,) = report.fuzz_failures
        assert "checkpoint write failed" in str(failure)
        assert failure.schedule and failure.schedule[-1] in {"raise", "timeout"}
        assert any(line.startswith("fuzz: ") for line in report.problems())

    def test_without_hypothesis_it_says_how_to_install(
        self, candidates: list[Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import builtins

        real_import = builtins.__import__

        def no_hypothesis(name: str, *args: Any, **kwargs: Any) -> Any:
            if name == "hypothesis" or name.startswith("hypothesis."):
                raise ImportError("No module named 'hypothesis'")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", no_hypothesis)
        with pytest.raises(ImportError, match=r"langgoap\[fuzz\]"):
            check_distilled(candidates, [], fuzz=True)
