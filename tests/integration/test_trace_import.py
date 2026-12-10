"""Distil from runs recorded elsewhere: LangSmith run trees (#268).

Teams that want to GOAPify an agent already have its runs in LangSmith,
and re-running it is often impossible.  ``traces_from_runs`` and
``traces_from_langsmith`` rebuild the ``distill.Trace`` objects
``record_trace`` would have recorded from the run tree LangGraph's own
tracing writes: a root run per invocation, one child run per node with
``langgraph_step`` / ``langgraph_node`` metadata, its input the state the
node saw and its output the update it wrote.

The fixtures are real graph runs: LangChain's ``RunCollectorCallbackHandler``
collects the same ``Run`` objects LangChain's tracer sends to LangSmith, and
a fake client serves them back after a JSON round trip, as LangSmith stores
them.  Every test compares against ``record_trace`` on the same graph.
"""

from __future__ import annotations

import json
import operator
import uuid
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timezone
from typing import Annotated, Any, TypedDict

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from langsmith._internal._serde import dumps_json

from langgoap.distill import (
    Trace,
    distill_actions,
    record_trace,
    replay_fidelity,
    traces_from_langsmith,
    traces_from_runs,
)
from tests.integration.test_distill_gates import HELD_OUT, TRAINING, support_graph

# ---------------------------------------------------------------------------
# Fixtures: real run trees, served as LangSmith serves them
# ---------------------------------------------------------------------------


def _collect(graph: Any, input: Any, config: dict[str, Any] | None = None) -> Any:
    """Invoke *graph* and return its root ``Run`` (with child runs)."""
    collector = RunCollectorCallbackHandler()
    try:
        graph.invoke(input, {**(config or {}), "callbacks": [collector]})
    except RuntimeError:
        pass  # a failing node: its run is still recorded
    (root,) = collector.traced_runs
    return root


def _flatten(run: Any) -> Iterator[Any]:
    yield run
    for child in run.child_runs:
        yield from _flatten(child)


def _stored(run: Any) -> dict[str, Any]:
    """*run* as LangSmith stores it: JSON, no nested child runs.

    Serialized with the LangSmith client's own encoder, which is how a
    run's inputs and outputs reach the server (messages become dicts).
    """
    return {
        "id": str(run.id),
        "trace_id": str(run.trace_id),
        "parent_run_id": None if run.parent_run_id is None else str(run.parent_run_id),
        "dotted_order": run.dotted_order,
        "name": run.name,
        "run_type": run.run_type,
        "start_time": run.start_time.isoformat(),
        "inputs": json.loads(dumps_json(run.inputs)),
        "outputs": json.loads(dumps_json(run.outputs)),
        "error": run.error,
        "extra": json.loads(dumps_json(run.extra)),
        "tags": list(run.tags or []),
    }


class FakeLangSmith:
    """Serves stored runs through ``list_runs``, as ``langsmith.Client`` does."""

    def __init__(self, project: str, roots: list[Any]) -> None:
        self.project = project
        self.runs = [_stored(r) for root in roots for r in _flatten(root)]
        self.calls: list[dict[str, Any]] = []

    def list_runs(self, **kwargs: Any) -> Iterator[Any]:
        from langsmith.schemas import Run

        self.calls.append(kwargs)
        assert kwargs["project_name"] == self.project
        served = 0
        for run in self.runs:
            if kwargs.get("is_root") and run["parent_run_id"] is not None:
                continue
            if kwargs.get("trace_id") and run["trace_id"] != str(kwargs["trace_id"]):
                continue
            start = kwargs.get("start_time")
            if start is not None and datetime.fromisoformat(run["start_time"]) < start:
                continue
            if kwargs.get("limit") is not None and served >= kwargs["limit"]:
                return
            served += 1
            yield Run(
                id=uuid.UUID(run["id"]),
                trace_id=uuid.UUID(run["trace_id"]),
                parent_run_id=(
                    uuid.UUID(run["parent_run_id"]) if run["parent_run_id"] else None
                ),
                dotted_order=run["dotted_order"],
                name=run["name"],
                run_type=run["run_type"],
                start_time=datetime.fromisoformat(run["start_time"]),
                inputs=run["inputs"],
                outputs=run["outputs"],
                error=run["error"],
                extra=run["extra"],
                tags=run["tags"],
            )


def _llm() -> Any:
    return FakeListChatModel(responses=[f"Dear customer #{i}." for i in range(20)])


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=repr)


def _state(state: Any) -> dict[str, Any]:
    # record_trace keeps LangGraph's ``__interrupt__`` marker in the final
    # values of a paused run; it is not state, and run trees do not carry it.
    return {k: v for k, v in state.items() if k != "__interrupt__"}


def _same_traces(imported: list[Trace], recorded: list[Trace]) -> None:
    """Equal, with steps compared as a multiset (a superstep has no order)."""
    assert len(imported) == len(recorded)
    for a, b in zip(imported, recorded):
        assert a.initial == b.initial
        assert _state(a.final) == _state(b.final)
        assert a.error == b.error

        def steps(trace: Trace) -> Counter[str]:
            return Counter(
                _canonical([s.node, s.before, s.update, s.error]) for s in trace.steps
            )

        assert steps(a) == steps(b)


# ---------------------------------------------------------------------------
# Acceptance: the support agent's traces distil to the same candidates
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def client() -> FakeLangSmith:
    graph = support_graph(_llm())
    return FakeLangSmith("support", [_collect(graph, i) for i in TRAINING + HELD_OUT])


@pytest.fixture(scope="module")
def recorded() -> list[Trace]:
    graph = support_graph(_llm())
    return [record_trace(graph, i) for i in TRAINING + HELD_OUT]


class TestSupportAgent:
    def test_imported_traces_equal_recorded_ones(
        self, client: FakeLangSmith, recorded: list[Trace]
    ) -> None:
        _same_traces(traces_from_langsmith(client, "support"), recorded)

    def test_they_distil_to_identical_candidates_and_replay_reports(
        self, client: FakeLangSmith, recorded: list[Trace]
    ) -> None:
        imported = traces_from_langsmith(client, "support")
        n = len(TRAINING)
        assert distill_actions(imported[:n]) == distill_actions(recorded[:n])
        candidates = distill_actions(recorded[:n])
        assert replay_fidelity(candidates, imported[n:]) == replay_fidelity(
            candidates, recorded[n:]
        )

    def test_every_step_names_the_run_behind_it(self, client: FakeLangSmith) -> None:
        ids = {r["id"]: r for r in client.runs}
        for trace in traces_from_langsmith(client, "support"):
            assert ids[trace.run_id]["parent_run_id"] is None
            for step in trace.steps:
                assert ids[step.run_id]["name"] == step.node

    def test_since_filter_and_limit_go_to_langsmith(
        self, client: FakeLangSmith
    ) -> None:
        since = datetime(2026, 1, 1, tzinfo=timezone.utc)
        client.calls.clear()
        traces = traces_from_langsmith(
            client, "support", since=since, filter='eq(status, "success")', limit=2
        )
        assert len(traces) == 2
        roots = client.calls[0]
        assert roots["is_root"] is True and roots["limit"] == 2
        assert roots["start_time"] == since
        assert roots["filter"] == 'eq(status, "success")'
        # One more call per trace, for its runs.
        assert [c.get("trace_id") is not None for c in client.calls[1:]] == [True] * 2

    def test_naive_since_is_refused(self, client: FakeLangSmith) -> None:
        with pytest.raises(ValueError, match="time zone"):
            traces_from_langsmith(client, "support", since="2026-01-01T00:00:00")

    def test_keys_keep_only_the_named_state_keys(self, client: FakeLangSmith) -> None:
        keys = {"ticket", "category", "refunded", "resolved", "replied"}
        for trace in traces_from_langsmith(client, "support", keys=keys):
            assert set(trace.initial) <= keys and set(trace.final) <= keys
            for step in trace.steps:
                assert set(step.before) <= keys and set(step.update) <= keys
                assert "reply" not in step.update


# ---------------------------------------------------------------------------
# Graph shapes: parallel supersteps, Send, subgraphs, errors, interrupts
# ---------------------------------------------------------------------------


class Fan(TypedDict, total=False):
    ticket: str
    category: str
    a: bool
    b: bool
    inner: bool
    log: Annotated[list[str], operator.add]
    approved: bool


class Sub(TypedDict, total=False):
    ticket: str
    inner: bool


def _subgraph() -> Any:
    g = StateGraph(Sub)
    g.add_node("sub_node", lambda s: {"inner": True})
    g.add_edge(START, "sub_node")
    g.add_edge("sub_node", END)
    return g.compile()


def fan_graph(*, approve: bool = False, checkpointer: Any = None) -> Any:
    """classify, then fan_a and fan_b in one superstep; fan_a sends two
    workers, fan_b runs a subgraph; optionally an approval interrupt."""

    def approve_node(state: Fan) -> dict[str, Any]:
        return {"approved": bool(interrupt("ok?"))}

    g = StateGraph(Fan)
    g.add_node("classify", lambda s: {"category": "billing", "log": ["classified"]})
    g.add_node("fan_a", lambda s: {"a": True, "log": ["a"]})
    g.add_node("fan_b", lambda s: {"b": True, "log": ["b"]})
    g.add_node("worker", lambda p: {"log": [f"w{p['i']}"]})
    g.add_node("inner", _subgraph())
    g.add_edge(START, "classify")
    g.add_edge("classify", "fan_a")
    g.add_edge("classify", "fan_b")
    g.add_conditional_edges(
        "fan_a", lambda s: [Send("worker", {"i": i}) for i in range(2)], ["worker"]
    )
    g.add_edge("fan_b", "inner")
    if approve:
        g.add_node("approve", approve_node)
        g.add_edge("worker", "approve")
        g.add_edge("inner", "approve")
        g.add_edge("approve", END)
    else:
        g.add_edge("worker", END)
        g.add_edge("inner", END)
    return g.compile(checkpointer=checkpointer)


class TestGraphShapes:
    def test_parallel_supersteps_sends_and_a_subgraph(self) -> None:
        (imported,) = traces_from_runs([_collect(fan_graph(), {"ticket": "refund"})])
        recorded = record_trace(fan_graph(), {"ticket": "refund"})

        _same_traces([imported], [recorded])
        nodes = [s.node for s in imported.steps]
        assert Counter(nodes) == Counter(
            ["classify", "fan_a", "fan_b", "worker", "worker", "inner"]
        )
        # The subgraph is one step of the parent graph: its own node is not.
        assert "sub_node" not in nodes
        (inner,) = [s for s in imported.steps if s.node == "inner"]
        assert inner.update.get("inner") is True
        # Both nodes of the fan-out saw the same state.
        a, b = (
            next(s for s in imported.steps if s.node == n) for n in ("fan_a", "fan_b")
        )
        assert a.before == b.before

    def test_a_superstep_of_sends_only_sees_the_merged_state(self) -> None:
        """No node of the workers' superstep records the full state (each
        task's input is its own payload), so ``log`` before it is rebuilt:
        appended to, as its reducer does, not overwritten (#283)."""

        def build() -> Any:
            g = StateGraph(Fan)
            g.add_node("classify", lambda s: {"category": "billing", "log": ["c"]})
            g.add_node("worker", lambda p: {"log": [f"w{p['i']}"]})
            g.add_node("join", lambda s: {"approved": True})
            g.add_edge(START, "classify")
            g.add_conditional_edges(
                "classify",
                lambda s: [Send("worker", {"i": i}) for i in range(2)],
                ["worker"],
            )
            g.add_edge("worker", "join")
            g.add_edge("join", END)
            return g.compile()

        start = {"ticket": "x", "log": ["start"]}
        (imported,) = traces_from_runs([_collect(build(), start)])
        recorded = record_trace(build(), start)

        _same_traces([imported], [recorded])
        workers = [s for s in imported.steps if s.node == "worker"]
        assert [w.before["log"] for w in workers] == [["start", "c"]] * 2

    def test_flat_runs_and_nested_runs_give_the_same_traces(self) -> None:
        root = _collect(fan_graph(), {"ticket": "refund"})
        assert traces_from_runs(list(_flatten(root))) == traces_from_runs([root])

    def test_a_failing_node_ends_the_trace_with_its_error(self) -> None:
        def build() -> Any:
            g = StateGraph(Fan)
            g.add_node("classify", lambda s: {"category": "billing"})
            g.add_node("boom", _boom)
            g.add_edge(START, "classify")
            g.add_edge("classify", "boom")
            return g.compile()

        (imported,) = traces_from_runs([_collect(build(), {"ticket": "x"})])
        recorded = record_trace(build(), {"ticket": "x"})

        _same_traces([imported], [recorded])
        assert imported.error == "RuntimeError: kaput"
        assert [(s.node, s.error) for s in imported.steps] == [
            ("classify", None),
            ("boom", "kaput"),
        ]

    def test_an_interrupted_thread_gives_a_trace_per_invocation(self) -> None:
        def runs(record: bool) -> list[Any]:
            graph = fan_graph(approve=True, checkpointer=InMemorySaver())
            config = {"configurable": {"thread_id": "t"}}
            if record:
                return [
                    record_trace(graph, {"ticket": "refund"}, config),
                    record_trace(graph, Command(resume=True), config),
                ]
            return [
                _collect(graph, {"ticket": "refund"}, config),
                _collect(graph, Command(resume=True), config),
            ]

        imported = traces_from_runs(runs(record=False))
        recorded = runs(record=True)

        _same_traces(imported, recorded)
        first, resumed = imported
        # The paused node wrote nothing: only its resumed run counts.
        assert "approve" not in [s.node for s in first.steps]
        assert [s.node for s in resumed.steps] == ["approve"]
        assert resumed.steps[0].update == {"approved": True}
        assert resumed.initial == first.final

    def test_a_resume_command_stored_as_a_mapping_is_not_taken_for_state(
        self,
    ) -> None:
        graph = fan_graph(approve=True, checkpointer=InMemorySaver())
        config = {"configurable": {"thread_id": "t"}}
        first = _collect(graph, {"ticket": "refund"}, config)
        resumed = _collect(graph, Command(resume=True), config)
        client = FakeLangSmith("p", [first, resumed])
        for run in client.runs:
            if run["id"] == str(resumed.id):
                run["inputs"] = {"input": {"resume": True, "goto": [], "update": None}}

        _, trace = traces_from_langsmith(client, "p")

        assert "input" not in trace.initial
        assert trace.initial == traces_from_runs([first])[0].final

    def test_a_second_invocation_on_a_thread_starts_from_the_thread_state(
        self,
    ) -> None:
        def build() -> Any:
            g = StateGraph(Fan)
            g.add_node("classify", lambda s: {"category": s["ticket"], "log": ["c"]})
            g.add_edge(START, "classify")
            g.add_edge("classify", END)
            return g.compile(checkpointer=InMemorySaver())

        config = {"configurable": {"thread_id": "t"}}
        graph = build()
        roots = [_collect(graph, {"ticket": t}, config) for t in ("one", "two")]
        graph = build()
        recorded = [record_trace(graph, {"ticket": t}, config) for t in ("one", "two")]

        imported = traces_from_runs(roots)

        _same_traces(imported, recorded)
        assert imported[1].initial["log"] == ["c"]

    def test_runs_that_are_not_graph_runs_are_ignored(self) -> None:
        collector = RunCollectorCallbackHandler()
        _llm().invoke("hello", {"callbacks": [collector]})
        assert traces_from_runs(collector.traced_runs) == []


def _boom(state: Fan) -> dict[str, Any]:
    raise RuntimeError("kaput")
