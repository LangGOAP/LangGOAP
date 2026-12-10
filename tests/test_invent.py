"""Fact invention (#270): labelling functions, labelling, proposing and the
counterexample loop, with scripted models."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda

from langgoap.distill import RESPOND, distill_actions, traces_from_genai
from langgoap.invent import (
    USER,
    FactProposal,
    FactSpec,
    LabellerError,
    ProposedFact,
    ProposedRequirement,
    RequirementProposal,
    Verdict,
    ainvent_facts,
    alabel_traces,
    apropose_requirements,
    conversation_history,
    fact_families,
    invent_facts,
    label_traces,
    propose_facts,
    propose_requirements,
    render_facts,
)

# ---------------------------------------------------------------------------
# A small support conversation as GenAI spans
# ---------------------------------------------------------------------------


def _span(messages: list[dict[str, Any]], trace: str = "t1") -> dict[str, Any]:
    return {
        "trace_id": trace,
        "span_id": "s",
        "name": "chat",
        "start_time": "2026-01-01T00:00:00+00:00",
        "status": {"code": 1},
        "attributes": {"gen_ai.input.messages": json.dumps(messages)},
    }


def _user(text: str) -> dict[str, Any]:
    return {"role": "user", "parts": [{"type": "text", "content": text}]}


def _call(name: str, args: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "parts": [
            {"type": "tool_call", "id": call_id, "name": name, "arguments": args}
        ],
    }


def _result(call_id: str, value: Any) -> dict[str, Any]:
    return {
        "role": "tool",
        "parts": [{"type": "tool_call_response", "id": call_id, "response": value}],
    }


def _conversation(trace: str = "t1", *, confirm: bool = True) -> list[dict[str, Any]]:
    reply = "yes, cancel it" if confirm else "wait, not yet"
    return [
        _user("Cancel my order ord_40213, my email is ana.lee@example.com"),
        _call("find_user", {"email": "ana.lee@example.com"}, "c1"),
        _result("c1", {"user_id": "ana_lee_1234"}),
        _call("get_order", {"order_id": "ord_40213"}, "c2"),
        _result("c2", {"order_id": "ord_40213", "status": "pending"}),
        _call("message", {"content": "Cancel ord_40213?"}, "c3"),
        _result("c3", {"sender": "user", "message": reply}),
        _call("cancel_order", {"order_id": "ord_40213"}, "c4"),
        _result("c4", {"order_id": "ord_40213", "status": "cancelled"}),
    ]


def _traces(*conversations: list[dict[str, Any]]) -> list[Any]:
    return traces_from_genai(
        [_span(messages, f"t{i}") for i, messages in enumerate(conversations)]
    )


AUTHENTICATED = FactSpec(
    "authenticated",
    "A user lookup succeeded.",
    code=(
        "def label(history):\n"
        "    return any(e['tool'] == 'find_user' and not e['error'] for e in history)\n"
    ),
)
STATUS = FactSpec(
    "order_status",
    "Status of the order last seen.",
    ("unknown", "pending", "cancelled"),
    code=(
        "def label(history):\n"
        "    seen = [e['result'] for e in history if e['tool'] in ('get_order', 'cancel_order')\n"
        "            and not e['error'] and isinstance(e['result'], dict)]\n"
        "    return seen[-1].get('status') if seen else 'unknown'\n"
    ),
)
CONFIRMED = FactSpec(
    "confirmed",
    "The user agreed to the pending action.",
    question="Did the user's last message agree to go ahead?",
)


class ScriptedModel:
    """Answers structured-output requests from a function of the schema
    and prompt, counting calls; works sync and async."""

    def __init__(self, answer: Callable[[type, str], Any]) -> None:
        self.answer = answer
        self.prompts: list[str] = []

    def with_structured_output(self, schema: type) -> RunnableLambda:
        def call(prompt: str) -> Any:
            self.prompts.append(prompt)
            return self.answer(schema, prompt)

        async def acall(prompt: str) -> Any:
            return call(prompt)

        return RunnableLambda(call, afunc=acall)


def _judge() -> ScriptedModel:
    def answer(schema: type, prompt: str) -> Verdict:
        assert schema is Verdict
        last_user = [line for line in prompt.splitlines() if line.startswith("USER:")]
        return Verdict(answer=bool(last_user) and "yes" in last_user[-1])

    return ScriptedModel(answer)


# ---------------------------------------------------------------------------
# Labelling functions
# ---------------------------------------------------------------------------


class TestLabellingFunctions:
    def test_a_fact_reads_the_history(self) -> None:
        found = {"tool": "find_user", "args": {}, "result": {}, "error": None}
        failed = {**found, "error": "User not found"}
        assert AUTHENTICATED.label([]) is False
        assert AUTHENTICATED.label([failed]) is False
        assert AUTHENTICATED.label([failed, found]) is True

    @pytest.mark.parametrize(
        ("code", "reason"),
        [
            ("import os\ndef label(history):\n    return True", "exactly one function"),
            ("def label(history):\n    while True:\n        pass", "While"),
            ("def label(history, now):\n    return True", "one argument"),
            ("def label(history):\n    return open('/etc/passwd')", "'open'"),
            ("def label(history):\n    return getattr(history, 'x')", "'getattr'"),
            ("def label(history):\n    return history.__class__", "'__class__'"),
            (
                "def label(history):\n    return (e for e in history).gi_frame",
                "'gi_frame'",
            ),
            ("def label(history):\n    return '{0}'.format(history)", "'format'"),
            ("def label(history):\n    return _x", "'_x'"),
            ("def label(history)\n    return True", "does not parse"),
        ],
    )
    def test_unsafe_or_malformed_code_is_rejected(self, code: str, reason: str) -> None:
        with pytest.raises(LabellerError, match=reason):
            FactSpec("f", "d", code=code)

    def test_a_raising_function_or_undeclared_value_is_no_value(self) -> None:
        raises = FactSpec("f", "d", code="def label(history):\n    return history[5]")
        assert raises.label([]) is None
        other = FactSpec(
            "g", "d", ("a", "b"), code="def label(history):\n    return 'c'"
        )
        assert other.label([]) is None

    def test_yes_no_strings_become_booleans(self) -> None:
        fact = FactSpec("f", "d", code="def label(history):\n    return 'True'")
        assert fact.label([]) is True

    def test_code_or_question_not_both(self) -> None:
        with pytest.raises(LabellerError, match="either code or a question"):
            FactSpec(
                "f", "d", code="def label(history):\n    return True", question="?"
            )
        with pytest.raises(LabellerError, match="yes/no"):
            FactSpec("f", "d", ("a", "b"), question="Which?")

    def test_from_a_proposal(self) -> None:
        fact = FactSpec.from_proposal(
            ProposedFact(
                name="f",
                description="d",
                values=["True", "False"],
                code="def label(history):\n    return False",
            )
        )
        assert fact.values == (True, False) and not fact.judged


# ---------------------------------------------------------------------------
# History and labelling
# ---------------------------------------------------------------------------


class TestLabelling:
    def test_history_has_calls_answers_and_the_user(self) -> None:
        (trace,) = _traces(_conversation())
        history = conversation_history(trace, user_tools={"message"})
        assert [e["tool"] for e in history] == [
            USER,
            "find_user",
            "get_order",
            RESPOND,
            USER,
            "cancel_order",
        ]
        assert history[4]["result"] == {"sender": "user", "message": "yes, cancel it"}

    def test_labelled_states_thread_through_the_steps(self) -> None:
        (trace,) = _traces(_conversation())
        (labelled,) = label_traces(
            [trace], [AUTHENTICATED, STATUS], user_tools={"message"}
        )
        assert labelled.initial == {"authenticated": False, "order_status": "unknown"}
        state = dict(labelled.initial)
        for step in labelled.steps:
            assert dict(step.before) == state
            state.update(step.update)
        assert state == dict(labelled.final)
        assert [s.node for s in labelled.steps] == [
            "find_user",
            "get_order",
            RESPOND,
            "cancel_order",
        ]
        assert labelled.final == {"authenticated": True, "order_status": "cancelled"}

    def test_induction_runs_on_the_labelled_traces(self) -> None:
        labelled = label_traces(
            _traces(_conversation("a"), _conversation("b")),
            [AUTHENTICATED, STATUS],
            user_tools={"message"},
        )
        cancel = next(
            c
            for c in distill_actions(labelled, facts=["authenticated", "order_status"])
            if c.name == "cancel_order"
        )
        assert cancel.preconditions == {
            "authenticated": True,
            "order_status": "pending",
        }
        assert cancel.effects == {"order_status": "cancelled"}

    def test_judged_facts_are_asked_once_per_state(self) -> None:
        judge = _judge()
        cache: dict[str, bool] = {}
        traces = _traces(_conversation(confirm=True))
        (labelled,) = label_traces(
            traces, [CONFIRMED], judge=judge, cache=cache, user_tools={"message"}
        )
        cancel = labelled.steps[-1]
        assert cancel.before["confirmed"] is True
        assert labelled.steps[0].before["confirmed"] is False
        calls = len(judge.prompts)
        assert calls == len(cache) > 0
        label_traces(
            traces, [CONFIRMED], judge=judge, cache=cache, user_tools={"message"}
        )
        assert len(judge.prompts) == calls  # all from the cache

    def test_judged_facts_need_a_judge(self) -> None:
        with pytest.raises(ValueError, match="judge"):
            label_traces(_traces(_conversation()), [CONFIRMED])

    async def test_async_labelling_matches(self) -> None:
        traces = _traces(_conversation(confirm=False))
        facts = [AUTHENTICATED, STATUS, CONFIRMED]
        sync = label_traces(traces, facts, judge=_judge(), user_tools={"message"})
        async_ = await alabel_traces(
            traces, facts, judge=_judge(), user_tools={"message"}
        )
        assert sync == async_
        assert sync[0].steps[-1].before["confirmed"] is False


# ---------------------------------------------------------------------------
# Proposing and the loop
# ---------------------------------------------------------------------------


def _proposed(fact: FactSpec) -> ProposedFact:
    return ProposedFact(
        name=fact.name,
        description=fact.description,
        values=[str(v) for v in fact.values],
        code=fact.code,
        question=fact.question,
    )


BROKEN_STATUS = ProposedFact(
    name="order_status",
    description="Status of the order.",
    values=["unknown", "pending", "cancelled"],
    code="def label(history):\n    return history[-1]['result']['status']",
)


class TestProposing:
    def test_the_prompt_holds_policy_tools_and_conversations(self) -> None:
        model = ScriptedModel(
            lambda schema, prompt: FactProposal(
                facts=[_proposed(AUTHENTICATED)], reasoning="r"
            )
        )
        tools = [
            {"name": "cancel_order", "description": "Cancel a pending order.",
             "parameters": {"properties": {"order_id": {}}}},
        ]  # fmt: skip
        proposal = propose_facts(
            model,
            _traces(_conversation()),
            tools=tools,
            policy="Authenticate the user first.",
            user_tools={"message"},
        )
        (prompt,) = model.prompts
        assert "Authenticate the user first." in prompt
        assert "- cancel_order(order_id): Cancel a pending order." in prompt
        assert 'CALL find_user({"email": "ana.lee@example.com"})' in prompt
        assert "USER: " in prompt and "at most 8 facts" in prompt
        assert [f.name for f in proposal.facts] == ["authenticated"]

    def test_bad_code_and_duplicates_are_rejected_not_raised(self) -> None:
        bad = ProposedFact(name="x", description="d", values=["true", "false"],
                           code="import os\ndef label(history):\n    return True")  # fmt: skip
        model = ScriptedModel(
            lambda schema, prompt: FactProposal(
                facts=[_proposed(AUTHENTICATED), bad, _proposed(AUTHENTICATED)],
                reasoning="",
            )
        )
        proposal = propose_facts(model, _traces(_conversation()))
        assert [f.name for f in proposal.facts] == ["authenticated"]
        assert [name for name, _ in proposal.rejected] == ["x", "authenticated"]
        assert "duplicate" in proposal.rejected[1][1]

    def test_the_budget_caps_the_vocabulary(self) -> None:
        many = [
            ProposedFact(name=f"f{i}", description="d", values=["true", "false"],
                         code="def label(history):\n    return len(history) > %d" % i)
            for i in range(5)
        ]  # fmt: skip
        model = ScriptedModel(
            lambda schema, prompt: FactProposal(facts=many, reasoning="")
        )
        proposal = propose_facts(model, _traces(_conversation()), budget=2)
        assert [f.name for f in proposal.facts] == ["f0", "f1"]
        assert "at most 2 facts" in model.prompts[0]


class TestLoop:
    def _model(self) -> ScriptedModel:
        """First a vocabulary with a broken status labeller, then a fixed one."""
        answers = iter(
            [
                FactProposal(
                    facts=[_proposed(AUTHENTICATED), BROKEN_STATUS], reasoning="1"
                ),
                FactProposal(
                    facts=[_proposed(AUTHENTICATED), _proposed(STATUS)], reasoning="2"
                ),
            ]
        )
        return ScriptedModel(lambda schema, prompt: next(answers))

    def test_a_counterexample_round(self) -> None:
        model = self._model()
        traces = _traces(_conversation("a"), _conversation("b"))
        report = invent_facts(model, traces, user_tools={"message"}, rounds=2)
        first, second = report.rounds
        (problem,) = [
            line for line in first.feedback if line.startswith("order_status")
        ]
        # Why there was no value: the call before the first state has no
        # result, so the broken labeller indexed past the history's end.
        assert problem.startswith("order_status: no value at ")
        assert "raised IndexError: list index out of range" in problem
        assert "raised TypeError" in problem or "raised KeyError" in problem
        # The problems went back to the model, with what they are about.
        assert problem in model.prompts[1]
        assert "Your previous vocabulary:" in model.prompts[1]
        assert "return history[-1]['result']['status']" in model.prompts[1]
        assert [f.name for f in report.facts] == ["authenticated", "order_status"]
        cancel = next(c for c in report.candidates if c.name == "cancel_order")
        assert cancel.preconditions == {
            "authenticated": True,
            "order_status": "pending",
        }
        assert report.report.replay.valid == 2

    def test_it_stops_when_nothing_is_left_to_fix(self) -> None:
        model = ScriptedModel(
            lambda schema, prompt: FactProposal(
                facts=[_proposed(AUTHENTICATED)], reasoning=""
            )
        )
        report = invent_facts(
            model,
            _traces(_conversation("a"), _conversation("b")),
            user_tools={"message"},
        )
        assert report.ok and len(report.rounds) == 1 and len(model.prompts) == 1

    def test_a_fact_that_never_changes_is_fed_back_until_the_rounds_run_out(
        self,
    ) -> None:
        constant = ProposedFact(name="open", description="d", values=["true", "false"],
                                code="def label(history):\n    return True")  # fmt: skip
        model = ScriptedModel(
            lambda schema, prompt: FactProposal(
                facts=[_proposed(AUTHENTICATED), constant], reasoning=""
            )
        )
        report = invent_facts(
            model, _traces(_conversation()), user_tools={"message"}, rounds=1
        )
        assert len(report.rounds) == 2 and not report.ok
        assert report.rounds[-1].feedback == (
            "open: never changes in any conversation, so it says nothing",
        )

    def test_the_best_round_is_the_result(self) -> None:
        def constant(name: str) -> ProposedFact:
            return ProposedFact(name=name, description="d", values=["true", "false"],
                                code="def label(history):\n    return True")  # fmt: skip

        answers = iter(
            [
                FactProposal(
                    facts=[_proposed(AUTHENTICATED), constant("a")], reasoning=""
                ),
                FactProposal(facts=[constant("b"), constant("c")], reasoning=""),
            ]
        )
        model = ScriptedModel(lambda schema, prompt: next(answers))
        report = invent_facts(
            model, _traces(_conversation()), user_tools={"message"}, rounds=1
        )
        assert [len(r.feedback) for r in report.rounds] == [1, 2]
        assert report.best is report.rounds[0]
        assert [f.name for f in report.facts] == ["authenticated", "a"]

    async def test_async_loop_matches(self) -> None:
        traces = _traces(_conversation("a"), _conversation("b"))
        sync = invent_facts(self._model(), traces, user_tools={"message"})
        async_ = await ainvent_facts(self._model(), traces, user_tools={"message"})
        assert [r.feedback for r in sync.rounds] == [r.feedback for r in async_.rounds]
        assert sync.candidates == async_.candidates


def test_render_facts_shows_code_and_questions() -> None:
    text = render_facts([AUTHENTICATED, CONFIRMED])
    assert "# authenticated (code): True, False" in text
    assert "def label(history):" in text
    assert "# confirmed (judged): True, False" in text
    assert "# judge: Did the user's last message agree to go ahead?" in text


def test_a_fact_that_changes_across_a_failed_call_replays() -> None:
    """A failed call is no evidence for induction, but a labelled fact can
    still change across it, and replay must follow."""
    messages = [
        _user("Find me, I am ana.lee@example.com"),
        _call("find_user", {"email": "ana.lee@example.com"}, "c1"),
        _result("c1", "Error: User not found"),
        _call("find_user", {"email": "ana.lee@example.org"}, "c2"),
        _result("c2", {"user_id": "ana_lee_1234"}),
    ]
    failed = FactSpec(
        "lookup_failed",
        "The last user lookup failed.",
        code=(
            "def label(history):\n"
            "    tries = [e for e in history if e['tool'] == 'find_user']\n"
            "    return bool(tries) and bool(tries[-1]['error'])\n"
        ),
    )
    labelled = label_traces(_traces(messages), [AUTHENTICATED, failed])
    first, second = labelled[0].steps
    assert first.error == "User not found" and first.update == {"lookup_failed": True}
    candidates = distill_actions(labelled, facts=["authenticated", "lookup_failed"])
    from langgoap.distill import replay_fidelity

    assert replay_fidelity(candidates, labelled).valid == 1


def test_actions_limit_the_steps_not_the_history() -> None:
    (labelled,) = label_traces(
        _traces(_conversation()),
        [AUTHENTICATED, STATUS],
        user_tools={"message"},
        actions={"get_order", "cancel_order"},
    )
    assert [s.node for s in labelled.steps] == ["get_order", RESPOND, "cancel_order"]
    # find_user is not a step, but the fact it set is there.
    assert labelled.steps[0].before["authenticated"] is True
    assert labelled.initial["authenticated"] is True


def test_a_labelling_function_cannot_change_what_the_next_fact_sees() -> None:
    greedy = FactSpec(
        "greedy",
        "Takes the status out of every result.",
        code=(
            "def label(history):\n"
            "    for e in history:\n"
            "        if isinstance(e['result'], dict):\n"
            "            e['result'].pop('status', None)\n"
            "    return True\n"
        ),
    )
    (labelled,) = label_traces(
        _traces(_conversation()), [greedy, STATUS], user_tools={"message"}
    )
    assert labelled.final["order_status"] == "cancelled"


def test_a_runaway_range_is_no_value() -> None:
    from langgoap.invent import MAX_RANGE

    slow = FactSpec(
        "slow", "d", code="def label(history):\n    return sum(range(10**12)) > 0"
    )
    value, why = slow.diagnose([])
    assert value is None and f"longer than {MAX_RANGE}" in str(why)


class TestMalformedAnswers:
    def test_stray_values_are_tolerated(self) -> None:
        proposed = ProposedFact.model_validate(
            {"name": "f", "description": "d", "values": ["a", None, 2],
             "code": "def label(history):\n    return 'a'"}  # fmt: skip
        )
        assert proposed.values == ["a", "2"]

    def test_an_answer_that_does_not_parse_is_fed_back(self) -> None:
        from pydantic import ValidationError

        def answer(schema: type, prompt: str) -> Any:
            if "did not parse" not in prompt:
                FactProposal.model_validate({"facts": [{"name": "f"}], "reasoning": ""})
            return FactProposal(facts=[_proposed(AUTHENTICATED)], reasoning="")

        model = ScriptedModel(answer)
        with pytest.raises(ValidationError):  # what the scripted model raises
            answer(FactProposal, "")
        report = invent_facts(model, _traces(_conversation()), user_tools={"message"})
        first, second = report.rounds
        (line,) = first.feedback
        assert line.startswith("(the answer): rejected, did not parse: ")
        assert "Field required" in line
        assert report.ok and [f.name for f in report.facts] == ["authenticated"]


# ---------------------------------------------------------------------------
# What the policy requires (#287)
# ---------------------------------------------------------------------------

POLICY = "Authenticate the user first. Only a pending order can be cancelled."


def _requirements(*items: tuple[str, str, str]) -> RequirementProposal:
    return RequirementProposal(
        requirements=[
            ProposedRequirement(tool=t, fact=f, value=v, reason="policy")
            for t, f, v in items
        ]
    )


CANCEL_NEEDS = _requirements(
    ("cancel_order", "authenticated", "true"),
    ("cancel_order", "order_status", "pending"),
)


def _vocabulary_then(requirements: RequirementProposal) -> ScriptedModel:
    def answer(schema: type, prompt: str) -> Any:
        if schema is RequirementProposal:
            return requirements
        return FactProposal(
            facts=[_proposed(AUTHENTICATED), _proposed(STATUS)], reasoning=""
        )

    return ScriptedModel(answer)


class TestRequirements:
    def test_answers_outside_the_vocabulary_are_discarded(self) -> None:
        model = ScriptedModel(
            lambda schema, prompt: _requirements(
                ("cancel_order", "authenticated", "true"),
                ("cancel_order", "order_status", "shipped"),
                ("cancel_order", "is_admin", "true"),
                ("refund", "authenticated", "true"),
            )
        )
        tools = [{"name": "cancel_order", "description": "Cancel a pending order."}]
        required = propose_requirements(
            model,
            [AUTHENTICATED, STATUS],
            tools=tools,
            traces=_traces(_conversation()),
            policy=POLICY,
        )
        (prompt,) = model.prompts
        assert POLICY in prompt
        assert "- order_status ('unknown', 'pending', 'cancelled'): " in prompt
        # Tools the traces called are asked about too.
        assert "- cancel_order(): Cancel a pending order." in prompt
        assert "- find_user" in prompt and "- message" in prompt
        assert required.requires == {
            "cancel_order": {"authenticated": True},
            "find_user": {},
            "get_order": {},
            "message": {},
        }
        assert [why for *_, why in required.discarded] == [
            "not one of ['unknown', 'pending', 'cancelled']",
            "unknown fact",
            "unknown tool",
        ]
        assert required.reasons[("cancel_order", "authenticated")] == "policy"

    async def test_async_matches(self) -> None:
        traces = _traces(_conversation())
        sync = propose_requirements(
            ScriptedModel(lambda s, p: CANCEL_NEEDS), [AUTHENTICATED, STATUS],
            traces=traces,
        )  # fmt: skip
        async_ = await apropose_requirements(
            ScriptedModel(lambda s, p: CANCEL_NEEDS), [AUTHENTICATED, STATUS],
            traces=traces,
        )  # fmt: skip
        assert sync == async_

    def test_the_loop_induces_with_the_policy_prior(self) -> None:
        traces = _traces(_conversation("a"), _conversation("b"))
        plain = invent_facts(
            _vocabulary_then(CANCEL_NEEDS), traces, user_tools={"message"}
        )
        found = {c.name: c for c in plain.candidates}
        # Sound but not minimal: the lookup only ever ran logged out.
        assert found["find_user"].preconditions == {
            "authenticated": False,
            "order_status": "unknown",
        }
        primed = invent_facts(
            _vocabulary_then(CANCEL_NEEDS),
            traces,
            user_tools={"message"},
            policy=POLICY,
            requirements=True,
        )
        found = {c.name: c for c in primed.candidates}
        assert found["find_user"].preconditions == {}
        assert found["find_user"].dropped == {
            "authenticated": False,
            "order_status": "unknown",
        }
        assert found["cancel_order"].preconditions == {
            "authenticated": True,
            "order_status": "pending",
        }
        assert primed.best.requirements is not None
        assert primed.report.replay.valid == 2

    def test_a_refusal_no_fact_explains_is_fed_back(self) -> None:
        refused = _conversation("r")[:-1] + [
            _result("c4", "Error: Cannot cancel an order twice")
        ]
        report = invent_facts(
            _vocabulary_then(CANCEL_NEEDS),
            _traces(_conversation("a"), refused),
            user_tools={"message"},
            requirements=True,
            rounds=0,
        )
        cancel = next(c for c in report.candidates if c.name == "cancel_order")
        assert cancel.unexplained == ("Cannot cancel an order twice",)
        assert (
            "cancel_order was refused (Cannot cancel an order twice) while every "
            "precondition held: no fact says why"
        ) in report.best.feedback

    def test_a_policy_an_agent_broke_is_not_a_vocabulary_problem(self) -> None:
        """Cancelling without looking the user up breaks the policy; the
        requirement stays, but the round is not marked down for it, or the
        prior requiring least would win."""
        skipped = _conversation("s")
        skipped = skipped[:1] + skipped[3:]  # no find_user call
        report = invent_facts(
            _vocabulary_then(CANCEL_NEEDS),
            _traces(_conversation("a"), skipped),
            user_tools={"message"},
            requirements=True,
            rounds=0,
        )
        cancel = next(c for c in report.candidates if c.name == "cancel_order")
        assert cancel.preconditions["authenticated"] is True
        assert cancel.contradicted == {"authenticated": True}
        assert report.report.replay.valid == 2
        assert not any("authenticated == True" in f for f in report.best.feedback)


# ---------------------------------------------------------------------------
# Entity-keyed facts (#294)
# ---------------------------------------------------------------------------

ORDER_STATUS = FactSpec(
    "order_status",
    "The status of each order, as last seen.",
    ("pending", "cancelled"),
    code=(
        "def label(history):\n"
        "    seen = {}\n"
        "    for e in history:\n"
        "        if e['tool'] in ('get_order', 'cancel_order') and not e['error']\\\n"
        "                and isinstance(e['result'], dict):\n"
        "            seen[e['result']['order_id']] = e['result']['status']\n"
        "    return seen\n"
    ),
    entity="order_id",
)


def _two_orders() -> list[dict[str, Any]]:
    """Look up two pending orders, then cancel the second."""
    return [
        _user("Cancel my pending order"),
        _call("find_user", {"email": "ana.lee@example.com"}, "c1"),
        _result("c1", {"user_id": "ana_lee_1234"}),
        _call("get_order", {"order_id": "ord_1"}, "c2"),
        _result("c2", {"order_id": "ord_1", "status": "pending"}),
        _call("get_order", {"order_id": "ord_2"}, "c3"),
        _result("c3", {"order_id": "ord_2", "status": "pending"}),
        _call("cancel_order", {"order_id": "ord_2"}, "c4"),
        _result("c4", {"order_id": "ord_2", "status": "cancelled"}),
    ]


class TestEntityFacts:
    def test_a_family_labels_one_fact_per_entity(self) -> None:
        (trace,) = label_traces(_traces(_two_orders()), [AUTHENTICATED, ORDER_STATUS])
        cancel = trace.steps[-1]
        assert cancel.node == "cancel_order"
        assert dict(cancel.args) == {"order_id": "ord_2"}
        assert cancel.before == {
            "authenticated": True,
            "order_status[ord_1]": "pending",
            "order_status[ord_2]": "pending",
        }
        assert cancel.update == {"order_status[ord_2]": "cancelled"}

    def test_induction_binds_the_family_to_the_named_order(self) -> None:
        labelled = label_traces(
            _traces(_two_orders(), _two_orders()), [AUTHENTICATED, ORDER_STATUS]
        )
        found = {
            c.name: c
            for c in distill_actions(
                labelled,
                facts=["authenticated", "order_status"],
                families=fact_families([AUTHENTICATED, ORDER_STATUS]),
            )
        }
        assert found["cancel_order"].preconditions == {
            "authenticated": True,
            "order_status[order_id]": "pending",
        }
        assert found["cancel_order"].effects == {"order_status[order_id]": "cancelled"}

    def test_an_undeclared_value_is_left_out_with_a_reason(self) -> None:
        value, problem = ORDER_STATUS.diagnose(
            [{"tool": "get_order", "args": {}, "error": None,
              "result": {"order_id": "o", "status": "shipped"}}]
        )  # fmt: skip
        assert value == {}
        assert (
            problem == "returned 'shipped' for o, not one of ['pending', 'cancelled']"
        )

    def test_a_family_must_return_a_mapping(self) -> None:
        broken = FactSpec("s", "d", ("a",), code="def label(history):\n    return 'a'\n",
                          entity="order_id")  # fmt: skip
        assert broken.diagnose([]) == (
            None,
            "returned 'a', not a dict of entity values",
        )

    def test_a_judged_fact_cannot_be_a_family(self) -> None:
        with pytest.raises(LabellerError, match="judged"):
            FactSpec("c", "d", question="Agreed?", entity="order_id")

    def test_a_proposal_can_declare_the_entity(self) -> None:
        proposed = _proposed(ORDER_STATUS).model_copy(update={"entity": "order_id"})
        assert FactSpec.from_proposal(proposed).entity == "order_id"
        assert "entity: order_id" in render_facts([ORDER_STATUS])

    def test_the_loop_with_entities_asks_for_them_and_binds(self) -> None:
        def answer(schema: type, prompt: str) -> Any:
            return FactProposal(
                facts=[_proposed(AUTHENTICATED),
                       _proposed(ORDER_STATUS).model_copy(update={"entity": "order_id"})],
                reasoning="",
            )  # fmt: skip

        model = ScriptedModel(answer)
        report = invent_facts(
            model,
            _traces(_two_orders(), _two_orders()),
            user_tools={"message"},
            entities=True,
            rounds=0,
        )
        assert "entity" in model.prompts[0]
        cancel = next(c for c in report.candidates if c.name == "cancel_order")
        assert cancel.preconditions["order_status[order_id]"] == "pending"
        assert report.report.replay.valid == 2

    def test_a_family_whose_argument_no_call_passes_is_fed_back(self) -> None:
        wrong = FactSpec(ORDER_STATUS.name, ORDER_STATUS.description,
                         ORDER_STATUS.values, code=ORDER_STATUS.code,
                         entity="order_number")  # fmt: skip
        model = ScriptedModel(
            lambda schema, prompt: FactProposal(
                facts=[_proposed(AUTHENTICATED),
                       _proposed(wrong).model_copy(update={"entity": "order_number"})],
                reasoning="",
            )  # fmt: skip
        )
        report = invent_facts(
            model, _traces(_two_orders()), user_tools={"message"}, entities=True,
            rounds=0,
        )  # fmt: skip
        assert (
            "order_status: no call passes order_number, so it never binds"
            in report.best.feedback
        )

    def test_a_requirement_names_a_family_by_its_lifted_key(self) -> None:
        model = ScriptedModel(
            lambda schema, prompt: _requirements(
                ("cancel_order", "order_status[order_id]", "pending")
            )
        )
        required = propose_requirements(
            model, [AUTHENTICATED, ORDER_STATUS], traces=_traces(_two_orders())
        )
        assert "- order_status[order_id] ('pending', 'cancelled')" in model.prompts[0]
        assert "(of the order_id the call names)" in model.prompts[0]
        assert required.requires["cancel_order"] == {
            "order_status[order_id]": "pending"
        }


class TestNoAnswer:
    """Tool-calling structured output returns None when the model calls no
    tool: that is fed back as a malformed answer, not a crash."""

    def test_a_proposal_with_no_answer_is_fed_back(self) -> None:
        proposal = propose_facts(
            ScriptedModel(lambda schema, prompt: None),
            _traces(_two_orders()),
            user_tools={"message"},
        )
        assert proposal.facts == ()
        ((what, why),) = proposal.rejected
        assert what == "(the answer)"
        assert why.startswith(
            "did not parse: the model returned no FactProposal (it called no tool)"
        )

    async def test_requirements_with_no_answer_are_discarded(self) -> None:
        required = await apropose_requirements(
            ScriptedModel(lambda schema, prompt: None),
            [AUTHENTICATED],
            traces=_traces(_two_orders()),
        )
        assert all(not r for r in required.requires.values())
        ((_, _, _, why),) = required.discarded
        assert why.startswith(
            "did not parse: the model returned no RequirementProposal"
        )
