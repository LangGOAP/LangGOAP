"""Distilling a LangGraph agent we did not write: the agents-from-scratch
email assistant (#269, #273).

The subject is ``langchain-ai/agents-from-scratch``'s ``email_assistant``
(MIT License, Copyright (c) 2026 LangChain, Inc.), fetched at a pinned
commit and run unmodified with its own gpt-4.1 calls: a triage router node
(``with_structured_output``) that ends the run or hands the email to a
ReAct responder subgraph over five tools.  Its runs should distill to one
router candidate and one candidate per tool the responder called.

Live: needs ``OPENAI_API_KEY``, network access and the ``langchain``
package, which LangGOAP does not depend on::

    uv run --with "langchain>=1" pytest -m api tests/integration/test_email_assistant_distill.py
"""

from __future__ import annotations

import io
import os
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from langgoap.distill import (
    ActionCandidate,
    Trace,
    distill_actions,
    distill_tool_actions,
    record_trace,
    tool_steps,
)

pytestmark = pytest.mark.api

COMMIT = "603fc7a4ac6119004f43894395e504a1fefcc6c0"
SOURCE = f"https://codeload.github.com/langchain-ai/agents-from-scratch/tar.gz/{COMMIT}"

#: From the subject's own dataset (``eval/email_dataset.py``): a question
#: to answer, a newsletter to ignore, a maintenance notice, and two
#: scheduling requests.
EMAILS = (1, 2, 3, 4, 10)
TOOLS = {
    "write_email",
    "schedule_meeting",
    "check_calendar_availability",
    "Done",
    "Question",
}


@pytest.fixture(scope="module")
def subject(tmp_path_factory: pytest.TempPathFactory) -> Any:
    pytest.importorskip("langchain")
    if not os.environ.get("OPENAI_API_KEY"):
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).parents[2] / ".env")
    if not os.environ.get("OPENAI_API_KEY"):
        pytest.skip("OPENAI_API_KEY is not set")
    # Downloaded code goes in its own empty directory.
    root = tmp_path_factory.mktemp("agents_from_scratch")
    with urllib.request.urlopen(SOURCE, timeout=60) as response:
        archive = response.read()
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(root, filter="data")
    (src,) = root.glob("agents-from-scratch-*/src")
    sys.path.insert(0, str(src))
    try:
        from email_assistant.email_assistant import email_assistant
        from email_assistant.eval import email_dataset
    finally:
        sys.path.remove(str(src))
    return email_assistant, email_dataset


@pytest.fixture(scope="module")
def traces(subject: Any) -> dict[int, Trace]:
    graph, dataset = subject
    return {
        n: record_trace(graph, {"email_input": dataset.email_inputs[n - 1]})
        for n in EMAILS
    }


def _by_name(candidates: list[ActionCandidate]) -> dict[str, ActionCandidate]:
    return {c.name: c for c in candidates}


def test_the_router_is_one_candidate_with_an_outcome_per_decision(
    subject: Any, traces: dict[int, Trace]
) -> None:
    _, dataset = subject
    nodes = _by_name(distill_actions(list(traces.values())))
    assert "triage_router" in nodes
    router = nodes["triage_router"]
    seen = {traces[n].final.get("classification_decision") for n in EMAILS}
    expected = {dataset.triage_outputs_list[n - 1] for n in EMAILS}
    assert seen == expected, "the subject's router disagreed with its own dataset"
    decided = {o.get("classification_decision") for o in router.outcomes} | {
        router.effects.get("classification_decision")
    }
    assert seen <= decided


def test_each_tool_the_responder_called_is_one_candidate(
    traces: dict[int, Trace],
) -> None:
    # The subject's dataset publishes expected tool calls alongside its
    # triage labels. Compare against those expectations as well as checking
    # that distillation emits one candidate per tool actually observed.
    from email_assistant.eval import email_dataset

    called = {
        s.tool for t in traces.values() for s in tool_steps(t, respond=None)
    }
    expected = {
        tool
        for n in EMAILS
        for tool in email_dataset.expected_tool_calls[n - 1]
    }
    assert {tool.lower() for tool in called} == {tool.lower() for tool in expected}
    assert called <= TOOLS
    tools = _by_name(distill_tool_actions(list(traces.values()), respond=None))
    assert set(tools) == called


def test_emails_the_router_dropped_called_no_tool(
    subject: Any, traces: dict[int, Trace]
) -> None:
    _, dataset = subject
    for n in EMAILS:
        if dataset.triage_outputs_list[n - 1] != "respond":
            assert tool_steps(traces[n], respond=None) == ()
