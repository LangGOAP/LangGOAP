"""Fact invention on real τ²-bench retail conversations (#270).

The conversations are Exgentic's (see ``data/README.md``): Claude Opus 4.5
and Gemini 3 Pro serving τ² retail customers through MCP tools.  The agent
reaches the customer only through the ``message`` tool.

``python -m tutorial_examples.fact_invention`` re-records the proposer
(gpt-4.1) and judge (gpt-4o-mini) answers; it needs ``OPENAI_API_KEY``.
"""

from __future__ import annotations

import ast
import gzip
import json
from typing import Any

from langchain_core.language_models import BaseChatModel

from langgoap.distill import Trace, tools_from_genai, traces_from_genai
from langgoap.invent import InventionReport, invent_facts

from .retail_support import DATA, CassetteChatModel

MCP = "mcp__environment__"
USER_TOOLS = (MCP + "message",)
PROPOSER_CASSETTE = DATA / "fact_invention_proposer.json"
JUDGE_CASSETTE = DATA / "fact_invention_judge.json"


def spans() -> list[dict[str, Any]]:
    """Every span of the recorded conversations."""
    with gzip.open(DATA / "exgentic_tau2_retail.json.gz", "rt", encoding="utf-8") as f:
        rows = json.load(f)["traces"]
    return [span for row in rows for span in row["spans"]]


def policy(spans: list[dict[str, Any]]) -> str:
    """The retail policy, as the harness put it in the opening prompt."""
    first = json.loads(spans[0]["attributes"]["gen_ai.input.messages"])[0]
    text = first["parts"][0]["content"]
    start = text.index("Context: ") + len("Context: ")
    end = text.index("\n\nComplete this task")
    return str(ast.literal_eval(text[start:end])["policy"])


def environment_tools(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The τ² tools, without the harness's own."""
    return [t for t in tools_from_genai(spans) if str(t["name"]).startswith(MCP)]


def invent(
    model: BaseChatModel, judge: BaseChatModel, traces: list[Trace] | None = None
) -> InventionReport:
    """``invent_facts`` on the retail conversations with their policy."""
    all_spans = spans()
    tools = environment_tools(all_spans)
    return invent_facts(
        model,
        traces if traces is not None else traces_from_genai(all_spans),
        tools=tools,
        actions={str(t["name"]) for t in tools},
        policy=policy(all_spans),
        judge=judge,
        rounds=2,
        user_tools=USER_TOOLS,
    )


def replay_models() -> tuple[CassetteChatModel, CassetteChatModel]:
    return (
        CassetteChatModel(path=PROPOSER_CASSETTE),
        CassetteChatModel(path=JUDGE_CASSETTE),
    )


def record() -> InventionReport:
    from langchain_openai import ChatOpenAI

    proposer = CassetteChatModel(
        path=PROPOSER_CASSETTE, model=ChatOpenAI(model="gpt-4.1", temperature=0)
    )
    judge = CassetteChatModel(
        path=JUDGE_CASSETTE,
        model=ChatOpenAI(model="gpt-4o-mini", temperature=0),
        keep_requests=False,
    )
    report = invent(proposer, judge)
    proposer.save()
    judge.save()
    return report


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    report = record()
    for n, done in enumerate(report.rounds):
        print(f"round {n}: {[f.name for f in done.proposal.facts]}")
        for line in done.feedback:
            print("   ", line)
