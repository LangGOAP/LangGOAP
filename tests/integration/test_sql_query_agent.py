r"""Integration test for the Text-to-SQL agent tutorial (Tier 2).

Ports deepagents' ``examples/text-to-sql-agent``: the model reads the
schema, writes a read-only query, runs it, rewrites it when it fails, and
answers in prose.  GOAP replaces the orchestration (which step runs next
and when to go back), not the model: the SQL is always the model's.

The battery covers:

- **Sequencing** — the query cannot be drafted before the schema is read.
- **Recovery** — a query that fails is reported as state (``sql_error``);
  the observer sees the deviation and the planner routes back through
  ``draft_query``, whose prompt carries the failed SQL and the error, as
  the original's "if a query fails, analyze the error and rewrite".
- **Read-only access** — ``run_query`` refuses anything but a single
  ``SELECT``, as the original's safety rules require.
- **``effect_validator``** — a query that runs but returns no rows is
  rejected.

The hermetic tests script the chat model so the planning behavior is
pinned exactly; the ``api`` tests run gpt-4o-mini against the same
in-memory database.  The tutorial file is
``examples/tutorials/tutorial_examples/sql_query_agent.py``.
"""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import BaseMessage
from tutorial_examples.data.sql_query_instance import EXPECTED_TOP_SPENDERS
from tutorial_examples.sql_query_agent import (
    TYPO_SQL,
    build_in_memory_db,
    sql_query_agent_actions,
    sql_query_agent_goal,
    sql_query_agent_start,
)

from langgoap import GoapGraph
from langgoap.interpreter import GoalInterpreter, InterpretedGoal
from langgoap.planner.astar import plan as astar_plan
from langgoap.state import PlanningState
from langgoap.testing import FakeStructuredModel

QUESTION = "Who are the three customers who have spent the most?"

GOOD_SQL = """SELECT c.FirstName || ' ' || c.LastName AS Name,
       ROUND(SUM(i.Total), 2) AS Spent
FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId
GROUP BY c.CustomerId
ORDER BY Spent DESC
LIMIT 3"""

ANSWER = "Helena Holý, Richard Cunningham and Luís Gonçalves spent the most."

EXPECTED_ROWS = [list(row) for row in EXPECTED_TOP_SPENDERS]


class _RecordingChatModel(FakeListChatModel):
    """Scripted replies, and the prompts that produced them."""

    prompts: list[str] = []

    def _call(self, messages: list[BaseMessage], *args: Any, **kwargs: Any) -> str:
        self.prompts.append("\n".join(str(m.content) for m in messages))
        return super()._call(messages, *args, **kwargs)


def _llm(*replies: str) -> _RecordingChatModel:
    return _RecordingChatModel(responses=list(replies), prompts=[])


def _names(result: dict[str, Any]) -> list[str]:
    return [h.action_name for h in result["execution_history"]]


class TestSqlQueryAgentPlanning:
    """Sequencing falls out of preconditions."""

    def test_fresh_question_plans_schema_draft_run_answer(self) -> None:
        actions = sql_query_agent_actions(build_in_memory_db(), _llm())
        plan_obj = astar_plan(
            PlanningState.from_dict(sql_query_agent_start(QUESTION)),
            sql_query_agent_goal(),
            actions,
        )
        assert plan_obj is not None
        assert plan_obj.action_names == [
            "explore_schema",
            "draft_query",
            "run_query",
            "format_answer",
        ]

    def test_a_query_handed_over_is_run_without_reading_the_schema(self) -> None:
        actions = sql_query_agent_actions(build_in_memory_db(), _llm())
        plan_obj = astar_plan(
            PlanningState.from_dict(sql_query_agent_start(QUESTION, sql=TYPO_SQL)),
            sql_query_agent_goal(),
            actions,
        )
        assert plan_obj is not None
        assert plan_obj.action_names == ["run_query", "format_answer"]

    def test_without_schema_exploration_no_query_can_be_drafted(self) -> None:
        actions = [
            a
            for a in sql_query_agent_actions(build_in_memory_db(), _llm())
            if a.name != "explore_schema"
        ]
        plan_obj = astar_plan(
            PlanningState.from_dict(sql_query_agent_start(QUESTION)),
            sql_query_agent_goal(),
            actions,
        )
        assert plan_obj is None


class TestSqlQueryAgentEndToEnd:
    """The full loop with a scripted model."""

    def test_answers_with_the_query_the_model_wrote(self) -> None:
        llm = _llm(GOOD_SQL, ANSWER)
        result = GoapGraph(
            actions=sql_query_agent_actions(build_in_memory_db(), llm)
        ).invoke(
            goal=sql_query_agent_goal(), world_state=sql_query_agent_start(QUESTION)
        )

        assert result["status"] == "goal_achieved"
        ws = result["world_state"]
        assert ws["sql"] == GOOD_SQL
        assert ws["results"] == EXPECTED_ROWS
        assert ws["columns"] == ["Name", "Spent"]
        assert ws["answer"] == ANSWER
        assert _names(result) == [
            "explore_schema",
            "draft_query",
            "run_query",
            "format_answer",
        ]

    def test_the_draft_prompt_carries_the_schema_and_the_question(self) -> None:
        llm = _llm(GOOD_SQL, ANSWER)
        GoapGraph(actions=sql_query_agent_actions(build_in_memory_db(), llm)).invoke(
            goal=sql_query_agent_goal(), world_state=sql_query_agent_start(QUESTION)
        )
        draft_prompt = llm.prompts[0]
        assert QUESTION in draft_prompt
        assert "CREATE TABLE Customer" in draft_prompt
        assert "FirstName" in draft_prompt
        # Sample rows, as SQLDatabase(sample_rows_in_table_info=3) gives them.
        assert "Gonçalves" in draft_prompt

    def test_a_failing_query_is_rewritten_from_its_error(self) -> None:
        llm = _llm(GOOD_SQL, ANSWER)
        result = GoapGraph(
            actions=sql_query_agent_actions(build_in_memory_db(), llm)
        ).invoke(
            goal=sql_query_agent_goal(),
            world_state=sql_query_agent_start(QUESTION, sql=TYPO_SQL),
        )

        assert result["status"] == "goal_achieved"
        assert result["replan_count"] == 1
        assert _names(result) == [
            "run_query",
            "explore_schema",
            "draft_query",
            "run_query",
            "format_answer",
        ]
        rewrite_prompt = llm.prompts[0]
        assert TYPO_SQL in rewrite_prompt
        assert "no such column: c.Frst_Name" in rewrite_prompt
        assert result["world_state"]["results"] == EXPECTED_ROWS
        assert result["world_state"]["sql_error"] is None

    def test_a_write_statement_is_refused_and_redrafted(self) -> None:
        conn = build_in_memory_db()
        llm = _llm("DELETE FROM Customer", GOOD_SQL, ANSWER)
        result = GoapGraph(actions=sql_query_agent_actions(conn, llm)).invoke(
            goal=sql_query_agent_goal(), world_state=sql_query_agent_start(QUESTION)
        )

        assert result["status"] == "goal_achieved"
        assert conn.execute("SELECT COUNT(*) FROM Customer").fetchone()[0] == 5
        assert "read-only" in llm.prompts[1]
        assert result["world_state"]["results"] == EXPECTED_ROWS

    def test_two_statements_are_refused(self) -> None:
        conn = build_in_memory_db()
        llm = _llm("SELECT 1; DROP TABLE Invoice", GOOD_SQL, ANSWER)
        result = GoapGraph(actions=sql_query_agent_actions(conn, llm)).invoke(
            goal=sql_query_agent_goal(), world_state=sql_query_agent_start(QUESTION)
        )

        assert result["status"] == "goal_achieved"
        assert conn.execute("SELECT COUNT(*) FROM Invoice").fetchone()[0] == 14

    def test_a_fenced_reply_is_unwrapped(self) -> None:
        llm = _llm(f"```sql\n{GOOD_SQL}\n```", ANSWER)
        result = GoapGraph(
            actions=sql_query_agent_actions(build_in_memory_db(), llm)
        ).invoke(
            goal=sql_query_agent_goal(), world_state=sql_query_agent_start(QUESTION)
        )

        assert result["world_state"]["sql"] == GOOD_SQL

    async def test_ainvoke_end_to_end(self) -> None:
        llm = _llm(GOOD_SQL, ANSWER)
        result = await GoapGraph(
            actions=sql_query_agent_actions(build_in_memory_db(), llm)
        ).ainvoke(
            goal=sql_query_agent_goal(), world_state=sql_query_agent_start(QUESTION)
        )

        assert result["status"] == "goal_achieved"
        assert result["world_state"]["results"] == EXPECTED_ROWS


class TestSqlQueryAgentEffectValidator:
    """A query that runs but returns nothing is not an answer."""

    def test_empty_result_is_rejected_and_not_answered(self) -> None:
        llm = _llm(GOOD_SQL, ANSWER)
        result = GoapGraph(
            actions=sql_query_agent_actions(build_in_memory_db(seed=False), llm)
        ).invoke(
            goal=sql_query_agent_goal(), world_state=sql_query_agent_start(QUESTION)
        )

        assert result["status"] != "goal_achieved"
        run = [h for h in result["execution_history"] if h.action_name == "run_query"]
        assert run and run[-1].success is False
        assert "answer" not in result["world_state"]

    def test_validator_is_attached_to_run_query(self) -> None:
        actions = {
            a.name: a for a in sql_query_agent_actions(build_in_memory_db(), _llm())
        }
        assert actions["run_query"].effect_validator is not None


class TestSqlQueryAgentNaturalLanguage:
    """NL intake via FakeStructuredModel + GoalInterpreter."""

    @staticmethod
    def _interpreted() -> InterpretedGoal:
        return InterpretedGoal(
            conditions={"answered": True},
            constraints=[],
            objectives=[],
            reasoning="The user wants an answer, so answered must be True.",
        )

    def test_every_action_is_described_for_the_interpreter(self) -> None:
        """The goal interpreter shows each action's description to the model."""
        for action in sql_query_agent_actions(build_in_memory_db(), _llm()):
            assert action.metadata.get("description"), action.name

    def test_nl_request_produces_runnable_goal(self) -> None:
        actions = sql_query_agent_actions(build_in_memory_db(), _llm(GOOD_SQL, ANSWER))
        goal = GoalInterpreter(
            llm=FakeStructuredModel(response=self._interpreted()), actions=actions
        ).interpret(QUESTION)
        assert goal.conditions == {"answered": True}

        result = GoapGraph(actions=actions).invoke(
            goal=goal, world_state=sql_query_agent_start(QUESTION)
        )
        assert result["status"] == "goal_achieved"
        assert result["world_state"]["results"] == EXPECTED_ROWS


@pytest.mark.api
class TestSqlQueryAgentWithLLM:
    """gpt-4o-mini writes the SQL, as the original's model does."""

    @pytest.fixture
    def llm(self) -> Any:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model="gpt-4o-mini", temperature=0)

    @staticmethod
    def _assert_top_spenders(result: dict[str, Any]) -> None:
        assert result["status"] == "goal_achieved"
        rows = result["world_state"]["results"]
        assert len(rows) == 3
        for row, (name, spent) in zip(rows, EXPECTED_TOP_SPENDERS):
            assert name in " ".join(str(v) for v in row)
            assert any(
                isinstance(v, float) and v == pytest.approx(spent, abs=0.01)
                for v in row
            ), row
        answer = result["world_state"]["answer"]
        assert all(name.split()[-1] in answer for name, _ in EXPECTED_TOP_SPENDERS)

    def test_model_writes_a_query_that_answers(self, llm: Any) -> None:
        result = GoapGraph(
            actions=sql_query_agent_actions(build_in_memory_db(), llm)
        ).invoke(
            goal=sql_query_agent_goal(), world_state=sql_query_agent_start(QUESTION)
        )
        self._assert_top_spenders(result)

    def test_model_repairs_a_failing_query(self, llm: Any) -> None:
        result = GoapGraph(
            actions=sql_query_agent_actions(build_in_memory_db(), llm)
        ).invoke(
            goal=sql_query_agent_goal(),
            world_state=sql_query_agent_start(QUESTION, sql=TYPO_SQL),
        )
        self._assert_top_spenders(result)
        assert result["replan_count"] == 1

    def test_model_reads_the_goal_from_the_request(self, llm: Any) -> None:
        result = GoapGraph(
            actions=sql_query_agent_actions(build_in_memory_db(), llm)
        ).invoke_nl(QUESTION, llm=llm, world_state=sql_query_agent_start(QUESTION))
        assert dict(result["goal"].conditions) == {"answered": True}
        self._assert_top_spenders(result)
