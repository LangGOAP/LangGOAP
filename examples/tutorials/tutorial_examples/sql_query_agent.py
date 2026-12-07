r"""Text-to-SQL agent — Tier 2 tutorial translating deepagents' example.

Ports ``https://github.com/langchain-ai/deepagents/blob/HEAD/examples/text-to-sql-agent``.
There one model, steered by ``AGENTS.md`` and two skills, lists the
tables, reads their schemas, writes a query, runs it, rewrites it when it
fails, and answers in prose, with read-only access.  Here each of those
phases is an :class:`~langgoap.ActionSpec`, and GOAP decides which runs
next.  The model still does the thinking: it writes every query and the
final answer.

1. **Sequencing** — ``draft_query`` preconditions on ``schema_known``, so
   the schema is read first.
2. **Recovery** — ``run_query`` reports a failing or refused query as
   state (``answer_ready=False`` with ``sql_error``).  The observer sees
   the deviation, and the planner routes back through ``draft_query``,
   whose prompt carries the failed SQL and the error: the original's
   "if a query fails, analyze the error and rewrite".
3. **Read-only access** — ``run_query`` executes a single ``SELECT`` (or
   ``WITH ... SELECT``) and refuses anything else, as the original's
   safety rules require.
4. **``effect_validator``** — a query that runs but returns no rows is
   rejected: it ran, but it did not answer.

The database is an in-memory :mod:`sqlite3` connection seeded from
:mod:`tutorial_examples.data.sql_query_instance`, so the notebook and the
tests share one source of truth and never touch disk.
"""

from __future__ import annotations

import re
import sqlite3
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from langgoap import ActionSpec, GoalSpec

from .data.sql_query_instance import (
    CUSTOMER_ROWS,
    INVOICE_ROWS,
    SCHEMA_DDL,
)

# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------


def build_in_memory_db(*, seed: bool = True) -> sqlite3.Connection:
    """Return a fresh in-memory SQLite connection seeded from the fixture.

    ``check_same_thread=False`` is set so the async executor can run
    actions from a worker thread — the tutorial never issues concurrent
    writes so this relaxation is safe.

    Args:
        seed: When True (default), insert the fixture rows.  Pass
            ``False`` to exercise the empty-database branch in tests.
    """
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    for ddl in SCHEMA_DDL:
        conn.execute(ddl)
    if seed:
        conn.executemany("INSERT INTO Customer VALUES (?, ?, ?, ?)", CUSTOMER_ROWS)
        conn.executemany("INSERT INTO Invoice VALUES (?, ?, ?)", INVOICE_ROWS)
        conn.commit()
    return conn


# A query with a misspelled column (``Frst_Name``), as a person might hand
# over.  The notebook starts from it to show the model repairing a query
# from sqlite's error message.
TYPO_SQL = """
SELECT c.Frst_Name, SUM(i.Total) AS Spent
FROM Customer c JOIN Invoice i ON c.CustomerId = i.CustomerId
GROUP BY c.CustomerId
ORDER BY Spent DESC
LIMIT 3
""".strip()

SAMPLE_ROWS = 3

# The original's AGENTS.md "Query Guidelines" and "Safety Rules".
_DRAFT_PROMPT = """You write SQLite queries for a digital media store database.

Given a question and the database schema, reply with one SQL query and
nothing else: no explanation and no code fences.

- Write a single read-only SELECT statement (WITH ... SELECT is fine).
  Never INSERT, UPDATE, DELETE, DROP, ALTER, TRUNCATE or CREATE.
- Limit results to 5 rows unless the question asks for a number.
- Order results by the relevant columns.
- Query only the columns the question needs, not SELECT *.
- Use only tables and columns that appear in the schema."""

_ANSWER_PROMPT = (
    "You answer questions about a database from the result of a SQL query. "
    "Answer the question in one or two clear sentences, using the values in "
    "the result. Do not mention SQL."
)

_FENCE = re.compile(r"^```[a-zA-Z]*\s*\n?(.*?)\n?```$", re.S)
_READ_ONLY_START = re.compile(r"^\s*(SELECT|WITH)\b", re.I)


# ---------------------------------------------------------------------------
# Execute callables
# ---------------------------------------------------------------------------


def _describe_schema(conn: sqlite3.Connection) -> tuple[list[str], str]:
    """Table names and each table's DDL with sample rows.

    The same shape as ``SQLDatabase(sample_rows_in_table_info=3)``, which
    the original's ``sql_db_schema`` tool returns.
    """
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    blocks = []
    for name, ddl in rows:
        cursor = conn.execute(f'SELECT * FROM "{name}" LIMIT {SAMPLE_ROWS}')
        header = "\t".join(d[0] for d in cursor.description)
        samples = "\n".join("\t".join(str(v) for v in r) for r in cursor.fetchall())
        blocks.append(
            f"{ddl.strip()}\n\n/*\n{SAMPLE_ROWS} rows from {name} table:\n"
            f"{header}\n{samples}\n*/"
        )
    return [r[0] for r in rows], "\n\n".join(blocks)


def _make_explore_schema(conn: sqlite3.Connection) -> Any:
    def execute(ws: dict[str, Any]) -> dict[str, Any]:
        tables, schema = _describe_schema(conn)
        return {"schema_known": True, "tables": tables, "schema": schema}

    return execute


def _unfence(text: str) -> str:
    text = text.strip()
    match = _FENCE.match(text)
    return (match.group(1) if match else text).strip().rstrip(";").strip()


def _make_draft_query(llm: BaseChatModel) -> Any:
    def execute(ws: dict[str, Any]) -> dict[str, Any]:
        request = f"Question: {ws['question']}\n\nSchema:\n{ws['schema']}"
        if ws.get("sql_error"):
            request += (
                f"\n\nThis query failed:\n{ws['failed_sql']}\n\n"
                f"Error: {ws['sql_error']}\n\nWrite a corrected query."
            )
        reply = llm.invoke(
            [SystemMessage(content=_DRAFT_PROMPT), HumanMessage(content=request)]
        )
        return {"sql_drafted": True, "sql": _unfence(str(reply.content))}

    return execute


def _read_only_problem(sql: str) -> str | None:
    """Why *sql* may not run, or ``None`` when it is one read-only query."""
    if not _READ_ONLY_START.match(sql):
        return "refused: access is read-only, so only a SELECT query may run"
    if not sqlite3.complete_statement(sql + ";") or ";" in sql.rstrip(";"):
        return "refused: send exactly one statement"
    return None


def _make_run_query(conn: sqlite3.Connection) -> Any:
    def execute(ws: dict[str, Any]) -> dict[str, Any]:
        sql = ws["sql"]
        problem = _read_only_problem(sql)
        if problem is None:
            try:
                cursor = conn.execute(sql)
                rows = [list(r) for r in cursor.fetchall()]
                columns = [d[0] for d in cursor.description or ()]
            except sqlite3.Error as exc:
                problem = f"{type(exc).__name__}: {exc}"
        if problem is not None:
            # Not an answer: report why, and send planning back to drafting.
            return {
                "answer_ready": False,
                "sql_drafted": False,
                "failed_sql": sql,
                "sql_error": problem,
            }
        return {
            "answer_ready": True,
            "results": rows,
            "columns": columns,
            "sql_error": None,
        }

    return execute


def _results_non_empty(pre_state: dict[str, Any], post_state: dict[str, Any]) -> bool:
    """Effect validator: a query that ran must have returned rows.

    A query that failed is not judged here: ``run_query`` reported it as
    ``answer_ready=False``, which the observer handles by replanning.
    """
    if not post_state.get("answer_ready"):
        return True
    results = post_state.get("results")
    return isinstance(results, list) and len(results) > 0


def _make_format_answer(llm: BaseChatModel) -> Any:
    def execute(ws: dict[str, Any]) -> dict[str, Any]:
        table = "\n".join(
            ["\t".join(ws["columns"])]
            + ["\t".join(str(v) for v in row) for row in ws["results"]]
        )
        reply = llm.invoke(
            [
                SystemMessage(content=_ANSWER_PROMPT),
                HumanMessage(content=f"Question: {ws['question']}\n\nResult:\n{table}"),
            ]
        )
        return {"answered": True, "answer": str(reply.content).strip()}

    return execute


# ---------------------------------------------------------------------------
# Action / goal factories
# ---------------------------------------------------------------------------


def sql_query_agent_actions(
    conn: sqlite3.Connection, llm: BaseChatModel
) -> list[ActionSpec]:
    """Return the GOAP action list bound to *conn* and *llm*.

    - ``explore_schema`` — table DDL plus sample rows (a tool, as the
      original's ``sql_db_list_tables`` / ``sql_db_schema``).
    - ``draft_query`` — the model writes the SQL, or rewrites it from the
      error when the last query failed.
    - ``run_query`` — runs one read-only query; a failure or refusal is
      reported as state so the planner goes back to drafting.  Its
      ``effect_validator`` rejects an empty result.
    - ``format_answer`` — the model answers the question from the rows.
    """
    return [
        ActionSpec(
            name="explore_schema",
            preconditions={"schema_known": False},
            effects={"schema_known": True},
            execute=_make_explore_schema(conn),
            metadata={"description": "Read the table definitions and sample rows."},
        ),
        ActionSpec(
            name="draft_query",
            preconditions={"schema_known": True, "sql_drafted": False},
            effects={"sql_drafted": True},
            execute=_make_draft_query(llm),
            metadata={"description": "Write a SQL query for the question."},
        ),
        ActionSpec(
            name="run_query",
            preconditions={"sql_drafted": True, "answer_ready": False},
            effects={"answer_ready": True},
            execute=_make_run_query(conn),
            effect_validator=_results_non_empty,
            metadata={"description": "Run the query; answer_ready means rows came back."},
        ),
        ActionSpec(
            name="format_answer",
            preconditions={"answer_ready": True, "answered": False},
            effects={"answered": True},
            execute=_make_format_answer(llm),
            metadata={
                "description": (
                    "Answer the user's question in prose; answered means the "
                    "user has their answer."
                )
            },
        ),
    ]


def sql_query_agent_start(question: str, *, sql: str | None = None) -> dict[str, Any]:
    """Initial world state for *question*.

    Args:
        question: The natural-language question.
        sql: A query someone already wrote.  The planner then runs it
            first and reads the schema only if it has to be rewritten.
    """
    return {
        "question": question,
        "schema_known": False,
        "sql_drafted": sql is not None,
        "answer_ready": False,
        "answered": False,
        **({"sql": sql} if sql is not None else {}),
    }


def sql_query_agent_goal() -> GoalSpec:
    """Goal: answer the user's question."""
    return GoalSpec(conditions={"answered": True})
