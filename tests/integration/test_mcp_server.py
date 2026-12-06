"""``langgoap mcp``: an MCP server coding assistants call to check catalogs (#160).

Three tools over a catalog referenced as ``module:variable`` (the CLI's
convention): ``langgoap_lint`` (the domain lint, #151),
``langgoap_plan_dry_run`` (plan without executing) and ``langgoap_explain``
(why no plan exists).  An assistant edits the catalog between calls, so
every call re-imports the referenced module.

The protocol tests run the real server over the MCP SDK's in-memory
transport.
"""

from __future__ import annotations

import json
import sys
import textwrap
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

pytest.importorskip("mcp")

from langgoap.cli.main import cli
from langgoap.integrations.mcp import (
    create_mcp_server,
    explain_goal,
    lint_catalog,
    plan_dry_run,
)


@asynccontextmanager
async def connected(server: Any) -> AsyncIterator[Any]:
    """An in-process client session on ``server``, on mcp 1.x or 2.x."""
    try:  # mcp 1.x
        from mcp.shared.memory import create_connected_server_and_client_session
    except ImportError:
        from mcp import Client

        async with Client(server) as client:
            yield client
    else:
        async with create_connected_server_and_client_session(
            server._mcp_server
        ) as session:
            yield session


def is_error(result: Any) -> bool:
    """mcp 2 renamed the result fields to snake_case."""
    return bool(getattr(result, "is_error", None) or getattr(result, "isError", None))


def payload(result: Any) -> Any:
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    return structured or json.loads(result.content[0].text)


CATALOG = """
from langgoap import ActionSpec, GoalSpec

ACTIONS = [
    ActionSpec("research", {}, {"has_notes": True}),
    ActionSpec("draft", {"has_notes": True}, {"has_draft": True}, cost=2.0),
    ActionSpec("publish", {"has_draft": True, "approved": True}, {"published": True}),
]
DRAFT_GOAL = GoalSpec({"has_draft": True})
PUBLISH_GOAL = GoalSpec({"published": True})
"""


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    path = tmp_path / "mcp_catalog.py"
    path.write_text(textwrap.dedent(CATALOG))
    return path


class TestTools:
    def test_lint_reports_findings(self, catalog: Path) -> None:
        report = lint_catalog("mcp_catalog:ACTIONS", goal="mcp_catalog:PUBLISH_GOAL")
        codes = {f["code"] for f in report["findings"]}
        assert "unproducible-precondition" in codes  # nobody sets "approved"
        assert report["errors"] == 0
        assert report["ok"] is True

    def test_lint_flags_errors(self, catalog: Path) -> None:
        catalog.write_text(
            textwrap.dedent(CATALOG).replace(
                'ActionSpec("draft"', 'ActionSpec("research"'
            )
        )
        report = lint_catalog("mcp_catalog:ACTIONS")
        assert report["ok"] is False and report["errors"] >= 1
        assert "duplicate-action" in {f["code"] for f in report["findings"]}

    def test_dry_run_plans_without_executing(self, catalog: Path) -> None:
        result = plan_dry_run("mcp_catalog:ACTIONS", goal="mcp_catalog:DRAFT_GOAL")
        assert result["found"] is True
        assert result["actions"] == ["research", "draft"]
        assert result["total_cost"] == 3.0
        assert result["expected_states"][-1]["has_draft"] is True
        assert result["nodes_explored"] >= 1

    def test_goal_and_world_state_can_be_inline(self, catalog: Path) -> None:
        result = plan_dry_run(
            "mcp_catalog:ACTIONS",
            goal={"published": True},
            world_state={"approved": True},
        )
        assert result["actions"] == ["research", "draft", "publish"]

    def test_dry_run_without_a_plan_explains(self, catalog: Path) -> None:
        result = plan_dry_run("mcp_catalog:ACTIONS", goal={"published": True})
        assert result["found"] is False
        assert "approved" in json.dumps(result["explanation"])

    def test_explain(self, catalog: Path) -> None:
        explained = explain_goal("mcp_catalog:ACTIONS", goal={"published": True})
        assert explained["plannable"] is False
        assert explained["missing_preconditions"]
        assert explained["suggestion"]
        ok = explain_goal("mcp_catalog:ACTIONS", goal={"has_draft": True})
        assert ok == {"plannable": True}

    def test_each_call_sees_the_edited_catalog(self, catalog: Path) -> None:
        assert not plan_dry_run("mcp_catalog:ACTIONS", goal={"published": True})[
            "found"
        ]
        catalog.write_text(
            textwrap.dedent(CATALOG).replace(
                'ActionSpec("research", {}, {"has_notes": True}),',
                'ActionSpec("research", {}, {"has_notes": True}),\n'
                '    ActionSpec("approve", {"has_draft": True}, {"approved": True}),',
            )
        )
        result = plan_dry_run("mcp_catalog:ACTIONS", goal={"published": True})
        assert result["found"] is True and "approve" in result["actions"]

    def test_refs_into_one_module_share_one_execution(self, catalog: Path) -> None:
        """An Enum (or any identity-compared value) in the actions and the
        goal must be the same object: the module runs once per call."""
        (catalog.parent / "enum_catalog.py").write_text(textwrap.dedent("""
            from enum import Enum
            from langgoap import ActionSpec, GoalSpec

            class S(Enum):
                DONE = 1

            ACTIONS = [ActionSpec("finish", {}, {"s": S.DONE})]
            GOAL = GoalSpec({"s": S.DONE})
            START = {"s": None}
            """))
        result = plan_dry_run("enum_catalog:ACTIONS", "enum_catalog:GOAL")
        assert result["found"] is True, result
        lint = lint_catalog("enum_catalog:ACTIONS", "enum_catalog:GOAL")
        assert lint["ok"] is True, lint
        explained = explain_goal(
            "enum_catalog:ACTIONS", "enum_catalog:GOAL", "enum_catalog:START"
        )
        assert explained == {"plannable": True}

    def test_a_catalog_does_not_inherit_postponed_annotations(
        self, catalog: Path
    ) -> None:
        (catalog.parent / "annotated_catalog.py").write_text(textwrap.dedent("""
            from langgoap import ActionSpec

            def f(x: int) -> None: ...

            ANNOTATION = f.__annotations__["x"]
            ACTIONS = [ActionSpec("a", {}, {"done": True})]
            """))
        plan_dry_run("annotated_catalog:ACTIONS", goal={"done": True})
        assert sys.modules["annotated_catalog"].ANNOTATION is int

    def test_expected_states_with_non_string_keys_serialize(
        self, catalog: Path
    ) -> None:
        (catalog.parent / "tuple_catalog.py").write_text(textwrap.dedent("""
            from langgoap import ActionSpec

            ACTIONS = [ActionSpec("a", {}, {"done": True, ("x", 1): "pair"})]
            """))
        result = plan_dry_run("tuple_catalog:ACTIONS", goal={"done": True})
        assert result["found"] is True
        assert result["expected_states"][-1]["('x', 1)"] == "pair"
        json.dumps(result)  # the whole result is JSON

    def test_bad_references_say_what_is_wrong(self, catalog: Path) -> None:
        with pytest.raises(ValueError, match="module.path:variable"):
            lint_catalog("mcp_catalog")
        with pytest.raises(TypeError, match="list\\[ActionSpec\\]"):
            lint_catalog("mcp_catalog:DRAFT_GOAL")
        with pytest.raises(TypeError, match="goal"):
            plan_dry_run("mcp_catalog:ACTIONS", goal=["published"])  # type: ignore[arg-type]

    def test_a_json_file_whose_path_has_a_colon_is_read_as_a_file(
        self, catalog: Path
    ) -> None:
        # Like a Windows path (C:\...\state.json): the colon is not a
        # module:variable separator when the path names an existing file.
        state = catalog.parent / "state:approved.json"
        state.write_text(json.dumps({"approved": True}))
        result = plan_dry_run(
            "mcp_catalog:ACTIONS", goal={"published": True}, world_state=str(state)
        )
        assert result["found"] is True, result
        assert result["actions"] == ["research", "draft", "publish"]

    def test_concurrent_calls_into_one_module_do_not_race(self, catalog: Path) -> None:
        """streamable-http may serve calls on several threads: re-executing
        a module while another call is reading it must not break either."""
        (catalog.parent / "slow_catalog.py").write_text(textwrap.dedent("""
            import time
            from enum import Enum
            from langgoap import ActionSpec, GoalSpec

            class S(Enum):
                DONE = 1

            ACTIONS = [ActionSpec("finish", {}, {"s": S.DONE})]
            time.sleep(0.02)  # widen the window between ACTIONS and GOAL
            GOAL = GoalSpec({"s": S.DONE})
            """))

        def call(_: int) -> dict[str, Any]:
            return plan_dry_run("slow_catalog:ACTIONS", "slow_catalog:GOAL")

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(call, range(16)))
        assert all(r["found"] for r in results), results


class TestProtocol:
    async def test_tools_are_listed_and_callable(self, catalog: Path) -> None:
        server = create_mcp_server()
        async with connected(server) as client:
            tools = await client.list_tools()
            names = {t.name for t in tools.tools}
            assert names == {
                "langgoap_lint",
                "langgoap_plan_dry_run",
                "langgoap_explain",
            }
            result = await client.call_tool(
                "langgoap_plan_dry_run",
                {"actions": "mcp_catalog:ACTIONS", "goal": {"has_draft": True}},
            )
            assert not is_error(result)
            assert payload(result)["actions"] == ["research", "draft"]

    async def test_world_state_can_be_a_reference(self, catalog: Path) -> None:
        catalog.write_text(textwrap.dedent(CATALOG) + "START = {'approved': True}\n")
        server = create_mcp_server()
        async with connected(server) as client:
            result = await client.call_tool(
                "langgoap_plan_dry_run",
                {
                    "actions": "mcp_catalog:ACTIONS",
                    "goal": {"published": True},
                    "world_state": "mcp_catalog:START",
                },
            )
            assert not is_error(result), result.content
            assert payload(result)["actions"] == ["research", "draft", "publish"]

    async def test_a_bad_reference_is_a_tool_error(self, catalog: Path) -> None:
        server = create_mcp_server()
        async with connected(server) as client:
            result = await client.call_tool(
                "langgoap_lint", {"actions": "no_such_module:ACTIONS"}
            )
            assert is_error(result)


def test_cli_command_is_registered() -> None:
    result = CliRunner().invoke(cli, ["mcp", "--help"])
    assert result.exit_code == 0
    assert "stdio" in result.output


async def test_langgoap_mcp_serves_over_stdio(catalog: Path) -> None:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    params = StdioServerParameters(
        command=sys.executable,
        args=["-c", "from langgoap.cli.main import cli; cli()", "mcp"],
        cwd=str(catalog.parent),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "langgoap_lint", {"actions": "mcp_catalog:ACTIONS"}
            )
            assert not is_error(result)
            assert payload(result)["ok"] is True
