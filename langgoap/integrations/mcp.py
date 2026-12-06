"""An MCP server for checking LangGOAP catalogs from a coding assistant (#160).

``langgoap mcp`` (extra: ``pip install 'langgoap[mcp]'``) serves three tools
over the Model Context Protocol, so an assistant that writes a catalog can
check it the way the ``langgoap`` CLI does:

* ``langgoap_lint``: the domain lint (:func:`langgoap.lint.validate_domain`).
* ``langgoap_plan_dry_run``: plan a goal from a start state, without
  executing anything.
* ``langgoap_explain``: why the planner finds no plan
  (:func:`langgoap.planner.explain.explain_no_plan`).

Catalogs and goals are ``module:variable`` references, resolved from the
server's working directory as the CLI does.  The assistant edits files
between calls, so each call re-executes the referenced module from source
(modules *it* imports stay cached).  Importing a module runs its code: serve
only projects you would run yourself.

The tool bodies are plain functions (:func:`lint_catalog`,
:func:`plan_dry_run`, :func:`explain_goal`) usable without MCP.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

from langgoap.cli._loader import load_actions, load_goal, load_world_state
from langgoap.goals import GoalSpec
from langgoap.lint import LintSeverity, validate_domain
from langgoap.planner.astar import plan
from langgoap.planner.explain import explain_no_plan
from langgoap.state import PlanningState

if TYPE_CHECKING:
    from mcp.server.mcpserver import MCPServer

#: A goal: a ``module:variable`` reference to a ``GoalSpec``, or conditions.
GoalInput = Union[str, Mapping[str, Any]]
#: A start state: a reference, a JSON object string or file, or a mapping.
WorldStateInput = Union[str, Mapping[str, Any]]

_INSTRUCTIONS = (
    "Check LangGOAP action catalogs. Pass catalogs as 'module:variable' "
    "references to a list[ActionSpec], resolved from the server's working "
    "directory; goals as a 'module:variable' GoalSpec or an object of "
    "conditions; start states as an object, a 'module:variable' dict or a "
    "JSON file path. Run langgoap_lint after editing "
    "a catalog, langgoap_plan_dry_run to see the plan for a goal, and "
    "langgoap_explain when no plan is found."
)


# ---------------------------------------------------------------------------
# Loading, fresh on every call
# ---------------------------------------------------------------------------

#: Serialises loading: re-executing a module swaps its ``sys.modules``
#: entry, and the tool bodies may run on several threads (a host calling
#: them directly, or an MCP SDK that moves sync tools off the event loop).
#: Held from a call's first fresh import to its last attribute lookup, so
#: one call never reads a module another call is re-executing.
_LOAD_LOCK = threading.Lock()


def _import_fresh(ref: str, fresh: set[str]) -> None:
    """Re-execute the module ``ref`` names from source, bypassing caches.

    ``fresh`` holds the modules already re-executed by this tool call: each
    runs once per call, so the actions, goal and world state it defines
    share one set of classes (an ``Enum`` member in an effect must be the
    very member the goal names).
    """
    if ":" not in ref:
        return  # the loader raises the descriptive error
    module_path = ref.split(":", 1)[0]
    if module_path in fresh:
        return
    cwd = str(Path.cwd())
    if cwd not in sys.path:
        sys.path.insert(0, cwd)
    importlib.invalidate_caches()
    sys.modules.pop(module_path, None)
    spec = importlib.util.find_spec(module_path)
    if spec is None:
        raise ImportError(f"No module named {module_path!r}")
    if spec.origin is None or not spec.origin.endswith(".py"):
        importlib.import_module(module_path)
        fresh.add(module_path)
        return
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_path] = module
    try:
        source = Path(spec.origin).read_text(encoding="utf-8")
        # dont_inherit: the catalog gets only its own __future__ flags, not
        # this module's (postponed annotations would turn its into strings).
        code = compile(source, spec.origin, "exec", dont_inherit=True)
        exec(code, module.__dict__)
    except BaseException:
        sys.modules.pop(module_path, None)
        raise
    fresh.add(module_path)


def _actions(ref: str, fresh: set[str]) -> list[Any]:
    _import_fresh(ref, fresh)
    return load_actions(ref)


def _goal(
    goal: GoalInput | None, fresh: set[str], *, required: bool
) -> GoalSpec | None:
    if goal is None:
        if required:
            raise TypeError("a goal is required: a 'module:variable' or conditions")
        return None
    if isinstance(goal, str):
        _import_fresh(goal, fresh)
        return load_goal(goal)
    if isinstance(goal, Mapping):
        return GoalSpec(dict(goal))
    raise TypeError(
        "goal must be a 'module:variable' reference to a GoalSpec or an object "
        f"of conditions, got {type(goal).__name__}"
    )


def _world_state(
    world_state: WorldStateInput | None, fresh: set[str]
) -> dict[str, Any] | None:
    if world_state is None:
        return None
    if isinstance(world_state, Mapping):
        return dict(world_state)
    if isinstance(world_state, str):
        stripped = world_state.strip()
        if stripped.startswith("{"):
            data = json.loads(stripped)
            if not isinstance(data, dict):
                raise TypeError("world_state JSON must be an object")
            return data
        # An existing .json file is read as a file, as load_world_state
        # does, even when its path has a colon (C:\...\state.json).
        path = Path(stripped)
        if ":" in stripped and not (path.suffix == ".json" and path.is_file()):
            _import_fresh(stripped, fresh)
        return load_world_state(stripped)
    raise TypeError(
        f"world_state must be an object or a reference, got {type(world_state).__name__}"
    )


def _jsonable(state: Mapping[Any, Any]) -> dict[str, Any]:
    """``state`` as JSON-safe values: tuples become lists, a key that is
    not a string and any other value become their ``repr``."""
    return {_json_key(k): _json_value(v) for k, v in state.items()}


def _json_key(key: Any) -> str:
    return key if isinstance(key, str) else repr(key)


def _json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, Mapping):
        return _jsonable(value)
    return repr(value)


# ---------------------------------------------------------------------------
# Tool bodies
# ---------------------------------------------------------------------------


def lint_catalog(
    actions: str,
    goal: GoalInput | None = None,
    world_state: WorldStateInput | None = None,
) -> dict[str, Any]:
    """Lint the catalog ``actions`` names; ``ok`` is ``False`` on any error."""
    fresh: set[str] = set()
    with _LOAD_LOCK:
        catalog = _actions(actions, fresh)
        spec = _goal(goal, fresh, required=False)
        state = _world_state(world_state, fresh)
    findings = validate_domain(catalog, spec, state)
    counts = {s: sum(f.severity is s for f in findings) for s in LintSeverity}
    return {
        "ok": counts[LintSeverity.ERROR] == 0,
        "errors": counts[LintSeverity.ERROR],
        "warnings": counts[LintSeverity.WARNING],
        "notes": counts[LintSeverity.INFO],
        "findings": [f.to_dict() for f in findings],
    }


def plan_dry_run(
    actions: str,
    goal: GoalInput,
    world_state: WorldStateInput | None = None,
) -> dict[str, Any]:
    """Plan ``goal`` from ``world_state`` with A*, executing nothing."""
    fresh: set[str] = set()
    with _LOAD_LOCK:
        catalog = _actions(actions, fresh)
        spec = _goal(goal, fresh, required=True)
        state = _world_state(world_state, fresh)
    assert spec is not None
    start = PlanningState.from_dict(state or {})
    found = plan(start, spec, catalog)
    if found is None:
        return {
            "found": False,
            "explanation": explain_no_plan(start, spec, catalog).to_dict(),
        }
    return {
        "found": True,
        "actions": found.action_names,
        "total_cost": found.total_cost,
        "nodes_explored": found.metadata.nodes_explored,
        "expected_states": [_jsonable(s.to_dict()) for s in found.expected_states],
    }


def explain_goal(
    actions: str,
    goal: GoalInput,
    world_state: WorldStateInput | None = None,
) -> dict[str, Any]:
    """Why ``goal`` cannot be planned; ``{"plannable": True}`` when it can."""
    fresh: set[str] = set()
    with _LOAD_LOCK:
        catalog = _actions(actions, fresh)
        spec = _goal(goal, fresh, required=True)
        state = _world_state(world_state, fresh)
    assert spec is not None
    start = PlanningState.from_dict(state or {})
    if plan(start, spec, catalog) is not None:
        return {"plannable": True}
    return {"plannable": False, **explain_no_plan(start, spec, catalog).to_dict()}


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


def _server_class() -> type[MCPServer]:
    try:
        from mcp.server.mcpserver import MCPServer
    except ImportError:
        pass
    else:
        return MCPServer
    try:  # mcp 1.x names the same server FastMCP
        from mcp.server.fastmcp import (  # type: ignore[attr-defined, unused-ignore]
            FastMCP,
        )
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError(
            "The MCP server needs the 'mcp' extra: pip install 'langgoap[mcp]'"
        ) from exc
    return FastMCP  # type: ignore[no-any-return, unused-ignore]


def create_mcp_server(name: str = "langgoap") -> MCPServer:
    """An MCP server exposing the three tools.  Needs ``langgoap[mcp]``.

    It is mcp 2's ``MCPServer``, or under mcp 1 the same server under its
    old name, ``FastMCP``; both register tools and ``run`` the same way.
    """
    server = _server_class()(name, instructions=_INSTRUCTIONS)

    @server.tool(
        name="langgoap_lint",
        description=(
            "Lint a LangGOAP action catalog for modeling mistakes (duplicate "
            "names, unreachable goals, preconditions nothing produces, "
            "dominated actions, undeclared cost keys). 'actions' is a "
            "'module:variable' reference to a list[ActionSpec]."
        ),
    )
    def langgoap_lint(
        actions: str,
        goal: str | dict[str, Any] | None = None,
        world_state: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return lint_catalog(actions, goal, world_state)

    @server.tool(
        name="langgoap_plan_dry_run",
        description=(
            "Plan a goal from a start state against a LangGOAP catalog "
            "without executing any action. Returns the action sequence, cost "
            "and expected states, or an explanation when there is no plan."
        ),
    )
    def langgoap_plan_dry_run(
        actions: str,
        goal: str | dict[str, Any],
        world_state: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return plan_dry_run(actions, goal, world_state)

    @server.tool(
        name="langgoap_explain",
        description=(
            "Explain why the LangGOAP planner finds no plan for a goal: goal "
            "conditions no action sets, preconditions nothing produces, and "
            "a suggestion."
        ),
    )
    def langgoap_explain(
        actions: str,
        goal: str | dict[str, Any],
        world_state: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return explain_goal(actions, goal, world_state)

    return server
