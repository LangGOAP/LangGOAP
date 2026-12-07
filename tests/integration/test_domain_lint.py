"""Domain lint: catch modeling mistakes before they become a silent no_plan (#151).

``validate_domain(actions, goal=None, world_state=None, *, overrides=None)``
returns :class:`LintFinding` objects, each with a stable ``code``, a
``severity`` and the actions and keys involved, and ``langgoap lint`` prints
them with CI-friendly exit codes.  The goal interpreter refuses a goal key
no action can produce, so a hallucinated key fails at interpretation time
instead of as a confusing no_plan.
"""

from __future__ import annotations

import json
import textwrap
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from langgoap import ActionQos, ActionSpec, GoalSpec, MultiGoal
from langgoap.cli.main import cli
from langgoap.interpreter import GoalInterpreter, InterpretedGoal
from langgoap.lint import LintFinding, LintSeverity, validate_domain
from langgoap.testing import FakeStructuredModel


def _codes(findings: list[LintFinding]) -> dict[str, LintFinding]:
    return {f.code: f for f in findings}


def _act(name: str, pre: dict[str, Any], eff: dict[str, Any], **kw: Any) -> ActionSpec:
    return ActionSpec(name, pre, eff, **kw)


# --------------------------------------------------------------------------- a clean domain


CLEAN = [
    _act("fetch", {}, {"data": True}),
    _act("report", {"data": True}, {"done": True}),
]


def test_a_clean_domain_has_no_findings_above_info() -> None:
    findings = validate_domain(CLEAN, GoalSpec({"done": True}), {})

    assert [f for f in findings if f.severity is not LintSeverity.INFO] == []


# --------------------------------------------------------------------------- each check


def test_an_unproducible_precondition_is_reported() -> None:
    actions = [
        _act("report", {"data": True, "approved": True}, {"done": True}),
        _act("fetch", {}, {"data": True}),
    ]

    finding = _codes(validate_domain(actions, GoalSpec({"done": True}), {}))[
        "unproducible-precondition"
    ]

    assert finding.severity is LintSeverity.WARNING
    assert finding.actions == ("report",)
    assert finding.keys == ("approved",)


def test_a_precondition_the_start_state_seeds_is_fine() -> None:
    actions = [_act("report", {"approved": True}, {"done": True})]

    codes = _codes(
        validate_domain(actions, GoalSpec({"done": True}), {"approved": True})
    )

    assert "unproducible-precondition" not in codes


def test_without_a_start_state_an_unproduced_precondition_is_only_info() -> None:
    actions = [_act("report", {"approved": True}, {"done": True})]

    finding = _codes(validate_domain(actions))["unproducible-precondition"]

    assert finding.severity is LintSeverity.INFO


def test_a_precondition_needing_a_value_no_action_sets_is_reported() -> None:
    actions = [
        _act("open", {}, {"door": "open"}),
        _act("enter", {"door": "unlocked"}, {"inside": True}),
    ]

    finding = _codes(validate_domain(actions, world_state={}))[
        "unproducible-precondition"
    ]

    assert finding.actions == ("enter",)


def test_an_unreachable_goal_key_is_an_error() -> None:
    finding = _codes(
        validate_domain(CLEAN, GoalSpec({"done": True, "shipped": True}), {})
    )["unreachable-goal"]

    assert finding.severity is LintSeverity.ERROR
    assert finding.keys == ("shipped",)


def test_without_a_start_state_an_unreachable_goal_is_a_warning() -> None:
    # The start state, or a sensor, may already satisfy it.
    finding = _codes(validate_domain(CLEAN, GoalSpec({"shipped": True})))[
        "unreachable-goal"
    ]

    assert finding.severity is LintSeverity.WARNING


def test_a_result_key_does_not_satisfy_a_goal_or_precondition() -> None:
    # A* plans over declared effects only; a tool's raw output lands in
    # world_state[result_key] at run time, too late for the plan.
    search = _act("search", {}, {"searched": True}, metadata={"result_key": "hits"})
    summarize = _act("summarize", {"hits": True}, {"summary": True})

    codes = _codes(validate_domain([search, summarize], GoalSpec({"hits": True}), {}))

    assert codes["unreachable-goal"].keys == ("hits",)
    assert codes["unproducible-precondition"].keys == ("hits",)


def test_every_sub_goal_of_a_multigoal_is_checked() -> None:
    goal = MultiGoal([GoalSpec({"done": True}), GoalSpec({"typo_key": True})])

    finding = _codes(validate_domain(CLEAN, goal, {}))["unreachable-goal"]

    assert finding.keys == ("typo_key",)


def test_an_effect_nothing_consumes_is_info() -> None:
    actions = [*CLEAN, _act("log", {}, {"logged": True})]

    finding = _codes(validate_domain(actions, GoalSpec({"done": True}), {}))[
        "unused-effect"
    ]

    assert finding.severity is LintSeverity.INFO
    assert finding.actions == ("log",)
    assert finding.keys == ("logged",)


def test_a_dominated_action_is_reported() -> None:
    actions = [
        _act("cheap", {}, {"data": True}, cost=1.0),
        _act("pricey", {"online": True}, {"data": True}, cost=5.0),
        _act("report", {"data": True}, {"done": True}),
    ]

    finding = _codes(
        validate_domain(actions, GoalSpec({"done": True}), {"online": True})
    )["dominated-action"]

    assert finding.severity is LintSeverity.WARNING
    assert finding.actions == ("pricey", "cheap")


DOOR = [
    _act("close", {}, {"door": "closed"}, cost=2.0),
    _act("close_and_lock", {}, {"door": "closed", "locked": True}, cost=1.0),
]
DOOR_GOAL = GoalSpec({"door": "closed", "locked": False})


def test_a_cheaper_action_with_extra_effects_does_not_dominate() -> None:
    # The extra effect can overwrite a fact the goal needs: for
    # {door: closed, locked: False} the planner rightly picks ``close``.
    findings = validate_domain(DOOR, DOOR_GOAL, {"door": "open", "locked": False})

    assert "dominated-action" not in _codes(findings)
    assert [f for f in findings if f.severity is not LintSeverity.INFO] == []


@pytest.mark.parametrize(
    "field",
    [
        {"duration": timedelta(seconds=1)},
        {"qos": ActionQos(max_attempts=3)},
        {"max_retries": 2},
        {"read_only": True},
        {"can_rerun": False},
        {"utility": 3.0},
        {"observe": ("data",)},
        {"effect_validator": lambda before, after: True},
    ],
    ids=lambda f: next(iter(f)),
)
def test_a_dearer_action_that_differs_at_run_time_is_not_dominated(
    field: dict[str, Any],
) -> None:
    actions = [
        _act("cheap", {}, {"data": True}, cost=1.0),
        _act("pricey", {}, {"data": True}, cost=5.0, **field),
    ]

    assert "dominated-action" not in _codes(validate_domain(actions))


def test_an_undeclared_callable_cost_is_reported() -> None:
    actions = [_act("fetch", {}, {"data": True}, cost=lambda ws: 1.0), *CLEAN[1:]]

    finding = _codes(validate_domain(actions))["undeclared-cost-keys"]

    assert finding.severity is LintSeverity.WARNING
    assert finding.actions == ("fetch",)


def test_dynamic_effects_that_disable_pruning_are_noted() -> None:
    dynamic = ActionSpec(
        "fetch", effects=lambda ws: {"data": True}, effect_keys=frozenset({"data"})
    )

    finding = _codes(validate_domain([dynamic, *CLEAN[1:]]))["dynamic-effects"]

    assert finding.severity is LintSeverity.INFO


def _timed(**fields: Any) -> ActionSpec:
    settings: dict[str, Any] = {
        "effects": {"data": True},
        "execute": lambda ws: None,
        "qos": ActionQos(timeout_s=5.0),
    }
    settings.update(fields)
    return ActionSpec("fetch", **settings)


def test_a_sync_timeout_on_an_action_unsafe_to_repeat_is_a_warning() -> None:
    finding = _codes(validate_domain([_timed(), *CLEAN[1:]]))["timeout-abandons-call"]

    assert finding.severity is LintSeverity.WARNING
    assert finding.actions == ("fetch",)
    assert "cannot be cancelled" in finding.message


async def _fetch(ws: dict[str, Any]) -> None:
    return None


@pytest.mark.parametrize(
    "fields",
    [
        {"idempotent": True},
        {"read_only": True},
        {"qos": ActionQos(timeout_s=5.0, idempotent=True)},
        {"aexecute": _fetch},
        {"execute": _fetch},
        {"qos": ActionQos()},
        {"execute": None},
    ],
    ids=[
        "idempotent",
        "read-only",
        "qos-idempotent",
        "aexecute",
        "async-execute",
        "no-timeout",
        "no-execute",
    ],
)
def test_a_timeout_that_cancels_or_is_safe_to_repeat_is_fine(
    fields: dict[str, Any],
) -> None:
    codes = _codes(validate_domain([_timed(**fields), *CLEAN[1:]]))
    assert "timeout-abandons-call" not in codes


def test_duplicate_action_names_are_an_error() -> None:
    finding = _codes(validate_domain([*CLEAN, _act("fetch", {}, {"data": True})]))[
        "duplicate-action"
    ]

    assert finding.severity is LintSeverity.ERROR
    assert finding.actions == ("fetch",)


def test_an_override_key_that_is_not_a_tool_is_an_error() -> None:
    from langgoap.integrations.tools import ActionOverrides

    overrides = {"fetch": ActionOverrides(), "fecth": ActionOverrides(cost=2.0)}
    finding = _codes(validate_domain(CLEAN, overrides=overrides))["unknown-tool-key"]

    assert finding.severity is LintSeverity.ERROR
    assert finding.keys == ("fecth",)
    assert "actions=" in finding.message


def test_a_tool_argument_nothing_provides_is_reported() -> None:
    tool_action = _act(
        "search",
        {},
        {"data": True},
        metadata={"args": {"query": {"type": "string"}, "limit": {"default": 5}}},
    )

    finding = _codes(validate_domain([tool_action, *CLEAN[1:]], world_state={}))[
        "unprovided-tool-argument"
    ]

    assert finding.actions == ("search",)
    assert finding.keys == ("query",)  # ``limit`` has a default


def test_a_tool_argument_the_start_state_holds_is_fine() -> None:
    tool_action = _act(
        "search", {}, {"data": True}, metadata={"args": {"query": {"type": "string"}}}
    )

    findings = validate_domain([tool_action], world_state={"query": "x"})

    assert "unprovided-tool-argument" not in _codes(findings)


def test_findings_are_json_native() -> None:
    findings = validate_domain(CLEAN, GoalSpec({"shipped": True}), {})

    data = [f.to_dict() for f in findings]
    assert json.loads(json.dumps(data)) == data
    assert data[0]["severity"] == "error"


# --------------------------------------------------------------------------- the interpreter


def _interpreted(conditions: dict[str, Any]) -> InterpretedGoal:
    return InterpretedGoal(
        conditions=conditions, constraints=[], objectives=[], reasoning=""
    )


def test_the_interpreter_accepts_a_key_the_world_state_holds() -> None:
    llm = FakeStructuredModel(response=_interpreted({"done": True, "vip": True}))
    goal = GoalInterpreter(llm, CLEAN, reject_unknown_keys=True).interpret(
        "finish", world_state={"vip": True}
    )

    assert dict(goal.conditions) == {"done": True, "vip": True}


def test_the_interpreter_refuses_a_goal_key_no_action_produces() -> None:
    llm = FakeStructuredModel(response=_interpreted({"done": True, "shipped": True}))
    interpreter = GoalInterpreter(llm, CLEAN, reject_unknown_keys=True)

    with pytest.raises(ValueError, match="shipped"):
        interpreter.interpret("finish and ship it")


def test_the_interpreter_agrees_with_lint_on_result_keys() -> None:
    search = _act("search", {}, {"searched": True}, metadata={"result_key": "hits"})
    llm = FakeStructuredModel(response=_interpreted({"hits": True}))
    interpreter = GoalInterpreter(llm, [search], reject_unknown_keys=True)

    with pytest.raises(ValueError, match="hits"):
        interpreter.interpret("find hits")
    assert "unreachable-goal" in _codes(
        validate_domain([search], GoalSpec({"hits": True}), {})
    )


async def test_the_async_interpreter_refuses_it_too() -> None:
    llm = FakeStructuredModel(response=_interpreted({"shipped": True}))
    interpreter = GoalInterpreter(llm, CLEAN, reject_unknown_keys=True)

    with pytest.raises(ValueError, match="shipped"):
        await interpreter.ainterpret("ship it")


# --------------------------------------------------------------------------- the CLI


@pytest.fixture
def domain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    (tmp_path / "lint_domain.py").write_text(textwrap.dedent("""\
        from langgoap import ActionSpec, GoalSpec

        CLEAN = [
            ActionSpec("fetch", {}, {"data": True}),
            ActionSpec("report", {"data": True}, {"done": True}),
        ]
        DUPLICATED = CLEAN + [ActionSpec("fetch", {}, {"data": True})]
        WARNED = CLEAN + [ActionSpec("audit", {"approved": True}, {"audited": True})]
        DOOR = [
            ActionSpec("close", {}, {"door": "closed"}, cost=2.0),
            ActionSpec(
                "close_and_lock", {}, {"door": "closed", "locked": True}, cost=1.0
            ),
        ]
        DOOR_GOAL = GoalSpec({"door": "closed", "locked": False})
        GOAL = GoalSpec({"done": True})
        BAD_GOAL = GoalSpec({"shipped": True})
        """))
    monkeypatch.syspath_prepend(str(tmp_path))
    return "lint_domain"


def test_the_cli_exits_zero_on_a_clean_domain(domain: str) -> None:
    result = CliRunner().invoke(
        cli, ["lint", f"{domain}:CLEAN", "-g", f"{domain}:GOAL"]
    )

    assert result.exit_code == 0, result.output


def test_the_cli_exits_one_on_an_error(domain: str) -> None:
    result = CliRunner().invoke(
        cli, ["lint", f"{domain}:CLEAN", "-g", f"{domain}:BAD_GOAL", "-w", "{}"]
    )

    assert result.exit_code == 1
    assert "unreachable-goal" in result.output
    assert "shipped" in result.output


def test_the_cli_fails_on_warnings_only_when_strict(domain: str) -> None:
    ref = f"{domain}:WARNED"
    assert CliRunner().invoke(cli, ["lint", ref, "-w", "{}"]).exit_code == 0
    assert CliRunner().invoke(cli, ["lint", ref, "-w", "{}", "--strict"]).exit_code == 1


def test_an_unreachable_goal_without_a_start_state_passes_unless_strict(
    domain: str,
) -> None:
    args = ["lint", f"{domain}:CLEAN", "-g", f"{domain}:BAD_GOAL"]
    assert CliRunner().invoke(cli, args).exit_code == 0
    assert CliRunner().invoke(cli, [*args, "--strict"]).exit_code == 1


def test_strict_lint_passes_a_correct_domain_with_a_cheaper_superset_action(
    domain: str,
) -> None:
    result = CliRunner().invoke(
        cli,
        [
            "lint",
            f"{domain}:DOOR",
            "-g",
            f"{domain}:DOOR_GOAL",
            "-w",
            '{"door": "open", "locked": false}',
            "--strict",
        ],
    )

    assert result.exit_code == 0, result.output


def test_the_cli_prints_json(domain: str) -> None:
    result = CliRunner().invoke(cli, ["lint", f"{domain}:DUPLICATED", "-f", "json"])

    data = json.loads(result.output)
    assert any(f["code"] == "duplicate-action" for f in data)
    assert result.exit_code == 1


def test_create_goap_agent_refuses_a_per_tool_key_that_is_not_a_tool() -> None:
    from langchain_core.tools import tool

    from langgoap import create_goap_agent

    @tool
    def fetch() -> str:
        """Fetch the data."""
        return "x"

    from langgoap.integrations.tools import ActionOverrides

    with pytest.raises(
        ValueError, match=r"actions= names unknown tool\(s\) \['fecth'\]"
    ):
        create_goap_agent(
            [fetch],
            goal=GoalSpec({"data": True}),
            actions={"fecth": ActionOverrides(cost=2.0)},
        )


def test_goapify_tool_records_its_result_key_for_lint() -> None:
    from langchain_core.tools import tool

    from langgoap import goapify_tool

    @tool
    def search(query: str) -> str:
        """Search."""
        return query

    action = goapify_tool(search, effects={"searched": True}, result_key="hits")
    reader = _act("read", {}, {"read": True}, metadata={"args": {"hits": {}}})

    findings = validate_domain([action, reader], world_state={"query": "q"})
    assert "unprovided-tool-argument" not in _codes(findings)


def test_by_default_the_interpreter_leaves_unknown_keys_to_the_planner() -> None:
    llm = FakeStructuredModel(response=_interpreted({"shipped": True}))

    goal = GoalInterpreter(llm, CLEAN).interpret("ship it")

    assert dict(goal.conditions) == {"shipped": True}
