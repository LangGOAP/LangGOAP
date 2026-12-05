"""Catalog-level verification (#153).

LangGOAP plans come from a finite, declared catalog, so properties can be
checked over *every action sequence the catalog admits* from a start state,
not over one fixed graph:

* safety invariants (``Never``, ``NeverAfter``, ``NeverState``), with the
  shortest counterexample when one fails;
* N-1 resilience: for each step of the nominal plan, whether the goal is
  still reachable if that step's action fails there (blacklisted), naming
  the single points of failure;
* contingency plans: the re-plan for each such failure, precomputed.
"""

from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from langgoap import ActionSpec, GoalSpec
from langgoap.cli.main import cli
from langgoap.verify import Never, NeverAfter, NeverState, verify_catalog

START = {
    "approved": False,
    "charged": False,
    "refunded": False,
    "shipped": False,
    "cancelled": False,
}
GOAL = GoalSpec({"shipped": True})


def _shop(*, safe: bool = True) -> list[ActionSpec]:
    actions = [
        ActionSpec("approve", {"approved": False}, {"approved": True}),
        ActionSpec("charge", {"approved": True, "charged": False}, {"charged": True}),
        ActionSpec(
            "refund",
            {"charged": True, "approved": True} if safe else {"charged": True},
            {"charged": False, "refunded": True},
        ),
        ActionSpec("ship_ups", {"charged": True}, {"shipped": True}, cost=1.0),
        ActionSpec("ship_fedex", {"charged": True}, {"shipped": True}, cost=2.0),
        ActionSpec("cancel", {}, {"cancelled": True}),
    ]
    if not safe:
        actions.append(
            ActionSpec("express_charge", {"charged": False}, {"charged": True})
        )
    return actions


# -- invariants ----------------------------------------------------------------


def test_invariants_that_hold_are_reported_as_holding() -> None:
    report = verify_catalog(
        _shop(),
        GOAL,
        START,
        invariants=[
            Never("refund", unless={"approved": True}),
            NeverState({"charged": True, "approved": False}),
        ],
    )

    assert [r.status for r in report.invariants] == ["holds", "holds"]
    assert report.ok
    assert report.states_explored > 1
    assert not report.truncated


def test_a_violated_invariant_comes_with_the_shortest_counterexample() -> None:
    report = verify_catalog(
        _shop(safe=False),
        GOAL,
        START,
        invariants=[
            Never("refund", unless={"approved": True}),
            NeverState({"charged": True, "approved": False}),
        ],
    )

    never, state = report.invariants
    assert never.status == "violated"
    assert never.counterexample == ["express_charge", "refund"]
    assert state.status == "violated"
    assert state.counterexample == ["express_charge"]
    assert not report.ok
    assert "express_charge > refund" in report.to_markdown()


def test_never_after_tracks_the_order_of_actions() -> None:
    wire = ActionSpec("wire_money", {"charged": True}, {"wired": True})
    guarded = ActionSpec(
        "wire_money", {"charged": True, "cancelled": False}, {"wired": True}
    )
    rule = NeverAfter("wire_money", after="cancel")

    loose = verify_catalog(_shop() + [wire], GOAL, START, invariants=[rule])
    tight = verify_catalog(_shop() + [guarded], GOAL, START, invariants=[rule])

    assert loose.invariants[0].status == "violated"
    path = loose.invariants[0].counterexample
    assert path is not None and path[-1] == "wire_money"
    assert path.index("cancel") < len(path) - 1
    assert len(path) == 4  # approve, charge, cancel, wire_money in some order
    assert tight.invariants[0].status == "holds"


def test_single_use_actions_are_used_once_per_path() -> None:
    once = ActionSpec("bonus", {}, {"points": 1}, can_rerun=False)
    again = ActionSpec("bonus_again", {"points": 1}, {"points": 2})
    report = verify_catalog(
        [once, again, ActionSpec("reset", {"points": 2}, {"points": 0})],
        GoalSpec({"points": 2}),
        {"points": 0},
        # bonus can never run on a path where it already ran
        invariants=[NeverAfter("bonus", after="bonus")],
    )

    assert report.invariants[0].status == "holds"


def test_a_capped_search_says_unknown_not_holds() -> None:
    counters = [
        ActionSpec(f"inc_{k}", {}, {k: True}) for k in "abcdefghijkl"
    ]  # 4096 states
    report = verify_catalog(
        counters,
        GoalSpec({"a": True}),
        {},
        invariants=[NeverState({"z": True})],
        max_states=100,
    )

    assert report.truncated
    assert report.invariants[0].status == "unknown"
    assert not report.ok


def test_an_invariant_on_an_unknown_action_is_rejected() -> None:
    with pytest.raises(ValueError, match="'refnud'"):
        verify_catalog(_shop(), GOAL, START, invariants=[Never("refnud", unless={})])


# -- N-1 resilience and contingencies -----------------------------------------


def test_single_points_of_failure_and_contingency_plans() -> None:
    report = verify_catalog(_shop(), GOAL, START)

    assert report.plan == ["approve", "charge", "ship_ups"]
    assert report.single_points_of_failure == ["approve", "charge"]
    by_action = {c.action: c for c in report.contingencies}
    assert by_action["ship_ups"].step == 2
    assert by_action["ship_ups"].plan == ["ship_fedex"]
    assert by_action["charge"].plan is None
    assert "ship_ups" not in report.single_points_of_failure


def test_an_unreachable_goal_has_no_plan_and_no_contingencies() -> None:
    report = verify_catalog(_shop(), GoalSpec({"teleported": True}), START)

    assert report.plan is None
    assert report.contingencies == []
    assert report.single_points_of_failure == []


def test_dynamic_effect_actions_are_flagged() -> None:
    dynamic = ActionSpec(
        "estimate",
        {},
        lambda ws: {"estimated": True},
        effect_keys=("estimated",),
    )
    report = verify_catalog(_shop() + [dynamic], GOAL, START)

    assert report.dynamic_actions == ["estimate"]
    assert "estimate" in report.to_markdown()


def test_the_report_serialises() -> None:
    report = verify_catalog(
        _shop(safe=False), GOAL, START, invariants=[NeverState({"refunded": True})]
    )
    data = json.loads(json.dumps(report.to_dict()))

    assert data["ok"] is False
    assert data["invariants"][0]["status"] == "violated"
    assert data["plan"] == report.plan
    assert {c["action"] for c in data["contingencies"]} == set(report.plan or [])


# -- CLI -------------------------------------------------------------------------


def _module(tmp_path: Path, *, safe: bool) -> str:
    name = f"verify_fixture_{'safe' if safe else 'unsafe'}"
    (tmp_path / f"{name}.py").write_text(textwrap.dedent(f"""
            from langgoap import ActionSpec, GoalSpec
            from langgoap.verify import Never

            ACTIONS = [
                ActionSpec("approve", {{"approved": False}}, {{"approved": True}}),
                ActionSpec("charge", {{"approved": True}}, {{"charged": True}}),
                ActionSpec("refund", {{"charged": True{', "approved": True' if safe else ''}}},
                           {{"refunded": True}}),
                ActionSpec("sneak_charge", {{}}, {{"charged": True}}),
                ActionSpec("ship", {{"charged": True}}, {{"shipped": True}}),
            ]
            GOAL = GoalSpec({{"shipped": True}})
            START = {{"approved": False, "charged": False, "refunded": False}}
            INVARIANTS = [Never("refund", unless={{"approved": True}})]
            """))
    return name


def test_the_cli_exits_nonzero_on_a_violation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    runner = CliRunner()
    for safe, code in ((True, 0), (False, 1)):
        mod = _module(tmp_path, safe=safe)
        result = runner.invoke(
            cli,
            [
                "verify",
                f"{mod}:ACTIONS",
                f"{mod}:GOAL",
                "-w",
                f"{mod}:START",
                "-i",
                f"{mod}:INVARIANTS",
            ],
        )
        assert result.exit_code == code, result.output
        if not safe:
            assert "sneak_charge > refund" in result.output
    sys.modules.pop(_module(tmp_path, safe=True), None)


def test_the_cli_writes_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = _module(tmp_path, safe=True)
    result = CliRunner().invoke(
        cli,
        ["verify", f"{mod}:ACTIONS", f"{mod}:GOAL", "-w", f"{mod}:START", "-f", "json"],
    )

    assert result.exit_code == 0, result.output
    data: dict[str, Any] = json.loads(result.output)
    assert data["plan"] == ["sneak_charge", "ship"]
    assert data["single_points_of_failure"] == ["ship"]


def test_the_cli_can_fail_on_single_points_of_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    mod = _module(tmp_path, safe=True)
    result = CliRunner().invoke(
        cli,
        [
            "verify",
            f"{mod}:ACTIONS",
            f"{mod}:GOAL",
            "-w",
            f"{mod}:START",
            "--fail-on-spof",
        ],
    )

    assert result.exit_code == 1
    assert "ship" in result.output
