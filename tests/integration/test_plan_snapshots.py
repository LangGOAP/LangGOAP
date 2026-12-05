"""Plan snapshots: CI fails when a catalog change alters a canonical plan (#154).

Planning is deterministic and model-free, so a plan can be diffed like a UI
snapshot.  ``langgoap plan ... --snapshot PATH`` writes the plan's actions,
cost and strategy the first time and, on later runs, fails with a readable
diff when they changed; ``--update`` accepts the change.
``langgoap.testing.assert_plan_snapshot`` does the same inside pytest.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest
from click.testing import CliRunner

from langgoap import ActionSpec, GoalSpec, plan
from langgoap.cli.main import cli
from langgoap.testing import assert_plan_snapshot, plan_snapshot

GOAL = GoalSpec({"shipped": True})


def _catalog(express_cost: float) -> list[ActionSpec]:
    return [
        ActionSpec("pack", {}, {"packed": True}, cost=1.0),
        ActionSpec("ground", {"packed": True}, {"shipped": True}, cost=5.0),
        ActionSpec("express", {"packed": True}, {"shipped": True}, cost=express_cost),
    ]


# --------------------------------------------------------------------------- pytest helper


def test_the_snapshot_holds_actions_cost_and_strategy() -> None:
    planned = plan({}, GOAL, _catalog(9.0))

    assert plan_snapshot(planned, strategy="astar") == {
        "actions": ["pack", "ground"],
        "total_cost": 6.0,
        "strategy": "astar",
    }


def test_the_first_run_writes_the_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "plans" / "ship.json"

    assert_plan_snapshot(plan({}, GOAL, _catalog(9.0)), path)

    assert json.loads(path.read_text()) == {
        "actions": ["pack", "ground"],
        "total_cost": 6.0,
    }


def test_an_unchanged_plan_passes(tmp_path: Path) -> None:
    path = tmp_path / "ship.json"
    assert_plan_snapshot(plan({}, GOAL, _catalog(9.0)), path)

    assert_plan_snapshot(plan({}, GOAL, _catalog(8.0)), path)  # same plan


def test_a_changed_plan_fails_with_a_diff(tmp_path: Path) -> None:
    path = tmp_path / "ship.json"
    assert_plan_snapshot(plan({}, GOAL, _catalog(9.0)), path)

    with pytest.raises(AssertionError) as info:
        assert_plan_snapshot(plan({}, GOAL, _catalog(2.0)), path)

    message = str(info.value)
    assert '-    "ground"' in message
    assert '+    "express"' in message
    assert "update=True" in message
    assert json.loads(path.read_text())["actions"] == ["pack", "ground"]  # untouched


def test_update_accepts_the_change(tmp_path: Path) -> None:
    path = tmp_path / "ship.json"
    assert_plan_snapshot(plan({}, GOAL, _catalog(9.0)), path)

    assert_plan_snapshot(plan({}, GOAL, _catalog(2.0)), path, update=True)

    assert json.loads(path.read_text())["actions"] == ["pack", "express"]


def test_the_environment_variable_accepts_changes_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "ship.json"
    assert_plan_snapshot(plan({}, GOAL, _catalog(9.0)), path)
    monkeypatch.setenv("LANGGOAP_UPDATE_SNAPSHOTS", "1")

    assert_plan_snapshot(plan({}, GOAL, _catalog(2.0)), path)

    assert json.loads(path.read_text())["actions"] == ["pack", "express"]


def test_no_plan_is_a_snapshot_too(tmp_path: Path) -> None:
    path = tmp_path / "none.json"
    assert_plan_snapshot(None, path)

    assert json.loads(path.read_text()) == {"actions": None}
    with pytest.raises(AssertionError):
        assert_plan_snapshot(plan({}, GOAL, _catalog(9.0)), path)


def test_cost_noise_below_a_nanounit_is_ignored(tmp_path: Path) -> None:
    path = tmp_path / "ship.json"
    actions = _catalog(9.0)
    assert_plan_snapshot(plan({}, GOAL, actions), path)
    noisy = [
        ActionSpec(
            "pack", {}, {"packed": True}, cost=0.1 + 0.2 + 0.7
        ),  # 1.0000000000000002
        *actions[1:],
    ]

    assert_plan_snapshot(plan({}, GOAL, noisy), path)


# --------------------------------------------------------------------------- CLI


@pytest.fixture
def catalog_module(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    module = tmp_path / "snapshot_catalog.py"
    _write_catalog(module, express_cost=9.0)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return module


def _write_catalog(module: Path, *, express_cost: float) -> None:
    module.write_text(textwrap.dedent(f"""\
        from langgoap import ActionSpec, GoalSpec

        ACTIONS = [
            ActionSpec("pack", {{}}, {{"packed": True}}, cost=1.0),
            ActionSpec("ground", {{"packed": True}}, {{"shipped": True}}, cost=5.0),
            ActionSpec("express", {{"packed": True}}, {{"shipped": True}}, cost={express_cost}),
        ]
        GOAL = GoalSpec({{"shipped": True}})
        """))


def _plan(*extra: str) -> object:
    import sys

    sys.modules.pop("snapshot_catalog", None)  # re-read the edited catalog
    return CliRunner().invoke(
        cli, ["plan", "snapshot_catalog:ACTIONS", "snapshot_catalog:GOAL", *extra]
    )


def test_the_cli_writes_then_checks_a_snapshot(catalog_module: Path) -> None:
    first = _plan("--snapshot", "plans/ship.json")
    assert first.exit_code == 0, first.output
    assert "written" in first.output
    snapshot = json.loads(Path("plans/ship.json").read_text())
    assert snapshot == {
        "actions": ["pack", "ground"],
        "total_cost": 6.0,
        "strategy": "astar",
    }

    again = _plan("--snapshot", "plans/ship.json")
    assert again.exit_code == 0, again.output


def test_the_cli_fails_with_a_diff_when_the_catalog_changes_the_plan(
    catalog_module: Path,
) -> None:
    _plan("--snapshot", "ship.json")
    _write_catalog(catalog_module, express_cost=2.25)  # new size: no stale .pyc

    changed = _plan("--snapshot", "ship.json")

    assert changed.exit_code == 1
    assert '+    "express"' in changed.output
    assert "--update" in changed.output


def test_the_cli_update_accepts_the_change(catalog_module: Path) -> None:
    _plan("--snapshot", "ship.json")
    _write_catalog(catalog_module, express_cost=2.25)  # new size: no stale .pyc

    updated = _plan("--snapshot", "ship.json", "--update")

    assert updated.exit_code == 0, updated.output
    assert json.loads(Path("ship.json").read_text())["actions"] == ["pack", "express"]


def test_update_needs_a_snapshot_path(catalog_module: Path) -> None:
    result = _plan("--update")

    assert result.exit_code != 0
    assert "--snapshot" in result.output


def test_a_corrupt_snapshot_raises_a_clear_error(tmp_path: Path) -> None:
    path = tmp_path / "ship.json"
    path.write_text('{"actions": ["pack",', encoding="utf-8")

    with pytest.raises(ValueError, match="not valid JSON") as info:
        assert_plan_snapshot(plan({}, GOAL, _catalog(9.0)), path)

    assert str(path) in str(info.value)
    assert not isinstance(info.value, json.JSONDecodeError)


def test_update_replaces_a_corrupt_snapshot(tmp_path: Path) -> None:
    path = tmp_path / "ship.json"
    path.write_text("not json", encoding="utf-8")

    assert_plan_snapshot(plan({}, GOAL, _catalog(9.0)), path, update=True)

    assert json.loads(path.read_text())["actions"] == ["pack", "ground"]


def test_the_cli_reports_a_corrupt_snapshot_without_a_traceback(
    catalog_module: Path,
) -> None:
    Path("ship.json").write_text("not json", encoding="utf-8")

    result = _plan("--snapshot", "ship.json")

    assert result.exit_code == 1
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert "Error:" in result.output
    assert "ship.json" in result.output
    assert "--update" in result.output


@pytest.mark.parametrize(
    "extra",
    [("-o", "plan.txt"), ("--output", "plan.txt"), ("-f", "json"), ("--format", "dot")],
)
def test_snapshot_rejects_output_and_format(
    catalog_module: Path, extra: tuple[str, str]
) -> None:
    result = _plan("--snapshot", "ship.json", *extra)

    assert result.exit_code == 2  # click usage error
    assert "--snapshot" in result.output
    assert not Path("ship.json").exists()
    assert not Path("plan.txt").exists()
