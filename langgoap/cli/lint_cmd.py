"""``langgoap lint`` command (issue #151)."""

from __future__ import annotations

import json

import click

from langgoap.cli._loader import load_actions, load_goal, load_world_state
from langgoap.lint import LintFinding, LintSeverity, validate_domain


@click.command("lint")
@click.argument("actions_ref")
@click.option(
    "-g",
    "--goal",
    "goal_ref",
    default=None,
    help="Module:variable of a GoalSpec to check for reachability.",
)
@click.option(
    "-w",
    "--world-state",
    "world_state_ref",
    default=None,
    help="Module:variable, JSON file or inline JSON object for the start state.",
)
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["text", "json"]),
    default="text",
    show_default=True,
    help="Output format.",
)
@click.option(
    "--strict",
    is_flag=True,
    default=False,
    help="Exit 1 on warnings as well as errors.",
)
def lint(
    actions_ref: str,
    goal_ref: str | None,
    world_state_ref: str | None,
    fmt: str,
    strict: bool,
) -> None:
    """Check an action catalog for modeling mistakes.

    ACTIONS_REF is a module:variable reference to a list[ActionSpec].
    Exits 1 when an error is found (or a warning, with --strict), else 0.
    """
    try:
        actions_list = load_actions(actions_ref)
        goal = load_goal(goal_ref) if goal_ref is not None else None
        world_state = _world_state(world_state_ref)
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        raise click.ClickException(str(exc)) from exc

    findings = validate_domain(actions_list, goal, world_state)
    if fmt == "json":
        click.echo(json.dumps([f.to_dict() for f in findings], indent=2))
    else:
        click.echo(_render_text(findings))

    failing = (
        {LintSeverity.ERROR, LintSeverity.WARNING} if strict else {LintSeverity.ERROR}
    )
    if any(f.severity in failing for f in findings):
        raise SystemExit(1)


def _world_state(ref: str | None) -> dict[str, object] | None:
    """``None`` when no start state was given: lint then cannot rule facts out."""
    if ref is None:
        return None
    stripped = ref.strip()
    if stripped.startswith("{"):
        data = json.loads(stripped)
        if not isinstance(data, dict):
            raise TypeError("--world-state JSON must be an object")
        return data
    return load_world_state(ref)


def _render_text(findings: list[LintFinding]) -> str:
    if not findings:
        return "No findings."
    lines = []
    for f in findings:
        where = f" [{', '.join(f.actions)}]" if f.actions else ""
        lines.append(f"{f.severity.value:<7} {f.code}{where}: {f.message}")
    counts = {s: sum(f.severity is s for f in findings) for s in LintSeverity}
    lines.append(
        f"{counts[LintSeverity.ERROR]} error(s), "
        f"{counts[LintSeverity.WARNING]} warning(s), "
        f"{counts[LintSeverity.INFO]} note(s)."
    )
    return "\n".join(lines)
