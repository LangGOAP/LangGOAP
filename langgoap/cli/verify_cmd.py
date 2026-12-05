"""``langgoap verify`` command (issue #153)."""

from __future__ import annotations

import json
import sys

import click

from langgoap.cli._loader import (
    load_actions,
    load_goal,
    load_python_variable,
    load_world_state,
)
from langgoap.verify import Never, NeverAfter, NeverState, verify_catalog


@click.command("verify")
@click.argument("actions_ref")
@click.argument("goal_ref")
@click.option(
    "-w",
    "--world-state",
    "world_state_ref",
    default=None,
    help="Module:variable or JSON file for the start world state.",
)
@click.option(
    "-i",
    "--invariants",
    "invariants_ref",
    default=None,
    help=(
        "Module:variable holding a list of langgoap.verify invariants "
        "(Never, NeverAfter, NeverState)."
    ),
)
@click.option(
    "--max-states",
    default=100_000,
    show_default=True,
    type=click.IntRange(min=1),
    help="Stop the invariant search after this many abstract states.",
)
@click.option(
    "--fail-on-spof/--no-fail-on-spof",
    default=False,
    show_default=True,
    help="Also exit 1 when the nominal plan has a single point of failure.",
)
@click.option(
    "-f",
    "--format",
    "fmt",
    type=click.Choice(["text", "json"]),
    default="text",
    show_default=True,
)
def verify(
    actions_ref: str,
    goal_ref: str,
    world_state_ref: str | None,
    invariants_ref: str | None,
    max_states: int,
    fail_on_spof: bool,
    fmt: str,
) -> None:
    """Verify a catalog: invariants over every admitted sequence, N-1 resilience.

    Exits 1 when an invariant is violated or could not be decided within
    --max-states (and, with --fail-on-spof, when a plan step has no
    contingency).  Nothing is executed.
    """
    try:
        actions_list = load_actions(actions_ref)
        goal = load_goal(goal_ref)
        ws = load_world_state(world_state_ref)
        invariants = (
            list(load_python_variable(invariants_ref)) if invariants_ref else []
        )
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        raise click.ClickException(str(exc)) from exc
    bad = [i for i in invariants if not isinstance(i, (Never, NeverAfter, NeverState))]
    if bad:
        raise click.ClickException(
            f"{invariants_ref} must hold Never / NeverAfter / NeverState "
            f"invariants, got {type(bad[0]).__name__}."
        )
    try:
        report = verify_catalog(
            actions_list, goal, ws, invariants=invariants, max_states=max_states
        )
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc

    if fmt == "json":
        click.echo(json.dumps(report.to_dict(), indent=2))
    else:
        click.echo(report.to_markdown())
    if not report.ok or (fail_on_spof and report.single_points_of_failure):
        sys.exit(1)
