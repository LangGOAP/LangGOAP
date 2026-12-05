"""``langgoap calibrate`` command (issue #161)."""

from __future__ import annotations

import json

import click

from langgoap.calibration import CalibrationSnapshot, build_snapshot


@click.command("calibrate")
@click.argument(
    "observation_files",
    nargs=-1,
    required=True,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "-o",
    "--output",
    "output_path",
    required=True,
    type=click.Path(dir_okay=False),
    help="Where to write the snapshot (JSON).",
)
@click.option(
    "--previous",
    "previous_path",
    default=None,
    type=click.Path(exists=True, dir_okay=False),
    help="The snapshot this one replaces: chained and diffed against.",
)
@click.option(
    "--by",
    "by",
    multiple=True,
    help="A state feature to keep statistics per (repeatable).",
)
@click.option(
    "--cost-metric",
    "cost_metric",
    default=None,
    help=(
        "What the observations' costs measure. Defaults to the metric the "
        "tracer recorded (CalibrationTracer(cost=...)); without one the "
        "snapshot has no costs."
    ),
)
def calibrate(
    observation_files: tuple[str, ...],
    output_path: str,
    previous_path: str | None,
    by: tuple[str, ...],
    cost_metric: str | None,
) -> None:
    """Build a calibration snapshot from CalibrationTracer observation files.

    OBSERVATION_FILES are JSON-lines files written by
    ``CalibrationTracer(path=...)``.  Prints the snapshot, and the diff
    against --previous when given.  Costs are the measured metric the
    tracer recorded (wall-clock milliseconds, the growth of a world-state
    key such as ``total_cost_usd``, or a callable's value), never the
    declared costs.
    """
    observations = []
    for name in observation_files:
        with open(name, encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                if not line.strip():
                    continue
                try:
                    observation = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise click.ClickException(f"{name}:{number}: {exc}") from exc
                if not isinstance(observation, dict):
                    raise click.ClickException(
                        f"{name}:{number}: expected a JSON object, got "
                        f"{type(observation).__name__}"
                    )
                observations.append(observation)
    try:
        previous = (
            CalibrationSnapshot.load(previous_path)
            if previous_path is not None
            else None
        )
        snapshot = build_snapshot(
            observations, by=by, previous=previous, cost_metric=cost_metric
        )
    except KeyError as exc:
        raise click.ClickException(f"missing field {exc}") from exc
    except (TypeError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    snapshot.save(output_path)
    click.echo(snapshot.to_markdown())
    if previous is not None:
        click.echo(snapshot.diff(previous).to_markdown())
    click.echo(f"Snapshot {snapshot.version} written to {output_path}")
