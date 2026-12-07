"""``langgoap calibrate`` command (issue #161)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import click

from langgoap.calibration import (
    DEFAULT_NAMESPACE,
    CalibrationSnapshot,
    build_snapshot,
    load_observations,
)


@contextmanager
def _open_store(url: str) -> Iterator[Any]:
    """The LangGraph store at *url* (``postgresql://`` or ``redis://``)."""
    if url.startswith(("postgres://", "postgresql://")):
        try:
            from langgraph.store.postgres import PostgresStore
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise click.ClickException(
                "--store postgresql://... needs the Postgres store: "
                "pip install 'langgoap[checkpoint-postgres]'"
            ) from exc
        with PostgresStore.from_conn_string(url) as store:
            store.setup()
            yield store
    elif url.startswith(("redis://", "rediss://")):
        try:
            from langgraph.store.redis import RedisStore
        except ImportError as exc:  # pragma: no cover - depends on extras
            raise click.ClickException(
                "--store redis://... needs the Redis store: "
                "pip install 'langgoap[checkpoint-redis]'"
            ) from exc
        with RedisStore.from_conn_string(url) as store:
            store.setup()
            yield store
    else:
        raise click.ClickException(
            f"--store {url!r}: expected a postgresql:// or redis:// URL"
        )


@click.command("calibrate")
@click.argument(
    "observation_files",
    nargs=-1,
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--store",
    "store_url",
    default=None,
    help=(
        "Read the observations CalibrationTracer(store=...) wrote to this "
        "store as well: a postgresql:// or redis:// URL."
    ),
)
@click.option(
    "--namespace",
    "namespace",
    default=".".join(DEFAULT_NAMESPACE),
    show_default=True,
    help="The tracers' store namespace, dot-separated.",
)
@click.option(
    "--since",
    "since",
    default=None,
    help=(
        "With --store, only observations recorded at or after this "
        "ISO 8601 time (with a time zone, e.g. 2026-12-01T00:00:00+00:00)."
    ),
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
    store_url: str | None,
    namespace: str,
    since: str | None,
    output_path: str,
    previous_path: str | None,
    by: tuple[str, ...],
    cost_metric: str | None,
) -> None:
    """Build a calibration snapshot from CalibrationTracer observations.

    OBSERVATION_FILES are JSON-lines files written by
    ``CalibrationTracer(path=...)``; --store reads the observations
    ``CalibrationTracer(store=...)`` wrote.  Give either or both.  Prints
    the snapshot, and the diff against --previous when given.  Costs are the measured metric the
    tracer recorded (wall-clock milliseconds, the growth of a world-state
    key such as ``total_cost_usd``, or a callable's value), never the
    declared costs.
    """
    if not observation_files and store_url is None:
        raise click.UsageError("give OBSERVATION_FILES, --store, or both")
    if since is not None and store_url is None:
        raise click.UsageError("--since filters the observations read with --store")
    observations = []
    if store_url is not None:
        with _open_store(store_url) as store:
            try:
                observations.extend(
                    load_observations(store, tuple(namespace.split(".")), since=since)
                )
            except ValueError as exc:  # a malformed or naive --since
                raise click.BadParameter(str(exc), param_hint="--since") from exc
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
