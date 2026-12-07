"""Calibration from the history a deployment keeps (#253).

``CalibrationTracer(store=...)`` writes each observation to a LangGraph
``BaseStore``; :func:`load_observations` reads them back for
:func:`build_snapshot`, and ``langgoap calibrate --store`` does the same from
the command line.  :func:`observations_from_langsmith` reads the observations
from the action runs a ``LangSmithTracer`` sent.

The contract throughout: the snapshot is the same whichever way the
observations travelled.  The store is exercised in memory and in Postgres
and Redis (TestContainers), on the sync and async paths.
"""

from __future__ import annotations

import json
import uuid
from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from langgoap import ActionResult, ActionSpec, GoalSpec, GoapGraph
from langgoap.calibration import (
    DEFAULT_NAMESPACE,
    CalibrationTracer,
    aload_observations,
    build_snapshot,
    load_observations,
    observations_from_langsmith,
)
from langgoap.cli.main import cli
from langgoap.tracing import LangSmithTracer, MultiTracer

GOAL = GoalSpec({"shipped": True})


def _actions(calls: Counter[str]) -> list[ActionSpec]:
    """Truck is cheap on paper, spends more and breaks down every third try."""

    def truck(ws: dict[str, Any]) -> dict[str, Any]:
        calls["truck"] += 1
        spent = ws.get("total_cost_usd", 0.0) + (
            4.0 if ws["region"] == "north" else 3.0
        )
        ws["total_cost_usd"] = spent
        if calls["truck"] % 3 == 0:
            raise RuntimeError("breakdown")
        return {"shipped": True, "total_cost_usd": spent}

    def drone(ws: dict[str, Any]) -> dict[str, Any]:
        calls["drone"] += 1
        return {"shipped": True}

    return [
        ActionSpec(
            "truck",
            {},
            {"shipped": True},
            execute=truck,
            cost=2.0,
            max_retries=1,
        ),
        ActionSpec("drone", {}, {"shipped": True}, execute=drone, cost=3.0),
    ]


def _start(i: int) -> dict[str, Any]:
    return {"shipped": False, "region": "north" if i % 2 else "south"}


def _tracer(store: BaseStore, **kwargs: Any) -> CalibrationTracer:
    return CalibrationTracer(
        by=("region",), cost="total_cost_usd", store=store, **kwargs
    )


def _run(tracer: Any, runs: int = 9) -> None:
    graph = GoapGraph(_actions(Counter()), tracer=tracer)
    for i in range(runs):
        graph.invoke(GOAL, _start(i))


async def _arun(tracer: Any, runs: int = 9) -> None:
    graph = GoapGraph(_actions(Counter()), tracer=tracer)
    for i in range(runs):
        await graph.ainvoke(GOAL, _start(i))


def _same_snapshot(
    tracer: CalibrationTracer, observations: list[dict[str, Any]]
) -> None:
    from_store = build_snapshot(
        observations, by=tracer.by, cost_metric=tracer.cost_name
    )
    assert from_store.version == tracer.snapshot().version
    assert from_store.to_dict()["actions"] == tracer.snapshot().to_dict()["actions"]


def _record(name: str, *, success: bool = True, spent: float = 1.0) -> ActionResult:
    return ActionResult(
        action_name=name,
        success=success,
        state_before={"total_cost_usd": 0.0},
        state_after={"total_cost_usd": spent, "done": success},
        error=None if success else "boom",
        duration_ms=1.0,
        effect_keys=frozenset({"done"}),
    )


class _SpyStore(InMemoryStore):
    """Calls ``on_put`` after each put."""

    def __init__(self) -> None:
        super().__init__()
        self.on_put: Any = None

    def put(
        self, namespace: tuple[str, ...], key: str, value: Any, *a: Any, **kw: Any
    ) -> None:
        super().put(namespace, key, value, *a, **kw)
        if self.on_put is not None:
            self.on_put(namespace, key)


#: Costs a store must give back to the last digit (17 significant digits).
PRECISE = [0.1 + 0.2, 1 / 3, 2.0 / 7.0]


def _precise(tracer: CalibrationTracer) -> None:
    _feed(tracer, [_record("precise", spent=x) for x in PRECISE])


def _feed(tracer: CalibrationTracer, records: list[ActionResult]) -> None:
    for record in records:
        tracer.on_action_complete({"execution_history": [record]})


# ---------------------------------------------------------------------------
# In memory
# ---------------------------------------------------------------------------


class TestInMemoryStore:
    def test_round_trip_gives_the_same_snapshot(self) -> None:
        store = InMemoryStore()
        tracer = _tracer(store)
        _run(tracer)
        _precise(tracer)

        observations = load_observations(store)

        assert len(observations) == len(tracer.observations)
        assert any(not o["success"] for o in observations)  # failures travel too
        _same_snapshot(tracer, observations)

    async def test_async_round_trip_gives_the_same_snapshot(self) -> None:
        store = InMemoryStore()
        tracer = _tracer(store)
        await _arun(tracer)

        observations = await aload_observations(store)

        assert len(observations) == len(tracer.observations)
        _same_snapshot(tracer, observations)
        assert load_observations(store) == observations

    def test_writers_share_a_store_without_losing_observations(self) -> None:
        store = InMemoryStore()
        first, second = _tracer(store), _tracer(store)
        _run(first, runs=5)
        _run(second, runs=4)

        observations = load_observations(store)

        combined = [*first.observations, *second.observations]
        assert len(observations) == len(combined)
        expected = build_snapshot(
            combined, by=("region",), cost_metric="total_cost_usd"
        )
        got = build_snapshot(observations, by=("region",), cost_metric="total_cost_usd")
        assert got.version == expected.version

    def test_a_namespace_keeps_deployments_apart(self) -> None:
        store = InMemoryStore()
        prod = _tracer(store, namespace=("prod", "calibration"))
        staging = _tracer(store)
        _feed(prod, [_record("prod_action") for _ in range(2)])
        _feed(staging, [_record("staging_action") for _ in range(3)])

        from_prod = load_observations(store, ("prod", "calibration"))
        from_default = load_observations(store, DEFAULT_NAMESPACE)

        assert [o["action"] for o in from_prod] == ["prod_action"] * 2
        assert [o["action"] for o in from_default] == ["staging_action"] * 3

    def test_reads_past_one_batch(self) -> None:
        store = InMemoryStore()
        tracer = _tracer(store)
        _feed(tracer, [_record("a", success=i % 4 != 0) for i in range(250)])

        observations = load_observations(store)

        assert len(observations) == 250
        _same_snapshot(tracer, observations)

    def test_a_lost_write_leaves_a_gap_the_reader_steps_over(self) -> None:
        store = InMemoryStore()
        tracer = _tracer(store)
        _feed(tracer, [_record("a") for _ in range(10)])
        writer_ns = (*DEFAULT_NAMESPACE, "obs", tracer._writer)
        store.delete(writer_ns, "000000000003")

        assert len(load_observations(store)) == 9

    def test_since_keeps_later_observations(self) -> None:
        store = InMemoryStore()
        tracer = _tracer(store)
        _feed(tracer, [_record("early") for _ in range(3)])
        # Windows' clock ticks coarsely: wait for it to pass the last early
        # observation, so the cutoff falls strictly after it.
        last_early = datetime.fromisoformat(tracer.observations[-1]["recorded_at"])
        cutoff = datetime.now(timezone.utc)
        while cutoff <= last_early:
            cutoff = datetime.now(timezone.utc)
        _feed(tracer, [_record("late") for _ in range(2)])

        late = load_observations(store, since=cutoff)
        also_late = load_observations(store, since=cutoff.isoformat())

        assert [o["action"] for o in late] == ["late", "late"]
        assert also_late == late
        assert load_observations(store, since=cutoff + timedelta(days=1)) == []

    def test_since_needs_a_time_zone(self) -> None:
        with pytest.raises(ValueError, match="time zone"):
            load_observations(InMemoryStore(), since=datetime(2026, 1, 1))

    def test_an_empty_store_has_no_observations(self) -> None:
        assert load_observations(InMemoryStore()) == []

    def test_a_store_write_is_one_put_per_observation(self) -> None:
        store = _SpyStore()
        tracer = _tracer(store)
        _feed(tracer, [_record("a")])  # registers the writer
        puts: list[tuple[tuple[str, ...], str]] = []
        store.on_put = lambda namespace, key: puts.append((namespace, key))
        _feed(tracer, [_record("a"), _record("b")])

        assert [key for _, key in puts] == ["000000000001", "000000000002"]

    def test_a_registry_entry_lost_to_a_concurrent_writer_is_restored(self) -> None:
        """Two processes starting together can overwrite each other's entry."""
        store = _SpyStore()
        tracer = _tracer(store)
        clobbered: list[bool] = []

        def clobber(namespace: tuple[str, ...], key: str) -> None:
            if key == "writers" and not clobbered:
                clobbered.append(True)  # the other process's write lands after ours
                InMemoryStore.put(store, namespace, key, {"writers": ["someone-else"]})

        store.on_put = clobber
        _feed(tracer, [_record("a")])

        assert len(load_observations(store)) == 1
        item = store.get(DEFAULT_NAMESPACE, "writers")
        assert item is not None
        assert set(item.value["writers"]) == {"someone-else", tracer._writer}

    def test_a_store_outage_does_not_fail_the_run(self) -> None:
        store = MagicMock(spec=BaseStore)
        store.get.side_effect = ConnectionError("store down")
        tracer = _tracer(store)

        result = GoapGraph(_actions(Counter()), tracer=tracer).invoke(GOAL, _start(0))

        assert result["status"] == "goal_achieved"
        assert tracer.observations  # kept in memory all the same


# ---------------------------------------------------------------------------
# The CLI
# ---------------------------------------------------------------------------


class TestCli:
    def test_needs_files_or_a_store(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(cli, ["calibrate", "-o", str(tmp_path / "s.json")])
        assert result.exit_code == 2
        assert "OBSERVATION_FILES, --store, or both" in result.output

    def test_since_needs_a_store(self, tmp_path: Path) -> None:
        source = tmp_path / "obs.jsonl"
        source.write_text("")
        result = CliRunner().invoke(
            cli,
            [
                "calibrate",
                str(source),
                "--since",
                "2026-01-01T00:00:00+00:00",
                "-o",
                str(tmp_path / "s.json"),
            ],
        )
        assert result.exit_code == 2
        assert "--since" in result.output

    def test_refuses_an_unknown_store_url(self, tmp_path: Path) -> None:
        result = CliRunner().invoke(
            cli, ["calibrate", "--store", "mongodb://x", "-o", str(tmp_path / "s.json")]
        )
        assert result.exit_code == 1
        assert "postgresql:// or redis://" in result.output


# ---------------------------------------------------------------------------
# LangSmith
# ---------------------------------------------------------------------------


class _RecordingClient:
    """Keeps what ``LangSmithTracer`` sends and serves it back as ``Run``s.

    The payloads go through JSON, as they do on the way to LangSmith.
    """

    def __init__(self) -> None:
        self.runs: dict[uuid.UUID, dict[str, Any]] = {}

    def create_run(self, **kwargs: Any) -> None:
        run = json.loads(json.dumps(kwargs, default=str))
        run["id"] = kwargs["id"]
        run["start_time"] = kwargs["start_time"]
        self.runs[kwargs["id"]] = run

    def update_run(self, run_id: uuid.UUID, **kwargs: Any) -> None:
        kwargs.pop("end_time", None)
        self.runs[run_id].update(json.loads(json.dumps(kwargs, default=str)))

    def list_runs(
        self, *, project_name: str, run_type: str, start_time: Any, limit: Any
    ) -> Iterator[Any]:
        from langsmith.schemas import Run

        for run in self.runs.values():
            if run.get("project_name") != project_name or run["run_type"] != run_type:
                continue
            if start_time is not None and run["start_time"] < start_time:
                continue
            yield Run(
                id=run["id"],
                name=run["name"],
                start_time=run["start_time"],
                run_type=run["run_type"],
                trace_id=run["id"],
                inputs=run.get("inputs") or {},
                outputs=run.get("outputs"),
                error=run.get("error"),
                extra=run.get("extra"),
            )


_COMPARED = (
    "action",
    "success",
    "cost",
    "cost_metric",
    "duration_ms",
    "context",
    "outcome",
    "error",
)


class TestLangSmith:
    def test_action_runs_give_the_tracers_observations(self) -> None:
        client = _RecordingClient()
        calibration = CalibrationTracer(by=("region",), cost="total_cost_usd")
        tracer = MultiTracer(
            [LangSmithTracer(client=client, project_name="calib"), calibration]
        )
        graph = GoapGraph(_actions(Counter()), tracer=tracer)
        for i in range(9):
            graph.invoke(
                GOAL, _start(i), config={"configurable": {"thread_id": f"t{i}"}}
            )

        observations = observations_from_langsmith(
            client, "calib", by=("region",), cost="total_cost_usd"
        )

        assert len(observations) == len(calibration.observations)
        key = lambda o: json.dumps(
            [o[k] for k in _COMPARED], sort_keys=True, default=str
        )  # noqa: E731
        assert sorted(map(key, observations)) == sorted(
            map(key, calibration.observations)
        )
        assert {o["thread_id"] for o in observations} == {f"t{i}" for i in range(9)}
        from_runs = build_snapshot(observations, by=("region",))
        assert from_runs.version == calibration.snapshot().version

    def test_other_projects_and_runs_are_ignored(self) -> None:
        client = _RecordingClient()
        tracer = LangSmithTracer(client=client, project_name="other")
        GoapGraph(_actions(Counter()), tracer=tracer).invoke(GOAL, _start(0))
        assert observations_from_langsmith(client, "calib") == []

    def test_since_is_passed_to_langsmith(self) -> None:
        client = MagicMock()
        client.list_runs.return_value = []
        cutoff = datetime(2026, 12, 1, tzinfo=timezone.utc)

        observations_from_langsmith(client, "calib", since=cutoff, limit=50)

        client.list_runs.assert_called_once_with(
            project_name="calib", run_type="tool", start_time=cutoff, limit=50
        )


# ---------------------------------------------------------------------------
# Postgres and Redis
# ---------------------------------------------------------------------------


def _docker_available() -> bool:
    """A reachable daemon that runs Linux containers (the Postgres/Redis images)."""
    try:
        import docker

        client = docker.from_env(timeout=2)
        client.ping()
        return str(client.info().get("OSType", "")).lower() == "linux"
    except Exception:  # pragma: no cover - environmental
        return False


needs_docker = pytest.mark.skipif(
    not _docker_available(), reason="no docker daemon that runs Linux containers"
)


@pytest.fixture(scope="module")
def postgres_url() -> Iterator[str]:
    pytest.importorskip("langgraph.store.postgres")
    postgres = pytest.importorskip("testcontainers.postgres")
    container = postgres.PostgresContainer("postgres:16", driver=None)
    container.start()
    try:
        yield (
            f"postgresql://{container.username}:{container.password}@"
            f"{container.get_container_host_ip()}:{container.get_exposed_port(5432)}/"
            f"{container.dbname}"
        )
    finally:
        container.stop()


@pytest.fixture(scope="module")
def redis_url() -> Iterator[str]:
    pytest.importorskip("langgraph.store.redis")
    redis = pytest.importorskip("testcontainers.redis")
    container = redis.RedisContainer("redis:8")
    container.start()
    try:
        host = container.get_container_host_ip()
        yield f"redis://{host}:{container.get_exposed_port(6379)}"
    finally:
        container.stop()


def _cli_snapshot(
    url: str, namespace: tuple[str, ...], tmp_path: Path
) -> dict[str, Any]:
    out = tmp_path / "snapshot.json"
    result = CliRunner().invoke(
        cli,
        [
            "calibrate",
            "--store",
            url,
            "--namespace",
            ".".join(namespace),
            "--by",
            "region",
            "-o",
            str(out),
        ],
    )
    assert result.exit_code == 0, result.output
    return json.loads(out.read_text())


@needs_docker
class TestPostgres:
    def test_sync_round_trip_and_cli(self, postgres_url: str, tmp_path: Path) -> None:
        from langgraph.store.postgres import PostgresStore

        namespace = ("pg", uuid.uuid4().hex)
        with PostgresStore.from_conn_string(postgres_url) as store:
            store.setup()
            tracer = _tracer(store, namespace=namespace)
            _run(tracer)
            _precise(tracer)
            observations = load_observations(store, namespace)
        _same_snapshot(tracer, observations)
        assert (
            _cli_snapshot(postgres_url, namespace, tmp_path)["version"]
            == tracer.snapshot().version
        )

    async def test_async_round_trip(self, postgres_url: str) -> None:
        from langgraph.store.postgres.aio import AsyncPostgresStore

        namespace = ("pg", uuid.uuid4().hex)
        async with AsyncPostgresStore.from_conn_string(postgres_url) as store:
            await store.setup()
            tracer = _tracer(store, namespace=namespace)
            await _arun(tracer)
            await tracer.aon_action_complete(
                {"execution_history": [_record("precise", spent=x) for x in PRECISE]}
            )
            observations = await aload_observations(store, namespace)
        _same_snapshot(tracer, observations)


@needs_docker
class TestRedis:
    def test_sync_round_trip_and_cli(self, redis_url: str, tmp_path: Path) -> None:
        from langgraph.store.redis import RedisStore

        namespace = ("rd", uuid.uuid4().hex)
        with RedisStore.from_conn_string(redis_url) as store:
            store.setup()
            tracer = _tracer(store, namespace=namespace)
            _run(tracer)
            _precise(tracer)
            observations = load_observations(store, namespace)
        _same_snapshot(tracer, observations)
        assert (
            _cli_snapshot(redis_url, namespace, tmp_path)["version"]
            == tracer.snapshot().version
        )

    async def test_async_round_trip(self, redis_url: str) -> None:
        from langgraph.store.redis.aio import AsyncRedisStore

        namespace = ("rd", uuid.uuid4().hex)
        async with AsyncRedisStore.from_conn_string(redis_url) as store:
            await store.setup()
            tracer = _tracer(store, namespace=namespace)
            await _arun(tracer)
            await tracer.aon_action_complete(
                {"execution_history": [_record("precise", spent=x) for x in PRECISE]}
            )
            observations = await aload_observations(store, namespace)
        _same_snapshot(tracer, observations)
