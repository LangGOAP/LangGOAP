"""``execution_history`` under every checkpointer backend (#142).

``execution_history`` is a LangGraph ``DeltaChannel``: a checkpoint stores
only the entries its step appended, and the history is rebuilt by walking
the checkpoint's ancestors and replaying their writes.  That needs a saver
that keeps the ancestors.  The *shallow* savers
(``ShallowPostgresSaver``, ``ShallowRedisSaver`` and their async twins)
keep only the latest checkpoint, so under a ``DeltaChannel`` a resumed
thread would lose every entry written before the resume.  ``GoapGraph``
gives those savers the plain append channel instead (a shallow saver holds
one checkpoint per thread, so its storage stays linear anyway).

Each backend runs the same two contracts, sync and async:

1. a run longer than the channel's snapshot interval is rebuilt whole by
   ``get_state``;
2. a thread paused in a wait and resumed with ``notify`` keeps the entries
   written before the pause.

Postgres and Redis run in TestContainers; SQLite runs in memory.
"""

from __future__ import annotations

import sqlite3
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from uuid import uuid4

import pytest
from langgraph.channels.binop import BinaryOperatorAggregate
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph

N = 60  # more than one snapshot interval of the history channel


def _chain(n: int) -> list[ActionSpec]:
    return [
        ActionSpec(
            f"s{i}",
            {f"k{i}": True} if i else {},
            {f"k{i + 1}": True},
            execute=(lambda i: lambda ws: {f"k{i + 1}": True})(i),
        )
        for i in range(n)
    ]


class _Gate:
    """An outside fact the wait senses; ``notify`` makes it look again."""

    def __init__(self) -> None:
        self.go = False

    def __call__(self, ws: dict[str, Any]) -> dict[str, Any]:
        return {"go": self.go}


def _paused_graph(saver: Any) -> tuple[GoapGraph, _Gate]:
    gate = _Gate()
    actions = [
        ActionSpec("a", {}, {"a": True}, execute=lambda ws: None),
        ActionSpec.wait("await_go", {"a": True, "go": False}, {"go": True}),
        ActionSpec("b", {"go": True}, {"done": True}, execute=lambda ws: None),
    ]
    graph = GoapGraph(
        actions, goal=GoalSpec({"done": True}), sensors=[gate], checkpointer=saver
    )
    return graph, gate


_START = {"a": False, "go": False, "done": False}
_RESUMED = ["a", "await_go", "b"]


def _names(history: Any) -> list[str]:
    return [h["action_name"] for h in history]


def _channel_kind(graph: Any) -> type:
    """The ``execution_history`` channel of a ``GoapGraph`` or a compiled graph."""
    compiled = graph.compiled if isinstance(graph, GoapGraph) else graph
    return type(compiled.builder.channels["execution_history"])


def run_contracts_sync(saver: Any, expected_channel: type) -> None:
    graph = GoapGraph(_chain(N), max_actions=N + 5)
    compiled = graph.compile(checkpointer=saver)
    config = {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": 10 * N + 50,
    }
    compiled.invoke(graph.initial_state(GoalSpec({f"k{N}": True}), {}), config)
    history = compiled.get_state(config).values["execution_history"]
    assert _names(history) == [f"s{i}" for i in range(N)]

    paused, gate = _paused_graph(saver)
    thread = str(uuid4())
    paused.start(dict(_START), thread_id=thread)
    gate.go = True
    result = paused.notify(thread)
    assert result["status"] == "goal_achieved"
    assert [r.action_name for r in result["execution_history"]] == _RESUMED
    stored = paused.compiled.get_state({"configurable": {"thread_id": thread}})
    assert _names(stored.values["execution_history"]) == _RESUMED
    assert _channel_kind(compiled) is expected_channel
    assert _channel_kind(paused) is expected_channel

    # The constructor's saver drives compile() and invoke() too (#235).
    own = GoapGraph(_chain(N), max_actions=N + 5, checkpointer=saver)
    config = {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": 10 * N + 50,
    }
    own.invoke(GoalSpec({f"k{N}": True}), {}, config)
    history = own.compile().get_state(config).values["execution_history"]
    assert _names(history) == [f"s{i}" for i in range(N)]
    assert _channel_kind(own.compile()) is expected_channel


async def run_contracts_async(saver: Any, expected_channel: type) -> None:
    graph = GoapGraph(_chain(N), max_actions=N + 5)
    compiled = graph.compile(checkpointer=saver)
    config = {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": 10 * N + 50,
    }
    await compiled.ainvoke(graph.initial_state(GoalSpec({f"k{N}": True}), {}), config)
    history = (await compiled.aget_state(config)).values["execution_history"]
    assert _names(history) == [f"s{i}" for i in range(N)]

    paused, gate = _paused_graph(saver)
    thread = str(uuid4())
    await paused.astart(dict(_START), thread_id=thread)
    gate.go = True
    result = await paused.anotify(thread)
    assert result["status"] == "goal_achieved"
    assert [r.action_name for r in result["execution_history"]] == _RESUMED
    stored = await paused.compiled.aget_state({"configurable": {"thread_id": thread}})
    assert _names(stored.values["execution_history"]) == _RESUMED
    assert _channel_kind(compiled) is expected_channel
    assert _channel_kind(paused) is expected_channel

    # The constructor's saver drives compile() and ainvoke() too (#235).
    own = GoapGraph(_chain(N), max_actions=N + 5, checkpointer=saver)
    config = {
        "configurable": {"thread_id": str(uuid4())},
        "recursion_limit": 10 * N + 50,
    }
    await own.ainvoke(GoalSpec({f"k{N}": True}), {}, config)
    history = (await own.compile().aget_state(config)).values["execution_history"]
    assert _names(history) == [f"s{i}" for i in range(N)]
    assert _channel_kind(own.compile()) is expected_channel


# ---------------------------------------------------------------------------
# In-process savers
# ---------------------------------------------------------------------------


def test_in_memory_saver_sync() -> None:
    run_contracts_sync(InMemorySaver(), DeltaChannel)


async def test_in_memory_saver_async() -> None:
    await run_contracts_async(InMemorySaver(), DeltaChannel)


def test_sqlite_saver_sync() -> None:
    sqlite = pytest.importorskip("langgraph.checkpoint.sqlite")
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    try:
        run_contracts_sync(sqlite.SqliteSaver(conn), DeltaChannel)
    finally:
        conn.close()


async def test_sqlite_saver_async() -> None:
    aio = pytest.importorskip("langgraph.checkpoint.sqlite.aio")
    async with aio.AsyncSqliteSaver.from_conn_string(":memory:") as saver:
        await run_contracts_async(saver, DeltaChannel)


# ---------------------------------------------------------------------------
# Containerized savers
# ---------------------------------------------------------------------------


def _docker_available() -> bool:
    """A reachable daemon that runs Linux containers (the Postgres/Redis images).

    GitHub's Windows runners have a daemon in Windows-container mode: it
    answers ``ping`` but cannot create these containers.
    """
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
def postgres_server() -> Iterator[Any]:
    pytest.importorskip("langgraph.checkpoint.postgres")
    postgres = pytest.importorskip("testcontainers.postgres")
    container = postgres.PostgresContainer("postgres:16", driver=None)
    container.start()
    try:
        yield container
    finally:
        container.stop()


@pytest.fixture
def postgres_url(postgres_server: Any) -> str:
    """A fresh database per test: the shallow and full savers' tables differ."""
    import psycopg

    c = postgres_server
    base = (
        f"postgresql://{c.username}:{c.password}@{c.get_container_host_ip()}:"
        f"{c.get_exposed_port(5432)}"
    )
    name = f"t{uuid4().hex}"
    with psycopg.connect(f"{base}/{c.dbname}", autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE "{name}"')
    return f"{base}/{name}"


@pytest.fixture(scope="module")
def redis_url() -> Iterator[str]:
    pytest.importorskip("langgraph.checkpoint.redis")
    redis = pytest.importorskip("testcontainers.redis")
    container = redis.RedisContainer("redis:8")
    container.start()
    try:
        host = container.get_container_host_ip()
        yield f"redis://{host}:{container.get_exposed_port(6379)}"
    finally:
        container.stop()


@needs_docker
class TestPostgres:
    def test_postgres_saver_sync(self, postgres_url: str) -> None:
        from langgraph.checkpoint.postgres import PostgresSaver

        with PostgresSaver.from_conn_string(postgres_url) as saver:
            saver.setup()
            run_contracts_sync(saver, DeltaChannel)

    async def test_postgres_saver_async(self, postgres_url: str) -> None:
        from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

        async with AsyncPostgresSaver.from_conn_string(postgres_url) as saver:
            await saver.setup()
            await run_contracts_async(saver, DeltaChannel)

    @pytest.mark.filterwarnings("ignore:ShallowPostgresSaver is deprecated")
    def test_shallow_postgres_saver_sync(self, postgres_url: str) -> None:
        from langgraph.checkpoint.postgres.shallow import ShallowPostgresSaver

        with ShallowPostgresSaver.from_conn_string(postgres_url) as saver:
            saver.setup()
            run_contracts_sync(saver, BinaryOperatorAggregate)

    @pytest.mark.filterwarnings("ignore:AsyncShallowPostgresSaver is deprecated")
    async def test_shallow_postgres_saver_async(self, postgres_url: str) -> None:
        from langgraph.checkpoint.postgres.shallow import AsyncShallowPostgresSaver

        async with AsyncShallowPostgresSaver.from_conn_string(postgres_url) as saver:
            await saver.setup()
            await run_contracts_async(saver, BinaryOperatorAggregate)


@asynccontextmanager
async def _async_redis(cls: Any, url: str) -> AsyncIterator[Any]:
    async with cls.from_conn_string(url) as saver:
        await saver.asetup()
        yield saver


@contextmanager
def _sync_redis(cls: Any, url: str) -> Iterator[Any]:
    with cls.from_conn_string(url) as saver:
        saver.setup()
        yield saver


@needs_docker
class TestRedis:
    def test_redis_saver_sync(self, redis_url: str) -> None:
        from langgraph.checkpoint.redis import RedisSaver

        with _sync_redis(RedisSaver, redis_url) as saver:
            run_contracts_sync(saver, DeltaChannel)

    async def test_redis_saver_async(self, redis_url: str) -> None:
        from langgraph.checkpoint.redis.aio import AsyncRedisSaver

        async with _async_redis(AsyncRedisSaver, redis_url) as saver:
            await run_contracts_async(saver, DeltaChannel)

    def test_shallow_redis_saver_sync(self, redis_url: str) -> None:
        from langgraph.checkpoint.redis.shallow import ShallowRedisSaver

        with _sync_redis(ShallowRedisSaver, redis_url) as saver:
            run_contracts_sync(saver, BinaryOperatorAggregate)

    async def test_shallow_redis_saver_async(self, redis_url: str) -> None:
        from langgraph.checkpoint.redis.ashallow import AsyncShallowRedisSaver

        async with _async_redis(AsyncShallowRedisSaver, redis_url) as saver:
            await run_contracts_async(saver, BinaryOperatorAggregate)
