"""``ActionQos(timeout_s=...)``: an attempt that runs too long fails, it is not waited on.

A hung ``execute`` used to hold its step until the run was stopped from
outside.  With a timeout the executor stops waiting at the deadline and
records a failed attempt (``failure_kind="timeout"``).  That attempt goes
through the same machinery as any other failure: it is retried under the
action's QoS, and once the attempts run out the planner re-plans around it.

Sync and async paths are checked against each other.  An async callable is
cancelled; a sync one cannot be, so it is left to finish in a daemon thread.
Every hung call here waits on an event the test sets on the way out, so no
thread outlives its test.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

from langgoap import ActionQos, ActionSpec, FailureKind, GoalSpec, GoapGraph
from langgoap.qos import ActionTimeoutError
from langgoap.tracing import current_thread_id

#: Short enough to keep the suite fast, long enough for a coarse OS timer.
DEADLINE_S = 0.2
#: Hung calls are released at the end of each test; this only bounds them.
HANG_S = 30.0
#: A timed-out step must end well before a hung call would.
SLACK_S = 5.0


@pytest.fixture
def release() -> Iterator[threading.Event]:
    event = threading.Event()
    yield event
    event.set()


def _qos(**overrides: Any) -> ActionQos:
    settings: dict[str, Any] = {
        "timeout_s": DEADLINE_S,
        "backoff_initial_ms": 0.0,
        "backoff_max_ms": 0.0,
        "jitter": 0.0,
        "idempotent": True,
    }
    settings.update(overrides)
    return ActionQos(**settings)


def _fallback() -> ActionSpec:
    return ActionSpec(
        name="fallback",
        preconditions={"start": True},
        effects={"done": True},
        cost=5.0,
        execute=lambda ws: {"done": True, "via": "fallback"},
    )


def _goal() -> GoalSpec:
    return GoalSpec(conditions={"done": True})


def _failed(result: dict[str, Any]) -> list[Any]:
    return [r for r in result["execution_history"] if not r.success]


class TestSyncTimeout:
    def test_hung_action_is_retried_then_replanned_around(
        self, release: threading.Event
    ) -> None:
        calls: list[int] = []

        def hang(ws: dict[str, Any]) -> dict[str, Any]:
            calls.append(1)
            release.wait(HANG_S)
            return {"done": True}

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            execute=hang,
            qos=_qos(max_attempts=2),
        )
        started = time.monotonic()
        result = GoapGraph([primary, _fallback()]).invoke(_goal(), {"start": True})
        elapsed = time.monotonic() - started

        assert result["status"] == "goal_achieved"
        assert result["world_state"]["via"] == "fallback"
        assert len(calls) == 2  # max_attempts, then the planner gave up on it
        (failed,) = _failed(result)
        assert failed.action_name == "primary"
        assert failed.failure_kind is FailureKind.TIMEOUT
        assert "0.2s timeout" in (failed.error or "")
        assert elapsed < 2 * DEADLINE_S + SLACK_S

    def test_a_retry_that_answers_in_time_succeeds(
        self, release: threading.Event
    ) -> None:
        calls: list[int] = []

        def hang_once(ws: dict[str, Any]) -> dict[str, Any]:
            calls.append(1)
            if len(calls) == 1:
                release.wait(HANG_S)
            return {"done": True, "via": "primary"}

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            execute=hang_once,
            qos=_qos(max_attempts=2),
        )
        result = GoapGraph([primary, _fallback()]).invoke(_goal(), {"start": True})

        assert result["status"] == "goal_achieved"
        assert result["world_state"]["via"] == "primary"
        assert len(calls) == 2
        assert _failed(result) == []

    def test_a_fast_action_is_unaffected(self) -> None:
        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            execute=lambda ws: {"done": True, "via": "primary"},
            qos=_qos(timeout_s=5.0),
        )
        result = GoapGraph([primary]).invoke(_goal(), {"start": True})
        assert result["status"] == "goal_achieved"
        assert result["world_state"]["via"] == "primary"

    def test_the_actions_own_timeout_error_is_transient(self) -> None:
        def raises(ws: dict[str, Any]) -> dict[str, Any]:
            raise TimeoutError("upstream gateway timed out")

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            execute=raises,
            qos=_qos(timeout_s=5.0),
        )
        result = GoapGraph([primary, _fallback()]).invoke(_goal(), {"start": True})
        (failed,) = _failed(result)
        assert failed.failure_kind is FailureKind.TRANSIENT
        assert failed.error == "upstream gateway timed out"

    def test_the_call_runs_in_the_runs_context(self) -> None:
        seen: list[str | None] = []

        def execute(ws: dict[str, Any]) -> dict[str, Any]:
            seen.append(current_thread_id())
            return {"done": True}

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            execute=execute,
            qos=_qos(timeout_s=5.0),
        )
        GoapGraph([primary]).invoke(
            _goal(),
            {"start": True},
            config={"configurable": {"thread_id": "t-timeout"}},
        )
        assert seen == ["t-timeout"]

    def test_an_abandoned_call_cannot_write_into_the_run(
        self, release: threading.Event
    ) -> None:
        finished = threading.Event()

        def hang_then_scribble(ws: dict[str, Any]) -> dict[str, Any]:
            release.wait(HANG_S)
            ws["scribbled"] = True
            finished.set()
            return {"done": True}

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            execute=hang_then_scribble,
            qos=_qos(max_attempts=1),
        )
        result = GoapGraph([primary, _fallback()]).invoke(_goal(), {"start": True})
        release.set()
        assert finished.wait(SLACK_S)
        assert "scribbled" not in result["world_state"]
        assert all(
            "scribbled" not in r.state_after for r in result["execution_history"]
        )


def _mutating(qos: ActionQos | None, *, raises: bool = False) -> ActionSpec:
    def execute(ws: dict[str, Any]) -> None:
        ws["mutated"] = True
        if raises:
            raise RuntimeError("boom")

    return ActionSpec(
        name="primary",
        preconditions={"start": True},
        effects={"done": True},
        cost=1.0,
        execute=execute,
        qos=qos,
    )


_TIMED = [None, _qos(timeout_s=5.0)]


class TestInPlaceChanges:
    """A call that ends in time behaves as it would without a timeout."""

    @pytest.mark.parametrize("qos", _TIMED, ids=["untimed", "timed"])
    def test_sync(self, qos: ActionQos | None) -> None:
        result = GoapGraph([_mutating(qos)]).invoke(_goal(), {"start": True})
        assert result["world_state"]["mutated"] is True

    @pytest.mark.parametrize("qos", _TIMED, ids=["untimed", "timed"])
    async def test_async(self, qos: ActionQos | None) -> None:
        result = await GoapGraph([_mutating(qos)]).ainvoke(_goal(), {"start": True})
        assert result["world_state"]["mutated"] is True

    @pytest.mark.parametrize("qos", _TIMED, ids=["untimed", "timed"])
    def test_a_failed_call_records_the_same_state_after(
        self, qos: ActionQos | None
    ) -> None:
        action = _mutating(qos, raises=True)
        result = GoapGraph([action, _fallback()]).invoke(_goal(), {"start": True})
        (failed,) = _failed(result)
        assert failed.state_after.get("mutated") is True


class TestAsyncTimeout:
    async def test_hung_coroutine_is_cancelled_then_replanned_around(self) -> None:
        cancelled: list[int] = []

        async def hang(ws: dict[str, Any]) -> dict[str, Any]:
            try:
                await asyncio.sleep(HANG_S)
            except asyncio.CancelledError:
                cancelled.append(1)
                raise
            return {"done": True}

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            aexecute=hang,
            qos=_qos(max_attempts=2),
        )
        started = time.monotonic()
        result = await GoapGraph([primary, _fallback()]).ainvoke(
            _goal(), {"start": True}
        )
        elapsed = time.monotonic() - started

        assert result["status"] == "goal_achieved"
        assert result["world_state"]["via"] == "fallback"
        await asyncio.sleep(0)  # let the last cancellation land
        assert len(cancelled) == 2
        (failed,) = _failed(result)
        assert failed.failure_kind is FailureKind.TIMEOUT
        assert elapsed < 2 * DEADLINE_S + SLACK_S

    async def test_sync_execute_on_the_async_path_times_out(
        self, release: threading.Event
    ) -> None:
        def hang(ws: dict[str, Any]) -> dict[str, Any]:
            release.wait(HANG_S)
            return {"done": True}

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            execute=hang,
            qos=_qos(max_attempts=1),
        )
        result = await GoapGraph([primary, _fallback()]).ainvoke(
            _goal(), {"start": True}
        )
        assert result["status"] == "goal_achieved"
        (failed,) = _failed(result)
        assert failed.failure_kind is FailureKind.TIMEOUT

    async def test_the_coroutines_own_timeout_error_is_transient(self) -> None:
        async def raises(ws: dict[str, Any]) -> dict[str, Any]:
            raise TimeoutError("upstream gateway timed out")

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            aexecute=raises,
            qos=_qos(timeout_s=5.0),
        )
        result = await GoapGraph([primary, _fallback()]).ainvoke(
            _goal(), {"start": True}
        )
        (failed,) = _failed(result)
        assert failed.failure_kind is FailureKind.TRANSIENT

    async def test_retry_hook_hears_the_timeout(self) -> None:
        heard: list[BaseException] = []

        class Recorder:
            async def aon_action_retry(
                self, action: Any, attempt: int, error: BaseException, backoff: float
            ) -> None:
                heard.append(error)

        calls: list[int] = []

        async def hang_once(ws: dict[str, Any]) -> dict[str, Any]:
            calls.append(1)
            if len(calls) == 1:
                await asyncio.sleep(HANG_S)
            return {"done": True}

        primary = ActionSpec(
            name="primary",
            preconditions={"start": True},
            effects={"done": True},
            cost=1.0,
            aexecute=hang_once,
            qos=_qos(max_attempts=2),
        )
        result = await GoapGraph([primary], tracer=Recorder()).ainvoke(  # type: ignore[arg-type]
            _goal(), {"start": True}
        )
        assert result["status"] == "goal_achieved"
        assert [type(e) for e in heard] == [ActionTimeoutError]


class TestParallelWaveTimeout:
    """Each wave member is held to its own deadline, not the wave's."""

    def _wave(self, release: threading.Event) -> tuple[list[ActionSpec], list[str]]:
        calls: list[str] = []

        def hang_once(ws: dict[str, Any]) -> dict[str, Any]:
            calls.append("flaky")
            if calls.count("flaky") == 1:
                release.wait(HANG_S)
            return {"a": True}

        def slow(ws: dict[str, Any]) -> dict[str, Any]:
            calls.append("slow")
            time.sleep(3 * DEADLINE_S)  # past flaky's deadline, inside its own
            return {"b": True}

        actions = [
            ActionSpec(
                name="flaky",
                effects={"a": True},
                execute=hang_once,
                qos=_qos(max_attempts=2),
            ),
            ActionSpec(
                name="slow",
                effects={"b": True},
                execute=slow,
                qos=_qos(timeout_s=10 * DEADLINE_S),
            ),
        ]
        return actions, calls

    def test_sync_wave(self, release: threading.Event) -> None:
        actions, calls = self._wave(release)
        result = GoapGraph(actions, executor="parallel").invoke(
            GoalSpec(conditions={"a": True, "b": True}), {}
        )
        assert result["status"] == "goal_achieved"
        assert calls.count("flaky") == 2
        assert calls.count("slow") == 1
        assert _failed(result) == []

    async def test_async_wave(self, release: threading.Event) -> None:
        actions, calls = self._wave(release)
        result = await GoapGraph(actions, executor="parallel").ainvoke(
            GoalSpec(conditions={"a": True, "b": True}), {}
        )
        assert result["status"] == "goal_achieved"
        assert calls.count("flaky") == 2
        assert calls.count("slow") == 1
        assert _failed(result) == []
