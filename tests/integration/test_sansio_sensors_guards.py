"""Sensors and guards run through one sans-IO core (#146, step 1).

The decision logic (what to run, in what order, how a result or an error
becomes state or a GuardResult) lives in generators that never call user
code; two thin drivers do the calling, one sync and one async.  This
matrix runs every scenario through both drivers and requires the same
results, the same world state and the same warnings.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from langgoap import (
    ActionSpec,
    FunctionalGuard,
    GuardResult,
    GuardSeverity,
    run_guards_async,
    run_guards_sync,
    run_sensors_async,
    run_sensors_sync,
)
from langgoap.sensors import FunctionalSensor

ACTION = ActionSpec("ship", {}, {"shipped": True})


class _AsyncOnlySensor:
    name = "async_only"

    async def asense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        return {"async_seen": True}


class _AsyncGuard:
    name = "async_guard"

    async def acheck(self, action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
        return GuardResult(passed=ws.get("ok", False), message="needs ok")


def _boom(_: dict[str, Any]) -> dict[str, Any]:
    raise RuntimeError("sensor down")


SENSOR_CASES: dict[str, list[Any]] = {
    "empty": [],
    "dependent chain": [
        FunctionalSensor("a", lambda ws: {"a": 1}),
        FunctionalSensor("b", lambda ws: {"b": ws["a"] + 1}),
    ],
    "a failure is skipped": [
        FunctionalSensor("first", lambda ws: {"x": 1}),
        FunctionalSensor("broken", _boom),
        FunctionalSensor("last", lambda ws: {"y": ws["x"]}),
    ],
    "a non-mapping is skipped, not recorded": [
        FunctionalSensor("bad", lambda ws: ["not", "a", "dict"]),  # type: ignore[arg-type,return-value]
        FunctionalSensor("good", lambda ws: {"z": True}),
    ],
}


def _guard(name: str, fn: Any, on_error: GuardSeverity | None = None) -> Any:
    guard = FunctionalGuard(name=name, fn=fn)
    if on_error is not None:
        guard.on_error = on_error  # type: ignore[attr-defined]
    return guard


def _raise(action: ActionSpec, ws: dict[str, Any]) -> GuardResult:
    raise RuntimeError("guard down")


GUARD_CASES: dict[str, list[Any]] = {
    "empty": [],
    "pass, warn and block": [
        _guard("ok", lambda a, ws: GuardResult(passed=True, message="")),
        _guard(
            "warn",
            lambda a, ws: GuardResult(
                passed=False, message="hm", severity=GuardSeverity.WARN
            ),
        ),
        _guard(
            "block",
            lambda a, ws: GuardResult(
                passed=False, message="no", severity=GuardSeverity.BLOCK
            ),
        ),
    ],
    "a raising guard fails closed": [_guard("raises", _raise)],
    "on_error=WARN is honoured": [_guard("soft", _raise, GuardSeverity.WARN)],
    "garbage fails closed": [_guard("garbage", lambda a, ws: "yes")],
}


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return sorted(
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    )


class TestSensorParity:
    @pytest.mark.parametrize("case", list(SENSOR_CASES))
    async def test_both_drivers_agree(
        self, case: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        sensors = SENSOR_CASES[case]
        caplog.set_level(logging.WARNING)
        sync_ws: dict[str, Any] = {"seed": 0}
        sync_results = run_sensors_sync(sensors, sync_ws)
        sync_logs = _warnings(caplog)
        caplog.clear()
        async_ws: dict[str, Any] = {"seed": 0}
        async_results = await run_sensors_async(sensors, async_ws)
        assert async_results == sync_results
        assert async_ws == sync_ws
        assert _warnings(caplog) == sync_logs

    def test_dependent_sensors_see_earlier_updates(self) -> None:
        ws: dict[str, Any] = {}
        run_sensors_sync(SENSOR_CASES["dependent chain"], ws)
        assert ws == {"a": 1, "b": 2}

    async def test_a_non_mapping_is_logged_and_not_recorded(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        caplog.set_level(logging.WARNING)
        ws: dict[str, Any] = {}
        results = await run_sensors_async(
            SENSOR_CASES["a non-mapping is skipped, not recorded"], ws
        )
        assert results == [("good", {"z": True})]
        assert any("expected a mapping" in m for m in _warnings(caplog))

    async def test_async_only_sensors_run_async_and_refuse_sync(self) -> None:
        ws: dict[str, Any] = {}
        assert await run_sensors_async([_AsyncOnlySensor()], ws) == [
            ("async_only", {"async_seen": True})
        ]
        ran: list[str] = []
        first = FunctionalSensor("first", lambda w: ran.append("first") or {})  # type: ignore[func-returns-value]
        with pytest.raises(TypeError, match="async-only"):
            run_sensors_sync([first, _AsyncOnlySensor()], {})
        assert ran == []  # refused before any sensor ran


class TestGuardParity:
    @pytest.mark.parametrize("case", list(GUARD_CASES))
    async def test_both_drivers_agree(
        self, case: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        guards = GUARD_CASES[case]
        caplog.set_level(logging.WARNING)
        sync_results = run_guards_sync(guards, ACTION, {})
        sync_logs = _warnings(caplog)
        caplog.clear()
        async_results = await run_guards_async(guards, ACTION, {})
        assert async_results == sync_results
        assert _warnings(caplog) == sync_logs

    def test_pass_warn_and_block_mean_what_they_say(self) -> None:
        results = run_guards_sync(GUARD_CASES["pass, warn and block"], ACTION, {})
        assert [(r.passed, r.severity) for r in results] == [
            (True, GuardSeverity.WARN),  # ignored when passed
            (False, GuardSeverity.WARN),
            (False, GuardSeverity.BLOCK),
        ]
        assert [r.message for r in results] == ["", "hm", "no"]

    def test_fail_closed_severities(self) -> None:
        [hard] = run_guards_sync(
            GUARD_CASES["a raising guard fails closed"], ACTION, {}
        )
        [soft] = run_guards_sync(GUARD_CASES["on_error=WARN is honoured"], ACTION, {})
        [junk] = run_guards_sync(GUARD_CASES["garbage fails closed"], ACTION, {})
        assert (hard.passed, hard.severity) == (False, GuardSeverity.BLOCK)
        assert (soft.passed, soft.severity) == (False, GuardSeverity.WARN)
        assert junk.severity is GuardSeverity.BLOCK and "expected a GuardResult" in (
            junk.message or ""
        )

    async def test_async_only_guards(self) -> None:
        [result] = await run_guards_async([_AsyncGuard()], ACTION, {"ok": True})
        assert result.passed
        with pytest.raises(TypeError, match="async-only"):
            run_guards_sync([_AsyncGuard()], ACTION, {})


class TestTheCoreIsSansIO:
    """The cores can be stepped by hand: they never call user code."""

    def test_sensor_core(self) -> None:
        from langgoap._sansio import Outcome
        from langgoap.sensors import sensor_steps

        never_called = FunctionalSensor("s", lambda ws: pytest.fail("called"))
        other = FunctionalSensor("t", lambda ws: pytest.fail("called"))
        ws: dict[str, Any] = {}
        core = sensor_steps([never_called, other], ws)
        assert next(core) is never_called
        assert core.send(Outcome(value={"a": 1})) is other
        assert ws == {"a": 1}
        with pytest.raises(StopIteration) as done:
            core.send(Outcome(error=RuntimeError("x")))
        assert done.value.value == [("s", {"a": 1})]

    def test_guard_core(self) -> None:
        from langgoap._sansio import Batch, Outcome
        from langgoap.guards import guard_steps

        guards = GUARD_CASES["pass, warn and block"]
        core = guard_steps(guards)
        batch = next(core)
        assert isinstance(batch, Batch) and list(batch) == guards
        with pytest.raises(StopIteration) as done:
            core.send(
                [
                    Outcome(value=GuardResult(passed=True, message="")),
                    Outcome(error=RuntimeError("down")),
                    Outcome(value="garbage"),
                ]
            )
        results = done.value.value
        assert [r.passed for r in results] == [True, False, False]
