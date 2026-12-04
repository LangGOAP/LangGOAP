"""GuardRails — pre/post execution action validation hooks.

Guards are checked before each action execution in GoapExecutor.
A WARN-severity failure is logged but execution continues.
A BLOCK-severity failure aborts the action and triggers replanning.

Guards **fail closed**:

* A guard that raises, or returns something other than a
  :class:`GuardResult`, produces a failed result with the guard's
  ``on_error`` severity, which defaults to ``BLOCK``.  An advisory guard
  opts in to failing open with ``on_error=GuardSeverity.WARN``.
* A guard that only implements ``acheck`` cannot run on the sync path
  (``invoke``, ``start``); :func:`run_guards_sync` raises ``TypeError``
  before any guard runs instead of skipping it.  Use the async driver or
  give the guard a ``check`` method.

Three flavours are provided:

* :class:`ActionGuard` — synchronous protocol (duck-typed, runtime_checkable).
* :class:`AsyncActionGuard` — asynchronous protocol (duck-typed, runtime_checkable).
* :class:`FunctionalGuard` — convenience wrapper that turns a plain callable
  into an :class:`ActionGuard`.

:func:`run_guards_sync` and :func:`run_guards_async` run all registered guards
with per-guard exception isolation: a bad guard never crashes the executor,
and it blocks the action unless it declares ``on_error=WARN``.  :func:`has_blocking_failure` detects whether any result should
abort execution and trigger replanning.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Protocol, runtime_checkable

from langgoap._worker import run_in_worker
from langgoap.actions import ActionSpec

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Severity enum
# ---------------------------------------------------------------------------


class GuardSeverity(str, Enum):
    """Severity of a guard failure.

    * ``WARN``  — failure is logged but execution continues.
    * ``BLOCK`` — failure aborts the action and triggers replanning.
    """

    WARN = "warn"
    BLOCK = "block"


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class GuardResult:
    """Immutable result returned by a guard check.

    Attributes:
        passed:   ``True`` if the guard passed (no problem detected).
        message:  Human-readable explanation of the result.
        severity: Severity level applied when ``passed`` is ``False``.
                  Ignored when ``passed`` is ``True``.
    """

    passed: bool
    message: str
    severity: GuardSeverity = GuardSeverity.WARN


# ---------------------------------------------------------------------------
# Guard protocols
# ---------------------------------------------------------------------------


@runtime_checkable
class ActionGuard(Protocol):
    """Synchronous action guard protocol.

    A guard may also define ``on_error`` (a :class:`GuardSeverity`, default
    ``BLOCK``): the severity of the failed result recorded when ``check``
    raises or returns something other than a :class:`GuardResult`.  It is
    not part of the protocol so existing guards keep matching.
    """

    @property
    def name(self) -> str: ...  # pragma: no cover

    def check(
        self, action: ActionSpec, world_state: dict[str, Any]
    ) -> GuardResult: ...  # pragma: no cover


@runtime_checkable
class AsyncActionGuard(Protocol):
    """Asynchronous action guard protocol.

    ``on_error`` works as for :class:`ActionGuard`.  An async-only guard
    runs only under the async driver (``ainvoke``, ``astart``).
    """

    @property
    def name(self) -> str: ...  # pragma: no cover

    async def acheck(
        self, action: ActionSpec, world_state: dict[str, Any]
    ) -> GuardResult: ...  # pragma: no cover


# ---------------------------------------------------------------------------
# Functional convenience wrapper
# ---------------------------------------------------------------------------


class FunctionalGuard:
    """Wraps a callable into an :class:`ActionGuard`.

    Args:
        name:     Human-readable guard name.
        fn:       A callable ``(action, world_state) -> GuardResult``.
        severity: Default severity applied when constructing failure results
                  inside ``fn``.  This attribute is informational — ``fn``
                  is responsible for embedding severity in the
                  :class:`GuardResult` it returns.
        on_error: Severity of the failed result recorded when ``fn`` raises
                  or returns something other than a :class:`GuardResult`.
                  ``BLOCK`` by default (fail closed); pass
                  ``GuardSeverity.WARN`` for an advisory guard whose own
                  failure must not stop the action.

    Example::

        guard = FunctionalGuard(
            "budget_check",
            lambda action, ws: GuardResult(
                passed=ws.get("budget", 0) > 0,
                message="Insufficient budget",
                severity=GuardSeverity.BLOCK,
            ),
        )
    """

    def __init__(
        self,
        name: str,
        fn: Callable[[ActionSpec, dict[str, Any]], GuardResult],
        severity: GuardSeverity = GuardSeverity.WARN,
        on_error: GuardSeverity = GuardSeverity.BLOCK,
    ) -> None:
        self._name = name
        self._fn = fn
        self.severity = severity
        self.on_error = GuardSeverity(on_error)

    @property
    def name(self) -> str:
        return self._name

    def check(self, action: ActionSpec, world_state: dict[str, Any]) -> GuardResult:
        return self._fn(action, world_state)


# ---------------------------------------------------------------------------
# Runner functions
# ---------------------------------------------------------------------------


def _error_severity(guard: ActionGuard | AsyncActionGuard) -> GuardSeverity:
    """Severity recorded when *guard* itself fails: its ``on_error``, else BLOCK.

    An unrecognised ``on_error`` value fails closed.
    """
    declared = getattr(guard, "on_error", GuardSeverity.BLOCK)
    try:
        return GuardSeverity(declared)
    except ValueError:
        logger.warning(
            "Guard %r has unrecognised on_error=%r; treating it as BLOCK.",
            guard.name,
            declared,
        )
        return GuardSeverity.BLOCK


def _guard_error(guard: ActionGuard | AsyncActionGuard, reason: str) -> GuardResult:
    """The failed result recorded when *guard* raises or returns garbage."""
    severity = _error_severity(guard)
    logger.warning("Guard %r %s (recorded as %s)", guard.name, reason, severity.value)
    return GuardResult(
        passed=False, message=f"Guard {guard.name!r} {reason}", severity=severity
    )


def _checked(guard: ActionGuard | AsyncActionGuard, result: Any) -> GuardResult:
    """Return *result* if it is a :class:`GuardResult`, else a guard error."""
    if isinstance(result, GuardResult):
        return result
    return _guard_error(
        guard, f"returned {type(result).__name__}, expected a GuardResult"
    )


def _log_failures(
    guards: list[ActionGuard | AsyncActionGuard], results: list[GuardResult]
) -> None:
    for guard, result in zip(guards, results):
        if not result.passed:
            logger.warning(
                "Guard %r failed (%s): %s",
                guard.name,
                result.severity.value,
                result.message,
            )


def run_guards_sync(
    guards: list[ActionGuard | AsyncActionGuard],
    action: ActionSpec,
    world_state: dict[str, Any],
) -> list[GuardResult]:
    """Run all guards synchronously and return one :class:`GuardResult` each.

    Guards fail closed.  A guard that raises, or returns something other than
    a :class:`GuardResult`, yields a failed result with its ``on_error``
    severity (``BLOCK`` unless the guard declares ``WARN``).

    Args:
        guards:      Guards to run.
        action:      The action about to execute.
        world_state: Current world state snapshot.

    Returns:
        :class:`GuardResult` for every guard, in order.

    Raises:
        TypeError: A guard implements only ``acheck``.  Raised before any
            guard runs: skipping it would let the action through unchecked.
    """
    # Bind the sync methods up front: this narrows the union for mypy 1.20
    # and 2.4 (which no longer narrows on ``hasattr``), keeps accepting
    # duck-typed guards that implement only ``check``, and refuses an
    # async-only guard before any guard has side effects.
    checks = []
    for guard in guards:
        check = getattr(guard, "check", None)
        if check is None:
            raise TypeError(
                f"Guard {guard.name!r} is async-only (it has acheck but no "
                f"check) and cannot run on the sync path. Use "
                f"GoapGraph.ainvoke / astart, or give the guard a check method."
            )
        checks.append(check)

    results: list[GuardResult] = []
    for guard, check in zip(guards, checks):
        try:
            results.append(_checked(guard, check(action, world_state)))
        except Exception as exc:
            results.append(_guard_error(guard, f"raised: {exc}"))
    _log_failures(guards, results)
    return results


async def _run_guard_async(
    guard: ActionGuard | AsyncActionGuard,
    action: ActionSpec,
    world_state: dict[str, Any],
) -> GuardResult:
    try:
        if hasattr(guard, "acheck"):
            # Protocol duck-typing: hasattr confirms acheck exists on the union.
            result = await guard.acheck(action, world_state)
        else:
            result = await run_in_worker(guard.check, action, world_state)
    except Exception as exc:
        return _guard_error(guard, f"raised: {exc}")
    return _checked(guard, result)


async def run_guards_async(
    guards: list[ActionGuard | AsyncActionGuard],
    action: ActionSpec,
    world_state: dict[str, Any],
) -> list[GuardResult]:
    """Run all guards concurrently via :func:`asyncio.gather`.

    Sync guards are dispatched to a thread executor; async guards are awaited
    directly.  Guards fail closed: a guard that raises, or returns something
    other than a :class:`GuardResult`, yields a failed result with its
    ``on_error`` severity (``BLOCK`` unless the guard declares ``WARN``).

    Args:
        guards:      Guards to run.
        action:      The action about to execute.
        world_state: Current world state snapshot.

    Returns:
        :class:`GuardResult` for every guard.
    """
    if not guards:
        return []
    results: list[GuardResult] = list(
        await asyncio.gather(
            *(_run_guard_async(g, action, world_state) for g in guards)
        )
    )
    _log_failures(guards, results)
    return results


def has_blocking_failure(results: list[GuardResult]) -> bool:
    """Return ``True`` if any result has ``passed=False`` with ``severity=BLOCK``.

    Args:
        results: Output of :func:`run_guards_sync` or :func:`run_guards_async`.

    Returns:
        ``True`` when at least one BLOCK-severity failure is present.
    """
    return any(not r.passed and r.severity is GuardSeverity.BLOCK for r in results)


__all__ = [
    "ActionGuard",
    "AsyncActionGuard",
    "FunctionalGuard",
    "GuardResult",
    "GuardSeverity",
    "has_blocking_failure",
    "run_guards_async",
    "run_guards_sync",
]
