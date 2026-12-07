"""Action QoS (retry policy) for the GOAP executor.

``ActionQos`` is the in-executor retry policy: when an action's
``execute`` / ``aexecute`` callable raises an exception, the executor
consults the action's ``qos`` to decide whether to retry the call with
exponential backoff.

This is **layered below** the existing planner-level replan-on-failure
mechanism.  After ``max_attempts`` are exhausted, the executor surfaces
a single ``action_failed`` result — the planner / observer then decide
whether to replan, blacklist, or escalate.

API surface mirrors Embabel's ``ActionQos`` data class
(``https://github.com/embabel/embabel-agent/blob/HEAD/embabel-agent-api/src/main/kotlin/
com/embabel/agent/core/ActionQos.kt``) with two LangGOAP-specific
additions:

* ``jitter`` — ``±jitter%`` random noise on each backoff to avoid
  thundering-herd on shared dependencies.
* ``retryable_exceptions`` — explicit exception allow-list consulted when
  ``idempotent=False``.  Idempotent actions retry on every exception.

Two ready-made policies are exported:

* :data:`FIRE_ONCE` — single attempt, no retry.  LangGOAP's default
  (matches the legacy ``max_retries=0`` behaviour, so adding ``qos`` to
  an existing project is non-breaking).
* :data:`DEFAULT_RETRY_POLICY` — five attempts, 10s initial backoff,
  5x multiplier, 60s cap.  Mirrors Embabel's ``ActionQos()`` defaults.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class ActionQos:
    """Quality-of-service / retry policy for a single action.

    Attributes:
        max_attempts: Total attempts allowed (1 = no retry).
        backoff_initial_ms: Wait between attempt 1 and 2.
        backoff_multiplier: Factor applied each subsequent retry.
        backoff_max_ms: Hard cap on a single backoff interval.
        jitter: Multiplicative noise applied to each backoff in
            ``[1 - jitter, 1 + jitter]``.  ``0.0`` disables jitter.
        idempotent: When ``True``, retry on **any** exception.  When
            ``False``, retry only on exceptions in
            :attr:`retryable_exceptions`.
        retryable_exceptions: Tuple of exception types that are safe to
            retry even for non-idempotent actions (network hiccups,
            timeouts).  Default: ``(TimeoutError,)``.
        timeout_s: Seconds one attempt may run before the executor stops
            waiting for it and records a failed attempt
            (``failure_kind="timeout"``).  The error is an
            :class:`ActionTimeoutError`, a :class:`TimeoutError`, so the
            default ``retryable_exceptions`` retry it.  ``None`` (the
            default) waits as long as the call takes.  An async callable is
            cancelled; a sync one cannot be, so it is left to finish in a
            background thread while the run moves on: give a timeout to a
            sync action only when running it twice is harmless
            (``idempotent`` or ``read_only``).  ``validate_domain`` warns
            otherwise.
    """

    max_attempts: int = 1
    backoff_initial_ms: float = 250.0
    backoff_multiplier: float = 2.0
    backoff_max_ms: float = 30_000.0
    jitter: float = 0.1
    idempotent: bool = False
    retryable_exceptions: tuple[type[BaseException], ...] = (TimeoutError,)
    timeout_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialise to a JSON-native dict.

        ``retryable_exceptions`` are classes and cannot be serialised; they
        are recorded by name for inspection only and :meth:`from_dict`
        restores the default ``(TimeoutError,)``.  Live actions are rebound
        by name at run time, so the checkpointed form is never consulted for
        retry behaviour.
        """
        return {
            "max_attempts": self.max_attempts,
            "backoff_initial_ms": self.backoff_initial_ms,
            "backoff_multiplier": self.backoff_multiplier,
            "backoff_max_ms": self.backoff_max_ms,
            "jitter": self.jitter,
            "idempotent": self.idempotent,
            "retryable_exceptions": [e.__name__ for e in self.retryable_exceptions],
            "timeout_s": self.timeout_s,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionQos:
        """Reconstruct from :meth:`to_dict` output (exceptions reset to default)."""
        return cls(
            max_attempts=int(data.get("max_attempts", 1)),
            backoff_initial_ms=float(data.get("backoff_initial_ms", 250.0)),
            backoff_multiplier=float(data.get("backoff_multiplier", 2.0)),
            backoff_max_ms=float(data.get("backoff_max_ms", 30_000.0)),
            jitter=float(data.get("jitter", 0.1)),
            idempotent=bool(data.get("idempotent", False)),
            timeout_s=(
                None if data.get("timeout_s") is None else float(data["timeout_s"])
            ),
        )

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError(f"max_attempts must be >= 1, got {self.max_attempts}")
        if self.backoff_initial_ms < 0:
            raise ValueError(
                f"backoff_initial_ms must be >= 0, got {self.backoff_initial_ms}"
            )
        if self.backoff_multiplier < 1.0:
            raise ValueError(
                f"backoff_multiplier must be >= 1.0, got {self.backoff_multiplier}"
            )
        if self.backoff_max_ms < self.backoff_initial_ms:
            raise ValueError(
                "backoff_max_ms must be >= backoff_initial_ms "
                f"({self.backoff_max_ms} < {self.backoff_initial_ms})"
            )
        if not (0.0 <= self.jitter <= 1.0):
            raise ValueError(f"jitter must be in [0, 1], got {self.jitter}")
        if self.timeout_s is not None and not self.timeout_s > 0:
            raise ValueError(f"timeout_s must be > 0 or None, got {self.timeout_s}")

    def compute_backoff_ms(
        self, attempt: int, *, rng: random.Random | None = None
    ) -> float:
        """Backoff in milliseconds *before* retrying after ``attempt``."""
        if attempt < 1:
            raise ValueError(f"attempt must be >= 1, got {attempt}")
        base = self.backoff_initial_ms * (self.backoff_multiplier ** (attempt - 1))
        capped = min(base, self.backoff_max_ms)
        if self.jitter == 0.0:
            return capped
        rng_inst = rng if rng is not None else random.Random()
        factor = 1.0 + rng_inst.uniform(-self.jitter, self.jitter)
        return capped * factor

    def should_retry(self, exception: BaseException, attempt: int) -> bool:
        """Decide whether to retry after ``exception`` on ``attempt``."""
        if attempt >= self.max_attempts:
            return False
        if self.idempotent:
            return True
        return isinstance(exception, self.retryable_exceptions)


class ActionTimeoutError(TimeoutError):
    """An attempt ran past its action's :attr:`ActionQos.timeout_s`.

    Recorded on the failed ``ActionResult`` with ``failure_kind="timeout"``.
    Being a :class:`TimeoutError`, it is retried under the default
    ``retryable_exceptions``.
    """

    def __init__(self, action_name: str, timeout_s: float) -> None:
        super().__init__(
            f"Action {action_name!r} did not finish within its "
            f"{timeout_s:g}s timeout (ActionQos.timeout_s)"
        )
        self.action_name = action_name
        self.timeout_s = timeout_s


FIRE_ONCE: ActionQos = ActionQos(max_attempts=1)
"""Single attempt, no retry."""


DEFAULT_RETRY_POLICY: ActionQos = ActionQos(
    max_attempts=5,
    backoff_initial_ms=10_000.0,
    backoff_multiplier=5.0,
    backoff_max_ms=60_000.0,
    jitter=0.1,
    idempotent=False,
)
"""Mirrors Embabel's ``ActionQos()`` defaults."""


__all__ = [
    "ActionQos",
    "ActionTimeoutError",
    "DEFAULT_RETRY_POLICY",
    "FIRE_ONCE",
]
