"""Idempotency keys and reconciliation for at-most-once actions (issue #141).

LangGraph re-runs a node when a run resumes, and a process can die halfway
through one.  Durable execution therefore does not give exactly-once tool
calls; the standard answer is an idempotency key the provider dedupes on,
plus *reconciliation*: on resume, find out whether the interrupted call
completed before calling it again.

The sequential executor commits an intent before an action's ``execute``
and sets :func:`current_idempotency_key` while it runs.  The key is
deterministic in the thread, the action and the attempt, so a re-run after
a crash sees the same key.  When a run resumes into an action whose intent
has no result, the action is reconciled (see ``ActionSpec.reconcile``).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

__all__ = [
    "RECONCILE_INTERRUPT_TYPE",
    "ReconcileOutcome",
    "current_idempotency_key",
]

#: What ``ActionSpec.reconcile`` answers.
ReconcileOutcome = Literal["done", "not_done", "unknown"]
RECONCILE_OUTCOMES: tuple[str, ...] = ("done", "not_done", "unknown")

#: ``type`` of the interrupt payload that asks a human to reconcile.
RECONCILE_INTERRUPT_TYPE = "reconcile"

_KEY: ContextVar[str | None] = ContextVar("langgoap_idempotency_key", default=None)


def current_idempotency_key() -> str | None:
    """The idempotency key of the action running now, or ``None``.

    Pass it to a provider that dedupes requests (a payment API's
    ``Idempotency-Key`` header, an order's client reference): a run that
    resumes into the same attempt after a crash gets the same key.
    """
    return _KEY.get()


@contextmanager
def idempotency_scope(key: str) -> Iterator[None]:
    """Make *key* the :func:`current_idempotency_key` inside the block."""
    token = _KEY.set(key)
    try:
        yield
    finally:
        _KEY.reset(token)


def attempt_key(thread_id: str | None, action_name: str, attempt: int) -> str:
    """The idempotency key of one attempt of an action in a thread.

    ``attempt`` is the length of the execution history when the attempt
    began: it is the same on every replay of that attempt and grows with
    each recorded result, so a retry or a later run of the same action gets
    a new key.
    """
    return f"{thread_id if thread_id is not None else '-'}:{action_name}:{attempt}"


def check_outcome(action_name: str, outcome: Any) -> str:
    """Validate what a ``reconcile`` callable answered."""
    if outcome in RECONCILE_OUTCOMES:
        return str(outcome)
    raise ValueError(
        f"ActionSpec({action_name!r}).reconcile returned {outcome!r}; expected "
        "'done', 'not_done' or 'unknown'"
    )


def human_outcome(resume_value: Any) -> str | None:
    """Read a human's answer to a reconcile question, or ``None`` if invalid.

    ``"done"`` / ``True`` / ``{"done": True}`` mean the action completed;
    ``"not_done"`` / ``False`` / ``{"done": False}`` mean it did not.
    """
    if isinstance(resume_value, dict):
        resume_value = resume_value.get("done")
    if resume_value is True or resume_value == "done":
        return "done"
    if resume_value is False or resume_value == "not_done":
        return "not_done"
    return None


def reconcile_payload(
    action_name: str, key: str, error: str | None = None
) -> dict[str, Any]:
    """The interrupt payload that asks a human whether an action completed."""
    payload: dict[str, Any] = {
        "type": RECONCILE_INTERRUPT_TYPE,
        "action": action_name,
        "idempotency_key": key,
        "question": (
            f"The run stopped while {action_name!r} was running and nothing "
            "recorded its result. Did it complete? Answer 'done' or 'not_done'."
        ),
    }
    if error is not None:
        payload["error"] = error
    return payload
