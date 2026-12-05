"""Sans-IO step functions and their sync / async drivers (#146).

Runtime logic that must behave the same on the sync and async paths is
written once, as a generator that *never calls user code*.  It yields a
request (a sensor to run, a batch of guards to check), receives the
:class:`Outcome` of that request, and finally returns its result.  Two thin
drivers do the calling: :func:`drive_sync` calls the sync method,
:func:`drive_async` awaits the async one.  Ordering, error handling and
bookkeeping then exist in one place and cannot drift between the paths
(the class of bug behind #125, #129 and #132).

A :class:`Batch` request asks for several calls whose outcomes come back
together, in order: the sync driver makes them one after another, the
async driver concurrently with :func:`asyncio.gather`.

Planning strategies use the same drivers: a strategy written as a step
function (:mod:`langgoap.planner.steps`) yields its I/O, and the planner
node's driver answers it alongside the node's own requests.

Drivers catch ``Exception`` from the call and hand it to the step function
as ``Outcome(error=...)``; ``BaseException`` (cancellation, interrupts)
propagates.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Generator
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

R = TypeVar("R")
Q = TypeVar("Q")


@dataclass(frozen=True)
class Outcome:
    """What a request produced: a value, or the exception it raised."""

    value: Any = None
    error: Exception | None = None


class Batch(tuple, Generic[Q]):
    """Several requests answered together with a list of outcomes, in order."""


Steps = Generator[Any, Any, R]


def ok(outcome: Outcome) -> Any:
    """The outcome's value; its error is raised in the step function."""
    if outcome.error is not None:
        raise outcome.error
    return outcome.value


def _call_sync(call: Callable[[Any], Any], request: Any) -> Outcome:
    try:
        return Outcome(value=call(request))
    except Exception as exc:
        return Outcome(error=exc)


async def _call_async(call: Callable[[Any], Awaitable[Any]], request: Any) -> Outcome:
    try:
        return Outcome(value=await call(request))
    except Exception as exc:
        return Outcome(error=exc)


def drive_sync(steps: Steps[R], call: Callable[[Any], Any]) -> R:
    """Run ``steps`` to completion, answering each request with ``call``."""
    try:
        request = next(steps)
        while True:
            if isinstance(request, Batch):
                reply: Any = [_call_sync(call, r) for r in request]
            else:
                reply = _call_sync(call, request)
            request = steps.send(reply)
    except StopIteration as done:
        result: R = done.value
        return result


async def drive_async(steps: Steps[R], call: Callable[[Any], Awaitable[Any]]) -> R:
    """Run ``steps`` to completion, awaiting ``call`` for each request."""
    try:
        request = next(steps)
        while True:
            if isinstance(request, Batch):
                reply: Any = list(
                    await asyncio.gather(*(_call_async(call, r) for r in request))
                )
            else:
                reply = await _call_async(call, request)
            request = steps.send(reply)
    except StopIteration as done:
        result: R = done.value
        return result
