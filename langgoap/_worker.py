"""Run synchronous callables from the async path without losing the run's context."""

from __future__ import annotations

import asyncio
import contextvars
import threading
from typing import Any, Awaitable, Callable


async def run_in_worker(func: Callable[..., Any], *args: Any) -> Any:
    """Run a synchronous callable in the default executor, in the caller's context.

    ``loop.run_in_executor`` does not copy context variables, so LangGraph's
    run config (and with it :func:`~langgoap.tracing.current_thread_id`) would be lost in sync
    actions, sensors, guards and resolvers on the async path.
    """
    loop = asyncio.get_running_loop()
    context = contextvars.copy_context()
    return await loop.run_in_executor(None, context.run, func, *args)


def call_with_deadline(
    func: Callable[..., Any],
    *args: Any,
    timeout_s: float,
    on_timeout: Callable[[], BaseException],
) -> Any:
    """``func(*args)`` in the caller's context, waited for at most *timeout_s*.

    A running Python call cannot be cancelled, so the call runs in a daemon
    thread and, past the deadline, the caller stops waiting and raises
    ``on_timeout()``.  The abandoned call may still finish later; its result
    or error is dropped.  A daemon thread rather than a pool, so a call that
    never returns does not hold the interpreter open at exit.
    """
    context = contextvars.copy_context()
    box: dict[str, Any] = {}
    done = threading.Event()

    def run() -> None:
        try:
            box["value"] = context.run(func, *args)
        except BaseException as error:  # handed to the waiting caller
            box["error"] = error
        finally:
            done.set()

    threading.Thread(target=run, name="langgoap-deadline", daemon=True).start()
    if not done.wait(timeout_s):
        raise on_timeout()
    if "error" in box:
        raise box["error"]
    return box["value"]


async def run_in_daemon(func: Callable[..., Any], *args: Any) -> Any:
    """Like :func:`run_in_worker`, but in a daemon thread of its own.

    For a call that may be abandoned at a deadline: in the default executor
    a call that never returns would hold one of its few workers for good, and
    the event loop's shutdown waits for it.
    """
    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()
    context = contextvars.copy_context()

    def settle(value: Any, error: BaseException | None) -> None:
        if future.done():  # the caller stopped waiting
            return
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(value)

    def run() -> None:
        value: Any = None
        error: BaseException | None = None
        try:
            value = context.run(func, *args)
        except BaseException as raised:  # handed to the waiting caller
            error = raised
        try:
            loop.call_soon_threadsafe(settle, value, error)
        except RuntimeError:  # the loop closed while the call ran
            pass

    threading.Thread(target=run, name="langgoap-deadline", daemon=True).start()
    return await future


async def await_with_deadline(
    awaitable: Awaitable[Any],
    *,
    timeout_s: float,
    on_timeout: Callable[[], BaseException],
) -> Any:
    """Await *awaitable* for at most *timeout_s*, then cancel it and raise.

    Unlike ``asyncio.wait_for``, a ``TimeoutError`` the awaitable raises
    itself propagates unchanged: only the deadline raises ``on_timeout()``.
    The cancelled task is not awaited, so a callee that ignores cancellation
    (or a sync callable in a worker thread) cannot hold the run past its
    deadline.
    """
    task = asyncio.ensure_future(awaitable)
    try:
        done, _ = await asyncio.wait({task}, timeout=timeout_s)
    except asyncio.CancelledError:
        task.cancel()
        raise
    if not done:
        task.cancel()
        # Retrieve whatever it ends with, so asyncio does not log it as
        # never retrieved.
        task.add_done_callback(_consume)
        raise on_timeout()
    return task.result()


def _consume(task: asyncio.Future[Any]) -> None:
    if not task.cancelled():
        task.exception()


__all__ = [
    "await_with_deadline",
    "call_with_deadline",
    "run_in_daemon",
    "run_in_worker",
]
