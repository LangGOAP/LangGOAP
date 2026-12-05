"""Per-thread mailboxes for the thread API (#145).

Each ``thread_id`` has its own mailbox, so independent threads run
concurrently while calls on one thread stay ordered.  One caller at a time
holds a mailbox's *baton* and runs calls.  A concurrent caller queues with a
future and waits; when the holder is done with its own call it hands the
baton to the next waiting caller, which then runs its own call in its own
context (a sync caller in its OS thread, an async caller on its loop) and so
can time out or be cancelled on its own.

A call made *during* a run of the owning graph (from an action or
``on_stop``, recognised through :data:`DRAINING`) must not start a nested
run: it is queued without a future and the holder runs it after the current
call, in order; for another thread's idle mailbox, after its own mailbox.

:class:`ThreadMailboxes` is the state machine only: it decides who runs
what and when.  Running a call is the job of
:class:`~langgoap.graph.threads.ThreadDispatcher`.
"""

from __future__ import annotations

import asyncio
import threading
from collections import deque
from concurrent.futures import Future, InvalidStateError
from concurrent.futures import TimeoutError as FutureTimeout
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any


class ThreadCancelled(Exception):
    """A thread-API call was cancelled by :meth:`GoapGraph.cancel`."""

    def __init__(self, thread_id: str) -> None:
        super().__init__(f"Thread {thread_id!r} was cancelled")
        self.thread_id = thread_id


_BATON = object()
"""Resolves a waiting caller's future: it now holds the thread's mailbox."""

DRAINING: ContextVar[dict[int, list[str]] | None] = ContextVar(
    "langgoap_thread_api_draining", default=None
)
"""Graphs this context is running a thread-API call for (``id`` -> deferred threads)."""


@dataclass(eq=False)
class Call:
    """One queued thread-API call; ``future`` is ``None`` when made during a run."""

    kind: str
    payload: Any
    future: Future[Any] | None


@dataclass(eq=False)
class Mailbox:
    """A thread's queue and who holds it."""

    queue: deque[Call] = field(default_factory=deque)
    running: bool = False
    task: asyncio.Future[Any] | None = None
    loop: asyncio.AbstractEventLoop | None = None
    cancel_requested: bool = False


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _hand_baton(call: Call) -> bool:
    """Give the baton to a waiting caller; ``False`` if it gave up."""
    assert call.future is not None
    try:
        if call.future.cancelled():
            return False
        call.future.set_result(_BATON)
    except InvalidStateError:
        return False
    return True


def _busy(thread_id: str, timeout: float | None) -> TimeoutError:
    return TimeoutError(
        f"Thread {thread_id!r} stayed busy for {timeout}s; the call was "
        "withdrawn without running."
    )


class ThreadMailboxes:
    """The mailboxes of one graph's threads; safe from any OS thread or loop.

    Args:
        owner: ``id()`` of the owning graph, the key under which
            :data:`DRAINING` marks a run of that graph.
    """

    def __init__(self, owner: int) -> None:
        self._owner = owner
        self._lock = threading.Lock()
        self._boxes: dict[str, Mailbox] = {}

    def __len__(self) -> int:
        """Threads with a mailbox (one is released once it goes idle)."""
        with self._lock:
            return len(self._boxes)

    def admit(
        self, thread_id: str, kind: str, payload: Any
    ) -> tuple[Call | None, bool, dict[int, list[str]] | None]:
        """Queue or admit a call: ``(call, must_wait, context)``.

        ``call`` is ``None`` when the call was queued during a run of the
        owning graph (the caller returns ``None``).  ``must_wait`` is
        ``True`` when the caller queued behind another holder and must wait
        for the baton.
        """
        context = DRAINING.get()
        deferred = context.get(self._owner) if context else None
        call = Call(kind, payload, None if deferred is not None else Future())
        with self._lock:
            box = self._boxes.get(thread_id)
            if box is None:
                box = self._boxes[thread_id] = Mailbox()
            if deferred is not None:
                box.queue.append(call)
                if not box.running and thread_id not in deferred:
                    deferred.append(thread_id)
                return None, False, context
            if not box.running:
                box.running = True
                return call, False, context
            box.queue.append(call)
            return call, True, context

    def next_call(self, thread_id: str) -> Call | None:
        """The next call this holder runs, or ``None`` once it let go of the baton.

        A queued-during-a-run call is run by the holder; a waiting caller
        receives the baton instead.  An empty mailbox is released.
        """
        with self._lock:
            box = self._boxes[thread_id]
            box.task = None
            while box.queue:
                call = box.queue.popleft()
                if call.future is None:
                    return call
                if _hand_baton(call):
                    box.loop = None
                    return None
            box.running = False
            box.loop = None
            del self._boxes[thread_id]
            return None

    def release(self, thread_id: str) -> None:
        """After a failure, pass the baton to the next waiting caller, if any.

        Calls queued during a run stay queued for the next caller on the
        thread.
        """
        with self._lock:
            box = self._boxes.get(thread_id)
            if box is None:
                return
            box.task = None
            box.loop = None
            for call in list(box.queue):
                if call.future is None:
                    continue
                box.queue.remove(call)
                if _hand_baton(call):
                    return
            box.running = False
            if not box.queue:
                del self._boxes[thread_id]

    def withdraw(self, thread_id: str, call: Call) -> bool:
        """Take a waiting call out of the queue; ``False`` if it was already served."""
        with self._lock:
            box = self._boxes.get(thread_id)
            if box is not None and call in box.queue:
                box.queue.remove(call)
                return True
            return False

    def wait_turn_sync(self, thread_id: str, call: Call, timeout: float | None) -> None:
        """Block until this caller holds the thread's baton."""
        assert call.future is not None
        with self._lock:
            box = self._boxes.get(thread_id)
            holder_loop = box.loop if box is not None else None
        if holder_loop is not None and holder_loop is _running_loop():
            self.withdraw(thread_id, call)
            raise RuntimeError(
                f"Thread {thread_id!r} is running on this event loop; a "
                "blocking call here would never get its turn. Use the async "
                "method (astart / anotify / aresume)."
            )
        try:
            outcome = call.future.result(timeout)
        except FutureTimeout:
            if self.withdraw(thread_id, call):
                raise _busy(thread_id, timeout) from None
            outcome = call.future.result()
        assert outcome is _BATON

    async def wait_turn_async(
        self, thread_id: str, call: Call, timeout: float | None
    ) -> None:
        """Await until this caller holds the thread's baton."""
        assert call.future is not None
        waiter = asyncio.wrap_future(call.future)
        try:
            if timeout is None:
                outcome = await asyncio.shield(waiter)
            else:
                outcome = await asyncio.wait_for(asyncio.shield(waiter), timeout)
        except asyncio.TimeoutError:
            if self.withdraw(thread_id, call):
                raise _busy(thread_id, timeout) from None
            outcome = call.future.result()
        except asyncio.CancelledError:
            # The caller itself was cancelled while queued: withdraw, or, if
            # the baton already arrived, pass it on.
            if not self.withdraw(thread_id, call):
                if call.future.done() and call.future.exception() is None:
                    self.release(thread_id)
            raise
        assert outcome is _BATON

    def cancel(self, thread_id: str) -> tuple[list[Call], bool]:
        """Drop the queued calls and cancel the in-flight async run.

        See :meth:`GoapGraph.cancel`.  Returns the dropped calls (so the
        graph can let go of what they hold) and whether an in-flight run
        was asked to stop.
        """
        with self._lock:
            box = self._boxes.get(thread_id)
            if box is None:
                return [], False
            dropped = list(box.queue)
            box.queue.clear()
            for call in dropped:
                if call.future is not None and not call.future.done():
                    call.future.set_exception(ThreadCancelled(thread_id))
            task, loop = box.task, box.loop
            running = task is not None and not task.done()
            if running:
                box.cancel_requested = True
            if not box.running:  # only calls queued to an idle thread
                del self._boxes[thread_id]
        if running:
            assert task is not None and loop is not None
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:  # the loop closed: nothing left to stop
                running = False
        return dropped, running

    def claim_deferred(self, thread_id: str) -> bool:
        """Hold the baton of ``thread_id`` when it is idle with work queued."""
        with self._lock:
            box = self._boxes.get(thread_id)
            if box is None or box.running or not box.queue:
                return False  # a running holder runs what was queued
            box.running = True
            return True

    def hold_on(self, thread_id: str, loop: asyncio.AbstractEventLoop) -> None:
        """Record that this mailbox's holder runs on ``loop``."""
        with self._lock:
            self._boxes[thread_id].loop = loop

    def track_run(
        self,
        thread_id: str,
        task: asyncio.Future[Any],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        """Make ``task`` the in-flight run :meth:`cancel` can stop."""
        with self._lock:
            box = self._boxes[thread_id]
            box.task, box.loop, box.cancel_requested = task, loop, False

    def untrack_run(self, thread_id: str) -> bool:
        """Forget the in-flight run; ``True`` if :meth:`cancel` asked to stop it."""
        with self._lock:
            box = self._boxes.get(thread_id)
            if box is None:
                return False
            requested = box.cancel_requested
            box.task, box.cancel_requested = None, False
            return requested
