"""The thread runtime behind :class:`~langgoap.graph.builder.GoapGraph` (#234).

``GoapGraph.start`` / ``notify`` / ``notify_all`` / ``resume`` / ``waiting``
/ ``cancel`` and their async forms delegate here.  The runtime is split by
responsibility:

* :class:`GoapThreads` decides what a call does to a thread: whether a
  ``start`` may run (#133), whether a ``notify`` wakes a wait (#116, #122),
  which threads a broadcast reaches (#166).  That logic is written once, as
  sans-IO step generators (:mod:`langgoap._sansio`), so the sync and async
  methods cannot drift apart; two small answerers do the I/O.
* :class:`ThreadDispatcher` runs calls through the per-thread mailboxes
  (#145, :mod:`langgoap.graph._mailbox`) and calls ``on_stop``.
* :class:`ThreadPins` holds the goal pins each thread needs (#131).
* :class:`KnownThreads` caches what paused threads wait for (#133).
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import weakref
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command

from langgoap._sansio import Steps, drive_async, drive_sync
from langgoap.actions import ActionSpec, wait_wakes_on
from langgoap.goals import GoalSpec, MultiGoal
from langgoap.graph._mailbox import DRAINING, Call, ThreadCancelled, ThreadMailboxes
from langgoap.graph.nodes._execution import PRESENSED, WAIT_INTERRUPT, Observation
from langgoap.graph.nodes._helpers import ok
from langgoap.graph.state import (
    _HISTORY_RESET_SENTINEL,
    GoapResult,
    defer_release_goal_tokens,
    interrupt_payload,
    pinning_goals,
    release_goal_tokens,
)
from langgoap.predicates import strict_equal

if TYPE_CHECKING:
    from langgoap.graph.builder import GoapGraph

__all__ = ["GoapThreads", "KnownThreads", "ThreadDispatcher", "ThreadIO", "ThreadPins"]

logger = logging.getLogger(__name__)

#: Paused threads :class:`KnownThreads` keeps by default.  Evicted threads
#: remain paused in the checkpointer and are still served transparently by
#: ``waiting()`` / ``notify()`` / ``resume()``.
_DEFAULT_MAX_KNOWN_THREADS = 1024

#: The method names a ``start`` names in its errors: (resume, notify, start).
_SYNC_VERBS = ("resume", "notify", "start")
_ASYNC_VERBS = ("aresume", "anotify", "astart")

Pending = dict[str, Any]
"""An interrupt payload: what a paused thread waits for."""


# --------------------------------------------------------------------------- helpers


def root_thread_id(config: Mapping[str, Any]) -> str | None:
    """The thread id of a root-graph checkpoint; ``None`` for a subgraph's."""
    configurable = config.get("configurable", {})
    if configurable.get("checkpoint_ns"):
        return None
    thread_id = configurable.get("thread_id")
    return str(thread_id) if thread_id is not None else None


def _thread_config(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id}}


def _broadcast_keys(keys: Iterable[str] | None) -> frozenset[str] | None:
    if isinstance(keys, str):
        raise TypeError(
            f"notify_all keys must be an iterable of state keys, not a string; "
            f"did you mean keys=({keys!r},)?"
        )
    return None if keys is None else frozenset(keys)


def _pending_interrupt(snapshot: Any) -> Pending | None:
    if not snapshot.next:
        return None
    for task in snapshot.tasks:
        for pending in getattr(task, "interrupts", ()):
            return interrupt_payload(pending)
    return None


def _input_for(kind: str, payload: Any, pending: Pending | None) -> Any:
    """The graph input for a queued call, or ``None`` when it has nothing to do.

    A ``"start"`` carries its input.  A ``"notify"`` resumes only a thread
    paused in a wait and a ``"resume"`` only one paused on a question, so
    an event never answers a question and an answer never ends a wait.
    """
    if kind == "start":
        return payload
    if pending is None:
        return None
    is_wait = pending.get("type") == WAIT_INTERRUPT
    if (kind == "notify") != is_wait:
        return None
    if is_wait:
        # Waits ignore the event (they ask the sensors), so it is not
        # sent: LangGraph treats ``Command(resume=None)`` as "no resume
        # value", and a dict whose keys all look like interrupt ids
        # (vacuously, ``{}``) as a map of them, resuming nothing.
        return Command(resume=True)
    return Command(resume=payload)


def _looked(
    base: dict[str, Any],
    world_state: dict[str, Any],
    sensed: dict[str, Any],
    fresh: Any,
) -> Any:
    """``None`` when nothing moved, else the resume value that carries the outcome.

    Only what ``on_resume`` changed travels, so a value the wait's ``execute``
    returned on the replay is kept underneath it.
    """
    updates = {
        k: v
        for k, v in world_state.items()
        if k not in base or not strict_equal(base[k], v)
    }
    removed = [k for k in base if k not in world_state]
    if fresh is None and not updates and not removed:
        return None
    return Command(
        resume={PRESENSED: {"updates": updates, "removed": removed, "sensed": sensed}}
    )


def _checkpoint_id_sync(compiled: CompiledStateGraph, thread_id: str) -> str | None:
    """Latest checkpoint id for *thread_id*, or ``None`` if no checkpoint exists."""
    cp = compiled.checkpointer
    if cp is not None and hasattr(cp, "get_tuple"):
        tup = cp.get_tuple(_thread_config(thread_id))
        return None if tup is None else tup.checkpoint.get("id")
    snap = compiled.get_state(_thread_config(thread_id))
    return snap.config.get("configurable", {}).get("checkpoint_id")


async def _checkpoint_id_async(
    compiled: CompiledStateGraph, thread_id: str
) -> str | None:
    """Async :func:`_checkpoint_id_sync`."""
    cp = compiled.checkpointer
    if cp is not None and hasattr(cp, "aget_tuple"):
        tup = await cp.aget_tuple(_thread_config(thread_id))
        return None if tup is None else tup.checkpoint.get("id")
    snap = await compiled.aget_state(_thread_config(thread_id))
    return snap.config.get("configurable", {}).get("checkpoint_id")


def _with_known(checkpointed: list[str | None], known: list[str]) -> list[str]:
    """Every thread with a checkpoint, then any only this process knows of."""
    seen = dict.fromkeys(checkpointed)
    seen.update(dict.fromkeys(known))
    return [t for t in seen if t is not None]


def _saver(compiled: CompiledStateGraph) -> BaseCheckpointSaver:
    """The checkpointer the thread API's graph was built with (always a saver)."""
    saver = compiled.checkpointer
    if not isinstance(saver, BaseCheckpointSaver):
        raise TypeError(f"the thread API needs a checkpointer, got {saver!r}")
    return saver


# --------------------------------------------------------------------------- requests
# What the step generators ask of the outside world; the answerers do it.


@dataclass(slots=True)
class _CheckpointId:
    thread_id: str


@dataclass(slots=True)
class _Snapshot:
    thread_id: str


@dataclass(eq=False, slots=True)
class _Run:
    thread_id: str
    graph_input: Any
    pins: list[str]


@dataclass(eq=False, slots=True)
class _Sense:
    action: ActionSpec
    world_state: dict[str, Any]


@dataclass(slots=True)
class _ThreadIds:
    pass


@dataclass(slots=True)
class _Notify:
    thread_id: str
    event: Any


# --------------------------------------------------------------------------- pins


def _release_all_pins(pinned_by_thread: dict[str, list[str]]) -> None:
    """Release every goal pin a collected graph's threads held."""
    # A finalizer may run inside the goal codec's lock on this very thread
    # (collection happens at any allocation), so queue instead of taking it.
    defer_release_goal_tokens(
        [t for tokens in list(pinned_by_thread.values()) for t in tokens]
    )
    pinned_by_thread.clear()


class ThreadPins:
    """The goal pins each thread holds (#131).

    A goal with callables is cached by token and must not be evicted while
    a thread still needs it: a thread pins it from ``start()`` until it
    stops without an interrupt or is restarted fresh.  Pins still held when
    this object is collected (its graph went away) are released.
    """

    def __init__(self) -> None:
        self._by_thread: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        weakref.finalize(self, _release_all_pins, self._by_thread)

    def of(self, thread_id: str) -> list[str]:
        """The thread's pins, to extend while its run registers goals."""
        with self._lock:
            return self._by_thread.setdefault(thread_id, [])

    def release(self, thread_id: str) -> None:
        """Release the thread's pins."""
        with self._lock:
            tokens = self._by_thread.pop(thread_id, [])
        release_goal_tokens(tokens)

    def adopt(self, thread_id: str, fresh: bool, tokens: list[str]) -> None:
        """Give the thread a run's pins; a fresh run drops the old ones."""
        if fresh:
            self.release(thread_id)
        self.of(thread_id).extend(tokens)

    def after_run(self, thread_id: str, state: GoapResult) -> None:
        """Release the pins of a thread whose run stopped, not paused."""
        if state.interrupt is None:  # stopped, not paused: its goal is done
            self.release(thread_id)

    def settle_invoke(
        self, thread_id: str, state: GoapResult, tokens: list[str]
    ) -> None:
        """Hand a checkpointed ``invoke()`` run's pins to its thread (#235).

        The run replaced the thread's goal, so the pins the thread held go.
        A run paused on an interrupt keeps its own (``tokens`` is emptied)
        until ``resume()`` or ``notify()`` lets it stop.
        """
        if state.interrupt is None:
            self.release(thread_id)
            return
        self.adopt(thread_id, True, list(tokens))
        tokens.clear()

    def take(self, call: Call) -> list[str]:
        """The goal pins a ``start`` call took, handed over at most once."""
        if call.kind != "start":
            return []
        tokens: list[str] = call.payload[2]
        with self._lock:
            taken = list(tokens)
            tokens.clear()
        return taken

    def discard(self, call: Call) -> None:
        """Release the pins of a ``start`` that did not adopt them; idempotent."""
        taken = self.take(call)
        if taken:
            release_goal_tokens(taken)


# --------------------------------------------------------------------------- cache


class KnownThreads:
    """Bounded LRU of paused threads: ``thread_id -> (checkpoint_id, pending, state)``.

    An entry is served only while the checkpointer's latest checkpoint id
    still matches, so sibling graphs sharing a checkpointer never serve
    stale interrupts (#133).
    """

    def __init__(self, max_threads: int = _DEFAULT_MAX_KNOWN_THREADS) -> None:
        self.max_threads = max_threads
        self._entries: OrderedDict[str, tuple[str | None, Pending | None, GoapResult]]
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        """How many paused threads are kept."""
        with self._lock:
            return len(self._entries)

    def __contains__(self, thread_id: object) -> bool:
        """Whether the thread is kept."""
        with self._lock:
            return thread_id in self._entries

    def get(
        self, thread_id: str
    ) -> tuple[str | None, Pending | None, GoapResult] | None:
        """The thread's entry, marked recently used; ``None`` if not kept."""
        with self._lock:
            entry = self._entries.get(thread_id)
            if entry is not None:
                self._entries.move_to_end(thread_id)
            return entry

    def forget(self, thread_id: str) -> None:
        """Drop the thread's entry."""
        with self._lock:
            self._entries.pop(thread_id, None)

    def ids(self) -> list[str]:
        """The kept thread ids, least recently used first."""
        with self._lock:
            return list(self._entries)

    def remember(
        self, thread_id: str, state: GoapResult, checkpoint_id: str | None
    ) -> None:
        """Keep what the thread is paused on and its state; forget a finished thread."""
        pending = state.interrupt
        with self._lock:
            if pending is None:
                self._entries.pop(thread_id, None)
                return
            self._entries[thread_id] = (checkpoint_id, pending, state)
            self._entries.move_to_end(thread_id)
            while len(self._entries) > self.max_threads:
                self._entries.popitem(last=False)


# --------------------------------------------------------------------------- dispatch


class ThreadDispatcher:
    """Runs thread-API calls through the per-thread mailboxes (#145).

    Each method takes the :class:`GoapThreads` whose step it runs, so the
    dispatcher holds no reference back to it.
    """

    def __init__(
        self, pins: ThreadPins, on_stop: Callable[[str, GoapResult], Any] | None
    ) -> None:
        self.mailboxes = ThreadMailboxes(id(self))
        self._pins = pins
        self._on_stop = on_stop

    def cancel(self, thread_id: str) -> int:
        """See :meth:`GoapGraph.cancel <langgoap.graph.builder.GoapGraph.cancel>`."""
        dropped, running = self.mailboxes.cancel(thread_id)
        for call in dropped:
            self._pins.discard(call)
        return len(dropped) + int(running)

    def post(
        self,
        threads: GoapThreads,
        thread_id: str,
        kind: str,
        payload: Any,
        timeout: float | None = None,
    ) -> GoapResult | None:
        """Run a call on its thread, waiting for the thread's turn if it is busy.

        Different threads run concurrently, from any OS thread.  A call made
        during a run of this graph (from an action or ``on_stop``) is queued
        and ``None`` returned; the run delivers it afterwards.  If a run
        raises, the error reaches its caller and the next waiting caller on
        the thread gets its turn.  A ``start`` that never runs (withdrawn,
        cancelled, failed) releases its goal pins.
        """
        call, must_wait, context = self.mailboxes.admit(thread_id, kind, payload)
        if call is None:
            return None
        try:
            if must_wait:
                self.mailboxes.wait_turn_sync(thread_id, call, timeout)
            deferred: list[str] = []
            token = DRAINING.set({**(context or {}), id(self): deferred})
            try:
                result = self._drain_sync(threads, thread_id, call)
                for other in self._deferred(deferred):
                    self._drain_sync(threads, other, None)
            finally:
                DRAINING.reset(token)
        finally:
            self._pins.discard(call)
        return result

    async def apost(
        self,
        threads: GoapThreads,
        thread_id: str,
        kind: str,
        payload: Any,
        timeout: float | None = None,
    ) -> GoapResult | None:
        """Async :meth:`post`; ``timeout`` covers the wait and the run, which it cancels."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        call, must_wait, context = self.mailboxes.admit(thread_id, kind, payload)
        if call is None:
            return None
        try:
            if must_wait:
                await self.mailboxes.wait_turn_async(thread_id, call, timeout)
            self.mailboxes.hold_on(thread_id, loop)
            deferred: list[str] = []
            token = DRAINING.set({**(context or {}), id(self): deferred})
            try:
                result = await self._drain_async(threads, thread_id, call, deadline)
                for other in self._deferred(deferred):
                    self.mailboxes.hold_on(other, loop)
                    await self._drain_async(threads, other, None, None)
            finally:
                DRAINING.reset(token)
        finally:
            self._pins.discard(call)
        return result

    def _deferred(self, deferred: list[str]) -> Iterator[str]:
        """Threads queued to during this run whose idle mailbox this caller holds.

        ``deferred`` may grow while it is walked: a drained call can queue
        to yet another thread.
        """
        index = 0
        while index < len(deferred):
            thread_id = deferred[index]
            index += 1
            if self.mailboxes.claim_deferred(thread_id):
                yield thread_id

    def _drain_sync(
        self, threads: GoapThreads, thread_id: str, first: Call | None
    ) -> GoapResult | None:
        """Run ``first`` (this caller's own call), then the calls queued during runs."""
        result: GoapResult | None = None
        call = first
        try:
            while (
                call is not None
                or (call := self.mailboxes.next_call(thread_id)) is not None
            ):
                state = self._run_call_sync(threads, thread_id, call, call is first)
                if call is first:
                    result = state
                call = None
        except BaseException:
            self.mailboxes.release(thread_id)
            raise
        return result

    async def _drain_async(
        self,
        threads: GoapThreads,
        thread_id: str,
        first: Call | None,
        deadline: float | None,
    ) -> GoapResult | None:
        """Async :meth:`_drain_sync`; only this caller's own call has a deadline."""
        result: GoapResult | None = None
        call = first
        try:
            while (
                call is not None
                or (call := self.mailboxes.next_call(thread_id)) is not None
            ):
                own = call is first
                try:
                    state = await self._run_call_async(
                        threads, thread_id, call, own, deadline if own else None
                    )
                except ThreadCancelled:
                    if own:
                        raise
                    state = None  # cancel() also dropped what was queued
                if own:
                    result = state
                call = None
        except BaseException:
            self.mailboxes.release(thread_id)
            raise
        return result

    def _run_call_sync(
        self, threads: GoapThreads, thread_id: str, call: Call, own: bool
    ) -> GoapResult | None:
        """Run one call on a thread whose baton this caller holds."""
        state = threads.step_sync(thread_id, call, own)
        if state is not None and self._on_stop is not None:
            self._on_stop(thread_id, state)
        return state

    async def _run_call_async(
        self,
        threads: GoapThreads,
        thread_id: str,
        call: Call,
        own: bool,
        deadline: float | None,
    ) -> GoapResult | None:
        """Async :meth:`_run_call_sync`.

        The whole step (reading the checkpoint, sensing, the run) is a task
        that :meth:`cancel` and the deadline can stop; ``on_stop`` is not.
        """
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(threads.step_async(thread_id, call, own))
        self.mailboxes.track_run(thread_id, task, loop)
        try:
            if deadline is None:
                state = await task
            else:
                state = await asyncio.wait_for(task, max(deadline - loop.time(), 0))
        except asyncio.TimeoutError:
            if not task.cancelled():
                raise  # the step itself raised it
            await self._after_stopped_run(threads, thread_id, call)
            raise TimeoutError(
                f"Thread {thread_id!r} did not stop within the timeout; its "
                "run was cancelled."
            ) from None
        except asyncio.CancelledError:
            requested = self.mailboxes.untrack_run(thread_id)
            if requested and task.cancelled():
                await self._after_stopped_run(threads, thread_id, call)
                raise ThreadCancelled(thread_id) from None
            raise
        finally:
            self.mailboxes.untrack_run(thread_id)
        if state is not None and self._on_stop is not None:
            stopped = self._on_stop(thread_id, state)
            if inspect.isawaitable(stopped):
                await stopped
        return state

    async def _after_stopped_run(
        self, threads: GoapThreads, thread_id: str, call: Call
    ) -> None:
        """Let go of the goal pins of a run :meth:`cancel` or a timeout stopped.

        A start stopped before it adopted its pins releases them.  A thread
        the stop left without an interrupt to answer can only begin again
        with ``fresh=True``, so, as after any run that stopped without one,
        its pins are released (#131); one still paused keeps them.
        """
        self._pins.discard(call)
        if await threads.awaiting(thread_id) is None:
            self._pins.release(thread_id)


# --------------------------------------------------------------------------- I/O


class ThreadIO:
    """Answers the thread runtime's requests: the checkpointer, the graph, sensors.

    Owns the graph compiled with the graph's checkpointer (an in-memory saver
    when it has none).  ``answer_sync`` / ``answer_async`` are the two
    drivers' callbacks.

    Args:
        graph: The graph whose threads these are; its collection releases
            the threads' goal pins (:class:`ThreadPins`).
        checkpointer: The graph's checkpointer, or ``None``.
        observation: How the graph senses, to look before waking a wait.
    """

    def __init__(
        self,
        graph: GoapGraph,
        checkpointer: Checkpointer | None,
        observation: Observation,
    ) -> None:
        self.graph = graph
        self._checkpointer = checkpointer
        self.observation = observation
        self._compiled: CompiledStateGraph | None = None
        self._lock = threading.Lock()

    @property
    def compiled(self) -> CompiledStateGraph:
        """The graph compiled once with the graph's checkpointer."""
        if self._compiled is None:
            with self._lock:  # two OS threads starting at once compile once
                if self._compiled is None:
                    saver = self._checkpointer
                    self._compiled = self.graph.compile(
                        checkpointer=saver if saver is not None else InMemorySaver()
                    )
        return self._compiled

    def answer_sync(self, request: Any) -> Any:
        """Answer one request on the sync path."""
        compiled = self.compiled
        if isinstance(request, _CheckpointId):
            return _checkpoint_id_sync(compiled, request.thread_id)
        if isinstance(request, _Snapshot):
            return compiled.get_state(_thread_config(request.thread_id))
        if isinstance(request, _Run):
            with pinning_goals(request.pins):
                return self.graph.rehydrate(
                    compiled.invoke(
                        request.graph_input, _thread_config(request.thread_id)
                    )
                )
        if isinstance(request, _Sense):
            return self.observation.look_sync(request.action, request.world_state)
        if isinstance(request, _ThreadIds):
            return [root_thread_id(t.config) for t in _saver(compiled).list(None)]
        raise TypeError(f"unknown thread request: {request!r}")

    async def answer_async(self, request: Any) -> Any:
        """Answer one request on the async path."""
        compiled = self.compiled
        if isinstance(request, _CheckpointId):
            return await _checkpoint_id_async(compiled, request.thread_id)
        if isinstance(request, _Snapshot):
            return await compiled.aget_state(_thread_config(request.thread_id))
        if isinstance(request, _Run):
            with pinning_goals(request.pins):
                return self.graph.rehydrate(
                    await compiled.ainvoke(
                        request.graph_input, _thread_config(request.thread_id)
                    )
                )
        if isinstance(request, _Sense):
            return await self.observation.look_async(
                request.action, request.world_state
            )
        if isinstance(request, _ThreadIds):
            return [
                root_thread_id(t.config) async for t in _saver(compiled).alist(None)
            ]
        raise TypeError(f"unknown thread request: {request!r}")


# --------------------------------------------------------------------------- threads


class GoapThreads:
    """The thread runtime of one :class:`~langgoap.graph.builder.GoapGraph`.

    It owns the I/O (:class:`ThreadIO`, with the graph compiled for the
    thread API), the mailboxes (:class:`ThreadDispatcher`), the goal pins
    (:class:`ThreadPins`) and the cache of paused threads
    (:class:`KnownThreads`).  ``GoapGraph``'s thread methods delegate here;
    see them for what each call does.

    Args:
        graph: The graph whose threads these are.
        checkpointer: The graph's checkpointer, or ``None``.
        on_stop: Called with ``(thread_id, state)`` whenever a run stops.
        observation: How the graph senses, to look before waking a wait.
    """

    def __init__(
        self,
        graph: GoapGraph,
        *,
        checkpointer: Checkpointer | None,
        on_stop: Callable[[str, GoapResult], Any] | None,
        observation: Observation,
    ) -> None:
        self.io = ThreadIO(graph, checkpointer, observation)
        self._by_name: dict[str, ActionSpec] = {a.name: a for a in graph.actions}
        self.pins = ThreadPins()
        self.known = KnownThreads()
        self.dispatcher = ThreadDispatcher(self.pins, on_stop)

    # -- public calls (documented on GoapGraph) -------------------------------

    def start(
        self,
        world_state: dict[str, Any] | None,
        *,
        thread_id: str,
        goal: GoalSpec | MultiGoal | Mapping[str, Any] | None,
        fresh: bool,
        timeout: float | None,
    ) -> GoapResult | None:
        """See :meth:`GoapGraph.start <langgoap.graph.builder.GoapGraph.start>`."""
        steps = self._start(world_state, thread_id, goal, fresh, _SYNC_VERBS)
        payload = drive_sync(steps, self._answer_sync)
        return self.dispatcher.post(self, thread_id, "start", payload, timeout)

    async def astart(
        self,
        world_state: dict[str, Any] | None,
        *,
        thread_id: str,
        goal: GoalSpec | MultiGoal | Mapping[str, Any] | None,
        fresh: bool,
        timeout: float | None,
    ) -> GoapResult | None:
        """Async :meth:`start`."""
        steps = self._start(world_state, thread_id, goal, fresh, _ASYNC_VERBS)
        payload = await drive_async(steps, self._answer_async)
        return await self.dispatcher.apost(self, thread_id, "start", payload, timeout)

    def notify(
        self, thread_id: str, event: Any, timeout: float | None = None
    ) -> GoapResult | None:
        """See :meth:`GoapGraph.notify <langgoap.graph.builder.GoapGraph.notify>`."""
        return self.dispatcher.post(self, thread_id, "notify", event, timeout)

    async def anotify(
        self, thread_id: str, event: Any, timeout: float | None = None
    ) -> GoapResult | None:
        """Async :meth:`notify`."""
        return await self.dispatcher.apost(self, thread_id, "notify", event, timeout)

    def resume(
        self, thread_id: str, value: Any, timeout: float | None = None
    ) -> GoapResult | None:
        """See :meth:`GoapGraph.resume <langgoap.graph.builder.GoapGraph.resume>`."""
        return self.dispatcher.post(self, thread_id, "resume", value, timeout)

    async def aresume(
        self, thread_id: str, value: Any, timeout: float | None = None
    ) -> GoapResult | None:
        """Async :meth:`resume`."""
        return await self.dispatcher.apost(self, thread_id, "resume", value, timeout)

    def cancel(self, thread_id: str) -> int:
        """See :meth:`GoapGraph.cancel <langgoap.graph.builder.GoapGraph.cancel>`."""
        return self.dispatcher.cancel(thread_id)

    def waiting(self, thread_id: str) -> Pending | None:
        """See :meth:`GoapGraph.waiting <langgoap.graph.builder.GoapGraph.waiting>`."""
        return drive_sync(self._waiting(thread_id), self._answer_sync)

    async def awaiting(self, thread_id: str) -> Pending | None:
        """Async :meth:`waiting`."""
        return await drive_async(self._waiting(thread_id), self._answer_async)

    def notify_all(
        self, event: Any, keys: Iterable[str] | None
    ) -> dict[str, GoapResult | None]:
        """See :meth:`GoapGraph.notify_all <langgoap.graph.builder.GoapGraph.notify_all>`."""
        return drive_sync(self._notify_all(event, keys), self._answer_sync)

    async def anotify_all(
        self, event: Any, keys: Iterable[str] | None
    ) -> dict[str, GoapResult | None]:
        """Async :meth:`notify_all`."""
        return await drive_async(self._notify_all(event, keys), self._answer_async)

    def step_sync(self, thread_id: str, call: Call, own: bool) -> GoapResult | None:
        """Run one call; ``None`` when it had nothing to do."""
        steps = self._step(thread_id, call, own, _SYNC_VERBS)
        return drive_sync(steps, self._answer_sync)

    async def step_async(
        self, thread_id: str, call: Call, own: bool
    ) -> GoapResult | None:
        """Async :meth:`step_sync`."""
        steps = self._step(thread_id, call, own, _ASYNC_VERBS)
        return await drive_async(steps, self._answer_async)

    # -- step functions: the logic, once for both paths ---------------------

    def _start(
        self,
        world_state: dict[str, Any] | None,
        thread_id: str,
        goal: GoalSpec | MultiGoal | Mapping[str, Any] | None,
        fresh: bool,
        verbs: tuple[str, str, str],
    ) -> Steps[tuple[dict[str, Any], bool, list[str]]]:
        """The payload of a ``start`` call: ``(graph input, fresh, goal pins)``."""
        resolved_goal = self.io.graph._resolve_goal(goal)
        if not fresh and ok((yield _CheckpointId(thread_id))) is not None:
            raise ValueError(
                f"Thread {thread_id!r} already exists; use {verbs[0]}() or "
                f"{verbs[1]}() to continue it, or pass fresh=True to start a "
                f"clean run."
            )
        tokens: list[str] = []
        with pinning_goals(tokens):
            graph_input = self.io.graph.initial_state(resolved_goal, world_state)
        if fresh:  # reset every channel on an existing thread (#133)
            graph_input.update(
                plan=None,
                status="",
                wall_clock_started_at=None,
                execution_history=[_HISTORY_RESET_SENTINEL],
            )
        return graph_input, fresh, tokens

    def _waiting(self, thread_id: str) -> Steps[Pending | None]:
        """What the thread is paused on, checked against the latest checkpoint."""
        known = self.known.get(thread_id)
        if known is not None:
            cached_cp_id, pending, _ = known
            current_cp_id = ok((yield _CheckpointId(thread_id)))
            if cached_cp_id is not None and current_cp_id == cached_cp_id:
                return pending
            self.known.forget(thread_id)
        return _pending_interrupt(ok((yield _Snapshot(thread_id))))

    def _notify_all(
        self, event: Any, keys: Iterable[str] | None
    ) -> Steps[dict[str, GoapResult | None]]:
        """Notify each waiting thread *event* / *keys* could wake (#166)."""
        watched = _broadcast_keys(keys)
        notified: dict[str, GoapResult | None] = {}
        checkpointed = ok((yield _ThreadIds()))
        for thread_id in _with_known(checkpointed, self.known.ids()):
            pending = yield from self._waiting(thread_id)
            if self._may_wake(pending, event, watched):
                notified[thread_id] = ok((yield _Notify(thread_id, event)))
        return notified

    def _step(
        self, thread_id: str, call: Call, own: bool, verbs: tuple[str, str, str]
    ) -> Steps[GoapResult | None]:
        """Run one call; ``None`` when it had nothing to do."""
        kind, payload = call.kind, call.payload
        pending: Pending | None = None
        if kind == "start":
            exists = ok((yield _CheckpointId(thread_id))) is not None
            payload = self._start_input(thread_id, call, own, exists, verbs)
            if payload is None:
                return None
        else:
            pending = yield from self._waiting(thread_id)
        looked, value, cached_state = (
            (yield from self._look(thread_id, pending, payload))
            if kind == "notify"
            else (False, None, None)
        )
        if looked and value is None and cached_state is not None:
            return cached_state  # nothing changed: the thread stays as it is
        graph_input = value if looked else _input_for(kind, payload, pending)
        if graph_input is None:
            return None
        state: GoapResult = ok(
            (yield _Run(thread_id, graph_input, self.pins.of(thread_id)))
        )
        self.pins.after_run(thread_id, state)
        cp_id = (
            ok((yield _CheckpointId(thread_id)))
            if state.interrupt is not None
            else None
        )
        self.known.remember(thread_id, state, cp_id)
        return state

    def _start_input(
        self,
        thread_id: str,
        call: Call,
        own: bool,
        exists: bool,
        verbs: tuple[str, str, str],
    ) -> Any:
        """The graph input of a ``start``, or ``None`` when it must be skipped.

        A start that runs hands its goal pins to the thread.
        """
        start_input, fresh, _ = call.payload
        if not fresh and exists:
            msg = (
                f"Thread {thread_id!r} already exists; use {verbs[0]}() or "
                f"{verbs[1]}() to continue it, or pass fresh=True to start a "
                f"clean run."
            )
            self.pins.discard(call)
            if own:
                raise ValueError(msg)
            logger.warning("Skipping queued %s(): %s", verbs[2], msg)
            return None
        if fresh:
            self.known.forget(thread_id)
        self.pins.adopt(thread_id, fresh, self.pins.take(call))
        return start_input

    def _look(
        self, thread_id: str, pending: Pending | None, event: Any
    ) -> Steps[tuple[bool, Any, GoapResult | None]]:
        """Look before waking: ``(looked, value, cached_state)``.

        ``looked`` is False when the thread is not a known wait (the caller falls
        back to a plain resume).  Otherwise ``value`` is ``None`` when nothing
        changed, so the graph need not run, or the resume value to run it with.
        An event the wait does not listen to changes nothing without a look (#122).
        """
        known = self.known.get(thread_id)
        action = self._wait_action(pending)
        if known is None or action is None:
            return False, None, None
        state = known[2]
        if not wait_wakes_on(action, event):
            return True, None, state
        base = state["world_state"]
        world_state = dict(base)
        sensed = ok((yield _Sense(action, world_state)))
        fresh = self.io.observation.changed(action, world_state, sensed)
        return True, _looked(base, world_state, sensed, fresh), state

    def _wait_action(self, pending: Pending | None) -> ActionSpec | None:
        """The wait action *pending* names, if this graph defines it."""
        if pending is None or pending.get("type") != WAIT_INTERRUPT:
            return None
        action = self._by_name.get(str(pending.get("action")))
        return action if action is not None and action.is_wait else None

    def _may_wake(
        self, pending: Pending | None, event: Any, keys: frozenset[str] | None
    ) -> bool:
        """Whether a thread paused on *pending* is in a wait *event* / *keys* can end."""
        action = self._wait_action(pending)
        if action is None:
            return False
        if keys is not None and keys.isdisjoint(self.io.observation.keys(action)):
            return False
        return wait_wakes_on(action, event)

    def _answer_sync(self, request: Any) -> Any:
        """Answer one request: a notify is posted, the rest is I/O."""
        if isinstance(request, _Notify):
            return self.notify(request.thread_id, request.event)
        return self.io.answer_sync(request)

    async def _answer_async(self, request: Any) -> Any:
        """Async :meth:`_answer_sync`."""
        if isinstance(request, _Notify):
            return await self.anotify(request.thread_id, request.event)
        return await self.io.answer_async(request)
