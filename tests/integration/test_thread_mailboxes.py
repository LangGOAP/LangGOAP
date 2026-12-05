"""Per-thread mailboxes for the thread API (#145).

The thread API used to serialise every thread of a ``GoapGraph`` through one
mailbox: a concurrent ``astart`` on an unrelated thread returned ``None``.
Now each ``thread_id`` has its own mailbox:

* different threads run concurrently;
* calls on the same thread stay ordered, and a caller that has to queue
  behind a run waits for, and gets, the result of its own call;
* calls made *during* a run of the graph (from an action or ``on_stop``)
  still queue and are delivered after it, in order;
* ``cancel(thread_id)`` drops queued calls and stops an in-flight async run;
  ``timeout=`` bounds a call.
"""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from langgoap import ActionSpec, GoapGraph
from langgoap.graph.builder import ThreadCancelled


def test_the_145_reproduction_runs_every_thread() -> None:
    async def slow(ws: dict[str, Any]) -> None:
        await asyncio.sleep(0.05)

    g = GoapGraph(
        [ActionSpec("work", {"done": False}, {"done": True}, aexecute=slow)],
        goal={"done": True},
    )

    async def main() -> list[Any]:
        return await asyncio.gather(
            *(g.astart({"done": False}, thread_id=f"t{i}") for i in range(3))
        )

    results = asyncio.run(main())
    assert [r.status for r in results] == ["goal_achieved"] * 3


def test_independent_async_threads_overlap() -> None:
    """Each run waits until all three are inside their action: serialised runs
    would never get there."""

    async def main() -> list[Any]:
        arrived = 0
        everyone = asyncio.Event()

        async def meet(ws: dict[str, Any]) -> None:
            nonlocal arrived
            arrived += 1
            if arrived == 3:
                everyone.set()
            await asyncio.wait_for(everyone.wait(), timeout=5)

        g = GoapGraph(
            [ActionSpec("meet", {"done": False}, {"done": True}, aexecute=meet)],
            goal={"done": True},
        )
        return await asyncio.gather(
            *(g.astart({"done": False}, thread_id=f"t{i}") for i in range(3))
        )

    results = asyncio.run(main())
    assert [r.status for r in results] == ["goal_achieved"] * 3


def test_independent_os_threads_overlap() -> None:
    barrier = threading.Barrier(3, timeout=5)

    def meet(ws: dict[str, Any]) -> None:
        barrier.wait()

    g = GoapGraph(
        [ActionSpec("meet", {"done": False}, {"done": True}, execute=meet)],
        goal={"done": True},
    )
    with ThreadPoolExecutor(3) as pool:
        results = list(
            pool.map(lambda i: g.start({"done": False}, thread_id=f"t{i}"), range(3))
        )
    assert [r.status for r in results] == ["goal_achieved"] * 3


def _approval_domain(gate: Any, *, use_async: bool) -> GoapGraph:
    """``work`` blocks on *gate*, then ``ship`` asks for approval."""

    def work(ws: dict[str, Any]) -> None:
        assert gate.wait(timeout=5)

    async def awork(ws: dict[str, Any]) -> None:
        await asyncio.wait_for(gate.wait(), timeout=5)

    return GoapGraph(
        [
            ActionSpec(
                "work",
                {"worked": False},
                {"worked": True},
                **({"aexecute": awork} if use_async else {"execute": work}),
            ),
            ActionSpec(
                "ship",
                {"worked": True},
                {"shipped": True},
                require_human_approval=True,
            ),
        ],
        goal={"shipped": True},
    )


def test_a_queued_async_call_awaits_its_own_result() -> None:
    async def main() -> tuple[Any, Any]:
        gate = asyncio.Event()
        g = _approval_domain(gate, use_async=True)
        first = asyncio.create_task(
            g.astart({"worked": False, "shipped": False}, thread_id="o")
        )
        await asyncio.sleep(0.02)  # the run is inside ``work``
        second = asyncio.create_task(g.aresume(True, thread_id="o"))
        await asyncio.sleep(0.02)
        assert not second.done()  # queued behind the run, not refused
        gate.set()
        return await first, await second

    paused, done = asyncio.run(main())
    assert paused.interrupt is not None
    assert paused.interrupt["type"] == "goap_action_approval"
    assert done is not None and done.status == "goal_achieved"


def test_a_queued_sync_call_blocks_for_its_own_result() -> None:
    gate = threading.Event()
    g = _approval_domain(gate, use_async=False)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(g.start, {"worked": False, "shipped": False}, thread_id="o")
        time.sleep(0.05)
        second = pool.submit(g.resume, True, thread_id="o")
        time.sleep(0.05)
        assert not second.done()
        gate.set()
        paused, done = first.result(timeout=5), second.result(timeout=5)

    assert paused.interrupt["type"] == "goap_action_approval"
    assert done is not None and done.status == "goal_achieved"


def test_a_sync_call_queued_behind_an_async_run_runs_in_its_own_thread() -> None:
    """Mixed drivers: the async runner hands the queued sync call its turn
    instead of running it on the event loop."""

    async def main() -> tuple[Any, Any]:
        gate = asyncio.Event()
        g = _approval_domain(gate, use_async=True)
        first = asyncio.create_task(
            g.astart({"worked": False, "shipped": False}, thread_id="o")
        )
        await asyncio.sleep(0.02)
        loop = asyncio.get_running_loop()
        second = loop.run_in_executor(None, lambda: g.resume(True, thread_id="o"))
        await asyncio.sleep(0.05)
        gate.set()
        return await first, await second

    paused, done = asyncio.run(main())
    assert paused.interrupt["type"] == "goap_action_approval"
    assert done is not None and done.status == "goal_achieved"


def test_cancel_stops_an_async_run_and_drops_queued_calls() -> None:
    async def main() -> None:
        gate = asyncio.Event()  # never set
        g = _approval_domain(gate, use_async=True)
        run = asyncio.create_task(
            g.astart({"worked": False, "shipped": False}, thread_id="o")
        )
        await asyncio.sleep(0.02)
        queued = asyncio.create_task(g.aresume(True, thread_id="o"))
        await asyncio.sleep(0.02)

        assert g.cancel("o") == 2  # the run and the queued resume
        with pytest.raises(ThreadCancelled):
            await run
        with pytest.raises(ThreadCancelled):
            await queued
        assert g.cancel("o") == 0  # nothing left

        # The thread keeps its last checkpoint and can be restarted.
        gate.set()
        again = await g.astart(
            {"worked": False, "shipped": False}, thread_id="o", fresh=True
        )
        assert again.interrupt["type"] == "goap_action_approval"

    asyncio.run(main())


def test_cancel_leaves_other_threads_running() -> None:
    async def main() -> Any:
        gate = asyncio.Event()
        g = _approval_domain(gate, use_async=True)
        doomed = asyncio.create_task(
            g.astart({"worked": False, "shipped": False}, thread_id="a")
        )
        other = asyncio.create_task(
            g.astart({"worked": False, "shipped": False}, thread_id="b")
        )
        await asyncio.sleep(0.02)
        g.cancel("a")
        # Let the cancellation land first: on Python < 3.12 ``wait_for`` drops a
        # cancellation that arrives as its future completes (bpo-42130).
        await asyncio.sleep(0.02)
        gate.set()
        with pytest.raises(ThreadCancelled):
            await doomed
        return await other

    assert asyncio.run(main()).interrupt["type"] == "goap_action_approval"


def test_an_async_timeout_cancels_the_run() -> None:
    async def main() -> None:
        gate = asyncio.Event()
        g = _approval_domain(gate, use_async=True)
        with pytest.raises(TimeoutError):
            await g.astart(
                {"worked": False, "shipped": False}, thread_id="o", timeout=0.05
            )
        # The mailbox is free again.
        gate.set()
        again = await g.astart(
            {"worked": False, "shipped": False}, thread_id="o", fresh=True
        )
        assert again.interrupt["type"] == "goap_action_approval"

    asyncio.run(main())


def test_a_sync_timeout_bounds_the_wait_in_the_queue() -> None:
    """A sync run cannot be interrupted; ``timeout`` bounds the time a sync
    call waits for its turn, and a call that timed out never runs."""
    gate = threading.Event()
    g = _approval_domain(gate, use_async=False)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(g.start, {"worked": False, "shipped": False}, thread_id="o")
        time.sleep(0.05)
        with pytest.raises(TimeoutError):
            g.resume(True, thread_id="o", timeout=0.05)
        gate.set()
        paused = first.result(timeout=5)

    assert paused.interrupt["type"] == "goap_action_approval"
    assert g.waiting("o")["type"] == "goap_action_approval"  # type: ignore[index]


def test_same_thread_calls_from_many_os_threads_never_overlap() -> None:
    active = 0
    peak = 0
    guard = threading.Lock()

    def work(ws: dict[str, Any]) -> None:
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        time.sleep(0.005)
        with guard:
            active -= 1

    g = GoapGraph(
        [ActionSpec("work", {}, {"done": True}, execute=work)],
        goal={"done": True},
    )
    with ThreadPoolExecutor(8) as pool:
        results = list(
            pool.map(lambda i: g.start(thread_id="same", fresh=True), range(16))
        )
    assert peak == 1
    assert all(r is not None and r.status == "goal_achieved" for r in results)


def test_mailboxes_of_idle_threads_are_released() -> None:
    g = GoapGraph([ActionSpec("finish", {}, {"done": True})], goal={"done": True})
    for i in range(50):
        g.start(thread_id=f"t{i}")
    assert len(g._mailboxes) == 0
