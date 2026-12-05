"""Integration tests for Thread API lifecycle and cache coherence (issue #133).

Covers both sync (``start``/``notify``/``resume``/``waiting``) and async
(``astart``/``anotify``/``aresume``/``awaiting``) paths:

- ``start()`` on an existing thread raises ``ValueError`` instead of silently
  inheriting prior history, plan, and ``replan_count``.
- ``start(..., fresh=True)`` resets plan, status, execution history,
  blacklists, failure counts, and ``replan_count`` for a clean run (both on
  completed and paused threads).
- ``waiting()`` / ``notify()`` / ``resume()`` stay coherent when another
  ``GoapGraph`` sharing the same checkpointer advances or finishes a thread.
- The ``_known`` cache evicts threads on terminal status and stays bounded
  (LRU) when many threads remain paused, while evicted threads remain
  queryable and resumable via the checkpointer.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph

DRIVERS = ["sync", "async"]


def _start(
    graph: GoapGraph,
    driver: str,
    world_state: dict[str, Any] | None = None,
    *,
    thread_id: str,
    goal: Any = None,
    fresh: bool = False,
) -> Any:
    if driver == "sync":
        return graph.start(world_state, thread_id=thread_id, goal=goal, fresh=fresh)
    return asyncio.run(
        graph.astart(world_state, thread_id=thread_id, goal=goal, fresh=fresh)
    )


def _resume(graph: GoapGraph, driver: str, value: Any, *, thread_id: str) -> Any:
    if driver == "sync":
        return graph.resume(value, thread_id=thread_id)
    return asyncio.run(graph.aresume(value, thread_id=thread_id))


def _notify(graph: GoapGraph, driver: str, thread_id: str, event: Any = None) -> Any:
    if driver == "sync":
        return graph.notify(thread_id, event)
    return asyncio.run(graph.anotify(thread_id, event))


def _waiting(graph: GoapGraph, driver: str, thread_id: str) -> dict[str, Any] | None:
    if driver == "sync":
        return graph.waiting(thread_id)
    return asyncio.run(graph.awaiting(thread_id))


class TestStartExistingThread:
    """start() refuses existing threads unless fresh=True (#133)."""

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_start_on_completed_thread_raises(self, driver: str) -> None:
        c = ActionSpec("c", {"done": False}, {"done": True})
        g = GoapGraph([c], goal={"done": True})
        first = _start(g, driver, {"done": False}, thread_id="x")
        assert first.status == "goal_achieved"

        with pytest.raises(ValueError, match=r"already exists.*fresh=True"):
            _start(g, driver, {"done": False}, thread_id="x")

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_start_on_paused_thread_raises_and_preserves_pause(
        self, driver: str
    ) -> None:
        ship = ActionSpec(
            "ship",
            {"shipped": False},
            {"shipped": True},
            require_human_approval=True,
        )
        g = GoapGraph([ship], goal={"shipped": True})
        _start(g, driver, {"shipped": False}, thread_id="p1")
        assert _waiting(g, driver, "p1") is not None

        with pytest.raises(ValueError, match=r"already exists"):
            _start(g, driver, {"shipped": False}, thread_id="p1")

        # The paused thread is untouched and can still be resumed cleanly.
        assert _waiting(g, driver, "p1")["action"] == "ship"  # type: ignore[index]
        done = _resume(g, driver, True, thread_id="p1")
        assert done.status == "goal_achieved"

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_start_fresh_on_completed_thread_resets_history_and_replan_count(
        self, driver: str
    ) -> None:
        """Reproduction from #133: fresh=True starts a clean run."""
        c = ActionSpec("c", {"done": False}, {"done": True})
        g = GoapGraph([c], goal={"done": True})
        r1 = _start(g, driver, {"done": False}, thread_id="x")
        assert r1.status == "goal_achieved"
        assert len(r1["execution_history"]) == 1
        assert r1["replan_count"] == 0

        r2 = _start(g, driver, {"done": False}, thread_id="x", fresh=True)
        assert r2.status == "goal_achieved"
        assert len(r2["execution_history"]) == 1
        assert r2["replan_count"] == 0
        assert r2["blacklisted_actions"] == []

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_start_fresh_on_paused_thread_discards_old_pause(self, driver: str) -> None:
        ship = ActionSpec(
            "ship",
            {"shipped": False},
            {"shipped": True},
            require_human_approval=True,
        )
        g = GoapGraph([ship], goal={"shipped": True})
        _start(g, driver, {"shipped": False}, thread_id="p1")
        assert _waiting(g, driver, "p1") is not None

        done = _start(g, driver, {"shipped": True}, thread_id="p1", fresh=True)
        assert done.status == "goal_achieved"
        assert done["replan_count"] == 0
        assert len(done["execution_history"]) == 0
        assert _waiting(g, driver, "p1") is None

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_start_fresh_clears_blacklist_from_prior_failed_run(
        self, driver: str
    ) -> None:
        should_fail = {"flag": True}

        def maybe_fail(ws: dict[str, Any]) -> dict[str, Any]:
            if should_fail["flag"]:
                raise RuntimeError("down")
            return {"done": True}

        act = ActionSpec("deploy", {"done": False}, {"done": True}, execute=maybe_fail)
        g = GoapGraph([act], goal={"done": True})
        failed = _start(g, driver, {"done": False}, thread_id="t-fail")
        assert failed.status == "no_plan"
        assert "deploy" in failed["blacklisted_actions"]

        should_fail["flag"] = False
        recovered = _start(g, driver, {"done": False}, thread_id="t-fail", fresh=True)
        assert recovered.status == "goal_achieved"
        assert recovered["blacklisted_actions"] == []
        assert recovered["action_failure_counts"] == {}
        assert recovered["replan_count"] == 0
        assert len(recovered["execution_history"]) == 1
        assert recovered["execution_history"][0].success is True

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_start_fresh_on_new_thread_works_cleanly(self, driver: str) -> None:
        c = ActionSpec("c", {"done": False}, {"done": True})
        g = GoapGraph([c], goal={"done": True})
        r = _start(g, driver, {"done": False}, thread_id="brand-new", fresh=True)
        assert r.status == "goal_achieved"
        assert len(r["execution_history"]) == 1
        assert r["replan_count"] == 0

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_start_detects_existing_thread_created_by_another_graph(
        self, driver: str
    ) -> None:
        saver = InMemorySaver()
        c = ActionSpec("c", {"done": False}, {"done": True})
        g1 = GoapGraph([c], goal={"done": True}, checkpointer=saver)
        g2 = GoapGraph([c], goal={"done": True}, checkpointer=saver)

        _start(g1, driver, {"done": False}, thread_id="shared")
        with pytest.raises(ValueError, match=r"already exists"):
            _start(g2, driver, {"done": False}, thread_id="shared")

        r = _start(g2, driver, {"done": False}, thread_id="shared", fresh=True)
        assert r.status == "goal_achieved"
        assert len(r["execution_history"]) == 1
        assert r["replan_count"] == 0

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_queued_start_on_existing_thread_does_not_abort_draining_caller(
        self, driver: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        """Review #184: a refused start() made during another run must not raise
        into the unrelated draining caller or drop its result."""
        saver = InMemorySaver()
        stops: list[tuple[str, str | None]] = []

        # Pre-create thread 'x'.
        seed = GoapGraph(
            [ActionSpec("c", {"done": False}, {"done": True})],
            goal={"done": True},
            checkpointer=saver,
        )
        _start(seed, driver, {"done": False}, thread_id="x")

        raised_in_action: list[str] = []
        kicked_z = {"done": False}

        def kick_sync(ws: dict[str, Any]) -> dict[str, Any]:
            if not kicked_z["done"]:
                kicked_z["done"] = True
                # 'x' already exists: calling start() raises immediately here
                # rather than queuing an exception onto 'y's drain loop.
                try:
                    g.start({"done": False}, thread_id="x")
                except ValueError as exc:
                    raised_in_action.append(str(exc))
                # Queue two racing starts for brand-new thread 'z': neither exists
                # yet at enqueue time, so the first succeeds when drained and the
                # duplicate second is logged and skipped without breaking 'y'.
                assert g.start({"done": False}, thread_id="z") is None
                assert g.start({"done": False}, thread_id="z") is None
            return {"done": True}

        async def kick_async(ws: dict[str, Any]) -> dict[str, Any]:
            if not kicked_z["done"]:
                kicked_z["done"] = True
                try:
                    await g.astart({"done": False}, thread_id="x")
                except ValueError as exc:
                    raised_in_action.append(str(exc))
                assert await g.astart({"done": False}, thread_id="z") is None
                assert await g.astart({"done": False}, thread_id="z") is None
            return {"done": True}

        g = GoapGraph(
            [
                ActionSpec(
                    "act",
                    {"done": False},
                    {"done": True},
                    execute=kick_sync,
                    aexecute=kick_async,
                )
            ],
            goal={"done": True},
            checkpointer=saver,
            on_stop=lambda t, s: stops.append((t, s.status)),
        )
        with caplog.at_level("WARNING", logger="langgoap.graph.builder"):
            result = _start(g, driver, {"done": False}, thread_id="y")

        assert result is not None and result.status == "goal_achieved"
        assert stops == [("y", "goal_achieved"), ("z", "goal_achieved")]
        assert len(raised_in_action) == 1
        assert "already exists" in raised_in_action[0]
        assert any(
            "Skipping queued" in rec.message and "'z'" in rec.message
            for rec in caplog.records
        )


class TestSharedCheckpointerCacheCoherence:
    """_known cache never returns stale interrupts across GoapGraphs (#133)."""

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_waiting_reflects_resume_performed_by_sibling_graph(
        self, driver: str
    ) -> None:
        """Reproduction from #133: g2 finishes o1, g1.waiting('o1') must be None."""
        saver = InMemorySaver()
        calls: list[int] = []
        ship = ActionSpec(
            "ship",
            {"shipped": False},
            {"shipped": True},
            require_human_approval=True,
            execute=lambda ws: calls.append(1),
        )
        g1 = GoapGraph([ship], goal={"shipped": True}, checkpointer=saver)
        g2 = GoapGraph([ship], goal={"shipped": True}, checkpointer=saver)

        _start(g1, driver, {"shipped": False}, thread_id="o1")
        assert _waiting(g1, driver, "o1")["action"] == "ship"  # type: ignore[index]

        done = _resume(g2, driver, True, thread_id="o1")
        assert done.status == "goal_achieved"
        assert calls == [1]

        assert _waiting(g1, driver, "o1") is None
        assert _resume(g1, driver, True, thread_id="o1") is None
        assert calls == [1]

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_waiting_and_notify_reflect_transition_by_sibling_graph(
        self, driver: str
    ) -> None:
        """g1 pauses on a wait; g2 advances it to an approval; g1 sees the approval."""
        saver = InMemorySaver()
        kitchen = {"ready": False}
        actions = [
            ActionSpec.wait("await_kitchen", {"ready": False}, {"ready": True}),
            ActionSpec(
                "deliver",
                {"ready": True, "delivered": False},
                {"delivered": True},
                require_human_approval=True,
            ),
        ]
        g1 = GoapGraph(
            actions,
            goal={"delivered": True},
            sensors=[lambda ws: {"ready": kitchen["ready"]}],
            effect_mode="observed",
            checkpointer=saver,
        )
        g2 = GoapGraph(
            actions,
            goal={"delivered": True},
            sensors=[lambda ws: {"ready": kitchen["ready"]}],
            effect_mode="observed",
            checkpointer=saver,
        )

        _start(g1, driver, {"ready": False, "delivered": False}, thread_id="o2")
        assert _waiting(g1, driver, "o2")["action"] == "await_kitchen"  # type: ignore[index]

        kitchen["ready"] = True
        _notify(g2, driver, "o2")

        pending = _waiting(g1, driver, "o2")
        assert pending is not None
        assert pending["type"] == "goap_action_approval"
        assert pending["action"] == "deliver"
        # notify() must not treat the thread as still in await_kitchen.
        assert _notify(g1, driver, "o2") is None
        done = _resume(g1, driver, True, thread_id="o2")
        assert done.status == "goal_achieved"
        assert _waiting(g1, driver, "o2") is None
        assert _waiting(g2, driver, "o2") is None

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_notify_returns_none_after_sibling_graph_finishes_wait(
        self, driver: str
    ) -> None:
        """g1 has the wait cached; g2 finishes it; g1.notify must return None, not stale state."""
        saver = InMemorySaver()
        flag = {"done": False}
        actions = [ActionSpec.wait("hold", {"done": False}, {"done": True})]
        g1 = GoapGraph(
            actions,
            goal={"done": True},
            sensors=[lambda ws: {"done": flag["done"]}],
            effect_mode="observed",
            checkpointer=saver,
        )
        g2 = GoapGraph(
            actions,
            goal={"done": True},
            sensors=[lambda ws: {"done": flag["done"]}],
            effect_mode="observed",
            checkpointer=saver,
        )

        _start(g1, driver, {"done": False}, thread_id="w1")
        flag["done"] = True
        finished = _notify(g2, driver, "w1")
        assert finished.status == "goal_achieved"

        # Even if the external world flipped back, g1 must not use stale _known.
        flag["done"] = False
        assert _waiting(g1, driver, "w1") is None
        assert _notify(g1, driver, "w1") is None


class TestKnownCacheBoundsAndEviction:
    """_known evicts terminal threads and stays bounded by an LRU cap (#133)."""

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_terminal_threads_are_evicted(self, driver: str) -> None:
        c = ActionSpec("c", {"done": False}, {"done": True})
        g = GoapGraph([c], goal=GoalSpec(conditions={"done": True}))
        for i in range(10):
            r = _start(g, driver, {"done": False}, thread_id=f"done-{i}")
            assert r.status == "goal_achieved"
        assert len(g._threads.known) == 0

    @pytest.mark.parametrize("driver", DRIVERS)
    def test_known_cache_is_bounded_and_evicted_threads_remain_resumable(
        self, driver: str
    ) -> None:
        ship = ActionSpec(
            "ship",
            {"shipped": False},
            {"shipped": True},
            require_human_approval=True,
        )
        g = GoapGraph([ship], goal={"shipped": True})
        # Use a small cap on this instance to exercise LRU eviction quickly.
        g._threads.known.max_threads = 5
        for i in range(12):
            _start(g, driver, {"shipped": False}, thread_id=f"paused-{i}")
            assert len(g._threads.known) <= 5

        assert len(g._threads.known) == 5
        assert "paused-0" not in g._threads.known
        assert "paused-11" in g._threads.known

        # Evicted thread is still paused in the checkpointer and resumable.
        assert _waiting(g, driver, "paused-0")["action"] == "ship"  # type: ignore[index]
        done = _resume(g, driver, True, thread_id="paused-0")
        assert done.status == "goal_achieved"
        assert _waiting(g, driver, "paused-0") is None
