"""A parallel wave splits at a key that two members may write.

An action with dynamic effects declares the keys it can write with
``effect_keys``; the parallel executor compares those keys, not the
callable, when it builds a wave (#129). This drives the whole compiled
graph under ``ainvoke``, where wave members run concurrently, and checks
that members which share a declared key never overlap while independent
members do.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from langgoap import ActionSpec, GoalSpec, GoapGraph


class _Overlap:
    """Counts how many actions are running at once."""

    def __init__(self) -> None:
        self.active = 0
        self.peak = 0

    def body(
        self, out: dict[str, Any]
    ) -> Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]:
        async def aexecute(world_state: dict[str, Any]) -> dict[str, Any]:
            self.active += 1
            self.peak = max(self.peak, self.active)
            await asyncio.sleep(0.05)
            self.active -= 1
            return dict(out)

        return aexecute


def _actions(
    overlap: _Overlap, a_out: dict[str, Any], b_out: dict[str, Any]
) -> list[ActionSpec]:
    dynamic = ActionSpec(
        "dynamic",
        {},
        lambda ws: dict(a_out),
        effect_keys=frozenset(a_out),
        aexecute=overlap.body(a_out),
    )
    static = ActionSpec("static", {}, dict(b_out), aexecute=overlap.body(b_out))
    return [dynamic, static]


GOAL = GoalSpec({"x": True, "y": True})


@pytest.mark.asyncio
async def test_independent_dynamic_and_static_actions_share_a_wave() -> None:
    overlap = _Overlap()
    graph = GoapGraph(_actions(overlap, {"x": True}, {"y": True}), executor="parallel")

    result = await graph.ainvoke(GOAL, {})

    assert result.status == "goal_achieved"
    assert overlap.peak == 2


@pytest.mark.asyncio
async def test_a_shared_declared_effect_key_puts_the_writers_in_separate_waves() -> (
    None
):
    overlap = _Overlap()
    graph = GoapGraph(
        _actions(overlap, {"x": True, "status": "a"}, {"y": True, "status": "b"}),
        executor="parallel",
    )

    result = await graph.ainvoke(GOAL, {})

    assert result.status == "goal_achieved"
    assert overlap.peak == 1
    assert result.actions == ["dynamic", "static"]
    assert result.world_state["status"] == "b"
