"""``notify`` with an event ends a wait on a thread this instance never saw.

Waits ignore the event: ``notify`` asks the sensors.  A ``GoapGraph`` that
did not start the thread (another process sharing the checkpointer, or the
same service after a restart) has no cached reading and resumes the graph
directly.  A dict event used to become ``Command(resume={...})``, which
LangGraph reads as a map of interrupt ids when every key looks like one; an
empty dict qualifies vacuously, so the wait was never resumed.
"""

from __future__ import annotations

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from langgoap import ActionSpec, GoalSpec, GoapGraph
from tests.parity import Notify, Start


class _Gate:
    def __init__(self) -> None:
        self.go = False

    def __call__(self, ws: dict[str, Any]) -> dict[str, Any]:
        return {"go": self.go}


def _graph(saver: InMemorySaver, gate: _Gate) -> GoapGraph:
    return GoapGraph(
        [
            ActionSpec.wait("await_go", {"go": False}, {"go": True}),
            ActionSpec("work", {"go": True}, {"done": True}, execute=lambda ws: None),
        ],
        goal=GoalSpec({"done": True}),
        sensors=[gate],
        checkpointer=saver,
    )


@pytest.mark.parametrize("event", [{}, {"order": "o-1"}, "paid", None])
def test_a_sibling_instance_ends_the_wait_whatever_the_event(
    driver: Any, event: Any
) -> None:
    saver, gate = InMemorySaver(), _Gate()
    driver.run(_graph(saver, gate), [Start({"go": False, "done": False}, "t")])

    gate.go = True
    [outcome] = driver.run(_graph(saver, gate), [Notify(event, "t")])

    assert outcome.result is not None
    assert outcome.result["status"] == "goal_achieved"
    assert outcome.waiting is None


def test_nothing_changed_still_leaves_the_sibling_waiting(driver: Any) -> None:
    saver, gate = InMemorySaver(), _Gate()
    driver.run(_graph(saver, gate), [Start({"go": False, "done": False}, "t")])

    [outcome] = driver.run(_graph(saver, gate), [Notify({}, "t")])

    assert outcome.waiting is not None
    assert outcome.waiting["action"] == "await_go"
