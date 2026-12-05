"""``GoapGraph(executor="parallel")`` wires ``ParallelGoapExecutor`` (issue #49).

Using the parallel executor used to require assembling the three nodes by
hand.  The option is also accepted by the low-code on-ramps.
"""

from __future__ import annotations

import pytest
from langchain_core.tools import tool

from langgoap import ActionOverrides, ActionSpec, GoalSpec, GoapGraph
from langgoap.integrations import GoapSubgraph, create_goap_agent


def _diamond() -> list[ActionSpec]:
    return [
        ActionSpec(name="a", effects={"a": True}, execute=lambda ws: {"a": True}),
        ActionSpec(name="b", effects={"b": True}, execute=lambda ws: {"b": True}),
        ActionSpec(
            name="c",
            preconditions={"a": True, "b": True},
            effects={"done": True},
            execute=lambda ws: {"done": True},
        ),
    ]


def _executor_updates(graph: GoapGraph) -> list[int]:
    """Number of history entries written by each executor node invocation."""
    compiled = graph.compile()
    sizes: list[int] = []
    for chunk in compiled.stream(
        graph.initial_state(GoalSpec(conditions={"done": True})), stream_mode="updates"
    ):
        if "executor" in chunk:
            sizes.append(len(chunk["executor"].get("execution_history", [])))
    return sizes


class TestExecutorOption:
    def test_default_is_sequential_one_action_per_step(self) -> None:
        assert _executor_updates(GoapGraph(_diamond())) == [1, 1, 1]

    def test_parallel_runs_independent_actions_as_one_wave(self) -> None:
        assert _executor_updates(GoapGraph(_diamond(), executor="parallel")) == [2, 1]

    def test_parallel_run_reaches_the_goal(self) -> None:
        result = GoapGraph(_diamond(), executor="parallel").invoke(
            goal=GoalSpec(conditions={"done": True}), world_state={}
        )
        assert result["status"] == "goal_achieved"
        assert [h.action_name for h in result["execution_history"]] == ["a", "b", "c"]

    def test_parallel_does_not_overlap_an_action_with_one_that_breaks_it(
        self,
    ) -> None:
        """``lock`` closes the door ``walk_through`` needs open.  Run side by
        side, the door could close mid-walk, so they get one wave each."""
        actions = [
            ActionSpec(
                name="walk_through",
                preconditions={"door_open": True},
                effects={"inside": True},
                execute=lambda ws: {"inside": True},
            ),
            ActionSpec(
                name="lock",
                effects={"locked": True, "door_open": False},
                execute=lambda ws: {"locked": True, "door_open": False},
            ),
        ]
        graph = GoapGraph(actions, executor="parallel")
        goal = GoalSpec(conditions={"inside": True, "locked": True})
        sizes = []
        final: dict[str, object] = {}
        for chunk in graph.compile().stream(
            graph.initial_state(goal, {"door_open": True}), stream_mode="updates"
        ):
            if "executor" in chunk:
                sizes.append(len(chunk["executor"].get("execution_history", [])))
                final = chunk["executor"].get("world_state", final)
        assert sizes == [1, 1]
        assert final == {"door_open": False, "inside": True, "locked": True}

    def test_unknown_executor_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="executor"):
            GoapGraph(_diamond(), executor="turbo")  # type: ignore[arg-type]

    def test_on_ramps_accept_the_option(self) -> None:
        @tool
        def gather() -> str:
            """Gather."""
            return "ok"

        agent = create_goap_agent(
            tools=[gather],
            goal=GoalSpec(conditions={"has_data": True}),
            actions={"gather": ActionOverrides(effects={"has_data": True})},
            executor="parallel",
        )
        assert (
            agent.invoke({"goal": agent.goap_goal, "world_state": {}})["status"]
            == "goal_achieved"
        )
        sub = GoapSubgraph(
            _diamond(), GoalSpec(conditions={"done": True}), executor="parallel"
        )
        assert (
            sub.compile().invoke({"world_state": {}, "goal": sub.goal})["status"]
            == "goal_achieved"
        )
