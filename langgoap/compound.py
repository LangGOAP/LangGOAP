"""Compound actions: a whole sub-graph as one action of the catalog (issue #158).

A catalog can contain an action whose execution is a sub-plan (a
:class:`~langgoap.graph.builder.GoapGraph` with its own goal) or any compiled
LangGraph graph, with preconditions and effects declared at the outer level.
That is HTN-style decomposition: the outer search sees one action, the
sub-graph does the detailed work.

* The sub-run's outcome is the action's: a sub-plan that does not reach its
  goal (or a graph that raises) is a failed action, so the outer loop
  retries, blacklists and re-plans as for any other.
* On success the action returns what the sub-run changed plus its declared
  effects; a value the sub-run actually set wins over the declared one, so
  the outer world state carries the truth.
* The sub-graph is invoked inside the executor node, so LangGraph nests its
  checkpoints under the parent's and an ``interrupt()`` inside it pauses
  the parent run; resuming the parent resumes it.

This is the inverse of :class:`~langgoap.integrations.subgraph.GoapSubgraph`
(a GOAP graph inside a LangGraph graph).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any

from langgraph.pregel import Pregel

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec, MultiGoal
from langgoap.predicates import strict_equal

__all__ = ["CompoundActionFailed", "compound_action"]

InputMap = Callable[[dict[str, Any]], Any]
OutputMap = Callable[[Any], Mapping[str, Any]]


class CompoundActionFailed(RuntimeError):
    """The sub-plan behind a compound action did not reach its goal."""


def _changed(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    return {
        k: v
        for k, v in after.items()
        if k not in before or not strict_equal(before[k], v)
    }


def _check_callable(value: Any, name: str) -> None:
    """Reject a mapping that is not callable with one positional argument."""
    if value is None:
        return
    if not callable(value):
        raise TypeError(f"compound_action {name}= must be a callable")
    try:
        signature = inspect.signature(value)
    except (TypeError, ValueError):  # no introspectable signature: trust it
        return
    try:
        signature.bind(object())
    except TypeError:
        raise TypeError(
            f"compound_action {name}= must be callable with one argument"
        ) from None


def compound_action(
    name: str,
    graph: Any,
    preconditions: Mapping[str, Any],
    effects: Mapping[str, Any],
    *,
    goal: GoalSpec | MultiGoal | Mapping[str, Any] | None = None,
    input: InputMap | None = None,
    output: OutputMap | None = None,
    **spec: Any,
) -> ActionSpec:
    """An :class:`~langgoap.actions.ActionSpec` whose execution is a sub-graph.

    Args:
        name: The action's name.
        graph: A :class:`~langgoap.graph.builder.GoapGraph` (run to ``goal``,
            or its own default goal) or a compiled LangGraph graph.
        preconditions: Outer-level preconditions.
        effects: Outer-level effects: what the planner assumes, and what the
            action reports on success unless the sub-run set those keys.
        goal: For a ``GoapGraph``, the sub-goal (default: the graph's own).
        input: Maps the outer world state to the sub-graph's input.  For a
            ``GoapGraph`` it is the sub-run's starting world state (default:
            a copy of the outer one); for another graph its input (default:
            a copy of the outer world state).
        output: Maps the sub-graph's result to the keys to write.  For a
            ``GoapGraph`` the default is the keys the sub-run changed; for
            another graph, the result's values for the declared effect keys.
        **spec: Any other ``ActionSpec`` field (``cost``, ``max_retries``,
            ``qos``, ...).

    Raises:
        TypeError: ``graph`` is neither, or a mapping is not a callable of
            one argument.
        ValueError: A ``GoapGraph`` with no goal given and none of its own.
    """
    from langgoap.graph.builder import GoapGraph

    _check_callable(input, "input")
    _check_callable(output, "output")
    declared = dict(effects)

    if isinstance(graph, GoapGraph):
        sub_goal = (
            graph._resolve_goal(goal) if goal is not None or graph._goal else None
        )
        if sub_goal is None:
            raise ValueError(
                f"compound_action {name!r}: pass goal=..., or give the GoapGraph a "
                "default goal"
            )
        compiled = graph.compile()

        def start(world_state: dict[str, Any]) -> dict[str, Any]:
            return dict(input(world_state) if input else world_state)

        def finish(before: dict[str, Any], result: Mapping[str, Any]) -> dict[str, Any]:
            status = result.get("status")
            if status != "goal_achieved":
                reason = result.get("replan_reason") or ""
                raise CompoundActionFailed(
                    f"sub-plan of {name!r} ended {status}"
                    + (f" ({reason})" if reason else "")
                )
            sub_world = dict(result.get("world_state") or {})
            written = dict(output(result)) if output else _changed(before, sub_world)
            return {**declared, **written}

        def execute(world_state: dict[str, Any]) -> dict[str, Any]:
            before = start(world_state)
            return finish(
                before, compiled.invoke(graph.initial_state(sub_goal, before))
            )

        async def aexecute(world_state: dict[str, Any]) -> dict[str, Any]:
            before = start(world_state)
            return finish(
                before, await compiled.ainvoke(graph.initial_state(sub_goal, before))
            )

    elif isinstance(graph, Pregel):
        if goal is not None:
            raise TypeError("goal= applies only to a GoapGraph")

        def written(result: Any) -> dict[str, Any]:
            if output is not None:
                return dict(output(result))
            values = result if isinstance(result, Mapping) else {}
            return {k: values[k] for k in declared if k in values}

        def execute(world_state: dict[str, Any]) -> dict[str, Any]:
            payload = input(world_state) if input else dict(world_state)
            return {**declared, **written(graph.invoke(payload))}

        async def aexecute(world_state: dict[str, Any]) -> dict[str, Any]:
            payload = input(world_state) if input else dict(world_state)
            return {**declared, **written(await graph.ainvoke(payload))}

    else:
        raise TypeError(
            f"compound_action {name!r} needs a GoapGraph or a compiled LangGraph "
            f"graph, got {type(graph).__name__}"
        )

    execute.__name__ = aexecute.__name__ = name
    metadata = dict(spec.pop("metadata", None) or {})
    metadata.setdefault("compound", True)
    return ActionSpec(
        name,
        dict(preconditions),
        declared,
        execute=execute,
        aexecute=aexecute,
        metadata=metadata,
        **spec,
    )
