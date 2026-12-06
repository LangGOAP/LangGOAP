"""Shadow mode: plan alongside an existing agent and log where it would differ (#165).

A low-risk way to evaluate a migration.  The existing agent runs as it
always does; at each of its steps the planner plans from the same world
state, executing nothing, and the :class:`ShadowReport` says:

* where GOAP's next action would have differed (``"different"``);
* steps the agent took after the goal already held (``"after_goal"``);
* steps the model cannot explain: an action outside the catalog
  (``"unknown_action"``), or one whose preconditions do not hold in the
  modelled state (``"inapplicable"``), which usually means the model, not
  the agent, is wrong;
* states from which the model reaches no plan (``"no_plan"``);
* the agent's path cost against the plan's.

Two caveats.  It needs a GOAP model of the agent (the catalog plus a
mapping from the agent's state to a world state), which is the hard part.
And comparisons are of orchestration only: the actions make the same LLM
and tool calls either way, so a shorter plan saves those steps, not the
cost of the whole run.

Use :func:`compare_trajectory` on a recorded run, or :func:`shadow_run` /
:func:`ashadow_run` to run a LangGraph agent and shadow it live.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Union

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.graph.nodes._helpers import _planning_keys
from langgoap.planner.astar import plan as astar_plan
from langgoap.planner.types import Plan
from langgoap.predicates import condition_met
from langgoap.state import PlanningState

__all__ = [
    "Divergence",
    "ShadowReport",
    "ShadowStep",
    "ashadow_run",
    "compare_trajectory",
    "shadow_run",
    "tool_calls",
]

AgentAction = Union[str, tuple[str, ...]]
DivergenceKind = Literal[
    "different", "after_goal", "unknown_action", "inapplicable", "no_plan"
]


@dataclass(frozen=True)
class ShadowStep:
    """One step of the agent: what it did, and the world state it did it in.

    ``action`` is an action name, or a tuple of names for tools the agent
    called together in one step.
    """

    action: AgentAction
    world_state: Mapping[str, Any]

    @property
    def names(self) -> tuple[str, ...]:
        return (self.action,) if isinstance(self.action, str) else tuple(self.action)


@dataclass(frozen=True)
class Divergence:
    """A step where the agent and the planner part ways.

    Attributes:
        step: Index into the trajectory.
        kind: Why (see the module docstring).
        agent: What the agent did.
        planned: The planner's next action there, if it has one.
        plan: The planner's whole plan from that state, if any.
        reason: One readable sentence.
    """

    step: int
    kind: DivergenceKind
    agent: AgentAction
    planned: str | None
    plan: list[str] | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": self.step,
            "kind": self.kind,
            "agent": (self.agent if isinstance(self.agent, str) else list(self.agent)),
            "planned": self.planned,
            "plan": self.plan,
            "reason": self.reason,
        }


@dataclass
class ShadowReport:
    """What :func:`compare_trajectory` found."""

    steps: list[ShadowStep]
    divergences: list[Divergence]
    agent_cost: float
    plan_cost: float | None
    plan: list[str] | None
    goal_reached: bool | None = None
    unknown_actions: list[str] = field(default_factory=list)

    @property
    def agreement(self) -> float:
        """The share of steps where the agent did what the planner would have."""
        if not self.steps:
            return 1.0
        return 1.0 - len(self.divergences) / len(self.steps)

    @property
    def steps_after_goal(self) -> list[int]:
        return [d.step for d in self.divergences if d.kind == "after_goal"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [
                {
                    "action": s.action if isinstance(s.action, str) else list(s.action),
                    "world_state": dict(s.world_state),
                }
                for s in self.steps
            ],
            "agreement": self.agreement,
            "divergences": [d.to_dict() for d in self.divergences],
            "agent_cost": self.agent_cost,
            "plan_cost": self.plan_cost,
            "plan": self.plan,
            "goal_reached": self.goal_reached,
            "unknown_actions": self.unknown_actions,
        }

    def to_markdown(self) -> str:
        lines = [
            "# Shadow comparison",
            "",
            f"- Agent steps: {len(self.steps)}; agreement {self.agreement:.0%}",
            f"- Agent path cost: {self.agent_cost:g}; plan cost from the first "
            f"step: {'no plan' if self.plan_cost is None else f'{self.plan_cost:g}'}",
        ]
        if self.plan is not None:
            lines.append(f"- Plan from the first step: {' > '.join(self.plan)}")
        if self.goal_reached is not None:
            lines.append(f"- Goal reached by the agent: {self.goal_reached}")
        if self.divergences:
            lines += ["", "## Divergences"]
            lines += [
                f"- step {d.step} ({d.kind}): {d.reason}" for d in self.divergences
            ]
        return "\n".join(lines) + "\n"


def _label(action: AgentAction) -> str:
    return action if isinstance(action, str) else " + ".join(action)


def _judge(
    index: int,
    step: ShadowStep,
    catalog: Mapping[str, ActionSpec],
    actions: list[ActionSpec],
    goal: GoalSpec,
    state: PlanningState,
) -> tuple[Divergence | None, Plan | None]:
    """The divergence at this step, if any, and the plan from its state."""
    if state.satisfies(goal.conditions):
        return (
            Divergence(
                index,
                "after_goal",
                step.action,
                None,
                [],
                f"the agent ran {_label(step.action)} after the goal already held",
            ),
            None,
        )
    found = astar_plan(state, goal, actions, blacklist_fallback=False)
    plan = found.action_names if found is not None else None
    planned = plan[0] if plan else None
    unknown = [n for n in step.names if n not in catalog]
    if unknown:
        return (
            Divergence(
                index,
                "unknown_action",
                step.action,
                planned,
                plan,
                f"{', '.join(unknown)} is not in the catalog",
            ),
            found,
        )
    blocked = [n for n in step.names if not state.satisfies(catalog[n].preconditions)]
    if blocked:
        return (
            Divergence(
                index,
                "inapplicable",
                step.action,
                planned,
                plan,
                f"the model says {', '.join(blocked)} could not run here: its "
                "preconditions do not hold in the mapped world state",
            ),
            found,
        )
    if found is None or plan is None:
        return (
            Divergence(
                index,
                "no_plan",
                step.action,
                None,
                None,
                "the model reaches no plan to the goal from here",
            ),
            None,
        )
    if plan and plan[0] in step.names:
        return None, found
    return (
        Divergence(
            index,
            "different",
            step.action,
            plan[0] if plan else None,
            plan,
            f"the agent ran {_label(step.action)}; the planner would run "
            f"{plan[0] if plan else 'nothing'} ({' > '.join(plan)})",
        ),
        found,
    )


def compare_trajectory(
    actions: Iterable[ActionSpec],
    goal: GoalSpec,
    steps: Iterable[ShadowStep],
    *,
    final_world_state: Mapping[str, Any] | None = None,
) -> ShadowReport:
    """Compare a recorded agent trajectory with what the planner would do.

    Args:
        actions: The GOAP model of the agent's actions.
        goal: The goal the agent was pursuing.
        steps: The agent's steps, each with the world state *before* it.
        final_world_state: The world state after the last step, to report
            whether the agent reached the goal.

    Returns:
        A :class:`ShadowReport`.  Nothing is executed.
    """
    catalog_list = list(actions)
    catalog = {a.name: a for a in catalog_list}
    keys = _planning_keys(catalog_list, goal)
    trajectory = list(steps)
    divergences: list[Divergence] = []
    unknown: list[str] = []
    agent_cost = 0.0
    first_plan: list[str] | None = None
    plan_cost: float | None = None
    for index, step in enumerate(trajectory):
        context = dict(step.world_state)
        state = PlanningState.from_dict(context, keys=keys)
        divergence, found = _judge(index, step, catalog, catalog_list, goal, state)
        if divergence is not None:
            divergences.append(divergence)
        for name in step.names:
            if name in catalog:
                agent_cost += float(catalog[name].get_cost(state.as_context()))
            elif name not in unknown:
                unknown.append(name)
        if index == 0 and found is not None:
            first_plan = found.action_names
            plan_cost = float(found.total_cost)
    goal_reached = None
    if final_world_state is not None:
        goal_reached = all(
            condition_met(final_world_state, k, v) for k, v in goal.conditions.items()
        )
    return ShadowReport(
        steps=trajectory,
        divergences=divergences,
        agent_cost=agent_cost,
        plan_cost=plan_cost,
        plan=first_plan,
        goal_reached=goal_reached,
        unknown_actions=unknown,
    )


ToWorldState = Callable[[Any], Mapping[str, Any]]
ToAction = Callable[[Any, Any], Union[str, Sequence[str], None]]


def tool_calls(previous: Any, values: Any) -> str | tuple[str, ...] | None:
    """The tools a message-based agent ran between two state snapshots.

    For :func:`shadow_run`'s ``to_action``: reads the tool messages appended
    to ``values["messages"]`` since ``previous``.  One tool gives its name,
    several (a parallel tool step) a tuple, none ``None``.
    """
    before = len(previous.get("messages") or ())
    new = list(values.get("messages") or ())[before:]
    names = tuple(
        str(m.name) for m in new if getattr(m, "type", None) == "tool" and m.name
    )
    if not names:
        return None
    return names[0] if len(names) == 1 else names


def _record(
    steps: list[ShadowStep],
    previous: Any,
    values: Any,
    to_world_state: ToWorldState,
    to_action: ToAction,
) -> None:
    action = to_action(previous, values)
    if not action:
        return
    label: AgentAction = action if isinstance(action, str) else tuple(action)
    steps.append(ShadowStep(label, dict(to_world_state(previous))))


def shadow_run(
    agent: Any,
    input: Any,
    config: Any = None,
    *,
    actions: Iterable[ActionSpec],
    goal: GoalSpec,
    to_world_state: ToWorldState,
    to_action: ToAction,
) -> tuple[Any, ShadowReport]:
    """Run a LangGraph agent as usual and shadow it with the planner.

    Args:
        agent: A compiled LangGraph graph (anything with
            ``stream(input, config, stream_mode="values")``).
        input: The agent's input.
        config: Its config.
        actions: The GOAP model of the agent's actions.
        goal: The goal.
        to_world_state: Maps an agent state snapshot to a world state.
        to_action: ``(previous_snapshot, snapshot) -> action name(s)``
            the agent ran in between, or ``None`` for a step that is not an
            action (a model turn, say); :func:`tool_calls` for tool agents.

    Returns:
        ``(final agent state, report)``.  The agent's own behaviour is not
        changed in any way.
    """
    catalog = list(actions)
    steps: list[ShadowStep] = []
    previous: Any = None
    for values in agent.stream(input, config, stream_mode="values"):
        if previous is not None:
            _record(steps, previous, values, to_world_state, to_action)
        previous = values
    final = None if previous is None else dict(to_world_state(previous))
    return previous, compare_trajectory(catalog, goal, steps, final_world_state=final)


async def ashadow_run(
    agent: Any,
    input: Any,
    config: Any = None,
    *,
    actions: Iterable[ActionSpec],
    goal: GoalSpec,
    to_world_state: ToWorldState,
    to_action: ToAction,
) -> tuple[Any, ShadowReport]:
    """Async :func:`shadow_run`, over ``astream``."""
    catalog = list(actions)
    steps: list[ShadowStep] = []
    previous: Any = None
    async for values in agent.astream(input, config, stream_mode="values"):
        if previous is not None:
            _record(steps, previous, values, to_world_state, to_action)
        previous = values
    final = None if previous is None else dict(to_world_state(previous))
    return previous, compare_trajectory(catalog, goal, steps, final_world_state=final)
