"""Check a domain heuristic on training tasks before trusting it (#164).

A heuristic written for one domain, by hand or drafted by an LLM (Corrêa,
Pereira & Seipp, NeurIPS 2025), is reviewed code.  :func:`evaluate_heuristic`
gives the review its numbers: for each training task it plans optimally,
compares the heuristic with the true remaining cost at every state of the
optimal plan, times each call, and compares the heuristic's search (nodes
expanded, plan cost) with a baseline heuristic.

Overestimates found here prove a heuristic is *not* admissible; finding
none on the samples is evidence, not proof, since only states on optimal
plans are sampled.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.planner.astar import PartialOrderReduction, plan
from langgoap.planner.heuristics import (
    HeuristicName,
    HeuristicSpec,
    as_domain_heuristic,
    validate_heuristic,
)
from langgoap.state import PlanningState

_TOLERANCE = 1e-9


@dataclass(frozen=True)
class HeuristicReport:
    """What :func:`evaluate_heuristic` measured.

    Attributes:
        name: The heuristic's name.
        tasks: Training tasks given.
        solved: Tasks the heuristic-guided search solved.
        missed: Solvable tasks it did not solve (it returned ``inf`` for a
            state that can reach the goal).
        samples: States compared with their optimal remaining cost.
        overestimates: Samples where the heuristic exceeded that cost.
        max_overestimate: The largest excess (``0.0`` when none).
        mean_call_ms: Mean wall time of one heuristic call.
        nodes: Nodes expanded by the heuristic's searches (solved tasks).
        baseline_nodes: Nodes expanded by the baseline on the same tasks.
        cost: Total cost of the heuristic's plans.
        optimal_cost: Total optimal cost of the same tasks.
    """

    name: str
    tasks: int
    solved: int
    missed: int
    samples: int
    overestimates: int
    max_overestimate: float
    mean_call_ms: float
    nodes: int
    baseline_nodes: int
    cost: float
    optimal_cost: float

    @property
    def admissible_on_samples(self) -> bool:
        """States were sampled and none was overestimated.

        ``False`` when nothing was sampled (a named heuristic, which is not
        sampled, or no solvable task): no evidence is not evidence.
        """
        return self.samples > 0 and self.overestimates == 0

    @property
    def cost_ratio(self) -> float:
        """Plan cost over optimal cost (``1.0`` is optimal).

        When every optimal plan is free, any cost at all is infinitely
        worse: ``math.inf``, not ``1.0``.
        """
        if self.optimal_cost > 0:
            return self.cost / self.optimal_cost
        return 1.0 if self.cost <= _TOLERANCE else math.inf

    def summary(self) -> str:
        if self.samples == 0:
            verdict = "not sampled"
        elif self.admissible_on_samples:
            verdict = f"admissible on samples ({self.samples} states)"
        else:
            verdict = (
                f"NOT admissible ({self.overestimates} of {self.samples} states "
                f"overestimated, max {self.max_overestimate:g})"
            )
        return (
            f"{self.name}: {verdict}; solved {self.solved}/{self.tasks}"
            f" (missed {self.missed}); {self.nodes} nodes vs "
            f"{self.baseline_nodes} baseline; cost ratio {self.cost_ratio:.3f}; "
            f"{self.mean_call_ms:.3f} ms per call"
        )


def evaluate_heuristic(
    heuristic: HeuristicSpec,
    actions: list[ActionSpec],
    tasks: Sequence[tuple[dict[str, Any] | PlanningState, GoalSpec]],
    *,
    baseline: HeuristicName = "goal_count",
    partial_order_reduction: PartialOrderReduction = "auto",
) -> HeuristicReport:
    """Measure ``heuristic`` on ``tasks`` (``(start, goal)`` pairs).

    Optimal plans come from A* with ``lm_cut``, which is admissible.  Every
    state along each optimal plan (the start, each expected state, the
    goal state) is a sample: the heuristic should not exceed the cost still
    to pay from it; ``nan`` or a negative value there raises ``ValueError``,
    as it does in the search.  Each task is then planned with ``heuristic`` and with
    ``baseline`` to compare nodes expanded and plan cost.  Unsolvable tasks
    are counted in ``tasks`` and otherwise skipped.  A named heuristic
    (``"h_ff"``, ...) is compared on search effort and cost only, not
    sampled.

    ``partial_order_reduction`` is passed to the guided and the baseline
    searches alike (see :func:`~langgoap.planner.astar.plan`).  It prunes
    commuting actions whatever the heuristic, so ``False`` shows what the
    heuristic alone saves.
    """
    validate_heuristic(heuristic)
    validate_heuristic(baseline)
    domain = as_domain_heuristic(heuristic)
    name = domain.name if domain is not None else str(heuristic)

    solved = missed = samples = overestimates = nodes = baseline_nodes = 0
    worst = 0.0
    cost = optimal_cost = 0.0
    call_seconds = 0.0
    calls = 0
    for start, goal in tasks:
        state = (
            start
            if isinstance(start, PlanningState)
            else PlanningState.from_dict(start)
        )
        reference = plan(state, goal, actions, heuristic="lm_cut")
        if reference is None:
            continue
        if domain is not None:
            remaining = reference.total_cost
            path = [state, *reference.expected_states]
            for i, sample in enumerate(path):
                t0 = time.perf_counter()
                value = domain.estimate(sample.as_context(), goal.conditions)
                call_seconds += time.perf_counter() - t0
                calls += 1
                samples += 1
                excess = value - remaining
                if excess > _TOLERANCE:
                    overestimates += 1
                    worst = max(worst, excess)
                if i < len(reference.actions):
                    action = reference.actions[i]
                    remaining -= action.get_cost(sample.as_context())
        guided = plan(
            state,
            goal,
            actions,
            heuristic=heuristic,
            partial_order_reduction=partial_order_reduction,
        )
        if guided is None:
            missed += 1
            continue
        solved += 1
        nodes += guided.metadata.nodes_explored
        cost += guided.total_cost
        optimal_cost += reference.total_cost
        base = plan(
            state,
            goal,
            actions,
            heuristic=baseline,
            partial_order_reduction=partial_order_reduction,
        )
        baseline_nodes += base.metadata.nodes_explored if base is not None else 0

    return HeuristicReport(
        name=name,
        tasks=len(tasks),
        solved=solved,
        missed=missed,
        samples=samples,
        overestimates=overestimates,
        max_overestimate=worst,
        mean_call_ms=(call_seconds / calls * 1000.0) if calls else 0.0,
        nodes=nodes,
        baseline_nodes=baseline_nodes,
        cost=cost,
        optimal_cost=optimal_cost,
    )
