"""Domain-specific search heuristics: the ``heuristic=`` hook (#164).

A large scheduling-style catalog can carry a heuristic written for that
domain (by hand or drafted by an LLM, following Corrêa, Pereira & Seipp,
2025).  ``plan(heuristic=...)`` and ``AStarStrategy(heuristic=...)`` take a
callable ``(world_state, goal_conditions) -> float`` or a
:class:`DomainHeuristic` that says whether it is admissible.
:func:`evaluate_heuristic` checks one on training tasks before it is
trusted: overestimates against optimal remaining cost, time per call,
expansions and plan cost against the default.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from langgoap import (
    ActionSpec,
    AStarStrategy,
    DomainHeuristic,
    GoalSpec,
    GoapGraph,
    evaluate_heuristic,
    plan,
)


def chains(n: int, length: int) -> tuple[list[ActionSpec], GoalSpec]:
    actions = [
        ActionSpec(
            name=f"a{c}_{s}",
            preconditions={f"c{c}_{s - 1}": True} if s else {},
            effects={f"c{c}_{s}": True},
        )
        for c in range(n)
        for s in range(length)
    ]
    return actions, GoalSpec({f"c{c}_{length - 1}": True for c in range(n)})


def remaining_steps(n: int, length: int):  # type: ignore[no-untyped-def]
    """The exact remaining cost on the chain domain: a perfect heuristic."""

    def h(state: dict[str, Any], goal: Any) -> float:
        total = 0
        for c in range(n):
            done = sum(1 for s in range(length) if state.get(f"c{c}_{s}"))
            total += length - done
        return float(total)

    return h


def tasks(n: int, length: int) -> list[tuple[dict[str, Any], GoalSpec]]:
    _, goal = chains(n, length)
    out: list[tuple[dict[str, Any], GoalSpec]] = [({}, goal)]
    for c in range(n):  # starts with one chain partly done
        out.append(({f"c{c}_0": True, f"c{c}_1": True}, goal))
    return out


class TestTheHook:
    def test_a_plain_callable_guides_the_search(self) -> None:
        actions, goal = chains(6, 4)
        calls: list[int] = []
        perfect = remaining_steps(6, 4)

        def h(state: dict[str, Any], goal_conditions: Any) -> float:
            calls.append(1)
            assert dict(goal_conditions) == dict(goal.conditions)
            return perfect(state, goal_conditions)

        result = plan({}, goal, actions, heuristic=h)
        assert result is not None and len(result.actions) == 24
        assert calls
        assert result.metadata.nodes_explored <= 25  # default: 15,625

    def test_an_admissible_heuristic_keeps_plans_optimal(self) -> None:
        shortcut = ActionSpec("jump", {}, {"done": True}, cost=5.0)
        steps = [
            ActionSpec("s1", {}, {"a": True}),
            ActionSpec("s2", {"a": True}, {"done": True}),
        ]
        zero = DomainHeuristic(lambda s, g: 0.0, admissible=True, name="zero")
        result = plan({}, GoalSpec({"done": True}), [shortcut, *steps], heuristic=zero)
        assert result is not None and result.action_names == ["s1", "s2"]

    def test_inf_prunes_and_nan_is_refused(self) -> None:
        actions, goal = chains(2, 2)
        result = plan({}, goal, actions, heuristic=lambda s, g: math.inf)
        assert result is None

        with pytest.raises(ValueError, match="nan"):
            plan({}, goal, actions, heuristic=lambda s, g: math.nan)
        with pytest.raises(ValueError, match="negative"):
            plan({}, goal, actions, heuristic=lambda s, g: -1.0)

    def test_the_strategy_takes_it_through_the_graph(self) -> None:
        n, length = 4, 3
        actions, goal = chains(n, length)
        runnable = [
            ActionSpec(
                a.name,
                a.preconditions,
                a.effects,
                execute=lambda ws, eff=dict(a.effects): eff,
            )
            for a in actions
        ]
        strategy = AStarStrategy(
            heuristic=DomainHeuristic(remaining_steps(n, length), admissible=True)
        )
        result = GoapGraph(runnable, strategy=strategy).invoke(goal, {})
        assert result.status == "goal_achieved"
        assert len(result["execution_history"]) == n * length

    def test_non_callables_are_refused(self) -> None:
        with pytest.raises(ValueError, match="callable"):
            plan({}, GoalSpec({"x": True}), [], heuristic=3)  # type: ignore[arg-type]


class TestEvaluation:
    def test_a_correct_heuristic_passes_and_saves_expansions(self) -> None:
        actions, _ = chains(5, 4)
        report = evaluate_heuristic(
            DomainHeuristic(remaining_steps(5, 4), admissible=True),
            actions,
            tasks(5, 4),
        )
        assert report.tasks == report.solved == 6
        assert report.overestimates == 0 and report.max_overestimate == 0.0
        assert report.admissible_on_samples
        assert report.cost_ratio == pytest.approx(1.0)
        assert report.nodes * 10 < report.baseline_nodes
        assert report.mean_call_ms >= 0.0
        assert "admissible on samples" in report.summary()

    def test_an_overestimate_is_caught(self) -> None:
        actions, _ = chains(3, 3)
        doubled = remaining_steps(3, 3)
        report = evaluate_heuristic(
            DomainHeuristic(lambda s, g: 2 * doubled(s, g), admissible=True),
            actions,
            tasks(3, 3),
        )
        assert not report.admissible_on_samples
        assert report.overestimates > 0
        assert report.max_overestimate == pytest.approx(9.0)  # 18 vs 9 at the start
        assert "NOT admissible" in report.summary()

    def test_an_inadmissible_heuristic_reports_its_cost_ratio(self) -> None:
        # Prefers the expensive shortcut: a valid but suboptimal plan.
        actions = [
            ActionSpec("jump", {}, {"done": True}, cost=5.0),
            ActionSpec("s1", {}, {"a": True}),
            ActionSpec("s2", {"a": True}, {"done": True}),
        ]

        def greedy(state: dict[str, Any], goal: Any) -> float:
            return 0.0 if state.get("done") else 100.0

        report = evaluate_heuristic(greedy, actions, [({}, GoalSpec({"done": True}))])
        assert report.solved == 1
        assert report.cost_ratio == pytest.approx(2.5)
        assert not report.admissible_on_samples

    def test_unsolvable_tasks_are_counted_not_raised(self) -> None:
        actions = [ActionSpec("a", {"never": True}, {"done": True})]
        report = evaluate_heuristic(
            lambda s, g: 0.0, actions, [({}, GoalSpec({"done": True}))]
        )
        assert report.tasks == 1 and report.solved == 0
        assert not report.admissible_on_samples  # nothing sampled
        assert "not sampled" in report.summary()

    def test_a_named_heuristic_is_compared_but_not_sampled(self) -> None:
        actions, _ = chains(4, 3)
        report = evaluate_heuristic("ff", actions, tasks(4, 3))
        assert report.solved == 5 and report.samples == 0
        assert report.nodes < report.baseline_nodes
        assert report.cost_ratio >= 1.0
