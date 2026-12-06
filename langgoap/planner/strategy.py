"""Planning strategy hierarchy.

LangGOAP supports pluggable planning strategies via the
:class:`PlanningStrategy` Protocol.  A strategy takes a start state,
a goal, and a list of actions, and returns a single
:class:`~langgoap.planner.types.Plan` (or ``None``).

Concrete strategies:

* :class:`AStarStrategy` — forward-chaining A* construction heuristic,
  reused from :mod:`langgoap.planner.astar`.
* :func:`refine_with_csp` — not a strategy: validates an existing
  candidate plan with the CSP and attaches its score.
* :class:`TwoPhasePipelineStrategy` — the default: A* followed by CSP
  refinement.  This is exactly what :mod:`langgoap.planner.pipeline`
  already implements; the strategy class wraps it so user code can pass
  a custom strategy to ``GoapPlanner`` without touching the pipeline
  module.

A strategy is typed as a Protocol so user code can subclass or duck-
type any implementation.

The wrappers (:class:`LazyDecompositionStrategy`,
:class:`AnytimePlanningStrategy`) are step functions
(:class:`~langgoap.planner.steps.SteppedStrategy`): they forward the I/O of
the strategy they wrap to the caller's driver (#146).
"""

from __future__ import annotations

import copy
import functools
from dataclasses import replace
from typing import Any, Protocol, TypeVar, runtime_checkable

from langgoap._sansio import Steps, ok
from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.planner.astar import PartialOrderReduction
from langgoap.planner.astar import plan as astar_plan
from langgoap.planner.heuristics import HeuristicSpec, validate_heuristic
from langgoap.planner.pipeline import plan as pipeline_plan
from langgoap.planner.rcsp import DEFAULT_MAX_LABELS
from langgoap.planner.steps import (
    RunInWorker,
    SteppedStrategy,
    WorkerResult,
    _planning_kwargs,
    strategy_steps,
)
from langgoap.planner.types import Plan
from langgoap.score import SimpleScore
from langgoap.state import PlanningState


@runtime_checkable
class PlanningStrategy(Protocol):
    """A pluggable planning strategy.

    Implementations must produce a complete :class:`Plan` — returning
    ``None`` when no plan exists.  Strategies are stateless with respect
    to planning runs; construction-time configuration (heuristics,
    solver knobs, etc.) lives on ``__init__``.

    ``plan`` is the whole required contract.  A strategy may also define
    ``async def aplan(...)`` with the same arguments: the graph's async
    path (``ainvoke``) awaits it on the event loop instead of calling
    ``plan``, so planning can await an LLM or a store.  A strategy that
    wraps others, or interleaves I/O with its search, subclasses
    :class:`~langgoap.planner.steps.SteppedStrategy` and writes
    ``plan_steps``; ``plan`` and ``aplan`` are derived from it, and the
    planner node drives the steps itself, with no thread bridge (#146).
    """

    def plan(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Plan | None:
        """Return a plan from ``start`` to ``goal``.

        ``prior_plan`` and ``current_step`` are advisory: most strategies
        ignore them, but repair-style strategies (see
        :class:`~langgoap.planner.repair.RepairStrategy`) use them to
        patch a partially-executed plan instead of replanning from
        scratch.  Strategies that do not consume them must still accept
        the keyword arguments to remain LSP-substitutable.
        """
        ...


class _SearchTraced(Protocol):
    """A strategy that runs its own search and reports it to ``_tracer``."""

    _tracer: Any
    _record_expansions: bool


_S = TypeVar("_S", bound=_SearchTraced)


def _bind_search_tracer(strategy: _S, tracer: Any, record_expansions: bool) -> _S:
    """Return a shallow copy of ``strategy`` reporting search events to ``tracer``.

    Shared by the searching strategies' ``_with_tracer`` hooks.  Copying,
    rather than constructing the base class anew, keeps a subclass and any
    state it carries, so an overridden ``plan`` is still the one called
    (#132).  The caller's object is never rebound, so one strategy can be
    shared by graphs with different tracers.  A strategy constructed with
    its own tracer is returned unchanged.

    Because the copy is shallow, a subclass that *rebinds* attributes
    during ``plan`` (``self.n += 1``) updates the copy; mutating a shared
    container (``self.calls.append(...)``) is seen by the original.
    """
    if strategy._tracer is not None:
        return strategy
    clone = copy.copy(strategy)
    clone._tracer = tracer
    clone._record_expansions = record_expansions
    return clone


class AStarStrategy:
    """Pure A* construction heuristic.

    Delegates to :func:`langgoap.planner.astar.plan`.  Use this when a
    goal has neither constraints nor objectives and CSP overhead is
    unwanted.

    Args:
        time_budget_ms: Optional wall-clock budget in milliseconds.  When
            set, A* returns the best complete plan found within the budget
            (anytime behaviour).  ``None`` means run until exhaustion.
        tracer: Optional :class:`~langgoap.tracing.PlanningTracer` that
            receives the search hooks.  When omitted, ``GoapPlanner`` hands
            the strategy its own tracer, so passing ``strategy=AStarStrategy()``
            explicitly keeps the same tracing as the default (#63).
        record_expansions: Emit ``on_search_expand`` per expanded node.
        heuristic: Heuristic to guide search (``"auto"``, ``"lm_cut"``,
            ``"h_max"``, ``"h_ff"``, ``"h_add"``, ``"goal_count"``; #156).
            ``"auto"`` runs the classic goal-count search and escalates to
            partial-order reduction (and ``h_ff`` when weighted) only after
            :data:`~langgoap.planner.astar.AUTO_ESCALATE_AFTER` expansions.
            Or a domain heuristic (#164): a callable
            ``(world_state, goal_conditions) -> float`` or a
            :class:`~langgoap.planner.heuristics.DomainHeuristic`.
        partial_order_reduction: Strong Stubborn Set pruning of commuting
            actions (#156): ``"auto"`` (default) applies it when ``"auto"``
            escalates (always, for an explicit heuristic), ``True`` always,
            ``False`` never.
        weight: Heuristic inflation factor ``f = g + weight * h`` when
            ``time_budget_ms`` is ``None`` (default ``1.0`` = optimal).
        fold_intervals: Fold assigned numbers no condition tells apart
            into one search state (#157); see
            :func:`~langgoap.planner.astar.plan`.
    """

    def __init__(
        self,
        *,
        time_budget_ms: float | None = None,
        tracer: Any = None,
        record_expansions: bool = False,
        heuristic: HeuristicSpec = "auto",
        partial_order_reduction: PartialOrderReduction = "auto",
        weight: float = 1.0,
        fold_intervals: bool = False,
    ) -> None:
        validate_heuristic(heuristic)
        if weight < 1.0:
            raise ValueError(f"weight must be >= 1.0, got {weight!r}")
        self._time_budget_ms = time_budget_ms
        self._tracer = tracer
        self._record_expansions = record_expansions
        self._heuristic: HeuristicSpec = heuristic
        self._partial_order_reduction = partial_order_reduction
        self._weight = weight
        self._fold_intervals = fold_intervals

    def _with_tracer(self, tracer: Any, record_expansions: bool) -> AStarStrategy:
        """A copy reporting to ``tracer``, unless one was set at construction."""
        return _bind_search_tracer(self, tracer, record_expansions)

    def plan(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Plan | None:
        del prior_plan, current_step  # A* plans from scratch
        return astar_plan(
            start,
            goal,
            actions,
            blacklisted_actions=blacklisted_actions,
            time_budget_ms=self._time_budget_ms,
            tracer=self._tracer,
            record_expansions=self._record_expansions,
            heuristic=self._heuristic,
            partial_order_reduction=self._partial_order_reduction,
            weight=self._weight,
            fold_intervals=self._fold_intervals,
        )


def refine_with_csp(plan: Plan, goal: GoalSpec) -> Plan:
    """Validate ``plan`` against ``goal``'s constraints and attach CSP scoring.

    Runs :func:`langgoap.planner.csp.validate_plan` over an existing plan
    and returns the plan re-scored with a
    :class:`~langgoap.score.HardSoftScore` and ``metadata.csp`` filled in.
    It does **not** search: pair it with A* (or use
    :class:`TwoPhasePipelineStrategy`, which does both) when you need a
    plan constructed as well as checked.
    """
    # Local imports avoid pipeline <-> strategy import cycles.
    from langgoap.planner.csp import validate_plan
    from langgoap.planner.pipeline import _augment_plan

    return _augment_plan(plan, goal, validate_plan(plan, goal))


class TwoPhasePipelineStrategy:
    """A* construction + CSP refinement, composed as a single strategy.

    This is the default strategy: it is equivalent to calling
    :func:`langgoap.planner.pipeline.plan` directly.  The wrapper class
    exists so ``GoapPlanner(strategy=...)`` can accept it via the same
    Protocol-typed kwarg used for custom strategies.
    """

    def __init__(
        self,
        *,
        max_alternatives: int = 8,
        max_labels: int = DEFAULT_MAX_LABELS,
        tracer: Any = None,
        record_expansions: bool = False,
    ) -> None:
        self._max_alternatives = max_alternatives
        self._max_labels = max_labels
        self._tracer = tracer
        self._record_expansions = record_expansions

    def _with_tracer(
        self, tracer: Any, record_expansions: bool
    ) -> TwoPhasePipelineStrategy:
        """A copy reporting to ``tracer``, unless one was set at construction."""
        return _bind_search_tracer(self, tracer, record_expansions)

    def plan(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Plan | None:
        del prior_plan, current_step  # pipeline plans from scratch
        return pipeline_plan(
            start,
            goal,
            actions,
            blacklisted_actions=blacklisted_actions,
            max_alternatives=self._max_alternatives,
            max_labels=self._max_labels,
            tracer=self._tracer,
            record_expansions=self._record_expansions,
        )


def rebind_inner_tracer(strategy: Any, tracer: Any, record_expansions: bool) -> Any:
    """Copy ``strategy`` with its ``_inner`` search bound to ``tracer``.

    Shared by the wrapper strategies (lazy, anytime, repair) so a tracer
    given to ``GoapPlanner`` reaches the A* they delegate to (#63).  A
    wrapper whose inner strategy has no ``_with_tracer`` hook is returned
    unchanged.
    """
    binder = getattr(strategy._inner, "_with_tracer", None)
    if binder is None:
        return strategy
    clone = copy.copy(strategy)
    clone._inner = binder(tracer, record_expansions)
    return clone


class LazyDecompositionStrategy(SteppedStrategy):
    """ADaPT-style incremental planning.

    Plans only the first ``lookahead`` actions at each planning round.
    After execution, the observer triggers replanning from the updated
    world state.  The overall behaviour emerges from the GOAP loop's
    existing replan machinery.

    Works with any inner strategy (A*, TwoPhase, custom).  When the full
    plan has fewer actions than ``lookahead``, the full plan is returned
    unchanged.

    Args:
        lookahead: Maximum number of actions to keep per planning round.
            ``1`` gives pure ADaPT behaviour (plan one, execute one,
            replan); higher values trade more speculative planning for
            fewer replan cycles.
        inner: Inner planning strategy.  Defaults to
            :class:`AStarStrategy` when ``None``.
    """

    def __init__(
        self,
        *,
        lookahead: int = 1,
        inner: PlanningStrategy | None = None,
    ) -> None:
        if lookahead < 1:
            raise ValueError(f"lookahead must be >= 1, got {lookahead}")
        self._lookahead = lookahead
        self._inner: PlanningStrategy = inner or AStarStrategy()

    def _with_tracer(
        self, tracer: Any, record_expansions: bool
    ) -> LazyDecompositionStrategy:
        return rebind_inner_tracer(self, tracer, record_expansions)

    def plan_steps(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Steps[Plan | None]:
        """Plan with the inner strategy (forwarding its I/O), then truncate."""
        full_plan = yield from strategy_steps(
            self._inner,
            start,
            goal,
            actions,
            **_planning_kwargs(blacklisted_actions, prior_plan, current_step),
        )
        if full_plan is None:
            return None

        # No truncation needed if the plan is already short enough
        if len(full_plan) <= self._lookahead:
            return full_plan

        # Truncate to the first `lookahead` actions
        truncated_actions = full_plan.actions[: self._lookahead]

        # Recompute expected states and cost for the truncated plan
        expected: list[PlanningState] = []
        sim_state = start
        total_cost = 0.0
        for a in truncated_actions:
            sim_dict = sim_state.as_context()
            total_cost += a.get_cost(sim_dict)
            sim_state = sim_state.apply(a.get_effects(sim_dict))
            expected.append(sim_state)

        # Keep the inner strategy's search statistics but never its CSP
        # verdict: resource usage, schedule and status described the *full*
        # plan.  Re-validate the truncated prefix so the score type and the
        # CSP metadata describe what will actually run (issue #45).
        truncated = Plan(
            actions=truncated_actions,
            expected_states=tuple(expected),
            total_cost=total_cost,
            metadata=replace(full_plan.metadata, csp=None),
            score=SimpleScore(scalar=total_cost),
        )
        from langgoap.planner.csp import validate_plan
        from langgoap.planner.pipeline import _augment_plan, needs_csp

        if needs_csp(goal):
            return _augment_plan(truncated, goal, validate_plan(truncated, goal))
        return truncated


class AnytimePlanningStrategy(SteppedStrategy):
    """Return the best plan found within a wall-clock time budget.

    With the default inner strategy (A*) the deadline is enforced natively:
    :func:`langgoap.planner.astar.plan` runs weighted A* with a tightening
    weight schedule, so a complete plan exists early and is improved while
    the budget lasts, and the best complete plan found so far is returned
    on expiry (see :data:`langgoap.planner.astar.ANYTIME_WEIGHTS`).

    Any other ``inner`` strategy is a black box: its ``plan`` runs in a
    worker thread on both the sync and the async path (the thread enforces
    the deadline; ``aplan`` is not used; under ``ainvoke`` the thread is
    awaited, so the event loop is never blocked) and, when it exceeds the
    budget, this strategy returns ``None``
    immediately with a :class:`RuntimeWarning`.  Python cannot interrupt a
    running thread, so the inner strategy keeps running in the background
    until it finishes on its own; prefer strategies that accept a budget
    themselves (``AStarStrategy(time_budget_ms=...)``, ``MCTSStrategy``
    iteration limits) when the planning problem is large.

    Args:
        time_budget_ms: Wall-clock budget in milliseconds.
        inner: Strategy to wrap.  ``None`` (default) or an
            :class:`AStarStrategy` uses the native anytime A* path.
        heuristic: For the default inner A* (see :class:`AStarStrategy`).
        partial_order_reduction: For the default inner A*.

    Raises:
        TypeError: ``heuristic`` or ``partial_order_reduction`` given with
            ``inner``: configure the inner strategy instead.
    """

    def __init__(
        self,
        time_budget_ms: float,
        *,
        inner: PlanningStrategy | None = None,
        heuristic: HeuristicSpec | None = None,
        partial_order_reduction: PartialOrderReduction | None = None,
    ) -> None:
        if inner is not None and (
            heuristic is not None or partial_order_reduction is not None
        ):
            raise TypeError(
                "AnytimePlanningStrategy: heuristic= and partial_order_reduction= "
                "configure the default inner A*; with inner=, set them on the "
                "inner strategy instead"
            )
        self._budget_ms = time_budget_ms
        self._inner: PlanningStrategy = inner or AStarStrategy(
            time_budget_ms=time_budget_ms,
            heuristic=heuristic if heuristic is not None else "auto",
            partial_order_reduction=(
                partial_order_reduction
                if partial_order_reduction is not None
                else "auto"
            ),
        )

    def _with_tracer(
        self, tracer: Any, record_expansions: bool
    ) -> AnytimePlanningStrategy:
        return rebind_inner_tracer(self, tracer, record_expansions)

    def plan_steps(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        *,
        blacklisted_actions: list[str] | None = None,
        prior_plan: Plan | None = None,
        current_step: int = 0,
    ) -> Steps[Plan | None]:
        """Run the inner A* under the budget, or a black box in a thread."""
        kwargs = _planning_kwargs(blacklisted_actions, prior_plan, current_step)
        if isinstance(self._inner, AStarStrategy):
            # A* honours the deadline itself and returns the best complete
            # plan found; no thread is needed and nothing is left running.
            # Run a copy of the inner strategy under this budget rather than
            # calling ``astar_plan`` directly: the copy keeps the tracer
            # ``rebind_inner_tracer`` bound (#63) and a subclass's ``plan``
            # (#132).
            inner = copy.copy(self._inner)
            inner._time_budget_ms = self._budget_ms
            planned: Plan | None = yield from strategy_steps(
                inner, start, goal, actions, **kwargs
            )
            return planned
        planned = yield from self._plan_black_box(start, goal, actions, kwargs)
        return planned

    def _plan_black_box(
        self,
        start: PlanningState,
        goal: GoalSpec,
        actions: list[ActionSpec],
        kwargs: dict[str, Any],
    ) -> Steps[Plan | None]:
        """Run a non-A* inner ``plan`` in a worker thread, bounded by the budget.

        The thread is the deadline: a black-box search cannot be
        interrupted, so it is the only way to stop waiting for it.  The
        :class:`~langgoap.planner.steps.RunInWorker` request is answered by
        blocking on the thread under ``invoke`` and by awaiting it under
        ``ainvoke``, so the event loop keeps serving other tasks.
        """
        import warnings

        call = functools.partial(self._inner.plan, start, goal, actions, **kwargs)
        done: WorkerResult = ok((yield RunInWorker(call, self._budget_ms / 1000.0)))
        if done.finished:
            planned: Plan | None = done.value
            return planned
        warnings.warn(
            f"AnytimePlanningStrategy: inner strategy "
            f"{type(self._inner).__name__} exceeded the "
            f"{self._budget_ms:g} ms budget; returning None. A "
            "black-box strategy cannot be interrupted, so it keeps "
            "running in a background thread until it finishes.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None


__all__ = [
    "AStarStrategy",
    "AnytimePlanningStrategy",
    "LazyDecompositionStrategy",
    "PlanningStrategy",
    "TwoPhasePipelineStrategy",
    "rebind_inner_tracer",
    "refine_with_csp",
]
