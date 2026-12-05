"""Convenience builder for GOAP execution graphs.

GoapGraph assembles a LangGraph StateGraph with planner, executor,
and observer nodes wired together for the GOAP execution loop.
"""

from __future__ import annotations

import logging
import random
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Literal,
    Mapping,
    Sequence,
)

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer

from langgoap.actions import ActionSpec, ensure_unique_action_names
from langgoap.conditions import AsyncConditionResolver, ConditionResolver
from langgoap.goals import GoalSpec, MultiGoal
from langgoap.graph._mailbox import ThreadCancelled
from langgoap.graph.nodes import (
    GoapExecutor,
    GoapObserver,
    GoapPlanner,
    ParallelGoapExecutor,
)
from langgoap.graph.nodes._execution import (
    WAIT_INTERRUPT,
    Observation,
    _validate_effects_mode,
    _validate_history_state,
)
from langgoap.graph.options import GoapOptions
from langgoap.graph.state import (
    GoapResult,
    channels_for,
    goal_to_state,
    pinning_goals,
    rehydrate_state,
    release_goal_tokens,
    state_defaults,
)
from langgoap.graph.stream_events import with_stream_events
from langgoap.graph.threads import GoapThreads, root_thread_id
from langgoap.guards import ActionGuard, AsyncActionGuard
from langgoap.history import StoreExecutionHistory
from langgoap.planner.transitions import TransitionModel
from langgoap.sensors import AsyncSensor, Sensor, as_sensor
from langgoap.tracing import PlanningTracer

if TYPE_CHECKING:
    from langgoap.planner.strategy import PlanningStrategy
    from langgoap.stuck import StuckHandler
    from langgoap.termination import TerminationPolicy

logger = logging.getLogger(__name__)

# ``ThreadCancelled`` is what ``GoapGraph.cancel`` makes a caller raise; it is
# documented as importable from here.
__all__ = ["GoapGraph", "ThreadCancelled"]

#: Names of actions already warned about for an undeclared callable cost, so a
#: server that builds a graph per request names each action once (#139).
_WARNED_UNDECLARED_COSTS: set[str] = set()


def _check_cost_declarations(actions: list[ActionSpec], *, strict: bool) -> None:
    """Refuse (strict) or name once (default) callable costs without ``cost_keys``."""
    undeclared = [a.name for a in actions if callable(a.cost) and a.cost_keys is None]
    if not undeclared:
        return
    if strict:
        raise ValueError(
            f"strict_costs=True: action(s) {undeclared!r} have a callable cost "
            f"without cost_keys. Declare the world-state keys each cost reads "
            f"(cost_keys=() when it reads none the search changes)."
        )
    new = [name for name in undeclared if name not in _WARNED_UNDECLARED_COSTS]
    if not new:
        return
    _WARNED_UNDECLARED_COSTS.update(new)
    logger.warning(
        "Action(s) %r have a callable cost without cost_keys. Such a cost is "
        "asked at every node the search evaluates and turns off the A* "
        "heuristic, and if it calls a live service the plan depends on what "
        "the service said mid-search. Have a sensor write the reading into "
        "the world state, read it from there, and declare cost_keys "
        "(cost_keys=() when the cost reads nothing the search changes).",
        new,
    )


class GoapGraph:
    """Builder that produces a compiled LangGraph for GOAP execution.

    Supports two usage styles:

    **Explicit compile + invoke** (for power users who need the compiled graph)::

        graph = GoapGraph(actions=[action1, action2, ...])
        compiled = graph.compile(checkpointer=saver)
        result = compiled.invoke({
            "goal": GoalSpec(conditions={"done": True}),
            "world_state": {"a": True},
        })

    **Convenience invoke** (single-shot; persisted only with a ``checkpointer``)::

        graph = GoapGraph(actions=[action1, action2, ...])
        result = graph.invoke(
            goal=GoalSpec(conditions={"done": True}),
            world_state={"a": True},
        )

        graph = GoapGraph(actions, checkpointer=saver)  # every run persisted
        result = graph.invoke(goal, {}, config={"configurable": {"thread_id": "t"}})

    **Custom planning strategy**::

        from langgoap.planner.strategy import LazyDecompositionStrategy
        graph = GoapGraph(
            actions=[action1, action2, ...],
            strategy=LazyDecompositionStrategy(lookahead=2),
        )
        result = graph.invoke(goal=goal, world_state={})

    The graph structure is::

        START → planner → executor → observer ──→ END
                  ↑                     │
                  └─────────────────────┘

    Args:
        actions: The action library available to the planner and executor.
        strategy: Optional :class:`~langgoap.planner.strategy.PlanningStrategy`.
            Defaults to the A\\* strategy wired inside :class:`GoapPlanner`.
        tracer: Optional :class:`~langgoap.tracing.PlanningTracer` for
            planning/execution observability.
        history: Optional :class:`~langgoap.history.StoreExecutionHistory`
            for persisting execution traces.
        sensors: Optional list of :class:`~langgoap.sensors.Sensor` /
            :class:`~langgoap.sensors.AsyncSensor` run before every planning
            round, the first included.  A plain function
            ``(world_state) -> updates`` is accepted and named after itself.
        guards: Optional list of :class:`~langgoap.guards.ActionGuard` /
            :class:`~langgoap.guards.AsyncActionGuard` evaluated before each
            action executes.
        resolvers: Optional list of dynamic condition resolvers applied to
            precondition evaluation.
        record_expansions: Forwarded to :class:`GoapPlanner`; enables node
            expansion trace recording for post-hoc analysis.
        transition_model: Optional
            :class:`~langgoap.planner.transitions.TransitionModel` threaded
            into :class:`GoapExecutor`.  When provided, actions with no
            ``execute`` callable (or those returning ``None``) have their
            runtime effects drawn from ``transition_model.sample``.  Use
            the same model you passed to :class:`MCTSStrategy` so plan-time
            and runtime share one noise distribution.
        rng: Optional ``random.Random`` forwarded to the executor for
            reproducible sampling; retry back-off jitter never draws from it.
        executor: ``"sequential"`` (default) runs one plan step per
            executor node invocation with :class:`GoapExecutor`;
            ``"parallel"`` wires :class:`ParallelGoapExecutor`, which runs
            every independent action of the next wave in one invocation
            (actions requiring human approval always run alone).  Under
            both drivers every member of a wave sees the world state from
            the start of the wave; actions declaring the same effect key
            run in separate waves, and two members returning different
            values for one key raise ``InvalidUpdateError``.  When members
            fail, each is recorded and counted against its own
            ``max_retries``; the first in plan order is the one reported.
        history_state: What each ``ActionResult`` in ``execution_history``
            keeps of the world state.  ``"delta"`` (default) stores only the
            keys an action changed, with their prior values; ``"full"``
            stores complete before/after snapshots, so every entry carries
            the whole world state twice (documents, LLM output); ``"planning"``
            stores only the keys preconditions, effects and the goal read
            (issues #74, #142).  Tracers, including
            :class:`~langgoap.drift.DriftTracer`, see full snapshots in
            every mode.  In every mode a checkpoint stores only the entries
            its step appended (``execution_history`` is a LangGraph
            ``DeltaChannel``), so storage grows linearly with the run; a
            saver that keeps only the latest checkpoint (the shallow
            Postgres and Redis savers) gets the plain append reducer, since
            a ``DeltaChannel`` rebuilds from the checkpoint's ancestors.
            Realised costs are recorded per action and do not depend on the
            snapshots.
        goal: Default goal for :meth:`start`, :meth:`invoke` and
            :meth:`ainvoke`: a
            :class:`~langgoap.goals.GoalSpec`, a
            :class:`~langgoap.goals.MultiGoal`, or a plain mapping of
            conditions.
        effect_mode: Who says what an action did.  ``"declared"`` (default)
            believes a returned dict, which must then set every declared
            effect key, else the declared effects.  ``"merged"`` applies the
            declared effects and merges a returned dict on top, so an action
            returns only what it adds or what differs (issue #97).
            ``"observed"`` does the same, then asks the sensors and lets what
            they report for the action's keys win, so actions need not
            re-read and return their own facts.  Requires ``sensors``.
        always_observe: State keys read from the sensors after every action
            and watched by every wait, besides each action's effect keys and
            :attr:`ActionSpec.observe <langgoap.actions.ActionSpec>`.
        max_actions: Shorthand for
            ``termination_policies=[MaxActionsPolicy(max_actions)]``.
        checkpointer: The graph's checkpointer (#235).  :meth:`compile`
            uses it when given none, so :meth:`invoke`, :meth:`ainvoke` and
            :meth:`invoke_nl` persist their runs (pass a ``thread_id`` in
            ``config``, as LangGraph requires) and get at-most-once action
            recording; the thread API (:meth:`start`, :meth:`notify`,
            :meth:`resume`, :meth:`waiting`) stores its threads in it.
            Without one, :meth:`invoke` runs unpersisted and the thread API
            uses an in-memory saver of its own.
        options: A :class:`~langgoap.graph.options.GoapOptions` carrying any
            of these options; keywords that differ from their default
            override it (#148).
        on_stop: ``(thread_id, state) -> None`` called whenever a run made
            through the thread API stops: at the goal, at a wait, at a
            question for a person, or on failure.
        strict_contracts: Raise :class:`~langgoap.actions.ActionContractError` when an
            action breaks its declared contract (#137): under
            ``effect_mode="declared"``, a returned dict that does not set a
            declared effect key.  Without it the action is recorded with
            ``failure_kind="contract_violation"``, blacklisted at once and
            routed around, and a ``no_plan_explanation`` names it.  Use it in
            development and tests.
        strict_costs: Enforce that cost functions read the state, not the
            world (#139).  Every callable ``cost`` must declare
            ``cost_keys`` (else ``ValueError`` here); during planning a cost
            function gets a read-only state, and each one is asked twice the
            first time it is asked in a pass, raising
            :class:`~langgoap.planner.costs.NondeterministicCostError` when
            the answers differ.  Read live data with a sensor that writes it
            into the world state.  Without it, an undeclared callable cost is
            only warned about, once per action name.

    **Threads** (issue #96).  With a ``goal`` the graph object runs threads
    itself; runs are serialised, so a call made while another run is in
    progress (an action that publishes an event) is delivered after it::

        graph = GoapGraph(actions, goal={"delivered": True}, sensors=[read_platform])
        graph.start({"order_id": "o-1"}, thread_id="o-1")
        graph.notify("o-1", event)          # wakes a wait; never answers a question
        graph.resume(True, thread_id="o-1") # answers a question; never ends a wait
        graph.waiting("o-1")                # the interrupt payload, or None
        graph.notify_all(event, keys=["weather"])  # every wait that could end

    ``astart``, ``anotify``, ``anotify_all``, ``aresume`` and ``awaiting`` are
    the async forms.
    The calls may come from several OS threads; runs are still serialised.
    """

    def __init__(
        self,
        actions: list[ActionSpec],
        *,
        strategy: PlanningStrategy | None = None,
        tracer: PlanningTracer | None = None,
        history: StoreExecutionHistory | None = None,
        sensors: (
            Sequence[Sensor | AsyncSensor | Callable[[dict[str, Any]], dict[str, Any]]]
            | None
        ) = None,
        guards: list[ActionGuard | AsyncActionGuard] | None = None,
        resolvers: list[ConditionResolver | AsyncConditionResolver] | None = None,
        record_expansions: bool = False,
        transition_model: TransitionModel | None = None,
        rng: random.Random | None = None,
        stuck_handlers: "list[StuckHandler] | None" = None,
        max_stuck_iterations: int = 3,
        termination_policies: "list[TerminationPolicy] | None" = None,
        executor: Literal["sequential", "parallel"] = "sequential",
        history_state: Literal["full", "delta", "planning"] = "delta",
        goal: GoalSpec | MultiGoal | Mapping[str, Any] | None = None,
        always_observe: Iterable[str] = (),
        max_actions: int | None = None,
        checkpointer: Checkpointer | None = None,
        on_stop: Callable[[str, GoapResult], Any] | None = None,
        strict_contracts: bool = False,
        strict_costs: bool = False,
        effect_mode: Literal["declared", "merged", "observed"] = "declared",
        options: GoapOptions | None = None,
    ) -> None:
        for action in actions:
            if isinstance(action, BaseTool):
                raise TypeError(
                    f"GoapGraph got the LangChain tool {action.name!r}; wrap it "
                    "with goapify_tool(tool, preconditions=..., effects=...) to "
                    "give the planner its preconditions and effects, or build "
                    "the graph with create_goap_agent(tools, goal, actions=...)."
                )
        # One path for every option (#148): keywords that differ from their
        # default override ``options``.
        resolved = (options or GoapOptions()).merged(
            {
                "strategy": strategy,
                "tracer": tracer,
                "history": history,
                "sensors": sensors,
                "guards": guards,
                "resolvers": resolvers,
                "record_expansions": record_expansions,
                "transition_model": transition_model,
                "rng": rng,
                "stuck_handlers": stuck_handlers,
                "max_stuck_iterations": max_stuck_iterations,
                "termination_policies": termination_policies,
                "executor": executor,
                "history_state": history_state,
                "goal": goal,
                "always_observe": always_observe,
                "max_actions": max_actions,
                "checkpointer": checkpointer,
                "on_stop": on_stop,
                "effect_mode": effect_mode,
                "strict_contracts": strict_contracts,
                "strict_costs": strict_costs,
            }
        )
        strategy = resolved.strategy
        tracer = resolved.tracer
        history = resolved.history
        sensors = resolved.sensors
        guards = resolved.guards
        resolvers = resolved.resolvers
        record_expansions = resolved.record_expansions
        transition_model = resolved.transition_model
        rng = resolved.rng
        stuck_handlers = resolved.stuck_handlers
        max_stuck_iterations = resolved.max_stuck_iterations
        termination_policies = resolved.termination_policies
        executor = resolved.executor
        history_state = resolved.history_state
        goal = resolved.goal
        always_observe = resolved.always_observe
        max_actions = resolved.max_actions
        checkpointer = resolved.checkpointer
        on_stop = resolved.on_stop
        mode = resolved.effect_mode
        strict_costs = resolved.strict_costs
        self._strict_contracts = resolved.strict_contracts
        ensure_unique_action_names(actions)
        _check_cost_declarations(actions, strict=strict_costs)
        self._strict_costs = strict_costs
        self._history_state = _validate_history_state(history_state)
        self._effects = _validate_effects_mode(mode)
        if isinstance(always_observe, str):
            raise TypeError("always_observe must be an iterable of state keys")
        self._always_observe = tuple(always_observe)
        if self._effects == "observed" and not sensors:
            raise ValueError(
                'effect_mode="observed" needs sensors: they are what reports an '
                "action's outcome."
            )
        waits = [a.name for a in actions if a.is_wait]
        if waits and not sensors:
            raise ValueError(
                f"Wait action(s) {waits!r} need sensors: a wait ends when a "
                "sensed value of one of its keys changes."
            )
        if max_actions is not None:
            from langgoap.termination import MaxActionsPolicy

            termination_policies = [
                *(termination_policies or []),
                MaxActionsPolicy(max_actions),
            ]
        self._goal = goal
        self._checkpointer = checkpointer
        if executor not in ("sequential", "parallel"):
            raise ValueError(
                f"executor must be 'sequential' or 'parallel', got {executor!r}"
            )
        self._executor_kind = executor
        self.actions = actions
        self._strategy = strategy
        self._tracer = tracer
        self._history = history
        self._sensors: list[Sensor | AsyncSensor] | None = (
            [as_sensor(sensor) for sensor in sensors] if sensors else None
        )
        self._guards = guards
        self._resolvers = resolvers
        self._record_expansions = record_expansions
        self._transition_model = transition_model
        self._rng = rng
        self._stuck_handlers = stuck_handlers
        self._max_stuck_iterations = max_stuck_iterations
        self._termination_policies = termination_policies
        # The thread API (#96, #234).  It looks before waking a wait (#116):
        # the same sensing the executor does, run outside the graph on the
        # thread's last state.
        self._threads = GoapThreads(
            self,
            checkpointer=checkpointer,
            on_stop=on_stop,
            observation=Observation(
                self._sensors,
                effects=self._effects,
                always_observe=self._always_observe,
                tracer=self._tracer,
            ),
        )

    def compile(
        self,
        checkpointer: Checkpointer | None = None,
        store: Any = None,
        *,
        interrupt_before: list[str] | None = None,
        interrupt_after: list[str] | None = None,
    ) -> CompiledStateGraph:
        """Build and compile the GOAP StateGraph.

        Args:
            checkpointer: LangGraph checkpointer for persistence.  ``None``
                (default) uses the graph's ``checkpointer=``, if any; an
                explicit one wins; ``False`` compiles without one even when
                the graph has one.  Run inside a parent graph's node, the
                graph uses the parent's checkpointer instead, unless it was
                compiled with ``False`` (LangGraph's rule).
                Any ``BaseCheckpointSaver`` works unchanged with its stock
                serializer: :class:`~langgoap.graph.state.GoapState` is
                JSON-native.  When a checkpointer is attached, build the
                input with :meth:`initial_state` (or pass ``goal.to_dict()``)
                because LangGraph serialises the raw input before the
                state reducers run.
            store: Optional LangGraph store for shared state.
            interrupt_before: Optional list of node names to interrupt
                before.  Forwarded to ``StateGraph.compile``.  Use
                ``["executor"]`` to gate each action execution behind a
                human-in-the-loop checkpoint boundary, then resume via
                ``compiled.invoke(None, config=...)``.
            interrupt_after: Optional list of node names to interrupt
                after.  Forwarded to ``StateGraph.compile``.

        Returns:
            A compiled StateGraph ready for invocation.
        """
        if checkpointer is None:
            checkpointer = self._checkpointer
        # The saver decides how execution_history is stored (#142).
        builder = StateGraph(channels_for(checkpointer))

        # All three nodes are wrapped with RunnableLambda so LangGraph
        # dispatches to the async variant under ``ainvoke`` and the sync
        # variant under ``invoke``.  Without this wiring, the planner
        # and observer would only ever see the sync ``__call__`` path
        # and their async tracer hooks would never fire.
        # The nodes also write progress events to the custom stream (#144).
        node_tracer = with_stream_events(self._tracer)
        planner = GoapPlanner(
            self.actions,
            strategy=self._strategy,
            tracer=node_tracer,
            sensors=self._sensors,
            resolvers=self._resolvers,
            record_expansions=self._record_expansions,
            stuck_handlers=self._stuck_handlers,
            max_stuck_iterations=self._max_stuck_iterations,
            goals=self._own_goals(),
            strict_costs=self._strict_costs,
            default_goal=(self._resolve_goal(None) if self._goal is not None else None),
        )
        executor_cls = (
            ParallelGoapExecutor if self._executor_kind == "parallel" else GoapExecutor
        )
        executor = executor_cls(
            tracer=node_tracer,
            guards=self._guards,
            transition_model=self._transition_model,
            rng=self._rng,
            actions=self.actions,
            history_state=self._history_state,
            sensors=self._sensors,
            effects=self._effects,
            always_observe=self._always_observe,
            strict_contracts=self._strict_contracts,
            goals=self._own_goals(),
        )
        observer = GoapObserver(
            self.actions,
            tracer=node_tracer,
            history=self._history,
            termination_policies=self._termination_policies,
            goals=self._own_goals(),
        )
        builder.add_node(
            "planner",
            RunnableLambda(func=planner.__call__, afunc=planner.acall),
        )
        builder.add_node(
            "executor",
            RunnableLambda(func=executor.__call__, afunc=executor.acall),
        )
        builder.add_node(
            "observer",
            RunnableLambda(func=observer.__call__, afunc=observer.acall),
        )

        # Wire edges
        builder.add_edge(START, "planner")
        builder.add_edge("planner", "executor")
        builder.add_edge("executor", "observer")
        # Observer uses Command(goto=...) for routing — no explicit edges needed

        compile_kwargs: dict[str, Any] = {
            "checkpointer": checkpointer,
            "store": store,
        }
        if interrupt_before is not None:
            compile_kwargs["interrupt_before"] = interrupt_before
        if interrupt_after is not None:
            compile_kwargs["interrupt_after"] = interrupt_after
        return builder.compile(**compile_kwargs)

    def initial_state(
        self,
        goal: GoalSpec | MultiGoal | dict[str, Any],
        world_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build the JSON-native input for a compiled graph.

        Use this (rather than ``{"goal": GoalSpec(...)}``) whenever the
        compiled graph has a checkpointer attached: LangGraph serialises the
        raw input before the ``goal`` reducer can convert the object.

        Every bookkeeping channel (``blacklisted_actions``,
        ``action_failure_counts``, ``replan_count``, ...) is seeded from
        :data:`~langgoap.graph.state.STATE_DEFAULTS`, so the result of the
        run carries every key of the schema even when nothing was ever
        written to it.

        The world state may be partial.  Sensors run before every planning
        round, the first included, so it only needs the facts no sensor can
        derive (an order id, a flag the application owns); there is no need to
        call the sensors yourself before the first plan.

        Args:
            goal: A :class:`~langgoap.goals.GoalSpec`,
                :class:`~langgoap.goals.MultiGoal`, a dict of goal
                conditions (as for :meth:`invoke`), or an already serialised
                goal dict (one with a ``kind`` key).
            world_state: Initial world state (defaults to an empty dict).
        """
        return {
            "goal": goal_to_state(goal),
            "world_state": dict(world_state or {}),
            **state_defaults(),
        }

    def rehydrate(self, state: Mapping[str, Any]) -> GoapResult:
        """Return *state* with typed ``goal``, ``plan`` and ``execution_history``.

        Plan actions are rebound by name to this graph's action list so
        their callables are restored.  Accepts the dict returned by
        ``compiled.invoke`` or ``compiled.get_state(config).values``.
        """
        return GoapResult(rehydrate_state(state, self.actions, goals=self._own_goals()))

    def _own_goals(self) -> tuple[GoalSpec | MultiGoal, ...]:
        """The goals this graph can rebind by declarative form (#131)."""
        if isinstance(self._goal, (GoalSpec, MultiGoal)):
            return (self._goal,)
        return ()

    def _settle_invoke_pins(
        self,
        compiled: CompiledStateGraph,
        config: RunnableConfig | None,
        state: GoapResult,
        tokens: list[str],
    ) -> None:
        """Hand a checkpointed :meth:`invoke` run's goal pins to its thread (#235)."""
        thread_id = root_thread_id(config or {})
        if compiled.checkpointer and thread_id is not None:
            self._threads.pins.settle_invoke(thread_id, state, tokens)

    def _resolve_goal(
        self, goal: GoalSpec | MultiGoal | Mapping[str, Any] | None
    ) -> GoalSpec | MultiGoal:
        chosen = goal if goal is not None else self._goal
        if chosen is None:
            raise ValueError(
                "No goal: pass one to the call or to GoapGraph(..., goal=...)."
            )
        if isinstance(chosen, (GoalSpec, MultiGoal)):
            return chosen
        return GoalSpec(conditions=dict(chosen))

    # ------------------------------------------------------------------
    # Threads: start, wake and answer a run by thread id (issue #96).
    # The runtime lives in langgoap.graph.threads (#234).
    # ------------------------------------------------------------------

    @property
    def compiled(self) -> CompiledStateGraph:
        """The graph compiled once with this object's checkpointer.

        Used by :meth:`start`, :meth:`notify`, :meth:`resume` and
        :meth:`waiting`; an in-memory saver is used when no ``checkpointer``
        was given.
        """
        return self._threads.io.compiled

    def start(
        self,
        world_state: dict[str, Any] | None = None,
        *,
        thread_id: str,
        goal: GoalSpec | MultiGoal | Mapping[str, Any] | None = None,
        fresh: bool = False,
        timeout: float | None = None,
    ) -> GoapResult | None:
        """Plan and run a thread until the goal, a wait, a question or a failure.

        Args:
            world_state: What no sensor can derive (see :meth:`initial_state`).
            thread_id: The thread to run; the checkpointer keeps its state.
            goal: Overrides the graph's default ``goal`` for this thread.
            fresh: When ``False`` (default), calling :meth:`start` on a
                ``thread_id`` that already has checkpoints raises
                :class:`ValueError`.  Pass ``fresh=True`` to reset plan,
                status, history, blacklists and ``replan_count`` and start a
                clean run on the same thread (#133).
            timeout: Seconds to wait for the thread's turn when another
                call on it is running; past it the call is withdrawn and
                :class:`TimeoutError` raised.  A sync run itself cannot
                be interrupted (the async methods cancel it).

        Returns:
            The state where the run stopped, typed as for :meth:`invoke` (an
            ``"__interrupt__"`` entry is present when it paused), or ``None``
            when the call was made during a run of this graph (from an
            action or ``on_stop``) and has been queued: ``on_stop``
            receives the state then.  Calls on other threads run
            concurrently; a call on a busy thread waits for its turn and
            returns its own result (#145).

        Raises:
            ValueError: If *thread_id* already exists in the checkpointer and
                ``fresh`` is ``False``.
        """
        return self._threads.start(
            world_state, thread_id=thread_id, goal=goal, fresh=fresh, timeout=timeout
        )

    async def astart(
        self,
        world_state: dict[str, Any] | None = None,
        *,
        thread_id: str,
        goal: GoalSpec | MultiGoal | Mapping[str, Any] | None = None,
        fresh: bool = False,
        timeout: float | None = None,
    ) -> GoapResult | None:
        """Async :meth:`start`.

        ``timeout`` covers the wait for the thread's turn and the run; when it
        expires the run is cancelled and :class:`TimeoutError` raised.
        """
        return await self._threads.astart(
            world_state, thread_id=thread_id, goal=goal, fresh=fresh, timeout=timeout
        )

    def notify(
        self, thread_id: str, event: Any = None, *, timeout: float | None = None
    ) -> GoapResult | None:
        """Something happened: a thread paused in a wait looks again.

        The wait asks the sensors and ends only if one of its keys changed, so
        notifying too often is harmless.  A thread that is unknown, finished,
        or paused on a question is left alone and ``None`` is returned.
        ``event`` is the resume value.  A wait declared with ``wakes_on``
        ignores an event it does not listen to without asking the sensors
        (#122); other waits ignore the event.  ``timeout`` is as for
        :meth:`start`.
        """
        return self._threads.notify(thread_id, event, timeout)

    async def anotify(
        self, thread_id: str, event: Any = None, *, timeout: float | None = None
    ) -> GoapResult | None:
        """Async :meth:`notify`; ``timeout`` is as for :meth:`astart`."""
        return await self._threads.anotify(thread_id, event, timeout)

    def notify_all(
        self, event: Any = None, *, keys: Iterable[str] | None = None
    ) -> dict[str, GoapResult | None]:
        """Broadcast a world change to the waiting threads it can affect (#166).

        Finds the threads paused in a wait (in the checkpointer, so threads
        another :class:`GoapGraph` or process started are included) and
        notifies each one whose wait could end:

        * with ``keys``, its watched keys (effect keys, ``observe`` and the
          graph's ``always_observe``) include one of them; and
        * its ``wakes_on`` (#122) accepts ``event``.

        The others are not sensed and not run.  With neither filter every
        waiting thread is notified, as calling :meth:`notify` on each would.
        Threads run one after another.

        Returns:
            The threads notified, each mapped to what :meth:`notify` returned
            for it.  Listing the threads reads every checkpoint the
            checkpointer holds, so on a large store prefer :meth:`notify`
            with the thread ids the application already knows.
        """
        return self._threads.notify_all(event, keys)

    async def anotify_all(
        self, event: Any = None, *, keys: Iterable[str] | None = None
    ) -> dict[str, GoapResult | None]:
        """Async :meth:`notify_all`."""
        return await self._threads.anotify_all(event, keys)

    def resume(
        self, value: Any, *, thread_id: str, timeout: float | None = None
    ) -> GoapResult | None:
        """Answer the question the thread is paused on (an approval, a form).

        A thread that is not paused on a question (it is in a wait, finished,
        or unknown) is left alone and ``None`` is returned.  ``timeout`` is
        as for :meth:`start`.
        """
        return self._threads.resume(thread_id, value, timeout)

    async def aresume(
        self, value: Any, *, thread_id: str, timeout: float | None = None
    ) -> GoapResult | None:
        """Async :meth:`resume`; ``timeout`` is as for :meth:`astart`."""
        return await self._threads.aresume(thread_id, value, timeout)

    def waiting(self, thread_id: str) -> dict[str, Any] | None:
        """What the thread is paused on: its interrupt payload, or ``None``.

        A wait reports ``{"type": "goap_action_wait", "action": name, ...}``,
        an approval ``"goap_action_approval"``, a typed form
        ``"goap_action_form"``.  An ``interrupt()`` an action raised itself is
        returned as is when it is a dict, else under ``"value"``.  ``None``
        means the thread is unknown, finished, or not paused on an interrupt.

        Note:
            Even on a cache hit, this validates the latest ``checkpoint_id``
            against the checkpointer (one metadata read, no state
            deserialisation) so sibling :class:`GoapGraph` instances sharing
            a checkpointer never serve stale interrupts.  Threads evicted
            from the bounded cache are still served from the checkpointer.
        """
        return self._threads.waiting(thread_id)

    async def awaiting(self, thread_id: str) -> dict[str, Any] | None:
        """Async :meth:`waiting`, for checkpointers that are async-only."""
        return await self._threads.awaiting(thread_id)

    def waiting_action(self, thread_id: str) -> str | None:
        """The action name the thread is paused on if it is a wait, else ``None``.

        Convenience over :meth:`waiting` for the common case of deciding which
        event a waiting thread expects (issue #105).
        """
        pending = self.waiting(thread_id)
        if pending is None or pending.get("type") != WAIT_INTERRUPT:
            return None
        name = pending.get("action")
        return str(name) if name else None

    def cancel(self, thread_id: str) -> int:
        """Cancel the thread's queued calls and its in-flight async run.

        Every queued call is dropped; a caller waiting for it raises
        :class:`ThreadCancelled`, and the goal pins a dropped ``start`` took
        are released (#131).  An in-flight run started by an async method
        is cancelled, and its caller raises :class:`ThreadCancelled`; a run
        started by a sync method cannot be interrupted and finishes, and a
        run that completes before the cancellation reaches it returns
        normally.  The thread keeps its last checkpoint:
        ``start(..., fresh=True)`` begins it again.  Safe to call from any
        OS thread or event loop.

        Returns:
            How many calls were cancelled (queued ones plus the in-flight run).
        """
        return self._threads.cancel(thread_id)

    def invoke(
        self,
        goal: GoalSpec | MultiGoal | Mapping[str, Any] | None = None,
        world_state: dict[str, Any] | None = None,
        config: RunnableConfig | None = None,
    ) -> GoapResult:
        """Convenience method: compile and invoke the graph in one call.

        The run is persisted when the graph has a ``checkpointer``: pass a
        ``thread_id`` in ``config`` (LangGraph raises without one).  An
        action that pauses the run (an approval, a wait) then returns the
        state with its interrupt, and :meth:`resume` or :meth:`notify` on
        that thread continues it.  Each call starts a new run from ``goal``
        and ``world_state`` on the thread's channels, so use a new
        ``thread_id`` per run (or :meth:`start` with ``fresh=True`` to
        reset one).  Without a checkpointer the run keeps nothing.  For
        repeated invocations with the same compiled graph, use
        :meth:`compile` directly.

        Args:
            goal: The goal to achieve: a :class:`GoalSpec`, a
                :class:`MultiGoal` wrapping several sub-goals, or a plain
                mapping of conditions (``{"done": True}``).  Defaults to the
                graph's ``goal=``.
            world_state: Initial world state (defaults to an empty dict).
            config: Optional LangGraph run configuration
                (e.g. ``{"configurable": {"thread_id": "..."}}``); required,
                with a ``thread_id``, when the graph has a checkpointer.

        Returns:
            The final :class:`~langgoap.graph.state.GoapState` after the
            GOAP loop completes as a :class:`~langgoap.graph.state.GoapResult`:
            the state dict, rehydrated so ``goal``, ``plan`` and
            ``execution_history`` are typed objects (see :meth:`rehydrate`),
            with ``succeeded``, ``actions`` and ``summary()``.
        """
        compiled = self.compile()
        tokens: list[str] = []  # the run's goals stay cached until it returns
        try:
            with pinning_goals(tokens):
                result = compiled.invoke(
                    self.initial_state(self._resolve_goal(goal), world_state),
                    config=config,
                )
                state = self.rehydrate(result)
            self._settle_invoke_pins(compiled, config, state, tokens)
            return state
        finally:
            release_goal_tokens(tokens)

    async def ainvoke(
        self,
        goal: GoalSpec | MultiGoal | Mapping[str, Any] | None = None,
        world_state: dict[str, Any] | None = None,
        config: RunnableConfig | None = None,
    ) -> GoapResult:
        """Async convenience method: compile and invoke the graph.

        Identical to :meth:`invoke` but uses ``ainvoke`` on the compiled
        graph, enabling native async execution of action callables.

        Args:
            goal: The goal to achieve: a :class:`GoalSpec`, a
                :class:`MultiGoal` wrapping several sub-goals, or a plain
                mapping of conditions (``{"done": True}``).  Defaults to the
                graph's ``goal=``.
            world_state: Initial world state (defaults to an empty dict).
            config: Optional LangGraph run configuration.

        Returns:
            The final :class:`~langgoap.graph.state.GoapState` after the
            GOAP loop completes as a :class:`~langgoap.graph.state.GoapResult`:
            the state dict, rehydrated so ``goal``, ``plan`` and
            ``execution_history`` are typed objects (see :meth:`rehydrate`),
            with ``succeeded``, ``actions`` and ``summary()``.
        """
        compiled = self.compile()
        tokens: list[str] = []  # the run's goals stay cached until it returns
        try:
            with pinning_goals(tokens):
                result = await compiled.ainvoke(
                    self.initial_state(self._resolve_goal(goal), world_state),
                    config=config,
                )
                state = self.rehydrate(result)
            self._settle_invoke_pins(compiled, config, state, tokens)
            return state
        finally:
            release_goal_tokens(tokens)

    def invoke_nl(
        self,
        request: str,
        world_state: dict[str, Any] | None = None,
        *,
        llm: BaseChatModel,
        config: RunnableConfig | None = None,
        structured_output_kwargs: dict[str, Any] | None = None,
    ) -> GoapResult:
        """Interpret a natural language request and execute the GOAP loop.

        Convenience method that creates a :class:`~langgoap.interpreter.GoalInterpreter`,
        converts the request to a :class:`~langgoap.goals.GoalSpec`, and invokes
        the graph in one call.

        Args:
            request: Natural language description of the goal.
            world_state: Initial world state (defaults to an empty dict).
            llm: LangChain chat model for goal interpretation.
            config: Optional LangGraph run configuration.
            structured_output_kwargs: Forwarded to
                :class:`~langgoap.interpreter.GoalInterpreter` and then to
                ``llm.with_structured_output()``.  Use
                ``{"method": "function_calling"}`` for OpenAI when the
                conditions dict must stay open-ended.

        Returns:
            The final :class:`~langgoap.graph.state.GoapState` after the
            GOAP loop completes.
        """
        from langgoap.interpreter import (
            GoalInterpreter,
            _default_structured_output_kwargs,
        )

        if structured_output_kwargs is None:
            structured_output_kwargs = _default_structured_output_kwargs(llm)

        interpreter = GoalInterpreter(
            llm=llm,
            actions=self.actions,
            structured_output_kwargs=structured_output_kwargs,
        )
        goal = interpreter.interpret(request, world_state=world_state)
        return self.invoke(goal=goal, world_state=world_state, config=config)

    async def ainvoke_nl(
        self,
        request: str,
        world_state: dict[str, Any] | None = None,
        *,
        llm: BaseChatModel,
        config: RunnableConfig | None = None,
        structured_output_kwargs: dict[str, Any] | None = None,
    ) -> GoapResult:
        """Async variant of :meth:`invoke_nl`.

        Args:
            request: Natural language description of the goal.
            world_state: Initial world state (defaults to an empty dict).
            llm: LangChain chat model for goal interpretation.
            config: Optional LangGraph run configuration.
            structured_output_kwargs: Forwarded to
                :class:`~langgoap.interpreter.GoalInterpreter` and then to
                ``llm.with_structured_output()``.  Use
                ``{"method": "function_calling"}`` for OpenAI when the
                conditions dict must stay open-ended.

        Returns:
            The final :class:`~langgoap.graph.state.GoapState` after the
            GOAP loop completes.
        """
        from langgoap.interpreter import (
            GoalInterpreter,
            _default_structured_output_kwargs,
        )

        if structured_output_kwargs is None:
            structured_output_kwargs = _default_structured_output_kwargs(llm)

        interpreter = GoalInterpreter(
            llm=llm,
            actions=self.actions,
            structured_output_kwargs=structured_output_kwargs,
        )
        goal = await interpreter.ainterpret(request, world_state=world_state)
        return await self.ainvoke(goal=goal, world_state=world_state, config=config)
