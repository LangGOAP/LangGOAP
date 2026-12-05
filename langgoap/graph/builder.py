"""Convenience builder for GOAP execution graphs.

GoapGraph assembles a LangGraph StateGraph with planner, executor,
and observer nodes wired together for the GOAP execution loop.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import random
import threading
import weakref
from collections import OrderedDict
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Iterator,
    Literal,
    Mapping,
    Sequence,
)

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Checkpointer, Command

from langgoap.actions import ActionSpec, ensure_unique_action_names, wait_wakes_on
from langgoap.conditions import AsyncConditionResolver, ConditionResolver
from langgoap.goals import GoalSpec, MultiGoal
from langgoap.graph._mailbox import DRAINING, Call, ThreadCancelled, ThreadMailboxes
from langgoap.graph.nodes import (
    GoapExecutor,
    GoapObserver,
    GoapPlanner,
    ParallelGoapExecutor,
)
from langgoap.graph.nodes._execution import (
    PRESENSED,
    WAIT_INTERRUPT,
    Observation,
    _validate_effects_mode,
    _validate_history_state,
)
from langgoap.graph.options import GoapOptions
from langgoap.graph.state import (
    _HISTORY_RESET_SENTINEL,
    GoapResult,
    channels_for,
    defer_release_goal_tokens,
    goal_to_state,
    interrupt_payload,
    pinning_goals,
    rehydrate_state,
    release_goal_tokens,
    state_defaults,
)
from langgoap.graph.stream_events import with_stream_events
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

# Maximum number of paused threads retained in ``GoapGraph._known``.
# Evicted threads remain paused in the checkpointer and are still served
# transparently by ``waiting()`` / ``notify()`` / ``resume()``.
_DEFAULT_MAX_KNOWN_THREADS = 1024


def _release_all_pins(pinned_by_thread: dict[str, list[str]]) -> None:
    """Release every goal pin a collected :class:`GoapGraph`'s threads held."""
    # A finalizer may run inside the goal codec's lock on this very thread
    # (collection happens at any allocation), so queue instead of taking it.
    defer_release_goal_tokens(
        [t for tokens in list(pinned_by_thread.values()) for t in tokens]
    )
    pinned_by_thread.clear()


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


def _broadcast_keys(keys: Iterable[str] | None) -> frozenset[str] | None:
    if isinstance(keys, str):
        raise TypeError(
            f"notify_all keys must be an iterable of state keys, not a string; "
            f"did you mean keys=({keys!r},)?"
        )
    return None if keys is None else frozenset(keys)


def _root_thread_id(config: Mapping[str, Any]) -> str | None:
    """The thread id of a root-graph checkpoint; ``None`` for a subgraph's."""
    configurable = config.get("configurable", {})
    if configurable.get("checkpoint_ns"):
        return None
    thread_id = configurable.get("thread_id")
    return str(thread_id) if thread_id is not None else None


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
        self._pinned_by_thread: dict[str, list[str]] = {}
        # A graph that goes away takes its threads' pins with it.
        weakref.finalize(self, _release_all_pins, self._pinned_by_thread)
        self._checkpointer = checkpointer
        self._on_stop = on_stop
        self._compiled: CompiledStateGraph | None = None
        self._mailboxes = ThreadMailboxes(id(self))
        self._lock = threading.Lock()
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
        # The thread API looks before waking a wait (#116): the same sensing the
        # executor does, run outside the graph on the thread's last state.
        self._observation = Observation(
            self._sensors,
            effects=self._effects,
            always_observe=self._always_observe,
            tracer=self._tracer,
        )
        self._by_name: dict[str, ActionSpec] = {
            action.name: action for action in actions
        }
        # Bounded LRU cache of paused threads keyed by thread_id ->
        # (checkpoint_id, pending_interrupt, last_result).  Validated against
        # the checkpointer's latest checkpoint_id so sibling GoapGraphs sharing
        # a checkpointer never serve stale interrupts (#133); LRU-evicted
        # paused threads remain served transparently from the checkpointer.
        self._known: OrderedDict[
            str, tuple[str | None, dict[str, Any] | None, GoapResult]
        ] = OrderedDict()
        self._max_known_threads: int = _DEFAULT_MAX_KNOWN_THREADS
        self._guards = guards
        self._resolvers = resolvers
        self._record_expansions = record_expansions
        self._transition_model = transition_model
        self._rng = rng
        self._stuck_handlers = stuck_handlers
        self._max_stuck_iterations = max_stuck_iterations
        self._termination_policies = termination_policies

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

    # A goal with callables is cached by token and must not be evicted while
    # a thread still needs it: these pin it from start() until the thread
    # stops without an interrupt or is restarted fresh (#131).

    def _thread_pins(self, thread_id: str) -> list[str]:
        with self._lock:
            return self._pinned_by_thread.setdefault(thread_id, [])

    def _release_thread_pins(self, thread_id: str) -> None:
        with self._lock:
            tokens = self._pinned_by_thread.pop(thread_id, [])
        release_goal_tokens(tokens)

    def _adopt_start_pins(self, thread_id: str, fresh: bool, tokens: list[str]) -> None:
        if fresh:
            self._release_thread_pins(thread_id)
        self._thread_pins(thread_id).extend(tokens)

    def _after_thread_run(self, thread_id: str, state: GoapResult) -> None:
        if state.interrupt is None:  # stopped, not paused: its goal is done
            self._release_thread_pins(thread_id)

    def _settle_invoke_pins(
        self,
        compiled: CompiledStateGraph,
        config: RunnableConfig | None,
        state: GoapResult,
        tokens: list[str],
    ) -> None:
        """Hand a paused checkpointed :meth:`invoke` run's goal pins to its thread.

        The run replaced the thread's goal, so the pins the thread held go.
        A run paused on an interrupt keeps its own (``tokens`` is emptied)
        until :meth:`resume` or :meth:`notify` lets it stop.
        """
        thread_id = _root_thread_id(config or {})
        if not compiled.checkpointer or thread_id is None:
            return
        if state.interrupt is None:
            self._release_thread_pins(thread_id)
            return
        self._adopt_start_pins(thread_id, True, list(tokens))
        tokens.clear()

    # ------------------------------------------------------------------
    # Threads: start, wake and answer a run by thread id (issue #96)
    # ------------------------------------------------------------------

    @property
    def compiled(self) -> CompiledStateGraph:
        """The graph compiled once with this object's checkpointer.

        Used by :meth:`start`, :meth:`notify`, :meth:`resume` and
        :meth:`waiting`; an in-memory saver is used when no ``checkpointer``
        was given.
        """
        if self._compiled is None:
            with self._lock:  # two OS threads starting at once compile once
                if self._compiled is None:
                    self._compiled = self.compile(
                        checkpointer=(
                            self._checkpointer
                            if self._checkpointer is not None
                            else InMemorySaver()
                        )
                    )
        return self._compiled

    @staticmethod
    def _thread_config(thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}}

    @staticmethod
    def _pending_interrupt(snapshot: Any) -> dict[str, Any] | None:
        if not snapshot.next:
            return None
        for task in snapshot.tasks:
            for pending in getattr(task, "interrupts", ()):
                return interrupt_payload(pending)
        return None

    def _fresh_initial_state(
        self,
        goal: GoalSpec | MultiGoal | dict[str, Any],
        world_state: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Initial state that resets every channel on an existing thread (#133)."""
        return {
            **self.initial_state(goal, world_state),
            "plan": None,
            "status": "",
            "wall_clock_started_at": None,
            "execution_history": [_HISTORY_RESET_SENTINEL],
        }

    def _checkpoint_id_sync(self, thread_id: str) -> str | None:
        """Latest checkpoint id for *thread_id*, or ``None`` if no checkpoint exists."""
        cp = self.compiled.checkpointer
        if cp is not None and hasattr(cp, "get_tuple"):
            tup = cp.get_tuple(self._thread_config(thread_id))
            if tup is None:
                return None
            return tup.checkpoint.get("id")
        snap = self.compiled.get_state(self._thread_config(thread_id))
        return snap.config.get("configurable", {}).get("checkpoint_id")

    async def _checkpoint_id_async(self, thread_id: str) -> str | None:
        """Async :meth:`_checkpoint_id_sync`."""
        cp = self.compiled.checkpointer
        if cp is not None and hasattr(cp, "aget_tuple"):
            tup = await cp.aget_tuple(self._thread_config(thread_id))
            if tup is None:
                return None
            return tup.checkpoint.get("id")
        snap = await self.compiled.aget_state(self._thread_config(thread_id))
        return snap.config.get("configurable", {}).get("checkpoint_id")

    def _get_known(
        self, thread_id: str
    ) -> tuple[str | None, dict[str, Any] | None, GoapResult] | None:
        with self._lock:
            entry = self._known.get(thread_id)
            if entry is not None:
                self._known.move_to_end(thread_id)
            return entry

    def _forget(self, thread_id: str) -> None:
        with self._lock:
            self._known.pop(thread_id, None)

    def waiting(self, thread_id: str) -> dict[str, Any] | None:
        """What the thread is paused on: its interrupt payload, or ``None``.

        A wait reports ``{"type": "goap_action_wait", "action": name, ...}``,
        an approval ``"goap_action_approval"``, a typed form
        ``"goap_action_form"``.  An ``interrupt()`` an action raised itself is
        returned as is when it is a dict, else under ``"value"``.  ``None``
        means the thread is unknown, finished, or not paused on an interrupt.

        Note:
            Even on a ``_known`` cache hit, this validates the latest
            ``checkpoint_id`` against the checkpointer (one metadata read, no
            state deserialisation) so sibling :class:`GoapGraph` instances
            sharing a checkpointer never serve stale interrupts.  Threads
            evicted from the bounded cache are still served from the
            checkpointer.
        """
        known = self._get_known(thread_id)
        if known is not None:
            cached_cp_id, pending, _ = known
            current_cp_id = self._checkpoint_id_sync(thread_id)
            if cached_cp_id is not None and current_cp_id == cached_cp_id:
                return pending
            self._forget(thread_id)
        return self._pending_interrupt(
            self.compiled.get_state(self._thread_config(thread_id))
        )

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

    async def awaiting(self, thread_id: str) -> dict[str, Any] | None:
        """Async :meth:`waiting`, for checkpointers that are async-only."""
        known = self._get_known(thread_id)
        if known is not None:
            cached_cp_id, pending, _ = known
            current_cp_id = await self._checkpoint_id_async(thread_id)
            if cached_cp_id is not None and current_cp_id == cached_cp_id:
                return pending
            self._forget(thread_id)
        return self._pending_interrupt(
            await self.compiled.aget_state(self._thread_config(thread_id))
        )

    @staticmethod
    def _input_for(kind: str, payload: Any, pending: dict[str, Any] | None) -> Any:
        """The graph input for a queued call, or ``None`` when it has nothing to do.

        A ``"start"`` carries its input.  A ``"notify"`` resumes only a thread
        paused in a wait and a ``"resume"`` only one paused on a question, so
        an event never answers a question and an answer never ends a wait.
        """
        if kind == "start":
            return payload
        if pending is None:
            return None
        is_wait = pending.get("type") == WAIT_INTERRUPT
        if (kind == "notify") != is_wait:
            return None
        if is_wait:
            # Waits ignore the event (they ask the sensors), so it is not
            # sent: LangGraph treats ``Command(resume=None)`` as "no resume
            # value", and a dict whose keys all look like interrupt ids
            # (vacuously, ``{}``) as a map of them, resuming nothing.
            return Command(resume=True)
        return Command(resume=payload)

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
        resolved_goal = self._resolve_goal(goal)
        if not fresh and self._checkpoint_id_sync(thread_id) is not None:
            raise ValueError(
                f"Thread {thread_id!r} already exists; use resume() or notify() "
                f"to continue it, or pass fresh=True to start a clean run."
            )
        tokens: list[str] = []
        with pinning_goals(tokens):
            graph_input = (
                self._fresh_initial_state(resolved_goal, world_state)
                if fresh
                else self.initial_state(resolved_goal, world_state)
            )
        return self._post(thread_id, "start", (graph_input, fresh, tokens), timeout)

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
        return self._post(thread_id, "notify", event, timeout)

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
        watched = _broadcast_keys(keys)
        notified: dict[str, GoapResult | None] = {}
        for thread_id in self._thread_ids_sync():
            if self._may_wake(self.waiting(thread_id), event, watched):
                notified[thread_id] = self.notify(thread_id, event)
        return notified

    def _thread_ids_sync(self) -> list[str]:
        """Every thread with a checkpoint, then any only this object knows of."""
        seen = dict.fromkeys(
            _root_thread_id(tup.config) for tup in self._saver().list(None)
        )
        with self._lock:
            seen.update(dict.fromkeys(self._known))
        return [t for t in seen if t is not None]

    def _saver(self) -> BaseCheckpointSaver:
        """The checkpointer :attr:`compiled` was built with (always a saver)."""
        saver = self.compiled.checkpointer
        if not isinstance(saver, BaseCheckpointSaver):
            raise TypeError(f"the thread API needs a checkpointer, got {saver!r}")
        return saver

    def _may_wake(
        self,
        pending: dict[str, Any] | None,
        event: Any,
        keys: frozenset[str] | None,
    ) -> bool:
        """Whether a thread paused on *pending* is in a wait *event* / *keys* can end."""
        if pending is None or pending.get("type") != WAIT_INTERRUPT:
            return False
        action = self._by_name.get(str(pending.get("action")))
        if action is None or not action.is_wait:
            return False
        if keys is not None and keys.isdisjoint(self._observation.keys(action)):
            return False
        return wait_wakes_on(action, event)

    def resume(
        self, value: Any, *, thread_id: str, timeout: float | None = None
    ) -> GoapResult | None:
        """Answer the question the thread is paused on (an approval, a form).

        A thread that is not paused on a question (it is in a wait, finished,
        or unknown) is left alone and ``None`` is returned.  ``timeout`` is
        as for :meth:`start`.
        """
        return self._post(thread_id, "resume", value, timeout)

    # -- per-thread mailboxes (#145): see langgoap.graph._mailbox ----------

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
        dropped, running = self._mailboxes.cancel(thread_id)
        for call in dropped:
            self._discard(call)
        return len(dropped) + int(running)

    def _take_tokens(self, call: Call) -> list[str]:
        """The goal pins a ``start`` call took, handed over at most once (#131)."""
        if call.kind != "start":
            return []
        tokens: list[str] = call.payload[2]
        with self._lock:
            taken = list(tokens)
            tokens.clear()
        return taken

    def _discard(self, call: Call) -> None:
        """Release the pins of a ``start`` that did not adopt them; idempotent."""
        taken = self._take_tokens(call)
        if taken:
            release_goal_tokens(taken)

    def _start_input(
        self,
        thread_id: str,
        call: Call,
        own: bool,
        exists: bool,
        verb: tuple[str, str, str],
    ) -> Any:
        """The graph input of a ``start``, or ``None`` when it must be skipped.

        A start that runs hands its goal pins to the thread.
        """
        start_input, fresh, _ = call.payload
        if not fresh and exists:
            msg = (
                f"Thread {thread_id!r} already exists; use {verb[0]}() or "
                f"{verb[1]}() to continue it, or pass fresh=True to start a "
                f"clean run."
            )
            self._discard(call)
            if own:
                raise ValueError(msg)
            logger.warning("Skipping queued %s(): %s", verb[2], msg)
            return None
        if fresh:
            self._forget(thread_id)
        self._adopt_start_pins(thread_id, fresh, self._take_tokens(call))
        return start_input

    def _step_sync(self, thread_id: str, call: Call, own: bool) -> GoapResult | None:
        """Run one call; ``None`` when it had nothing to do."""
        kind, payload = call.kind, call.payload
        if kind == "start":
            exists = self._checkpoint_id_sync(thread_id) is not None
            payload = self._start_input(
                thread_id, call, own, exists, ("resume", "notify", "start")
            )
            if payload is None:
                return None
            pending = None
        else:
            pending = self.waiting(thread_id)
        looked, value, cached_state = (
            self._look_sync(thread_id, pending, payload)
            if kind == "notify"
            else (False, None, None)
        )
        if looked and value is None and cached_state is not None:
            return cached_state  # nothing changed: the thread stays as it is
        graph_input = value if looked else self._input_for(kind, payload, pending)
        if graph_input is None:
            return None
        with pinning_goals(self._thread_pins(thread_id)):
            state = self.rehydrate(
                self.compiled.invoke(graph_input, self._thread_config(thread_id))
            )
        self._after_thread_run(thread_id, state)
        cp_id = (
            self._checkpoint_id_sync(thread_id) if state.interrupt is not None else None
        )
        self._remember(thread_id, state, cp_id)
        return state

    async def _step_async(
        self, thread_id: str, call: Call, own: bool
    ) -> GoapResult | None:
        """Async :meth:`_step_sync`."""
        kind, payload = call.kind, call.payload
        if kind == "start":
            exists = (await self._checkpoint_id_async(thread_id)) is not None
            payload = self._start_input(
                thread_id, call, own, exists, ("aresume", "anotify", "astart")
            )
            if payload is None:
                return None
            pending = None
        else:
            pending = await self.awaiting(thread_id)
        looked, value, cached_state = (
            await self._look_async(thread_id, pending, payload)
            if kind == "notify"
            else (False, None, None)
        )
        if looked and value is None and cached_state is not None:
            return cached_state  # nothing changed: the thread stays as it is
        graph_input = value if looked else self._input_for(kind, payload, pending)
        if graph_input is None:
            return None
        with pinning_goals(self._thread_pins(thread_id)):
            state = self.rehydrate(
                await self.compiled.ainvoke(graph_input, self._thread_config(thread_id))
            )
        self._after_thread_run(thread_id, state)
        cp_id = (
            await self._checkpoint_id_async(thread_id)
            if state.interrupt is not None
            else None
        )
        self._remember(thread_id, state, cp_id)
        return state

    def _run_call_sync(
        self, thread_id: str, call: Call, own: bool
    ) -> GoapResult | None:
        """Run one call on a thread whose baton this caller holds."""
        state = self._step_sync(thread_id, call, own)
        if state is not None and self._on_stop is not None:
            self._on_stop(thread_id, state)
        return state

    async def _run_call_async(
        self, thread_id: str, call: Call, own: bool, deadline: float | None
    ) -> GoapResult | None:
        """Async :meth:`_run_call_sync`.

        The whole step (reading the checkpoint, sensing, the run) is a task
        that :meth:`cancel` and the deadline can stop; ``on_stop`` is not.
        """
        loop = asyncio.get_running_loop()
        task = asyncio.ensure_future(self._step_async(thread_id, call, own))
        self._mailboxes.track_run(thread_id, task, loop)
        try:
            if deadline is None:
                state = await task
            else:
                state = await asyncio.wait_for(task, max(deadline - loop.time(), 0))
        except asyncio.TimeoutError:
            if not task.cancelled():
                raise  # the step itself raised it
            await self._after_stopped_run(thread_id, call)
            raise TimeoutError(
                f"Thread {thread_id!r} did not stop within the timeout; its "
                "run was cancelled."
            ) from None
        except asyncio.CancelledError:
            requested = self._mailboxes.untrack_run(thread_id)
            if requested and task.cancelled():
                await self._after_stopped_run(thread_id, call)
                raise ThreadCancelled(thread_id) from None
            raise
        finally:
            self._mailboxes.untrack_run(thread_id)
        if state is not None and self._on_stop is not None:
            stopped = self._on_stop(thread_id, state)
            if inspect.isawaitable(stopped):
                await stopped
        return state

    async def _after_stopped_run(self, thread_id: str, call: Call) -> None:
        """Let go of the goal pins of a run :meth:`cancel` or a timeout stopped.

        A start stopped before it adopted its pins releases them.  A thread
        the stop left without an interrupt to answer can only begin again
        with ``fresh=True``, so, as after any run that stopped without one,
        its pins are released (#131); one still paused keeps them.
        """
        self._discard(call)
        if await self.awaiting(thread_id) is None:
            self._release_thread_pins(thread_id)

    def _drain_sync(self, thread_id: str, first: Call | None) -> GoapResult | None:
        """Run ``first`` (this caller's own call), then the calls queued during runs."""
        result: GoapResult | None = None
        call = first
        try:
            while (
                call is not None
                or (call := self._mailboxes.next_call(thread_id)) is not None
            ):
                state = self._run_call_sync(thread_id, call, call is first)
                if call is first:
                    result = state
                call = None
        except BaseException:
            self._mailboxes.release(thread_id)
            raise
        return result

    async def _drain_async(
        self, thread_id: str, first: Call | None, deadline: float | None
    ) -> GoapResult | None:
        """Async :meth:`_drain_sync`; only this caller's own call has a deadline."""
        result: GoapResult | None = None
        call = first
        try:
            while (
                call is not None
                or (call := self._mailboxes.next_call(thread_id)) is not None
            ):
                own = call is first
                try:
                    state = await self._run_call_async(
                        thread_id, call, own, deadline if own else None
                    )
                except ThreadCancelled:
                    if own:
                        raise
                    state = None  # cancel() also dropped what was queued
                if own:
                    result = state
                call = None
        except BaseException:
            self._mailboxes.release(thread_id)
            raise
        return result

    def _deferred(self, deferred: list[str]) -> Iterator[str]:
        """Threads queued to during this run whose idle mailbox this caller holds.

        ``deferred`` may grow while it is walked: a drained call can queue
        to yet another thread.
        """
        index = 0
        while index < len(deferred):
            thread_id = deferred[index]
            index += 1
            if self._mailboxes.claim_deferred(thread_id):
                yield thread_id

    def _post(
        self, thread_id: str, kind: str, payload: Any, timeout: float | None = None
    ) -> GoapResult | None:
        """Run a call on its thread, waiting for the thread's turn if it is busy.

        Different threads run concurrently, from any OS thread.  A call made
        during a run of this graph (from an action or ``on_stop``) is queued
        and ``None`` returned; the run delivers it afterwards.  If a run
        raises, the error reaches its caller and the next waiting caller on
        the thread gets its turn.  A ``start`` that never runs (withdrawn,
        cancelled, failed) releases its goal pins.
        """
        call, must_wait, context = self._mailboxes.admit(thread_id, kind, payload)
        if call is None:
            return None
        try:
            if must_wait:
                self._mailboxes.wait_turn_sync(thread_id, call, timeout)
            deferred: list[str] = []
            token = DRAINING.set({**(context or {}), id(self): deferred})
            try:
                result = self._drain_sync(thread_id, call)
                for other in self._deferred(deferred):
                    self._drain_sync(other, None)
            finally:
                DRAINING.reset(token)
        finally:
            self._discard(call)
        return result

    async def _apost(
        self, thread_id: str, kind: str, payload: Any, timeout: float | None = None
    ) -> GoapResult | None:
        """Async :meth:`_post`; ``timeout`` covers the wait and the run, which it cancels."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else loop.time() + timeout
        call, must_wait, context = self._mailboxes.admit(thread_id, kind, payload)
        if call is None:
            return None
        try:
            if must_wait:
                await self._mailboxes.wait_turn_async(thread_id, call, timeout)
            self._mailboxes.hold_on(thread_id, loop)
            deferred: list[str] = []
            token = DRAINING.set({**(context or {}), id(self): deferred})
            try:
                result = await self._drain_async(thread_id, call, deadline)
                for other in self._deferred(deferred):
                    self._mailboxes.hold_on(other, loop)
                    await self._drain_async(other, None, None)
            finally:
                DRAINING.reset(token)
        finally:
            self._discard(call)
        return result

    def _remember(
        self,
        thread_id: str,
        state: GoapResult,
        checkpoint_id: str | None = None,
    ) -> None:
        """Keep what the thread is paused on and its state; forget a finished thread."""
        pending = state.interrupt
        with self._lock:
            if pending is None:
                self._known.pop(thread_id, None)
                return
            self._known[thread_id] = (checkpoint_id, pending, state)
            self._known.move_to_end(thread_id)
            while len(self._known) > self._max_known_threads:
                self._known.popitem(last=False)

    def _wait_to_look_at(
        self, thread_id: str, pending: dict[str, Any] | None
    ) -> tuple[ActionSpec, GoapResult] | None:
        """The wait action and the last state of a known thread paused in a wait."""
        known = self._get_known(thread_id)
        if known is None or pending is None or pending.get("type") != WAIT_INTERRUPT:
            return None
        action = self._by_name.get(str(pending.get("action")))
        if action is None or not action.is_wait:
            return None
        return action, known[2]

    @staticmethod
    def _looked(
        base: dict[str, Any],
        world_state: dict[str, Any],
        sensed: dict[str, Any],
        fresh: Any,
    ) -> Any:
        """``None`` when nothing moved, else the resume value that carries the outcome.

        Only what ``on_resume`` changed travels, so a value the wait's ``execute``
        returned on the replay is kept underneath it.
        """
        updates = {
            k: v for k, v in world_state.items() if k not in base or base[k] != v
        }
        removed = [k for k in base if k not in world_state]
        if fresh is None and not updates and not removed:
            return None
        return Command(
            resume={
                PRESENSED: {"updates": updates, "removed": removed, "sensed": sensed}
            }
        )

    def _look_sync(
        self, thread_id: str, pending: dict[str, Any] | None, event: Any = None
    ) -> tuple[bool, Any, GoapResult | None]:
        """Look before waking: ``(looked, value, cached_state)``.

        ``looked`` is False when the thread is not a known wait (the caller falls
        back to a plain resume).  Otherwise ``value`` is ``None`` when nothing
        changed, so the graph need not run, or the resume value to run it with.
        An event the wait does not listen to changes nothing without a look (#122).
        """
        found = self._wait_to_look_at(thread_id, pending)
        if found is None:
            return False, None, None
        action, state = found
        if not wait_wakes_on(action, event):
            return True, None, state
        base = state["world_state"]
        world_state = dict(base)
        sensed = self._observation.look_sync(action, world_state)
        fresh = self._observation.changed(action, world_state, sensed)
        return True, self._looked(base, world_state, sensed, fresh), state

    async def _look_async(
        self, thread_id: str, pending: dict[str, Any] | None, event: Any = None
    ) -> tuple[bool, Any, GoapResult | None]:
        """Async :meth:`_look_sync`."""
        found = self._wait_to_look_at(thread_id, pending)
        if found is None:
            return False, None, None
        action, state = found
        if not wait_wakes_on(action, event):
            return True, None, state
        base = state["world_state"]
        world_state = dict(base)
        sensed = await self._observation.look_async(action, world_state)
        fresh = self._observation.changed(action, world_state, sensed)
        return True, self._looked(base, world_state, sensed, fresh), state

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
        resolved_goal = self._resolve_goal(goal)
        if not fresh and (await self._checkpoint_id_async(thread_id)) is not None:
            raise ValueError(
                f"Thread {thread_id!r} already exists; use aresume() or anotify() "
                f"to continue it, or pass fresh=True to start a clean run."
            )
        tokens: list[str] = []
        with pinning_goals(tokens):
            graph_input = (
                self._fresh_initial_state(resolved_goal, world_state)
                if fresh
                else self.initial_state(resolved_goal, world_state)
            )
        return await self._apost(
            thread_id, "start", (graph_input, fresh, tokens), timeout
        )

    async def anotify(
        self, thread_id: str, event: Any = None, *, timeout: float | None = None
    ) -> GoapResult | None:
        """Async :meth:`notify`; ``timeout`` is as for :meth:`astart`."""
        return await self._apost(thread_id, "notify", event, timeout)

    async def anotify_all(
        self, event: Any = None, *, keys: Iterable[str] | None = None
    ) -> dict[str, GoapResult | None]:
        """Async :meth:`notify_all`."""
        watched = _broadcast_keys(keys)
        notified: dict[str, GoapResult | None] = {}
        for thread_id in await self._thread_ids_async():
            if self._may_wake(await self.awaiting(thread_id), event, watched):
                notified[thread_id] = await self.anotify(thread_id, event)
        return notified

    async def _thread_ids_async(self) -> list[str]:
        """Async :meth:`_thread_ids_sync`."""
        seen = dict.fromkeys(
            [_root_thread_id(tup.config) async for tup in self._saver().alist(None)]
        )
        with self._lock:
            seen.update(dict.fromkeys(self._known))
        return [t for t in seen if t is not None]

    async def aresume(
        self, value: Any, *, thread_id: str, timeout: float | None = None
    ) -> GoapResult | None:
        """Async :meth:`resume`; ``timeout`` is as for :meth:`astart`."""
        return await self._apost(thread_id, "resume", value, timeout)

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
