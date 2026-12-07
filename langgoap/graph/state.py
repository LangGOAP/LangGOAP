"""State types for GOAP execution.

:class:`GoapState` is the typed view (``GoalSpec`` / ``Plan`` /
``ActionResult`` objects) that nodes and ``GoapGraph.invoke`` work with;
:class:`GoapStateChannels` is the LangGraph schema the graph is built
from.  The channels hold **JSON-native** values only:
dicts, lists, strings, numbers, booleans and ``None``.  LangGraph hands
every channel value and every node write to the checkpointer's
serializer, so a JSON-native state is what lets *any*
``BaseCheckpointSaver`` and *any* ``SerializerProtocol`` persist a GOAP
run without LangGOAP-specific plumbing.

Typed objects live at the edges:

* :meth:`GoapGraph.invoke <langgoap.graph.builder.GoapGraph.invoke>` takes
  a :class:`~langgoap.goals.GoalSpec` / :class:`~langgoap.goals.MultiGoal`
  and returns a *rehydrated* state whose ``goal``, ``plan`` and
  ``execution_history`` are typed objects again.
* The planner, executor and observer nodes rehydrate on entry and
  serialise on exit (:func:`rehydrate_state` / :func:`serialize_updates`),
  so strategies, tracers, guards and stuck handlers keep working with
  :class:`~langgoap.planner.types.Plan` and friends.
* Code that drives a compiled graph directly (``compiled.invoke``,
  ``get_state``) sees the raw JSON state and can call
  :func:`rehydrate_state` (or ``GoapGraph.rehydrate``) to get objects.

The ``goal`` and ``execution_history`` channels carry reducers that
accept typed objects and store their JSON form, so passing a ``GoalSpec``
straight into ``compiled.invoke`` keeps working when no checkpointer is
attached.  With a checkpointer LangGraph serialises the *input* before any
reducer runs, so build the input with
:meth:`GoapGraph.initial_state <langgoap.graph.builder.GoapGraph.initial_state>`
or ``goal.to_dict()`` in that case.

Callables cannot be serialised.  Actions are rebound by name from the
compile-time action list, so their callables are never read from a
checkpoint.  A goal's callable ``value`` and its ``metrics`` expressions
are found this way instead (#131):

* :func:`goal_to_state` keeps the goal object in a process-local cache and
  tags the JSON with a token.  A goal a ``GoapGraph`` run uses is *pinned*
  for as long as the run needs it (an ``invoke`` call, a thread until it
  stops) and is never evicted; other entries are evicted least recently
  read first, past a bound, so a run that is still reading its goal keeps
  it.
* On a miss, the graph's own ``goal=`` is rebound when its declarative
  form matches, as actions are rebound by name.  This is what a run
  resumed in another process gets.
* A node that still cannot find the goal raises
  :class:`GoalUnavailableError`: planning on with ``value=1.0`` and no
  metrics would silently change the run.  Readers outside the graph
  (``GoapResult``, :func:`rehydrate_state`) get the declarative goal with
  a warning.
"""

from __future__ import annotations

import copy
import logging
import sys
import threading
import uuid
from collections import Counter, OrderedDict, deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Annotated, Any, cast, get_type_hints

from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.base import BaseCheckpointSaver
from typing_extensions import TypedDict

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec, MultiGoal, goal_from_dict
from langgoap.planner.types import Plan
from langgoap.types import FailureKind

logger = logging.getLogger("langgoap.graph.state")


@dataclass
class ActionResult:
    """Result of executing a single GOAP action.

    Attributes:
        action_name: Name of the action that was executed.
        success: Whether the action completed successfully.
        state_before: World state before execution.
        state_after: World state after execution.
        error: Error message if the action failed.
        cost: The action's cost evaluated on the full pre-state at execution
            time (``None`` for failures and for records written before
            0.2.0).  Recorded by the executor so realised-cost accounting
            does not depend on the stored snapshots, which
            ``GoapGraph(history_state="delta")`` compacts (issue #74).
        failure_kind: Why a failed action failed (:class:`~langgoap.FailureKind`),
            ``None`` for a success (#137).  A failure record written before
            the field existed gets the kind its error text implies.
        duration_ms: How long the action's ``execute`` / ``aexecute`` ran,
            in milliseconds, measured by the executor (#233): every QoS try
            of this record summed, a failed try included, but never the
            back-off between tries, the guards, an approval's wait for the
            operator or the sensing that settles the effects.  For a wait it
            is the prepare step (its ``execute``), not the pause.  ``None``
            when nothing ran in the step that wrote the record: a guard
            block or a denial, an interrupted attempt reconciled as done, a
            wait whose prepare step ran in an earlier step (a resume that
            changed nothing sends it back to its step), and records written
            before the field
            existed.  Recorded with the record, so it survives checkpoints
            and a resume in another process.  Not compared: two records of
            the same outcome are equal however long they took.
        effect_keys: The state keys the action declares it sets
            (``ActionSpec.effect_key_set()``, sorted), written by the
            executor so a reader of the record alone knows which of
            ``state_after``'s keys are the action's outcome:
            :class:`~langgoap.calibration.CalibrationTracer` reads it, so an
            attempt resumed in a process that never saw the action start
            still records its outcome (#233).  ``None`` on records written
            before the field existed or built by hand; not compared.
        llm_usage: The model calls made while the action ran, by role
            (``{role: {"calls", "tokens", "cost_usd"}}``), as every
            :class:`~langgoap.callbacks.CostAccumulator` involved counted
            them: every QoS try of this record summed, a failed try
            included.  The role is the action's ``metadata["llm_role"]``
            unless a call says otherwise.  ``None`` when the action made no
            counted call, and on records written before the field existed;
            not compared.
    """

    action_name: str
    success: bool
    state_before: dict[str, Any] = field(default_factory=dict)
    state_after: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    cost: float | None = None
    failure_kind: FailureKind | None = None
    duration_ms: float | None = field(default=None, compare=False)
    effect_keys: tuple[str, ...] | None = field(default=None, compare=False)
    llm_usage: dict[str, dict[str, Any]] | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if self.effect_keys is not None:
            # JSON turns the tuple into a list; keep the declared type.
            self.effect_keys = tuple(self.effect_keys)
        if self.failure_kind is not None:
            self.failure_kind = FailureKind(self.failure_kind)
        elif not self.success:
            self.failure_kind = _legacy_failure_kind(self.error)

    def to_dict(self) -> dict[str, Any]:
        """Serialise to the JSON-native form stored in ``execution_history``."""
        return {
            "action_name": self.action_name,
            "success": self.success,
            "state_before": dict(self.state_before),
            "state_after": dict(self.state_after),
            "error": self.error,
            "cost": self.cost,
            "failure_kind": (
                self.failure_kind.value if self.failure_kind is not None else None
            ),
            "duration_ms": self.duration_ms,
            "effect_keys": (
                list(self.effect_keys) if self.effect_keys is not None else None
            ),
            "llm_usage": (
                {role: dict(v) for role, v in self.llm_usage.items()}
                if self.llm_usage is not None
                else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionResult:
        """Reconstruct from the dict produced by :meth:`to_dict`."""
        return cls(
            action_name=data["action_name"],
            success=bool(data["success"]),
            state_before=dict(data.get("state_before") or {}),
            state_after=dict(data.get("state_after") or {}),
            error=data.get("error"),
            cost=data.get("cost"),
            failure_kind=data.get("failure_kind"),
            duration_ms=data.get("duration_ms"),
            effect_keys=data.get("effect_keys"),
            llm_usage=data.get("llm_usage"),
        )


#: Error-text prefixes the executor wrote before ``failure_kind`` existed; kept
#: in the text for people, read only to type records from older checkpoints.
GUARD_BLOCKED_ERROR_PREFIX = "guard_blocked"
HUMAN_APPROVAL_DENIED_ERROR_PREFIX = "human_approval_denied"


def _legacy_failure_kind(error: str | None) -> FailureKind:
    text = error or ""
    if text.startswith(HUMAN_APPROVAL_DENIED_ERROR_PREFIX):
        return FailureKind.HUMAN_DENIED
    if text.startswith(GUARD_BLOCKED_ERROR_PREFIX):
        return FailureKind.GUARD_DENIED
    if text.startswith("Effect validation failed: execute() returned a dict"):
        return FailureKind.CONTRACT_VIOLATION
    if text.startswith("Effect validation failed"):
        return FailureKind.REJECTED
    return FailureKind.TRANSIENT


def _as_action_result(entry: Any) -> ActionResult:
    if isinstance(entry, ActionResult):
        return entry
    if isinstance(entry, Mapping):
        return ActionResult.from_dict(entry)
    raise TypeError(
        f"execution_history entries must be ActionResult or dict, got "
        f"{type(entry).__name__}"
    )


def successful_action_names(result: Mapping[str, Any]) -> list[str]:
    """Return names of successfully executed actions from a GOAP result.

    Accepts both the typed state returned by ``GoapGraph.invoke`` and the
    raw JSON state of a compiled graph.  Replaces the common pattern::

        [h.action_name for h in result["execution_history"] if h.success]

    Args:
        result: A :class:`GoapState` (or compatible dict) containing an
            ``execution_history`` key.

    Returns:
        List of action names that completed successfully, in execution order.
    """
    history = [_as_action_result(h) for h in result.get("execution_history", [])]
    return [h.action_name for h in history if h.success]


# ---------------------------------------------------------------------------
# Goal codec with a process-local registry for callable fields
# ---------------------------------------------------------------------------

_LIVE_KEY = "_live"
#: Unpinned goals kept past this many are evicted, least recently read first.
_LIVE_GOALS_MAX = 1024
_LIVE_GOALS: OrderedDict[str, GoalSpec | MultiGoal] = OrderedDict()
#: How many open pins hold each token; a pinned goal is never evicted.
_PINNED: Counter[str] = Counter()
_LIVE_LOCK = threading.Lock()
#: Releases queued without the lock by :func:`defer_release_goal_tokens`.  A
#: garbage-collection finalizer can run at any allocation, including inside a
#: ``with _LIVE_LOCK`` block on the same thread, so it must never take the
#: (non-reentrant) lock; whoever holds the lock next applies the queue.
_DEFERRED_RELEASES: deque[str] = deque()
#: Where :func:`goal_to_state` records the tokens it issues while a run's
#: pin scope is open (see :func:`pinning_goals`).  Nodes run in a copy of
#: the caller's context, so a goal a node writes mid-run is pinned too.
_PIN_SCOPE: ContextVar[list[str] | None] = ContextVar(
    "langgoap_goal_pin_scope", default=None
)


class GoalUnavailableError(RuntimeError):
    """A run's goal has a callable ``value`` or ``metrics`` that cannot be found.

    Raised by a graph node when the goal in the state carries a token for a
    goal object this process no longer holds and the graph has no ``goal=``
    with the same declarative form to rebind (#131).  Continuing with
    ``value=1.0`` and no metrics would silently change the run.
    """


def _evict_unpinned() -> None:
    """Drop the least recently read unpinned goals past the bound.  Hold the lock."""
    excess = len(_LIVE_GOALS) - len(_PINNED) - _LIVE_GOALS_MAX
    if excess <= 0:
        return
    victims: list[str] = []
    for token in _LIVE_GOALS:  # oldest read first
        if token not in _PINNED:
            victims.append(token)
            if len(victims) == excess:
                break
    for token in victims:
        del _LIVE_GOALS[token]


def _unpin(token: str) -> None:
    """Drop one pin of *token*.  Hold the lock."""
    if _PINNED[token] <= 1:
        _PINNED.pop(token, None)
    else:
        _PINNED[token] -= 1


def _apply_deferred_releases() -> None:
    """Apply the releases finalizers queued, then evict.  Hold the lock."""
    released = False
    while _DEFERRED_RELEASES:
        try:
            token = _DEFERRED_RELEASES.popleft()
        except IndexError:  # drained concurrently
            break
        _unpin(token)
        released = True
    if released:
        _evict_unpinned()


def release_goal_tokens(tokens: Iterable[str]) -> None:
    """Undo the pins :func:`pinning_goals` took for *tokens*."""
    with _LIVE_LOCK:
        _apply_deferred_releases()
        for token in tokens:
            _unpin(token)
        _evict_unpinned()


def defer_release_goal_tokens(tokens: Iterable[str]) -> None:
    """Queue :func:`release_goal_tokens` without taking the lock.

    For finalizers: they run wherever collection happens, possibly while this
    thread already holds the lock.  The next holder of the lock applies them.
    """
    _DEFERRED_RELEASES.extend(tokens)


@contextmanager
def pinning_goals(tokens: list[str]) -> Iterator[list[str]]:
    """Pin every goal :func:`goal_to_state` registers in this context into *tokens*.

    The pins outlive the block: the caller releases them with
    :func:`release_goal_tokens` when the run no longer needs its goal.
    """
    reset = _PIN_SCOPE.set(tokens)
    try:
        yield tokens
    finally:
        _PIN_SCOPE.reset(reset)


def _goal_has_callables(goal: GoalSpec | MultiGoal) -> bool:
    if isinstance(goal, MultiGoal):
        return any(_goal_has_callables(g) for g in goal.goals)
    return callable(goal.value) or bool(goal.metrics)


def goal_to_state(
    goal: GoalSpec | MultiGoal | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    """Return the JSON-native form of *goal* for the ``goal`` channel.

    A goal that carries callables (a callable ``value`` or any ``metrics``)
    is additionally kept in a process-local registry and tagged with a
    token so :func:`goal_from_state` can hand the original object back
    within this process.  Inside :func:`pinning_goals` the token is pinned.

    A serialised goal (tagged with ``kind``, or an untagged pre-0.2 dict
    with ``conditions`` or ``goals``) passes through unchanged.  Any other
    dict is goal *conditions*, as at every other entry point (#192): without
    this, ``initial_state({"charged": True})`` read as an empty goal that
    was achieved at once.  A condition key literally named ``kind``,
    ``conditions`` or ``goals`` needs an explicit ``GoalSpec``.
    """
    if goal is None:
        return None
    if isinstance(goal, (GoalSpec, MultiGoal)):
        data = goal.to_dict()
        if _goal_has_callables(goal):
            token = uuid.uuid4().hex
            scope = _PIN_SCOPE.get()
            with _LIVE_LOCK:
                _apply_deferred_releases()
                _LIVE_GOALS[token] = goal
                if scope is not None:
                    _PINNED[token] += 1
                    scope.append(token)
                _evict_unpinned()
            data[_LIVE_KEY] = token
        return data
    if isinstance(goal, Mapping):
        if not goal or not _SERIALISED_GOAL_KEYS.isdisjoint(goal):
            return dict(goal)
        return GoalSpec(conditions=dict(goal)).to_dict()
    raise TypeError(
        f"goal must be a GoalSpec, MultiGoal or dict, got {type(goal).__name__}"
    )


#: Keys that mark a dict as a serialised goal rather than goal conditions:
#: the ``kind`` tag every ``to_dict`` writes, and the ``conditions`` /
#: ``goals`` keys an untagged pre-0.2 goal is read by.
_SERIALISED_GOAL_KEYS = frozenset({"kind", "conditions", "goals"})


def goal_from_state(
    data: Any,
    *,
    goals: Iterable[GoalSpec | MultiGoal] = (),
    strict: bool = False,
) -> GoalSpec | MultiGoal | None:
    """Rebuild the typed goal from the ``goal`` channel value.

    Returns ``None`` for ``None`` and for the empty dict LangGraph uses as
    the channel's initial value.  Typed objects pass through.  When the
    dict carries a registry token (see :func:`goal_to_state`), the
    original object is returned so callable ``value`` / ``metrics`` are
    intact.  On a miss, the first of *goals* (a graph's own goals) with the
    same declarative form is returned.  Failing that, *strict* raises
    :class:`GoalUnavailableError`; otherwise the declarative goal is
    rebuilt (``value=1.0``, no metrics) and a warning is logged.
    """
    if data is None or isinstance(data, (GoalSpec, MultiGoal)):
        return data
    if not data:
        return None
    token = data.get(_LIVE_KEY)
    if token is None:
        return goal_from_dict(data)
    with _LIVE_LOCK:
        _apply_deferred_releases()
        live = _LIVE_GOALS.get(token)
        if live is not None:
            _LIVE_GOALS.move_to_end(token)  # read: a run in flight keeps it
    if live is not None:
        return live
    declared = {k: v for k, v in data.items() if k != _LIVE_KEY}
    for goal in goals:
        if goal.to_dict() == declared:
            return goal
    if strict:
        raise GoalUnavailableError(
            "The run's goal has a callable `value` or `metrics`, and this "
            "process no longer holds the goal object: they are Python objects "
            "and are not checkpointed. Run the goal through a GoapGraph "
            "(invoke, or the thread API, which keep it until the run ends), or "
            "give the graph the same goal as GoapGraph(goal=...) so it can be "
            "rebound."
        )
    logger.warning(
        "Goal callables could not be restored from the checkpoint: metric "
        "expressions and a callable `value` are Python objects and are not "
        "persisted. Continuing with the declarative goal only (metrics "
        "ignored, value=1.0)."
    )
    return goal_from_dict(data)


# ---------------------------------------------------------------------------
# Plan / history codecs
# ---------------------------------------------------------------------------

ActionsLike = Mapping[str, ActionSpec] | Iterable[ActionSpec] | None


def plan_to_state(plan: Plan | Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Return the JSON-native form of *plan* for the ``plan`` channel."""
    if plan is None:
        return None
    if isinstance(plan, Plan):
        return plan.to_dict()
    if isinstance(plan, Mapping):
        return dict(plan)
    raise TypeError(f"plan must be a Plan or dict, got {type(plan).__name__}")


def plan_from_state(data: Any, actions: ActionsLike = None) -> Plan | None:
    """Rebuild a :class:`~langgoap.planner.types.Plan` from the channel value.

    *actions* is the live action list used to rebind callables by name.
    """
    if data is None or isinstance(data, Plan):
        return data
    if not data:
        return None
    return Plan.from_dict(data, actions=actions)


def history_to_state(entries: Iterable[Any]) -> list[dict[str, Any]]:
    """Return the JSON-native form of ``execution_history`` entries."""
    return [_as_action_result(e).to_dict() for e in entries]


class LazyHistory(Sequence[ActionResult]):
    """``execution_history`` rebuilt from the channel, one entry at a time, when read.

    Every node rehydrates the state; rebuilding every :class:`ActionResult` on
    every node made a run quadratic in its length.  Reads index, iterate, slice,
    reverse, compare and concatenate like the list this stands in for.
    """

    __slots__ = ("_raw", "_built")

    def __init__(self, raw: Iterable[Any]) -> None:
        self._raw = tuple(raw)
        self._built: list[ActionResult | None] = [None] * len(self._raw)

    def _at(self, index: int) -> ActionResult:
        entry = self._built[index]
        if entry is None:
            entry = _as_action_result(self._raw[index])
            self._built[index] = entry
        return entry

    def __len__(self) -> int:
        return len(self._raw)

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return [self._at(i) for i in range(*index.indices(len(self._raw)))]
        if index < 0:
            index += len(self._raw)
        if not 0 <= index < len(self._raw):
            raise IndexError("execution_history index out of range")
        return self._at(index)

    def __iter__(self) -> Iterator[ActionResult]:
        return (self._at(i) for i in range(len(self._raw)))

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (LazyHistory, list, tuple)):
            return list(self) == list(other)
        return NotImplemented

    def __hash__(self) -> int:  # pragma: no cover - histories are never hashed
        return hash(tuple(self))

    def __add__(self, other: Any) -> list[ActionResult]:
        return list(self) + list(other)

    def __radd__(self, other: Any) -> list[ActionResult]:
        return list(other) + list(self)

    def __repr__(self) -> str:
        return f"LazyHistory({len(self._raw)} entries)"


def history_from_state(entries: Iterable[Any]) -> LazyHistory:
    """Rebuild :class:`ActionResult` objects from ``execution_history``, lazily."""
    if isinstance(entries, LazyHistory):
        return entries
    return LazyHistory(entries)


#: Default value of every bookkeeping channel.  LangGraph returns only the
#: channels a run wrote to, so without these a happy-path result had no
#: ``blacklisted_actions`` key precisely because nothing had gone wrong.
#: :meth:`GoapGraph.initial_state <langgoap.graph.builder.GoapGraph.initial_state>`
#: seeds them, the planner fills any that are missing on its first pass (for
#: inputs built by hand), and :func:`rehydrate_state` fills them on the way
#: out.  ``goal``, ``world_state``, ``plan``, ``status`` and
#: ``wall_clock_started_at`` are owned by the caller or the planner and have
#: no default.  Read-only: use :func:`state_defaults` for fresh copies.
STATE_DEFAULTS: Mapping[str, Any] = {
    "current_step": 0,
    "execution_history": [],
    "replan_count": 0,
    "failure_replan_count": 0,
    "replan_reason": None,
    "replan_kind": None,
    "replan_counts_by_kind": {},
    "blacklisted_actions": [],
    "action_failure_counts": {},
    "current_subgoal_index": 0,
    "skipped_subgoals": [],
    "no_plan_explanation": None,
    "reflection_context": [],
    "prepared_wait": None,
    "compensation": None,
    "plan_log": [],
}


def state_defaults() -> dict[str, Any]:
    """Return fresh copies of :data:`STATE_DEFAULTS` (no shared mutables)."""
    return {key: copy.deepcopy(value) for key, value in STATE_DEFAULTS.items()}


def rehydrate_state(
    state: Mapping[str, Any],
    actions: ActionsLike = None,
    *,
    goals: Iterable[GoalSpec | MultiGoal] = (),
    strict: bool = False,
) -> GoapState:
    """Return a copy of *state* with typed ``goal``, ``plan`` and history.

    Bookkeeping keys that are absent are filled from
    :data:`STATE_DEFAULTS`; ``goal``, ``world_state``, ``plan`` and
    ``status`` stay absent when absent.  Keys already holding typed objects
    pass through.  *actions* is the live action list (or ``name -> spec``
    mapping) used to rebind plan actions; *goals* and *strict* are passed
    to :func:`goal_from_state`.
    """
    out: dict[str, Any] = dict(state)
    if "goal" in out:
        out["goal"] = goal_from_state(out["goal"], goals=goals, strict=strict)
    if "plan" in out:
        out["plan"] = plan_from_state(out["plan"], actions)
    if "execution_history" in out:
        out["execution_history"] = history_from_state(out["execution_history"] or [])
    if (
        "failure_replan_count" not in out
        and "replan_counts_by_kind" not in out
        and out.get("replan_count", 0)
    ):
        # Legacy checkpoint or hand-built state dict that predates
        # ``failure_replan_count``: preserve its replan count as failure-driven.
        out["failure_replan_count"] = out["replan_count"]
    for key, default in state_defaults().items():
        out.setdefault(key, default)
    return cast(GoapState, out)


def serialize_updates(updates: Mapping[str, Any]) -> dict[str, Any]:
    """Return a copy of a node's update dict with JSON-native channel values.

    Inverse of :func:`rehydrate_state` for the keys a node may write with
    typed objects: ``goal``, ``plan`` and ``execution_history``.
    """
    out: dict[str, Any] = dict(updates)
    if "goal" in out:
        out["goal"] = goal_to_state(out["goal"])
    if "plan" in out:
        out["plan"] = plan_to_state(out["plan"])
    if "execution_history" in out:
        out["execution_history"] = history_to_state(out["execution_history"] or [])
    return out


# ---------------------------------------------------------------------------
# Channel reducers
# ---------------------------------------------------------------------------


def _goal_channel(existing: Any, new: Any) -> dict[str, Any] | None:
    """Last-value reducer that stores the JSON form of whatever was written."""
    return goal_to_state(new)


# Consumed by ``_history_channel`` during input reduction; never persisted in checkpoints.
_HISTORY_RESET_SENTINEL: dict[str, bool] = {"__reset__": True}


def _history_channel(existing: Any, new: Any) -> list[dict[str, Any]]:
    """Append-only reducer that stores every entry in its JSON form.

    A leading ``{"__reset__": True}`` marker (written by
    ``GoapGraph.start(..., fresh=True)``) discards prior entries so a fresh
    run on an existing thread starts with an empty history (#133).
    """
    items = list(new or [])
    if items and isinstance(items[0], Mapping) and items[0].get("__reset__") is True:
        return history_to_state(items[1:])
    return list(existing or []) + history_to_state(items)


def _history_batch(existing: Any, writes: Sequence[Any]) -> list[dict[str, Any]]:
    """:func:`_history_channel` folded over a batch of writes, in order.

    The batch form :class:`~langgraph.channels.delta.DeltaChannel` needs.
    A fold is batching-invariant (``f(f(s, xs), ys) == f(s, xs + ys)``),
    which is what lets LangGraph replay checkpointed writes in larger
    batches than they were written.
    """
    value: list[dict[str, Any]] = list(existing or [])
    for write in writes:
        value = _history_channel(value, write)
    return value


# Checkpoints store only the entries each step appended, plus a full snapshot
# every ``snapshot_frequency`` updates, instead of the whole history at every
# step: storage grows linearly with the run, not quadratically (issue #142).
# Threads checkpointed before keep working: a plain stored list is read as
# the starting value.  Savers that keep only the latest checkpoint get the
# plain reducer instead (:func:`channels_for`).
_HISTORY_CHANNEL = DeltaChannel(_history_batch, list, snapshot_frequency=50)


class GoapState(TypedDict, total=False):
    """The GOAP execution state as Python objects.

    This is what :meth:`GoapGraph.invoke <langgoap.graph.builder.GoapGraph.invoke>`
    and :func:`rehydrate_state` return and what the planner / executor /
    observer nodes, stuck handlers and termination policies work with.
    LangGraph itself stores the JSON-native form described by
    :class:`GoapStateChannels`; the two differ only in the ``goal``,
    ``plan`` and ``execution_history`` keys.

    Keys
    ----
    ``world_state``
        Current world state as a flat dictionary.
    ``goal``
        The goal to achieve: a :class:`~langgoap.goals.GoalSpec` or a
        :class:`~langgoap.goals.MultiGoal` wrapping several sub-goals.
    ``plan``
        The current :class:`~langgoap.planner.types.Plan`, or ``None``
        when the planner found none (set by the planner node).
    ``current_step``
        Index of the next action to execute.
    ``execution_history``
        Append-only log of :class:`ActionResult` records.
    ``replan_count``
        Total number of replans (all :class:`~langgoap.types.ReplanKind`
        values combined, including ``scheduled`` and ``favourable_deviation``)
        for the current (sub-)goal.  ``GoalPolicy.max_replans`` is enforced
        against ``failure_replan_count``, not this total.  Reset to zero when
        a :class:`~langgoap.goals.MultiGoal` advances between sequential
        sub-goals.
    ``failure_replan_count``
        Number of failure-driven replans (``failure``, ``blacklist``,
        ``denied``, ``unfavourable_deviation``, ``plan_exhausted``) for the
        current (sub-)goal.  This is the counter enforced against
        ``GoalPolicy.max_replans``.  Reset to zero on sequential
        :class:`~langgoap.goals.MultiGoal` advance.
    ``replan_reason``
        Why the last replan (or replan-limit stop) was triggered. One of
        ``"action_failed"``, ``"state_deviation"``,
        ``"every_action_replan"``, ``"plan_exhausted"``,
        ``"max_replans_exceeded (<cap>)"``,
        ``"max_favourable_replans_exceeded (<cap>)"``, or
        ``"subgoal_achieved"`` (only emitted when a
        :class:`~langgoap.goals.MultiGoal` advances between sequential
        sub-goals).
    ``replan_kind``
        Structured :class:`~langgoap.types.ReplanKind` value (string) for the
        most recent replan, or ``None`` before any replan has occurred.
    ``replan_counts_by_kind``
        Per-kind replan counters mapping :class:`~langgoap.types.ReplanKind`
        string values to counts for the current (sub-)goal.  Reset to ``{}``
        on sequential :class:`~langgoap.goals.MultiGoal` advance.
    ``status``
        Current execution status.
    ``blacklisted_actions``
        Action names the planner must skip.
    ``action_failure_counts``
        Per-action cumulative failure counts.
    ``current_subgoal_index``
        When ``goal`` is a :class:`~langgoap.goals.MultiGoal` running in
        ``sequential`` mode, the 0-based index of the sub-goal being
        worked on.  Defaults to 0.
    ``skipped_subgoals``
        Indices of sequential :class:`~langgoap.goals.MultiGoal` sub-goals
        the planner skipped because they could not be planned
        (``MultiGoal(on_infeasible="skip")``).  Absent or empty otherwise;
        when non-empty the run finishes with ``status="partial"``.
    ``prepared_wait``
        The name of the wait (:meth:`ActionSpec.wait
        <langgoap.actions.ActionSpec.wait>`) at ``current_step`` that has run
        its ``execute`` and paused at least once, so the executor does not
        prepare it again when a resume that changed nothing sends it back to
        the same step; ``None`` otherwise.  Cleared when the wait ends and
        by every new plan.
    ``compensation``
        Set while the run compensates (issue #143): ``goal`` (the original
        goal, serialised), ``status`` and ``reason`` (how it was lost),
        ``allowed`` (the compensating actions the planner may use, or
        ``None`` under ``compensate_with="any"``) and ``explanation`` (the
        original ``no_plan_explanation``).  ``None`` otherwise.
    ``no_plan_explanation``
        Serialised :class:`~langgoap.planner.explain.NoPlanExplanation`
        (via ``.to_dict()``) produced when A* returns ``None``.  ``None``
        when a plan was found.  Use
        :meth:`~langgoap.planner.explain.NoPlanExplanation.from_dict` to
        reconstruct the object.
    ``reflection_context``
        Ordered list of verbal reflection summaries produced by
        :class:`~langgoap.reflexion.ReflexionTracer` after action failures.
        Each entry is a human-readable string of the form
        ``"[action_name] reflection → suggestion"``.  Set by the planner
        node on each planning round so downstream LLM-evaluated conditions
        can read them without coupling directly to the tracer.
    ``wall_clock_started_at``
        Epoch timestamp (``time.time()``) set by the planner on its first
        invocation; consulted by wall-clock termination policies.  Epoch
        seconds stay meaningful after a checkpoint resume in another
        process.
    """

    world_state: dict[str, Any]
    goal: GoalSpec | MultiGoal | None
    plan: Plan | None
    current_step: int
    execution_history: Sequence[ActionResult]
    replan_count: int
    failure_replan_count: int
    replan_reason: str | None
    replan_kind: str | None
    replan_counts_by_kind: dict[str, int]
    status: str
    blacklisted_actions: list[str]
    action_failure_counts: dict[str, int]
    current_subgoal_index: int
    skipped_subgoals: list[int]
    no_plan_explanation: dict[str, Any] | None
    reflection_context: list[str]
    wall_clock_started_at: float | None
    prepared_wait: str | None
    compensation: dict[str, Any] | None
    plan_log: list[dict[str, Any]]


def interrupt_payload(pending: Any) -> dict[str, Any]:
    """A pending interrupt's payload as a dict.

    A mapping payload (an approval, a form, a wait) is returned as is; any
    other value an action passed to ``interrupt()`` is returned under
    ``"value"`` with ``"type": "interrupt"``.
    """
    value = getattr(pending, "value", pending)
    if isinstance(value, Mapping):
        return dict(value)
    return {"type": "interrupt", "value": value}


def plan_log_entry(
    plan: Any, *, kind: str | None, reason: str | None, at_step: int
) -> dict[str, Any]:
    """The compact, JSON-native record of one plan kept in ``plan_log``."""
    return {
        "actions": list(plan.action_names),
        "cost": float(plan.total_cost),
        "kind": kind,
        "reason": reason,
        "at_step": at_step,
    }


def _fmt_cost(cost: float) -> str:
    return f"{cost:g}"


def _ending(state: Mapping[str, Any]) -> str:
    status = state.get("status")
    if status == "goal_achieved":
        return "goal achieved"
    if status == "compensated":
        # Compensation (#143): the goal was abandoned for the safe goal.
        compensation = state.get("compensation") or {}
        given_up = (
            compensation.get("status") if isinstance(compensation, Mapping) else None
        )
        return "compensated: reached the safe goal" + (
            f" after {given_up}" if given_up else ""
        )
    pending = state.get("__interrupt__") or ()
    if pending:
        payload = interrupt_payload(pending[0]) or {}
        what = payload.get("action") or payload.get("type") or "an interrupt"
        return f"paused: waiting on {what}"
    if status == "no_plan":
        explanation = state.get("no_plan_explanation") or {}
        suggestion = (
            explanation.get("suggestion")
            if isinstance(explanation, Mapping)
            else getattr(explanation, "suggestion", None)
        )
        return f"no plan: {suggestion or 'no sequence of actions reaches the goal'}"
    reason = state.get("replan_reason")
    return f"{status}" + (f": {reason}" if reason else "")


def run_narrative(state: Mapping[str, Any]) -> list[str]:
    """The lines of :meth:`GoapResult.narrative` for any GOAP state."""
    log = list(state.get("plan_log") or [])
    history = list(state.get("execution_history") or [])
    lines: list[str] = []
    plans = iter(sorted(log, key=lambda e: e.get("at_step", 0)))
    upcoming = next(plans, None)

    def emit_plans(step: int) -> None:
        nonlocal upcoming
        while upcoming is not None and upcoming.get("at_step", 0) <= step:
            route = " → ".join(upcoming.get("actions") or ()) or "(nothing to do)"
            kind = upcoming.get("kind")
            # ``None`` marks a plan that was not a re-plan: the first one, or
            # the plan for a MultiGoal's next sub-goal.
            head = "plan" if kind is None else f"re-plan ({kind})"
            lines.append(f"{head}: {route} (cost {_fmt_cost(upcoming.get('cost', 0))})")
            upcoming = next(plans, None)

    for step, entry in enumerate(history):
        emit_plans(step)
        success = entry.get("success") if isinstance(entry, Mapping) else entry.success
        if not success:
            name = (
                entry.get("action_name")
                if isinstance(entry, Mapping)
                else entry.action_name
            )
            error = entry.get("error") if isinstance(entry, Mapping) else entry.error
            lines.append(f"{name} failed" + (f": {error}" if error else ""))
    emit_plans(len(history))
    lines.append(_ending(state))
    return lines


class GoapResult(dict[str, Any]):
    """The state a run stopped in, with the questions people ask of it (issue #101).

    It **is** the :class:`GoapState` dict, so ``result["status"]``,
    ``result.get(...)``, iteration and equality work as before; the
    properties save taking it apart by hand.  Returned by
    :meth:`GoapGraph.invoke <langgoap.graph.builder.GoapGraph.invoke>`,
    ``ainvoke``, ``rehydrate`` and the thread API.

    It is also **the** way to read a compiled graph's result (``compile()``,
    ``create_goap_agent``), which stays JSON-native so the graph can be
    embedded, streamed and checkpointed like any LangGraph graph (#135)::

        result = GoapResult(agent.invoke({"goal": agent.goap_goal, ...}))
        [r.action_name for r in result.history]

    The properties (``history``, ``plan``, ``goal``, ``actions``, ...) read
    the same from either form; subscripting returns what the result holds,
    which is a dict per entry for a compiled graph.
    """

    __slots__ = ()

    @property
    def status(self) -> str | None:
        """``"goal_achieved"``, ``"no_plan"``, ``"terminated"``, ... or ``None``."""
        return self.get("status")

    @property
    def succeeded(self) -> bool:
        """``True`` when the goal was achieved."""
        return self.get("status") == "goal_achieved"

    @property
    def actions(self) -> list[str]:
        """Names of the actions that succeeded, in execution order."""
        return successful_action_names(self) if "execution_history" in self else []

    @property
    def world_state(self) -> dict[str, Any]:
        """The world state where the run stopped."""
        return dict(self.get("world_state") or {})

    @property
    def history(self) -> list[ActionResult]:
        """``execution_history`` as :class:`ActionResult` objects, oldest first.

        Typed whichever form the result holds, so the same code reads a
        ``GoapGraph.invoke`` result and a compiled graph's JSON-native state.
        """
        return list(history_from_state(self.get("execution_history") or ()))

    @property
    def plan(self) -> Plan | None:
        """The current plan as a :class:`~langgoap.planner.types.Plan`, or ``None``.

        Read from either form.  Plan actions rebuilt from JSON carry no
        callables; use :meth:`GoapGraph.rehydrate
        <langgoap.graph.builder.GoapGraph.rehydrate>` to rebind them to a live
        action list.
        """
        return plan_from_state(self.get("plan"))

    @property
    def goal(self) -> GoalSpec | MultiGoal | None:
        """The goal as a :class:`~langgoap.goals.GoalSpec` / ``MultiGoal``, or ``None``."""
        return goal_from_state(self.get("goal"))

    @property
    def interrupt(self) -> dict[str, Any] | None:
        """The payload the run is paused on (an approval, a form, a wait), or ``None``.

        A payload that is not a dict is returned under ``"value"``.
        """
        pending = self.get("__interrupt__") or ()
        return interrupt_payload(pending[0]) if pending else None

    def narrative(self) -> list[str]:
        """What the run did, one line per event (#140).

        Each plan the planner made (from ``plan_log``), each failed action
        (from ``execution_history``) in the order they happened, and how the
        run ended::

            plan: fetch → summarize_fast → publish (cost 3)
            summarize_fast failed: rate limited
            re-plan (blacklist): summarize_slow → publish (cost 6)
            goal achieved
        """
        return run_narrative(self)

    def explain(self) -> str:
        """:meth:`narrative` as one printable string."""
        return "\n".join(self.narrative())

    def summary(self) -> str:
        """A compact, printable report: status, the actions run, the final world state."""
        from langgoap.integrations.deepagents import format_goap_result

        return format_goap_result(dict(self))


class GoapStateChannels(TypedDict, total=False):
    """LangGraph channel schema for the GOAP loop: the JSON-native state.

    ``GoapGraph.compile`` builds its ``StateGraph`` from this schema, so
    every value LangGraph checkpoints is a dict, list, string, number,
    boolean or ``None`` and any checkpointer / serializer works.  It has
    the same keys as :class:`GoapState`; the three that differ are:

    ``goal``
        :meth:`GoalSpec.to_dict <langgoap.goals.GoalSpec.to_dict>` /
        :meth:`MultiGoal.to_dict <langgoap.goals.MultiGoal.to_dict>`
        form.  The reducer also accepts the typed objects and stores
        their dict form, so ``compiled.invoke({"goal": GoalSpec(...)})``
        works when no checkpointer is attached.
    ``plan``
        :meth:`Plan.to_dict <langgoap.planner.types.Plan.to_dict>` form,
        or ``None``.
    ``execution_history``
        :meth:`ActionResult.to_dict` form.  The reducer also accepts
        :class:`ActionResult` objects.

    Use :func:`rehydrate_state` (or ``GoapGraph.rehydrate``) to turn a
    value of this shape into a :class:`GoapState`.
    """

    world_state: dict[str, Any]
    goal: Annotated[dict[str, Any], _goal_channel]
    plan: dict[str, Any] | None
    current_step: int
    execution_history: Annotated[list[dict[str, Any]], _HISTORY_CHANNEL]
    replan_count: int
    failure_replan_count: int
    replan_reason: str | None
    replan_kind: str | None
    replan_counts_by_kind: dict[str, int]
    status: str
    blacklisted_actions: list[str]
    action_failure_counts: dict[str, int]
    current_subgoal_index: int
    skipped_subgoals: list[int]
    no_plan_explanation: dict[str, Any] | None
    reflection_context: list[str]
    wall_clock_started_at: float | None
    prepared_wait: str | None
    compensation: dict[str, Any] | None
    plan_log: list[dict[str, Any]]


#: Savers that keep only a thread's latest checkpoint, by defining module.
#: A ``DeltaChannel`` rebuilds its value from the checkpoint's ancestors, so
#: under these it would lose every entry written before a resume.
_LATEST_ONLY_SAVERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "langgraph.checkpoint.postgres.shallow",
        ("ShallowPostgresSaver", "AsyncShallowPostgresSaver"),
    ),
    ("langgraph.checkpoint.redis.shallow", ("ShallowRedisSaver",)),
    ("langgraph.checkpoint.redis.ashallow", ("AsyncShallowRedisSaver",)),
)


def keeps_latest_checkpoint_only(checkpointer: Any) -> bool:
    """``True`` for a saver that keeps only the latest checkpoint of a thread.

    These are the shallow savers of ``langgraph-checkpoint-postgres`` and
    ``langgraph-checkpoint-redis``.  The class of an instance is imported
    already, so only loaded modules are looked at and nothing is imported.
    """
    if not isinstance(checkpointer, BaseCheckpointSaver):
        return False
    for module_name, names in _LATEST_ONLY_SAVERS:
        module = sys.modules.get(module_name)
        if module is None:
            continue
        classes = tuple(c for c in (getattr(module, n, None) for n in names) if c)
        if classes and isinstance(checkpointer, classes):
            return True
    return False


# :class:`GoapStateChannels` with the plain append reducer on
# ``execution_history``, for a saver that keeps only the latest checkpoint: a
# ``DeltaChannel`` would have no ancestors to rebuild from.  Such a saver
# holds one checkpoint per thread, so storing the whole history in it is
# still linear storage.  Built from the schema's runtime hints, which a type
# checker cannot follow, hence the cast.
_LatestOnlyChannels: Any = cast(Any, TypedDict)(
    "_LatestOnlyChannels",
    {
        **get_type_hints(GoapStateChannels, include_extras=True),
        "execution_history": Annotated[list[dict[str, Any]], _history_channel],
    },
    total=False,
)


def channels_for(checkpointer: Any) -> Any:
    """The LangGraph state schema ``GoapGraph.compile`` builds for *checkpointer*.

    :class:`GoapStateChannels` (``execution_history`` on a ``DeltaChannel``),
    except for a saver that keeps only the latest checkpoint
    (:func:`keeps_latest_checkpoint_only`), which gets the plain append
    reducer.
    """
    if keeps_latest_checkpoint_only(checkpointer):
        return _LatestOnlyChannels
    return GoapStateChannels


__all__ = [
    "ActionResult",
    "GoapResult",
    "GoapState",
    "GoapStateChannels",
    "GoalUnavailableError",
    "goal_from_state",
    "goal_to_state",
    "history_from_state",
    "history_to_state",
    "interrupt_payload",
    "plan_from_state",
    "plan_log_entry",
    "plan_to_state",
    "rehydrate_state",
    "run_narrative",
    "serialize_updates",
    "STATE_DEFAULTS",
    "state_defaults",
    "successful_action_names",
]
