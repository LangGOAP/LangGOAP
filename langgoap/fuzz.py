"""Property-based domain fuzzing (issue #155).

Reliability benchmarks find that a single clean run overstates how reliable
an agent is (ReliabilityBench, arXiv 2601.06112; AgentNoiseBench, arXiv
2602.11348).  :func:`fuzz_domain` brings that methodology into a user's own
test suite: it runs a catalog many times against a simulated world while
injecting faults on a schedule Hypothesis draws, and checks that every run
ends *truthfully* (:func:`check_truthful_run`).  A violation is shrunk to the
smallest fault schedule that still produces it.

Requires Hypothesis (``pip install "langgoap[fuzz]"``).
"""

from __future__ import annotations

import dataclasses
import uuid
from collections import Counter, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langgoap.actions import ActionSpec
from langgoap.goals import GoalSpec
from langgoap.graph.builder import GoapGraph
from langgoap.graph.nodes._helpers import _action_keys
from langgoap.graph.nodes.observer import _is_goal_satisfied
from langgoap.predicates import effect_may_satisfy
from langgoap.sensors import FunctionalSensor
from langgoap.tracing.null import NullTracer

__all__ = ["FAULTS", "FuzzFailure", "FuzzReport", "check_truthful_run", "fuzz_domain"]

#: The faults a scheduled call can suffer (``"ok"`` is none).
FAULTS: tuple[str, ...] = ("ok", "raise", "timeout", "partial", "drift")

_CODES = 1000  # resolution of the fault probabilities


@dataclass
class FuzzReport:
    """What a clean :func:`fuzz_domain` run did.

    Attributes:
        runs: Runs executed.
        outcomes: Final statuses and how many runs ended in each.
        faults: Faults injected, by kind (``"ok"`` excluded).
        seed: The seed used, if any.
    """

    runs: int = 0
    outcomes: Counter[str] = field(default_factory=Counter)
    faults: Counter[str] = field(default_factory=Counter)
    seed: int | None = None


class FuzzFailure(AssertionError):
    """A run that did not end truthfully, shrunk to its smallest fault schedule.

    Attributes:
        schedule: The faults, in call order, that produce the violation
            (trailing ``"ok"`` calls dropped).
        problems: What was untrue, or the exception that escaped.
        events: The run's plans, actions and faults, in order.
    """

    def __init__(
        self, schedule: list[str], problems: list[str], events: list[str]
    ) -> None:
        self.schedule = schedule
        self.problems = problems
        self.events = events
        super().__init__(self._message())

    def _message(self) -> str:
        lines = ["A fuzzed run did not end truthfully:"]
        lines += [f"  - {p}" for p in self.problems]
        lines.append(f"Smallest fault schedule: {self.schedule}")
        lines.append("Events:")
        lines += [f"  {e}" for e in self.events]
        return "\n".join(lines)


def _entries(result: Mapping[str, Any]) -> list[tuple[str, bool]]:
    entries = []
    for entry in result.get("execution_history") or ():
        if isinstance(entry, Mapping):
            entries.append((str(entry.get("action_name")), bool(entry.get("success"))))
        else:
            entries.append((str(entry.action_name), bool(entry.success)))
    return entries


def _as_goal(goal: Any) -> Any:
    """A mapping goal as the :class:`GoalSpec` ``invoke`` makes of it."""
    if isinstance(goal, Mapping):
        return GoalSpec(conditions=dict(goal))
    return goal


def _produces(action: ActionSpec, key: str, value: Any) -> bool:
    if callable(action.effects):
        return key in (action.effect_keys or ())
    if callable(value):
        # As in ``explain_no_plan``: a predicate is matched by key presence.
        return key in action.effects
    return key in action.effects and effect_may_satisfy(value, action.effects[key])


def check_truthful_run(
    result: Mapping[str, Any],
    actions: Iterable[ActionSpec],
    goal: Any,
    world: Mapping[str, Any],
    *,
    faults: int | None = None,
) -> list[str]:
    """What is untrue about how a run ended; an empty list when nothing is.

    Args:
        result: The run's result (``GoapGraph.invoke``'s, or JSON state).
        actions: The catalog the run used.
        goal: Its goal.  A :class:`GoalSpec`'s conditions, or a mapping
            taken as conditions (as ``invoke`` does), are checked against
            the world the way the observer checks them.
        world: The world as it really is after the run.
        faults: Faults injected into the run, if known; else failed history
            entries stand in for them.

    The checks:

    * ``goal_achieved`` only when *world* satisfies the goal's conditions;
    * every action ``no_plan_explanation`` blames as blacklisted was
      blacklisted, and failed, was denied, or was spent;
    * no key reported unreachable is produced by an action of the catalog;
    * ``max_replans_exceeded`` only after a fault.
    """
    catalog = list(actions)
    problems: list[str] = []
    status = result.get("status")
    history = _entries(result)
    failed = {name for name, ok in history if not ok}
    succeeded = {name for name, ok in history if ok}

    goal = _as_goal(goal)
    conditions = getattr(goal, "conditions", None)
    if (
        status == "goal_achieved"
        and isinstance(goal, GoalSpec)
        and conditions
        and not _is_goal_satisfied(goal, dict(world))
    ):
        unmet = {
            k: v for k, v in conditions.items() if not (k in world and world[k] == v)
        }
        problems.append(
            f"status is goal_achieved, but the world does not satisfy {unmet}"
        )

    explanation = result.get("no_plan_explanation") or {}
    blacklisted = set(result.get("blacklisted_actions") or ())
    denied = set(explanation.get("denied_actions") or ())
    spent = set(explanation.get("spent_actions") or ())
    rerunnable = {a.name for a in catalog if a.can_rerun}
    for name in explanation.get("blacklisted_actions") or ():
        if name not in blacklisted:
            problems.append(
                f"no_plan_explanation blames {name!r} as blacklisted, but the run "
                "did not blacklist it"
            )
        elif not (
            name in failed
            or name in denied
            or (name in spent and name in succeeded and name not in rerunnable)
        ):
            problems.append(
                f"no_plan_explanation blames {name!r}, which never failed, was "
                "never denied and is not spent"
            )
    for key in explanation.get("unreachable_conditions") or ():
        wanted = (conditions or {}).get(key)
        producers = [a.name for a in catalog if _produces(a, key, wanted)]
        if producers:
            problems.append(
                f"no_plan_explanation reports {key!r} unreachable, but "
                f"{producers[0]!r} produces it"
            )

    reason = str(result.get("replan_reason") or "")
    if "max_replans_exceeded" in reason:
        had_fault = faults > 0 if faults is not None else bool(failed)
        if not had_fault:
            problems.append(
                f"the run ended with {reason!r} although no fault was injected"
            )
    return problems


class _EventLog(NullTracer):
    """The run's story, for a failure report."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def on_plan_complete(self, plan: Any, duration_ms: float) -> None:
        self.events.append("plan: " + " > ".join(plan.action_names))

    def on_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        self.events.append(
            f"replan ({kind}, {reason}): " + " > ".join(new_plan.action_names)
        )

    def on_action_complete(self, result: Any) -> None:
        for record in (result or {}).get("execution_history") or ():
            outcome = "ok" if record.success else f"failed: {record.error}"
            self.events.append(f"{record.action_name}: {outcome}")

    def on_plan_failed(self, reason: str, duration_ms: float) -> None:
        self.events.append(f"no plan / stopped: {reason}")

    def on_goal_achieved(self, final_state: Any) -> None:
        self.events.append("goal achieved")


class _World:
    """The simulated world one run acts on, and its fault schedule."""

    def __init__(
        self,
        start: Mapping[str, Any],
        schedule: Sequence[str],
        keys: Iterable[str] = (),
    ) -> None:
        self.state = dict(start)
        self.keys = tuple(keys)
        self.schedule = deque(schedule)
        self.misread: dict[str, Any] = {}
        self.injected: Counter[str] = Counter()
        self.events: list[str] = []

    def stub(self, action: ActionSpec) -> Any:
        def execute(world_state: dict[str, Any]) -> None:
            kind = self.schedule.popleft() if self.schedule else "ok"
            if kind != "ok":
                self.injected[kind] += 1
                self.events.append(f"{action.name}: injected {kind}")
            if kind == "raise":
                raise RuntimeError("injected failure")
            if kind == "timeout":
                raise TimeoutError("injected timeout")
            effects = dict(action.get_effects({**world_state, **self.state}))
            before = {key: self.state.get(key) for key in effects}
            if kind == "partial":
                # The last effect (by key) does not take; a single-effect
                # action does nothing at all.
                if effects:
                    del effects[sorted(effects)[-1]]
            self.state.update(effects)
            if kind == "drift" and effects:
                key = sorted(effects)[-1]
                self.misread[key] = before[key]  # the next reading is stale
            return None

        execute.__name__ = action.name
        return execute

    def sense(self, world_state: dict[str, Any]) -> dict[str, Any]:
        # A real sensor reads every key, so a key no action has set reads
        # ``None`` rather than leaving a declared effect uncontradicted.
        reading = {key: self.state.get(key) for key in self.keys}
        reading.update(self.state)
        reading.update(self.misread)
        self.misread.clear()
        return reading


def _planning_keys(catalog: Sequence[ActionSpec], goal: Any) -> set[str]:
    """The planner's action keys plus the goal's (every sub-goal of a MultiGoal)."""
    keys = set(_action_keys(list(catalog)))
    goal = _as_goal(goal)
    keys.update(getattr(goal, "conditions", None) or {})
    for sub_goal in getattr(goal, "goals", ()):
        keys.update(sub_goal.conditions)
    return keys


def _stubbed(action: ActionSpec, world: _World) -> ActionSpec:
    return dataclasses.replace(
        action,
        execute=world.stub(action),
        aexecute=None,
        # Waits and approvals need a person or an event: fuzzed runs settle
        # them at once, so the planner's handling of faults is what is tested.
        is_wait=False,
        on_resume=None,
        wait_payload=None,
        require_human_approval=False,
    )


def _kinds(failures: float, drift: float) -> list[tuple[int, str]]:
    ok = round(_CODES * (1.0 - failures - drift))
    each = round(_CODES * failures / 3)
    cuts = [(ok, "ok"), (ok + each, "raise"), (ok + 2 * each, "timeout")]
    cuts.append((ok + round(_CODES * failures), "partial"))
    cuts.append((_CODES, "drift"))
    return cuts


def fuzz_domain(
    actions: Iterable[ActionSpec],
    goal: Any,
    start: Mapping[str, Any],
    *,
    failures: float = 0.2,
    drift: float = 0.1,
    runs: int = 200,
    seed: int | None = None,
    max_faults: int = 20,
    max_actions: int = 50,
    graph_kwargs: Mapping[str, Any] | None = None,
) -> FuzzReport:
    """Run a catalog under injected faults and check every run ends truthfully.

    Each action's ``execute`` becomes a stub that applies its declared
    effects to a simulated world, which a sensor reports under
    ``effect_mode="observed"``.  Hypothesis draws, per run, a schedule saying
    what happens to each successive call: nothing, a raised error, a
    timeout, a *partial* effect (the last declared key does not change), or
    *drift* (the effects happen, the next sensor reading is stale).  Waits
    and approvals are settled at once.

    Args:
        actions: The catalog.
        goal: The goal (a :class:`GoalSpec` or anything ``invoke`` takes).
        start: The world at the start of every run.
        failures: The probability that a call raises, times out or is
            partial (split evenly).
        drift: The probability that a call is followed by a stale reading.
        runs: How many runs to generate.
        seed: Make the schedules reproducible.
        max_faults: The longest schedule; later calls succeed.
        max_actions: ``GoapGraph(max_actions=...)`` for each run.
        graph_kwargs: More ``GoapGraph`` arguments (guards, termination
            policies, a strategy, ...).

    Returns:
        A :class:`FuzzReport` when every run ended truthfully.

    Raises:
        FuzzFailure: For the smallest fault schedule found whose run did
            not (see :func:`check_truthful_run`), or let an exception escape.
        ImportError: Without Hypothesis.
    """
    try:
        from hypothesis import HealthCheck, given
        from hypothesis import seed as hypothesis_seed
        from hypothesis import settings
        from hypothesis import strategies as st
    except ImportError as exc:  # pragma: no cover - exercised without the extra
        raise ImportError(
            'fuzz_domain needs Hypothesis: pip install "langgoap[fuzz]"'
        ) from exc
    if not (0.0 <= failures and 0.0 <= drift and failures + drift <= 1.0):
        raise ValueError("failures and drift must be probabilities that sum to <= 1")

    catalog = list(actions)
    keys = _planning_keys(catalog, goal)
    cuts = _kinds(failures, drift)
    report = FuzzReport(seed=seed)
    last: dict[str, Any] = {}

    def kind_of(code: int) -> str:
        return next(kind for cut, kind in cuts if code < cut)

    def one_run(codes: list[int]) -> None:
        schedule = [kind_of(c) for c in codes]
        world = _World(start, schedule, keys)
        graph = GoapGraph(
            [_stubbed(a, world) for a in catalog],
            sensors=[FunctionalSensor("fuzzed_world", world.sense)],
            effect_mode="observed",
            max_actions=max_actions,
            tracer=_EventLog(world.events),
            **dict(graph_kwargs or {}),
        )
        try:
            # A thread of its own, so a checkpointer in graph_kwargs works.
            thread_id = f"fuzz-{uuid.uuid4().hex}"
            result = graph.invoke(
                goal, dict(start), {"configurable": {"thread_id": thread_id}}
            )
        except Exception as exc:  # the property: nothing escapes
            problems = [f"{type(exc).__name__}: {exc}"]
        else:
            problems = check_truthful_run(
                result,
                catalog,
                goal,
                world.state,
                faults=sum(world.injected.values()),
            )
        if problems:
            used = len(schedule) - len(world.schedule)
            taken = schedule[:used]
            while taken and taken[-1] == "ok":
                taken.pop()
            last.update(schedule=taken, problems=problems, events=list(world.events))
            raise AssertionError("; ".join(problems))
        report.runs += 1
        report.outcomes[str(result.get("status"))] += 1
        report.faults.update(world.injected)

    test = settings(
        max_examples=runs,
        deadline=None,
        database=None,
        suppress_health_check=list(HealthCheck),
    )(
        given(
            st.lists(
                st.integers(min_value=0, max_value=_CODES - 1), max_size=max_faults
            )
        )(one_run)
    )
    if seed is not None:
        test = hypothesis_seed(seed)(test)
    try:
        test()
    except AssertionError:
        # Hypothesis replays the shrunk example last, so ``last`` holds it.
        raise FuzzFailure(last["schedule"], last["problems"], last["events"]) from None
    return report
