"""Integration tests for replan kind accounting (issues #127 and #128).

Covers:
- Scheduled replans (``ReplanStrategy.EVERY_ACTION``) do not consume
  ``GoalPolicy.max_replans`` (#127).
- ``GoalPolicy(max_replans=0, blacklist_fallback=True)`` with a permanently
  failing action terminates cleanly instead of looping until
  ``GraphRecursionError`` (#127).
- Favourable deviations (skip-ahead where the world reaches a later expected
  state or the new plan is a suffix of the remaining old plan) do not consume
  ``GoalPolicy.max_replans`` (#128).
- Failure-driven kinds (``failure``, ``blacklist``, ``denied``,
  ``unfavourable_deviation``) still count against ``max_replans``.
- Optional ``GoalPolicy.max_favourable_replans`` caps favourable-deviation loops.
- ``replan_kind``, ``failure_replan_count``, ``replan_counts_by_kind``,
  ``replan_reason``, and tracer ``on_replan(..., kind=...)`` /
  ``aon_replan(..., kind=...)`` work consistently in sync and async paths.
"""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from langgoap import (
    ActionSpec,
    FunctionalGuard,
    GoalPolicy,
    GoalSpec,
    GoapGraph,
    GuardResult,
    GuardSeverity,
    MultiTracer,
    NullTracer,
    ReplanKind,
    ReplanStrategy,
    rehydrate_state,
)


def _linear_chain(n: int) -> tuple[list[ActionSpec], dict[str, Any]]:
    actions = [
        ActionSpec(
            f"s{i}",
            {f"k{i}": False} if i == 0 else {f"k{i - 1}": True},
            {f"k{i}": True},
        )
        for i in range(n)
    ]
    ws = {f"k{i}": False for i in range(n)}
    return actions, ws


def _skip_ahead_setup(
    n: int = 26,
) -> tuple[list[ActionSpec], dict[str, Any], list[Any]]:
    """Reproduction from #128: platform advances every odd step after the even step."""
    world: dict[str, Any] = {f"k{i}": False for i in range(n)}
    all_keys = tuple(f"k{j}" for j in range(n))

    def make(i: int) -> Any:
        def run(ws: dict[str, Any]) -> None:
            world[f"k{i}"] = True
            if i % 2 == 0 and i + 1 < n:
                world[f"k{i + 1}"] = True  # platform moved ahead on its own

        run.__name__ = f"s{i}"
        return run

    actions = [
        ActionSpec(
            f"s{i}",
            {f"k{i - 1}": True} if i else {},
            {f"k{i}": True},
            execute=make(i),
            observe=all_keys,
        )
        for i in range(n)
    ]
    return actions, dict(world), [lambda ws: dict(world)]


class _ReplanRecorder(NullTracer):
    def __init__(self) -> None:
        self.events: list[tuple[str, str | None, list[str]]] = []

    def on_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        self.events.append((reason, kind, list(new_plan.action_names)))

    async def aon_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        self.events.append((reason, kind, list(new_plan.action_names)))


class _LegacyTwoArgTracer(NullTracer):
    """Tracer predating ``duration_ms`` and ``kind`` kwargs must still work."""

    def __init__(self) -> None:
        self.reasons: list[str] = []

    def on_replan(self, reason: str, new_plan: Any) -> None:
        self.reasons.append(reason)

    async def aon_replan(self, reason: str, new_plan: Any) -> None:
        self.reasons.append(reason)


class TestIssue127ScheduledReplans:
    """ReplanStrategy.EVERY_ACTION must not exhaust max_replans on healthy runs."""

    def test_every_action_12_step_plan_succeeds_sync(self) -> None:
        acts, ws = _linear_chain(12)
        tracer = _ReplanRecorder()
        goal = GoalSpec(
            conditions={"k11": True},
            policy=GoalPolicy(replan_strategy=ReplanStrategy.EVERY_ACTION),
        )
        r = GoapGraph(acts, tracer=tracer).invoke(
            goal, ws, config={"recursion_limit": 200}
        )
        assert r["status"] == "goal_achieved"
        assert len(r.actions) == 12
        assert r["replan_count"] == 11
        assert r["failure_replan_count"] == 0
        assert r["replan_kind"] == ReplanKind.SCHEDULED.value
        assert r["replan_counts_by_kind"] == {ReplanKind.SCHEDULED.value: 11}
        assert len(tracer.events) == 11
        assert all(kind == ReplanKind.SCHEDULED.value for _, kind, _ in tracer.events)

    async def test_every_action_12_step_plan_succeeds_async(self) -> None:
        acts, ws = _linear_chain(12)
        tracer = _ReplanRecorder()
        goal = GoalSpec(
            conditions={"k11": True},
            policy=GoalPolicy(replan_strategy=ReplanStrategy.EVERY_ACTION),
        )
        r = await GoapGraph(acts, tracer=tracer).ainvoke(
            goal, ws, config={"recursion_limit": 200}
        )
        assert r["status"] == "goal_achieved"
        assert len(r.actions) == 12
        assert r["failure_replan_count"] == 0
        assert r["replan_counts_by_kind"] == {ReplanKind.SCHEDULED.value: 11}
        assert all(kind == ReplanKind.SCHEDULED.value for _, kind, _ in tracer.events)

    def test_failures_under_every_action_still_hit_max_replans(self) -> None:
        def boom(ws: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("boom")

        bad = ActionSpec(
            "bad", {"done": False}, {"done": True}, execute=boom, max_retries=10
        )
        goal = GoalSpec(
            conditions={"done": True},
            policy=GoalPolicy(
                replan_strategy=ReplanStrategy.EVERY_ACTION, max_replans=3
            ),
        )
        r = GoapGraph([bad]).invoke(goal, {"done": False})
        assert r["status"] == "failed"
        assert "max_replans_exceeded" in (r["replan_reason"] or "")
        assert r["failure_replan_count"] == 3


class TestIssue127BlacklistFallbackUnlimitedReplans:
    """blacklist_fallback=True + max_replans=0 must terminate cleanly."""

    def test_always_failing_action_terminates_sync(self) -> None:
        def boom(ws: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("x")

        bad = ActionSpec("bad", {"done": False}, {"done": True}, execute=boom)
        goal = GoalSpec(
            conditions={"done": True},
            policy=GoalPolicy(max_replans=0, blacklist_fallback=True),
        )
        r = GoapGraph([bad]).invoke(
            goal, {"done": False}, config={"recursion_limit": 60}
        )
        assert r["status"] == "no_plan"
        assert "bad" in r["blacklisted_actions"]
        assert r["no_plan_explanation"] is not None

    async def test_always_failing_action_terminates_async(self) -> None:
        def boom(ws: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("x")

        bad = ActionSpec("bad", {"done": False}, {"done": True}, execute=boom)
        goal = GoalSpec(
            conditions={"done": True},
            policy=GoalPolicy(max_replans=0, blacklist_fallback=True),
        )
        r = await GoapGraph([bad]).ainvoke(
            goal, {"done": False}, config={"recursion_limit": 60}
        )
        assert r["status"] == "no_plan"
        assert "bad" in r["blacklisted_actions"]

    def test_transient_single_failure_still_recovers_with_max_replans_zero(
        self,
    ) -> None:
        attempts = {"n": 0}

        def flaky(ws: dict[str, Any]) -> dict[str, Any]:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient")
            return {"done": True}

        act = ActionSpec("flaky", {"done": False}, {"done": True}, execute=flaky)
        goal = GoalSpec(
            conditions={"done": True},
            policy=GoalPolicy(max_replans=0, blacklist_fallback=True),
        )
        r = GoapGraph([act]).invoke(
            goal, {"done": False}, config={"recursion_limit": 60}
        )
        assert r["status"] == "goal_achieved"
        assert attempts["n"] == 2


class TestIssue128FavourableDeviations:
    """Good news (skip-ahead) must not burn GoalPolicy.max_replans."""

    def test_skip_ahead_26_steps_succeeds_sync(self) -> None:
        acts, ws, sensors = _skip_ahead_setup(26)
        tracer = _ReplanRecorder()
        legacy = _LegacyTwoArgTracer()
        g = GoapGraph(
            acts,
            sensors=sensors,
            effects="observed",
            tracer=MultiTracer([tracer, legacy]),
        )
        r = g.invoke(
            GoalSpec(conditions={"k25": True}),
            ws,
            config={"recursion_limit": 500},
        )
        assert r["status"] == "goal_achieved"
        assert all(r["world_state"][f"k{i}"] is True for i in range(26))
        assert r["failure_replan_count"] == 0
        assert r["replan_count"] == 12
        assert r["replan_kind"] == ReplanKind.FAVOURABLE_DEVIATION.value
        assert r["replan_counts_by_kind"] == {ReplanKind.FAVOURABLE_DEVIATION.value: 12}
        assert "favourable_deviation" in (r["replan_reason"] or "")
        assert len(tracer.events) == 12
        assert all(
            kind == ReplanKind.FAVOURABLE_DEVIATION.value
            for _, kind, _ in tracer.events
        )
        assert len(legacy.reasons) == 12

    async def test_skip_ahead_26_steps_succeeds_async(self) -> None:
        acts, ws, sensors = _skip_ahead_setup(26)
        tracer = _ReplanRecorder()
        g = GoapGraph(acts, sensors=sensors, effects="observed", tracer=tracer)
        r = await g.ainvoke(
            GoalSpec(conditions={"k25": True}),
            ws,
            config={"recursion_limit": 500},
        )
        assert r["status"] == "goal_achieved"
        assert all(r["world_state"][f"k{i}"] is True for i in range(26))
        assert r["failure_replan_count"] == 0
        assert r["replan_counts_by_kind"] == {ReplanKind.FAVOURABLE_DEVIATION.value: 12}
        assert all(
            kind == ReplanKind.FAVOURABLE_DEVIATION.value
            for _, kind, _ in tracer.events
        )

    def test_suffix_skip_ahead_with_extra_planning_key_is_favourable(self) -> None:
        """Even if another planning key changed alongside the skip-ahead,
        when the new plan is a strict suffix of the old remaining plan it is
        classified as a favourable deviation."""
        n = 14
        world: dict[str, Any] = {f"k{i}": False for i in range(n)}
        world["weather"] = "clear"
        all_keys = tuple(f"k{j}" for j in range(n)) + ("weather",)

        def make(i: int) -> Any:
            def run(ws: dict[str, Any]) -> None:
                world[f"k{i}"] = True
                if i % 2 == 0 and i + 1 < n:
                    world[f"k{i + 1}"] = True
                    # Flip another planning key so world != expected_states[i+1]
                    world["weather"] = "windy" if (i // 2) % 2 == 0 else "clear"

            run.__name__ = f"s{i}"
            return run

        acts = [
            ActionSpec(
                f"s{i}",
                {f"k{i - 1}": True} if i else {},
                {f"k{i}": True},
                execute=make(i),
                observe=all_keys,
            )
            for i in range(n)
        ] + [
            # Dummy action that references 'weather' so 'weather' is a planning key
            ActionSpec("shelter", {"weather": "storm"}, {"sheltered": True})
        ]

        g = GoapGraph(acts, sensors=[lambda ws: dict(world)], effects="observed")
        r = g.invoke(
            GoalSpec(
                conditions={f"k{n - 1}": True},
                policy=GoalPolicy(max_replans=2),
            ),
            dict(world),
            config={"recursion_limit": 200},
        )
        assert r["status"] == "goal_achieved"
        assert r["failure_replan_count"] == 0
        assert (
            r["replan_counts_by_kind"].get(ReplanKind.FAVOURABLE_DEVIATION.value) == 6
        )

    def test_unfavourable_deviation_still_counts_against_max_replans(self) -> None:
        world: dict[str, Any] = {"done": False}
        acts = [
            ActionSpec(
                "flaky_effect",
                {},
                {"done": True},
                execute=lambda ws: None,  # world stays done=False
                observe=("done",),
            )
        ]
        tracer = _ReplanRecorder()
        g = GoapGraph(
            acts,
            sensors=[lambda ws: dict(world)],
            effects="observed",
            tracer=tracer,
        )
        r = g.invoke(
            GoalSpec(conditions={"done": True}, policy=GoalPolicy(max_replans=3)),
            dict(world),
        )
        assert r["status"] == "failed"
        assert "max_replans_exceeded" in (r["replan_reason"] or "")
        assert r["failure_replan_count"] == 3
        assert r["replan_counts_by_kind"] == {
            ReplanKind.UNFAVOURABLE_DEVIATION.value: 3
        }
        assert all(
            kind == ReplanKind.UNFAVOURABLE_DEVIATION.value
            for _, kind, _ in tracer.events
        )

    def test_optional_max_favourable_replans_caps_skip_ahead_runs(self) -> None:
        acts, ws, sensors = _skip_ahead_setup(26)
        g = GoapGraph(acts, sensors=sensors, effects="observed")
        r = g.invoke(
            GoalSpec(
                conditions={"k25": True},
                policy=GoalPolicy(max_replans=10, max_favourable_replans=3),
            ),
            ws,
            config={"recursion_limit": 200},
        )
        assert r["status"] == "failed"
        assert "max_favourable_replans_exceeded" in (r["replan_reason"] or "")
        assert r["failure_replan_count"] == 0
        assert r["replan_counts_by_kind"][ReplanKind.FAVOURABLE_DEVIATION.value] == 3


class TestReplanKindsClassificationAndPersistence:
    """Verify failure, blacklist, denied kinds and checkpoint persistence."""

    def test_failure_then_blacklist_kinds_distinguished(self) -> None:
        attempts = {"n": 0}

        def fail_twice(ws: dict[str, Any]) -> dict[str, Any]:
            attempts["n"] += 1
            raise RuntimeError(f"fail #{attempts['n']}")

        a = ActionSpec(
            "primary",
            {},
            {"done": True},
            cost=1.0,
            max_retries=1,
            execute=fail_twice,
        )
        b = ActionSpec(
            "fallback",
            {},
            {"done": True},
            cost=5.0,
            execute=lambda ws: {"done": True},
        )
        tracer = _ReplanRecorder()
        r = GoapGraph([a, b], tracer=tracer).invoke(
            GoalSpec(conditions={"done": True}), {}
        )
        assert r["status"] == "goal_achieved"
        assert r["failure_replan_count"] == 2
        assert [kind for _, kind, _ in tracer.events] == [
            ReplanKind.FAILURE.value,
            ReplanKind.BLACKLIST.value,
        ]
        assert r["replan_counts_by_kind"] == {
            ReplanKind.FAILURE.value: 1,
            ReplanKind.BLACKLIST.value: 1,
        }

    def test_guard_block_and_human_denial_recorded_as_denied(self) -> None:
        a = ActionSpec("risky", {}, {"done": True}, cost=1.0)
        b = ActionSpec("safe", {}, {"done": True}, cost=5.0)
        guard = FunctionalGuard(
            "no_risky",
            lambda act, ws: GuardResult(
                passed=act.name != "risky",
                message="blocked by policy",
                severity=GuardSeverity.BLOCK,
            ),
        )
        tracer = _ReplanRecorder()
        r = GoapGraph([a, b], guards=[guard], tracer=tracer).invoke(
            GoalSpec(conditions={"done": True}), {}
        )
        assert r["status"] == "goal_achieved"
        assert [kind for _, kind, _ in tracer.events] == [ReplanKind.DENIED.value]
        assert r["replan_counts_by_kind"] == {ReplanKind.DENIED.value: 1}
        assert r["failure_replan_count"] == 1

        # Human approval denial through checkpoint resume also classifies as DENIED
        a_hitl = ActionSpec(
            "risky", {}, {"done": True}, cost=1.0, require_human_approval=True
        )
        tracer2 = _ReplanRecorder()
        g = GoapGraph([a_hitl, b], tracer=tracer2)
        compiled = g.compile(checkpointer=InMemorySaver())
        cfg = {"configurable": {"thread_id": "t-deny-kind"}}
        goal = GoalSpec(conditions={"done": True})
        compiled.invoke(g.initial_state(goal, {}), config=cfg)
        raw = compiled.invoke(
            Command(resume={"approved": False, "reason": "too risky"}), config=cfg
        )
        restored = rehydrate_state(raw, [a_hitl, b])
        assert restored["status"] == "goal_achieved"
        assert restored["replan_kind"] == ReplanKind.DENIED.value
        assert restored["replan_counts_by_kind"] == {ReplanKind.DENIED.value: 1}
        assert [kind for _, kind, _ in tracer2.events] == [ReplanKind.DENIED.value]
