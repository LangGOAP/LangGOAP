"""Compensation as planning (#143).

When a run would end irrecoverably (``failed`` or ``no_plan``), a goal whose
policy names a ``safe_goal`` is not abandoned in a half-done state: the
observer re-plans from the *current* world to the safe goal, using only the
actions that compensate something already executed
(``ActionSpec(compensates=...)``) unless ``compensate_with="any"``.  Reaching
the safe goal ends the run as ``compensated``; failing to reach it ends it as
``failed`` with a ``compensation_failed`` reason.  The original goal, status
and reason are kept in ``state["compensation"]``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from langgoap import ActionSpec, GoalPolicy, GoalSpec, GoapGraph
from langgoap.termination import MaxActionsPolicy
from langgoap.tracing import NullTracer
from langgoap.types import ReplanKind
from tests.parity import Invoke

SAFE = GoalSpec({"charged": False, "reserved": False})


def _booking(calls: Counter[str], *, confirm_fails: bool = True) -> list[ActionSpec]:
    def run(name: str, out: dict[str, Any]) -> Any:
        def execute(ws: dict[str, Any]) -> dict[str, Any]:
            calls[name] += 1
            return out

        return execute

    def confirm(ws: dict[str, Any]) -> dict[str, Any]:
        calls["confirm"] += 1
        if confirm_fails:
            raise RuntimeError("venue closed")
        return {"booked": True}

    return [
        ActionSpec(
            "charge_card",
            {"charged": False},
            {"charged": True},
            execute=run("charge_card", {"charged": True}),
        ),
        ActionSpec(
            "reserve_table",
            {"charged": True, "reserved": False},
            {"reserved": True},
            execute=run("reserve_table", {"reserved": True}),
        ),
        ActionSpec(
            "confirm",
            {"reserved": True},
            {"booked": True},
            execute=confirm,
        ),
        ActionSpec(
            "refund_card",
            {"charged": True},
            {"charged": False},
            execute=run("refund_card", {"charged": False}),
            compensates="charge_card",
        ),
        ActionSpec(
            "release_table",
            {"reserved": True},
            {"reserved": False},
            execute=run("release_table", {"reserved": False}),
            compensates=("reserve_table",),
        ),
    ]


def _goal(**policy: Any) -> GoalSpec:
    return GoalSpec({"booked": True}, policy=GoalPolicy(safe_goal=SAFE, **policy))


START = {"charged": False, "reserved": False, "booked": False}


def _run(
    driver: Any,
    graph: GoapGraph,
    goal: Any,
    ws: dict[str, Any] = START,
    config: dict[str, Any] | None = None,
) -> Any:
    [outcome] = driver.run(graph, [Invoke(goal, dict(ws), config)])
    return outcome.result


def test_an_irrecoverable_failure_is_compensated(driver: Any) -> None:
    calls: Counter[str] = Counter()
    result = _run(driver, GoapGraph(_booking(calls)), _goal())

    assert result["status"] == "compensated"
    assert result["world_state"]["charged"] is False
    assert result["world_state"]["reserved"] is False
    # Each side effect once; each compensation once.
    assert calls == Counter(
        charge_card=1, reserve_table=1, confirm=1, refund_card=1, release_table=1
    )
    names = [r.action_name for r in result["execution_history"]]
    assert names[:3] == ["charge_card", "reserve_table", "confirm"]
    assert set(names[3:]) == {"refund_card", "release_table"}
    comp = result["compensation"]
    assert comp["goal"]["conditions"] == {"booked": True}
    assert comp["status"] == "no_plan"
    assert sorted(comp["allowed"]) == ["refund_card", "release_table"]


def test_only_what_ran_is_compensated(driver: Any) -> None:
    calls: Counter[str] = Counter()
    actions = _booking(calls)
    # reserve_table fails, so only the charge needs undoing.
    actions[1] = ActionSpec(
        "reserve_table",
        {"charged": True, "reserved": False},
        {"reserved": True},
        execute=lambda ws: (_ for _ in ()).throw(RuntimeError("full")),
    )
    result = _run(driver, GoapGraph(actions), _goal())

    assert result["status"] == "compensated"
    assert calls == Counter(charge_card=1, refund_card=1)
    assert result["compensation"]["allowed"] == ["refund_card"]


def test_a_non_compensating_action_is_not_used_by_default(driver: Any) -> None:
    calls: Counter[str] = Counter()
    actions = _booking(calls)
    # A cheap "do whatever" action that also reaches the safe goal.
    actions.append(
        ActionSpec(
            "wipe_everything",
            {},
            {"charged": False, "reserved": False},
            cost=0.1,
            execute=lambda ws: {"charged": False, "reserved": False},
        )
    )
    result = _run(driver, GoapGraph(actions), _goal())

    assert result["status"] == "compensated"
    names = [r.action_name for r in result["execution_history"]]
    assert "wipe_everything" not in names

    any_result = _run(driver, GoapGraph(actions), _goal(compensate_with="any"))
    any_names = [r.action_name for r in any_result["execution_history"]]
    assert any_result["status"] == "compensated"
    assert any_names[3:] == ["wipe_everything"]
    assert any_result["compensation"]["allowed"] is None


def test_a_compensation_that_cannot_finish_fails_truthfully(driver: Any) -> None:
    calls: Counter[str] = Counter()
    actions = [a for a in _booking(calls) if a.name != "release_table"]
    result = _run(driver, GoapGraph(actions), _goal())

    assert result["status"] == "failed"
    assert result["replan_reason"].startswith("compensation_failed")
    assert "no_plan" in result["replan_reason"]
    assert result["compensation"]["status"] == "no_plan"
    assert calls["refund_card"] == 0  # no partial compensation plan was run
    explanation = result["no_plan_explanation"]
    # Excluded actions are reported as such, not as blacklisted ones.
    assert "charge_card" in explanation["excluded_actions"]
    assert "confirm" not in explanation["excluded_actions"]  # it is blacklisted
    assert explanation["blacklisted_actions"] == ["confirm"]
    assert "compensates" in explanation["suggestion"]


def test_blacklist_fallback_never_admits_a_non_compensating_action(
    driver: Any,
) -> None:
    # The compensating actions alone cannot reach the safe goal (nothing
    # releases the table).  A blacklist fallback on the safe goal re-admits
    # blacklisted actions; the non-compensating ones are not blacklisted but
    # excluded, so the fallback must not bring them back.
    calls: Counter[str] = Counter()
    actions = [a for a in _booking(calls) if a.name != "release_table"]
    actions.append(
        ActionSpec(
            "wipe_everything",
            {},
            {"charged": False, "reserved": False},
            execute=lambda ws: {"charged": False, "reserved": False},
        )
    )
    safe = GoalSpec(SAFE.conditions, policy=GoalPolicy(blacklist_fallback=True))
    goal = GoalSpec({"booked": True}, policy=GoalPolicy(safe_goal=safe))
    result = _run(driver, GoapGraph(actions), goal)

    names = [r.action_name for r in result["execution_history"]]
    assert "wipe_everything" not in names
    assert result["status"] == "failed"
    assert result["replan_reason"].startswith("compensation_failed")
    assert "wipe_everything" in result["no_plan_explanation"]["excluded_actions"]


def test_a_repair_strategy_plans_compensation_afresh(driver: Any) -> None:
    # Replans run out while ``confirm`` is still the next step of the plan.
    # The compensation round must not hand that abandoned plan to a repair
    # strategy, which would keep ``confirm`` as a reusable prefix.
    from langgoap.planner.repair import RepairStrategy

    calls: Counter[str] = Counter()
    actions = _booking(calls)
    actions[2] = ActionSpec(
        "confirm",
        {"reserved": True},
        {"booked": True},
        execute=lambda ws: (_ for _ in ()).throw(RuntimeError("busy")),
        max_retries=5,
    )
    tracer = _Recorder()
    graph = GoapGraph(actions, strategy=RepairStrategy(), tracer=tracer)
    result = _run(driver, graph, _goal(max_replans=2))

    assert result["status"] == "compensated"
    replans = [e[1] for e in tracer.events if e[0] == "replan"]
    kind, _reason, plan = replans[-1]
    assert kind in ("compensation", str(ReplanKind.COMPENSATION))
    assert set(plan) == {"refund_card", "release_table"}
    names = [r.action_name for r in result["execution_history"]]
    assert set(names[names.index("refund_card") :]) <= {"refund_card", "release_table"}


def test_compensation_survives_a_checkpointer(driver: Any) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    calls: Counter[str] = Counter()
    saver = InMemorySaver()
    graph = GoapGraph(_booking(calls), checkpointer=saver)
    config = {"configurable": {"thread_id": "booking"}}
    result = _run(driver, graph, _goal(), config=config)

    assert result["status"] == "compensated"
    assert calls["refund_card"] == calls["release_table"] == 1
    # The run really was checkpointed (#235), and its last checkpoint agrees.
    assert saver.get_tuple(config).checkpoint["channel_values"]["status"] == (
        "compensated"
    )


def test_exhausted_replans_are_compensated(driver: Any) -> None:
    calls: Counter[str] = Counter()
    actions = _booking(calls)
    flaky = ActionSpec(
        "confirm",
        {"reserved": True},
        {"booked": True},
        execute=lambda ws: (_ for _ in ()).throw(RuntimeError("busy")),
        max_retries=5,
    )
    actions[2] = flaky
    result = _run(driver, GoapGraph(actions), _goal(max_replans=2))

    assert result["status"] == "compensated"
    assert result["compensation"]["reason"] == "max_replans_exceeded (2)"
    assert result["compensation"]["status"] == "failed"


def test_without_a_safe_goal_nothing_changes(driver: Any) -> None:
    calls: Counter[str] = Counter()
    result = _run(driver, GoapGraph(_booking(calls)), GoalSpec({"booked": True}))

    assert result["status"] == "no_plan"
    assert result.get("compensation") is None
    assert calls["refund_card"] == calls["release_table"] == 0


def test_nothing_to_undo_keeps_the_original_status(driver: Any) -> None:
    calls: Counter[str] = Counter()
    goal = GoalSpec({"unknown": True}, policy=GoalPolicy(safe_goal=SAFE))
    result = _run(driver, GoapGraph(_booking(calls)), goal)

    assert result["status"] == "no_plan"
    assert result.get("compensation") is None


def test_a_termination_policy_stop_is_not_compensated(driver: Any) -> None:
    calls: Counter[str] = Counter()
    graph = GoapGraph(
        _booking(calls, confirm_fails=False),
        termination_policies=[MaxActionsPolicy(1)],
    )
    result = _run(driver, graph, _goal())

    assert result["status"] == "terminated"
    assert calls["refund_card"] == 0


def test_a_success_never_compensates(driver: Any) -> None:
    calls: Counter[str] = Counter()
    result = _run(driver, GoapGraph(_booking(calls, confirm_fails=False)), _goal())

    assert result["status"] == "goal_achieved"
    assert calls["refund_card"] == calls["release_table"] == 0


class _Recorder(NullTracer):
    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []

    def on_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        self.events.append(("replan", (str(kind), reason, new_plan.action_names)))

    def on_plan_failed(self, reason: str, duration_ms: float) -> None:
        self.events.append(("failed", reason))

    def on_goal_achieved(self, final_state: Any) -> None:
        self.events.append(("achieved", None))

    async def aon_replan(
        self,
        reason: str,
        new_plan: Any,
        duration_ms: float | None = None,
        kind: str | None = None,
    ) -> None:
        self.on_replan(reason, new_plan, duration_ms, kind)

    async def aon_plan_failed(self, reason: str, duration_ms: float) -> None:
        self.on_plan_failed(reason, duration_ms)

    async def aon_goal_achieved(self, final_state: Any) -> None:
        self.on_goal_achieved(final_state)


def test_tracers_see_the_compensation(driver: Any) -> None:
    tracer = _Recorder()
    calls: Counter[str] = Counter()
    _run(driver, GoapGraph(_booking(calls), tracer=tracer), _goal())

    kinds = [e for e in tracer.events if e[0] == "replan"]
    assert kinds[-1][1][0] in ("compensation", str(ReplanKind.COMPENSATION))
    assert kinds[-1][1][1].startswith("compensation")
    assert ("achieved", None) not in tracer.events
    assert tracer.events[-1][0] == "failed"
    assert tracer.events[-1][1].startswith("compensated")


def test_the_policy_and_the_action_round_trip() -> None:
    policy = GoalPolicy(safe_goal=SAFE, compensate_with="any")
    assert GoalPolicy.from_dict(policy.to_dict()) == policy
    assert GoalSpec.from_dict(_goal().to_dict()) == _goal()

    action = ActionSpec("refund", {}, {"charged": False}, compensates="charge_card")
    assert action.compensates == ("charge_card",)
    assert ActionSpec.from_dict(action.to_dict()).compensates == ("charge_card",)


def test_bad_settings_are_rejected() -> None:
    with pytest.raises(ValueError, match="compensate_with"):
        GoalPolicy(compensate_with="some")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="safe_goal"):
        GoalPolicy(safe_goal={"charged": False})  # type: ignore[arg-type]
