"""A broken contract is a modeling error, not a world failure (#137).

Every failed :class:`ActionResult` carries a typed ``failure_kind``:

* ``transient``: ``execute`` raised (retried, then blacklisted);
* ``rejected``: the action's ``effect_validator`` refused the outcome;
* ``contract_violation``: under ``effect_mode="declared"`` the returned dict
  does not set a declared effect key, a bug in the action, so it is
  blacklisted at once, explained as such, and raised under
  ``strict_contracts=True``;
* ``guard_denied`` / ``human_denied``: policy decisions.

The control flow keys on the kind, not on a prefix of the error text.
"""

from __future__ import annotations

from typing import Any

import pytest

from langgoap import (
    ActionResult,
    ActionSpec,
    FailureKind,
    FunctionalGuard,
    GoalPolicy,
    GoalSpec,
    GoapGraph,
    GuardResult,
    GuardSeverity,
)
from langgoap.actions import ActionContractError
from tests.parity import Resume, Start

GOAL = GoalSpec(conditions={"open": True})


def _partial(ws: dict[str, Any]) -> dict[str, Any]:
    return {"door_log": "opened"}  # forgets the declared ``open``


def _cheap_but_broken(**kwargs: Any) -> ActionSpec:
    return ActionSpec(
        name="push_door",
        effects={"open": True},
        cost=1.0,
        execute=_partial,
        **kwargs,
    )


def _expensive() -> ActionSpec:
    return ActionSpec(
        name="call_locksmith",
        effects={"open": True},
        cost=10.0,
        execute=lambda ws: {"open": True},
    )


def _failures(result: Any) -> list[Any]:
    return [r for r in result["execution_history"] if not r.success]


# --------------------------------------------------------------------------- contract


def test_a_partial_dict_is_a_contract_violation_named_with_its_remedy(
    driver: Any,
) -> None:
    result = driver.invoke(GoapGraph([_cheap_but_broken()]), GOAL, {})

    (failure,) = _failures(result)
    assert failure.failure_kind is FailureKind.CONTRACT_VIOLATION
    assert "['open']" in failure.error
    assert 'effect_mode="merged"' in failure.error


def test_a_contract_violation_is_not_retried(driver: Any) -> None:
    calls: list[int] = []

    def counting(ws: dict[str, Any]) -> dict[str, Any]:
        calls.append(1)
        return {"door_log": "opened"}

    action = ActionSpec(
        name="push_door", effects={"open": True}, execute=counting, max_retries=3
    )
    result = driver.invoke(GoapGraph([action]), GOAL, {})

    assert len(calls) == 1  # a bug answers the same every time
    assert result["blacklisted_actions"] == ["push_door"]


def test_the_explanation_names_the_broken_contract_not_max_retries(
    driver: Any,
) -> None:
    result = driver.invoke(GoapGraph([_cheap_but_broken()]), GOAL, {})

    assert result.status == "no_plan"
    explanation = result["no_plan_explanation"]
    assert explanation["contract_violations"] == ["push_door"]
    suggestion = explanation["suggestion"]
    assert "push_door" in suggestion
    assert "contract" in suggestion
    assert 'effect_mode="merged"' in suggestion
    assert "max_retries" not in suggestion


def test_the_fallback_runs_and_the_violation_stays_on_record(driver: Any) -> None:
    graph = GoapGraph([_cheap_but_broken(), _expensive()])
    result = driver.invoke(graph, GOAL, {})

    assert result.status == "goal_achieved"
    assert result.actions[-1] == "call_locksmith"
    assert [r.failure_kind for r in _failures(result)] == [
        FailureKind.CONTRACT_VIOLATION
    ]


def test_strict_contracts_raise_instead_of_routing_around(driver: Any) -> None:
    graph = GoapGraph([_cheap_but_broken(), _expensive()], strict_contracts=True)

    with pytest.raises(ActionContractError, match=r"push_door.*\['open'\]"):
        driver.invoke(graph, GOAL, {})


def test_strict_contracts_leave_a_world_failure_alone(driver: Any) -> None:
    def flaky(ws: dict[str, Any]) -> dict[str, Any]:
        raise ConnectionError("rate limited")

    broken = ActionSpec(name="push_door", effects={"open": True}, execute=flaky)
    graph = GoapGraph([broken, _expensive()], strict_contracts=True)
    result = driver.invoke(graph, GOAL, {})

    assert result.status == "goal_achieved"
    assert [r.failure_kind for r in _failures(result)] == [FailureKind.TRANSIENT]


def test_merged_effects_accept_a_partial_dict(driver: Any) -> None:
    graph = GoapGraph([_cheap_but_broken()], effect_mode="merged")
    result = driver.invoke(graph, GOAL, {})

    assert result.status == "goal_achieved"
    assert result["world_state"] == {"open": True, "door_log": "opened"}


def test_none_means_the_declared_effects_happened(driver: Any) -> None:
    action = ActionSpec(
        name="push_door", effects={"open": True}, execute=lambda ws: None
    )
    result = driver.invoke(GoapGraph([action]), GOAL, {})

    assert result.status == "goal_achieved"
    assert result["world_state"] == {"open": True}


# --------------------------------------------------------------------------- the other kinds


def test_an_exception_is_transient(driver: Any) -> None:
    def boom(ws: dict[str, Any]) -> dict[str, Any]:
        raise TimeoutError("slow")

    action = ActionSpec(name="push_door", effects={"open": True}, execute=boom)
    result = driver.invoke(GoapGraph([action]), GOAL, {})

    assert {r.failure_kind for r in _failures(result)} == {FailureKind.TRANSIENT}
    assert "max_retries" in result["no_plan_explanation"]["suggestion"]


def test_a_validator_refusal_is_rejected(driver: Any) -> None:
    action = ActionSpec(
        name="push_door",
        effects={"open": True},
        execute=lambda ws: {"open": True},
        effect_validator=lambda pre, post: False,
    )
    result = driver.invoke(GoapGraph([action]), GOAL, {})

    assert {r.failure_kind for r in _failures(result)} == {FailureKind.REJECTED}


def test_a_guard_block_is_guard_denied(driver: Any) -> None:
    guard = FunctionalGuard(
        "closed_hours",
        lambda action, ws: GuardResult(
            passed=False, message="after hours", severity=GuardSeverity.BLOCK
        ),
    )
    action = ActionSpec(
        name="push_door", effects={"open": True}, execute=lambda ws: {"open": True}
    )
    result = driver.invoke(GoapGraph([action], guards=[guard]), GOAL, {})

    assert [r.failure_kind for r in _failures(result)] == [FailureKind.GUARD_DENIED]


def test_an_operator_denial_is_human_denied(driver: Any) -> None:
    action = ActionSpec(
        "push_door",
        {"open": False},
        {"open": True},
        require_human_approval=True,
    )
    goal = GoalSpec(conditions={"open": True}, policy=GoalPolicy(max_replans=0))
    graph = GoapGraph([action], goal=goal)
    outcomes = driver.run(graph, [Start({"open": False}), Resume(False)])

    result = outcomes[-1].result
    assert [r.failure_kind for r in _failures(result)] == [FailureKind.HUMAN_DENIED]
    assert result["no_plan_explanation"]["denied_actions"] == ["push_door"]


# --------------------------------------------------------------------------- everywhere


def test_a_parallel_wave_blacklists_a_broken_member_at_once(driver: Any) -> None:
    calls: list[str] = []

    def broken(ws: dict[str, Any]) -> dict[str, Any]:
        calls.append("lights")
        return {"log": "flicked"}

    def boom(ws: dict[str, Any]) -> dict[str, Any]:
        raise ConnectionError("down")

    lights = ActionSpec(
        name="lights", effects={"lit": True}, execute=broken, max_retries=3
    )
    door = ActionSpec(name="door", effects={"open": True}, execute=boom, max_retries=3)
    goal = GoalSpec(
        conditions={"lit": True, "open": True}, policy=GoalPolicy(max_replans=0)
    )
    result = driver.invoke(GoapGraph([lights, door], executor="parallel"), goal, {})

    assert calls == ["lights"]
    assert result["action_failure_counts"]["lights"] > lights.max_retries
    assert "lights" in result["blacklisted_actions"]
    kinds = {r.action_name: r.failure_kind for r in _failures(result)}
    assert kinds == {
        "lights": FailureKind.CONTRACT_VIOLATION,
        "door": FailureKind.TRANSIENT,
    }


def test_the_kind_survives_a_checkpoint_round_trip() -> None:
    record = ActionResult(
        "push_door", False, error="boom", failure_kind=FailureKind.CONTRACT_VIOLATION
    )
    data = record.to_dict()

    assert data["failure_kind"] == "contract_violation"
    assert ActionResult.from_dict(data) == record


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        ("human_approval_denied: not today", FailureKind.HUMAN_DENIED),
        ("guard_blocked: after hours", FailureKind.GUARD_DENIED),
        (
            "Effect validation failed: execute() returned a dict that does not "
            "set the declared effect key(s) ['open']",
            FailureKind.CONTRACT_VIOLATION,
        ),
        ("Effect validation failed", FailureKind.REJECTED),
        ("rate limited", FailureKind.TRANSIENT),
    ],
)
def test_a_record_from_an_older_checkpoint_gets_its_kind(
    error: str, kind: FailureKind
) -> None:
    legacy = {"action_name": "push_door", "success": False, "error": error}

    assert ActionResult.from_dict(legacy).failure_kind is kind


def test_a_success_has_no_kind() -> None:
    record = ActionResult.from_dict({"action_name": "a", "success": True})
    assert record.failure_kind is None


def test_the_tracer_sees_the_kind() -> None:
    from langgoap.tracing._helpers import describe_result

    record = ActionResult("push_door", False, error="x", failure_kind="rejected")
    assert describe_result(record)["failure_kind"] == "rejected"
