"""Entity-keyed fact families in ``distill_actions`` and replay (#294).

A family holds one fact per entity (``order_status[#1]``).  Induction
binds it to the call's argument that names the entity (lifted SAM: Juba,
Le and Stern, KR 2021), so a precondition reads "the status of the order
this call names", and facts about other orders do not bind.
"""

from __future__ import annotations

from typing import Any

from langgoap.distill import (
    ActionCandidate,
    Trace,
    TraceStep,
    distill_actions,
    ground_catalog,
    replay_fidelity,
)

FAMILIES = {"order_status": "order_id"}
FACTS = ["logged_in", "order_status"]


def _step(
    node: str,
    before: dict[str, Any],
    update: dict[str, Any],
    args: dict[str, Any],
    error: str | None = None,
) -> TraceStep:
    return TraceStep(node, before, update, error, args=args)


def _two_orders() -> Trace:
    """Look up two orders, cancel the pending one."""
    s0 = {"logged_in": True}
    s1 = {**s0, "order_status[#1]": "delivered"}
    s2 = {**s1, "order_status[#2]": "pending"}
    s3 = {**s2, "order_status[#2]": "cancelled"}
    return Trace(
        s0,
        (
            _step(
                "get_order", s0, {"order_status[#1]": "delivered"}, {"order_id": "#1"}
            ),
            _step("get_order", s1, {"order_status[#2]": "pending"}, {"order_id": "#2"}),
            _step("cancel", s2, {"order_status[#2]": "cancelled"}, {"order_id": "#2"}),
        ),
        s3,
    )


def _by_name(candidates: list[Any]) -> dict[str, Any]:
    return {c.name: c for c in candidates}


class TestBinding:
    def test_a_precondition_is_about_the_named_entity(self) -> None:
        found = _by_name(
            distill_actions([_two_orders()], facts=FACTS, families=FAMILIES)
        )
        # The delivered order #1 does not bind to cancel(#2).
        assert found["cancel"].preconditions == {
            "logged_in": True,
            "order_status[order_id]": "pending",
        }
        assert found["cancel"].effects == {"order_status[order_id]": "cancelled"}

    def test_a_lookup_of_an_unseen_order_needs_nothing_about_it(self) -> None:
        found = _by_name(
            distill_actions([_two_orders()], facts=FACTS, families=FAMILIES)
        )
        assert found["get_order"].preconditions == {"logged_in": True}
        assert found["get_order"].outcomes == (
            {"order_status[order_id]": "delivered"},
            {"order_status[order_id]": "pending"},
        )

    def test_without_families_the_entity_keys_are_flat_facts(self) -> None:
        found = _by_name(
            distill_actions([_two_orders()], facts=["logged_in", "order_status[#1]"])
        )
        assert "order_status[order_id]" not in found["cancel"].preconditions
        assert found["cancel"].preconditions["order_status[#1]"] == "delivered"

    def test_facts_name_a_family_by_its_name(self) -> None:
        found = _by_name(
            distill_actions([_two_orders()], facts=["order_status"], families=FAMILIES)
        )
        assert found["cancel"].preconditions == {"order_status[order_id]": "pending"}

    def test_requires_uses_the_lifted_key(self) -> None:
        found = _by_name(
            distill_actions(
                [_two_orders()],
                facts=FACTS,
                families=FAMILIES,
                requires={"cancel": {"order_status[order_id]": "pending"}},
            )
        )
        assert found["cancel"].preconditions == {"order_status[order_id]": "pending"}
        assert found["cancel"].dropped == {"logged_in": True}


class TestReplay:
    def test_a_lifted_catalog_replays_entity_keyed_traces(self) -> None:
        candidates = distill_actions([_two_orders()], facts=FACTS, families=FAMILIES)
        report = replay_fidelity(candidates, [_two_orders()], families=FAMILIES)
        assert (report.valid, report.reproduced, report.problems) == (1, 1, [])

    def test_ground_catalog_expands_only_known_entities(self) -> None:
        lifted = ActionCandidate(
            "cancel",
            {"order_status[order_id]": "pending"},
            {"order_status[order_id]": "cancelled"},
        )
        actions = ground_catalog([lifted], FAMILIES, {"order_id": ["#1", "#2"]})
        assert [action.name for action in actions] == [
            "cancel[order_id='#1']",
            "cancel[order_id='#2']",
        ]
        assert actions[0].preconditions == {"order_status[#1]": "pending"}
        assert actions[1].effects == {"order_status[#2]": "cancelled"}

    def test_ground_catalog_rejects_missing_entity_universe(self) -> None:
        lifted = ActionCandidate("cancel", {}, {"order_status[order_id]": "cancelled"})
        import pytest

        with pytest.raises(ValueError, match="missing argument 'order_id'"):
            ground_catalog([lifted], FAMILIES, {})

    def test_cancelling_an_order_that_is_not_pending_breaks_the_precondition(
        self,
    ) -> None:
        candidates = distill_actions([_two_orders()], facts=FACTS, families=FAMILIES)
        s0 = {"logged_in": True, "order_status[#1]": "delivered"}
        wrong = Trace(
            s0,
            (
                _step(
                    "cancel", s0, {"order_status[#1]": "cancelled"}, {"order_id": "#1"}
                ),
            ),
            {**s0, "order_status[#1]": "cancelled"},
        )
        report = replay_fidelity(candidates, [wrong], families=FAMILIES)
        assert report.valid == 0
        assert any(
            "precondition order_status[#1] == 'pending' not met (was 'delivered')"
            in problem
            for problem in report.problems
        )
        assert report.reproduced == 0

    def test_a_call_that_names_no_entity_cannot_meet_the_precondition(self) -> None:
        candidates = distill_actions([_two_orders()], facts=FACTS, families=FAMILIES)
        s0 = {"logged_in": True}
        blind = Trace(s0, (_step("cancel", s0, {}, {}),), s0)
        report = replay_fidelity(candidates, [blind], families=FAMILIES)
        assert (
            "precondition order_status[order_id] == 'pending' not met (was unset)"
            in (report.problems[0])
        )

    def test_the_state_threads_across_entities(self) -> None:
        """Cancelling #2 changes only #2's key, so a later cancellation of
        #3 checks #3's status, which its own lookup set."""
        candidates = distill_actions([_two_orders()], facts=FACTS, families=FAMILIES)
        trace = _two_orders()
        s3 = trace.final
        s4 = {**s3, "order_status[#3]": "pending"}
        more = Trace(
            trace.initial,
            (*trace.steps,
             _step("get_order", s3, {"order_status[#3]": "pending"}, {"order_id": "#3"}),
             _step("cancel", s4, {"order_status[#3]": "cancelled"}, {"order_id": "#3"})),
            {**s4, "order_status[#3]": "cancelled"},
        )  # fmt: skip
        report = replay_fidelity(candidates, [more], families=FAMILIES)
        assert (report.valid, report.problems) == (1, [])


def test_args_are_part_of_a_step() -> None:
    a = TraceStep("get_order", {}, {}, args={"order_id": "#1"})
    assert a != TraceStep("get_order", {}, {}, args={"order_id": "#2"})
    assert TraceStep("n", {}, {}) == TraceStep("n", {}, {}, args={})


def test_a_lookup_that_mentions_other_entities_discovers_them() -> None:
    """Listing a user's orders writes keys for orders the call does not
    name: they join the replayed state, but are not the call's effect."""
    s0 = {"logged_in": True}
    listed = {"order_status[#1]": "pending", "order_status[#2]": "delivered"}
    s1 = {**s0, **listed}
    trace = Trace(
        s0,
        (
            _step("list_orders", s0, listed, {"user_id": "u"}),
            _step("cancel", s1, {"order_status[#1]": "cancelled"}, {"order_id": "#1"}),
        ),
        {**s1, "order_status[#1]": "cancelled"},
    )
    candidates = distill_actions([trace], facts=FACTS, families=FAMILIES)
    found = _by_name(candidates)
    assert found["list_orders"].effects == {}
    assert found["cancel"].preconditions["order_status[order_id]"] == "pending"
    report = replay_fidelity(candidates, [trace], families=FAMILIES)
    assert report.valid == 1
    # `list_orders` observes entity facts but doesn't bind to one entity. Its
    # observation is replayed into state, though this catalog cannot plan the
    # observation from an initially empty state.
    assert report.reproduced == 0
