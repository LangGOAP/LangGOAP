"""``distill_actions(requires=...)`` (#287): preconditions from a policy,
checked against the traces, instead of every invariant fact."""

from __future__ import annotations

from typing import Any

from langgoap.distill import (
    Trace,
    TraceStep,
    distill_actions,
    render_catalog,
    replay_fidelity,
)


def _step(
    node: str, before: dict[str, Any], update: dict[str, Any], error: str | None = None
) -> TraceStep:
    return TraceStep(node, before, update, error)


def _support_trace(order: str = "pending") -> Trace:
    """Look the user up, check the order, cancel it."""
    s0 = {"logged_in": False, "status": "unknown"}
    s1 = {"logged_in": True, "status": "unknown"}
    s2 = {"logged_in": True, "status": order}
    return Trace(
        s0,
        (
            _step("find_user", s0, {"logged_in": True}),
            _step("get_order", s1, {"status": order}),
            _step("cancel", s2, {"status": "cancelled"}),
        ),
        {"logged_in": True, "status": "cancelled"},
    )


FACTS = ["logged_in", "status"]


def _by_name(candidates: list[Any]) -> dict[str, Any]:
    return {c.name: c for c in candidates}


class TestWithoutRequires:
    def test_every_invariant_fact_is_a_precondition(self) -> None:
        found = _by_name(
            distill_actions([_support_trace(), _support_trace()], facts=FACTS)
        )
        # Sound, not minimal: the lookup only ever ran logged out.
        assert found["find_user"].preconditions == {
            "logged_in": False,
            "status": "unknown",
        }
        assert found["find_user"].dropped == {}


class TestWithRequires:
    REQUIRES = {
        "find_user": {},
        "get_order": {"logged_in": True},
        "cancel": {"logged_in": True, "status": "pending"},
        "list_products": {},
    }

    def test_the_policy_replaces_incidental_preconditions(self) -> None:
        found = _by_name(
            distill_actions([_support_trace()] * 2, facts=FACTS, requires=self.REQUIRES)
        )
        assert found["find_user"].preconditions == {}
        assert found["find_user"].dropped == {"logged_in": False, "status": "unknown"}
        assert found["get_order"].preconditions == {"logged_in": True}
        assert found["get_order"].dropped == {"status": "unknown"}
        assert found["cancel"].preconditions == {"logged_in": True, "status": "pending"}
        assert found["cancel"].effects == {"status": "cancelled"}

    def test_a_tool_that_never_ran_is_still_in_the_catalog(self) -> None:
        candidates = distill_actions(
            [_support_trace()], facts=FACTS, requires=self.REQUIRES
        )
        assert [c.name for c in candidates][-1] == "list_products"
        (listing,) = [c for c in candidates if c.name == "list_products"]
        assert (listing.preconditions, listing.effects, listing.observations) == (
            {},
            {},
            0,
        )
        assert "list_products: never observed" in render_catalog(candidates)

    def test_a_refused_run_supports_a_precondition(self) -> None:
        s = {"logged_in": True, "status": "delivered"}
        refused = Trace(
            s,
            (_step("cancel", s, {}, "Error: Non-pending order cannot be cancelled"),),
            s,
        )
        found = _by_name(
            distill_actions(
                [_support_trace(), refused],
                facts=FACTS,
                requires={"cancel": {"logged_in": True}},
            )
        )
        # The policy forgot the status; the refusal shows it matters.
        assert found["cancel"].preconditions == {"logged_in": True, "status": "pending"}
        assert found["cancel"].dropped == {}

    def test_other_failures_are_no_evidence(self) -> None:
        s = {"logged_in": True, "status": "delivered"}
        timeout = Trace(s, (_step("cancel", s, {}, "TimeoutError: timed out"),), s)
        found = _by_name(
            distill_actions(
                [_support_trace(), timeout],
                facts=FACTS,
                requires={"cancel": {"logged_in": True}},
            )
        )
        assert found["cancel"].preconditions == {"logged_in": True}
        assert found["cancel"].dropped == {"status": "pending"}

    def test_nodes_the_policy_does_not_name_keep_every_invariant(self) -> None:
        found = _by_name(
            distill_actions([_support_trace()], facts=FACTS, requires={"cancel": {}})
        )
        assert found["find_user"].preconditions == {
            "logged_in": False,
            "status": "unknown",
        }

    EARLY = Trace(
        {"logged_in": False, "status": "unknown"},
        (
            _step(
                "get_order",
                {"logged_in": False, "status": "unknown"},
                {"status": "pending"},
            ),
        ),
        {"logged_in": False, "status": "pending"},
    )

    def test_a_policy_broken_by_a_successful_run_still_holds(self) -> None:
        """An agent can break a policy its tools do not enforce and still
        succeed: the requirement stays, and replay reports the run."""
        candidates = distill_actions(
            [_support_trace(), self.EARLY], facts=FACTS, requires=self.REQUIRES
        )
        found = _by_name(candidates)
        assert found["get_order"].preconditions == {"logged_in": True}
        assert found["get_order"].contradicted == {"logged_in": True}
        report = replay_fidelity(candidates, [self.EARLY])
        assert report.valid == 0
        assert "precondition logged_in == True not met" in report.problems[0]
        assert "required, but a successful run had otherwise: logged_in=True" in (
            render_catalog(candidates)
        )

    def test_trusting_the_runs_drops_what_a_success_contradicts(self) -> None:
        """Where the environment refuses what its preconditions forbid, a
        success proves the fact is not needed (the version space proper)."""
        candidates = distill_actions(
            [_support_trace(), self.EARLY],
            facts=FACTS,
            requires=self.REQUIRES,
            trust="runs",
        )
        found = _by_name(candidates)
        assert found["get_order"].preconditions == {}
        assert found["get_order"].contradicted == {"logged_in": True}
        assert replay_fidelity(candidates, [_support_trace(), self.EARLY]).valid == 2

    def test_a_refusal_the_policy_explains_adds_nothing(self) -> None:
        s = {"logged_in": True, "status": "delivered"}
        refused = Trace(s, (_step("cancel", s, {}, "Error: cannot cancel"),), s)
        logged_out = {"logged_in": False, "status": "pending"}
        refused_out = Trace(
            logged_out, (_step("cancel", logged_out, {}, "Error: cannot cancel"),), s
        )
        found = _by_name(
            distill_actions(
                [_support_trace(), refused, refused_out],
                facts=FACTS,
                requires={"cancel": {"status": "pending"}},
            )
        )
        # The delivered refusal is explained by the policy's status; the
        # logged-out one only by logged_in, which is certain and joins.
        assert found["cancel"].preconditions == {"status": "pending", "logged_in": True}

    def test_a_refusal_with_every_precondition_held_is_unexplained(self) -> None:
        s = {"logged_in": True, "status": "pending"}
        refused = Trace(s, (_step("cancel", s, {}, "Error: cannot cancel twice"),), s)
        found = _by_name(
            distill_actions(
                [_support_trace(), refused],
                facts=FACTS,
                requires={"cancel": {"logged_in": True}},
            )
        )
        assert found["cancel"].preconditions == {"logged_in": True}
        assert found["cancel"].unexplained == ("Error: cannot cancel twice",)
        assert "refused, and no fact says why: Error: cannot cancel twice" in (
            render_catalog(list(found.values()))
        )

    def test_a_validation_error_is_about_arguments_not_state(self) -> None:
        s = {"logged_in": True, "status": "delivered"}
        invalid = Trace(
            s, (_step("cancel", s, {}, "ValidationError: reason is required"),), s
        )
        found = _by_name(
            distill_actions(
                [_support_trace(), invalid],
                facts=FACTS,
                requires={"cancel": {"logged_in": True}},
            )
        )
        assert found["cancel"].preconditions == {"logged_in": True}

    def test_the_catalog_says_what_was_dropped(self) -> None:
        candidates = distill_actions(
            [_support_trace()], facts=FACTS, requires=self.REQUIRES
        )
        text = render_catalog(candidates)
        assert "# always held, not required: logged_in=False, status='unknown'" in text
