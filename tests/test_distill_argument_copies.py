"""Facts a call sets to its own arguments, in ``distill_actions``.

``cancel_order(order_id, reason)`` writes the reason it is given; a return
writes the payment method and items it is given.  Learned as constants,
each recorded value would be an outcome of its own (or, when it never
repeats, data), and no goal could ask for a new one.  Learned as copies,
the value comes from the goal when the catalog is grounded.
"""

from __future__ import annotations

import json
from typing import Any

from langgoap.distill import (
    Trace,
    TraceStep,
    distill_actions,
    ground_catalog,
    render_catalog,
    replay_fidelity,
)
from langgoap.goal_inference import infer_goals

FAMILIES = {
    "order_status": "order_id",
    "order_reason": "order_id",
    "order_refund_to": "order_id",
    "order_returned": "order_id",
    "order_address": "order_id",
    "order_quantity": "order_id",
}


def _call(
    node: str,
    before: dict[str, Any],
    update: dict[str, Any],
    args: dict[str, Any],
) -> TraceStep:
    return TraceStep(node, before, update, args=args)


def _cancel(order: str, reason: str) -> Trace:
    s0 = {f"order_status[{order}]": "pending", f"order_reason[{order}]": None}
    update = {f"order_status[{order}]": "cancelled", f"order_reason[{order}]": reason}
    return Trace(
        s0,
        (_call("cancel", s0, update, {"order_id": order, "reason": reason}),),
        {**s0, **update},
    )


def _return(order: str, method: str, items: list[str]) -> Trace:
    s0 = {f"order_status[{order}]": "delivered"}
    update = {
        f"order_status[{order}]": "return requested",
        f"order_refund_to[{order}]": method,
        f"order_returned[{order}]": json.dumps(items, sort_keys=True),
    }
    args = {"order_id": order, "payment_method_id": method, "item_ids": items}
    return Trace(s0, (_call("return_items", s0, update, args),), {**s0, **update})


def _move(order: str, street: str, city: str, zip: str) -> Trace:
    s0 = {f"order_status[{order}]": "pending"}
    address = {"address1": street, "city": city, "zip": zip}
    update = {f"order_address[{order}]": json.dumps(address, sort_keys=True)}
    args = {"order_id": order, **address}
    return Trace(s0, (_call("change_address", s0, update, args),), {**s0, **update})


def _only(candidates: list[Any], name: str) -> Any:
    (found,) = [c for c in candidates if c.name == name]
    return found


class TestLearning:
    def test_a_value_the_call_was_given_is_copied_not_an_outcome(self) -> None:
        traces = [
            _cancel("#1", "no longer needed"),
            _cancel("#2", "ordered by mistake"),
        ]
        cancel = _only(distill_actions(traces, families=FAMILIES), "cancel")
        assert cancel.from_arguments == {"order_reason[order_id]": "reason"}
        assert cancel.effects == {"order_status[order_id]": "cancelled"}
        assert cancel.outcomes == ()

    def test_one_observation_is_enough_to_copy(self) -> None:
        """Seen once, the method is a copy, not the constant it was."""
        cancel = _only(
            distill_actions(
                [_return("#1", "paypal_9497703", ["5796612084"])], families=FAMILIES
            ),
            "return_items",
        )
        assert cancel.from_arguments == {
            "order_refund_to[order_id]": "payment_method_id",
            "order_returned[order_id]": "item_ids",
        }
        assert cancel.effects == {"order_status[order_id]": "return requested"}

    def test_a_value_that_never_repeats_is_a_copy_not_data(self) -> None:
        traces = [
            _move("#1", "1 Main St", "Austin", "78701"),
            _move("#2", "22 Oak Ave", "Boston", "02108"),
            _move("#3", "9 Elm Rd", "Denver", "80202"),
        ]
        move = _only(distill_actions(traces, families=FAMILIES), "change_address")
        assert move.from_arguments == {
            "order_address[order_id]": ("address1", "city", "zip")
        }
        assert move.data_keys == ()
        assert move.outcomes == ()

    def test_a_value_one_run_did_not_copy_stays_an_outcome(self) -> None:
        first = _cancel("#1", "no longer needed")
        step = first.steps[0]
        reworded = Trace(
            first.initial,
            (
                TraceStep(
                    step.node,
                    step.before,
                    step.update,
                    args={**step.args, "reason": "other"},
                ),
            ),
            first.final,
        )
        traces = [reworded, _cancel("#2", "ordered by mistake")]
        cancel = _only(distill_actions(traces, families=FAMILIES), "cancel")
        assert cancel.from_arguments == {}
        assert len(cancel.outcomes) == 2

    def test_a_coincidence_with_a_trivial_argument_is_not_a_copy(self) -> None:
        """``1`` matches too much to say the value came from the argument."""
        s0 = {"order_quantity[#1]": 2}
        update = {"order_quantity[#1]": 1}
        trace = Trace(
            s0, (_call("set_one", s0, update, {"order_id": "#1", "count": 1}),), update
        )
        found = _only(distill_actions([trace], families=FAMILIES), "set_one")
        assert found.from_arguments == {}
        assert found.effects == {"order_quantity[order_id]": 1}


class TestPlanning:
    def _catalog(self) -> list[Any]:
        traces = [
            _cancel("#1", "no longer needed"),
            _cancel("#2", "ordered by mistake"),
        ]
        return distill_actions(traces, families=FAMILIES)

    def test_determinized_takes_the_copied_value_it_is_given(self) -> None:
        cancel = _only(self._catalog(), "cancel")
        (spec,) = cancel.determinized({"order_reason[order_id]": "duplicate order"})
        assert spec.effects == {
            "order_status[order_id]": "cancelled",
            "order_reason[order_id]": "duplicate order",
        }
        (bare,) = cancel.determinized()
        assert bare.effects == {"order_status[order_id]": "cancelled"}

    def test_grounding_takes_the_value_from_the_goal(self) -> None:
        goal = {"order_status[#9]": "cancelled", "order_reason[#9]": "duplicate order"}
        (action,) = ground_catalog(
            self._catalog(), FAMILIES, {"order_id": ["#9"]}, goal=goal
        )
        assert action.effects == goal
        assert action.metadata["arguments"] == {
            "order_id": "#9",
            "reason": "duplicate order",
        }

    def test_grounding_without_the_value_leaves_the_copy_out(self) -> None:
        (action,) = ground_catalog(self._catalog(), FAMILIES, {"order_id": ["#9"]})
        assert action.effects == {"order_status[#9]": "cancelled"}
        assert action.metadata["arguments"] == {"order_id": "#9"}
        assert action.metadata["sets_from_arguments"] == {"order_reason[#9]": "reason"}

    def test_an_object_of_arguments_is_unpacked_for_the_call(self) -> None:
        traces = [_move("#1", "1 Main St", "Austin", "78701")]
        catalog = distill_actions(traces, families=FAMILIES)
        new = json.dumps(
            {"address1": "5 Pine Ct", "city": "Seattle", "zip": "98101"}, sort_keys=True
        )
        (action,) = ground_catalog(
            catalog, FAMILIES, {"order_id": ["#4"]}, goal={"order_address[#4]": new}
        )
        assert action.effects == {"order_address[#4]": new}
        assert action.metadata["arguments"] == {
            "order_id": "#4",
            "address1": "5 Pine Ct",
            "city": "Seattle",
            "zip": "98101",
        }

    def test_replay_checks_copies_and_reaches_the_recorded_goals(self) -> None:
        traces = [
            _cancel("#1", "no longer needed"),
            _cancel("#2", "ordered by mistake"),
            _move("#3", "1 Main St", "Austin", "78701"),
        ]
        catalog = distill_actions(traces, families=FAMILIES)
        report = replay_fidelity(catalog, traces, families=FAMILIES)
        assert (report.valid, report.reproduced, report.problems) == (3, 3, [])

    def test_replay_reports_a_write_that_is_not_the_argument(self) -> None:
        catalog = distill_actions(
            [_cancel("#1", "no longer needed")], families=FAMILIES
        )
        wrong = _cancel("#2", "ordered by mistake")
        step = wrong.steps[0]
        wrong = Trace(
            wrong.initial,
            (
                TraceStep(
                    step.node,
                    step.before,
                    step.update,
                    args={**step.args, "reason": "other"},
                ),
            ),
            wrong.final,
        )
        report = replay_fidelity(catalog, [wrong], families=FAMILIES)
        assert report.valid == 0
        assert "order_reason[#2]" in report.problems[0]


def test_goals_with_a_copied_value_are_plannable() -> None:
    """Without families the keys are flat, and the copy still plans."""
    traces = [_cancel("#1", "no longer needed"), _cancel("#2", "ordered by mistake")]
    catalog = distill_actions(traces)
    (cancel,) = catalog
    assert cancel.from_arguments == {
        "order_reason[#1]": "reason",
        "order_reason[#2]": "reason",
    }
    report = infer_goals(traces, candidates=catalog, min_support=1)
    assert report.goals
    assert all(goal.plannable == 1.0 for goal in report.goals)


def test_the_rendered_catalog_says_what_is_copied() -> None:
    traces = [
        _cancel("#1", "no longer needed"),
        _move("#3", "1 Main St", "Austin", "78701"),
    ]
    source = render_catalog(distill_actions(traces, families=FAMILIES))
    assert "# sets from its arguments: order_reason[order_id] = reason" in source
    assert (
        "# sets from its arguments: order_address[order_id] = "
        "{address1, city, zip}" in source
    )
