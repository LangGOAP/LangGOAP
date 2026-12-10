"""The supply-chain domain as a what-if study (#272).

The catalog is the screencast's (``examples/screencast/supply_chain``): get a
quote from the preferred vendor or an alternate, negotiate, place the
order, ship standard or express, confirm.  Costs are dollars per attempt;
latency is simulated delivery time.  The twin says what each action really
does, and the scenarios change that world: a peak-season surcharge on
standard freight that the carrier announces, a standard-carrier outage,
and a preferred-vendor price rise nobody announces.
"""

from __future__ import annotations

import dataclasses
from typing import Any

from langgoap import ActionSpec, GoalSpec
from langgoap.calibration import build_snapshot
from langgoap.simulation import (
    ActionTruth,
    FailureRate,
    Policy,
    PriceChange,
    Scenario,
    Twin,
)

GOAL = GoalSpec(conditions={"order_fulfilled": True})
START = {"order_received": True}

#: Dollars per attempt.
PRICES = {
    "check_preferred_vendor": 6000.0,
    "search_alternate_vendors": 7500.0,
    "negotiate_terms": 50.0,
    "place_purchase_order": 50.0,
    "arrange_standard_shipping": 300.0,
    "arrange_express_shipping": 1200.0,
    "confirm_fulfillment": 50.0,
}

HOUR_MS = 3_600_000.0

PEAK = range(50, 100)
OUTAGE = range(30, 50)
RISE_AT = 40


def catalog() -> list[ActionSpec]:
    """The screencast's actions, with dollar costs."""

    def action(name: str, pre: str, eff: str) -> ActionSpec:
        return ActionSpec(name, {pre: True}, {eff: True}, cost=PRICES[name])

    return [
        action("check_preferred_vendor", "order_received", "vendor_quoted"),
        action("search_alternate_vendors", "order_received", "vendor_quoted"),
        action("negotiate_terms", "vendor_quoted", "terms_agreed"),
        action("place_purchase_order", "terms_agreed", "order_placed"),
        action("arrange_standard_shipping", "order_placed", "shipment_scheduled"),
        action("arrange_express_shipping", "order_placed", "shipment_scheduled"),
        action("confirm_fulfillment", "shipment_scheduled", "order_fulfilled"),
    ]


#: What the actions really do: the declared prices, a little flakiness,
#: and delivery times (standard freight three days, express one).
TWIN = Twin(
    truths={
        name: ActionTruth(
            cost=price,
            failure_rate=0.02 if "shipping" in name else 0.0,
            latency_ms=(
                72 * HOUR_MS
                if name == "arrange_standard_shipping"
                else 24 * HOUR_MS if name == "arrange_express_shipping" else HOUR_MS
            ),
        )
        for name, price in PRICES.items()
    }
)

SCENARIOS = [
    Scenario("baseline"),
    # The carrier announces it: the surcharge is a fact the planner reads.
    Scenario(
        "peak_season",
        (
            PriceChange(
                "arrange_standard_shipping", 4.5, start=PEAK.start, end=PEAK.stop,
                known=True,
            ),
        ),
    ),  # fmt: skip
    Scenario(
        "carrier_outage",
        (
            FailureRate(
                "arrange_standard_shipping", 1.0, start=OUTAGE.start, end=OUTAGE.stop
            ),
        ),
    ),
    # Nobody announces it: only the bills change.
    Scenario(
        "price_rise", (PriceChange("check_preferred_vendor", 1.4, start=RISE_AT),)
    ),
]


def recalibrate_recent(window: int) -> Any:
    """Re-measure costs from the last ``window`` runs this policy saw."""

    def recalibrate(
        actions: list[ActionSpec], observations: list[dict[str, Any]]
    ) -> list[ActionSpec]:
        if not observations:
            return actions
        last = observations[-1]["run"]
        recent = [o for o in observations if o["run"] > last - window]
        return build_snapshot(recent).apply_costs(actions)

    return recalibrate


STATIC = Policy("static")
RECALIBRATING = Policy(
    "recalibrating", recalibrate_every=10, recalibrate=recalibrate_recent(10)
)


def express_bias(factor: float) -> Any:
    """Scale the planner's cost for express shipping (a knob)."""

    def prepare(actions: list[ActionSpec]) -> list[ActionSpec]:
        return [
            (
                dataclasses.replace(a, cost=a.cost * factor)
                if a.name == "arrange_express_shipping" and isinstance(a.cost, float)
                else a
            )
            for a in actions
        ]

    return prepare


def space(trial: Any) -> Policy:
    """The knobs: an express bias, and whether (and how often) to
    recalibrate costs from recent runs."""
    bias = trial.suggest_float("express_bias", 0.25, 2.0)
    if trial.suggest_categorical("recalibrate", [False, True]):
        every = trial.suggest_int("every", 5, 30, step=5)
        return Policy(
            "p",
            prepare=express_bias(bias),
            recalibrate_every=every,
            recalibrate=recalibrate_recent(every),
        )
    return Policy("p", prepare=express_bias(bias))
