"""The supply-chain what-if notebook's interactions (#272).

``examples/tutorials/supply_chain_what_if.ipynb`` shows what these tests
check: scenarios through the real runtime, a recalibrating policy against
a static one after an unannounced price rise, and a knob search whose
front beats the hand configuration.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "examples" / "tutorials"))

from tutorial_examples.supply_chain_what_if import (  # noqa: E402
    GOAL,
    OUTAGE,
    PEAK,
    PRICES,
    RECALIBRATING,
    RISE_AT,
    SCENARIOS,
    START,
    STATIC,
    TWIN,
    catalog,
    space,
)

from langgoap.simulation import simulate  # noqa: E402

BASE_PLAN = (
    "check_preferred_vendor",
    "negotiate_terms",
    "place_purchase_order",
    "arrange_standard_shipping",
    "confirm_fulfillment",
)


@pytest.fixture(scope="module")
def report():  # type: ignore[no-untyped-def]
    return simulate(
        catalog(), GOAL, start=START, twin=TWIN, scenarios=SCENARIOS,
        policies=[STATIC, RECALIBRATING], runs=120, seeds=3,
    )  # fmt: skip


def test_the_baseline_ships_standard_from_the_preferred_vendor(report) -> None:  # type: ignore[no-untyped-def]
    assert set(report.plans(scenario="baseline", policy="static")) == {BASE_PLAN}
    full = sum(PRICES[a] for a in BASE_PLAN)
    clean = [
        r
        for r in report.select(scenario="baseline", policy="static")
        if r.failures == 0
    ]
    assert clean and all(r.cost == pytest.approx(full) for r in clean)


def test_an_announced_surcharge_switches_to_express_for_the_season(report) -> None:  # type: ignore[no-untyped-def]
    for r in report.select(scenario="peak_season", policy="static"):
        express = "arrange_express_shipping" in (r.first_plan or ())
        assert express == (r.run in PEAK)


def test_an_outage_is_survived_by_replanning_to_express(report) -> None:  # type: ignore[no-untyped-def]
    during = report.select(scenario="carrier_outage", policy="static", runs=OUTAGE)
    # Express is 2% flaky too, so a run now and then loses both bookings.
    assert sum(r.success for r in during) / len(during) >= 0.95
    for r in during:
        if not r.success:
            continue
        assert r.executed.index("arrange_standard_shipping") < r.executed.index(
            "arrange_express_shipping"
        )
    # The failed booking is paid for too.
    paid = [r.cost for r in during if r.success]
    assert (
        min(paid)
        >= sum(PRICES[a] for a in BASE_PLAN) + PRICES["arrange_express_shipping"]
    )


def test_recalibrating_finds_the_cheaper_vendor_after_a_silent_rise(report) -> None:  # type: ignore[no-untyped-def]
    after = range(RISE_AT + 20, 120)
    static = report.plans(scenario="price_rise", policy="static", runs=after)
    assert all(p[0] == "check_preferred_vendor" for p in static)
    learned = report.plans(scenario="price_rise", policy="recalibrating", runs=after)
    assert all(p[0] == "search_alternate_vendors" for p in learned)
    diff = report.compare(
        ("price_rise", "recalibrating"), ("price_rise", "static"), runs=after
    )
    assert diff.high < 0


def test_the_knob_search_beats_the_hand_configuration() -> None:
    pytest.importorskip("optuna")
    from langgoap.optimization import optimize

    result = optimize(
        catalog(), GOAL, space, start=START, twin=TWIN, scenarios=SCENARIOS,
        trials=6, runs=60, seeds=2, sampler_seed=3, baseline=STATIC,
    )  # fmt: skip
    assert result.front
    better = result.beats_baseline()
    assert better
    assert all(t.params["recalibrate"] for t in better)
