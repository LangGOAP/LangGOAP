"""Unit tests for the numeric-effect helpers in ``langgoap.predicates`` (#157)."""

from __future__ import annotations

from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType
from typing import Any

import pytest

from langgoap import ActionSpec
from langgoap.predicates import (
    Absent,
    AnyOf,
    Dec,
    Eq,
    Ge,
    Gt,
    In,
    Inc,
    Le,
    Lt,
    Not,
    can_reach,
    decode_effects,
    describe_effect,
    effect_may_break,
    effect_may_satisfy,
    encode_effects,
    number_may_satisfy,
    resolve_effects,
)


def test_resolve_effects_counts_from_the_state_and_from_zero() -> None:
    effects = {"a": Inc(2), "b": Dec(1), "c": "set"}
    assert resolve_effects({"a": 3}, effects) == {"a": 5, "b": -1, "c": "set"}


def test_resolve_effects_returns_plain_effects_untouched() -> None:
    effects = MappingProxyType({"a": 1})
    assert resolve_effects({}, effects) is effects


def test_resolve_effects_keeps_the_number_type() -> None:
    out = resolve_effects(
        {"f": Fraction(1, 3), "d": Decimal("1.5"), "x": 1.5},
        {"f": Inc(1), "d": Dec(1), "x": Inc(1)},
    )
    assert out == {"f": Fraction(4, 3), "d": Decimal("0.5"), "x": 2.5}


@pytest.mark.parametrize("held", [None, True, "3", (1,)])
def test_resolve_effects_refuses_a_non_number(held: Any) -> None:
    with pytest.raises(TypeError, match="needs a number"):
        resolve_effects({"a": held}, {"a": Inc(1)})


def test_get_effects_resolves_static_and_dynamic_numeric_effects() -> None:
    static = ActionSpec("s", {}, {"n": Inc(1), "flag": True})
    assert dict(static.get_effects({"n": 4})) == {"n": 5, "flag": True}
    assert dict(static.effects) == {"n": Inc(1), "flag": True}  # type: ignore[arg-type]
    dynamic = ActionSpec(
        "d", {}, lambda s: {"n": Dec(s["step"])}, effect_keys=frozenset({"n"})
    )
    assert dict(dynamic.get_effects({"n": 4, "step": 3})) == {"n": 1}


@pytest.mark.parametrize(
    ("condition", "may"),
    [
        (Ge(3), True),
        (Eq(2.5), True),
        (3, True),
        (In(1, "a"), True),
        (Eq(True), False),
        ("high", False),
        (Absent(), False),
        (Not(Absent()), True),
        (AnyOf(Gt(10), Lt(-10)), True),
    ],
)
def test_an_increment_may_satisfy_what_some_number_satisfies(
    condition: Any, may: bool
) -> None:
    assert effect_may_satisfy(condition, Inc(1)) is may
    assert effect_may_satisfy(condition, Dec(1)) is may


def test_an_increment_may_break_what_some_number_fails() -> None:
    assert effect_may_break(Ge(3), Inc(1))
    assert not effect_may_break(Not(Eq("x")), Inc(1))
    assert not effect_may_break(Not(Absent()), Dec(1))
    assert effect_may_break(Ge(3), 2) and not effect_may_break(Ge(3), 4)


def test_number_may_satisfy_by_direction() -> None:
    assert number_may_satisfy(Ge(20), above=5)
    assert not number_may_satisfy(Lt(3), above=5)
    assert number_may_satisfy(Lt(3), below=5)
    assert not number_may_satisfy(Eq(5), above=5)
    assert number_may_satisfy(In(5, 7), above=5)
    assert number_may_satisfy(Le(Decimal("5.5")), below=Decimal(6))


@pytest.mark.parametrize(
    ("condition", "effects", "start", "reachable"),
    [
        (Ge(20), [Inc(1)], (True, 5), True),
        (Lt(3), [Inc(1)], (True, 5), False),
        (Lt(3), [Dec(1)], (True, 5), True),
        (Lt(3), [Inc(1), 0], (True, 5), True),  # an assignment is a seed
        (Ge(1), [Dec(1)], (False, None), False),  # counts from 0, downwards
        (Ge(1), [Inc(1)], (False, None), True),
        (Eq(5), [Inc(1), Dec(1)], (True, 9), True),
        (Ge(1), [Inc(1)], (True, "x"), False),  # nothing numeric to count from
        (Ge(1), [Inc(1)], None, True),  # unknown start: any number
        ("done", [Inc(1)], (True, 0), False),
        (Eq(True), ["x", True], (True, 0), True),
    ],
)
def test_can_reach_checks_numeric_effects_by_direction(
    condition: Any, effects: list[Any], start: Any, reachable: bool
) -> None:
    assert can_reach(condition, effects, start=start) is reachable


def test_effects_encode_to_json_and_back() -> None:
    effects = {"a": Inc(1), "b": Dec(2.5), "c": "x"}
    encoded = encode_effects(effects)
    assert encoded["a"] == {"__langgoap_effect__": "Inc", "amount": 1}
    assert decode_effects(encoded) == effects
    with pytest.raises(ValueError, match="unknown numeric effect"):
        decode_effects({"a": {"__langgoap_effect__": "Mul", "amount": 2}})


def test_describe_effect() -> None:
    assert describe_effect("n", Inc(1)) == "n += 1"
    assert describe_effect("n", Dec(0.5)) == "n -= 0.5"
    assert describe_effect("n", 3) == "n = 3"


def test_validate_effects_of_a_class_action_resolves_increments() -> None:
    from langgoap import GoapAction

    class Bump(GoapAction):
        preconditions: dict[str, Any] = {}
        effects: dict[str, Any] = {"n": Inc(1)}

        def execute(self, world_state: dict[str, Any]) -> None:
            return None

    assert Bump().validate_effects({"n": 1}, {"n": 2})
    assert not Bump().validate_effects({"n": 1}, {"n": 1})
