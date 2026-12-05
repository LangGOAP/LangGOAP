"""Predicates as condition values (#157).

A precondition or goal condition maps a key to a value, and the condition
holds when the key is set to that value.  A :class:`Predicate` in place of
the value says more about that one key::

    from langgoap.predicates import Absent, AnyOf, Ge, In, Not

    ActionSpec(
        "escalate",
        preconditions={
            "wait_minutes": Ge(20),            # a threshold
            "kitchen": In("late", "failed"),   # membership
            "credited": Not(True),             # anything but True, unset included
            "ticket": Absent(),                # not set
        },
        effects={"escalated": True},
    )
    GoalSpec({"status": AnyOf(In("ready", "served"), Absent())})

The algebra is closed (no user subclasses) so the planner can still hash
conditions, prune by key, estimate distances and explain failures; a
callable condition would defeat all four.  Sensors and condition
resolvers remain the escape hatch for anything else.

=====================  ==========================================
Predicate              Holds when the key ...
=====================  ==========================================
plain value ``v``      is set and ``== v`` (unchanged)
``Eq(v)``              is set and equals ``v``, same type
``Gt / Ge / Lt / Le``  is set to a number that compares
``In(v1, v2, ...)``    is set and equals one of the values
``Not(p)``             does not satisfy ``p`` (unset satisfies ``Not(v)``)
``Absent()``           is not set
``AnyOf(p1, p2, ...)`` satisfies at least one option
=====================  ==========================================

Inside a predicate equality is strict: ``True`` does not equal ``1``;
``int`` and ``float`` count as one numeric type, and ``bool`` is not a
number.  A plain value inside ``Not``, ``In`` or ``AnyOf`` means
``Eq(value)``.  Predicates are conditions only: an effect sets a value.

See ``docs/design/condition-predicates.md`` for the design and the later
phases (closed-world goals, numeric effects, strict plain equality).
"""

from __future__ import annotations

import json
import math
import numbers
import typing
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

__all__ = [
    "Absent",
    "AnyOf",
    "Eq",
    "Ge",
    "Gt",
    "In",
    "Le",
    "Lt",
    "Not",
    "Predicate",
    "canonical_condition",
    "closed_world_condition",
    "closed_world_conditions",
    "condition_implies",
    "condition_met",
    "decode_condition",
    "decode_conditions",
    "describe_condition",
    "encode_condition",
    "encode_conditions",
    "is_satisfiable",
    "is_satisfiable_when_present",
    "satisfied_by",
    "strict_key",
]

_TAG = "__langgoap_predicate__"


def _is_number(value: typing.Any) -> bool:
    """A real number that is not a bool: ``int``, ``float``, numpy scalars,
    ``Fraction``, ``Decimal``."""
    return isinstance(value, (numbers.Real, Decimal)) and not isinstance(value, bool)


def _strict_eq(a: typing.Any, b: typing.Any) -> bool:
    """Equality where ``True != 1`` but ``2 == 2.0``, also inside tuples."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if _is_number(a) and _is_number(b):
        return bool(a == b)
    if type(a) is tuple and type(b) is tuple:
        return len(a) == len(b) and all(map(_strict_eq, a, b))
    return type(a) is type(b) and bool(a == b)


def strict_key(value: typing.Any) -> typing.Any:
    """What strict equality compares: a type class and the value.

    Two values are strictly equal exactly when their keys are equal, so the
    planner keys states and producible values by it when predicates are in
    play (``0`` and ``False`` differ, ``(0,)`` and ``(False,)`` too).

    Equal numbers hash alike across types (``hash(2) == hash(2.0) ==
    hash(Decimal(2))``), so one ``float`` class covers them all.
    """
    if isinstance(value, bool):
        return (bool, value)
    if _is_number(value):
        return (float, value)
    if type(value) is tuple:
        return (tuple, tuple(strict_key(v) for v in value))
    return (type(value), value)


_key = strict_key


def _reject_nan(owner: str, value: typing.Any) -> None:
    if type(value) is tuple:
        for item in value:
            _reject_nan(owner, item)
    elif _is_number(value) and value != value:
        raise ValueError(f"{owner}(NaN) never holds: NaN equals nothing")


def canonical_condition(condition: typing.Any) -> typing.Any:
    """A JSON value that is the same for equal predicates, for stable hashes.

    Integral numbers become ``int`` (``Eq(1) == Eq(1.0)``), bools stay bools
    (``Eq(1) != Eq(True)``), and the options of ``In`` and ``AnyOf`` are
    sorted.  A plain value is returned unchanged.
    """
    if not isinstance(condition, Predicate):
        return condition
    args = [_canonical_arg(a) for a in condition._args()]
    if isinstance(condition, (In, AnyOf)):
        args.sort(key=lambda a: json.dumps(a, sort_keys=True, default=str))
    return {_TAG: type(condition).__name__, "args": args}


def _canonical_arg(value: typing.Any) -> typing.Any:
    if isinstance(value, Predicate):
        return canonical_condition(value)
    if _is_number(value):
        if math.isfinite(value) and value == int(value):
            return int(value)
        return float(value)
    if isinstance(value, tuple):
        return [_canonical_arg(v) for v in value]
    return value


def _require_hashable(owner: str, value: typing.Any) -> None:
    try:
        hash(value)
    except TypeError:
        raise ValueError(
            f"{owner}: values must be hashable, got {type(value).__name__}"
        ) from None


class Predicate:
    """A condition on one key; see the module docstring for the algebra.

    Subclasses are the closed set this module defines.
    """

    __slots__ = ()

    def holds(self, present: bool, value: typing.Any) -> bool:
        """Whether a key that is ``present`` with ``value`` satisfies this."""
        raise NotImplementedError

    def describe(self, key: str) -> str:
        """The condition as text, e.g. ``"wait_minutes >= 20"``."""
        raise NotImplementedError

    def _args(self) -> list[typing.Any]:
        raise NotImplementedError


def _leaf(value: typing.Any) -> Predicate:
    """A plain value inside a predicate means ``Eq(value)``."""
    return value if isinstance(value, Predicate) else Eq(value)


@dataclass(frozen=True, slots=True, eq=False)
class Eq(Predicate):
    """The key is set and equals ``value`` with the same type."""

    value: typing.Any

    def __post_init__(self) -> None:
        if isinstance(self.value, Predicate):
            raise TypeError("Eq takes a value, not a predicate")
        _require_hashable("Eq", self.value)
        _reject_nan("Eq", self.value)

    # Strict, like holds(): Eq(1) and Eq(True) are different conditions.
    def __eq__(self, other: object) -> bool:
        return isinstance(other, Eq) and _key(self.value) == _key(other.value)

    def __hash__(self) -> int:
        return hash((Eq, _key(self.value)))

    def holds(self, present: bool, value: typing.Any) -> bool:
        return present and _strict_eq(value, self.value)

    def describe(self, key: str) -> str:
        return f"{key} == {self.value!r}"

    def _args(self) -> list[typing.Any]:
        return [self.value]


@dataclass(frozen=True, slots=True)
class _Compare(Predicate):
    bound: float

    _OP: typing.ClassVar[str] = ""

    def __post_init__(self) -> None:
        if not _is_number(self.bound):
            raise TypeError(
                f"{type(self).__name__} compares with a number, got "
                f"{type(self.bound).__name__}"
            )
        _reject_nan(type(self).__name__, self.bound)

    def holds(self, present: bool, value: typing.Any) -> bool:
        return present and _is_number(value) and self._compare(value)

    def _compare(self, value: float) -> bool:
        raise NotImplementedError

    def describe(self, key: str) -> str:
        return f"{key} {self._OP} {self.bound!r}"

    def _args(self) -> list[typing.Any]:
        return [self.bound]


@dataclass(frozen=True, slots=True)
class Gt(_Compare):
    """The key is set to a number greater than ``bound``."""

    _OP: typing.ClassVar[str] = ">"

    def _compare(self, value: float) -> bool:
        return value > self.bound


@dataclass(frozen=True, slots=True)
class Ge(_Compare):
    """The key is set to a number at least ``bound``."""

    _OP: typing.ClassVar[str] = ">="

    def _compare(self, value: float) -> bool:
        return value >= self.bound


@dataclass(frozen=True, slots=True)
class Lt(_Compare):
    """The key is set to a number less than ``bound``."""

    _OP: typing.ClassVar[str] = "<"

    def _compare(self, value: float) -> bool:
        return value < self.bound


@dataclass(frozen=True, slots=True)
class Le(_Compare):
    """The key is set to a number at most ``bound``."""

    _OP: typing.ClassVar[str] = "<="

    def _compare(self, value: float) -> bool:
        return value <= self.bound


@dataclass(frozen=True, slots=True, init=False, eq=False)
class In(Predicate):
    """The key is set and equals one of ``values`` (strictly)."""

    values: tuple[typing.Any, ...]

    # A set of values: In(1, 2) == In(2, 1).  Order is kept for describe().
    def __eq__(self, other: object) -> bool:
        return isinstance(other, In) and self._keys() == other._keys()

    def __hash__(self) -> int:
        return hash((In, self._keys()))

    def _keys(self) -> frozenset[typing.Any]:
        return frozenset(_key(v) for v in self.values)

    def __init__(self, *values: typing.Any) -> None:
        if not values:
            raise ValueError("In needs at least one value")
        unique: list[typing.Any] = []
        for value in values:
            if isinstance(value, Predicate):
                raise TypeError("In takes values; use AnyOf for predicates")
            _require_hashable("In", value)
            _reject_nan("In", value)
            if not any(_strict_eq(value, seen) for seen in unique):
                unique.append(value)
        object.__setattr__(self, "values", tuple(unique))

    def holds(self, present: bool, value: typing.Any) -> bool:
        return present and any(_strict_eq(value, v) for v in self.values)

    def describe(self, key: str) -> str:
        return f"{key} in {self.values!r}"

    def _args(self) -> list[typing.Any]:
        return list(self.values)


@dataclass(frozen=True, slots=True, init=False)
class Not(Predicate):
    """The key does not satisfy ``inner``; an unset key satisfies ``Not(v)``."""

    inner: Predicate

    def __init__(self, inner: typing.Any) -> None:
        object.__setattr__(self, "inner", _leaf(inner))

    def holds(self, present: bool, value: typing.Any) -> bool:
        return not self.inner.holds(present, value)

    def describe(self, key: str) -> str:
        return f"not ({self.inner.describe(key)})"

    def _args(self) -> list[typing.Any]:
        return [self.inner]


@dataclass(frozen=True, slots=True)
class Absent(Predicate):
    """The key is not set."""

    def holds(self, present: bool, value: typing.Any) -> bool:
        return not present

    def describe(self, key: str) -> str:
        return f"{key} is absent"

    def _args(self) -> list[typing.Any]:
        return []


@dataclass(frozen=True, slots=True, init=False, eq=False)
class AnyOf(Predicate):
    """The key satisfies at least one of ``options`` (a disjunction)."""

    options: tuple[Predicate, ...]

    # A set of options: AnyOf(1, Absent()) == AnyOf(Absent(), 1).
    def __eq__(self, other: object) -> bool:
        return isinstance(other, AnyOf) and frozenset(self.options) == frozenset(
            other.options
        )

    def __hash__(self) -> int:
        return hash((AnyOf, frozenset(self.options)))

    def __init__(self, *options: typing.Any) -> None:
        if not options:
            raise ValueError("AnyOf needs at least one option")
        flat: list[Predicate] = []
        for option in options:
            parts = option.options if isinstance(option, AnyOf) else (_leaf(option),)
            flat.extend(p for p in parts if p not in flat)
        object.__setattr__(self, "options", tuple(flat))

    def holds(self, present: bool, value: typing.Any) -> bool:
        return any(p.holds(present, value) for p in self.options)

    def describe(self, key: str) -> str:
        return "(" + " or ".join(p.describe(key) for p in self.options) + ")"

    def _args(self) -> list[typing.Any]:
        return list(self.options)


def closed_world_condition(condition: typing.Any) -> typing.Any:
    """``condition`` rewritten so a missing key reads as ``None`` (#157).

    The result is an ordinary open-world condition, so every reader of
    conditions handles it unchanged:

    * ``None``, ``Eq(None)`` and an ``In`` that lists ``None`` also hold
      when the key is missing;
    * ``Absent()`` also holds when the key is set to ``None``;
    * comparisons are unchanged (``None`` is not a number);
    * ``Not`` and ``AnyOf`` rewrite their parts.

    Other plain values are returned as they are.  The rewrite is
    idempotent, so a goal or action rebuilt from its dict is unchanged.
    """
    if not isinstance(condition, Predicate):
        return AnyOf(Eq(None), Absent()) if condition is None else condition
    if isinstance(condition, Absent):
        return AnyOf(Absent(), Eq(None))
    if isinstance(condition, Eq):
        return AnyOf(condition, Absent()) if condition.value is None else condition
    if isinstance(condition, In):
        if any(v is None for v in condition.values):
            return AnyOf(condition, Absent())
        return condition
    if isinstance(condition, Not):
        return Not(closed_world_condition(condition.inner))
    if isinstance(condition, AnyOf):
        options = AnyOf(*(closed_world_condition(p) for p in condition.options))
        # Eq(None) added for an Absent() is redundant next to an option that
        # already holds for None; dropping it keeps the rewrite idempotent.
        none = Eq(None)
        if none in options.options and any(
            p != none and p.holds(True, None) for p in options.options
        ):
            return AnyOf(*(p for p in options.options if p != none))
        return options
    return condition


def closed_world_conditions(
    conditions: Mapping[str, typing.Any],
) -> dict[str, typing.Any]:
    """:func:`closed_world_condition` applied to every value."""
    return {k: closed_world_condition(v) for k, v in conditions.items()}


_CLASSES: dict[str, type[Predicate]] = {
    cls.__name__: cls for cls in (Eq, Gt, Ge, Lt, Le, In, Not, Absent, AnyOf)
}

_MISSING = object()


def condition_met(
    state: Mapping[str, typing.Any], key: str, condition: typing.Any
) -> bool:
    """Whether ``state`` meets ``condition`` on ``key``.

    A plain ``condition`` holds when the key is set and equal to it; a
    :class:`Predicate` decides for itself.
    """
    value = state.get(key, _MISSING)
    if isinstance(condition, Predicate):
        return condition.holds(value is not _MISSING, value)
    return value is not _MISSING and bool(value == condition)


def satisfied_by(condition: typing.Any, value: typing.Any) -> bool:
    """Whether setting the key to ``value`` meets ``condition``.

    What an effect can do for a condition: reachability, the heuristic,
    the backward shortener and the CSP ordering ask this.
    """
    if isinstance(condition, Predicate):
        return condition.holds(True, value)
    return bool(value == condition)


def describe_condition(key: str, condition: typing.Any) -> str:
    """``condition`` on ``key`` as text (``key == value`` for a plain value)."""
    if isinstance(condition, Predicate):
        return condition.describe(key)
    return f"{key} == {condition!r}"


_FRESH_NON_NUMBER = object()


def _collect_constants(
    condition: typing.Any,
    nums: list[Fraction],
    others: list[typing.Any],
) -> None:
    """Collect numeric bounds and non-numeric constants mentioned in *condition*."""
    if not isinstance(condition, Predicate):
        if _is_number(condition):
            if math.isfinite(condition):
                nums.append(Fraction(condition))
        else:
            others.append(condition)
        return
    if isinstance(condition, Eq):
        _collect_constants(condition.value, nums, others)
    elif isinstance(condition, _Compare):
        if math.isfinite(condition.bound):
            nums.append(Fraction(condition.bound))
    elif isinstance(condition, In):
        for val in condition.values:
            _collect_constants(val, nums, others)
    elif isinstance(condition, Not):
        _collect_constants(condition.inner, nums, others)
    elif isinstance(condition, AnyOf):
        for opt in condition.options:
            _collect_constants(opt, nums, others)


def _present_witnesses(*conditions: typing.Any) -> list[typing.Any]:
    """Finite complete witness set of present values for *conditions*."""
    nums: list[Fraction] = []
    others: list[typing.Any] = []
    for cond in conditions:
        _collect_constants(cond, nums, others)

    witnesses: list[typing.Any] = [_FRESH_NON_NUMBER, True, False, None]
    seen_others: set[typing.Any] = {strict_key(v) for v in (True, False, None)}
    for val in others:
        k = strict_key(val)
        if k not in seen_others:
            seen_others.add(k)
            witnesses.append(val)

    witnesses.append(float("-inf"))
    witnesses.append(float("inf"))
    unique_nums = sorted(set(nums))
    if not unique_nums:
        witnesses.append(Fraction(0))
    else:
        witnesses.append(unique_nums[0] - 1)
        for idx, pt in enumerate(unique_nums):
            witnesses.append(pt)
            if idx + 1 < len(unique_nums):
                witnesses.append((pt + unique_nums[idx + 1]) / 2)
        witnesses.append(unique_nums[-1] + 1)
    return witnesses


def _holds_raw(condition: typing.Any, present: bool, value: typing.Any) -> bool:
    if isinstance(condition, Predicate):
        return condition.holds(present, value)
    return present and bool(value == condition)


def is_satisfiable(condition: typing.Any) -> bool:
    """Whether *condition* can hold for at least one key state (present or absent).

    Decidable and exact over the closed predicate algebra (#157, phase 3):
    catches contradictions such as ``Not(AnyOf(Not(Gt(5)), Not(Lt(3))))``
    (``x > 5 and x < 3``), ``Gt(float("inf"))``, and ``Not(AnyOf(p, Not(p)))``.
    """
    if not isinstance(condition, Predicate):
        return not (_is_number(condition) and condition != condition)
    if condition.holds(False, None):
        return True
    return any(condition.holds(True, w) for w in _present_witnesses(condition))


def is_satisfiable_when_present(condition: typing.Any) -> bool:
    """Whether some present value can satisfy *condition*.

    Used to check whether an action effect (including a dynamic effect) can
    ever achieve *condition* — setting a key never makes it ``Absent()``.
    """
    if not isinstance(condition, Predicate):
        return not (_is_number(condition) and condition != condition)
    return any(condition.holds(True, w) for w in _present_witnesses(condition))


def condition_implies(stronger: typing.Any, weaker: typing.Any) -> bool:
    """Whether every key state (present or absent) meeting *stronger* meets *weaker*."""
    if not isinstance(stronger, Predicate) and not isinstance(weaker, Predicate):
        return bool(stronger == weaker)
    if _holds_raw(stronger, False, None) and not _holds_raw(weaker, False, None):
        return False
    for w in _present_witnesses(stronger, weaker):
        if _holds_raw(stronger, True, w) and not _holds_raw(weaker, True, w):
            return False
    return True


def encode_condition(condition: typing.Any) -> typing.Any:
    """``condition`` in JSON-native form: a predicate becomes a tagged dict.

    Plain values pass through.  A plain dict can never be a condition
    (conditions are hashable), so the tag cannot be confused with one.
    """
    if not isinstance(condition, Predicate):
        return condition
    return {
        _TAG: type(condition).__name__,
        "args": [encode_condition(a) for a in condition._args()],
    }


def decode_condition(data: typing.Any) -> typing.Any:
    """Invert :func:`encode_condition`.

    Lists inside a predicate come back as tuples: a predicate's values are
    hashable, so a list there can only be a JSON-encoded tuple.
    """
    if not (isinstance(data, Mapping) and _TAG in data):
        return data
    cls = _CLASSES.get(data[_TAG])
    if cls is None:
        raise ValueError(f"unknown predicate {data[_TAG]!r}")
    args = [_untuple(decode_condition(a)) for a in data.get("args", [])]
    return cls(*args)


def _untuple(value: typing.Any) -> typing.Any:
    if isinstance(value, list):
        return tuple(_untuple(v) for v in value)
    return value


def encode_conditions(conditions: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """:func:`encode_condition` over a conditions mapping."""
    return {k: encode_condition(v) for k, v in conditions.items()}


def decode_conditions(data: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """:func:`decode_condition` over a conditions mapping."""
    return {k: decode_condition(v) for k, v in data.items()}
