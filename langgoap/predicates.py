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
plain value ``v``      is set and equals ``v``, same type
``Eq(v)``              the same, spelled out (and usable in ``In``)
``Gt / Ge / Lt / Le``  is set to a number that compares
``In(v1, v2, ...)``    is set and equals one of the values
``Not(p)``             does not satisfy ``p`` (unset satisfies ``Not(v)``)
``Absent()``           is not set
``AnyOf(p1, p2, ...)`` satisfies at least one option
=====================  ==========================================

Equality is strict, for plain values and inside predicates alike
(:func:`strict_equal`): ``True`` does not equal ``1``; ``int`` and
``float`` count as one numeric type (``1 == 1.0``), and ``bool`` is not a
number.  A plain value inside ``Not``, ``In`` or ``AnyOf`` means
``Eq(value)``.  Predicates are conditions only: an effect sets a value.

An effect may also change a number: ``Inc(n)`` and ``Dec(n)`` add or
subtract ``n`` (a missing key counts from ``0``), as PDDL 2.1's
``increase`` / ``decrease`` do with a constant operand::

    ActionSpec("retry", {"attempts": Lt(3)}, {"attempts": Inc(1)})

See ``docs/design/condition-predicates.md`` for the design.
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
    "Dec",
    "Eq",
    "Ge",
    "Gt",
    "In",
    "Inc",
    "Le",
    "Lt",
    "Not",
    "NumericEffect",
    "Predicate",
    "can_reach",
    "canonical_condition",
    "closed_world_condition",
    "closed_world_conditions",
    "condition_implies",
    "condition_met",
    "decode_condition",
    "decode_conditions",
    "decode_effect",
    "decode_effects",
    "describe_condition",
    "describe_effect",
    "effect_may_break",
    "effect_may_satisfy",
    "encode_condition",
    "encode_conditions",
    "encode_effect",
    "encode_effects",
    "has_numeric_effects",
    "is_number",
    "is_satisfiable",
    "is_satisfiable_when_present",
    "may_equal_loosely",
    "number_may_satisfy",
    "numeric_constants",
    "resolve_effects",
    "satisfied_by",
    "strict_equal",
    "strict_key",
]

_TAG = "__langgoap_predicate__"


def is_number(value: typing.Any) -> bool:
    """A real number that is not a bool: ``int``, ``float``, numpy scalars,
    ``Fraction``, ``Decimal``.  What comparisons and ``Inc`` / ``Dec`` accept."""
    return isinstance(value, (numbers.Real, Decimal)) and not isinstance(value, bool)


_is_number = is_number


_EXACT_TYPES = (str, bool, type(None))


def may_equal_loosely(value: typing.Any) -> bool:
    """Whether ``==`` may hold between ``value`` and a value of another type.

    ``False`` for a ``str``, a ``bool``, ``None`` and a predicate: no value
    of another type is ``==`` to them except a ``str`` subclass, a number
    or another predicate, each of which answers ``True`` here itself.  The
    planner uses this to find the keys where frozenset membership could
    take ``1`` for ``True`` (#157).  Predicates compare strictly already
    (``Eq(1) != Eq(True)``).
    """
    return type(value) not in _EXACT_TYPES and not isinstance(value, Predicate)


def strict_equal(a: typing.Any, b: typing.Any) -> bool:
    """The planner's equality (#157): ``True != 1`` but ``2 == 2.0``.

    Values match when they have the same type and are equal, with every
    number (``int``, ``float``, ``Fraction``, ``Decimal``, numpy scalars)
    one type and ``bool`` not a number; tuples compare item by item.  So
    ``"ready"`` does not match a ``StrEnum`` member whose value is
    ``"ready"``: compare enum members with their value.
    """
    ta = type(a)
    if ta is type(b):
        if ta is tuple:
            return len(a) == len(b) and all(map(strict_equal, a, b))
        return bool(a == b)
    if ta is bool or type(b) is bool:
        return False
    return _is_number(a) and _is_number(b) and bool(a == b)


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
        return present and strict_equal(value, self.value)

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
            if not any(strict_equal(value, seen) for seen in unique):
                unique.append(value)
        object.__setattr__(self, "values", tuple(unique))

    def holds(self, present: bool, value: typing.Any) -> bool:
        return present and any(strict_equal(value, v) for v in self.values)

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


class NumericEffect:
    """An effect that changes a number instead of setting a value (#157).

    :class:`Inc` and :class:`Dec` are the closed set; a plain effect value
    still assigns.  As in PDDL 2.1 numeric fluents (``increase`` /
    ``decrease``), the operand is a constant.
    """

    __slots__ = ()

    #: ``+1`` for :class:`Inc`, ``-1`` for :class:`Dec`.
    sign: typing.ClassVar[int] = 0
    amount: typing.Any

    def apply(self, present: bool, value: typing.Any) -> typing.Any:
        """The value after this effect on a key that is ``present`` with ``value``.

        A missing key starts from ``0``.  A key holding anything but a number
        (a bool, a string, ``None``) raises ``TypeError``: incrementing it is a
        modeling error, not a planning outcome.
        """
        if not present:
            value = 0
        elif not _is_number(value):
            raise TypeError(
                f"{type(self).__name__}({self.amount!r}) needs a number, the key "
                f"holds {value!r} ({type(value).__name__})"
            )
        return value + self.sign * self.amount

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.amount!r})"

    def describe(self, key: str) -> str:
        """The effect as text, e.g. ``"attempts += 1"``."""
        return f"{key} {'+' if self.sign > 0 else '-'}= {self.amount!r}"

    def _check(self) -> None:
        name = type(self).__name__
        if not _is_number(self.amount):
            raise TypeError(f"{name} takes a number, got {type(self.amount).__name__}")
        if not math.isfinite(self.amount) or self.amount <= 0:
            hint = ""
            if math.isfinite(self.amount) and self.amount < 0:
                other = "Dec" if name == "Inc" else "Inc"
                hint = f"; write {other}({-self.amount!r})"
            raise ValueError(
                f"{name} takes a finite positive amount, got {self.amount!r}{hint}"
            )


@dataclass(frozen=True, slots=True, repr=False)
class Inc(NumericEffect):
    """Add ``amount`` to the key (a missing key starts from ``0``)."""

    amount: typing.Any
    sign: typing.ClassVar[int] = 1

    def __post_init__(self) -> None:
        self._check()


@dataclass(frozen=True, slots=True, repr=False)
class Dec(NumericEffect):
    """Subtract ``amount`` from the key (a missing key starts from ``0``)."""

    amount: typing.Any
    sign: typing.ClassVar[int] = -1

    def __post_init__(self) -> None:
        self._check()


def resolve_effects(
    state: Mapping[str, typing.Any], effects: Mapping[str, typing.Any]
) -> Mapping[str, typing.Any]:
    """``effects`` with every :class:`NumericEffect` applied to ``state``.

    Plain values pass through; ``effects`` itself is returned when it holds
    no numeric effect, so the common case allocates nothing.
    """
    resolved: dict[str, typing.Any] | None = None
    for key, effect in effects.items():
        if isinstance(effect, NumericEffect):
            if resolved is None:
                resolved = dict(effects)
            value = state.get(key, _MISSING)
            resolved[key] = effect.apply(value is not _MISSING, value)
    return effects if resolved is None else resolved


def has_numeric_effects(effects: Mapping[str, typing.Any]) -> bool:
    """Whether any value of ``effects`` is a :class:`NumericEffect`."""
    return any(isinstance(v, NumericEffect) for v in effects.values())


def describe_effect(key: str, effect: typing.Any) -> str:
    """``effect`` on ``key`` as text (``key = value`` for an assignment)."""
    if isinstance(effect, NumericEffect):
        return effect.describe(key)
    return f"{key} = {effect!r}"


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

    A plain ``condition`` holds when the key is set and strictly equal to
    it (:func:`strict_equal`); a :class:`Predicate` decides for itself.
    """
    value = state.get(key, _MISSING)
    if isinstance(condition, Predicate):
        return condition.holds(value is not _MISSING, value)
    return value is not _MISSING and strict_equal(value, condition)


def satisfied_by(condition: typing.Any, value: typing.Any) -> bool:
    """Whether setting the key to ``value`` meets ``condition``.

    What an effect can do for a condition: reachability, the heuristic,
    the backward shortener and the CSP ordering ask this.
    """
    if isinstance(condition, Predicate):
        return condition.holds(True, value)
    return strict_equal(value, condition)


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
    return present and strict_equal(value, condition)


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
        return strict_equal(stronger, weaker)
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


# -- numeric effects in static analysis ---------------------------------------


def _number_witnesses(constants: typing.Iterable[Fraction]) -> list[Fraction]:
    """Finite numbers covering every interval the ``constants`` cut the line into."""
    points = sorted(set(constants))
    if not points:
        return [Fraction(0)]
    out = [points[0] - 1]
    for idx, pt in enumerate(points):
        out.append(pt)
        if idx + 1 < len(points):
            out.append((pt + points[idx + 1]) / 2)
    out.append(points[-1] + 1)
    return out


def _numeric_constants(condition: typing.Any) -> list[Fraction]:
    nums: list[Fraction] = []
    _collect_constants(condition, nums, [])
    return nums


def numeric_constants(conditions: typing.Iterable[typing.Any]) -> list[Fraction]:
    """The finite numbers ``conditions`` mention (bounds, ``Eq`` and ``In`` values).

    Every condition is constant on each open interval between them, which
    is what lets the planner fold numbers it cannot tell apart.
    """
    nums: list[Fraction] = []
    for condition in conditions:
        _collect_constants(condition, nums, [])
    return nums


def number_may_satisfy(
    condition: typing.Any,
    *,
    above: typing.Any = None,
    below: typing.Any = None,
) -> bool:
    """Whether some finite number (``> above``, ``< below`` when given) meets it.

    Exact over the algebra: a condition is constant between the numbers it
    mentions, so one witness per interval decides.
    """
    lo = None if above is None else Fraction(above)
    hi = None if below is None else Fraction(below)
    bounds = [b for b in (lo, hi) if b is not None]
    for w in _number_witnesses(_numeric_constants(condition) + bounds):
        if lo is not None and not w > lo:
            continue
        if hi is not None and not w < hi:
            continue
        if _holds_raw(condition, True, w):
            return True
    return False


def effect_may_satisfy(condition: typing.Any, effect: typing.Any) -> bool:
    """Whether an effect value can make ``condition`` hold, from some state.

    An assignment does when the value satisfies the condition.  An
    :class:`Inc` or :class:`Dec` does when some number does, since the
    value it starts from is not known statically; :func:`can_reach` uses
    the start value and the direction where it is known.
    """
    if isinstance(effect, NumericEffect):
        return number_may_satisfy(condition)
    return satisfied_by(condition, effect)


def effect_may_break(condition: typing.Any, effect: typing.Any) -> bool:
    """Whether an effect value can leave ``condition`` false, from some state."""
    if isinstance(effect, NumericEffect):
        return number_may_satisfy(Not(condition))
    return not satisfied_by(condition, effect)


def can_reach(
    condition: typing.Any,
    effects: typing.Iterable[typing.Any],
    *,
    start: tuple[bool, typing.Any] | None = None,
) -> bool:
    """Whether the effect values one key can receive may make ``condition`` hold.

    ``effects`` are the static effect values the actions have for the key:
    assignments and numeric effects.  ``start`` is the key's
    ``(present, value)`` at the start (``None`` when unknown).  A necessary
    test, not a sufficient one: an assignment counts when its value meets
    the condition; numeric effects count by direction, from the start value
    (``0`` when the key is missing) or any number an assignment sets, so a
    ``Ge(20)`` goal is reachable with ``Inc`` and not with only ``Dec``
    from ``5``.  Step sizes are not modelled (``Inc(2)`` from ``0`` may
    reach ``Eq(5)`` as far as this test knows).
    """
    up = down = False
    seeds: list[typing.Any] = []
    for effect in effects:
        if isinstance(effect, NumericEffect):
            if effect.sign > 0:
                up = True
            else:
                down = True
        elif satisfied_by(condition, effect):
            return True
        elif _is_number(effect) and math.isfinite(effect):
            seeds.append(effect)
    if not (up or down):
        return False
    if start is None:
        return number_may_satisfy(condition)
    present, value = start
    if not present:
        seeds.append(0)
    elif _is_number(value) and math.isfinite(value):
        seeds.append(value)
    if up and down:
        return bool(seeds) and number_may_satisfy(condition)
    for seed in seeds:
        if up and number_may_satisfy(condition, above=seed):
            return True
        if down and number_may_satisfy(condition, below=seed):
            return True
    return False


def encode_effect(effect: typing.Any) -> typing.Any:
    """``effect`` in JSON-native form: a numeric effect becomes a tagged dict."""
    if isinstance(effect, NumericEffect):
        return {_EFFECT_TAG: type(effect).__name__, "amount": effect.amount}
    return effect


def decode_effect(data: typing.Any) -> typing.Any:
    """Invert :func:`encode_effect`."""
    if not (isinstance(data, Mapping) and _EFFECT_TAG in data):
        return data
    cls = _EFFECT_CLASSES.get(data[_EFFECT_TAG])
    if cls is None:
        raise ValueError(f"unknown numeric effect {data[_EFFECT_TAG]!r}")
    amount = data["amount"]
    return Inc(amount) if cls is Inc else Dec(amount)


def encode_effects(effects: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """:func:`encode_effect` over an effects mapping."""
    return {k: encode_effect(v) for k, v in effects.items()}


def decode_effects(data: Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """:func:`decode_effect` over an effects mapping."""
    return {k: decode_effect(v) for k, v in data.items()}


_EFFECT_TAG = "__langgoap_effect__"
_EFFECT_CLASSES: dict[str, type[NumericEffect]] = {"Inc": Inc, "Dec": Dec}
