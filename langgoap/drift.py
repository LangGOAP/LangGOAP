"""Drift detection: where actions' observed effects deviate from their declared ones.

A catalog declares what each action does; the world sometimes disagrees.
Under ``effect_mode="observed"`` the sensors report what really happened, and in
every mode a returned dict can set a declared key to another value.  The
observer re-plans on each deviation, but nothing says that ``assign_driver``
leaves ``driver_assigned=False`` in 60 % of executions when
``weather="storm"``.  :func:`detect_drift` aggregates that from execution
histories and :class:`DriftTracer` collects it live (issue #163).  The
report is for people to turn into reviewed catalog changes (a
precondition, a cost, a transition model); nothing is applied.
"""

from __future__ import annotations

import threading
from collections import Counter, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langgoap.actions import ActionSpec
from langgoap.graph.state import ActionResult
from langgoap.tracing.null import NullTracer

__all__ = ["DriftFinding", "DriftReport", "DriftTracer", "detect_drift"]


class _Unset:
    """The value of a key the world state does not hold."""

    def __repr__(self) -> str:
        return "unset"


UNSET: Any = _Unset()


@dataclass(frozen=True)
class DriftFinding:
    """One declared effect that the world did not honour, in one context.

    Attributes:
        action: The action's name.
        key: The effect key.
        declared: The value the action declares for it.
        context: The ``by`` keys and their values before the action ran.
        samples: Successful executions of the action in this context.
        drifted: How many of them left *key* at a value other than *declared*.
        observed: The values seen instead, with their counts (``UNSET`` for a
            key the state did not hold; an unhashable value such as a list is
            keyed by a stand-in that prints as its ``repr``).
    """

    action: str
    key: str
    declared: Any
    context: Mapping[str, Any]
    samples: int
    drifted: int
    observed: Mapping[Any, int]

    @property
    def rate(self) -> float:
        """``drifted / samples``."""
        return self.drifted / self.samples if self.samples else 0.0

    def sentence(self) -> str:
        """The finding as one Markdown sentence."""
        seen = max(self.observed, key=lambda v: self.observed[v])
        others = len(self.observed) - 1
        instead = f"`{self.key}={seen!r}`" + (
            f" (or {others} other value(s))" if others else ""
        )
        text = (
            f"`{self.action}` leaves {instead} instead of "
            f"`{self.declared!r}` in {self.rate:.0%} of executions "
            f"({self.drifted} of {self.samples})"
        )
        if self.context:
            text += " when " + ", ".join(
                f"`{k}={v!r}`" for k, v in self.context.items()
            )
        return text + "."

    def to_dict(self) -> dict[str, Any]:
        """A JSON-native form.

        Observed values become ``{"value", "count"}`` pairs.  ``UNSET`` (a key
        the state did not hold) is written as ``{"unset": true}``, apart from
        an explicit ``None``; values that are not JSON scalars are written as
        their ``repr``.
        """
        return {
            "action": self.action,
            "key": self.key,
            "declared": _jsonable(self.declared),
            "context": {k: _jsonable(v) for k, v in self.context.items()},
            "samples": self.samples,
            "drifted": self.drifted,
            "rate": self.rate,
            "observed": [
                {"value": _jsonable(v), "count": n} for v, n in self.observed.items()
            ],
        }


@dataclass(frozen=True)
class DriftReport:
    """What :func:`detect_drift` found.

    Attributes:
        findings: Drifting (action, key, context) groups, highest rate first.
        unknown: Per ``(action, key)``, executions whose snapshots did not
            show the key at all (``history_state="delta"`` drops a key an
            action did not change), so they were not counted.
    """

    findings: list[DriftFinding] = field(default_factory=list)
    unknown: Mapping[tuple[str, str], int] = field(default_factory=dict)

    def to_markdown(self) -> str:
        """A bullet list of the findings, for a pull request or a review."""
        if not self.findings:
            return "No drift found."
        return "\n".join(f"- {f.sentence()}" for f in self.findings)

    def to_dict(self) -> dict[str, Any]:
        """A JSON-native form."""
        return {
            "findings": [f.to_dict() for f in self.findings],
            "unknown": [
                {"action": a, "key": k, "count": n}
                for (a, k), n in self.unknown.items()
            ],
        }


def detect_drift(
    histories: Iterable[Any],
    actions: Iterable[ActionSpec],
    *,
    by: Sequence[str] = (),
    min_samples: int = 1,
    min_rate: float = 0.0,
) -> DriftReport:
    """Aggregate where actions' observed effects deviated from the declared ones.

    Args:
        histories: Runs to read: each a result (``GoapGraph.invoke``'s, or a
            compiled graph's JSON state) with an ``execution_history``, or a
            sequence of :class:`~langgoap.graph.state.ActionResult` (or their
            dicts).
        actions: The catalog the runs used; it supplies the declared effects.
        by: World-state keys whose values before an action ran split its
            executions into contexts (``by=("weather",)``).
        min_samples: Leave out contexts with fewer executions than this.
        min_rate: Leave out findings whose drift rate is below this.

    Failed executions are not drift (they are failures) and waits are skipped
    (they complete with whatever the sensors report, by design).  A dynamic
    effect is evaluated on the state before the action ran.  Read histories
    recorded with ``history_state="full"``, or use :class:`DriftTracer`,
    which sees full snapshots in every mode.
    """
    if isinstance(by, str):
        raise TypeError(
            f"by must be an iterable of state keys; did you mean by=({by!r},)?"
        )
    by = tuple(by)
    catalog = {a.name: a for a in actions}
    groups: dict[tuple[str, str, Any, tuple[Any, ...]], list[Any]] = {}
    contexts: dict[tuple[Any, ...], dict[str, Any]] = {}
    unknown: Counter[tuple[str, str]] = Counter()
    for record in _records(histories):
        action = catalog.get(record.action_name)
        if action is None or action.is_wait or not record.success:
            continue
        before, after = record.state_before, record.state_after
        try:
            declared = dict(action.get_effects(before))
        except Exception:  # a dynamic effect that needs keys a snapshot dropped
            continue
        context = {k: before.get(k, UNSET) for k in by}
        context_key = tuple(_hashable(v) for v in context.values())
        contexts.setdefault(context_key, context)
        for key, value in declared.items():
            if key in after:
                seen = after[key]
            elif key in before:
                seen = UNSET  # the action removed it
            else:
                unknown[(action.name, key)] += 1
                continue
            groups.setdefault(
                (action.name, key, _hashable(value), context_key), [value]
            ).append(seen)
    findings: list[DriftFinding] = []
    for (name, key, _, context_key), (declared_value, *seen_values) in groups.items():
        drifted = [v for v in seen_values if not _same(v, declared_value)]
        samples = len(seen_values)
        if not drifted or samples < min_samples or len(drifted) / samples < min_rate:
            continue
        observed = dict(Counter(_hashable(v) for v in drifted))
        findings.append(
            DriftFinding(
                action=name,
                key=key,
                declared=declared_value,
                context=dict(contexts[context_key]),
                samples=samples,
                drifted=len(drifted),
                observed=observed,
            )
        )
    findings.sort(key=lambda f: (-f.rate, -f.samples, f.action, f.key))
    return DriftReport(findings, dict(unknown))


class DriftTracer(NullTracer):
    """A tracer that keeps action results for :func:`detect_drift`, across runs.

    It sees each result before ``history_state`` compacts it, so contexts and
    unchanged keys are known in every mode.  At most ``max_records`` results
    are kept (oldest dropped).  Combine it with other tracers through
    :class:`~langgoap.tracing.MultiTracer`.

    Example::

        drift = DriftTracer(by=("weather",))
        graph = GoapGraph(actions, sensors=[...], effect_mode="observed", tracer=drift)
        ...  # many runs
        print(drift.report(actions).to_markdown())
    """

    def __init__(self, *, by: Sequence[str] = (), max_records: int = 10_000) -> None:
        if isinstance(by, str):
            raise TypeError(
                f"by must be an iterable of state keys; did you mean by=({by!r},)?"
            )
        self.by = tuple(by)
        self._records: deque[ActionResult] = deque(maxlen=max_records)
        self._lock = threading.Lock()

    def on_action_complete(self, result: Any) -> None:
        records = list(_entries(result))
        with self._lock:
            self._records.extend(records)

    async def aon_action_complete(self, result: Any) -> None:
        self.on_action_complete(result)

    def report(
        self,
        actions: Iterable[ActionSpec],
        *,
        min_samples: int = 1,
        min_rate: float = 0.0,
    ) -> DriftReport:
        """:func:`detect_drift` over every result collected so far."""
        with self._lock:
            records = list(self._records)
        return detect_drift(
            [records], actions, by=self.by, min_samples=min_samples, min_rate=min_rate
        )

    def clear(self) -> None:
        """Forget the collected results."""
        with self._lock:
            self._records.clear()


def _records(histories: Iterable[Any]) -> Iterable[ActionResult]:
    for history in histories:
        yield from _entries(history)


def _entries(source: Any) -> Iterable[ActionResult]:
    """The action results in a result dict, an executor update, a list or one result."""
    if isinstance(source, ActionResult):
        yield source
        return
    if isinstance(source, Mapping):
        if "execution_history" in source:
            source = source.get("execution_history") or ()
        elif "action_name" in source:
            yield ActionResult.from_dict(source)
            return
        else:
            return
    for entry in source:
        if isinstance(entry, ActionResult):
            yield entry
        elif isinstance(entry, Mapping) and "action_name" in entry:
            yield ActionResult.from_dict(entry)


def _same(a: Any, b: Any) -> bool:
    if a is UNSET or b is UNSET:
        return a is b
    try:
        return bool(a == b)
    except Exception:  # pragma: no cover - exotic __eq__
        return False


class _Unhashable:
    """A hashable stand-in for an unhashable value, printed as its ``repr``.

    Unlike the bare ``repr`` string it is never equal to a real string, so
    ``[1]`` and ``"[1]"`` stay separate values.
    """

    __slots__ = ("text",)

    def __init__(self, value: Any) -> None:
        self.text = repr(value)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Unhashable) and other.text == self.text

    def __hash__(self) -> int:
        return hash((_Unhashable, self.text))

    def __repr__(self) -> str:
        return self.text


def _hashable(value: Any) -> Any:
    try:
        hash(value)
    except TypeError:
        return _Unhashable(value)
    return value


def _jsonable(value: Any) -> Any:
    if value is UNSET:
        return {"unset": True}
    if isinstance(value, _Unhashable):
        return value.text
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)
