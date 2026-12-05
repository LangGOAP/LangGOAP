"""Strict cost evaluation during a planning pass (issue #139).

A cost function should read the world state it is given, not the world: a
sensor writes the reading into the state and the cost declares the keys it
reads (``cost_keys``).  Inside :func:`strict_costs` every dynamic cost is
evaluated through :func:`evaluate_cost`, which

* hands the function a read-only view of the state (its top-level keys;
  nested lists and dicts are not copied), so writing a key is a
  ``TypeError``; and
* asks each action's cost twice, the first time it is asked in the scope,
  and raises :class:`NondeterministicCostError` when the two answers differ,
  which is what a cost that calls a live service usually does.

The check is a sample, not a proof: a service that happens to answer the
same twice passes.  Outside the scope a cost is called as it always was.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, cast

if TYPE_CHECKING:
    from langgoap.actions import ActionSpec


class NondeterministicCostError(RuntimeError):
    """A cost function gave two answers for the same state under ``strict_costs``."""


#: The ids of the actions whose cost was already checked in the open scope, or
#: ``None`` outside one.  A scope covers one planning pass, during which the
#: action objects are alive, so an id cannot be reused within it.
_CHECKED: ContextVar[set[int] | None] = ContextVar(
    "langgoap_strict_costs", default=None
)


@contextmanager
def strict_costs(enabled: bool = True) -> Iterator[None]:
    """Evaluate dynamic costs strictly in this block (see the module docstring).

    ``GoapGraph(strict_costs=True)`` opens it around each planning pass; open it
    yourself to plan strictly with a strategy or :func:`langgoap.plan`.
    """
    if not enabled:
        yield
        return
    reset = _CHECKED.set(set())
    try:
        yield
    finally:
        _CHECKED.reset(reset)


def evaluate_cost(action: ActionSpec, world_state: Mapping[str, Any]) -> Any:
    """Call *action*'s cost function on *world_state*, strictly inside a scope."""
    # CostFunction is typed for a dict; strictly it gets a read-only mapping,
    # which supports every read a dict does.
    cost = cast(Callable[[Mapping[str, Any]], Any], action.cost)
    checked = _CHECKED.get()
    if checked is None:
        return cost(world_state)
    value = cost(MappingProxyType(dict(world_state)))
    if id(action) not in checked:
        checked.add(id(action))
        again = cost(MappingProxyType(dict(world_state)))
        if again != value:
            raise NondeterministicCostError(
                f"Action {action.name!r}: its cost function returned {value!r}, "
                f"then {again!r}, for the same state. Under strict_costs a cost "
                f"must depend only on the state it is given: read live data "
                f"with a sensor that writes it into the world state, and list "
                f"the keys the cost reads in cost_keys."
            )
    return value
