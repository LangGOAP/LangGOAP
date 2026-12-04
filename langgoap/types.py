"""Core type definitions for LangGOAP."""

from __future__ import annotations

import enum
from typing import Any, Protocol, runtime_checkable


class ReplanStrategy(str, enum.Enum):
    """When to trigger replanning during execution."""

    ON_DEVIATION = "on_deviation"
    EVERY_ACTION = "every_action"
    NEVER = "never"


class ReplanKind(str, enum.Enum):
    """Why a replan was triggered (issues #127, #128).

    Separates failure-driven replans (which count against
    :attr:`~langgoap.goals.GoalPolicy.max_replans`) from progress or
    scheduled replans (which do not).
    """

    FAILURE = "failure"
    BLACKLIST = "blacklist"
    DENIED = "denied"
    UNFAVOURABLE_DEVIATION = "unfavourable_deviation"
    PLAN_EXHAUSTED = "plan_exhausted"
    FAVOURABLE_DEVIATION = "favourable_deviation"
    SCHEDULED = "scheduled"

    @property
    def is_failure_driven(self) -> bool:
        """Return ``True`` when this kind counts against ``GoalPolicy.max_replans``."""
        return self not in (
            ReplanKind.FAVOURABLE_DEVIATION,
            ReplanKind.SCHEDULED,
        )


class ObjectiveDirection(str, enum.Enum):
    """Direction for numeric optimization objectives."""

    MINIMIZE = "minimize"
    MAXIMIZE = "maximize"


# Convenience aliases
Minimize = ObjectiveDirection.MINIMIZE
Maximize = ObjectiveDirection.MAXIMIZE


@runtime_checkable
class CostFunction(Protocol):
    """Protocol for dynamic action cost functions.

    Receives the current world state and returns a numeric cost.
    """

    def __call__(self, world_state: dict[str, Any]) -> float: ...
