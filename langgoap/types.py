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
    CONTRACT_VIOLATION = "contract_violation"
    UNFAVOURABLE_DEVIATION = "unfavourable_deviation"
    PLAN_EXHAUSTED = "plan_exhausted"
    FAVOURABLE_DEVIATION = "favourable_deviation"
    SCHEDULED = "scheduled"
    #: A re-plan to the goal policy's ``safe_goal`` after an irrecoverable
    #: failure (issue #143).
    COMPENSATION = "compensation"

    @property
    def is_failure_driven(self) -> bool:
        """Return ``True`` when this kind counts against ``GoalPolicy.max_replans``."""
        return self not in (
            ReplanKind.FAVOURABLE_DEVIATION,
            ReplanKind.SCHEDULED,
            ReplanKind.COMPENSATION,
        )


class FailureKind(str, enum.Enum):
    """Why an action failed: the ``failure_kind`` of a failed ``ActionResult`` (#137).

    The kinds call for different responses, so the runtime keys on the kind
    rather than on the error text:

    * ``TRANSIENT``: ``execute`` raised.  The world may answer differently
      next time, so it is retried up to ``max_retries``, then blacklisted.
    * ``REJECTED``: the action's ``effect_validator`` refused the outcome;
      counted like a transient failure.
    * ``TIMEOUT``: an attempt ran past ``ActionQos.timeout_s``; counted like
      a transient failure.
    * ``CONTRACT_VIOLATION``: under ``effect_mode="declared"`` the returned dict
      does not set a declared effect key.  That is a bug in the action or its
      declaration, not the world: it is blacklisted at once and raised under
      ``GoapGraph(strict_contracts=True)``.
    * ``GUARD_DENIED`` / ``HUMAN_DENIED``: a guard blocked the action or an
      operator declined it.  Policy decisions: blacklisted at once.
    """

    TRANSIENT = "transient"
    REJECTED = "rejected"
    TIMEOUT = "timeout"
    CONTRACT_VIOLATION = "contract_violation"
    GUARD_DENIED = "guard_denied"
    HUMAN_DENIED = "human_denied"

    @property
    def is_decided(self) -> bool:
        """``True`` when retrying cannot change the outcome (blacklist at once)."""
        return self in (
            FailureKind.CONTRACT_VIOLATION,
            FailureKind.GUARD_DENIED,
            FailureKind.HUMAN_DENIED,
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
