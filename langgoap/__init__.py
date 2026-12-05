"""LangGOAP: Goal-Oriented Action Planning framework for LangGraph.

The top-level package exports the core API (``__all__``).  Everything else
lives in its module (``langgoap.planner``, ``langgoap.termination``,
``langgoap.tracing``, ...).  Names that used to be exported here keep
working for one minor release with a ``DeprecationWarning`` that gives the
new import path (#159); see :data:`langgoap._moved.MOVED`.
"""

import importlib
import logging
import warnings
from typing import Any

from langgoap._moved import MOVED
from langgoap._version import __version__


def set_log_level(level: str | int) -> None:
    """Set the log level for all langgoap loggers.

    Convenience function replacing the common 2-line pattern::

        import logging
        logging.getLogger("langgoap").setLevel(logging.ERROR)

    With::

        import langgoap
        langgoap.set_log_level("ERROR")

    Args:
        level: Log level as a string (e.g. ``"ERROR"``, ``"DEBUG"``)
            or an ``int`` (e.g. ``logging.WARNING``).
    """
    logging.getLogger("langgoap").setLevel(level)


from langgoap.actions import ActionSpec, GoapAction, goap_action
from langgoap.goals import ConstraintSpec, GoalPolicy, GoalSpec, MultiGoal, SoftGoal
from langgoap.graph.builder import GoapGraph
from langgoap.graph.options import GoapOptions
from langgoap.graph.state import (
    ActionResult,
    GoapResult,
    GoapState,
    rehydrate_state,
    successful_action_names,
)
from langgoap.guards import FunctionalGuard, GuardResult, GuardSeverity
from langgoap.history import StoreExecutionHistory
from langgoap.integrations.prebuilt import create_goap_agent
from langgoap.integrations.subgraph import GoapSubgraph, add_goap_subgraph
from langgoap.integrations.tools import ActionOverrides, goapify_tool
from langgoap.planner.astar import plan
from langgoap.planner.explain import explain_no_plan
from langgoap.planner.mcts import MCTSStrategy
from langgoap.planner.router import StrategyRouter
from langgoap.planner.strategy import (
    AnytimePlanningStrategy,
    AStarStrategy,
    PlanningStrategy,
    TwoPhasePipelineStrategy,
)
from langgoap.planner.types import Plan
from langgoap.qos import ActionQos
from langgoap.score import BendableScore, HardSoftScore, SimpleScore
from langgoap.sensors import FunctionalSensor
from langgoap.state import PlanningState
from langgoap.stuck import FunctionalStuckHandler
from langgoap.tracing import LangSmithTracer, LoggingTracer, PlanningTracer
from langgoap.types import FailureKind, Maximize, Minimize


def __getattr__(name: str) -> Any:
    """Resolve a name moved out of the top level, with a deprecation warning."""
    home = MOVED.get(name)
    if home is None:
        raise AttributeError(f"module 'langgoap' has no attribute {name!r}")
    module, _, attribute = home.partition(":")
    attribute = attribute or name
    hint = (
        f"from {module} import {attribute}"
        if attribute == name
        else f"from {module} import {attribute} as {name}"
    )
    warnings.warn(
        f"Importing {name!r} from 'langgoap' is deprecated and will stop "
        f"working in the next minor release; use `{hint}` (#159).",
        DeprecationWarning,
        # warnings skips importlib's frames, so ``from langgoap import X``
        # (which asks twice) points both warnings at the caller's line.
        stacklevel=2,
    )
    return getattr(importlib.import_module(module), attribute)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


__all__ = [
    # Package
    "__version__",
    "set_log_level",
    # Actions
    "ActionSpec",
    "goap_action",
    "GoapAction",
    "ActionQos",
    # Goals
    "GoalSpec",
    "GoalPolicy",
    "MultiGoal",
    "ConstraintSpec",
    "SoftGoal",
    "Minimize",
    "Maximize",
    # Graph and state
    "GoapGraph",
    "GoapOptions",
    "GoapState",
    "GoapResult",
    "ActionResult",
    "FailureKind",
    "PlanningState",
    "rehydrate_state",
    "successful_action_names",
    # Planning
    "plan",
    "Plan",
    "PlanningStrategy",
    "AStarStrategy",
    "TwoPhasePipelineStrategy",
    "AnytimePlanningStrategy",
    "MCTSStrategy",
    "StrategyRouter",
    "explain_no_plan",
    # Scores
    "SimpleScore",
    "HardSoftScore",
    "BendableScore",
    # On-ramps
    "create_goap_agent",
    "ActionOverrides",
    "goapify_tool",
    "GoapSubgraph",
    "add_goap_subgraph",
    # Runtime
    "FunctionalSensor",
    "FunctionalGuard",
    "GuardResult",
    "GuardSeverity",
    "FunctionalStuckHandler",
    "StoreExecutionHistory",
    # Tracing
    "PlanningTracer",
    "LoggingTracer",
    "LangSmithTracer",
]
