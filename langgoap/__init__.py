"""LangGOAP: Goal-Oriented Action Planning framework for LangGraph."""

import logging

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


from langgoap.actions import (
    ActionContractError,
    ActionSpec,
    EffectFunction,
    GoapAction,
    goap_action,
)
from langgoap.calibration import (
    DURATION_MS,
    ActionStats,
    CalibrationDiff,
    CalibrationSnapshot,
    CalibrationTracer,
    CostMetric,
    EmpiricalTransitionModel,
    build_snapshot,
)
from langgoap.callbacks import (
    DEFAULT_COST_PER_1K_TOKENS,
    CostAccumulator,
    current_llm_role,
    llm_role,
)
from langgoap.conditions import (
    AsyncConditionResolver,
    ConditionResolver,
    ConditionStatus,
    FunctionalConditionResolver,
    PromptConditionResolver,
    aresolve_conditions,
    resolve_conditions,
)
from langgoap.constraints import (
    BuilderOutput,
    ChainOutput,
    ConstraintBuilder,
    ConstraintChain,
)
from langgoap.drift import DriftFinding, DriftReport, DriftTracer, detect_drift
from langgoap.goals import (
    ConstraintSpec,
    Goal,
    GoalPolicy,
    GoalSpec,
    MultiGoal,
    SoftGoal,
)
from langgoap.graph.builder import GoapGraph
from langgoap.graph.nodes import (
    GoapExecutor,
    GoapObserver,
    GoapPlanner,
    ParallelGoapExecutor,
    async_execute_action,
)
from langgoap.graph.options import GoapOptions
from langgoap.graph.state import (
    ActionResult,
    GoalUnavailableError,
    GoapResult,
    GoapState,
    GoapStateChannels,
    rehydrate_state,
    successful_action_names,
)
from langgoap.graph.stream_events import STREAM_EVENTS, GoapStreamEvent
from langgoap.guards import (
    ActionGuard,
    AsyncActionGuard,
    FunctionalGuard,
    GuardResult,
    GuardSeverity,
    has_blocking_failure,
    run_guards_async,
    run_guards_sync,
)
from langgoap.history import (
    ExecutionRecord,
    StoreExecutionHistory,
    compute_goal_hash,
)
from langgoap.idempotency import current_idempotency_key
from langgoap.integrations import (
    ActionOverrides,
    EffectValidator,
    GoapSubgraph,
    add_goap_subgraph,
    create_goap_agent,
    create_goap_subagent,
    create_goap_tool,
    format_goap_result,
    goapify_tool,
    scaffold_deployment,
)
from langgoap.interpreter import (
    GoalInterpreter,
    InterpretedConstraint,
    InterpretedGoal,
    InterpretedObjective,
)
from langgoap.lint import LintFinding, LintSeverity, validate_domain
from langgoap.planner.agents import AgentModel, UniformRandomAgentModel
from langgoap.planner.astar import plan
from langgoap.planner.costs import NondeterministicCostError
from langgoap.planner.csp import (
    CSPMetadata,
    CSPStatus,
    ResourceUsage,
    ScheduleEntry,
    pareto_plans,
)
from langgoap.planner.explain import (
    InfeasibilityExplanation,
    NoPlanExplanation,
    ResourceShortfall,
    explain_infeasibility,
    explain_no_plan,
)
from langgoap.planner.heuristic_eval import HeuristicReport, evaluate_heuristic
from langgoap.planner.heuristics import DomainHeuristic
from langgoap.planner.mcts import (
    HeuristicRollout,
    MCTSExploration,
    MCTSReuseConfig,
    MCTSStrategy,
    MCTSTracingConfig,
    RandomRollout,
    RolloutPolicy,
    ScalarHeuristic,
    StochasticRollout,
)
from langgoap.planner.metrics import (
    MinimizeFinalStateExpression,
    MinimizeTrajectoryMax,
    MinimizeTrajectorySum,
    PlanQualityMetric,
)
from langgoap.planner.pipeline import plan as pipeline_plan
from langgoap.planner.repair import RepairResult, RepairStrategy, repair_plan
from langgoap.planner.router import (
    ProblemFeatures,
    RuleBasedClassifier,
    StrategyClassifier,
    StrategyRouter,
    extract_features,
)
from langgoap.planner.strategy import (
    AnytimePlanningStrategy,
    AStarStrategy,
    CSPRefinementStrategy,
    LazyDecompositionStrategy,
    PlanningStrategy,
    TwoPhasePipelineStrategy,
    refine_with_csp,
)
from langgoap.planner.transitions import (
    DeterministicTransitionModel,
    DivergencePolicy,
    TransitionModel,
    assert_expected_matches_declared,
)
from langgoap.planner.types import Plan, PlanMetadata
from langgoap.planner.utility import (
    NIRVANA_NAME,
    NirvanaGoal,
    UtilityStrategy,
    is_nirvana,
)
from langgoap.qos import DEFAULT_RETRY_POLICY, FIRE_ONCE, ActionQos
from langgoap.reflexion import Reflection, ReflexionTracer
from langgoap.score import BendableScore, HardSoftScore, Score, SimpleScore
from langgoap.sensors import (
    AsyncSensor,
    FunctionalSensor,
    Sensor,
    run_sensors_async,
    run_sensors_sync,
)
from langgoap.state import PlanningState, infer_start_state
from langgoap.stuck import (
    AsyncStuckHandler,
    FunctionalStuckHandler,
    MulticastStuckHandler,
    StuckHandler,
    StuckHandlerResult,
    StuckHandlingResultCode,
)
from langgoap.termination import (
    AllOfPolicy,
    EarlyTermination,
    FirstOfPolicy,
    MaxActionsPolicy,
    MaxCostPolicy,
    MaxLLMCallsPolicy,
    MaxTokensPolicy,
    MaxWallClockPolicy,
    OnStuckPolicy,
    TerminationPolicy,
)
from langgoap.tracing import (
    DecisionLogTracer,
    LangSmithTracer,
    LoggingTracer,
    MultiTracer,
    NullTracer,
    OpenTelemetryTracer,
    PlanningTracer,
    SafeTracerProxy,
    current_thread_id,
)
from langgoap.types import (
    CostFunction,
    FailureKind,
    Maximize,
    Minimize,
    ObjectiveDirection,
    ReplanKind,
    ReplanStrategy,
)
from langgoap.viz import (
    render_ascii,
    render_ascii_gantt,
    render_dot,
    render_mermaid,
    render_mermaid_gantt,
    visualize,
)

__all__ = [
    "__version__",
    "set_log_level",
    # Actions
    "ActionContractError",
    "ActionSpec",
    "EffectFunction",
    "GoapAction",
    "goap_action",
    # Conditions (three-valued logic + LLM-evaluated conditions)
    "AsyncConditionResolver",
    "ConditionResolver",
    "ConditionStatus",
    "FunctionalConditionResolver",
    "PromptConditionResolver",
    "aresolve_conditions",
    "resolve_conditions",
    # Goals
    "ConstraintSpec",
    "Goal",
    "GoalSpec",
    "GoalPolicy",
    "MultiGoal",
    "SoftGoal",
    # Constraint builder
    "BuilderOutput",
    "ChainOutput",
    "ConstraintBuilder",
    "ConstraintChain",
    # Integrations (low-code LangGraph on-ramp)
    "EffectValidator",
    "create_goap_agent",
    "ActionOverrides",
    "GoapOptions",
    "create_goap_tool",
    "create_goap_subagent",
    "format_goap_result",
    "goapify_tool",
    "GoapSubgraph",
    "add_goap_subgraph",
    "scaffold_deployment",
    # Interpreter
    "GoalInterpreter",
    "InterpretedConstraint",
    "InterpretedGoal",
    "InterpretedObjective",
    # Domain lint
    "LintFinding",
    "LintSeverity",
    "validate_domain",
    # Graph
    "async_execute_action",
    "GoapGraph",
    "GoapPlanner",
    "GoapExecutor",
    "GoapObserver",
    "ParallelGoapExecutor",
    "GoapState",
    "GoapResult",
    "GoapStateChannels",
    "GoalUnavailableError",
    "ActionResult",
    "rehydrate_state",
    "successful_action_names",
    # Planning
    "PlanQualityMetric",
    "MinimizeFinalStateExpression",
    "MinimizeTrajectorySum",
    "MinimizeTrajectoryMax",
    "plan",
    "DomainHeuristic",
    "HeuristicReport",
    "evaluate_heuristic",
    "pipeline_plan",
    "Plan",
    "PlanMetadata",
    "PlanningState",
    "infer_start_state",
    # Planning strategies
    "PlanningStrategy",
    "AStarStrategy",
    "AnytimePlanningStrategy",
    "CSPRefinementStrategy",
    "refine_with_csp",
    "LazyDecompositionStrategy",
    "MCTSStrategy",
    "MCTSExploration",
    "MCTSReuseConfig",
    "MCTSTracingConfig",
    "RepairStrategy",
    "RepairResult",
    "repair_plan",
    "TwoPhasePipelineStrategy",
    "AgentModel",
    "UniformRandomAgentModel",
    "ScalarHeuristic",
    "RolloutPolicy",
    "RandomRollout",
    "HeuristicRollout",
    "StochasticRollout",
    # Utility (greedy) planner
    "NIRVANA_NAME",
    "NirvanaGoal",
    "UtilityStrategy",
    "is_nirvana",
    # Router
    "ProblemFeatures",
    "RuleBasedClassifier",
    "StrategyClassifier",
    "StrategyRouter",
    "extract_features",
    # Transition models
    "DeterministicTransitionModel",
    "DivergencePolicy",
    "TransitionModel",
    "assert_expected_matches_declared",
    # Guards
    "ActionGuard",
    "AsyncActionGuard",
    "FunctionalGuard",
    "GuardResult",
    "GuardSeverity",
    "has_blocking_failure",
    "run_guards_async",
    "run_guards_sync",
    # LLM cost / token accounting
    "CostAccumulator",
    "llm_role",
    "current_llm_role",
    "DEFAULT_COST_PER_1K_TOKENS",
    # Action QoS / retry policy
    "ActionQos",
    "DEFAULT_RETRY_POLICY",
    "FIRE_ONCE",
    # Stuck-handler protocol
    "FunctionalStuckHandler",
    "MulticastStuckHandler",
    "StuckHandler",
    "AsyncStuckHandler",
    "StuckHandlerResult",
    "StuckHandlingResultCode",
    # Early-termination policies
    "AllOfPolicy",
    "EarlyTermination",
    "FirstOfPolicy",
    "MaxActionsPolicy",
    "MaxCostPolicy",
    "MaxLLMCallsPolicy",
    "MaxTokensPolicy",
    "MaxWallClockPolicy",
    "OnStuckPolicy",
    "TerminationPolicy",
    # Scores
    "Score",
    "SimpleScore",
    "HardSoftScore",
    "BendableScore",
    # CSP
    "CSPMetadata",
    "CSPStatus",
    "ResourceUsage",
    "ScheduleEntry",
    "pareto_plans",
    # Plan explanation
    "InfeasibilityExplanation",
    "NoPlanExplanation",
    "NondeterministicCostError",
    "ResourceShortfall",
    "explain_infeasibility",
    "explain_no_plan",
    # Types
    "CostFunction",
    "Maximize",
    "Minimize",
    "ObjectiveDirection",
    "FailureKind",
    "ReplanKind",
    "ReplanStrategy",
    # Visualization
    "render_mermaid",
    "render_mermaid_gantt",
    "render_dot",
    "render_ascii",
    "render_ascii_gantt",
    "visualize",
    # Tracing
    "SafeTracerProxy",
    "PlanningTracer",
    "NullTracer",
    "LoggingTracer",
    "MultiTracer",
    "LangSmithTracer",
    "OpenTelemetryTracer",
    "DecisionLogTracer",
    "current_thread_id",
    # Stream events
    "GoapStreamEvent",
    "STREAM_EVENTS",
    "current_idempotency_key",
    # Calibration (measured costs and outcomes from real runs)
    "ActionStats",
    "CalibrationDiff",
    "CalibrationSnapshot",
    "CalibrationTracer",
    "CostMetric",
    "DURATION_MS",
    "EmpiricalTransitionModel",
    "build_snapshot",
    # Execution history
    "ExecutionRecord",
    "StoreExecutionHistory",
    "compute_goal_hash",
    # Drift detection
    "DriftFinding",
    "DriftReport",
    "DriftTracer",
    "detect_drift",
    # Sensors
    "Sensor",
    "AsyncSensor",
    "FunctionalSensor",
    "run_sensors_sync",
    "run_sensors_async",
    # Reflexion
    "Reflection",
    "ReflexionTracer",
]
