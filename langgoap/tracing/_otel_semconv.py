"""The OpenTelemetry attribute names :class:`OpenTelemetryTracer` writes (#147).

The GenAI semantic conventions are *Development* status, so every name the
tracer uses lives here, pinned to one revision of the spec, and can follow
it in one place.

Spec: https://github.com/open-telemetry/semantic-conventions-genai
(``docs/gen-ai/gen-ai-agent-spans.md`` and ``execute-tool.md``), as read on
2026-12-04 (it references semantic-conventions v1.45.0).

LangGOAP reports a run as ``invoke_workflow`` (the spec names LangGraph's
``StateGraph`` as its example of application-defined control flow), each
planning round as ``plan`` and each action as ``execute_tool``.  Attributes
the spec has no name for are prefixed ``langgoap.``.
"""

from __future__ import annotations

SEMCONV_REVISION = "semantic-conventions-genai@2026-12-04 (semconv v1.45.0)"

# -- GenAI conventions -------------------------------------------------------
OPERATION_NAME = "gen_ai.operation.name"
AGENT_NAME = "gen_ai.agent.name"
CONVERSATION_ID = "gen_ai.conversation.id"
TOOL_NAME = "gen_ai.tool.name"
TOOL_TYPE = "gen_ai.tool.type"
TOOL_DESCRIPTION = "gen_ai.tool.description"
ERROR_TYPE = "error.type"
ERROR_TYPE_OTHER = "_OTHER"

OP_INVOKE_WORKFLOW = "invoke_workflow"
OP_PLAN = "plan"
OP_EXECUTE_TOOL = "execute_tool"
TOOL_TYPE_FUNCTION = "function"

# -- LangGOAP extensions -----------------------------------------------------
GOAL_CONDITIONS = "langgoap.goal.conditions"
STATUS = "langgoap.status"
REPLAN_COUNT = "langgoap.replan_count"
PLAN_STRATEGY = "langgoap.plan.strategy"
PLAN_ACTIONS = "langgoap.plan.actions"
PLAN_COST = "langgoap.plan.cost"
PLAN_NODES_EXPLORED = "langgoap.plan.nodes_explored"
PLAN_DURATION_MS = "langgoap.plan.duration_ms"
REPLAN_KIND = "langgoap.replan.kind"
REPLAN_REASON = "langgoap.replan.reason"
ACTION_SUCCESS = "langgoap.action.success"
ACTION_FAILURE_KIND = "langgoap.action.failure_kind"
ACTION_RETRIES = "langgoap.action.retries"
ACTION_INTERRUPTED = "langgoap.action.interrupted"
ACTION_DURATION_MS = "langgoap.action.duration_ms"
ACTION_LLM_ROLE = "langgoap.action.llm_role"


def llm_usage_attribute(role: str, measure: str) -> str:
    """``langgoap.llm.{role}.{measure}``: an action's model calls of *role*.

    *measure* is ``calls``, ``tokens`` or ``cost_usd``
    (``ActionResult.llm_usage``).
    """
    return f"langgoap.llm.{role}.{measure}"


EVENT_REPLAN = "langgoap.replan"
EVENT_RETRY = "langgoap.retry"
EVENT_WAIT = "langgoap.wait"
EVENT_APPROVAL = "langgoap.approval_requested"
EVENT_SENSOR = "langgoap.sensor"
EVENT_CLOSED = "langgoap.closed"
