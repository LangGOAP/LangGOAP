---
name: stategraph-to-langgoap
description: Migrate a hand-wired LangGraph StateGraph (conditional edges, fallback branches, retry loops, supervisor routing) to LangGOAP actions with preconditions and effects, keeping every LLM call inside the actions. Use when asked to convert, refactor or "GOAPify" an existing LangGraph agent or workflow.
---

# From a StateGraph to LangGOAP

GOAP replaces the **orchestration**: the conditional edges, fallback
branches and "what next?" routing. It does not replace the **work**: every
node that calls a model keeps calling it, now inside an action.

## The mapping

| In the StateGraph | In LangGOAP |
|---|---|
| a node | an action (`@goap_action` or `ActionSpec`) |
| a state flag a router checks | a precondition |
| what a node makes true | an effect |
| a conditional edge / router | nothing: the planner chains actions |
| a fallback branch on error | a second action with the same effect and a higher cost |
| a retry loop | `max_retries=` on the action; failure re-plans |
| the `END` condition | the goal |
| `interrupt()` before a node | `require_human_approval=True` |
| a ReAct agent's tools | `create_goap_agent(tools, goal, actions={name: ActionOverrides(...)})` |

## Before: routing written by hand

```python
from typing import TypedDict
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgraph.graph import END, START, StateGraph

llm = FakeListChatModel(responses=["a short summary"])  # stands in for a real model

class State(TypedDict, total=False):
    text: str
    summary: str
    fast_failed: bool

def summarize_fast(state):
    try:
        raise TimeoutError("fast model unavailable")
    except TimeoutError:
        return {"fast_failed": True}

def summarize_careful(state):
    return {"summary": llm.invoke(f"Summarize: {state['text']}").content}

def route(state):
    return "careful" if state.get("fast_failed") else END

g = StateGraph(State)
g.add_node("fast", summarize_fast)
g.add_node("careful", summarize_careful)
g.add_edge(START, "fast")
g.add_conditional_edges("fast", route, {"careful": "careful", END: END})
g.add_edge("careful", END)
assert g.compile().invoke({"text": "GOAP plans."})["summary"] == "a short summary"
```

## After: actions, a goal, and no router

```python
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langgoap import GoalSpec, GoapGraph, goap_action

llm = FakeListChatModel(responses=["a short summary"])

@goap_action(effects={"summarized": True}, cost=1)
def summarize_fast(state):
    raise TimeoutError("fast model unavailable")   # a failure re-plans

@goap_action(effects={"summarized": True}, cost=5)
def summarize_careful(state):
    return {"summary": llm.invoke(f"Summarize: {state['text']}").content}

graph = GoapGraph([summarize_fast, summarize_careful], effect_mode="merged")
result = graph.invoke(GoalSpec({"summarized": True}), {"text": "GOAP plans."})

assert result.status == "goal_achieved"
assert result.world_state["summary"] == "a short summary"
assert [r.action_name for r in result["execution_history"]] == [
    "summarize_fast",
    "summarize_careful",
]
```

The `try/except`, the `fast_failed` flag and the router are gone: the
cheaper action is planned first, its failure blacklists it, and the planner
re-plans through the other. The LLM call is unchanged.

## Steps

1. **List the nodes.** Each becomes an action; keep its body, including
   every model or tool call. `langgoap.distill` can propose candidate
   preconditions and effects from recorded runs (`record_trace`,
   `distill_actions`) for you to review. For a tool-calling (ReAct)
   agent, `langgoap.integrations.learned.learn_tool_catalog` learns each
   tool's preconditions and effects from its recorded conversations, and
   `catalog.agent(goal)` runs them over the same tools.
2. **Name the facts the routers check** (`has_docs`, `draft_ready`,
   `approved`). Make them booleans or other hashable values.
3. **Give each action its preconditions** (the facts its incoming edges
   required) and **effects** (the facts it makes true).
4. **Turn fallbacks into alternatives**: same effect, higher cost. Delete
   the error flags and the edges that read them.
5. **Turn `END` conditions into the goal.** Several exit paths become
   several goal conditions or a `MultiGoal`.
6. **Move thresholds into conditions**: a predicate such as
   `{"score": Ge(0.7)}` (`langgoap.predicates`), or a sensor that writes a
   flag when the test needs more than one key.
7. **Keep the graph runtime**: `GoapGraph.compile()` returns a LangGraph
   `CompiledStateGraph`, so checkpointers, streaming, `interrupt()` and
   LangSmith keep working. To embed the planner in the old graph instead,
   use `add_goap_subgraph`.
8. **Check the result**: compare a few runs of the old and new graphs on
   the same inputs (the same model calls, the same outcome), and read
   `no_plan_explanation` when the planner finds no plan. Before switching,
   `langgoap.shadow.shadow_run` runs the old agent unchanged and reports
   where the planner would have chosen differently.

## Pitfalls

- Do not replace a model call with a canned answer to make the plan work;
  fix the preconditions and effects instead.
- An action that returns only data needs `effect_mode="merged"` (or must
  return its declared effect keys); otherwise it breaks its contract and
  is blacklisted at once.
- A router that chose by reading model output (e.g. "is this relevant?")
  becomes an action that writes the verdict as a fact, plus actions that
  require it.
