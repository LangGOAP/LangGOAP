---
name: langgoap-authoring
description: Model a domain for LangGOAP, goal-oriented action planning for LangGraph. Covers actions with preconditions and effects, costs and cost_keys, sensors for thresholds, waits, human approval, and reading no_plan_explanation when the planner finds no plan. Use when writing, reviewing or debugging ActionSpec / @goap_action catalogs or GoapGraph setups.
---

# Authoring a LangGOAP domain

A LangGOAP domain is a list of actions and a goal. The planner (A*) chains
actions whose **preconditions** hold and whose **effects** move the world
toward the goal, runs them inside a LangGraph graph, and re-plans when an
action fails or the world changes.

## 1. Start from the goal, then write one action per real step

```python
from langgoap import GoalSpec, GoapGraph, goap_action

@goap_action(effects={"has_data": True})
def fetch(state):
    return {"rows": [3, 1, 2]}           # data rides along in world_state

@goap_action(preconditions={"has_data": True}, effects={"sorted": True}, cost=1)
def sort_rows(state):
    return {"rows": sorted(state["rows"])}

graph = GoapGraph([fetch, sort_rows], effects="merged")
result = graph.invoke(GoalSpec({"sorted": True}), {})
assert result.status == "goal_achieved"
assert result.world_state["rows"] == [1, 2, 3]
```

- The function gets the world state and returns the keys it changes.
- `effects="merged"` applies the declared effects and merges what the
  function returns on top, so it can return only its data. The default
  (`"declared"`) expects a returned dict to set every declared effect key.
- Keep the intelligence inside actions: an LLM call belongs in an action's
  body. The planner replaces routing code, not the work.

## 2. Conditions are equality on hashable values

Preconditions, effects and goal conditions match `key == value` exactly.
There is no `>`, `in` or "not set". For a threshold, let a **sensor** write
a boolean flag the planner can reason about:

```python
from langgoap import ActionSpec, GoalSpec, GoapGraph

def budget_sensor(world_state):
    return {"within_budget": world_state.get("spent", 0) <= 100}

buy = ActionSpec("buy", {"within_budget": True}, {"bought": True})
graph = GoapGraph([buy], sensors=[budget_sensor])

assert graph.invoke(GoalSpec({"bought": True}), {"spent": 40}).status == "goal_achieved"
assert graph.invoke(GoalSpec({"bought": True}), {"spent": 400}).status == "no_plan"
```

Rich values (lists, dicts) stay in `world_state` for actions to read; only
hashable values take part in planning.

## 3. Costs pick between alternatives; declare what a cost reads

Two actions with the same effect compete on `cost`; A* picks the cheaper
one and falls back to the other if it fails. A callable cost must say which
keys it reads with `cost_keys`, or the heuristic switches off:

```python
from langgoap import ActionSpec, GoalSpec, GoapGraph

def by_distance(world_state):
    return 1.0 if world_state["region"] == "local" else 10.0

truck = ActionSpec("truck", {}, {"delivered": True}, cost=by_distance, cost_keys={"region"})
drone = ActionSpec("drone", {}, {"delivered": True}, cost=4.0)

plan = GoapGraph([truck, drone]).invoke(GoalSpec({"delivered": True}), {"region": "remote"})
assert plan.actions == ["drone"]
```

Costs are computed while planning, so they must not call services; read
what a sensor or an earlier action stored instead.

## 4. Failures re-plan by themselves

An action that raises is a failed action: the planner blacklists it after
`max_retries` extra attempts and re-plans around it. Give an expensive
fallback a higher cost rather than writing `try/except` routing.

## 5. Waits and people

- `ActionSpec.wait(name, preconditions, effects)` pauses a thread until a
  sensed key changes; waits need `sensors=`. Drive threads with
  `graph.start(...)`, `graph.notify(thread_id)`, `graph.resume(value, thread_id=...)`.
- `require_human_approval=True` (or a Pydantic model for a typed form)
  pauses before the action with LangGraph's `interrupt()`; resume with
  `Command(resume=...)` or `graph.resume(...)`.

## 6. When there is no plan, read the explanation

```python
from langgoap import ActionSpec, GoalSpec, GoapGraph

ship = ActionSpec("ship", {"packed": True}, {"shipped": True})
result = GoapGraph([ship]).invoke(GoalSpec({"shipped": True}), {})

assert result.status == "no_plan"
explanation = result["no_plan_explanation"]
assert explanation["missing_preconditions"]   # "packed" is never produced
print(explanation["suggestion"])
```

`missing_preconditions` names keys no action produces; `unreachable_conditions`
names goal conditions no action sets; `suggestion` says what to change.

## Checklist

- Every precondition key is produced by some action, a sensor or the start state.
- Every goal key is an effect of some action.
- Values in conditions are hashable and compared exactly (`1 == True` in Python).
- Callable costs declare `cost_keys`; costs do no I/O.
- Waits have sensors; approvals have a checkpointer when run as a thread.
