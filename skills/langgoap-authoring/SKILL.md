---
name: langgoap-authoring
description: Model a domain for LangGOAP, goal-oriented action planning for LangGraph. Covers actions with preconditions and effects, condition predicates and sensors, costs and cost_keys, failures and re-planning, waits, human approval, and reading no_plan_explanation when the planner finds no plan. Use when writing, reviewing or debugging ActionSpec / @goap_action catalogs or GoapGraph setups.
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

graph = GoapGraph([fetch, sort_rows], effect_mode="merged")
result = graph.invoke(GoalSpec({"sorted": True}), {})
assert result.status == "goal_achieved"
assert result.world_state["rows"] == [1, 2, 3]
```

- The function gets the world state and returns the keys it changes.
- `effect_mode="merged"` applies the declared effects and merges what the
  function returns on top, so it can return only its data. The default
  (`"declared"`) expects a returned dict to set every declared effect key.
- `print(result.explain())` tells the run's story: each plan, each failed
  action, each re-plan and how the run ended.
- Keep the intelligence inside actions: an LLM call belongs in an action's
  body. The planner replaces routing code, not the work.

## 2. Conditions: a value, a predicate, or a fact a sensor writes

A precondition or goal condition matches `key == value` on a hashable
value, or a predicate from `langgoap.predicates`: `Gt` / `Ge` / `Lt` /
`Le`, `In(...)`, `Not(...)`, `Absent()`, `AnyOf(...)`. An effect assigns
its value; `Inc(n)` / `Dec(n)` from the same module add or subtract `n`
instead (a missing key counts from `0`). A missing key fails a condition unless the goal or action
sets `closed_world=True`, which reads it as `None`.

```python
from langgoap import ActionSpec, GoalSpec, GoapGraph
from langgoap.predicates import Le

buy = ActionSpec("buy", {"spent": Le(100)}, {"bought": True})
graph = GoapGraph([buy])

assert graph.invoke(GoalSpec({"bought": True}), {"spent": 40}).status == "goal_achieved"
assert graph.invoke(GoalSpec({"bought": True}), {"spent": 400}).status == "no_plan"
```

For a judgement a predicate cannot express (computed from a list, a
model's verdict), let a **sensor** write a flag before each planning round:

```python
from langgoap import ActionSpec, GoalSpec, GoapGraph

def basket_sensor(world_state):
    return {"in_budget": sum(world_state.get("basket", [])) <= 100}

buy = ActionSpec("buy", {"in_budget": True}, {"bought": True})
graph = GoapGraph([buy], sensors=[basket_sensor])

assert graph.invoke(GoalSpec({"bought": True}), {"basket": [30, 40]}).status == "goal_achieved"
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
what a sensor or an earlier action stored instead. `GoapGraph(...,
strict_costs=True)` (use it in tests) rejects a callable cost without
`cost_keys` and raises when a cost answers differently twice.

## 4. Failures re-plan by themselves

An action that raises is a failed action: the planner blacklists it after
`max_retries` extra attempts and re-plans around it. Give an expensive
fallback a higher cost rather than writing `try/except` routing.

Under the default `effect_mode="declared"`, a returned dict that misses a
declared effect key breaks the action's contract: it is blacklisted at
once, without retries, since the same code would answer the same way.
`strict_contracts=True` raises `ActionContractError` instead; use it in
tests. Each failure is typed in `ActionResult.failure_kind`.

## 5. Waits and people

- `ActionSpec.wait(name, preconditions, effects)` pauses a thread until a
  sensed key changes; waits need `sensors=`, and `wakes_on=` names the
  event kinds that can end one. Drive threads with `graph.start(...)`,
  `graph.notify(thread_id, event)`, `graph.notify_all(event, keys=[...])`
  and `graph.resume(value, thread_id=...)`.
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
names goal conditions no action sets; `contract_violations` names actions
blacklisted for breaking their declared effects; `suggestion` says what to
change.

## Checklist

- Every precondition key is produced by some action, a sensor or the start state.
- Every goal key is an effect of some action.
- Values in conditions are hashable and compared exactly (`1 == True` in
  Python; inside a predicate `True` is not `1`).
- Callable costs declare `cost_keys`; costs do no I/O.
- Waits have sensors; approvals have a checkpointer when run as a thread.
