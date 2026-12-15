# Concepts

LangGOAP combines four building blocks: **Goal-Oriented Action
Planning** (GOAP) search, **constraint optimization** with OR-Tools
CP-SAT, **natural-language goal interpretation**, and **LangGraph-native
execution**. This page is a top-down tour of how those pieces fit
together.

## Goal-Oriented Action Planning

A GOAP problem is defined by three things:

1. A **world state** — a dictionary of boolean/string/numeric facts.
2. A set of **actions**, each with *preconditions* (what must be true
   for the action to run), *effects* (how the action changes the
   world state), and a *cost*.
3. A **goal** — a set of conditions the world must satisfy.

The planner searches the state space with A\* from the initial state,
expanding actions whose preconditions are satisfied, applying effects,
and stopping when the goal conditions hold. The heuristic is admissible
and consistent — `ceil(unsatisfied goal conditions / most goal
conditions any single action establishes) × cheapest static action
cost` — so the first plan A\* returns is a cheapest plan. `CostFunction`
is a `Protocol`, so users can supply dynamic, state-dependent costs. A
cost function declares the state keys it reads in `cost_keys` (`()`
when it reads nothing the search changes); the planner asks it once per
distinct value of those keys in a planning call, keeps the actions that
write them, and when no searched action writes any of them treats the
cost as a constant the heuristic may use. Without the declaration the
cost is asked at every evaluation, an action whose only purpose is to
lower that cost is not searched, and the heuristic falls back to zero
(plain Dijkstra) rather than risk overestimating. A plan the shortening
passes would make dearer than the path A\* found is returned as that
path.

**Costs read the world state; sensors read the world.** A cost function
that calls a live service (traffic, prices, a model) is asked during the
search, possibly at every node, turns the heuristic off, and makes the
plan depend on what the service said mid-search, so the run cannot be
reproduced from its checkpoint. Move the call into a sensor, which runs
before planning and writes the reading into the world state, and have the
cost read it:

```python
traffic = FunctionalSensor("traffic", lambda ws: {"route_delay": get_traffic()})
highway = ActionSpec(
    "highway",
    effects={"delivered": True},
    cost=lambda ws: 1.0 + ws["route_delay"],
    cost_keys=("route_delay",),
)
GoapGraph([highway, back_roads], sensors=[traffic])
```

`GoapGraph` logs a warning, once per action name, for a callable cost
without `cost_keys`. `GoapGraph(strict_costs=True)` enforces the pattern:
every callable cost must declare `cost_keys`, cost functions get a
read-only state during planning, and each is asked twice the first time it
is asked in a pass, raising `NondeterministicCostError` when the answers
differ. That check is a sample, not a proof: a service that happens to
answer the same twice passes. To plan strictly outside a graph, wrap the
call in `langgoap.planner.costs.strict_costs()`.

With a `time_budget_ms`, planning is *anytime*: weighted A\* runs with a
tightening weight schedule, so a complete (bounded-suboptimal) plan is
available early and is improved while the budget lasts; on expiry the
best complete plan found so far is returned. `AnytimePlanningStrategy`
wraps this for strategies that do not take a budget themselves.

Actions are declared as `ActionSpec` frozen dataclasses. Every
`ActionSpec` field is immutable (`MappingProxyType` for preconditions
and effects) so the same action can be reused across concurrent
planning runs without mutation hazards. Precondition, effect and goal
values must be hashable (scalars, tuples, frozensets); a list or dict
is rejected at construction with the offending key named.

A condition is met when the world state holds the key with an *equal*
value. Equality is type-strict (`langgoap.predicates.strict_equal`): the
values must have the same type and compare equal, with every number (`int`,
`float`, `Fraction`, `Decimal`) one type, so `{"n": 1}` meets `{"n": 1.0}`.
Two consequences are easy to miss:

- **A missing key is not `False`.** `{"locked": False}` is met only when
  `locked` is in the world state and is `False`; a world without the key
  meets neither `{"locked": False}` nor `{"locked": True}`. Seed the start
  state, or have an action or sensor write the key.
- **`1` is not `True`, and `0` is not `False`.** Python treats them as
  equal; the planner does not: a world with `{"g": 1}` does not meet the
  goal `{"g": True}`, and states that differ only that way are different
  states. The same holds for a `str` and a `StrEnum` member with that value:
  use the member's `.value` in conditions (a JSON checkpoint stores the
  value anyway). Sensors that report `1` where the state holds `True` report a
  change.

Richer conditions (ranges, set membership, absence) are predicates; see
"Predicates in conditions" below.

The planner only hashes and compares *planning keys* (those that appear
in some precondition, effect or goal condition), but the rest of the
world state is not lost: `PlanningState` carries it as a `context`, and
cost functions, dynamic effects and `TransitionModel.expected` /
`sample` receive `state.as_context()`, the full world state with the
planning keys layered on top. Rich data (documents, tool output) can
therefore drive a dynamic cost or effect without becoming part of the
search space.

## The plan *is* a compiled `StateGraph`

LangGOAP does not treat planning and execution as separate systems.
`GoapGraph.compile()` returns a real
`langgraph.graph.state.CompiledStateGraph` whose nodes are the
planner, executor, and observer. The plan lives inside the graph
state (`GoapState.plan`), and execution, replanning, and goal-check
all happen as node transitions inside the same graph.

Every node has both a sync (`__call__`) and async (`acall`) variant,
wrapped by `RunnableLambda(func=..., afunc=...)`, so
`compiled.invoke()` and `compiled.ainvoke()` both fire the tracer
hooks exactly once per transition.

### The state is plain JSON

LangGraph hands every channel value and every node write to the
checkpointer's serializer, so the graph is built from
`GoapStateChannels`, a schema whose values are dicts, lists and scalars
only. That is what lets *any* `BaseCheckpointSaver` — in-memory,
Postgres, Redis, SQLite or your own — persist a GOAP run with its stock
serializer; LangGOAP ships no serializer and imports no backend. Typed
objects live at the edges: `GoapGraph.invoke()` converts the goal on
the way in and returns a `GoapState` whose `goal`, `plan` and
`execution_history` are `GoalSpec` / `Plan` / `ActionResult` objects;
the nodes rehydrate on entry and serialise on exit, so strategies,
tracers, guards and stuck handlers never see the JSON form. Code that
drives the compiled graph directly sees the JSON form. Read it with
`GoapResult(result)`, whose `history`, `plan` and `goal` are typed for
either form, or call `GoapGraph.rehydrate(result)` when plan actions also
need their callables rebound. Two consequences follow:

- With a checkpointer attached, build the input with
  `GoapGraph.initial_state(goal, world_state)` or pass `goal.to_dict()`.
  LangGraph persists the raw input before the state reducers can convert
  a `GoalSpec` object, and the stock serializer refuses it.
- Callables are never read from a checkpoint. Plan actions are stored by
  their declarative fields and rebound by name to the live action list;
  a goal's callable `value` and its plan-quality `metrics` are kept in
  the process, pinned for as long as a `GoapGraph` run needs them (an
  `invoke` call, a thread until it stops). A run resumed in another
  process gets them back when the graph has the same goal as
  `GoapGraph(goal=...)`, rebound by its declarative form. Otherwise the
  run fails with `GoalUnavailableError` rather than planning on with
  `value=1.0` and no metrics.

### Replanning, retries and blacklisting

The observer compares the world state after each action with the
planner's expected state and routes back to the planner on a failure or
a deviation. Each replan is classified with a `ReplanKind` —
`failure`, `blacklist`, `denied` (guard block or operator denial),
`contract_violation` (an action broke its declared effects),
`unfavourable_deviation`, `plan_exhausted`, `favourable_deviation`
(the world skipped ahead to a later expected state along the plan, or
— when below `max_replans` — produced a strict suffix of the remaining
plan even with another planning key changed), or `scheduled`
(`ReplanStrategy.EVERY_ACTION` after a step that landed on its expected
state). Only failure-driven kinds count toward `failure_replan_count`
and `GoalPolicy.max_replans`; scheduled replans and favourable
skip-aheads still increment `replan_count` and `replan_counts_by_kind`
(and can be capped separately with `GoalPolicy(max_favourable_replans=...)`),
so long healthy runs do not fail with `max_replans_exceeded`, while
stalling actions that make no progress still trip `max_replans`.
`replan_reason` keeps its existing strings (e.g. `"state_deviation"`),
while the structured kind is stored in `replan_kind` and passed to
tracers via `on_replan(..., kind=...)` / `aon_replan(..., kind=...)`
(optional keyword argument).

A failed action is retried up to `ActionSpec.max_retries`
times (or per its `ActionQos` policy) and then blacklisted for the rest
of the run; the planner excludes blacklisted actions and finds another
path if one exists. When every remaining path needs a blacklisted
action the run ends with `status="no_plan"` and a `no_plan_explanation`
that names the blacklisted actions and the knobs that would unblock the
goal. `GoalPolicy(blacklist_fallback=True)` opts into the alternative:
re-admit the failed actions and plan through them again, bounded by
`max_replans` (and when `max_replans=0`, stopping cleanly with `no_plan`
if the retried fallback plan fails again rather than looping indefinitely).

**Compensation.** A goal can say where to go when it is lost:
`GoalPolicy(safe_goal=GoalSpec({"charged": False, "reserved": False}))`.
When the run would end `failed` (an action failed with no alternative,
`max_replans` ran out) or `no_plan`, the observer re-plans from the current
world to the safe goal instead, using only the actions whose
`ActionSpec(compensates=...)` names an action that already ran (a refund
compensates a charge); `compensate_with="any"` allows the whole catalog.
Tracers see it as `on_replan(..., kind="compensation")`. Reaching the safe
goal ends the run `compensated`; failing to reach it ends it `failed` with
a `compensation_failed (...)` reason and an explanation that lists the
excluded actions. `state["compensation"]` keeps the original goal, status
and reason. A safe goal that already holds leaves the original outcome,
and a termination-policy stop is never compensated.

`RepairStrategy` reuses the already-executed prefix of the previous plan
and re-plans the suffix; blacklisted actions and spent `can_rerun=False`
actions never survive in the prefix, and when the repair cannot reach the
goal the strategy delegates to its inner strategy instead of returning an
unrepaired plan.

`ContingencyStrategy(inner)` answers a failure replan without a search.
Right after a fresh plan it computes each step's contingency (the plan if
that step fails, what `langgoap verify` reports) with its inner strategy,
and when the step does fail it returns the stored plan after one plan
simulation. Answers are keyed on the exact planning state, the goal, the
catalog and the blacklist, and replayed against the catalog (preconditions
and costs) before use, so a stored plan is the one a fresh search would
give; a run that drifted (a sensor, a partial effect) or a cost that
changed gets a search. Catalogs with dynamic effects or callable costs
without `cost_keys`, and goals with objectives or constraints, always get
a search. The inner strategy must be deterministic in its arguments (A*,
the CSP pipeline). On a 14x14 road grid a mid-plan failure replans in
0.11 ms instead of 23.6 ms (means); the first plan pays one search per step for it
(`tests/benchmarks/test_contingency_bench.py`).

`ParallelGoapExecutor` runs independent plan actions as a wave. Each
action's world-state delta is merged independently, a failure aborts the
wave after the successful siblings' deltas are kept, and an action that
requires human approval always runs in a wave of its own so the
`interrupt()` is never raised mid-wave.

## Constraint optimization

When a goal carries `constraints`, `objectives`, `soft_goals` or
`metrics` (`pipeline.needs_csp`), `GoapPlanner` routes through a
two-phase pipeline (`langgoap.planner.pipeline.plan`):

1. A\* produces a candidate plan ignoring constraints — the
   *construction heuristic*.
2. CP-SAT validates or replaces that plan against resource budgets,
   temporal precedence, and weighted objectives — the *refinement
   phase*.

**Resource-constrained search.** When the goal has hard `max` limits, no
hard `min`, and every action's resources are non-negative, the pipeline
searches with the resources instead of around them
(`langgoap.planner.rcsp.resource_constrained_plan`). Each search label
carries the accumulated resource vector; labels over a hard `max` are
pruned (sound, since usage only grows along a path) and labels another
label at the same state dominates on cost and every resource are dropped.
The first label to reach the goal is the cheapest plan within the limits,
and an exhausted search proves that no plan fits, relative to the model.
Either way `CSPMetadata.proven` is `True`, and a proven `INFEASIBLE` run
explains itself as such instead of suggesting `max_alternatives`. The
search stops at `max_labels` (200,000 by default, also on
`TwoPhasePipelineStrategy`); past it, or when the conditions above do not
hold, the pipeline falls back to the enumeration described next.
`langgoap.planner.rcsp.pareto_frontier` is the multi-objective form
(NAMOA\*): every plan not dominated on cost and the goal's `Minimize`
objectives, the true frontier rather than one over enumerated candidates.

A goal that states only hard limits is satisfied by the first feasible
plan. A goal that states *preferences* — objectives, soft
constraints or soft goals (`pipeline.needs_selection`) — compares that
plan against alternative plans and lets CP-SAT pick the best one, with
total cost as a strict tie-breaker. Alternatives come from excluding
actions of the A\* plan breadth-first, one swap away, then two, up to
`max_alternatives` (8 by default), so that budget bounds how far the
comparison reaches.

**What selection guarantees.** Outside the resource-constrained search
(`proven` is `False`), A\* ignores `ActionSpec.resources`, so
the two-phase pipeline guarantees feasibility and optimality *only over
the `plans_evaluated` candidates it actually inspected* (the primary plan
plus up to `max_alternatives` breadth-first alternatives). Whenever
enumeration stops at `max_alternatives` while unexplored branches remain,
`CSPMetadata.candidates_truncated` is `True`:

- If a feasible candidate was found under preferences, it is optimal among
  the `plans_evaluated` candidates compared, not necessarily across the
  entire action catalog.
- If none of the explored candidates satisfied the hard constraints and
  enumeration was truncated at `max_alternatives`, the status is
  `CSPStatus.NO_FEASIBLE_CANDIDATE` (not `CSPStatus.INFEASIBLE`) and
  `no_plan_explanation` reports the count of candidates explored and
  advises raising `max_alternatives` (for example via
  `TwoPhasePipelineStrategy(max_alternatives=...)`), since a feasible plan
  may still exist outside the explored set.
- `CSPStatus.INFEASIBLE` is reported when the enumeration frontier itself
  is exhausted (or when `validate_plan` rejects a single plan).

Plan-quality `metrics` are arbitrary Python callables that CP-SAT cannot
express; they re-score the chosen plan but do not drive selection. Both
`CSPStatus.INFEASIBLE` and `CSPStatus.NO_FEASIBLE_CANDIDATE` end the run
with `no_plan` by default (listing the primary plan, `plans_evaluated`,
`candidates_truncated`, and per-resource shortfalls);
`GoalPolicy(on_infeasible="execute")` runs the primary plan anyway and
preserves the status in `plan.metadata.csp`.

The CP-SAT layer supports:

- **Hard resource constraints** — `model.add(sum(...) <= budget)`.
  Violations mark the plan `INFEASIBLE`.
- **Soft resource constraints** — non-negative violation variables
  whose weighted sum feeds the objective.
- **Temporal scheduling** — one `IntervalVar` per action, precedence
  from the dependency graph, makespan minimization.
- **Multi-plan selection** — `BoolVar` per candidate, lexicographic
  objective with user-supplied weights.

OR-Tools CP-SAT is a core dependency, installed automatically with
`pip install langgoap`.

## Score hierarchy

Every finished plan carries a `Score`:

- `SimpleScore(value)` — scalar cost, used by A\*-only plans.
- `HardSoftScore(hard, soft)` — hard/soft sign convention.
  `hard <= 0` (feasible plan → `hard == 0`); `soft` has no sign
  restriction, so both penalties and rewards are expressible.
- `BendableScore(hard_levels, soft_levels)` — layered scores for
  lexicographic multi-criteria decisions.

Scores compare lexicographically (hard first, then soft) so that
`min(plans, key=lambda p: p.score)` returns the best feasible plan.

## Transition models

Classical GOAP treats an action's declared `effects` as both the
planning view *and* the runtime view — "what I expect" equals "what
happens." That works for deterministic domains but breaks as soon as
the world pushes back: API calls jitter, grid tiles are slippery,
tool outputs are non-deterministic, learned models return
distributions.

`TransitionModel` decouples the two views:

- `expected(state, action)` — the planner's deterministic view. A\*,
  CSP, and MCTS tree expansion all consume this. It must equal the
  action's declared effects unless a `DivergencePolicy` opts out.
- `sample(state, action, rng)` — one draw from the effect
  distribution. MCTS rollouts and the graph action-executor consume
  this. Free to diverge from `expected`; that divergence is the
  whole point of a non-deterministic model.

`DeterministicTransitionModel` is the zero-configuration default:
`expected` and `sample` both return the action's declared effects,
regardless of RNG state. Every call site that does not wire a
transition model sees this instance and behaves bit-identically to
the pre-`TransitionModel` code.

`DivergencePolicy` is the structured opt-out when a planner
legitimately wants `expected() != action.get_effects(state)` — for
example, a CVaR or robust-control planner whose point estimate is
pessimistically shaded relative to the nominal effect. The policy
carries a non-empty `reason`, a `kind` taxonomy slot
(`"risk-averse"`, `"learned"`, `"hierarchical"`, `"other"`), an
optional `max_relative_deviation` bound, and free-form `extra`
configuration. `assert_expected_matches_declared` enforces the bound
when present and the non-empty-reason invariant when not.

### Runtime consumption

`GoapGraph` accepts `transition_model=` and `rng=` and threads them
through to both `GoapExecutor` and `ParallelGoapExecutor`. When an
action's `execute` callable returns a dict, that dict is
authoritative — real runtime data (LLM outputs, tool responses,
sensor readings) always wins. Only when `execute` is absent or
returns `None` does the executor fall through to
`transition_model.sample(state, action, rng)`; without a model it
falls through to `action.get_effects(state)` as before. This keeps
the declared-effects path bit-identical to the pre-`TransitionModel`
runtime while letting stochastic domains (slip, jitter, ghost noise,
retry churn) drive the executor from the same distribution the MCTS
rollouts sampled from.

## Strategy routing

`StrategyRouter` dispatches to the right `PlanningStrategy` based on
the problem. It reads cheap `ProblemFeatures` at `plan()` time —
action count, goal-condition count, relaxed-plan horizon,
hard-constraint / soft-objective presence, trajectory-metric presence,
`is_stochastic`, and `risk_profile` — and asks its `classifier` which
registered strategy to invoke. Because `StrategyRouter` itself satisfies
`PlanningStrategy`, callers that already accept a strategy (e.g.
`GoapPlanner(strategy=...)`) can opt in by passing a router with no
other changes.

The default `RuleBasedClassifier` is lexicographic and conservative:

1. Hard constraints, soft objectives, or trajectory metrics →
   `"csp-pipeline"` (CP-SAT refinement).
2. `risk_profile == "risk-averse"` → `"mcts"` (explicit user opt-in
   via `DivergencePolicy(kind="risk-averse")`).
3. `is_stochastic` **and** `prefer_mcts_for_stochastic=True` →
   `"mcts"` (flag-gated opt-in).
4. High branching (30+ actions) **and** a deep horizon → `"mcts"`.
   The horizon is the depth of the relaxed planning graph from the
   start state to the goal (delete effects ignored), so catalog size
   alone never promotes a short chain to MCTS.
5. Otherwise → `"astar"`.

Routing is a pure function of the problem, so decisions are
reproducible and easy to test. Custom classifiers are ordinary
callables: any `Callable[[ProblemFeatures], str]` satisfies the
`StrategyClassifier` Protocol.

## Natural-language goals

`GoalInterpreter(llm, actions)` converts a plain-English request into
a `GoalSpec` by asking a `BaseChatModel` for structured output. The
interpreter is provider-agnostic: any `langchain_core.language_models
.BaseChatModel` with structured-output support works (`ChatOpenAI`,
`ChatAnthropic`, `ChatVertexAI`, etc.).

`GoapGraph.invoke_nl(request, llm=llm)` is the one-liner convenience
for single-shot NL execution.

## Execution history and tracing

`StoreExecutionHistory(store)` persists `ExecutionRecord`s to any
LangGraph `BaseStore` — `InMemoryStore`, `AsyncPostgresStore`, Redis,
or a custom implementation — using `get()`/`put()` reverse indexes.
No embedder is required.

`PlanningTracer` is a `runtime_checkable` Protocol with matching
`on_*` / `aon_*` hooks for every planner event. `NullTracer`,
`LoggingTracer`, and `MultiTracer` ship in-tree; custom tracers
(Prometheus, an in-house backend) are ordinary Python classes that
implement the protocol. Tracer exceptions never propagate into
the planner — observability is a hard invariant.

`OpenTelemetryTracer` (`pip install "langgoap[otel]"`) emits spans
following the OpenTelemetry GenAI agent conventions: a run is an
`invoke_workflow` span, each planning round a `plan` span and each
action an `execute_tool` span, all children of the workflow, with the
graph's `thread_id` as `gen_ai.conversation.id`. Re-plans, in-executor
retries, waits and approvals are span events, and attributes without a
spec name are prefixed `langgoap.`. An `execute_tool` span opens when its
action is admitted, before the guards and an approval's interrupt, so read
its `langgoap.action.duration_ms` attribute for the time the action itself
ran. The conventions are still
*Development* status, so the names live in one module pinned to the
revision they follow. Pass `workflow_name=` to record a
`gen_ai.agent.name`; spans of a run paused in this process stay open
until it resumes, and `close()` ends any left over. Runs are told apart
by `thread_id`: runs that overlap on one tracer each need their own, and
runs without one (every async run on Python 3.10, too) share a single
workflow span.

`LangSmithTracer` ships the same hooks to LangSmith. A tracer that
implements only some hooks is fine: the nodes wrap every tracer in
`SafeTracerProxy`, which turns missing hooks into no-ops. Pass
`record_expansions=True` to receive `on_search_expand` for every A*
node; explicit `AStarStrategy()` / `TwoPhasePipelineStrategy()`
instances inherit the planner's tracer, so tracing does not disappear
when you name the default strategy. `CostAccumulator` is a LangChain
callback that totals tokens and USD per run from a bundled price
snapshot, warns once per unknown model, and raises instead when
`require_known_pricing=True`. It also splits them by role under
`world_state["llm_calls_by_role"]`: an action declares
`metadata={"llm_role": "perception"}` (or `"language"`) and every model
call made while it runs counts there; one call can say otherwise with
`config={"metadata": {"llm_role": ...}}`; `GoalInterpreter` counts as
`decision`; `with llm_role(...)` covers code outside an action; the rest
is `unattributed`. `GoapResult.summary()` lists the split with
`decision` always shown, because a planner that orchestrates by search
should keep it at zero. The split also reaches each record and the
tracers: `ActionResult.llm_usage` holds the calls an action made, by
role (every QoS try summed, a failed try included); the OpenTelemetry
`execute_tool` span carries `langgoap.action.llm_role` and
`langgoap.llm.{role}.calls` / `.tokens` / `.cost_usd`; LangSmith action
runs and the logging tracer show the same; and `with llm_usage_scope()
as usage:` counts the calls of any block. `DecisionLogTracer(path=...,
store=...)` writes one JSON record per plan, re-plan and failed planning
round (thread, reason and kind, previous and new actions, cost, planning
time, and `llm_calls_by_role`, the model calls the round itself made,
such as a sensor's, which search keeps empty) to a JSONL file and/or a
`BaseStore` namespace per thread. `ReflexionTracer` turns action failures
into `Reflection`s and persists them in the history's store so later
runs can read them back.

## Search heuristics

A* is guided by an estimate of the cost still to pay. The default
(`heuristic="auto"`) counts unsatisfied goal conditions, which is cheap but
blind to chains of preconditions, and escalates on large searches.
`plan(..., heuristic=...)` and `AStarStrategy(heuristic=...)` also take the
delete-relaxation heuristics `"h_max"` and `"lm_cut"` (admissible: plans stay
optimal) and `"h_ff"` / `"h_add"` (inadmissible: fewest expansions), or a
heuristic written for the domain:

```python
from langgoap import AStarStrategy
from langgoap.planner.heuristic_eval import evaluate_heuristic
from langgoap.planner.heuristics import DomainHeuristic

def jobs_left(world_state, goal_conditions):
    return float(sum(1 for k, v in goal_conditions.items() if world_state.get(k) != v))

h = DomainHeuristic(jobs_left, admissible=True, name="jobs_left")
print(evaluate_heuristic(h, actions, training_tasks).summary())
graph = GoapGraph(actions, strategy=AStarStrategy(heuristic=h))
```

A bare callable makes no admissibility claim and guides the search alone;
`admissible=True` combines it with the goal count by `max`. `inf` prunes a
state as a dead end; `nan` or a negative estimate raises. A domain heuristic
is reviewed code: `evaluate_heuristic` reports overestimates against optimal
remaining cost on training tasks (evidence for an `admissible=True` claim, or
proof against it), the time per call, and expansions and plan cost against a
baseline (`partial_order_reduction=False` isolates what the heuristic saves).

## Pluggable strategies

`GoapGraph(strategy=...)` accepts any object implementing the
`PlanningStrategy` protocol: `plan(start, goal, actions, *,
blacklisted_actions, prior_plan, current_step)`. The built-in strategies
cover the common shapes:

- `AStarStrategy` is plain A*; `TwoPhasePipelineStrategy` runs A* and then
  CSP validation and selection, which is what the planner does by default
  when the goal carries constraints or objectives.
- `MCTSStrategy` searches stochastic domains with Monte-Carlo tree search
  over a `TransitionModel`. `MCTSExploration`, `MCTSReuseConfig` and
  `MCTSTracingConfig` tune exploration, tree reuse between episodes and
  per-node tracing; the rollout policies (`RandomRollout`,
  `HeuristicRollout`, `StochasticRollout`) and `ScalarHeuristic` shape the
  value estimate.
- `AnytimePlanningStrategy(time_budget_ms)` runs weighted A* with a
  tightening weight schedule and returns the best complete plan found
  within the budget.
- `LazyDecompositionStrategy(lookahead=...)` plans only the next few steps
  and re-plans as it goes; the truncated plan is re-validated against the
  goal's constraints.
- `RepairStrategy` patches the in-flight plan after a failure (see
  *Replanning, retries and blacklisting*).
- `ContingencyStrategy` answers failure replans from contingencies it
  precomputed, without a search (same section).
- `UtilityStrategy` ranks applicable actions by expected value instead of
  planning toward a fixed goal. Pair it with `NirvanaGoal`, a goal that is
  never satisfied, for always-on agents that stop only when no action
  applies or a termination policy fires.
- `refine_with_csp(plan, goal)` validates an existing plan against a goal's
  constraints and attaches CSP scoring without searching.

`StrategyRouter` picks among these automatically (see *Strategy routing*).

### Sync and async strategies

`plan` is the only method a strategy must have. Give it an `async def
aplan(...)` with the same arguments as well and `ainvoke` awaits that
instead, on the event loop: use it when planning awaits something (an LLM
that ranks candidates, a store of past plans). `invoke` always calls `plan`.

Planning has no thread bridge: under `ainvoke` the whole planning pass runs
on the event loop. The built-in wrappers (`StrategyRouter`,
`LazyDecompositionStrategy`, `RepairStrategy`, `AnytimePlanningStrategy`
around A*) and `MCTSStrategy` are step functions
(`langgoap.planner.steps.SteppedStrategy`): the search stays plain code, and
what needs I/O is yielded to the caller's driver instead of performed. The
`aplan` of a strategy inside a router or a repair is therefore awaited under
`ainvoke`, and MCTS reports each expansion to `aon_search_expand` as it
happens. To write a wrapper of your own that keeps this, subclass
`SteppedStrategy`, implement `plan_steps` with the `plan` arguments, and run
each wrapped strategy with `plan = yield from strategy_steps(inner, start,
goal, actions, **kwargs)`; `plan` and `aplan` are derived from it. A subclass
that overrides `plan` is run through its override on both paths.
`AnytimePlanningStrategy` around any other strategy runs that strategy's
`plan` in a worker thread, because the thread is what enforces the deadline.
It does so through a `RunInWorker` request: `invoke` blocks on the thread,
`ainvoke` awaits it, so the event loop keeps serving other tasks while the
search runs, and a search that outlives the budget is abandoned the same way
on both paths.

MCTS tree reuse (`plan`, `advance`, `plan`) keeps its state per caller: per
asyncio task on the async path, per thread otherwise. Two concurrent `aplan`
calls on one `MCTSStrategy` never see each other's trees; call `advance`
from the task that awaited the search.

## Multi-goal decomposition

`MultiGoal` composes several `GoalSpec`s. In `sequential` mode the planner
works through them in order and tracks `current_subgoal_index`; a sub-goal
the world already satisfies is skipped, and one that cannot be planned
ends the run with `status="no_plan"` unless `on_infeasible="skip"`, which
records it in `skipped_subgoals` and finishes with `status="partial"`. In
`any` mode every sub-goal is planned and the cheapest feasible plan runs;
`best_value` picks the sub-goal whose `GoalSpec.value` net of plan cost is
highest. When no sub-goal can be planned, `no_plan_explanation` carries
each sub-goal's own explanation.

## Reliability and recovery

### Retries and `ActionQos`

`ActionSpec.max_retries` is the observer's budget: a failed action is
re-planned up to that many times and then blacklisted. `ActionQos` adds
in-executor retries without a replan: `max_attempts`, exponential back-off
(`backoff_initial_ms`, `backoff_multiplier`, `backoff_max_ms`, `jitter`)
and the exceptions that count as transient (`retryable_exceptions`, or
every exception when `idempotent=True`). `DEFAULT_RETRY_POLICY` and
`FIRE_ONCE` are ready-made policies. Back-off jitter never draws from the
`rng` you pass for stochastic sampling, so retries keep seeded runs
reproducible.

`ActionQos(timeout_s=...)` bounds one attempt. Past the deadline the executor
stops waiting and records the attempt as failed with `failure_kind="timeout"`.
The error is an `ActionTimeoutError`, a `TimeoutError`, so the default
`retryable_exceptions` retry it, and once the attempts run out the planner
re-plans around the action as after any failure. Each member of a parallel
wave has its own deadline. An async callable is cancelled. A running sync
call cannot be: it is left to finish in a daemon thread, with a copy of the
state so it cannot write into the run. Its side effects can still happen
after the run has moved on, so give a sync action a timeout only when
running it twice is harmless (`idempotent` or `read_only`). Otherwise
`validate_domain` warns (`timeout-abandons-call`).

LangGraph's node-level `RetryPolicy`, `CachePolicy`, `TimeoutPolicy` and
`error_handler` are deliberately not used for these semantics. They act on
a whole node attempt, and the executor turns an action's exception into a
`failure_kind` record inside the node (so the observer can count, blacklist,
re-plan and compensate), so a node policy would never see it. Making it
raise instead would re-run the guards, `on_action_start` and approval of a
step on every retry, and every member of a parallel wave that already
succeeded. A cache hit would replay a stored update without running the
action, its tracer hooks or the sensors, and `read_only` means "changes
nothing", not "returns the same thing": a read reads a world that changes.
A `TimeoutPolicy` makes the synchronous `invoke` raise `ValueError` (LangGraph
cancels only async nodes) and a timed-out node ends the run with
`NodeTimeoutError` instead of a failed step; `ActionQos.timeout_s` is the
per-action timeout. An `error_handler` replaces the
failed node's update and ends the run unless it routes with a `Command`;
compensation (`GoalPolicy.safe_goal`) already starts from the observer,
which sees every lost goal, while exceptions that escape a node
(`strict_contracts` violations) stop the run on purpose.

### Human-in-the-loop and typed forms

`ActionSpec(require_human_approval=True)` makes the executor call
LangGraph's `interrupt()` before the action runs. Resume with
`Command(resume=True)` (or `{"approved": True}`) to approve and `False` (or
`{"approved": False, "reason": ...}`) to deny; anything else is not an
answer to a yes/no question and is asked again. A denial is a failure that
counts toward the action's retry budget.
Passing a Pydantic model class instead of `True` turns the pause into a
typed form: the resume payload is validated against the model and stored
under `human_input_key` in the world state; a payload that fails validation
is asked again, with `validation_errors` and the rejected payload in the
new interrupt, and `False` (or `{"approved": False}`) declines the form
like a denied boolean gate. The answer survives a failed
attempt: a retry reuses an answer that still validates instead of asking
again, and a valid answer already present in the world state skips the
prompt. Approval actions always run alone in a parallel wave.

### Stuck handlers

When planning fails, the planner node consults the `stuck_handlers` given
to `GoapGraph`, wrapped in a `MulticastStuckHandler`. A handler receives
the state and the `no_plan_explanation` and returns a
`StuckHandlerResult`: `REPLAN` with `state_updates` and/or a `new_goal`
makes the planner try again, up to `max_stuck_iterations` times;
`NO_RESOLUTION` lets the run end with `status="no_plan"`.
`FunctionalStuckHandler` wraps a plain function, and `AsyncStuckHandler`
implementations are awaited on the async path. Under `ainvoke` a handler
with both methods has its `ahandle_stuck` awaited; under `invoke` its
`handle_stuck` is called, and an async-only handler is skipped with a
warning.

### Early termination

`termination_policies` stop a run before the goal is reached:
`MaxActionsPolicy`, `MaxCostPolicy`, `MaxWallClockPolicy`,
`MaxTokensPolicy`, `MaxLLMCallsPolicy` and `OnStuckPolicy`, combined with
`FirstOfPolicy` or `AllOfPolicy`. The observer checks goal satisfaction
first, so a run that reaches the goal on the step that exhausts a cap
reports `goal_achieved`; otherwise it ends with `status="terminated"` and
an `EarlyTermination` record naming the policy that fired. The wall-clock
anchor is an epoch timestamp stored in the state, so budgets survive a
resume in another process.

## Predicates in conditions

A precondition or goal condition maps a key to a value and holds when the
key is set to an equal value (type-strict, see above). For thresholds,
membership and "anything but", put a predicate from `langgoap.predicates`
in place of the value:

```python
from langgoap.predicates import Absent, AnyOf, Ge, In, Not

ActionSpec(
    "escalate",
    preconditions={
        "wait_minutes": Ge(20),
        "kitchen": In("late", "failed"),
        "credited": Not(True),   # unset counts as "not True"
    },
    effects={"escalated": True},
)
GoalSpec({"approved": AnyOf(True, Absent())})
```

The algebra is closed (`Eq`, `Gt` / `Ge` / `Lt` / `Le`, `In`, `Not`,
`Absent`, `AnyOf`, each over one key), so the planner can still prune by
key, estimate distances and explain a missing plan in terms of the
predicate (`wait_minutes >= 20`). Equality is strict here as for plain
values: `Eq(True)` does not match `1`. Effects still set values. Conditions over
several keys, or anything an equality-and-comparison algebra cannot say,
still belong in a sensor or a condition resolver.

Conditions are open-world: a key that was never set matches no value, so
`{"error": None}` does not hold for a state without `error`. Pass
`closed_world=True` to a `GoalSpec` or an `ActionSpec` to read a missing
key as `None` for its own conditions: `{"error": None}` then holds when
`error` was never set, and `Absent()` also holds when it is set to `None`.
The conditions are rewritten into the open-world form when the goal or
action is built, so `goal.conditions` shows exactly what the planner checks
(`{"error": AnyOf(Eq(None), Absent())}`).

An effect assigns its value. To count instead, use `Inc(n)` or `Dec(n)`
from the same module: they add or subtract `n`, and a missing key counts
from `0`:

```python
from langgoap.predicates import Ge, Inc, Lt

ActionSpec("retry", {"attempts": Lt(3)}, {"attempts": Inc(1)})
ActionSpec("give_up", {"attempts": Ge(3)}, {"status": "gave_up"})
```

The planner applies them to the state it searches and the executor to the
world state, under every `effect_mode`; an `execute` or a dynamic effect may
return them too. Incrementing a key that holds anything but a number raises
`TypeError`. A goal a counter cannot reach in its direction (`Lt(3)` with only
`Inc` from `5`) is rejected before the search, and values past the last
bound a condition reads are one state, so a counter that only grows (or only
shrinks) keeps the search finite. A key that both grows and shrinks has no
such bound: a goal it cannot reach is given up after
`UNBOUNDED_NUMERIC_NODE_LIMIT` expansions, with a warning. Floats add with
rounding error, so count in integers or `Fraction`s.

When actions assign many numbers to a key that its conditions only compare
with a few constants (setpoints, timeouts, scores), `plan(...,
fold_intervals=True)` or `AStarStrategy(fold_intervals=True)` lets the
search treat two numbers in the same interval between those constants as
one state: `x = 21` and `x = 37` are the same under `x >= 20`. The plan is
still optimal and keeps the real values. It is off by default because it
costs a little per node where there is nothing to fold; a key a cost reads,
or any key while a dynamic effect is in play, is never folded.

See `docs/design/condition-predicates.md` for the design.

## Sensors, guards and condition resolvers

Three hooks let a graph check the world instead of trusting its state.
`sensors` (`Sensor`, `AsyncSensor`, `FunctionalSensor`) run in the planner
node before each planning pass and merge fresh observations into
`world_state`. `guards` (`ActionGuard`, `FunctionalGuard`) run before an
action executes and return `GuardResult`s: a `GuardSeverity.BLOCK` result
fails the action and counts toward its retry budget, a `WARN` is logged
and the action proceeds. `resolvers` (`ConditionResolver`,
`FunctionalConditionResolver`, `PromptConditionResolver`) answer the
preconditions no action can establish with a three-valued
`ConditionStatus`; resolved values are written back to the state so a
resumed run does not ask again.

### Acting on a live system: observed effects, waits and threads

When actions change a real system, what an action declares and what
happened can differ, most steps wait for an outside event, and many runs are
in flight at once. Three additions keep that out of application code.

**Observed effects.** With `GoapGraph(..., sensors=[...], effect_mode="observed")`
the executor assumes an action's declared effects (and any dict it returns),
then asks the sensors and lets what they report for the action's keys win.
The action's keys are its effect keys, `ActionSpec(observe=...)` and the
graph's `always_observe`. An action no longer re-reads and returns its own
facts, `execute` may return nothing, and a decision-only action needs no
`execute` at all. Planning still searches over declared effects; a sensed
value that contradicts the plan is the observer's deviation and leads to a
re-plan. `effect_mode="merged"` is the same without sensors: the declared
effects are applied and a returned dict is merged on top, so an action
returns only what it adds. The default, `effect_mode="declared"`, is the earlier
behaviour: a returned dict is the truth and must set every declared effect
key. As at
planning time, a sensor that raises is logged and skipped, so its keys keep
their assumed values.

**The declared-effects contract.** Under `effect_mode="declared"`, `execute`
answers in one of three ways:

| `execute` returns | Meaning |
|---|---|
| `None` | the declared effects happened; they are applied |
| a dict setting every declared effect key | the dict is the new truth; a value that differs from the declaration (`{"count": 0}` as a placeholder for a runtime number) is kept, and if it breaks the plan the observer re-plans as for any deviation |
| a dict missing a declared effect key | a **contract violation** |

A partial dict is not merged with the declaration by default: a forgotten
key is more often a bug than an intent, and filling it in would hide it. Ask
for the merge with `effect_mode="merged"`.

**Why an action failed.** Every failed `ActionResult` has a `failure_kind`
(`FailureKind`), and the runtime acts on it rather than on the error text:

| `failure_kind` | Cause | Response |
|---|---|---|
| `transient` | `execute` raised | retried up to `max_retries` (and `ActionQos`), then blacklisted |
| `rejected` | the action's `effect_validator` refused the outcome | as `transient` |
| `contract_violation` | a returned dict misses a declared effect key | blacklisted at once; raises `ActionContractError` under `GoapGraph(strict_contracts=True)` |
| `guard_denied` | a `BLOCK` guard failed | blacklisted at once |
| `human_denied` | an operator declined the action | blacklisted at once |

A contract violation is a bug in the action or its declaration, so retrying
it changes nothing. Routed around, it could leave a broken cheap action
falling back to an expensive one on every run, so a `no_plan_explanation`
lists it under `contract_violations` with advice that does not mention
`max_retries`. Turn on `strict_contracts=True` in development and tests to
stop at the first one.

**Runtime and progress.** An action's `execute` / `aexecute` may take a
`runtime` (LangGraph's `Runtime`: `store`, `context`, `stream_writer`) or a
`config` (`RunnableConfig`) parameter after `world_state`, found by name or
annotation as LangGraph does for nodes; one-argument actions are called as
before. The loop also writes progress to LangGraph's custom stream:
`compiled.stream(state, config, stream_mode="custom")` yields dicts whose
`event` is `plan_created`, `replan`, `step_started`, `step_finished`,
`wait`, `goal_achieved` or `failed`, each with the `thread_id` and the
fields of `GoapStreamEvent`. A live UI reads these instead of scraping
tracer output; nothing is written when no one streams.

**Drift.** The observer re-plans on each deviation, but does not say that an
action keeps missing in some situation. `detect_drift(results, actions,
by=("weather",))` compares each successful execution's declared effects with
the state after it and aggregates the deviations per action, key and
context; `DriftTracer(by=...)` collects the same live across runs, before
`history_state` compacts the snapshots. `report.to_markdown()` reads like
"`assign_driver` leaves `driver_assigned=False` instead of `True` in 50% of
executions (5 of 10) when `weather='storm'`.", which is a prompt for a
reviewed catalog change (a precondition, a cost, a transition model).
Nothing is applied automatically.

**At-most-once actions.** LangGraph re-runs a node when a run resumes, and
a process can die halfway through one. With a checkpointer attached, the
sequential executor records each attempt's admission (`on_action_start`,
the guards) and its *intent* as LangGraph tasks before `execute`, so an
approval resume no longer runs guards twice and a wait prepares once,
however often it is notified. While `execute` runs,
`current_idempotency_key()` returns a key that is the same on every replay
of the attempt; pass it to a provider that dedupes. When a run resumes
into an attempt whose intent has no result (a crash, or an `interrupt()`
inside `execute`), an `ActionSpec(idempotent=True)` runs again; otherwise
the action is reconciled: `ActionSpec(reconcile=...)` answers `"done"`
(apply the declared effects, don't run it), `"not_done"` (run it) or
`"unknown"` (ask a human with a `{"type": "reconcile"}` interrupt, answered
`"done"` or `"not_done"`). Without `reconcile`, the sensors are asked
whether the declared effects already hold; when no sensor reports them the
action runs again, as before. Recording costs about 1 ms per action with a
checkpointer and nothing without one. The parallel executor does not
record its members' steps yet.

**Fuzzing a domain.** `langgoap.testing.fuzz_domain(actions, goal, start,
failures=0.2, drift=0.1, runs=200, seed=...)` (the `fuzz` extra) stubs every
`execute` to apply its declared effects to a simulated world, injects
errors, timeouts, partial effects and stale sensor readings on schedules
Hypothesis draws, and checks each run ends truthfully. A violation raises
`FuzzFailure` with the smallest fault schedule that reproduces it and the
run's plans, actions and faults. Put it in a test to measure reliability
under perturbation rather than a single clean run.

**Waits.** `ActionSpec.wait(name, preconditions, effects, ...)` is an action
that pauses the graph until the world changes. It interrupts with
`{"type": "goap_action_wait", "action": name}`; every resume makes it call
`on_resume` once, ask the sensors once, and complete only when one of its keys
differs from the value it had when the wait began; otherwise it pauses again,
so notifying a thread often is cheap and never replays earlier resumes;
through the thread API a notify that changes nothing does not run the graph
at all. It completes with what the sensors report, whatever the plan expected.
An `execute` given to a wait prepares it; it runs before the first pause and
once more on the resume that runs the graph again (LangGraph replays a paused
task), so it must be idempotent.

A wait can say which events can end it with `wakes_on`: event kinds, or a
predicate on the event. A notify whose event it does not listen to runs no
`on_resume`, no sensor and no graph, so a thread waiting for the payment
gateway is not sensed each time the customer taps pay during the outage:

```python
ActionSpec.wait(
    "await_gateway",
    {"gateway_up": False},
    {"gateway_up": True},
    wakes_on=("gateway.restored",),   # or: lambda event: event["status"] == "up"
)
```

An event's kind is the event itself when it is a string, else its `"kind"`
key or `kind` attribute. An event with no kind, and a notify with no event,
are always looked at, as is every event for a wait without `wakes_on`. The
executor applies the same filter to `Command(resume=event)` sent to the
compiled graph.

To broadcast a change to many threads (weather, a road closure),
`graph.notify_all(event, keys=[...])` / `anotify_all` finds the waiting
threads in the checkpointer and notifies only those whose wait watches one
of `keys` and whose `wakes_on` accepts the event; the rest are neither
sensed nor run. It returns the threads it notified, each with what `notify`
returned. Listing threads reads every checkpoint the store holds, so on a
large store notify the thread ids the application already knows instead.

**Threads.** Given a `goal`, the graph object runs threads itself:

```python
graph = GoapGraph(actions, goal={"delivered": True}, sensors=[read_platform],
                  effect_mode="observed", max_actions=60, on_stop=after)
graph.start({"order_id": "o-1"}, thread_id="o-1")
graph.notify("o-1", event)            # wakes a wait; never answers a question
graph.resume(True, thread_id="o-1")   # answers an approval or a form; never ends a wait
graph.waiting("o-1")                  # the interrupt payload, or None
```

Each thread has its own mailbox. Different threads run concurrently,
from several OS threads or as concurrent tasks. Calls on one thread stay
ordered: a call on a busy thread waits for its turn and returns the result
of its own run (`timeout=` bounds the wait, and on the async methods the
run too, sensing included, which it cancels). A call made *during* a run
of the graph, such as an action that publishes an event or an `on_stop`
reaction, is queued and delivered after that run, and returns `None`;
`on_stop(thread_id, state)` is called each time a run stops. A call that
had nothing to do also returns `None`. `graph.cancel(thread_id)` drops a
thread's queued calls and cancels its in-flight async run; their callers
raise `ThreadCancelled` (from `langgoap.graph.builder`), and
`start(..., fresh=True)` begins the thread again. A start that is
cancelled or times out lets its goal go. `astart`, `anotify`, `aresume` and `awaiting` are the async forms. The initial world state only needs what no
sensor can derive, since sensors run before the first plan too.

The thread methods delegate to the graph's thread runtime in
`langgoap.graph.threads`: `GoapThreads` decides what a call does to a
thread, written once as a sans-IO step function that a sync and an async
driver run, so `start` and `astart` cannot drift apart; `ThreadDispatcher`
runs calls through the mailboxes, `ThreadPins` holds the goals threads
need, and `KnownThreads` caches what paused threads wait for.

`invoke`, `ainvoke` and the thread calls return a `GoapResult`: the state
dict with `status`, `succeeded`, `actions` (the names of the actions that
succeeded), `interrupt` and `summary()`. A goal may be written as a plain
mapping of conditions, and an action given a named `execute` function needs
no `name`.

A tracer hook that declares a `thread_id` keyword receives the run's thread
id, and `graph.waiting_action(thread_id)` names the wait a thread is paused in.

Tracer hooks, actions and sensors can call `current_thread_id()` to learn
which thread they are running for, and `on_replan` receives `duration_ms`
like the other planning hooks.

## Checkpointing

Any LangGraph checkpointer works with its stock serializer because the
state is JSON (see *The state is plain JSON*). Compile with
`checkpointer=MemorySaver()`, or the Postgres and Redis savers from the
`checkpoint-postgres` and `checkpoint-redis` extras, build the input with
`GoapGraph.initial_state(goal, world_state)`, and invoke with a
`thread_id`. A run interrupted mid-plan, by a crash or by a
human-in-the-loop pause, resumes from the last checkpoint with its plan,
history and failure counts intact; `rehydrate_state` turns a checkpointed
state back into typed objects.

`GoapGraph(actions, checkpointer=saver)` makes the saver the graph's own:
`compile()` uses it unless given another (`compile(checkpointer=False)`
opts out, as in LangGraph), so `invoke()`, `ainvoke()` and `invoke_nl()`
persist their runs (pass `config={"configurable": {"thread_id": ...}}`)
and get the at-most-once recording below, and the thread API keeps its
threads there. A run that `invoke()` paused on an approval or a wait
continues with `resume()` or `notify()` on its thread. A graph built
without a checkpointer runs `invoke()` unpersisted; its thread API uses
an in-memory saver. `create_goap_agent` follows the same rule;
`GoapSubgraph` and the DeepAgents bridges take no checkpointer, because
a graph run inside a parent's node uses the parent's.

`execution_history` is a LangGraph `DeltaChannel`: a checkpoint stores only
the entries its step appended (plus a full snapshot every 50 updates), and
LangGraph rebuilds the history by replaying the checkpoint's ancestors, so
storage grows linearly with the run rather than quadratically. That needs a
saver that keeps the ancestors; the shallow savers (`ShallowPostgresSaver`,
`ShallowRedisSaver` and their async forms) keep only the latest checkpoint,
so `compile` gives them the plain append reducer instead (one checkpoint per
thread is linear storage too). In-memory, SQLite, Postgres and Redis savers
are covered by `tests/integration/test_history_channel_backends.py`. A
`GoapSubgraph` uses its parent's saver, which `compile` cannot see: do not
put one under a shallow saver.

What each `ActionResult` keeps of the world state is `history_state`. The
default, `"delta"`, keeps only the keys an action changed (with their prior
values); `"planning"` keeps only the keys preconditions, effects and the
goal read; `"full"` keeps complete before/after snapshots, so every entry
carries large non-planning values (documents, LLM output) twice. Pass
`"full"` when something reads unchanged keys from the history afterwards,
such as `detect_drift` with a `by=` context; tracers see full snapshots in
every mode. The realised cost of a run does not depend on these snapshots,
because each result records its cost at execution time.

Each result also records `duration_ms`, how long the action's `execute`
ran, timed by the executor itself: every QoS try of the record summed,
never the back-off between tries, the guards, an approval's wait for the
operator or the sensing after it. For a wait it is the prepare step, not
the pause. It is stored with the record, so a run resumed in another
process keeps it. It is `None` when nothing ran in the step that wrote the
record (a guard block, a denial, an interrupted attempt reconciled as done,
a wait prepared in an earlier step) and on records from older checkpoints.
`CalibrationTracer` reads it, and `OpenTelemetryTracer` and
`LangSmithTracer` attach it to an action's span or run, whose own start and
end also hold the guards and, for a gated action, the operator's wait.
Each result also names the action's declared `effect_keys`, so a reader of
the record alone, such as a `CalibrationTracer` in the process that resumed
the run, knows which keys of `state_after` are the action's outcome.

## Plan explanations

A failed planning pass explains itself. `explain_no_plan` performs a
static reachability analysis and reports the goal values no action
produces and the precondition values nothing establishes. When it finds
neither, it runs A* over the full action set: a goal that plans is
reported as reachable, with the plan in `reachable_plan`, so the cause of
a failed run lies elsewhere (blacklisted actions, constraints, search
limits);
`explain_infeasibility` reports every violated constraint of a
CSP-infeasible plan with its `ResourceShortfall`s. The planner stores the
result under `no_plan_explanation`, stuck handlers receive it as their
`reason`, and `langgoap explain` prints it from the command line.

## Visualization

`render_mermaid`, `render_dot` and `render_ascii` draw a plan as a graph;
`render_mermaid_gantt` and `render_ascii_gantt` draw the CSP schedule of
durative actions; `visualize(plan, format="auto")` picks a renderer for
the current front end. Step costs are evaluated against each step's
pre-state, and a cost function that cannot be evaluated is shown without
a number rather than failing the render. In Jupyter a `Plan` displays as
Markdown offline; set `LANGGOAP_DISPLAY_PNG=1` to fetch a PNG from
mermaid.ink instead.

**Calibration.** Declared costs and effects are guesses; real runs say
what actions cost, how long they take, how often they fail and what they
do. `CalibrationTracer(by=("region",), cost="total_cost_usd", path=...)`
records one observation per attempt. The cost is a measured metric, never
the declared cost: `"duration_ms"` (the time `execute` ran, from
`ActionResult.duration_ms`, so an approval's wait is not part of it and a
run resumed in another process is timed too), the growth of a
numeric world-state key over the attempt (`"total_cost_usd"` and
`"total_tokens"` are the keys `CostAccumulator` keeps; a key absent before
the attempt counts from zero), or a callable `(record, state_before) ->
float | None` (named by `cost_name=` or its `__qualname__`). Failed attempts
are measured too. `tracer.snapshot()` (or `build_snapshot(observations)`,
or `langgoap calibrate obs.jsonl -o snap.json --previous old.json`) freezes
them into a `CalibrationSnapshot` whose version is a hash of its
planning-relevant content and cost metric, chained to the snapshot it
replaces and diffable against it, per context as well as per action.
`snapshot.apply_costs(actions)` returns the actions with the mean measured
cost per attempt (a frozen per-feature cost function when `by` is set);
`account_for_failures=True` divides it by the success rate, the expected
cost per success with retries, capping the failure rate at 0.99 so an
action that never succeeded costs 100 attempts. Calibrated costs are in the
metric's unit, so calibrate every action a plan compares. A snapshot
recorded without a cost metric refuses `apply_costs`.
`snapshot.transition_model()` gives an `EmpiricalTransitionModel` that MCTS
rollouts sample observed outcomes from. The tracer is thread-safe, so one
can be shared by concurrent runs. Plan from a snapshot, never from live
statistics, so a run plans the same way tomorrow; a snapshot edited by hand
is refused on load.

To calibrate from the history a deployment keeps, give the tracer a
LangGraph store: `CalibrationTracer(..., store=store, namespace=(...))`
writes every observation there as well, and `load_observations(store,
namespace, since=...)` (or `aload_observations`) reads back what every
process wrote, for `build_snapshot`. From the command line that is
`langgoap calibrate --store postgresql://... --namespace langgoap.calibration
-o snap.json` (or a `redis://` URL). Each tracer writes under keys of its
own, so recording an attempt is one `put` and concurrent writers never touch
the same item; reading uses `get` only, never `search()`, as for
`StoreExecutionHistory`. An observation is stored as its canonical JSON
line, so a store that rounds numbers (RedisJSON keeps 16 significant
digits) cannot change a snapshot's version. If the runs were traced to
LangSmith, `observations_from_langsmith(client, project_name, by=...,
cost=...)` reads the same observations from the `goap_action:` runs a
`LangSmithTracer` sent.

## Command line and deployment

The `langgoap` CLI loads actions from a Python module. `langgoap plan`
plans only (add `--run` to execute), `langgoap actions` lists the catalog,
`langgoap explain` diagnoses an unreachable goal, `langgoap visualize`
renders a plan, `langgoap verify` checks a catalog (below), and
`langgoap deploy-init` writes a LangGraph deployment.

`langgoap explain` diagnoses an unreachable goal, `langgoap lint` checks
the catalog for modeling mistakes, `langgoap visualize` renders a plan, and `langgoap deploy-init` writes a LangGraph deployment.
`scaffold_deployment` is the function behind the last one: it emits
`langgraph.json`, a `graph.py` entrypoint, `.env.example` and a README so
`langgraph dev` serves the graph with an `/mcp` endpoint and `langgraph
deploy` ships it to LangGraph Platform.

**Verifying a catalog.** Plans are generated at run time, but from a
finite, declared catalog, so `langgoap.verify.verify_catalog(actions, goal,
start, invariants=[...])` checks properties over every action sequence the
catalog admits from the start state. `Never("refund", unless={"approved":
True})`, `NeverAfter("wire_money", after="cancel")` and
`NeverState({"charged": True, "approved": False})` are searched breadth
first over the planning keys, with the planner's own step semantics, and a
violation comes with the shortest counterexample. The report also gives
N-1 resilience: for each step of the nominal plan, the re-plan if that
action fails there (a contingency plan), and the actions with none (single
points of failure). `langgoap verify module:ACTIONS module:GOAL -w
module:START -i module:INVARIANTS` prints it and exits 1 on a violation
(`--fail-on-spof` also on a single point of failure), so it can gate CI.
Verification is relative to the declared model: sensors, guards, human
denials and LLM-backed actions can take a run elsewhere, so pair it with
`effect_mode="observed"` and fail-closed guards. A search that hits
`max_states` reports `unknown`, never `holds`.

**Shadow mode.** To evaluate a migration without risk, run the existing
agent unchanged and let the planner shadow it: `langgoap.shadow.shadow_run(
agent, input, actions=..., goal=..., to_world_state=..., to_action=...)`
streams the agent's state snapshots, maps each to a world state, and at
every step plans from it without executing. `to_action=tool_calls` reads the
tools a message-based (ReAct) agent ran. The `ShadowReport` lists where
GOAP's next action differs, steps taken after the goal already held,
actions outside the catalog or inapplicable in the model (usually the
model is wrong there, not the agent), the agreement rate, and the agent's
path cost against the plan's. `compare_trajectory` does the same for a
recorded run. The comparison is of orchestration only: the actions make the
same LLM and tool calls either way.

**Compound actions.** `langgoap.compound.compound_action(name, graph,
preconditions, effects, goal=..., input=..., output=...)` makes a whole
sub-graph one action of the catalog: a `GoapGraph` run to its own goal, or
any compiled LangGraph graph. The outer planner sees one action (HTN-style
decomposition keeps its search small); the sub-run's outcome is the
action's, so a sub-plan that misses its goal fails the action and the outer
loop retries, blacklists and re-plans as usual. On success the action
writes what the sub-run changed plus its declared effects, the sub-run's
values winning. The sub-graph runs inside the executor node, so its
checkpoints nest under the parent's and an `interrupt()` inside it pauses
the parent run until it is resumed. It is the inverse of `GoapSubgraph`.

**Distilling a catalog from an existing graph.** `langgoap.distill`
records runs of a compiled `StateGraph`, induces candidate actions
(preconditions that held every time a node ran, effects it wrote, one
action per observed outcome), checks them with `replay_fidelity` on
held-out runs and renders them as code to review. The LLM calls stay in the
nodes; only the orchestration is modeled. Equality conditions cannot express
"after A *or* B", so review the preconditions of nodes reached by several
paths. `check_distilled(candidates, traces, goal=None, fail_on="error",
fuzz=False)` runs every gate a catalog should pass before it is trusted and
returns a `DistillReport` (`ok`, `problems()`): replay; `validate_domain` on
the determinized catalog, once per trace's start (an error from any start
counts, a start-dependent warning only when every start shows it, so an
action none of the recorded starts lets run is reported dead while a branch
only some starts reach is not); and, with `fuzz=True` (extra `fuzz`),
`fuzz_domain` per scenario, whose shrunk failures land in the report.
`render_catalog(candidates, report.findings)` writes the findings into the
generated file's header.

A value a node sets from one of its call's arguments (a cancellation
reason, a refund method, an address built from its address arguments) is
not learned as a constant: it goes in `ActionCandidate.from_arguments`, and
`determinized(values)` or `ground_catalog(..., goal=goal)` take the value
from the goal. Each grounded action's `metadata["arguments"]` holds the call
it stands for.

**Learning an agent from a tool-calling agent's conversations.** A ReAct
agent has two nodes and a `messages` list, so node-level distillation finds
nothing to plan with. `langgoap.integrations.learned.learn_tool_catalog(
conversations, tools, records={"order": "order_id"})` reads it at the level
of its tool calls. A tool result holding `order_id` is an order record, and
each of its fields becomes an entity fact (`order_status[#W1]`). An argument
with the same name says which order a call is about. The returned
`ToolCatalog` has:

- the learned candidates, to review with `render_catalog`;
- the tool that looked each kind of record up (`readers`);
- `agent(goal)`, a compiled GOAP agent for one goal.

That agent's actions call the real tools with the arguments the goal fixes.
Each reader becomes a sensor that reads the goal's entities before every
planning round. A tool's returned records are merged over the declared
effects (`effect_mode="merged"`). The tools stay the authority: a tool that
refuses fails its action, and the agent replans or stops with the reason.
Rules about the dialogue itself ("authenticate the user first") are not
facts on any record and stay with the application. Values a tool computes
(a payment history) are data, not goals.

**Reviewing plan changes in pull requests.** Planning is deterministic and
needs no model, so the plan for a canonical goal can be pinned like a UI
snapshot. `langgoap plan shop:ACTIONS shop:CHECKOUT --snapshot
plans/checkout.json` records the plan's actions, total cost and strategy
on its first run; later runs exit 1 with a unified diff when a catalog
change altered the plan, and `--update` accepts the change, so the new
snapshot appears in the pull request next to the change that caused it.
Inside pytest, `langgoap.testing.assert_plan_snapshot(plan, path)` does the
same (accept with `update=True` or `LANGGOAP_UPDATE_SNAPSHOTS=1`):

```python
from langgoap import plan
from langgoap.testing import assert_plan_snapshot

def test_checkout_plan():
    assert_plan_snapshot(plan(START, CHECKOUT, ACTIONS), "tests/plans/checkout.json")
```

**Linting a domain.** Modeling mistakes are silent at run time: a
precondition nothing produces or a misspelt goal key shows up as a
`no_plan`. `validate_domain(actions, goal, world_state)` checks a catalog
statically and returns `LintFinding`s, each with a stable `code`, a
`severity` and the actions and keys involved; `langgoap lint
module:ACTIONS -g module:GOAL -w '{...}'` prints them and exits 1 on an
error (or a warning, with `--strict`), so it can gate CI.

| Code | Severity | Finding |
|---|---|---|
| `duplicate-action` | error | two actions share a name |
| `unreachable-goal` | error (warning without a start state) | a goal condition no action's effects set and the start does not hold |
| `unknown-tool-key` | error | an `actions=` override (`validate_domain(..., overrides=...)`) names no tool |
| `unproducible-precondition` | warning (info without a start state) | a precondition nothing produces |
| `unprovided-tool-argument` | warning (info without a start state) | a tool argument no effect or `result_key` provides |
| `dominated-action` | warning | another action has the same effects and run-time settings, needs no more, and costs less |
| `undeclared-cost-keys` | warning | a callable cost without `cost_keys` |
| `unused-effect` | info | an effect nothing reads |
| `dynamic-effects` | info | dynamic effects turn off relevance pruning |

`create_goap_agent` refuses an `actions=` entry that names no tool, and
`GoalInterpreter(..., reject_unknown_keys=True)` refuses a goal key no
action sets. Goals and preconditions count only declared effects, as the
planner does: a tool's `result_key` output reaches the world state at run
time and counts only as a source of tool arguments.

**MCP server for coding assistants.** `langgoap mcp` (install
`langgoap[mcp]`) serves `langgoap_lint`, `langgoap_plan_dry_run` and
`langgoap_explain` over stdio. Register it with an assistant as the command
`langgoap mcp`, run from the project directory; it resolves
`module:variable` references there and re-imports the module on every call.
Importing a module runs it, so serve only code you would run yourself.

**One options object.** `GoapOptions` holds every `GoapGraph` option
(strategy, tracer, sensors, `effect_mode`, `max_actions`, `goal`,
`checkpointer`, ...). `GoapGraph(actions, options=...)`, `create_goap_agent`,
`GoapSubgraph`, `add_goap_subgraph` and the DeepAgents bridges all take it,
and the same names as keywords, which override it. `create_goap_agent`
describes each tool with `actions={"name": ActionOverrides(...)}`, whose
fields are `goapify_tool`'s keyword arguments; a name that is not one of
the tools is an error.

**The story of a run.** The final state's `plan` is only the last plan,
so `plan_log` keeps every plan the planner made: its action names, cost,
the re-plan kind (`None` for the first) and reason, and `at_step`, the
number of actions run before it. `result.narrative()` interleaves those
with failed actions from `execution_history` and the run's ending, and
`result.explain()` joins the lines; `langgoap plan --run` prints it.

## Deep Agents and tool interop

LangGOAP graphs compose with the LangChain ecosystem in both directions.
`goapify_tool` turns a LangChain tool into an `ActionSpec`, with an
optional `EffectValidator` to check the tool's effects, and
`create_goap_agent` builds a graph from a list of tools and a goal.
`create_goap_tool` wraps a compiled graph as a `StructuredTool`,
`create_goap_subagent` exposes it as a Deep Agents sub-agent, and
`format_goap_result` turns a run's result into a compact report for the
calling agent. `GoapSubgraph` and `add_goap_subgraph` embed a graph as a
node of a larger `StateGraph`.

## Related reading

- {doc}`../api/index` — public API reference.
- {doc}`../examples/index` — runnable tutorial notebooks.

```{toctree}
:maxdepth: 2
:hidden:
```
