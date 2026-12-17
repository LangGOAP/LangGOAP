# Changelog

All notable changes to LangGOAP are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.2] — 2026-12-17

### Fixed

- The trace reader (`tool_steps` and everything built on it) ignores the automatic `lc_<uuid>` ids langchain-core 1.9 gives every message, as langchain-core's own message equality does. A harness or trace that rebuilt its conversation got new automatic ids each time, so the same message could count as several and its tool calls be read more than once. Ids a caller or model gave, `lc_run-` ids included, count as before.

## [0.6.1] — 2026-12-17

Not published to PyPI: its release run stopped on the minimum-versions check (the langchain-core 1.9 ids fixed in 0.6.2). 0.6.2 carries these changes.

### Added

- `langgoap.distill.check_tool_steps(trace, run_messages)` checks a trace against the run it recorded. `run_messages` is the conversation as the run holds it (a graph's final `messages`, its checkpointed state, or the list a harness built). It is read as one list, without the merging trace readers do. The tools and answers, arguments, results, errors and turns read from the trace must match it, in order; otherwise `TraceMismatchError` names each difference. It returns `tool_steps(trace)`. A reader that loses a call now fails instead of returning a shorter, clean-looking list. The live τ² harness runs it on every conversation. Suggested by Rithvik Duddupudi (#341).

### Fixed

- `tool_steps` (and `distill_tool_actions`, `learn_tool_catalog` and goal invention, which read conversations through it) no longer merges repeated messages that have no ids. A user who said "yes" twice, an answer given twice, or the same tool call made twice without call ids each counted once, so a step went missing or landed in the wrong turn. Messages without ids are now told apart by where they occur. A tool result without a call id answers the earliest unanswered call without an id, and a `user_tools` call without an id still reads as an answer, its result as the user's reply. Messages with ids, which LangGraph's `add_messages` gives every message, read as before. Reported by Rithvik Duddupudi (#341).

## [0.6.0] — 2026-12-16

### Added

- `langgoap.integrations.learned.learn_tool_catalog` learns a GOAP agent from a tool-calling agent's recorded conversations. Each tool that changed something becomes an action, and `ToolCatalog.agent(goal)` builds a compiled agent for one goal. Its actions call the real tools with the arguments the goal fixes. The tool the agent used to look each kind of record up becomes a sensor, so each planning round starts from the real state. What a tool returns updates the world state. See the *Learn a GOAP agent from a ReAct agent's conversations* notebook.
- `ToolCatalog.read(entities)` looks records up with the learned lookup tools, with no model. `ToolCatalog.interpreter(llm, facts)` is a `GoalInterpreter` over the actions on those records, so one model call turns a plain-English request into a goal, values copied from arguments included (a cancellation's reason). `ToolCatalog.agent` takes that `GoalSpec`. The *From a ReAct agent to a learned GOAP agent* tutorial compares the two on Claude Opus 5.5: on five new retail requests both are right every time, and the learned agent makes 5 model calls to the ReAct agent's 29, at $0.10 to $0.41, replayed from LLMTivo recordings by `test_learned_vs_react.py`.
- `build_action_catalog` lists the facts an action sets from its arguments (`metadata["sets_from_arguments"]`, which `ground_catalog` now fills), and the interpreter's prompt asks for them, written as compact JSON for list and object arguments.
- `distill_actions` learns facts a call sets to its own arguments (`ActionCandidate.from_arguments`): a cancellation's reason, a return's payment method, or an address built from separate address arguments. These were learned as one outcome per recorded value or, when no value repeated, as data, so no goal could ask for a new value. `determinized(values)` and `ground_catalog(..., goal=)` take the value from the goal, and each grounded action's `metadata["arguments"]` holds the call it stands for. `replay_fidelity` checks that a recorded write equals its argument, and `render_catalog` lists the copied facts.

- `distill.ground_catalog(candidates, families, entities)` grounds lifted action
  schemas against an explicit per-entity universe. `replay_fidelity` now plans
  against those grounded actions instead of only replaying each observed call.
  On the checked-in τ² conversation fixtures, the status-family grounded
  catalog reproduces all 7 retail and all 5 airline traces, matching the flat
  catalog. Sync and async agent runs also reach the same fixture-derived goals.
  Full grounded replay averaged 1.54 ms for 7 retail traces (14 fixture order
  IDs) and 0.90 ms for 5 airline traces (14 reservation IDs) on Python 3.13;
  this is a small fixture benchmark, not large-catalog scaling evidence.

- `distill.observed_records(turns, records={"order": "order_id"})` turns what a message-based agent saw into a trace of entity facts (`order_status[#W1]`). A field that an observed record lacks is observed absent (`None`), so `backfill` keeps a field that a later write adds as a change (#299). With a catalog, `GoalCandidate.unmodelled` keeps what the runs changed outside the catalog's facts (a refund in a payment history), where before it was dropped. On the τ² run below, recall rose from 0.333 to 0.667 and precision went from 1.000 to 0.857. The one wrong condition is the recorded agent's own cancellation reason, which differs from τ²'s reference. The 0.90 bars are still missed.
- `distill.backfill(trace)`: each observed fact holds from the start until it is first seen (the frame assumption). In traces labelled from what an agent saw, a lookup then reads as no change, and goals and preconditions see changes rather than discoveries. Goals inferred from a ReAct agent's τ²-bench retail runs (#271, pre-registered in `research/experiments/2026-12-09-goal-inference-tau2.md`, test `test_goal_inference_tau2.py`):
  - **precision 1.000** against τ²'s ground-truth end states, and every recovered goal is plannable with the distilled catalog;
  - a run that changed nothing gets no goal;
  - **recall 0.333**, which misses the pre-registered 0.90. Fields that a write itself adds (`cancel_reason`, `return_items`) are back-filled away, and the refund in `payment_history` is not a catalog fact. #299 tracks both.
- Goals inferred from traces (`langgoap.goal_inference.infer_goals`, #271). A distilled catalog is half a planning model; this proposes the other half.
  - The candidates are the closed sets of what successful runs changed: their end state less their start.
  - A candidate that a failed run also reached is too weak, and is rejected along with the runs that reject it. Success defaults to "no error"; pass `succeeded=` to use an evaluator score or feedback.
  - Goals are chosen greedily by how many runs they explain. What only some of a goal's runs changed is reported as a side effect, not required.
  - Given the catalog (`candidates=`), the planner checks each goal from every run's start. `plannable` is the share of runs it reaches, and `optimality` is the optimal plan's cost over what the run spent (goal recognition as planning, Ramírez & Geffner 2009/2010). A low score flags a goal or a catalog that doesn't explain the agent's route.
  - Accepted on a real `StateGraph` with three goals, where failed runs reject `logged_in == True`.
- Entity-keyed facts (#294, phase 1 of #288). A policy rule like "an order can be cancelled only if *its* status is pending" is about the entity a call names; a fact of the whole conversation can only say "the last order seen is pending".
  - `FactSpec(entity="order_id")` declares a family. Its labelling function returns `{entity_id: value}`, labelled states hold `order_status[#W1]`-style keys, and `TraceStep.args` keeps each call's arguments.
  - `distill_actions(families={"order_status": "order_id"})` binds each step to the entity its call names, as lifted SAM binds facts to action parameters (Juba, Le & Stern, KR 2021). The result is lifted preconditions and effects (`order_status[order_id] == "pending"`). Facts about other entities don't bind.
  - `replay_fidelity(families=...)` and `check_distilled(families=...)` thread one key per entity and ground each candidate with the step's arguments. A call that mentions other entities (a user's reservations) discovers them without that counting as its effect. A lifted catalog isn't planned until it is grounded per entity (phase 2), so its replay reports `reproduced == 0`.
  - `invent_facts(entities=True)` lets the proposer write families. Requirements name a family by its lifted key, and a family whose argument no call passes is fed back. `fact_families(facts)` gives the mapping.
  - With the reference facts as families and the exact policy as the prior, the τ² corpus reproduces the hand-written catalogs exactly on retail and airline (pair F1 1.000; with global facts the bound was 0.894 and 0.543).
  - With invented families, the pre-registered gain of +0.10 pair F1 was not reached:
    - retail went from 0.758 to 0.857 against a bar of 0.858, and recall became perfect;
    - airline was flat (0.853 to 0.851), with about four times fewer false refusals but more misses;
    - admissibility of the recorded calls rose in both (0.826 to 0.904, and 0.885 to 0.923).

    The ceiling is the proposer's vocabulary and prior, not the binding. `research/experiments/2026-12-09-lifted-facts.md` has the full results. Telecom's `get_details_by_id(id)` names several kinds of entity, so name binding does not apply there yet.
- `invent_facts`, `propose_facts` and `propose_requirements` no longer crash when the model calls no tool (tool-calling structured output then returns `None`). The empty answer is fed back as a malformed one.
- Preconditions from a policy (`distill_actions(requires=..., trust=...)`, #287). By default, induction keeps every fact that held each time a node ran (SAM's sound model, Stern & Juba 2017). It is sound but rarely minimal: a lookup that only ever ran before login comes out requiring `logged_in == False`. `requires` maps node names to the fact values the policy says they need, and preconditions are chosen around it, as in the version-space learners ASCAL (Aineto & Scala, KR 2024) and OLAM (IJCAI 2021):
  - Facts that held but that the policy doesn't name go to `ActionCandidate.dropped`.
  - Each refused run (an error that reads as a refusal) must stay explained by a precondition false at the time. A fact only one refusal points to is added even if the policy forgot it. A refusal no fact explains goes to `ActionCandidate.unexplained`, which signals that the vocabulary is missing a fact.
  - A required fact that a successful run had at another value goes to `ActionCandidate.contradicted`. With `trust="policy"` (the default) it stays a precondition, because agents break policies their tools don't enforce and still succeed; `replay_fidelity` reports those runs. `trust="runs"` drops it, for an environment that refuses whatever its preconditions forbid.
  - A node the policy names that never ran still gets a candidate (`observations=0`), so its tools are in the catalog.
  - `render_catalog` notes each of these.
- `langgoap.invent.propose_requirements` / `apropose_requirements`: a model reads the policy and states, for each tool, the fact values it needs, citing the policy sentence. Answers outside the vocabulary are discarded (`Requirements.discarded`), so the prior cannot invent facts. `invent_facts(requirements=True)` induces with that prior in every round and feeds unexplained refusals back to the proposer.

  The pre-registered evaluation (`2026-12-09-policy-prior`) failed. With the reference facts and the version space proper, held-out pair F1 was airline 0.605 and telecom 0.522: the bar was 0.85, and without a prior it was 0.737 and 0.465. Agents break policies their tools don't enforce, so successful runs rejected correct requirements. The breakdown led to three changes, all exploratory:
  - the `trust="policy"` default;
  - a prompt that lists a rule stated for every action under each tool it covers;
  - `invent_facts` gating each round without the contradicted requirements, since otherwise the prior that required least won.

  With the reference facts, airline then reached 0.999 and retail 0.869. With invented facts, airline reached 0.853 and retail 0.758. Telecom stayed at 0.34–0.37 because the model never applied "identify the customer first" to the tools. Review the proposed requirements: they are a prior, not a result.
- Distill from runs recorded in LangSmith (`langgoap.distill`, #268). It needs no re-run of the agent.
  - `traces_from_runs(runs)` rebuilds the `Trace`s that `record_trace` would have recorded from the run tree LangGraph's tracing writes: one root run per invocation and one child run per node. The runs can come from `langsmith.Client.list_runs` or from LangChain's `RunCollectorCallbackHandler`, as a flat list or as trees.
  - `traces_from_langsmith(client, project_name, since=, filter=, limit=, keys=)` reads a project's invocations.
  - Coverage: parallel supersteps, `Send` tasks, subgraphs (one step each), failing nodes and interrupted threads (a trace per invocation). The state before each step includes values merged by reducers.
  - `keys=` reads only the named state keys.
  - Each `TraceStep` and `Trace` keeps the `run_id` behind it, for provenance; it is not compared.
  - The support agent's traces, served back through a LangSmith-format client, distill to identical candidates and replay reports.
  - `traces_from_otel(spans)` does the same from OpenTelemetry spans of graph runs, so runs exported to any OTLP backend can be distilled. It takes SDK spans, an OTLP JSON export or OTLP span objects, with hex or base64 IDs. It reads both conventions LangGraph runs are exported in:
    - LangSmith's OTel export (`gen_ai.prompt` / `gen_ai.completion`, `langsmith.metadata.*`);
    - OpenInference, as Arize Phoenix receives it (`input.value` / `output.value`, `metadata`). OpenInference writes a one-key dict as its bare value, so the key is recovered from the state the next nodes recorded seeing. A value that changed nothing stays unknown, with a warning.

    Both conventions, on real spans, give the same traces as `record_trace` for every graph shape above and identical candidates for the support agent. The dev group gains `opentelemetry-exporter-otlp-proto-common` and `openinference-instrumentation-langchain`, used only to produce those fixtures.
- Change detection for calibration (`langgoap.changepoint`, #272). It runs Bayesian online change-point detection (Adams & MacKay, 2007) on each action's failure, cost and duration streams, in pure Python:
  - `BernoulliModel` and `StudentTModel` (log scale for costs and durations) are the conjugate models;
  - `ChangeDetector` handles one stream;
  - `ChangeWatch` keeps one detector per (action, stream, context).

  `CalibrationTracer(watch=...)` feeds the watch every observation it records. A `ChangeAlert` says when the change began (`since`), so the next snapshot can be built from `load_observations(store, since=alert.since)`. Each alert gives the stream's mean before and after the change, and `on_change` hears every alert. The recursion is tested against the exact posterior over segmentations. Unlike the reference implementation, a run longer than `max_run_length` is merged into the longest bucket rather than dropped, since dropping it raised false changes at the boundary.

  In a pre-registered study (an unannounced 2.5× supplier price rise, 30 seeds × 600 runs), recalibrating from the detected change cut cost per success in the 100 runs after the rise by 3% compared with a fixed 150-run window (CI excluding zero). It detected the rise within 10 runs in 29 of 30 seeds, with 0.1 false alarms per seed.

  `build_snapshot(since={(action, stream): moment})` gives one stream of one action a window of its own. Attempts, failures and outcomes follow `"failure"`, the mean cost follows `"cost"`, and durations follow `"duration_ms"`. `ChangeWatch.since()` returns the windows its alerts imply, so after a price change the costs start at the change while the failure record keeps its whole history. Observations from `simulate()` now carry a `recorded_at` on a simulated clock (one minute per run from `SIMULATED_EPOCH`), so these windows work in simulation and the same seed gives the same times. In the same pre-registered study, cutting only the stream that changed recovered 78% of the post-rise loss, where cutting all of an action's history recovered 53%: −0.47 cost per success (USD × 1000), CI [−0.72, −0.23].
- Posterior calibration (`langgoap.posterior`, #272). `build_bayesian_snapshot` takes the same observations, `by`, `cost_metric` and `since` windows as `build_snapshot`, and returns a `BayesianSnapshot` with the same freeze, version, diff and save/load contract. It holds posteriors instead of point estimates:
  - failure rates are Beta, so nine clean runs no longer mean a failure rate of 0;
  - outcomes are Dirichlet;
  - costs and durations are lognormal (Normal-inverse-gamma on the log scale).

  A context borrows from the action's *other* contexts: `Priors.pooling` pseudo-observations for failure rates and outcomes. For costs it borrows at most that much, less when the contexts' means spread more than their noise explains (moment-estimated, as in a normal hierarchical model). Uses:
  - `ActionPosterior.failure_interval()` gives exact credible intervals, and `to_markdown()` reports them;
  - `apply_costs(statistic="q95")` gives risk-averse costs, a quantile of the posterior over each action's expected cost (per success with `account_for_failures`). A thinly measured action pays for its doubt, so a planner that would take a cheap-looking action seen three times takes the well-measured one instead;
  - `transition_model()` draws outcomes and failures from the posterior predictive for MCTS rollouts.

  Default planning keeps the point snapshot: no pre-registered study has shown posterior costs to plan better as defaults.
- Multi-objective search over deployment knobs (`langgoap.optimization`, #272; new `optimize` extra, Optuna ≥ 4).
  - `optimize` / `aoptimize` search knobs in the simulator, such as cost weights, which actions to plan with, recalibration, `max_actions` and graph options, and return the Pareto front.
  - The search space is written define-by-run: `space(trial)` returns a `Policy`, so one knob can depend on another.
  - Every trial runs the same goal, start states, scenarios and seeds with common random numbers.
  - Objectives have directions (`OBJECTIVES`: maximize success, minimize cost per success, p95 latency and others) and are never summed with weights. `budgets=` are constraints: an upper bound for a minimized metric, a lower bound for a maximized one.
  - Each `TrialResult` records:
    - a 95% bootstrap interval over seeds per objective;
    - the seeds;
    - `catalog_hash` of the catalog;
    - the snapshot version and the sampler seed.

    `storage=` saves each trial as it finishes, and the study resumes from there.
  - `baseline=` measures a hand configuration on the same draws, and `OptimizationReport.beats_baseline()` lists the front trials that dominate it.
  - The sampler is Optuna's multi-objective TPE with constraints. The sync and async variants share one step function.
- `examples/tutorials/supply_chain_what_if.ipynb` (with `test_supply_chain_what_if.py`) runs the supply-chain screencast's catalog through three what-if scenarios, then searches its knobs:
  - an announced peak-season surcharge, which the planner reads and ships express for the season;
  - a standard-carrier outage, which it survives by replanning;
  - a silent vendor price rise, which only a recalibrating policy notices.

  The search finds configurations that dominate the hand configuration.
- What-if simulation through the real runtime (`langgoap.simulation`, #272).
  - A `Twin` holds what each action really does: an `ActionTruth` with failure rate, cost, latency and outcomes, fixed or a function of the state. It can be built from a `CalibrationSnapshot` of real runs, per context.
  - A `Scenario` changes that world with deltas, each for a window of runs and optionally under conditions:
    - `PriceChange` is unknown by default, so only what is paid changes. With `known=True` it is also a `price_factor.<action>` fact that the planner's cost reads, as when the change is announced and a sensor or price feed enters it.
    - `FailureRate`, `Latency`, `SetFact` and `RandomFact`.
  - A `Policy` is a configuration under comparison: catalog changes, graph options, and optional recalibration from what it observed.
  - `simulate` / `asimulate` run every scenario × policy × seed through a compiled `GoapGraph`, so planning, replanning, guards and termination behave as in production. Draws use common random numbers across scenarios and policies.
  - `SimulationReport` gives success rate, cost per success, p50/p95/CVaR cost, latency p95, plan counts, and paired bootstrap comparisons over seeds.
  - `price_break_even` finds the price factor at which the planner stops choosing an action.

  In a pre-registered study (a cheap supplier raising prices 2.5×, 30 seeds × 600 runs), entering the announced rise as a known fact brought cost per success in the 100 runs after it to within 1% of an oracle. Learning the rise from observations cost about 6% more.

- Model calls by role reach the tracers. `ActionResult.llm_usage` records
  the calls each action made while it ran, by role (`{role: {"calls",
  "tokens", "cost_usd"}}`, summed over its QoS tries, a failed try
  included), as every `CostAccumulator` involved counted them. The
  OpenTelemetry `execute_tool` span carries the action's
  `langgoap.action.llm_role` and `langgoap.llm.{role}.calls` / `.tokens` /
  `.cost_usd`; LangSmith action runs carry `llm_role` in their inputs and
  `llm_usage` in their outputs; the logging tracer logs both; and every
  `DecisionLogTracer` record has `llm_calls_by_role`, the calls its planning
  round made (a sensor's or a condition resolver's), which is empty when
  only search decided. `langgoap.callbacks.llm_usage_scope()` /
  `LLMUsage` / `current_llm_usage()` count the calls of any block.
- Per-action timeouts (#252). `ActionQos(timeout_s=...)` bounds one attempt:
  past the deadline the executor stops waiting and records a failed attempt
  with the new `FailureKind.TIMEOUT`. The error, `langgoap.qos.ActionTimeoutError`,
  is a `TimeoutError`, so the default `retryable_exceptions` retry it, and
  when the attempts run out the planner re-plans around the action. It
  works on `invoke` and `ainvoke` alike, and each member of a parallel wave
  has its own deadline. An async callable is cancelled. A sync one cannot
  be, so it is left to finish in a daemon thread with a copy of the state.
  `validate_domain` warns (`timeout-abandons-call`) when such an action is
  not `idempotent` or `read_only`.
- Calibration from a store or LangSmith (#253).
  `CalibrationTracer(store=..., namespace=...)` writes every observation to a
  LangGraph `BaseStore` as well. `load_observations(store, namespace,
  since=...)` / `aload_observations` read back what every process wrote, for
  `build_snapshot`, and `langgoap calibrate --store postgresql://...|redis://...
  [--namespace ...] [--since ...]` does the same from the command line.
  Recording an attempt is one `put` to keys only that tracer writes; reading
  uses `get` only. `observations_from_langsmith(client, project_name, ...)`
  builds the same observations from the action runs a `LangSmithTracer`
  sent, whose outputs now carry `effect_keys` and whose metadata carries the
  run's `thread_id`. Observations record `recorded_at`.
- Gates for distilled catalogs (#254). `langgoap.distill.check_distilled(candidates,
  traces, goal=None, lint=True, fail_on="error", fuzz=False, ...)` returns a
  `DistillReport` (`ok`, `problems()`) holding the replay report, the
  `validate_domain` findings and, with `fuzz=True`, a `fuzz_domain` report
  or shrunk failure per scenario (a trace's start and the facts it changed,
  or `goal`). Lint runs once per start: an error from any start counts, a
  start-dependent warning only when every start shows it, so an action no
  recorded start lets run is reported as dead and a branch is not.
  `render_catalog(candidates, findings)` writes the findings into the
  generated catalog's header.
- Replans from precomputed contingencies (#255).
  `langgoap.planner.contingency.ContingencyStrategy(inner)` computes, right
  after a fresh plan, each step's contingency (the plan if that step fails)
  and answers the observer's failure replan from it after one plan
  simulation instead of a search. Answers are keyed on the exact planning
  state, goal, catalog and blacklist and replayed (preconditions, costs)
  before use, so they match a fresh search; anything else falls back to the
  inner strategy, and every answer it gives is kept for next time. Replan
  latency for a mid-plan failure (`tests/benchmarks/test_contingency_bench.py`,
  mean): 814 us -> 34 us on a 6x6 road grid, 5.1 ms -> 65 us on 10x10,
  23.6 ms -> 107 us on 14x14. The first plan pays one search per step for
  it (7.8 ms, 77 ms and 430 ms); `precompute=False` keeps only the answers
  searched on misses.

- Tool-level distillation for ReAct agents (`langgoap.distill`, #269). A `create_react_agent` (or any agent ↔ tools graph) has two nodes and a `messages` list, so node-level distillation finds no actions worth planning with and no facts. The unit of action there is the tool call.
  - `tool_steps(trace)` reads a trace as `ToolStep`s: the tool, its arguments, its result (JSON-decoded) or error, and the call's position, superstep and user turn. Calls made by one model message (a parallel tool step) share a superstep. A model turn that calls no tool is a `respond` step (`RESPOND`; `respond=None` leaves it out). A trace that continues a thread gives only its own calls; the earlier conversation still counts for positions, turns and sources. Messages are read as objects or in the forms LangSmith, OpenInference and `dumpd` serialize them.
  - Error results (`status="error"`, or `ToolNode`'s `Error: ...` text) are classified without a model, from the exception name and message: `not_found`, `validation`, `refused`, `transient` or `error`.
  - Each argument value is matched against the user's messages and the successful tool results before the call (`ArgumentSource`: the source tool or `"user"`, and the field in its result). Only specific values are matched: strings of at least `MIN_SPECIFIC_LENGTH` characters with a digit, symbol or space, and numbers with at least `MIN_SPECIFIC_DIGITS` significant digits. A match is recorded as evidence, not fact.
  - `distill_tool_actions(traces, tools=...)` returns one `ActionCandidate` per tool. Each carries `ToolEvidence`: outcome and error counts, result shapes, `DataDependency`s ("`order_id` came from an earlier `get_user_details` in 9 of 9 calls"), and, when the tools are given, each tool's description and argument schema. `render_catalog` writes the contract and the evidence above each action.
  - Acceptance: a `create_react_agent` over six of τ²-bench's retail tools (MIT) on scenarios from τ²-bench retail tasks, with real gpt-4o-mini calls recorded once and replayed from a cassette (`tutorial_examples.retail_support`). Tool steps, supersteps and dependencies come out the same from `record_trace`, from LangSmith runs and from OpenTelemetry spans in both conventions. New notebook: `basics/distill_tool_actions.ipynb`.

- Distill from OpenTelemetry GenAI model-call spans (`langgoap.distill`). Most agents, LangGraph or not, are traced at the model call: one span per call with `gen_ai.input.messages`, `gen_ai.output.messages` and `gen_ai.tool.definitions`.
  - `traces_from_genai(spans)` reads such spans as one `Trace` per conversation, so `tool_steps` and `distill_tool_actions` work on any agent exported that way. It takes SDK spans, OTLP JSON, or span records as JSON (as span datasets and `ReadableSpan.to_json()` write them).
  - A conversation is the model calls of one trace that start from the same first message, so a sub-agent or simulated user traced alongside gets its own trace. Messages are merged from every call, so sampled-away spans lose nothing. Messages carry no ids; a tool-calling reply is keyed on its call ids, which survive exporters re-rendering its text.
  - Both `tool_call_response` spellings are read (`response`, and `result` as some exporters write it), in `tool` or `user` messages. A failed model call is a failed `model` step.
  - `tools_from_genai(spans)` returns the declared tools, ready for `distill_tool_actions(tools=...)`.
  - `tool_steps` also matches an argument value found inside a text field of a structured result (a customer's reply in `{"message": "..."}`), and reads `MCP error ...` results as failed calls (a closed connection is `transient`).
  - Acceptance on seven real τ²-bench retail conversations of Claude Opus 4.5 and Gemini 3 Pro from Exgentic's agent-llm-traces dataset (CDLA-Permissive-2.0), with expectations read off the raw spans. They show, among others, a Gemini run that looked orders up before authenticating the customer. `basics/distill_tool_actions.ipynb` gains a section on them.

- `tool_steps(user_tools=...)` and `distill_tool_actions(user_tools=...)` name the tools an agent talks to its user through, for harnesses where it cannot answer directly (a `message` or `ask_user` tool whose result is the user's reply; #282). A call to one is a `respond` step whose result is the text sent. Its result counts as the user speaking: values in it have `"user"` as their source, and it starts a turn. User-role messages after the agent's first message then start no turn, since such harnesses use them for their own instructions.

- **Experimental:** invent planning facts for a message-based agent (`langgoap.invent`, #270). A ReAct agent's state is a list of messages, with no facts like `user_authenticated` or `order_status` for preconditions to be stated over. A model proposes them; the existing gates verify.
  - `propose_facts(model, traces, tools=, policy=)` asks a chat model with structured output for at most `budget` facts. Each comes with a definition and a labelling function `label(history)`: plain Python over the conversation so far. A fact code cannot decide (the user's consent) gets a yes/no question for a judge model instead.
  - Labelling code runs restricted, so honest mistakes stay contained and the code is easy to review: one function, no imports, no `while`, only the methods of dicts, lists and strings, a short list of builtins and a capped `range`. It is not a security boundary. Code that breaks the rules is in `Proposal.rejected`, not raised.
  - `label_traces(traces, facts, judge=, cache=, actions=)` turns each conversation into a `Trace` of fact states, one step per tool call, so `distill_actions` and `check_distilled` run unchanged. Judge questions go in batches of `JUDGE_BATCH`, concurrently under `alabel_traces`, and verdicts are cached by prompt, so a second labelling makes no calls.
  - `invent_facts(...)` runs propose, label, distill and gate in rounds. It feeds problems back to the model, together with its previous vocabulary: rejected code, the exceptions a labeller raised and the undeclared values it returned, facts that never change, lint findings and replay failures. The round with the fewest problems is the result. `conversation_history` and `render_facts` expose what labellers see and the vocabulary for review. Every entry point has an async twin.
  - Why experimental: in the pre-registered evaluation, catalogs induced over the invented facts agreed with hand-written policy catalogs on what is forbidden at an F1 of 0.54 (airline) and 0.40 (telecom) with gpt-4.1. A gpt-5.5 proposer gave 0.58 and 0.40. The bar was 0.7. The proposals were good; the gap comes from induction keeping every invariant fact as a precondition (#287) and from facts that cannot name the entity a call acts on (#288). The module is documented in the API reference only, and its API may change.
  - Integration tests run on real τ²-bench retail conversations, with gpt-4.1's proposals and gpt-4o-mini's verdicts recorded once and replayed. The checks hold the recording to the policy: the invented authentication fact agrees with the lookups on every prefix of every conversation, and the writes come out requiring authentication and the right order status.

### Changed

- The project site is https://langgoap.dev: a landing page with the "GOAP in 4 minutes" video, and the documentation at https://langgoap.dev/docs/ (which opens the latest release). Versioned docs keep their paths (`/main/`, `/vX.Y.Z/`, `/llms.txt`), so earlier links still work; links to `langgoap.github.io/LangGOAP/` redirect. The package's Homepage and Documentation links point there.
- The `optimize` extra accepts Optuna 4 and 5 (`optuna>=4.0,<6`). Development installs use LangSmith 0.16.12 or newer where supported (Python 3.11+), which fixes missing spans in LangSmith's OpenTelemetry export.
- The research-agent live optimizer now persists simulation and live-catalog
  provenance, checks simulated candidates against its hand baseline, and gates
  paired live results on cost, latency, success, and factual accuracy. Empty
  or unscorable findings count as incorrect rather than disappearing from the
  accuracy comparison.

- `replay_fidelity` applies a failed step's update to the state it replays, though the step is still no evidence. A failed node run writes nothing, so node traces replay as before. A labelled conversation can change a fact across a failed call, though, and replaying without that change drifted from the trace.
- The `mcp` extra accepts mcp 2 (`mcp>=1.10,<3`). `langgoap mcp` and
  `create_mcp_server()` serve mcp 2's `MCPServer`, which is what mcp 1 called
  `FastMCP`; with mcp 1 installed they still use `FastMCP`. The tools, their
  arguments and the CLI are unchanged.
- The budget termination policies (`MaxWallClockPolicy`, `MaxCostPolicy`,
  `MaxTokensPolicy`, `MaxLLMCallsPolicy`) say the budget was *reached*,
  not *exceeded*: they stop as soon as the total meets the budget, so
  "Cost budget of $5.0000 exceeded (spent=$5.0000)" read as a contradiction.

### Fixed

- `GoalInterpreter` works with current Claude models. Anthropic's structured outputs close every object in the schema, so the open `conditions` mapping admitted no key and every goal came back empty; current models also refuse the forced tool call `function_calling` relies on. `conditions` is now sent to the model as a list of `{key, value}` pairs (still a mapping in Python), and `ChatAnthropic` models with structured outputs default to `method="json_schema"`.
- The interpreter's prompt asks for the outcome the user asked for even when the world state seems to rule it out, and never for a different one. Asked to cancel a delivered order, Claude Opus 5.5 returned a goal to return all its items instead; the planner is what refuses.
- A learned agent reaches a goal that copies a list argument when the tool stores the same items in another order or with other JSON spacing (a return's item ids, kept sorted). Such goals ended in `no_plan` after the tool had run.
- `tool_steps` and everything built on it (`distill_tool_actions`, `observed_records`) no longer drop tool calls when messages have no ids. Such messages were told apart by their text alone, so a conversation's tool-calling messages, which are usually empty text, collapsed into the first one (#322).
- OTel trace-import tests parse LangSmith versions with PEP 440 semantics, including prereleases, and flush the LangSmith client once after capturing the queued invocations.

- A tool error that reports insufficient funds (`Not enough balance in payment method ...`, from τ²-bench airline) is now a `refused` outcome, not a generic `error` (#285). The environment refused on state, so it is evidence about a precondition, not noise. Airline and telecom conversations from the same dataset as the retail fixture now test `traces_from_genai` and `distill_tool_actions` on two more tool sets.
- `traces_from_runs`, `traces_from_langsmith` and `traces_from_otel` rebuild the state before a superstep of `Send` tasks only with the reducer the recorded states show (#283). Such a superstep is a ReAct agent's parallel tool calls, and no node in it records the full state. A list key that a reducer appends to, `messages` say, was overwritten there, so the `tools` step saw only the last model message where `record_trace` shows the whole conversation. A key accumulates when a recorded value, followed by every update written to it since, is the next recorded value.
- A trace read from recorded runs or spans (`traces_from_runs`, `traces_from_otel`) starts from the state the first node saw, with the invocation's input only filling in keys that node did not see. Before, the input overrode it, so on a later turn of a thread the initial `messages` held only the new message instead of the whole conversation.
- A calibration snapshot's mean cost is summed with `math.fsum`, so the
  snapshot, and with it its version, no longer depends on the order the
  observations were read in.
- The API reference and `llms.txt` / `llms-full.txt` list the modules 0.5.0
  added, which they had left out: `langgoap.predicates`, `langgoap.verify`,
  `langgoap.compound`, `langgoap.distill`, `langgoap.shadow`, `langgoap.fuzz`,
  `langgoap.testing`, `langgoap.planner.rcsp`, `langgoap.planner.por`, and the
  relaxation heuristics in `langgoap.planner.heuristics` (`h_max`, `lm_cut`,
  `h_add`, `h_ff`, `RelaxedTask`). Nothing moved; the names were importable
  from those modules already.
- `render_mermaid` writes a non-default action cost as a second line inside
  the action's box instead of a separate badge node. The badge had no edge
  to its action, so the layout engine was free to put it anywhere, and
  mermaid.ink now draws every badge in a detached column.
- `GoalInterpreter` (and `invoke_nl`) no longer hands back the start state or
  an intermediate flag as the goal of a chained domain. gpt-4o-mini, asked
  for "the desired end-state" of a schema → draft → run → answer domain,
  returned `{"schema_known": False, "sql_drafted": False, ...}` every time.
  The action catalog now ends with the *outcomes* (static effects that no
  precondition is met by), and the conditions instruction says the goal is
  what holds after the request, with a worked example. A guard such as
  `{"answered": False}` on the action that sets `answered=True` does not hide
  that outcome.

## [0.5.0] — 2026-12-05

### Breaking changes

0.5.0 removes and renames APIs without a deprecation period: an old
spelling fails with a plain `TypeError`, `AttributeError` or `ImportError`.
Check this list first; the full entries follow under Added, Changed, Fixed and Removed.

**Code that stops working**

| 0.4 | 0.5 |
|---|---|
| `from langgoap import MaxCostPolicy` (and about 118 other non-core names) | Import from the module: `from langgoap.termination import MaxCostPolicy`. The top-level `langgoap` keeps 47 core names (`ActionSpec`, `GoalSpec`, `GoapGraph`, `plan`, …). The API reference lists each name's module. |
| `from langgoap import pipeline_plan` | `from langgoap.planner.pipeline import plan` |
| `GoapGraph(..., effects="observed")` (also `GoapOptions`, `GoapSubgraph`, `add_goap_subgraph`, `create_goap_agent`, the DeepAgents bridges) | `effect_mode="observed"` (same values) |
| `create_goap_agent(tools, goal, preconditions={...}, effects={...}, costs={...}, ...)` | `create_goap_agent(tools, goal, actions={"search": ActionOverrides(preconditions=..., effects=..., cost=...)})`; field names are singular (`cost`, `result_key`, `duration`, …) |
| `validate_domain(..., tool_maps=...)` | `validate_domain(..., overrides=...)` (the `actions=` mapping above) |
| `create_goap_tool(..., graph_kwargs={...})`, `create_goap_subagent(..., graph_kwargs={...})` | `options=GoapOptions(...)` or the options as keywords |
| `install_langgoap_serde(...)`, `LangGOAPSerializer`, `langgoap.serde` | Delete the call; `GoapState` has been JSON-native since 0.2.0 |
| `CSPRefinementStrategy` | `from langgoap.planner.strategy import refine_with_csp`, then `refine_with_csp(plan, goal)` |
| `ActionSpec.is_async_execute()` | `spec.aexecute is not None` |
| `MulticastStuckHandler.has_async_handlers` | Nothing: the async path always awaits `ahandle_stuck` |
| `langgraph` 1.0–1.2.17 | `langgraph>=1.2.18,<2`, `langgraph-checkpoint>=4.3,<5` |
| `langchain-core` 1.0–1.5.4 | `langchain-core>=1.5.5,<2` |
| `ortools` 9.8 | `ortools>=9.9` |
| `langgoap[checkpoint-redis]` with `langgraph-checkpoint-redis` 0.4–0.5 | `langgraph-checkpoint-redis>=0.6.0,<1` |

**Code that runs but behaves differently**

- **Conditions compare type-strictly.** `1` no longer meets `True`, and `0`
  no longer meets `False`; `1` still meets `1.0`. A sensor that writes
  `0`/`1` for a flag must write `False`/`True`. Use `langgoap.predicates`
  (`Ge`, `In`, `AnyOf`, …) for anything other than an exact value.
- **`GoapGraph(checkpointer=...)` now applies to `compile()` and `invoke()`**,
  not only to the thread API. Such an `invoke()` needs
  `config={"configurable": {"thread_id": ...}}`, or LangGraph raises
  `ValueError`. Pass `compile(checkpointer=False)` to run unpersisted.
  `create_goap_tool`, `create_goap_subagent` and `GoapSubgraph` refuse a
  checkpointer of their own: they run in the caller's.
- **`history_state` defaults to `"delta"`**: each `ActionResult` keeps only
  the keys its action changed. Pass `history_state="full"` if you read
  unchanged keys from the history afterwards.
- **`start()` on an existing `thread_id` raises.** Pass `fresh=True` to
  restart a thread, or continue it with `resume()` / `notify()`.
- **Async-only guards, sensors and resolvers under `invoke` raise
  `TypeError`** instead of being skipped. Use `ainvoke` / `astart`, or give
  them a sync method.
- **Declared effects are a contract.** Under `effect_mode="declared"`, an
  `execute` that returns a dict missing a declared effect key is a
  `contract_violation` and is blacklisted at once instead of retried.
  Return the declared effects, return `None`, or use `effect_mode="merged"`.
- **Parallel waves** no longer let an action read a sibling's write from the
  same wave under `invoke`, and two members writing different values to one
  key raise `InvalidUpdateError`.
- **A goal whose callables cannot be found** (for example a thread resumed
  in another process without `GoapGraph(goal=...)`) raises
  `GoalUnavailableError` instead of running with `value=1.0`.
- **Under `ainvoke`**, a strategy wrapped in a router, lazy decomposition,
  repair, anytime or MCTS strategy has its `aplan` awaited (it was `plan`).
- **`create_goap_agent` raises `ValueError`** for an `actions=` entry that
  names no tool.
- **`StoreExecutionHistory.query_failures`** returns runs where the named
  action failed even if the run recovered, and no longer returns failed runs
  where the named action succeeded.
- **Dynamic costs:** a callable `cost` without `cost_keys` now logs a warning
  when the graph is built, because it switches the A* heuristic off.
  Declare `cost_keys` (or `()`), and read live data in a sensor rather than
  in the cost.

### Added

- Interval folding, opt-in with `plan(..., fold_intervals=True)` or
  `AStarStrategy(fold_intervals=True)` (#157, phase 6): A* treats two
  numbers that actions assign to a key as one state when they fall in the
  same interval between the constants that key's conditions mention
  (`x = 21` and `x = 37` under `x >= 20`; each constant is its own
  interval). It is an exact bisimulation, so plans stay optimal and keep
  the real values. Keys a cost reads, keys changed by `Inc` / `Dec`
  (between two bounds the increments left still matter), and every key
  while a dynamic effect is in play are not folded. Off by default because
  it costs a little per node where there is nothing to fold.
  `tests/benchmarks/test_interval_folding_bench.py`, same machine, mean
  per plan, off vs on: dials each set by one of 8 or 16 distinct
  setpoints, then `finish` needs every dial `>= 20`: 2 dials x 8 values
  933us vs 265us (3.5x faster), 3 x 8 11.0ms vs 1.12ms (9.8x, 342 vs 21
  nodes expanded), 3 x 16 74.9ms vs 2.17ms (34x). Two values per key,
  nothing to fold: 4 keys 149us vs 231us (1.55x slower), 8 keys 2.93ms vs
  6.33ms (2.2x slower, same 257 nodes).
- Numeric effects `Inc(n)` and `Dec(n)` in `langgoap.predicates` (#157,
  phase 4): an effect value still assigns; `Inc` / `Dec` add or subtract a
  finite positive constant, counting from `0` on a missing key (PDDL 2.1
  `increase` / `decrease`). `ActionSpec.get_effects` returns the resulting
  numbers, so A*, MCTS, the simulators and the executor (every
  `effect_mode`, and dicts an `execute` or a dynamic effect returns) apply
  them alike; a key holding a non-number raises `TypeError`. The
  reachability pre-check, lint and `explain_no_plan` reason by direction
  (`Inc` cannot bring `5` below `3`), and `explain_no_plan` names the unmet
  condition with what the actions do to its key (`x < 3 (actions: x +=
  1)`). The count and relaxed heuristics count an increment as one step
  toward any threshold (admissible), partial-order reduction lets two
  increments commute, the backward shortener keeps the assignment a kept
  increment counts from, and the CSP orders an increment before the
  threshold it feeds. A* folds the values of a key that only grows above
  its largest threshold (and of one that only shrinks below its smallest)
  into one state, an exact abstraction that keeps those searches finite;
  a search over a key that both grows and shrinks gives up after
  `UNBOUNDED_NUMERIC_NODE_LIMIT` expansions with a warning. New lint
  findings: `unset-numeric-key`, `numeric-effect-on-non-number`. Plans
  match uniform-cost search on 200 seeded bounded numeric domains.
- Predicate support in domain lint (`langgoap.lint.validate_domain`), delete-relaxation
  heuristics (`h_max`, `lm_cut`, `h_add`, `h_ff`), and Strong Stubborn Set
  partial-order reduction (`StubbornSetPruner`) (#157, phase 3):
  - `validate_domain` evaluates predicates (`Eq`, `Gt`/`Ge`/`Lt`/`Le`, `In`,
    `Not`, `Absent`, `AnyOf`, and `closed_world=True`) via `condition_met` /
    `satisfied_by`, respects strict effect typing and predicate implication in
    `dominated-action`, treats dynamic effects as unable to achieve `Absent()`,
    and emits a new `unsatisfiable-predicate` error (powered by exact
    decidable `is_satisfiable` / `is_satisfiable_when_present` in
    `langgoap.predicates`) for contradictory predicates such as
    `Not(AnyOf(Not(Gt(5)), Not(Lt(3))))` or `Gt(float("inf"))`.
  - `RelaxedTask` and `StubbornSetPruner` compile predicate conditions as
    derived condition facts achieved by any effect satisfying them (preserving
    the zero-overhead plain-catalog fast path), fixing admissibility,
    completeness, and `h_ff` relaxed-plan layer ordering on predicate and
    closed-world catalogs.

- `GoapGraph.cancel(thread_id)` drops a thread's queued calls and cancels
  its in-flight async run (`ThreadCancelled`), and `timeout=` on `start`,
  `notify`, `resume` and their async forms bounds a call: the wait for the
  thread's turn and, on the async methods, the whole run, sensing
  included (#145). A start that is cancelled or times out releases the
  goal pins it took (#131).

- `FailureKind` and `ActionResult.failure_kind` (#137): every failed action
  is typed `transient`, `rejected`, `contract_violation`, `guard_denied` or
  `human_denied`, stored in the checkpoint and shown to tracers. The
  observer and the planner's explanations key on it instead of on
  error-text prefixes. A record from an older checkpoint gets the kind its
  error text implies.
- `GoapGraph(strict_contracts=True)` raises the new `ActionContractError`
  when an action breaks its declared-effects contract (#137).

- `ActionResult.duration_ms` and `ActionResult.effect_keys` (#233): the
  executor times the action's
  `execute` / `aexecute` itself and stores the result with the record, so
  it is checkpointed and survives a resume in another process. It sums
  every QoS try of the record (a failed try included) and leaves out the
  back-off between tries, the guards, an approval's wait for the operator
  and the sensing that settles the effects; a wait's is its prepare step,
  not the pause. `None` when nothing ran in the step that wrote the record
  (guard block, denial, an attempt reconciled as done, a wait prepared in
  an earlier step) and on older records; not compared by `==`.
  `CalibrationTracer` now reads it instead of timing from
  `on_action_start`, which runs before the approval `interrupt()`: a gated
  action's `duration_ms` included the operator's think time, and was
  `None` after a resume in a fresh process. `effect_keys` names the
  action's declared effect keys (sorted; `None` on older or hand-built
  records, not compared), so `CalibrationTracer` builds an attempt's
  outcome from the record alone and no longer listens to
  `on_action_start`: an attempt resumed in a fresh process used to record
  no outcome, so the empirical transition model never counted it.
  `OpenTelemetryTracer` records `duration_ms` as
  `langgoap.action.duration_ms` on the `execute_tool` span, and
  `LangSmithTracer` in the action run's outputs.

- `GoapOptions` (#148): one frozen value with every `GoapGraph` option,
  accepted by `GoapGraph(options=...)`, `create_goap_agent`, `GoapSubgraph`,
  `add_goap_subgraph` and the DeepAgents bridges, which also take the same
  names as keywords. Every on-ramp forwards it along one path, so the
  options they used to drop (`effect_mode`, `goal`, `checkpointer`,
  `on_stop`, `max_actions`, `always_observe`) now arrive, and a misspelt
  option raises the same `TypeError` everywhere. Keywords override the
  options object by one rule on every on-ramp (those differing from their
  default win). The effect mode is `effect_mode=` on all of them.
  `GoapSubgraph` / `add_goap_subgraph` reject a `checkpointer` option,
  since a sub-graph uses its parent's; pass `compile(checkpointer=...)` to
  run one standalone.
- `ActionOverrides` (#148): `create_goap_agent(tools, goal, actions={"search":
  ActionOverrides(preconditions=..., effects=..., cost=...)})`. A name that
  is not one of the tools raises `ValueError`.
- `create_goap_agent`'s goal is the graph's default: `agent.invoke({"world_state":
  ...})` runs it, and a `GoapGraph(goal=...)` compiled graph does the same.
- Errors that say what to do (#148): a raw LangChain tool given to
  `GoapGraph` says to wrap it with `goapify_tool`; `GoalSpec("a")` names
  the mapping it needs; a zero-argument `@goap_action` is rejected when
  it is defined.

- Run narrative (#140): every plan is kept in a new `plan_log` state key
  (action names, cost, re-plan kind and reason, the step it was made at),
  and `GoapResult.narrative()` / `explain()` tell the run's story: each
  plan, each failed action, and how the run ended (a compensation
  re-plan and a `compensated` ending included). `langgoap plan --run`
  prints it (on stderr, so `--format json` stays parseable).
- The README opens with a quickstart that needs no API key (#140); a test
  runs the README block itself.

- Agent Skills (#149): `skills/langgoap-authoring/SKILL.md` (actions,
  condition predicates and sensors, `cost_keys` and `strict_costs`,
  failures and declared-effect contracts, waits and approvals, reading
  `no_plan_explanation`) and `skills/stategraph-to-langgoap/SKILL.md`
  (conditional edges and fallbacks to preconditions, effects and costs,
  keeping the LLM calls in the actions, checking with shadow mode), in the
  open Agent Skills format coding assistants load. A test checks their
  front matter and size and runs every code block with deprecation
  warnings as errors.

- Empirical calibration (#161): `CalibrationTracer` records per-attempt
  latency, success and outcome (optionally per state features) and a
  measured cost: `cost="duration_ms"` (the time `execute` ran, from
  `ActionResult.duration_ms`, #233), a world-state key
  such as `"total_cost_usd"` or `"total_tokens"` (its growth over the
  attempt), or a callable `(record, state_before) -> float | None`. Without
  `cost=` no cost is recorded; the declared cost is never fed back. A
  guard or operator denial is not an attempt and is not recorded.
  `CalibrationSnapshot` freezes the observations under a content-addressed
  version (the cost metric included) with a parent and a diff covering
  per-context changes, applies the mean measured cost per attempt to
  actions (`apply_costs`; `account_for_failures=True` divides it by the
  success rate, the expected cost per success, and refuses a snapshot with
  no cost metric), and gives an `EmpiricalTransitionModel` for MCTS. The
  tracer is thread-safe and can be shared by concurrent runs and the
  parallel executor. `langgoap calibrate [--cost-metric NAME]` builds a
  snapshot from observation files and diffs it against the previous one.
  All names are exported from `langgoap`.

- Resource-constrained search (#152): with hard `max` limits, no hard `min`
  and non-negative resources, the pipeline plans with the resources
  (`langgoap.planner.rcsp.resource_constrained_plan`): labels carry the
  accumulated resource vector, are pruned over a limit and dropped when
  dominated. It returns the cheapest plan that fits, or proves none does;
  `CSPMetadata.proven` marks both, and a proven no-plan explanation says
  so. Limits are checked exactly as `validate_plan` checks them (a
  `0.1 + 0.2` total exceeds `max=0.3` in both), several hard `max` on one
  key apply the tightest, and `proven` is set only on a plan validation
  accepts. `max_labels` (pipeline and `TwoPhasePipelineStrategy`) caps the
  search, falling back to candidate enumeration. `pareto_frontier` gives
  the true Pareto frontier over cost and `Minimize` objectives (NAMOA*).
  Predicate conditions are honoured as in A*: with predicates in play,
  labels tell states apart by typed values (`0` is not `False`).

- Model calls by role (#167): `CostAccumulator` totals calls, tokens and
  cost per role under `world_state["llm_calls_by_role"]`. The role comes
  from the call's `metadata["llm_role"]`, else the running action's
  `metadata["llm_role"]` (the executor enters `llm_role(...)` around it),
  else `CostAccumulator(default_role=...)`, else `"unattributed"`; an
  empty role counts as none. One accumulator may be shared by actions
  running in the same parallel wave: its updates are serialized under a
  lock. `GoalInterpreter` calls count as `decision`. `GoapResult.summary()`
  lists the split, always showing `decision`.
- `DecisionLogTracer` (#167): one JSON-native record per plan, re-plan and
  failed planning round, keyed per thread, to a JSONL file, a `BaseStore`
  namespace and an in-memory `records` list.

- The docs site publishes `llms.txt` and `llms-full.txt` at its root (#150):
  an llmstxt.org index of the docs and of every public symbol with the
  first line of its docstring, and a full-text companion with the concepts
  guide, the examples index and each symbol's module, signature and
  docstring. `docs/generate_llms_txt.py` writes them in `make docs`.

- Plan snapshots (#154): `langgoap plan ... --snapshot PATH` records the
  plan's actions, total cost and strategy, then exits 1 with a unified
  diff when a later run plans differently; `--update` accepts the change.
  `langgoap.testing.assert_plan_snapshot(plan, path)` and `plan_snapshot`
  do the same in pytest (`update=True` or `LANGGOAP_UPDATE_SNAPSHOTS=1`
  accepts a change). Costs are rounded to nine decimals so float noise is
  not a change. A snapshot file that is not valid JSON raises `ValueError`
  (a CLI error, not a traceback), and `--snapshot` is a usage error with
  `-o/--output` or `-f/--format`, since it renders no plan.

- `langgoap mcp` (#160, extra `langgoap[mcp]`): an MCP server with
  `langgoap_lint`, `langgoap_plan_dry_run` (plan without executing) and
  `langgoap_explain`, so a coding assistant can check the catalogs it
  writes. Catalogs and goals are `module:variable` references (goals may
  also be an object of conditions; start states an object, a reference or
  a JSON file path); each call re-executes the referenced module from
  source, so edits are seen. stdio by default,
  `--transport streamable-http` to serve over HTTP. The tool bodies are
  plain functions in `langgoap.integrations.mcp`.
- `validate_domain(actions, goal=None, world_state=None, *, overrides=None)`
  and `langgoap lint` (#151): static checks for duplicate names,
  unreachable goal keys, `actions=` overrides that name no tool, unproducible
  preconditions, unprovided tool arguments, dominated actions, callable
  costs without `cost_keys`, unused effects and dynamic effects. Findings
  (`LintFinding`, `LintSeverity`) carry a stable code, a severity and the
  actions and keys involved; the CLI exits 1 on errors (and warnings under
  `--strict`) and prints text or JSON. Without a start state, findings the
  start state could resolve are downgraded (an unreachable goal to a
  warning). An action is reported as dominated only when a cheaper one has
  the same effects, no more preconditions and the same run-time settings
  (`duration`, `qos`, `max_retries`, `can_rerun`, `read_only`, `utility`,
  `observe`, `effect_validator`).
- `GoalInterpreter(..., reject_unknown_keys=True)` refuses a goal key no
  action sets and the world state does not hold (#151).

- Delete-relaxation planner heuristics (`h_max`, `lm_cut`, `h_add`, `h_ff`) in
  `langgoap.planner.heuristics` and Strong Stubborn Set partial-order reduction
  (`StubbornSetPruner`) in `langgoap.planner.por`, wired into `plan()`,
  `AStarStrategy`, and `AnytimePlanningStrategy` (#156). The defaults,
  `heuristic="auto"` and `partial_order_reduction="auto"`, first run the
  classic goal-count search unchanged (no relaxed task, no pruner is built);
  a search still open after 1,000 expansions restarts with partial-order
  reduction (and `h_ff` when `weight > 1`), and the reduction turns itself
  off when it prunes under 5% of successors over 256 expansions. `lm_cut`
  and `h_ff` stay available by name. Measured on the default `plan()` call
  against the previous release's search, with equal plan costs everywhere:
  independent chains 6x4 267 ms -> 17 ms, gripper (4 balls) 3.3 ms -> 3.1 ms,
  logistics 5.1 ms -> 5.1 ms; the small searches in
  `tests/benchmarks/test_astar_bench.py` change by 0–7% (about 1–2 µs of
  fixed setup per call). Classical STRIPS
  benchmarks (independent chains, blocks world, gripper, logistics) live in
  `tests/benchmarks/test_classical_domains_bench.py`:

  | Domain | `goal_count` (no POR) | `lm_cut` + POR (optimal) | `h_ff` (`w=2`, POR) |
  |--------|-----------------------|--------------------------|---------------------|
  | Chains 4x4 (cost 16) | 611 nodes (46.0 ms) | 17 nodes (1.5 ms) | 17 nodes (0.5 ms) |
  | Chains 6x4 (cost 24) | 15,563 nodes (293.4 ms) | 25 nodes (4.4 ms) | 25 nodes (0.8 ms) |
  | Chains 7x5 (cost 35) | 279,936 nodes (8.6–21 s) | 36 nodes (11.9 ms) | 36 nodes (1.5 ms) |
  | Blocks Sussman (cost 6) | 12 nodes | 8 nodes | 9 nodes |
  | Gripper 4 balls (cost 11) | 241 nodes | 99 nodes | 14 nodes |
  | Logistics 2c 2p (cost 18) | 363 nodes | 71 nodes | 22 nodes |

- Domain heuristics (#164): `heuristic=` on `plan()`, `AStarStrategy` and
  `AnytimePlanningStrategy` also takes a callable `(world_state,
  goal_conditions) -> float` or a `DomainHeuristic(fn, admissible=...,
  name=...)`, for a heuristic written for one catalog (by hand or drafted by
  an LLM). It runs as an explicit heuristic (once, with partial-order
  reduction unless `partial_order_reduction=False`); `admissible=True`
  combines it with the goal count by `max`. `inf` prunes a state; `nan` or a
  negative estimate raises. `evaluate_heuristic(h, actions, tasks)` returns
  a `HeuristicReport`: overestimates against optimal (`lm_cut`) remaining
  cost on every state of each optimal plan, time per call, nodes and plan
  cost against a baseline.

### Changed

- **Breaking:** LangGOAP requires `langgraph>=1.2.18,<2` and
  `langgraph-checkpoint>=4.3,<5` (what LangGraph 1.2.18 requires), for
  `DeltaChannel` (#142). 1.2.18 rather than 1.2.0: on 1.2.0–1.2.17 a node
  run that fails is not recorded in a way trace distillation can read
  (`test_trace_distillation.py::TestReviewFollowUps::test_a_failed_node_run_is_recorded_not_lost`).
- **Breaking:** `ortools>=9.9` (was `>=9.8`). `langgoap.planner.csp` uses
  CP-SAT's snake_case API (`CpModel.new_int_var`, `new_bool_var`,
  `new_interval_var`, `add_exactly_one`, `CpSolver.solve`, `value`), which
  9.8 does not have; 9.9.3963 is the first release with all of it.
- **Breaking:** `langchain-core>=1.5.5` (was `>=1.0.0`; LangGraph 1.2.18
  already needs 1.4.7). Before 1.5.5, `StructuredTool` drops a Pydantic
  argument passed by its alias, so a `goapify_tool` tool with an aliased
  field (#38) was called without that argument
  (`test_goapify_tool_contracts.py::TestInputFiltering`).
- **Breaking:** the `checkpoint-redis` extra requires
  `langgraph-checkpoint-redis>=0.6.0` (was `>=0.4.0`). 0.4.0–0.5.1 store
  LangGraph's `_DeltaSnapshot` as a plain list, so `execution_history` read
  back from `RedisSaver` is a list of lists; 0.5.2 reads it back, but the
  sync saver can lose a checkpoint's writes when `put()` lands after
  `put_writes()`, so a long run read back with `get_state` is missing
  actions. 0.6.0 is the
  first release that passes
  `test_history_channel_backends.py::TestRedis` (sync and async).
- The `checkpoint-postgres` extra declares `langgraph-checkpoint-postgres>=3.0.3`
  (was `>=3.0.0`). Nothing installs differently: 3.0.0–3.0.2 cap
  `langgraph-checkpoint<4`, which `langgraph-checkpoint>=4.3` already
  excludes. The dev group needs `langgraph-checkpoint-sqlite>=3.0.3`
  (3.0.2 calls `Connection.is_alive()`, which aiosqlite 0.22 removed) and
  `pyyaml>=6.0.1` (6.0 does not build on Python 3.12).
- **Breaking:** `history_state` defaults to `"delta"` instead of `"full"`
  (`GoapGraph`, `GoapOptions`, `GoapExecutor`, `ParallelGoapExecutor`)
  (#142): each `ActionResult` keeps only the keys its action changed, with
  their prior values, instead of two copies of the whole world state. A
  40-step run carrying a 10 kB document under `InMemorySaver` stores
  1.06 MB by default, against 1.87 MB with `"full"` on the `DeltaChannel`
  and 18.45 MB with the append reducer of 0.4.0
  (`tests/benchmarks/test_checkpoint_size_bench.py`). Loop time is
  unchanged: the fastest of three alternating runs is within ±1.3% of the
  previous default on every case of `tests/benchmarks/test_loop_bench.py`.
  Pass `history_state="full"` when you read unchanged keys from the
  history afterwards, as `detect_drift(..., by=...)` does; tracers
  (`DriftTracer`, `CalibrationTracer`) see full snapshots in every mode.
- LangGraph's node-level `RetryPolicy`, `CachePolicy`, `TimeoutPolicy` and
  `error_handler` are not adopted for action retries, `read_only` actions,
  timeouts or compensation (#142, #143), because their semantics differ:
  they act on a whole node attempt, while the executor records an action's
  exception as a `failure_kind` result inside the node, so a node policy
  never sees it. Raising instead would make a node retry re-run the
  guards, `on_action_start` and the approval gate (and every member of a
  parallel wave that already succeeded); a cache hit replays a stored
  update without running the action, its tracer hooks or the sensors, and
  `read_only` does not mean deterministic; a `TimeoutPolicy` makes the sync
  `invoke` raise `ValueError` (LangGraph cancels async nodes only) and ends
  the run with `NodeTimeoutError` instead of a failed step (`ActionQos` has
  no timeout to replace); an `error_handler` replaces the failed node's
  update and ends the run unless it routes, while compensation already
  starts from the observer on every lost goal. See *Retries and
  `ActionQos`* in the concepts guide.
- The thread runtime moved out of `GoapGraph` into `langgoap.graph.threads`
  (#234): `GoapThreads` (the thread semantics, now one sans-IO step
  function per call that the sync and async methods both drive),
  `ThreadDispatcher` (the per-thread mailboxes and `on_stop`),
  `ThreadPins` and `KnownThreads`, with `ThreadIO` doing the checkpointer,
  graph and sensor I/O. `GoapGraph`'s thread methods delegate to it, so the
  public API and behaviour are unchanged; `ThreadCancelled` is still
  importable from `langgoap.graph.builder`. The largest response-for-a-class
  falls from 135 (`GoapGraph`) to 56 (`OpenTelemetryTracer`; `GoapGraph`
  43, `GoapThreads` 48), and the package MFCQI score rises from 0.773 to
  0.882.
- **Behaviour change:** `GoapGraph(checkpointer=...)` is the graph's
  checkpointer, not only the thread API's (#235). `compile()` uses it when
  given none (an explicit `compile(checkpointer=...)` wins,
  `checkpointer=False` opts out), and that saver also picks the
  `execution_history` channel (the append reducer for a shallow saver,
  #142), so `invoke()`, `ainvoke()`,
  `invoke_nl()` and `ainvoke_nl()` persist their runs and get at-most-once
  action recording (#141) instead of silently running without either.
  Such a run needs a `thread_id` in `config` (LangGraph raises
  `ValueError` without one); a run it pauses continues with `resume()` /
  `notify()` on that thread, which keep its goal pinned (#131). A graph
  built without a checkpointer runs `invoke()` unpersisted, as before.
  `create_goap_agent` follows the same rule; `create_goap_tool` and
  `create_goap_subagent` now refuse a `checkpointer` with `TypeError`, as
  `GoapSubgraph` does (their runs nest in the caller's and use its
  checkpointer). `fuzz_domain` runs each case on a thread of its own, so a
  `checkpointer` in `graph_kwargs` works.
- **Breaking:** plain condition values compare type-strictly (#157,
  phase 5), as `Eq` always did: `1` no longer meets `True` and `0` no
  longer meets `False`; `int` and `float` are one numeric type (`1` meets
  `1.0`), tuples compare element by element, and a `StrEnum` member does
  not meet its string. There is no flag and no warning release. This
  applies to goals, preconditions, `PlanningState` equality (`{k: 1}` and
  `{k: True}` are two states; the hash is unchanged), A*'s duplicate
  detection, the relaxed heuristics, partial-order reduction, the CSP
  ordering, lint, `explain_no_plan`, and run-time change detection (sensors,
  the observer's deviation check, history deltas, the parallel executor's
  conflict check, the thread runtime's resume diff). New helpers `strict_equal` and `may_equal_loosely` in
  `langgoap.predicates`, and `PlanningState.meets`. A* keeps its frozenset
  fast path whenever no key can hold two values that are `==` but not
  strictly equal (checked once per search), so the default search
  benchmarks stay within noise: `test_astar_bench.py` geomean 0.98x,
  `test_classical_domains_bench.py` 0.97x to 1.04x per domain (phase 4 vs
  phase 5, best of two alternating runs, same machine). A direct
  `PlanningState.satisfies()` call that hits now looks up the stored value
  to check its type: `test_bench_satisfies_hit` goes from 1.6us to 3.2us
  for 50 conditions.
- Thread API: one mailbox per `thread_id` instead of one per graph (#145).
  Independent threads run concurrently, so `asyncio.gather` over `astart`
  calls on different threads returns every result instead of `None` for
  all but one. A call on a busy thread waits for its turn and returns its
  own result; calls made during a run (from an action or `on_stop`) still
  queue and return `None`. Runs on different threads may now overlap.
- **Behaviour change:** under `effect_mode="declared"`, a returned dict that
  misses a declared effect key is now a `contract_violation`: blacklisted
  on the first occurrence instead of retried up to `max_retries`, since the
  same code answers the same way (#137). Its error names the remedies
  (return the declared effects, return `None`, or `effect_mode="merged"`), and
  a `no_plan_explanation` lists it under `contract_violations` instead of
  suggesting more retries. The concepts guide documents the
  declared-effects contract, including why a partial dict is not merged by
  default.

- `GoapGraph(strict_costs=True)` (#139): every callable `cost` must declare
  `cost_keys`, cost functions get a read-only state during planning, and
  each is asked twice the first time it is asked in a pass, raising the new
  `NondeterministicCostError` when the answers differ, which is what a cost
  that calls a live service usually does. `strict_costs()` in
  `langgoap.planner.costs` does the same around a direct `plan()` call.
- `GoapGraph` logs a warning, once per action name, for a callable cost
  without `cost_keys` (#139): such a cost is asked at every node, turns off
  the A* heuristic and, if it calls a live service, makes the plan depend on
  what the service said mid-search. The concepts guide documents the
  pattern: a sensor reads the world, the cost reads the state.

- `GoapGraph.notify_all(event=None, *, keys=None)` / `anotify_all` (#166):
  broadcast a world change to the waiting threads it can affect. Threads
  are found in the checkpointer (so ones another graph or process started
  are included); a thread is notified only when its wait watches one of
  `keys` and its `wakes_on` accepts the event, and the others are neither
  sensed nor run. Returns the notified threads mapped to what `notify`
  returned. Threads run one after another until #145.
- `ActionSpec.wait(..., wakes_on=...)` (#122): the event kinds that can end
  a wait, or a predicate on the event. A notify whose event the wait does
  not listen to runs no `on_resume`, no sensor and no graph, and leaves the
  thread as it is; the executor applies the same filter to a
  `Command(resume=event)` sent to the compiled graph. An event without a
  kind, a notify without an event, and a wait without `wakes_on` are looked
  at as before. Also accepted by `goap_action` and `GoapAction`.

- Actions reach LangGraph's runtime (#144): `execute` / `aexecute` may take
  a `runtime` (`Runtime`: store, context, stream writer) or `config`
  (`RunnableConfig`) parameter, by name or annotation; one-argument actions
  are unchanged.
- Progress stream events (#144): the loop writes `plan_created`, `replan`,
  `step_started`, `step_finished`, `wait`, `goal_achieved` and `failed`
  dicts (`GoapStreamEvent`, `STREAM_EVENTS`) to the custom stream, read with
  `stream(..., stream_mode="custom")`, from both executors, sync and async.

- `execution_history` is a LangGraph `DeltaChannel` (#142): a checkpoint
  stores only the entries its step appended, plus a snapshot every 50
  updates, so checkpoint storage grows linearly with the run instead of
  quadratically. A 40-step run carrying a 10 kB document under
  `InMemorySaver` stores 1.86 MB instead of 18.42 MB with
  `history_state="full"` (1.05 MB instead of 1.11 MB with `"delta"`);
  run time is unchanged (`tests/benchmarks/test_checkpoint_size_bench.py`,
  `tests/benchmarks/test_thread_bench.py`). Threads checkpointed before
  keep working. Verified against the in-memory, SQLite, Postgres and Redis
  savers, sync and async (`tests/integration/test_history_channel_backends.py`).
  The shallow savers (`ShallowPostgresSaver`, `ShallowRedisSaver` and their
  async forms) keep only the latest checkpoint, so a `DeltaChannel` has no
  ancestors to rebuild from and a resumed thread read back an empty history:
  `GoapGraph.compile` gives them the plain append reducer instead.

- Catalog-level verification (#153): `langgoap.verify.verify_catalog` and
  `langgoap verify` check safety invariants (`Never`, `NeverAfter`,
  `NeverState`) over every action sequence the catalog admits from a start
  state, with the shortest counterexample, and report N-1 resilience: a
  precomputed contingency plan for each step of the nominal plan and the
  single points of failure. The CLI exits 1 on a violation (and, with
  `--fail-on-spof`, on a single point of failure).

- Shadow mode (#165): `langgoap.shadow.shadow_run` / `ashadow_run` run an
  existing LangGraph agent unchanged and plan alongside it at every step,
  executing nothing; `compare_trajectory` does the same for a recorded run.
  The `ShadowReport` names divergences (a different next action, steps
  after the goal, unknown or inapplicable actions, no plan), the agreement
  rate, and agent vs plan path cost. `tool_calls` maps a ReAct agent's tool
  messages to actions.

- Compound actions (#158): `langgoap.compound.compound_action` makes a
  sub-`GoapGraph` (with its own goal) or any compiled LangGraph graph one
  action of the catalog. A sub-plan that misses its goal is a failed action
  (`CompoundActionFailed`); on success the action writes what the sub-run
  changed plus its declared effects. Checkpoints nest under the parent's and
  interrupts inside the sub-graph pause the parent. Sync and async.

- Sensors and guards run through one sans-IO step function each
  (`langgoap._sansio`, `sensor_steps`, `guard_steps`) driven by thin sync and
  async drivers, so ordering, fail-closed handling and logging exist once
  (#146, step 1). Behaviour is otherwise unchanged, pinned by a sync/async
  parity matrix.
- Planning strategies are step functions and the planner node has no
  thread bridge (#146). Under `ainvoke` a strategy with `aplan`, or an
  async-only stuck handler, used to push the whole planning pass into a
  worker thread that handed coroutines back to the loop; now the pass runs
  on the event loop and the node's sync / async driver answers what a
  strategy yields. `PlanningStrategy` is unchanged: `plan` is required and
  an optional `aplan` is awaited under `ainvoke`. The new
  `langgoap.planner.steps.SteppedStrategy` is for strategies that wrap
  others or interleave I/O with search: implement `plan_steps`, run a
  wrapped strategy with `yield from strategy_steps(...)`, and `plan` /
  `aplan` are derived. `StrategyRouter`, `LazyDecompositionStrategy`,
  `RepairStrategy`, `AnytimePlanningStrategy` (around A*) and
  `MCTSStrategy` are written this way, so the search stays plain code while
  their I/O is forwarded. **Behaviour change** under `ainvoke` only: the
  `aplan` of a strategy inside one of those wrappers is now awaited (it was
  `plan`), MCTS fires `aon_search_expand` as each node is expanded instead
  of replaying every event after the search, and a stuck handler with both
  methods always has `ahandle_stuck` awaited (before, only when another
  handler was async-only or the strategy had `aplan`). A subclass that
  overrides `plan` is still run through its override on both paths (#132).
  `AnytimePlanningStrategy` around a black-box strategy now runs it through
  a `RunInWorker` request: `invoke` still blocks on the worker thread until
  the deadline, `ainvoke` awaits the thread instead of blocking the event
  loop, and the worker sees a copy of the caller's context variables
  (`strict_costs`, the run config) on both paths. MCTS tree-reuse state
  (`_last_root`, the `advance` carryover) is per asyncio task on the async
  path and per thread otherwise, so concurrent `aplan` / `ainvoke` calls
  sharing one instance no longer cross trees; call `advance` from the task
  that awaited the search.
  New parity-matrix scenarios pin routing, MCTS, anytime A* and a black-box
  inner, the CSP pipeline, utility, lazy decomposition, repair, and custom
  strategies and stuck handlers that await. A planner-node pass
  (`test_bench_planner_node_dispatch` in `tests/benchmarks/test_loop_bench.py`,
  10-step A*, best of two alternating runs) with an `aplan` strategy under
  `ainvoke` drops from 267 µs to 181 µs; the other cases change by -3% to
  +8% (at most 12 µs, the cost of one dispatch request; repeated runs of
  the same code differ by up to 9%), and the end-to-end `test_bench_loop_*`
  and `test_astar_bench.py` numbers are unchanged within their noise
  (about 15% on this machine).

- Predicates as condition values (#157, phase 1), in `langgoap.predicates`:
  `Eq`, `Gt` / `Ge` / `Lt` / `Le`, `In`, `Not`, `Absent` and `AnyOf`. A
  precondition or goal condition can be `{"wait_minutes": Ge(20)}`,
  `{"kitchen": In("late", "failed")}` or `{"approved": AnyOf(True,
  Absent())}`, where before a sensor had to write a derived flag. The
  algebra is closed and hashable, so the planner still prunes by key,
  estimates distances and explains failures: A* (satisfaction, reachability,
  the count heuristic, both plan shorteners), MCTS, the router's features,
  the CSP ordering, the graph's goal check and `explain_no_plan` (which names
  the predicate, e.g. `wait_minutes >= 20`) all read them. Inside a predicate
  equality is strict (`True` is not `1`, also inside tuples; every real
  number, numpy scalars and `Decimal` included, is one numeric type; `bool`
  is not a number), `In` and `AnyOf` compare as sets, and A* tells states
  apart by typed values when predicates are in play. A key holding an
  unhashable value counts as set. Plain values keep their meaning. Goals,
  plans and execution-history records that carry predicates round-trip
  through JSON and checkpoints, and `compute_goal_hash` gives equal goals one
  hash (plain goals keep theirs). A predicate in `effects` raises
  `TypeError`. Catalogs without predicates take the existing code paths; on
  `tests/benchmarks/test_astar_bench.py` searches above 200 µs stay within
  5% of main (main against itself varied up to 6%), and small searches pay a
  fixed 1–2 µs.
- Closed-world goals and actions (#157, phase 2): `GoalSpec(...,
  closed_world=True)` and `ActionSpec(..., closed_world=True)` (also on
  `goap_action` and `GoapAction`) read a missing key as `None` for their
  own conditions, so `{"error": None}` holds when `error` was never set and
  `Absent()` also holds for `None`. The conditions are rewritten into the
  open-world algebra when built (`langgoap.predicates.closed_world_condition`),
  so planners, the graph's goal check and `explain_no_plan` need no changes,
  and the flag round-trips through `to_dict` / `from_dict`. `SoftGoal`
  stays open-world.

- Trace-to-GOAP distillation (#162), in `langgoap.distill`: `record_trace` /
  `arecord_trace` keep each node run of a compiled `StateGraph` (state seen,
  update written); `distill_actions` induces one `ActionCandidate` per node
  (preconditions: facts that held every time; effects: facts always
  written the same; differing writes become observed outcomes, one action
  each via `determinized()`), keeping free text, lists and inputs out of
  the model; `replay_fidelity` checks the model against traces, held-out
  ones included; `render_catalog` writes the candidates as Python for
  review. Nothing is applied automatically.

- Drift detection (#163): `detect_drift(histories, actions, *, by=(),
  min_samples=1, min_rate=0.0)` aggregates where successful executions left
  a declared effect at another value, per action, key and context (the
  `by` keys before the action ran); `DriftTracer` collects the same live
  across runs and sees full snapshots under any `history_state`.
  `DriftReport.to_markdown()` / `to_dict()` present the findings for review
  (`to_dict()` writes a removed key as `{"unset": true}`, apart from an
  explicit `None`); nothing is applied.

- `OpenTelemetryTracer` (#147), in the new `otel` extra
  (`opentelemetry-api` only): `invoke_workflow` / `plan` / `execute_tool`
  spans following the GenAI agent semantic conventions, keyed per graph
  thread, with re-plans, retries, waits and approvals as span events.
  Concurrent runs on one tracer need distinct `thread_id`s; runs without
  one share a single workflow span.  Attribute names live in `langgoap.tracing._otel_semconv`, pinned to the
  spec revision they follow.

- At-most-once actions (#141). With a checkpointer, the sequential executor
  records each attempt's `on_action_start`, guards and intent as LangGraph
  tasks, and a wait's prepare step, so a resume reuses them:
  - an approval resume runs guards and `on_action_start` once (was twice);
  - a wait's `execute` runs once per wait (was twice), and what it changed
    in the world state, including lists or dicts changed in place, is
    replayed with it;
  - `current_idempotency_key()` gives the running action a key that is the
    same on every replay of the attempt;
  - a run that resumes into an attempt with no recorded result (a crash, an
    `interrupt()` inside `execute`) re-runs it only if it is
    `ActionSpec(idempotent=True)` (or `ActionQos(idempotent=True)`);
    otherwise `ActionSpec(reconcile=...)` decides (`"done"`, `"not_done"`,
    `"unknown"`, which asks a human with a `{"type": "reconcile"}`
    interrupt), and by default the sensors say whether the declared effects
    already hold (a dynamic effect is computed from the state the action ran
    in, and applied once). With no sensor reporting them, the action runs
    again.
  - Cost: `tests/benchmarks/test_loop_bench.py::test_bench_loop_10_steps_checkpointed`,
    10 trivial actions with `InMemorySaver`, mean 11.2 ms → 20.1 ms (min
    8.8 → 13.4 ms); unchanged without a checkpointer (5.45 → 5.35 ms).
  - The parallel executor does not record its members' steps yet.

- Property-based domain fuzzing (#155): `langgoap.testing.fuzz_domain`
  runs a catalog against a simulated world while Hypothesis schedules
  raised errors, timeouts, partial effects and stale sensor readings, and
  checks every run ends truthfully (`check_truthful_run`): `goal_achieved`
  only when the world satisfies the goal (a `GoalSpec` or a plain mapping,
  judged as the observer judges it), blamed actions really failed,
  unreachable keys really are, no exception escapes. A violation raises
  `FuzzFailure` with the shrunk fault schedule and the run's events.
  Hypothesis is the optional `fuzz` extra.

- Compensation as planning (#143): `GoalPolicy(safe_goal=..., compensate_with=)`
  and `ActionSpec(compensates=...)` (also on `goap_action` and `GoapAction`).
  A run that would end `failed` or `no_plan` re-plans from the current world
  to the safe goal with the actions that compensate what already ran, and
  ends `compensated` (or `failed` with a `compensation_failed` reason). The
  other actions are left out of the search, so a `blacklist_fallback` on the
  safe goal cannot re-admit them, and the safe goal is planned afresh (a
  repair strategy never patches the abandoned plan).
  New `ReplanKind.COMPENSATION`, which does not count against `max_replans`;
  new `state["compensation"]`.

- **Behaviour change:** `create_goap_agent` raises `ValueError` for an
  `actions=` entry that names no tool (#151), so a typo cannot silently
  drop a tool's configuration.
- `goapify_tool` records its `result_key` in the action's metadata, so
  lint knows the tool supplies that key to other tools' arguments (not to
  goals or preconditions, which the planner checks against declared
  effects only).

- #126's reproduction now plans `vendor15` instead of reporting
  `NO_FEASIBLE_CANDIDATE`, and impossible hard caps report a proven
  `INFEASIBLE` rather than candidate exhaustion. On the pipeline with a
  hard limit the search is also faster than the enumeration it replaces
  (`tests/benchmarks/test_rcsp_bench.py`, mean: 200 vendors 3.57 ms ->
  0.89 ms, 12 two-option stages 1.73 ms -> 1.05 ms).

- The top-level package exports a core set of 47 names, down from 166 in
  0.4.0 (#159): actions, goals and policies, `GoapGraph`, its options
  (`GoapOptions`) and its state and result types (including `FailureKind`, the type of
  `ActionResult.failure_kind`), `plan` and the main strategies, scores, the
  on-ramps (`create_goap_agent` with `ActionOverrides`, `goapify_tool`,
  `GoapSubgraph`), the
  functional sensor / guard / stuck-handler helpers, `StoreExecutionHistory`,
  the main tracers and `explain_no_plan`. The other 118 names that 0.4.0
  exported (apart from the serde names and `CSPRefinementStrategy`, removed
  below) are no longer attributes of `langgoap`: `from langgoap import X`
  raises `ImportError`. Import them from their modules:
  - `langgoap.actions`: `EffectFunction`
  - `langgoap.callbacks`: `CostAccumulator`, `DEFAULT_COST_PER_1K_TOKENS`
  - `langgoap.conditions`: `aresolve_conditions`, `AsyncConditionResolver`, `ConditionResolver`, `ConditionStatus`, `FunctionalConditionResolver`, `PromptConditionResolver`, `resolve_conditions`
  - `langgoap.constraints`: `BuilderOutput`, `ChainOutput`, `ConstraintBuilder`, `ConstraintChain`
  - `langgoap.goals`: `Goal`
  - `langgoap.graph.nodes`: `async_execute_action`, `GoapExecutor`, `GoapObserver`, `GoapPlanner`, `ParallelGoapExecutor`
  - `langgoap.graph.state`: `GoapStateChannels`
  - `langgoap.guards`: `ActionGuard`, `AsyncActionGuard`, `has_blocking_failure`, `run_guards_async`, `run_guards_sync`
  - `langgoap.history`: `compute_goal_hash`, `ExecutionRecord`
  - `langgoap.integrations`: `create_goap_subagent`, `create_goap_tool`, `EffectValidator`, `format_goap_result`, `scaffold_deployment`
  - `langgoap.interpreter`: `GoalInterpreter`, `InterpretedConstraint`, `InterpretedGoal`, `InterpretedObjective`
  - `langgoap.planner`: `AgentModel`, `assert_expected_matches_declared`, `HeuristicRollout`, `MinimizeFinalStateExpression`, `MinimizeTrajectoryMax`, `MinimizeTrajectorySum`, `PlanQualityMetric`, `RandomRollout`, `repair_plan`, `RepairResult`, `RolloutPolicy`, `ScalarHeuristic`, `StochasticRollout`, `UniformRandomAgentModel`
  - `langgoap.planner.csp`: `CSPMetadata`, `CSPStatus`, `pareto_plans`, `ResourceUsage`, `ScheduleEntry`
  - `langgoap.planner.explain`: `explain_infeasibility`, `InfeasibilityExplanation`, `NoPlanExplanation`, `ResourceShortfall`
  - `langgoap.planner.mcts`: `MCTSExploration`, `MCTSReuseConfig`, `MCTSTracingConfig`
  - `langgoap.planner.pipeline`: `plan` (formerly `langgoap.pipeline_plan`)
  - `langgoap.planner.repair`: `RepairStrategy`
  - `langgoap.planner.router`: `extract_features`, `ProblemFeatures`, `RuleBasedClassifier`, `StrategyClassifier`
  - `langgoap.planner.strategy`: `LazyDecompositionStrategy`, `refine_with_csp`
  - `langgoap.planner.transitions`: `DeterministicTransitionModel`, `DivergencePolicy`, `TransitionModel`
  - `langgoap.planner.types`: `PlanMetadata`
  - `langgoap.planner.utility`: `is_nirvana`, `NIRVANA_NAME`, `NirvanaGoal`, `UtilityStrategy`
  - `langgoap.qos`: `DEFAULT_RETRY_POLICY`, `FIRE_ONCE`
  - `langgoap.reflexion`: `Reflection`, `ReflexionTracer`
  - `langgoap.score`: `Score`
  - `langgoap.sensors`: `AsyncSensor`, `run_sensors_async`, `run_sensors_sync`, `Sensor`
  - `langgoap.state`: `infer_start_state`
  - `langgoap.stuck`: `AsyncStuckHandler`, `MulticastStuckHandler`, `StuckHandler`, `StuckHandlerResult`, `StuckHandlingResultCode`
  - `langgoap.termination`: `AllOfPolicy`, `EarlyTermination`, `FirstOfPolicy`, `MaxActionsPolicy`, `MaxCostPolicy`, `MaxLLMCallsPolicy`, `MaxTokensPolicy`, `MaxWallClockPolicy`, `OnStuckPolicy`, `TerminationPolicy`
  - `langgoap.tracing`: `current_thread_id`, `MultiTracer`, `NullTracer`, `SafeTracerProxy`
  - `langgoap.types`: `CostFunction`, `ObjectiveDirection`, `ReplanKind`, `ReplanStrategy`
  - `langgoap.viz`: `render_ascii_gantt`, `render_ascii`, `render_dot`, `render_mermaid_gantt`, `render_mermaid`, `visualize`

  Names added since 0.4.0 that are not in the core are likewise importable
  only from their module: `langgoap.actions.ActionContractError`,
  `langgoap.calibration` (`ActionStats`, `CalibrationDiff`,
  `CalibrationSnapshot`, `CalibrationTracer`, `CostMetric`, `DURATION_MS`,
  `EmpiricalTransitionModel`, `build_snapshot`), `langgoap.callbacks`
  (`current_llm_role`, `llm_role`),
  `langgoap.drift` (`DriftFinding`, `DriftReport`, `DriftTracer`,
  `detect_drift`), `langgoap.graph.state.GoalUnavailableError`,
  `langgoap.graph.stream_events` (`GoapStreamEvent`, `STREAM_EVENTS`),
  `langgoap.idempotency.current_idempotency_key`, `langgoap.lint`
  (`LintFinding`, `LintSeverity`, `validate_domain`),
  `langgoap.planner.costs.NondeterministicCostError`,
  `langgoap.planner.heuristic_eval` (`HeuristicReport`,
  `evaluate_heuristic`), `langgoap.planner.heuristics.DomainHeuristic` and
  `langgoap.tracing` (`DecisionLogTracer`, `OpenTelemetryTracer`).

  The API reference and `llms.txt` / `llms-full.txt` now list the core
  first and every other name under its module.

### Fixed

- Passing a plain function as a sensor no longer raises a `DeprecationWarning` on Python 3.14: the async check uses `inspect.iscoroutinefunction` instead of the deprecated `asyncio.iscoroutinefunction`.

- Every published notebook now runs in CI (#136): a `Notebooks` job runs
  `make test-notebooks` (nbmake, one Python version), and notebooks that
  call a real model declare their keys in their metadata, which marks them
  `api` and runs them only when the keys are configured
  (`make test-notebooks-all` locally). Five notebooks that no longer ran
  are fixed: the basics quickstart and `deep_research_agent` read a
  compiled agent's JSON history and plan as typed objects (now through
  `GoapResult`, #135); `typed_form_hitl` and `scheduled_delivery_confirmer`
  still described an invalid form as a failed action, where it is now
  asked again with `validation_errors`; and `flexible_job_shop` expected
  `INFEASIBLE` where the pipeline reports `NO_FEASIBLE_CANDIDATE` since
  #126.
- `GoapResult` is the one way to read a result from any entry point (#135).
  Its new `history`, `plan` and `goal` properties return `ActionResult`,
  `Plan` and `GoalSpec` objects whether the result came from
  `GoapGraph.invoke` (typed) or from a compiled graph such as
  `create_goap_agent` (JSON-native), so
  `[r.action_name for r in GoapResult(result).history]` works on both. The
  compiled graph still returns JSON-native state, so it embeds, streams and
  checkpoints as before. The basics quickstart notebook, which read the
  agent's history as typed objects, is fixed and now runs in the test suite.

- A goal's callable `value` and `metrics` are no longer lost while a run
  still needs them (#131). The process-wide cache that holds them evicted
  the oldest goal after 1024 others, and a run in flight then planned on
  silently with `value=1.0` and no metrics. Now a goal a `GoapGraph` run
  uses is pinned until the run is done (an `invoke` call; a thread until it
  stops without an interrupt or is restarted with `fresh=True`), other
  entries are evicted least recently read first, and the graph rebinds its
  own `goal=` by declarative form, as it rebinds actions by name, so a
  thread resumed in another process gets the callables back. The
  action-key cache (`_ACTION_KEYS`) now holds the list it describes, so a
  new list at a reused `id()` cannot get stale keys.

  **Behaviour change.** When a node cannot find a goal's callables (a raw
  compiled graph resumed after its goal was evicted, or in another process
  without a matching `GoapGraph(goal=...)`), the run raises the new
  `GoalUnavailableError` instead of continuing with `value=1.0` and no
  metrics. Readers outside the graph (`GoapGraph.rehydrate`,
  `rehydrate_state`) still return the declarative goal with a warning.

- `explain_no_plan` no longer blames "circular precondition dependencies"
  for a goal that plans (#138). When its static checks find nothing wrong
  it runs A* over the full action set; a goal that plans is reported as
  reachable, with the plan in the new `NoPlanExplanation.reachable_plan`
  (`()` when the goal already holds), and `langgoap explain` prints it. It
  also accepts the plain `dict` start state that `plan()` accepts.
- Docs that said something untrue (#138): the concepts guide now states
  that a missing key is not `False` and that `1` does not meet `True`
  (type-strict equality, #157, under Changed); the README no longer claims
  every on-ramp accepts every `GoapGraph` option, and names the ones
  `create_goap_agent` and the sub-graph helpers do not forward (#148); the
  screencast README shows its dashes instead of `\u2014` escapes and lists
  all seven demos.

- `GoapGraph.initial_state(goal, ...)` and a raw `{"goal": {...}}` input to
  the compiled graph read a plain dict as goal conditions, as `invoke`,
  `start` and `GoapGraph(goal=...)` always did (#192). They used to read it
  as an already serialised goal, so `{"charged": True}` became an empty goal
  that the run reported as achieved at once, with no plan. A serialised
  goal (it has a `kind` key, or the `conditions` / `goals` keys of a
  pre-0.2 one) still passes through unchanged.

- A sensor that returns something other than a mapping is logged and
  skipped on both paths; it was recorded in the sensor results before the
  merge into the world state failed (#146).

- `build_dependency_graph` orders an action after any earlier action whose
  precondition it breaks, and writers of one key in plan order. It only
  ordered consumers after producers, so `schedule_plan` could overlap
  `walk_through` (needs `door_open=True`, from the start state) with a later
  `lock` (sets it `False`), and the parallel executor ran them in one wave.
  The rule is the reads/writes ordering unified-planning uses to turn a
  sequential plan into a partial-order one; a write of the value the reader
  needs stays unordered. Schedules and waves with such conflicts get
  longer; others are unchanged.

- `GoapGraph.notify(thread_id, event)` / `anotify` with a dict event (such
  as `{}`) now ends a wait on a thread this instance did not start (another
  process sharing the checkpointer, or after a restart). The event was sent
  as the resume value, and LangGraph reads a dict whose keys all look like
  interrupt ids (vacuously, an empty one) as a map of them, so nothing was
  resumed. Waits ignore the event, so it is no longer sent.

- `MCTSStrategy` now receives the graph's tracer and `record_expansions`, as
  the A* and pipeline strategies do (#178). It had no `_with_tracer` hook, so
  `GoapGraph(strategy=MCTSStrategy(), tracer=t, record_expansions=True)`
  reported no search events to `t` under either driver. The bound copy shares
  the tree kept for reuse; a strategy built with its own tracer keeps it.
- When several members of a parallel wave fail, every failure is recorded
  in `execution_history` and counted against that action's own
  `max_retries` (#177). Only the first failure in plan order was kept, so
  the others ran again, unrecorded, before they were blacklisted; a
  guard-blocked sibling was offered to its guard a second time. The first
  failure in plan order is still the one the wave reports, and it is the
  wave's last record.
- Guards fail closed (#125). A guard that raises, or returns something other
  than a `GuardResult`, now blocks the action instead of being recorded as a
  `WARN`; previously the guarded action ran. A guard that is only advisory
  opts in to failing open with `on_error=GuardSeverity.WARN` (a new
  `FunctionalGuard` argument, or an `on_error` attribute on any guard).
- An async-only guard or sensor (only `acheck` / `asense`) under the sync
  driver (`invoke`, `start`, `notify`, `resume`) raises `TypeError` before any
  guard or sensor runs. Previously it was skipped with a warning: a `BLOCK`
  guard let the action run under `invoke` while `ainvoke` refused it, and the
  planner worked from facts the sensor never refreshed (#125).

  **Behaviour change.** Graphs that relied on either skip now fail loudly:
  run them with `ainvoke` / `astart`, or give the guard a `check` (the sensor
  a `sense`) method.
- Replan accounting now distinguishes failure-driven replans from scheduled
  (`ReplanStrategy.EVERY_ACTION`) and favourable skip-ahead deviations via a
  new `ReplanKind` enum (`failure`, `blacklist`, `denied`,
  `unfavourable_deviation`, `plan_exhausted`, `favourable_deviation`,
  `scheduled`) (#127, #128). Only failure-driven kinds increment
  `failure_replan_count` and count against `GoalPolicy.max_replans`, while
  `replan_count` and `replan_counts_by_kind` record all replans; stalling
  actions under `EVERY_ACTION` are checked for deviations first so no-progress
  loops still stop at `max_replans`. Favourable deviations can be capped
  independently with `GoalPolicy(max_favourable_replans=...)` and are surfaced
  via `replan_kind` and tracer hooks (`on_replan(..., kind=...)` /
  `aon_replan(..., kind=...)`), while `replan_reason` keeps its existing values.
- `GoalPolicy(max_replans=0, blacklist_fallback=True)` with a permanently
  failing action now terminates cleanly with `status="no_plan"` if the
  retried fallback plan fails again, instead of looping until
  `GraphRecursionError` (#127).
- An async-only condition resolver under the sync driver raises `TypeError`
  before any resolver runs, instead of being skipped (#170). This covers a
  resolver with only `aresolve`, an `async def resolve`, a
  `FunctionalConditionResolver` around a coroutine function, and a `resolve`
  that returns a coroutine; previously
  the first was skipped with a warning and the others were logged as resolver
  errors, so `invoke` planned without the facts `ainvoke` resolved and could
  choose a different plan. A resolver with neither method raises `TypeError`
  under both drivers; `aresolve_conditions` used to skip it. A resolver that raises
  for any other reason still leaves its key unknown.

  **Behaviour change.** Run such graphs with `ainvoke` / `astart`, or give the
  resolver a sync `resolve` method.
- The two-phase A* → CSP pipeline no longer reports `CSPStatus.INFEASIBLE`
  when alternative enumeration stops at `max_alternatives` while unexplored
  branches remain (#126). Added `CSPStatus.NO_FEASIBLE_CANDIDATE` and
  `CSPMetadata.candidates_truncated` (JSON-serialized with backwards-compatible
  default `False`), fixed `plans_evaluated` to count all candidates checked
  across phases (`1 + len(alternatives)`), updated `no_plan_explanation` and
  Mermaid/ASCII rendering to report how many candidates were explored and
  advise raising `max_alternatives` instead of relaxing constraints, and
  documented what two-phase selection guarantees. `CSPStatus.INFEASIBLE` is
  preserved when the enumeration frontier is exhausted or `validate_plan`
  rejects a single plan.
- Attaching a tracer keeps the configured strategy (#132). The planner used
  to bind its tracer by building a fresh `AStarStrategy` /
  `TwoPhasePipelineStrategy`, so a subclass's overridden `plan` was never
  called once any tracer was attached (also when the subclass was the inner
  strategy of a lazy, anytime or repair wrapper). It now binds a shallow copy,
  leaving the caller's object untouched. `AnytimePlanningStrategy` with an
  `AStarStrategy` subclass as its inner strategy called A* directly and
  skipped the subclass's `plan` even without a tracer; it now runs a copy of
  the inner strategy under the anytime budget. `RepairStrategy` did the same
  on a replan with no reusable prefix; it now hands an `AStarStrategy`
  subclass the replan. Under `ainvoke`, a strategy with
  `aplan` now receives the tracer too, so search events reach it as they do
  under `invoke`.
- The parallel executor gives a wave one meaning under both drivers (#129).
  Every member now runs against the world state from the start of the wave
  and every member runs even when a sibling fails, as `ainvoke` already did.
  `invoke` used to run the wave in order, so each action saw its
  predecessors' writes, and stopped at the first failure. Actions whose
  declared effects touch the same key no longer share a wave. Two members
  that return different values for one key raise LangGraph's
  `InvalidUpdateError` instead of being merged last-write-wins. Readings of
  `always_observe` and per-action `observe` keys are exempt, and a reading
  never overwrites a sibling's write.

  **Behaviour change.** Under `invoke` with `executor="parallel"`, an action
  that read a sibling's write in the same wave now sees the value from before
  the wave. Declare the key in both actions' effects, or add a precondition,
  so they run in separate waves.
- Thread API (`GoapGraph.start` / `astart` / `waiting` / `awaiting`):
  - `start()` / `astart()` on a `thread_id` that already has checkpoints now
    raises `ValueError` instead of silently inheriting the prior run's plan,
    history, and `replan_count`. Pass `fresh=True` to reset plan, status,
    execution history, blacklists, failure counts, and `replan_count` for a
    clean run on the same thread (#133).
  - The internal `_known` paused-thread cache is now validated against the
    checkpointer's latest `checkpoint_id`, bounded as an LRU cache (default
    1024 threads), and evicted on terminal status, so sibling `GoapGraph`
    instances sharing a checkpointer never serve stale interrupts and
    long-lived servers do not leak entries (#133).

  **Behaviour change.** Code that previously called `start()` / `astart()`
  repeatedly on the same `thread_id` must pass `fresh=True` (or use `resume()`
  / `notify()` to continue an existing thread).
- `StoreExecutionHistory` now indexes the actions that actually failed
  (`ActionResult.success is False`) in its failure reverse-index instead of
  `ExecutionRecord.plan_actions` (which only holds successful actions) (#130).
  Added `ExecutionRecord.failed_actions` (with backwards-compatible fallback to
  `metadata["failed_attempts"]` when reading legacy records), deduplicated
  multiple retries of the same action per run, filtered stale pre-0.5 index
  entries on read in `query_failures` / `aquery_failures`, and indexed failed
  actions even when a run later recovers via replanning.

  **Behaviour change.** `query_failures` / `aquery_failures` now return runs in
  which the named action failed even when the overall run recovered via
  replanning (`outcome == "success"`), and no longer return failed runs where
  the named action succeeded.

### Removed

The library has no deprecation periods before adoption: each old spelling
below fails the normal Python way (`TypeError` for an unknown keyword,
`AttributeError` / `ImportError` for a missing name) instead of warning.

- **Breaking:** the moved top-level names (#159). `langgoap` exports only
  its core `__all__`; the module `__getattr__` that resolved the other 118
  former exports with a warning, and `langgoap._moved`, are gone. Import
  each from its module (listed under Changed), e.g.
  `from langgoap.termination import MaxCostPolicy`, and
  `from langgoap.planner.pipeline import plan` for the former
  `langgoap.pipeline_plan`.
- **Breaking:** the `effects=` effect-mode keyword of `GoapGraph`,
  `GoapOptions`, `GoapSubgraph`, `add_goap_subgraph`, `create_goap_agent`
  and the DeepAgents bridges (#148). Use `effect_mode=` (same values).
- **Breaking:** `create_goap_agent`'s per-tool maps (`preconditions=`,
  `effects=`, `resources=`, `costs=`, `result_keys=`, `max_retries=`,
  `durations=`, `effect_validators=`, `qos=`, `require_human_approval=`,
  `human_input_key=`, `can_rerun=`, `read_only=`, `utility=`, `metadata=`)
  (#148). Use `actions={tool_name: ActionOverrides(...)}`, whose fields
  are the singular names (`cost`, `result_key`, `duration`,
  `effect_validator`, ...).
- **Breaking:** `validate_domain(..., tool_maps=)`, which checked those
  maps, is now `validate_domain(..., overrides=)`: the `actions=` mapping
  given to `create_goap_agent`; an entry naming no tool is still an
  `unknown-tool-key` error.
- **Breaking:** the DeepAgents bridges' `graph_kwargs=`
  (`create_goap_tool`, `create_goap_subagent`) (#148). Pass
  `options=GoapOptions(...)` or the options as keywords.
- **Breaking:** `langgoap.planner.strategy.CSPRefinementStrategy`
  (deprecated since #63, promised for removal in 0.3.0). Call
  `refine_with_csp(plan, goal)`.
- **Breaking:** `ActionSpec.is_async_execute()` (deprecated since 0.2.0).
  Nothing in the runtime used it; check `spec.aexecute is not None` or
  `inspect.iscoroutinefunction(spec.execute)` if you need the answer.
- The private back-compat aliases `pipeline._needs_csp`,
  `pipeline._enumerate_alternatives`, `csp._compute_resource_totals` and
  `csp._build_dependency_graph`. Use `needs_csp`, `enumerate_alternatives`,
  `compute_resource_totals` and `build_dependency_graph`.
- **Breaking:** `MulticastStuckHandler.has_async_handlers`, which only told
  the planner when to start its thread bridge (#146). The async path now
  always calls `ahandle_stuck`.
- **Breaking:** the `langgoap.serde` module and its exports
  `install_langgoap_serde`, `LangGOAPSerializer` and
  `LANGGOAP_ALLOWED_MSGPACK_TYPES` (#138). They have done nothing since
  0.2.0, when `GoapState` became JSON-native, and were due for removal in
  0.3.0. Delete any `install_langgoap_serde(...)` call and pass the
  checkpointer to `GoapGraph.compile` as before.

## [0.4.0] — 2026-11-24

### Added

- `ActionSpec.cost_keys` (also on `goap_action` and `GoapAction`): the state
  keys a cost function reads, `()` when it reads nothing the search changes.
  Declared like `effect_keys`; carried by `to_dict`, dropped by `from_dict`
  together with the function (#118).

### Performance

- A notify that changes nothing no longer runs the graph (#116). The thread
  API keeps what each thread it runs is paused on and its last state; on
  `notify` of a wait it runs the wait's `on_resume` and the sensors on that
  state first and invokes the graph only when a watched key or the state
  moved, handing the already-sensed outcome in so nothing runs twice.
  `waiting()` and `waiting_action()` answer from that record for a thread the
  object has run and read the checkpoint otherwise. Same contract: each notify
  runs `on_resume` and the sensors once, an unchanged notify leaves the thread
  in the same wait, `on_stop` is called either way, `resume()` is untouched.
  Measured (`tests/benchmarks/test_thread_bench.py`, minimum of 20+ rounds, i7
  laptop): an unchanged notify 2.84 ms (in-memory saver) and 3.31 ms (SQLite)
  before, 0.005 ms after; fifty waiting threads woken by one world change 155
  and 182 ms before, 0.2 ms after; start, an idle notify and the notify that
  ends the wait 7.7 ms before, 4.6 ms after.
  One visible difference: the execute of a wait is no longer replayed by an
  unchanged notify, only by the run that ends the wait.
- A cost function that declares `cost_keys` is asked once per distinct value
  of those keys in a planning call, anytime iterations and plan building
  included; one whose keys no searched action writes is constant for the
  search and its value feeds the heuristic instead of forcing it to zero. A
  `GoapAction` subclass that does not override `cost()` now gets a static
  cost of 1.0 instead of a callable, so class-based actions keep the
  heuristic by default. An undeclared cost is called at every evaluation as
  before, with no lookup in between; the static path is unchanged (#118).
  Measured (`tests/benchmarks/test_dynamic_cost_bench.py`, eight steps and
  seven optional flags, both sources under one interpreter, interleaved,
  minimum of two runs of 20+ rounds): costs reading a constant context key,
  577 nodes and 2824 calls per plan at 16.4 ms before, 9 nodes and 15 calls
  at 0.63 ms after with `cost_keys=()`; costs reading a key the search
  changes, 2809 calls before and 22 after with `cost_keys=("g0",)`, at the
  same 569 nodes and 16.5 versus 17.6 ms for a trivial function (the lookup
  costs about what a trivial function does; declare keys for a cost worth
  remembering, or `()`); under the anytime schedule 11236 calls before and
  22 after. Static and undeclared costs within two percent: 0.54 versus
  0.55 ms and 16.6 versus 16.8 ms.

### Fixed

- The plan shortener could return a plan dearer than the path A* found when
  a later action's cost depended on an earlier action's effect (`discount`
  then `buy` at 2 came back as `buy` at 10). A shortened plan that costs
  more than the path is now replaced by the path. With `cost_keys` declared
  the relevance filter keeps the actions that write those keys and the
  backward pass keeps them as needs, so the enabler is searched and kept
  (#119).

## [0.3.3] — 2026-11-22

### Changed

- Release workflow (#111): every job that installs the fresh upload from
  Test PyPI first waits for the index to list the version's files, up to
  five minutes, and the validation install retries five times at growing
  intervals. The 0.3.2 run had asked within a second of the upload and
  failed on timing alone. No change to the package.
- Release drafter configuration in the v7 shape: list fields written as lists and
  the autolabeler as its own workflow step, ahead of the release-drafter 7 bump.

## [0.3.2] — 2026-11-22

### Changed

- Routine log lines are DEBUG (#109): "Planning for goal", "Plan found",
  "Replanning (replan #n)", the MultiGoal sub-goal rounds, the CSP pipeline's
  validation and selection lines, and the executors' "Executing action" /
  "running action" lines fire on every round or step and are now emitted at
  DEBUG. Lines that report an event (a stuck handler resolving a failure, the
  blacklist fallback, an infeasible primary plan, an early termination, a
  rejected approval or form) stay at INFO. The routine lines are emitted
  inside the planner's timed span, so a host that configures an expensive
  handler on the root logger at INFO (mcp's `MCPServer` installs a rich one)
  saw its rendering counted in `duration_ms`; now nothing routine reaches such
  a handler. Set the `langgoap` logger to DEBUG to see the lines again.

## [0.3.1] — 2026-11-22

### Added

- Tracer hooks receive `thread_id` (#104): every hook whose signature accepts
  a `thread_id` keyword gets the run's thread id (`None` outside a run), also
  through `MultiTracer`. Hooks that do not declare it are called as before, so
  a tracer shared by many threads needs no `current_thread_id()` calls. The
  signature lookup is remembered per hook function, so hooks that fire per
  search expansion stay cheap.
- `GoapGraph.waiting_action(thread_id)` (#105): the name of the wait action a
  thread is paused on, or `None` when it is not in a wait (finished, unknown,
  or paused on an approval or form).
- Observed effects (`GoapGraph(effects="observed")`, #96). After an action
  runs, its declared effects and any dict it returned are assumed, the sensors
  are asked, and what they report for the action's keys wins: the effect keys,
  the new `ActionSpec.observe` and the graph's `always_observe`. Actions no
  longer re-read and return their own facts, and a decision-only action needs
  no `execute`. Works with both executors on the sync and async paths. The
  default stays `effects="declared"`.
- `ActionSpec.wait(...)`: an action that pauses the graph (interrupt payload
  type `goap_action_wait`) until a sensed value of one of its keys changes,
  with `on_resume` and `payload` options. Each resume runs `on_resume` and the
  sensors once; a resume that changed nothing pauses the wait again in a fresh
  task (the state key `prepared_wait` remembers that its `execute` has run),
  so a notification costs the same however many came before it. The parallel
  executor runs a wait alone, like an approval gate. New fields
  `ActionSpec.is_wait`, `on_resume` and `wait_payload`;
  `@goap_action(is_wait=True, ...)` and a `GoapAction` subclass with
  `is_wait = True` declare a wait too.
- Thread API on `GoapGraph`: `goal=`, `checkpointer=`, `on_stop=` and
  `max_actions=` on the constructor, and `start`, `notify`, `resume`, `waiting`
  (plus `astart`, `anotify`, `aresume`, `awaiting`) per thread id. Runs are
  serialised through a mailbox, so a call made while a run is in progress is
  delivered after it, including calls from other OS threads; `notify` never
  answers a question and `resume` never ends a wait.
- `sensors=` accepts plain functions `(world_state) -> updates`
  (`langgoap.sensors.as_sensor`).
- `current_thread_id()` tells a tracer hook, action or sensor which thread it
  is running for.
- `GoapGraph(effects="merged")` (#97): the declared effects are applied and a
  returned dict is merged on top, so an action returns only what it adds or
  what differs. The default stays `"declared"`, where a returned dict must set
  every declared effect key.
- `ActionSpec.name` may be omitted when `execute` or `aexecute` is a named
  function or method; the action is named after it (#98). A lambda or a
  `functools.partial` still needs an explicit name.
- `GoapGraph.invoke` and `ainvoke` accept a plain mapping of conditions as the
  goal and fall back to the graph's `goal=` (#100).
- `GoapResult` (#101): `invoke`, `ainvoke`, `rehydrate` and the thread API
  return the state dict as a `dict` subclass with `status`, `succeeded`,
  `actions`, `world_state`, `interrupt` and `summary()`. Every existing lookup
  on the result keeps working.

### Fixed

- Synchronous actions, sensors, guards and condition resolvers that the async
  path runs in a worker thread now run in the caller's context, so LangGraph's
  run config (and `current_thread_id()`) reaches them.
- `on_replan` and `aon_replan` receive `duration_ms`, like `on_plan_complete`.
  It is passed by keyword and only to hooks that declare it, so tracers written
  against the earlier signature keep working.

### Documentation

- `GoapGraph.initial_state` and the concepts page say that the initial world
  state may be partial, because sensors run before the first plan too.
- Examples: the human-in-the-loop scripts for the email assistant and the
  weather alert use the thread API (#102), with unchanged output; `cost=1.0`
  is dropped from the five example files where every action has the default
  cost (#99).


## [0.3.0] — 2026-11-17

### Performance

- A* drops the actions that cannot contribute to the goal before searching
  (`relevant_actions`: a backward closure over the keys the goal reads and the
  precondition keys of actions that write relevant keys). Reachable but useless
  actions used to multiply the state space by every combination of the facts
  they set; a chain of 6 layers with 2 such actions per layer explored 377
  nodes and took 93 ms, now 7 nodes and 0.4 ms, and shapes that did not finish
  within 10 minutes (20 layers, 5 alternatives and 6 distractors each) plan in
  6 ms. Pruning is skipped whenever a relevant action has callable effects,
  which may read any key. Plans are unchanged where the search finished before.
- A* no longer copies the state for an action whose effects already hold, and
  `PlanningState.apply` builds the new state without re-probing every value for
  hashability (values are validated when actions and states are constructed).
- A plan rebuilt from the state channel materialises its expected states, and
  the history its `ActionResult` entries, only when they are read
  (`LazyStates`, `LazyHistory`); both compare, index, slice and concatenate like
  the tuple and list they replace. Every graph node rehydrates the state, so
  rebuilding the whole plan and history per node made a run quadratic in its
  length: in the benchmark suite a 60-step run went from 306 ms to 99 ms and a
  120-step run from 1121 ms to 198 ms on the same machine (the full before and
  after table is in the pull request).
- The planning-key set is remembered per action list instead of being recomputed
  by every node on every step.

### Changed

- `Plan.expected_states` is typed `Sequence[PlanningState]` and
  `GoapState["execution_history"]` `Sequence[ActionResult]`; both are tuples
  and lists when built in-process and lazy sequences when rehydrated from a
  checkpoint or the state channel.

### Fixed

- `interrupt()` inside an action's `execute` or `aexecute` now pauses the graph
  instead of being recorded as a failed action. Every executor handler
  (sequential and parallel, sync and async, with and without `ActionQos`
  retries) lets LangGraph's `GraphBubbleUp` exceptions propagate, so an action
  can wait for an external event and `Command(resume=...)` resumes it with the
  value it returns applied as usual; a wait that returns a different outcome
  than its declared effect makes the planner replan, as drift always does (#89).
- `AnytimePlanningStrategy` forwards the planner's tracer. Its fast path
  called A* directly and dropped the tracer that `rebind_inner_tracer` had
  bound into the inner strategy, so a tracer given to `GoapGraph` saw no
  search expansions from an anytime run while the lazy, repair and
  two-phase wrappers reported theirs (#63).

### Tests

- The gaps the v0.2.0 audit listed are closed: a run resumed by a **new**
  process on the same checkpointer and thread keeps its plan, history,
  replan count, failure counts and blacklist, sub-goal index and skipped
  sub-goals, wall-clock anchor, no-plan explanation and reflections, and a
  finished thread stays finished (`tests/integration/test_crash_resume.py`);
  `ainvoke` matches `invoke` for termination policies, the three
  `MultiGoal` modes and the strict sequential default, stuck recovery,
  failure counts, handled tool errors, the parallel wave merge and the
  blacklist fallback, plus the goal-object-with-checkpointer error, the
  compile-option `TypeError` wording and the report key cap
  (`tests/test_async_parity.py`); every codec round-trips every field,
  including `ActionResult.cost`, `MultiGoal.on_infeasible`, `PlanMetadata`
  and `CSPMetadata`, `ActionQos`, typed-form `ActionSpec`s and
  `NirvanaGoal` (`tests/test_codec_roundtrips.py`); the wrapper strategies
  forward the tracer and the pipeline, repair and utility planners see
  non-planning context keys (`tests/test_tracer_forwarding_and_context.py`).

### CI

- `make lint` checks and never rewrites: it runs `black --check`,
  `isort --check-only`, mypy and `ruff check --select F821,F401,F811`
  (undefined names, unused imports, redefinitions). It used to run the
  formatters in write mode, so an unsorted import block passed CI and
  surfaced only in the release job's format step; and no check caught an
  undefined name, which is how the `NameError` in #71's first CI run got
  through. `make format` still rewrites. The 150 findings ruff reported
  on the existing tree are fixed (unused imports, duplicate `Mapping`
  imports, test annotations naming types that were only imported inside
  the function).
- The release notes drop the Contributors block: release-drafter unions
  pull-request authors with commit authors, which listed the maintainer
  twice and dependabot twice.

## [0.2.0] — 2026-11-15

Resolves the 58 findings of the 2026-11-14 pre-release audit (#10–#67):
planner correctness, a JSON-native graph state that works with every
LangGraph checkpointer, stricter defaults, async parity, and a documentation
and catalog sweep. Several default behaviours change; each has an explicit
opt-in that restores the 0.1.x behaviour where that behaviour was ever
useful.

### Breaking changes

- **The graph state is JSON.** A compiled graph returns and checkpoints
  plain dicts: `result["plan"]` and `execution_history` entries are dicts
  (`GoapGraph.rehydrate` / `rehydrate_state` convert them back), and with a
  checkpointer the input is `GoapGraph.initial_state(goal, world_state)` or
  `goal.to_dict()`, never a `GoalSpec` object (#17, #18).
- **Defaults are strict.** A CSP-infeasible plan is not executed
  (`GoalPolicy(on_infeasible="execute")` restores it, #13); the blacklist
  fallback is off (`GoalPolicy(blacklist_fallback=True)`, #15); an
  `execute()` dict must set every declared effect key (#31); a sequential
  `MultiGoal` fails on an unreachable sub-goal
  (`MultiGoal(on_infeasible="skip")`, #35); objectives, soft constraints
  and soft goals change which plan runs (#12); `langgoap plan` only plans
  (`--run` executes, #40).
- **Termination and reporting.** A run that reaches the goal on the step
  that exhausts a cap reports `goal_achieved` (#47); a final `no_plan` is
  reported as `no_plan` (#64); `ExecutionRecord.plan_actions` and
  `actual_cost` describe executed steps (#51); `Plan` display is offline
  Markdown unless `LANGGOAP_DISPLAY_PNG=1` (#58).
- **Removed and deprecated API:** see the sections at the end of this entry.

### Added

- `GoapGraph(history_state="delta" | "planning")` (also on `GoapExecutor`,
  `ParallelGoapExecutor`, `create_goap_agent`, `GoapSubgraph` and
  `add_goap_subgraph`) compacts the world-state snapshots stored in every
  `ActionResult`: `"delta"` keeps only the keys an action changed, with
  their prior values, and `"planning"` keeps only planning-relevant keys,
  so checkpoints stop growing with every step when the world state carries
  large non-planning data. `"full"` stays the default. Each `ActionResult`
  now records `cost`, the action's cost on the full pre-state, and
  `ExecutionRecord.actual_cost` uses it, so cost accounting no longer
  depends on the snapshots (#74).
- **Low-code on-ramps reach the full API (#19).** `create_goap_agent`,
  `GoapSubgraph` and `add_goap_subgraph` accept every `GoapGraph` option
  (`strategy`, `tracer`, `history`, `sensors`, `guards`, `resolvers`,
  `record_expansions`, `transition_model`, `rng`, `stuck_handlers`,
  `max_stuck_iterations`, `termination_policies`) as explicit keyword
  arguments; `**kwargs` on `create_goap_agent` and
  `GoapSubgraph.compile` are compile options only (`checkpointer`,
  `store`, `interrupt_before`, `interrupt_after`) and any other name
  raises a `TypeError` that lists both sets. `goapify_tool` exposes the
  remaining `ActionSpec` fields (`qos`, `require_human_approval`,
  `human_input_key`, `can_rerun`, `read_only`, `utility`, `metadata`) and
  `create_goap_agent` takes per-tool maps for each. The compiled agent
  carries `goap_actions` next to `goap_goal` for `rehydrate_state`.
- `GoapGraph.initial_state`, `GoapGraph.rehydrate`,
  `langgoap.rehydrate_state`, `GoapStateChannels`, and `to_dict` /
  `from_dict` on every state type (see #17 below).

### Changed

- **The boolean approval gate asks again instead of guessing.** Any
  non-empty string, any non-zero number, a dict without `approved` or
  with a non-boolean `approved` all used to count as approval, so
  `Command(resume="no")` approved the action. Only `True` / `False` and
  `{"approved": <bool>, "reason": ...}` are decisions now; any other
  resume value re-raises the interrupt with `attempt`, `validation_errors`
  and `rejected_payload`, exactly like the typed-form gate. Both gate
  payloads carry `attempt` and `effects`.
- Planner hygiene (#63): `assert_expected_matches_declared` raises
  `ValueError` instead of relying on `assert`; `explain_no_plan` compares
  `(key, value)` pairs, so a goal wanting `x=False` is unreachable when
  actions only set `x=True` and start values such as `0` count as
  present; `pareto_plans` annotates `plans_evaluated` and solver time
  without objectives too; `PlanningState.get` / `in` use a cached dict
  view and the A* heuristic no longer allocates a dict per evaluation;
  `AStarStrategy` and `TwoPhasePipelineStrategy` accept `tracer` /
  `record_expansions` and inherit the planner's tracer when passed
  explicitly (the lazy, anytime and repair wrappers forward it);
  `refine_with_csp(plan, goal)` replaces `CSPRefinementStrategy`.
- Graph-runtime hygiene (#64): an `execute()` return that is neither a
  dict nor `None` is logged as a warning before the declared effects are
  applied; QoS back-off jitter uses its own RNG so a retry never perturbs
  seeded `TransitionModel.sample` sequences; `GoapObserver` built without
  action specs reads `max_retries` from the plan's specs; an any/best_value
  `MultiGoal` that cannot be planned emits a `no_plan_explanation` with one
  entry per sub-goal; a final `no_plan` is reported as `no_plan` rather
  than `max_replans_exceeded`; dead helpers (`_safe_tracer_call`,
  `_safe_tracer_acall`, `GoapPlanner._resolve_sequential_subgoal`) are
  removed.
- Public exports (#65): `PlanQualityMetric` and the `Minimize*` metrics,
  `RepairResult` / `repair_plan`, `AgentModel` / `UniformRandomAgentModel`,
  `ScalarHeuristic` and the rollout policies,
  `assert_expected_matches_declared`, `SafeTracerProxy`,
  `async_execute_action` and `EffectValidator` are importable from
  `langgoap`; `langgoap.planner` re-exports the planner-level ones.
  `StoreExecutionHistory.store` exposes the backing store, and
  `ReflexionTracer` uses it instead of a private attribute.
- The deployment scaffold (#65) lists `"."` first in `langgraph.json`
  dependencies so the factory module ships, installs
  `langgraph-cli[inmem]`, uses the `LANGSMITH_*` variables, names the
  generated agent in its README and no longer tells users to pass a
  checkpointer that LangGraph Platform ignores.
- **`GoapState` is JSON-native (#17).** LangGraph channels now hold plain
  dicts, lists and scalars, so every `BaseCheckpointSaver` (in-memory,
  Postgres, Redis, SQLite, your own) works with its **stock** serializer
  and `langgoap/` contains no backend-specific code (a test enforces this;
  the `checkpoint-postgres` / `checkpoint-redis` extras are plain
  pass-throughs). `GoapGraph.invoke` / `ainvoke` / `invoke_nl` still
  return typed objects (`GoalSpec`, `Plan`, `ActionResult`), so most
  callers see no difference. Callers that drive a **compiled** graph
  directly now receive the JSON form: `result["plan"]` is a dict and
  `execution_history` entries are dicts. Use `GoapGraph.rehydrate(result)`
  (or `langgoap.graph.state.rehydrate_state` / `plan_from_state`) to get
  objects back; `successful_action_names` accepts both forms. When a
  checkpointer is attached, build the input with
  `GoapGraph.initial_state(goal, world_state)` or pass `goal.to_dict()`:
  LangGraph persists the raw input before the state reducers run, so a
  `GoalSpec` object in the input now fails with LangGraph's
  `Type is not msgpack serializable` error. Every state type gained
  `to_dict` / `from_dict` (`GoalSpec`, `GoalPolicy`, `ConstraintSpec`,
  `SoftGoal`, `MultiGoal`, `NirvanaGoal`, `ActionSpec`, `ActionQos`,
  `Plan`, `PlanMetadata`, `CSPMetadata`, `ResourceUsage`, `ScheduleEntry`,
  `InfeasibilityExplanation`, `ResourceShortfall`, `ActionResult`, the
  `Score` classes via `score_from_dict`). Plan actions are stored by their
  declarative fields and rebound by name to the live action list, so
  callables are never read from a checkpoint. A goal's callable `value`
  and its `metrics` expressions are kept reachable for the lifetime of the
  process; a checkpoint restored in a different process falls back to
  `value=1.0` and drops the metrics with a warning. The LangGraph schema
  class is `GoapStateChannels`; `GoapState` is the typed view.
- **Declared effect keys are verified when `execute` returns a dict (#31).**
  A returned dict is authoritative for the world state; if it never sets
  one of the action's declared effect keys the step is now
  `action_failed` with an error naming the missing keys, so the observer
  blacklists and replans instead of recording a success and looping the
  planner into the same action until `max_replans`. Values are not
  compared (a declared `{"computed": 0}` stays a placeholder for a runtime
  number; drift from the plan is the observer's deviation check). Effects
  the runtime applies itself (declared effects when `execute` returns
  `None`, `TransitionModel.sample` outcomes) are not checked. An explicit
  `effect_validator` keeps its full verdict; opt out per action with
  `effect_validator=lambda pre, post: True`.
- **Sequential `MultiGoal` is strict (#35).** A sub-goal that cannot be
  planned ends the run with `no_plan` at that stage, as the docstring
  always promised, instead of being skipped and the run reported as
  `goal_achieved`. The former best-effort behaviour is the explicit
  `MultiGoal(on_infeasible="skip")`: skipped indices are recorded in
  `GoapState.skipped_subgoals` and the run finishes with
  `status="partial"`.
- **Blacklist fallback is opt-in (#15).** When every remaining path to the
  goal needs a blacklisted action, the planner used to clear the blacklist
  and re-plan through the failed action, bounded only by `max_replans`.
  It now ends the run with `status="no_plan"` and an explanation that
  names the blacklisted actions and suggests `ActionSpec.max_retries`, an
  `ActionQos` retry policy, an alternative action, or
  `GoalPolicy(blacklist_fallback=True)`. The opt-in fallback clears only
  the blacklist and keeps `action_failure_counts`. Transient failures of a
  sole-path action should declare `max_retries`.
- **Infeasible plans are not executed by default (#13).** When CP-SAT
  marks the only available plan `INFEASIBLE`, the run ends with
  `status="no_plan"` and a `no_plan_explanation` carrying
  `infeasible_plan` and per-resource `resource_shortfalls`.
  `GoalPolicy(on_infeasible="execute")` restores the previous advisory
  behaviour (the plan runs and `plan.metadata.csp.status` reports
  `INFEASIBLE`).
- **Preferences now influence plan selection (#12).** Objectives, soft
  constraints and soft goals trigger multi-plan selection even when the
  first A* plan is feasible, and total cost is a strict tie-breaker
  rather than being added to the preference objective. Previously a
  feasible first plan was returned unchanged and `Minimize` / `Maximize`
  objectives never changed which plan ran. Plan-quality `metrics` still
  only re-score the chosen plan (CP-SAT cannot express them). The
  job-shop, project-scheduling and content-builder tutorial tests were
  rewritten to the corrected semantics and their notebooks re-executed.
  Alternatives are enumerated breadth-first over excluded actions (one
  swap away from the A* plan, then two, ...) up to `max_alternatives`,
  whose default rises from 5 to 8. Excluding one action at a time could
  never reach a plan two swaps away: with uniform action costs the
  objective settled on the $1,506 cloud-balancing placement while a
  feasible $1,092 one existed, and the project-scheduling soft budget of
  $20 looked unattainable although a two-swap plan meets it exactly.
- `pipeline.needs_csp` is the public name of the former `_needs_csp`
  (kept as an alias) and includes soft goals; `pipeline.needs_selection`
  is new.

### Fixed

- **A typed form that fails validation is asked again, not blacklisted.**
  A resume payload rejected by the Pydantic model (or one of the wrong
  shape, such as `True`) was recorded as a `human_form_invalid` failure
  with the failure count pre-set past `max_retries`, so a typo in a form
  blacklisted the action and, with no alternative, ended the run in
  `no_plan`. It is an input error, not a decision: the executor now raises
  the interrupt again with `attempt`, `validation_errors` (`loc` / `msg` /
  `type` per error) and `rejected_payload` in the payload, and the
  corrected submission goes through. A form can now be declined
  explicitly: `False`, or `{"approved": False, "reason": ...}` when the
  model has no `approved` field, is recorded and blacklisted exactly like
  a denied boolean gate (`human_approval_denied`), which the form gate
  previously had no way to express.
- `GoalSpec(conditions={...})`, `SoftGoal(conditions={...})` and
  `objectives={...}` type-check: the fields are annotated as `Mapping`
  (what a caller writes) and still converted to an immutable
  `MappingProxyType` at construction. They were annotated as
  `MappingProxyType`, so every dict literal in user code was a mypy error.
- **Every bookkeeping key is present in every result.** LangGraph returns
  only the channels a run wrote to, so `result["blacklisted_actions"]`
  and `result["action_failure_counts"]` raised `KeyError` precisely when
  nothing had gone wrong (and `replan_reason`, `skipped_subgoals`,
  `reflection_context`, `current_subgoal_index`, `no_plan_explanation`
  likewise). The defaults now live in one table,
  `langgoap.graph.state.STATE_DEFAULTS`: `GoapGraph.initial_state` seeds
  them, the planner fills any that an input built by hand
  (`{"goal": ..., "world_state": ...}`) left out, and `rehydrate_state`
  fills them on the way out, so typed access is total in sync and async
  runs and after a resume in a new process.
- **An operator's denial is explained as a denial.** When every remaining
  path to the goal needs an action a human declined, the no-plan
  explanation advised raising `max_retries` or attaching an `ActionQos`
  "for transient failures". It now lists the action under
  `denied_actions` with the operator's reason and points at the things
  that apply: an alternative action, a stuck handler that relaxes the
  goal, or running again once the decision changes.
- The `no_plan` explanation distinguishes actions blacklisted after
  failures from `can_rerun=False` actions that already ran: the latter are
  listed under `spent_actions` with advice to add an alternative or allow a
  rerun, instead of the retry and QoS advice that fits transient failures
  (a `NirvanaGoal` run ends this way by design). The log line no longer
  attributes every planning failure to A*.
- A typed-form answer survives the action it approved failing. The
  pre-execution snapshot an executor keeps is taken after the
  human-in-the-loop gate, so a failure's `world_state` (and the parallel
  executor's wave abort) carries the answer, and `_check_form_approval`
  reuses an answer under `human_input_key` that still validates against
  the form model instead of interrupting again on the retry; a missing or
  stale answer still prompts. A valid answer placed in the initial world
  state is used without a prompt (#75).
- **Anytime planning works (#23).** `plan(..., time_budget_ms=...)` runs
  weighted A* with a tightening weight schedule (`ANYTIME_WEIGHTS`, ending
  in plain optimal A*), so a complete, bounded-suboptimal plan exists early
  and is improved while the budget lasts; on expiry the best complete plan
  found so far is returned. Previously the deadline could only ever yield
  `None`. `AnytimePlanningStrategy` uses that native path for A* and, for a
  black-box inner strategy, returns `None` with a `RuntimeWarning` as soon
  as the budget expires instead of blocking until the inner strategy
  finishes. After a blacklist fallback `PlanMetadata.nodes_explored` now
  counts both searches.
- **Strategy routing no longer sends every large catalog to MCTS (#24).**
  `ProblemFeatures.horizon_estimate` is the depth of the relaxed planning
  graph (`relaxed_plan_depth`) instead of `unsatisfied × action_count`, so
  a five-step chain over a thirty-five-action catalog routes to A*; deep
  chains over large catalogs still route to MCTS.
- **Infeasibility explanations list every violated constraint (#25).**
  `conflicting_constraints`, `resource_shortfalls`, the suggestion text and
  the Mermaid note cover all violated hard bounds; the greedy
  minimal-unsatisfiable-subset pass that kept only one is gone (fixed
  resource totals make each violated bound independently unsatisfiable).
- **CP-SAT plan selection is numerically exact (#26).** Hard feasibility of
  each candidate is decided with the same float check as `validate_plan`
  before the integer model is built, so a plan over a bound by less than
  one scaling tick can no longer be selected as `OPTIMAL`; resource
  variables have signed domains so negative totals (net balances) are
  representable; integer bounds are loose so a feasible plan at a
  fractional bound is never rejected; `plans_evaluated` counts every
  candidate.
- **MCTS plans carry expected states, not sampled ones (#27).** Under a
  stochastic `TransitionModel` the plan's `expected_states` are now the
  deterministic `model.expected` replay along the chosen actions, so the
  observer no longer replans on the planner's own sampling noise.
- **MCTS tree reuse respects the blacklist and is per-thread (#28).** A
  carried-over tree is pruned of every branch through a newly
  blacklisted action and its frontier is recomputed against the current
  action set, and the carryover / last-root handles live in thread-local
  storage so one `MCTSStrategy` shared by concurrent graphs keeps one tree
  per thread.
- **Callables see the live world state (#30).** `PlanningState` keeps the
  non-planning entries of the world state as a `context` that takes no
  part in equality or hashing, and every planner (A*, pipeline, repair,
  utility, MCTS, truncation) hands `state.as_context()` to cost
  functions, dynamic effects and `TransitionModel.expected` / `sample`.
  A `cost=lambda ws: ... ws.get("vip")` now sees `vip` even though it is
  not a precondition, effect or goal key. `expected_states` stay
  planning-only.
- **Condition resolvers persist and stay in their lane (#32).** Resolved
  values are written into the executed `world_state` (previously only
  sensor results were), so the deviation check no longer fires after
  every step, and resolvers are consulted only for precondition keys no
  action can produce, never for effect keys or the goal itself.
- **Policy failures merge into `action_failure_counts` (#33).** Guard
  blocks, human denials and invalid typed forms add the failing action at
  `max_retries + 1` to the existing counts instead of replacing the dict,
  so other actions keep their spent retry budgets.
- **Unhashable planning values fail at construction (#34).** `GoalSpec`,
  `SoftGoal` and `ActionSpec` (preconditions and static effects) raise a
  `ValueError` naming the offending key when a value is a list, dict or
  other unhashable, instead of a `TypeError` deep inside A*.
- **Partial tracers never break execution (#36).** `SafeTracerProxy`
  resolves a hook the wrapped tracer lacks to a no-op (async by prefix),
  so a tracer written against an older protocol no longer raises
  `AttributeError` mid-run and turns an `ActionQos` retry into a failure.
  `ReflexionTracer` implements the whole protocol (`on_action_retry`,
  `on_strategy_chosen`, the `on_search_*` family and their async twins).
- **Tool failures are action failures (#37).** `goapify_tool` invokes
  tools created with `handle_tool_error` / `handle_validation_error`
  through a copy with those options off, so a `ToolException` fails the
  action and the observer blacklists and replans instead of applying the
  declared effects and storing the error text as a result.
- **`goapify_tool` input filtering (#38)** handles a JSON-schema
  (`dict`) `args_schema` via `tool.args` and forwards Pydantic aliased
  fields under their alias, accepting either the field name or the alias
  from `world_state`.
- **Lazy decomposition keeps scores honest (#45).** A truncated plan no
  longer advertises the full plan's CSP resource usage, schedule and
  status: the prefix is re-validated and carries a `HardSoftScore` and
  `CSPMetadata` for its own actions (search statistics stay from the
  inner run), so MultiGoal `any` selection compares like with like.
- **The router's choice reaches the tracer (#46).** After planning with a
  `StrategyRouter`, the planner fires `on_strategy_chosen` /
  `aon_strategy_chosen` with the dispatched strategy's name.
- **Goal satisfaction wins over a cap hit on the same step (#47).** The
  observer checks the goal before termination policies, so a three-step
  plan under `MaxActionsPolicy(3)` reports `goal_achieved`; a cap hit
  while the goal is still open terminates as before.
- **Duplicate action names are rejected (#48).** `GoapGraph`,
  `GoapPlanner`, `GoapExecutor` and `ParallelGoapExecutor` raise a
  `ValueError` listing the duplicates.
- **`GoapGraph(executor="parallel")` (#49)** wires `ParallelGoapExecutor`
  without a hand-built graph; the on-ramps accept the same option.
- **Wall-clock anchor is an epoch timestamp (#50).** The planner stores
  `time.time()` in `wall_clock_started_at` and `MaxWallClockPolicy`
  compares against the same clock, so a budget survives a checkpoint
  resume in another process.
- **`ExecutionRecord` reports what executed (#51).** `plan_actions` lists
  the successful steps in order across replans, `actual_cost` sums their
  costs, `expected_cost` stays the final plan's cost, and `metadata`
  carries `failed_attempts` and `final_plan`.
- **Class-based and decorator actions express every field (#52).**
  `GoapAction` gained `resources`, `duration`, `metadata` and
  `effect_keys` (with callable `effects`), all forwarded by `to_spec`;
  `@goap_action` accepts a callable `effects` plus `effect_keys`.
- **The async path is async all the way down (#53).** `GoapPlanner.acall`
  uses a strategy's `aplan` when it has one and awaits coroutine stuck
  handlers (new `AsyncStuckHandler` protocol; `MulticastStuckHandler`
  dispatches both kinds); an async-only handler under `invoke` is skipped
  with a warning instead of crashing.
- **Renderers evaluate costs against each step's pre-state (#54)** and
  draw no badge when a state-dependent cost cannot be evaluated instead of
  raising; Gantt task ids are positional, so repeated names and names with
  spaces stay valid and unique.
- **Unknown models are not silently free (#55).** `CostAccumulator` warns
  once per model name it has no price for (tokens are still counted) and
  `require_known_pricing=True` raises instead. The bundled price table is
  documented as a convenience snapshot; no new prices were added because
  current list prices could not be verified from a primary source here.
- **Tool descriptions reach the goal interpreter (#56).** `goapify_tool`
  records `description` and `args` in the action's metadata (your metadata
  keys win) and `build_action_catalog` shows both.
- **Compact GOAP reports for agents (#57).** `format_goap_result` renders
  every history entry as one line (with the error for failed steps) and
  clips world-state values and key counts, so a tool result no longer
  carries whole state snapshots.
- **Notebook display is offline by default (#58).** `Plan` displays as
  Markdown with the fenced Mermaid source; set `LANGGOAP_DISPLAY_PNG=1`
  to also render an inline PNG through the mermaid.ink service.
- **Goal interpreter prompt hygiene (#59).** `AzureChatOpenAI` and other
  `BaseChatOpenAI` subclasses get the `function_calling` structured-output
  path; the prompt shows only planning-relevant world-state keys, clipped
  to `max_world_state_chars`, or none with `include_world_state=False`.
- **`add_goap_subgraph` runs async and inherits the parent's config (#20).**
  The node is a `RunnableLambda` with sync and async variants, so
  async-only actions work under `parent.ainvoke`, and it passes the
  parent's `RunnableConfig` to the child, so a parent checkpointer,
  callbacks and a human-approval `interrupt()` inside the child resume
  through the parent. The child input is built with
  `GoapGraph.initial_state`, so a parent checkpointer can persist it.
- **Soft goals are planned on and scored (#22).** `needs_csp` includes
  `soft_goals`, achieved soft goals add their weight to the soft score,
  and a soft goal triggers plan selection, so a plan that achieves one
  is preferred at equal cost.
- **`NirvanaGoal` survives a checkpoint (#29).** Its JSON form carries
  `kind="nirvana"`, `is_nirvana` is true after rehydration, and `repr`
  names the type.
- **Restored plans are usable (#39).** Rehydration rebinds plan actions
  to the live action list, so a restored plan renders, repairs and
  executes with its callable costs intact; a plan rebuilt without live
  actions falls back to `cost=1.0` instead of `None`.
- **A* heuristic is admissible and consistent (#11).** The heuristic was
  the number of unsatisfied goal conditions, which overestimates when one
  action satisfies several conditions or when the cheapest action costs
  less than 1, so A* could return a non-optimal plan. It is now
  `ceil(unsatisfied / max goal conditions any action establishes) * min
  static action cost` (zero when any action cost is dynamic).
- **`StrategyRouter.plan` accepts `prior_plan` and `current_step` (#10)**
  and forwards them to the selected strategy, so a `RepairStrategy` behind
  a router receives the plan to repair instead of planning from scratch.
- **`RepairStrategy` (#14)** no longer keeps blacklisted actions or spent
  `can_rerun=False` actions in the reused prefix, and when the repair
  cannot reach the goal it delegates to the inner strategy instead of
  returning the unrepaired plan.
- **Parallel executor (#16).** A failure inside a wave now aborts the
  wave after merging the successful siblings' deltas (previously the
  failure record could be lost or later siblings kept running), the
  world-state merge applies per-action deltas instead of
  last-writer-wins, and an action with `require_human_approval` runs in a
  wave of its own so the interrupt cannot be raised mid-wave.
- **No class references in checkpoints (#18).** The checkpoint format
  used to store a typed-form `require_human_approval` class by module and
  qualified name and import it on load. With the JSON-native state the
  class is recorded as `True` and rebound from the live action list, so
  nothing is imported by name when a checkpoint is restored.

### CLI

- **`langgoap plan` only plans (#40).** It no longer runs the actions'
  `execute` callables; pass `--run` to execute through the GOAP graph as
  before. `-s auto` (the new default) routes to the CSP pipeline when the
  goal carries constraints, objectives or soft goals and to A* otherwise;
  `-s astar` now really runs A*. The JSON output names the strategy that
  ran. `plan -f gantt` on a plan without a schedule reports a clean error,
  and `langgoap actions` renders a callable cost as `dyn`.

### Packaging and CI

- Direct imports are declared: `langchain-core`, `pydantic` and
  `typing-extensions` join `dependencies` (#44). The wheel ships
  `py.typed`; the sdist contains the package, README, LICENSE and
  CHANGELOG only; the version is read from `langgoap/_version.py`
  (`dynamic = ["version"]`); CONTRIBUTING no longer lists a `cli` extra.
- Release and TestPyPI workflows run the suite against the published
  wheel in a throwaway virtualenv with the checkout's package moved aside,
  the minimum-versions job uses `uv sync --resolution lowest-direct`, and
  the `deepagents` extra is installed on the main test matrix (#42).
- CI hygiene (#61): the Claude workflow is pinned to a commit and answers
  only repository owners and members, and no longer requests an OIDC
  token; `actions/checkout` and `astral-sh/setup-uv` versions are
  aligned; Dependabot watches GitHub Actions and uv dependencies; the
  reusable release workflow runs with `contents: read` plus
  `id-token: write` instead of `write-all`; the PR quality report updates
  one sticky comment; the scheduled full matrix runs weekly; the coverage
  badge uses the same 80% floor as the quality gate.
- The README's MFCQI badge shows a measured number. The badge workflow
  (now `Update Badges`) runs `mfcqi badge langgoap` on every push to
  `main`, before the test suite so a red test never leaves a stale
  value, and publishes the result to the gist that serves the coverage
  badge. The hand-maintained `.github/badges/mfcqi.json`, which had read
  0.90 since April 2026 while CI measured 0.81, is removed.
- `@pytest.mark.api` tests skip when `OPENAI_API_KEY` is unset instead of
  erroring, the `MemorySaver` checkpoint tests live in their own module
  so a missing Docker daemon no longer hides them, the Docker probe times
  out after two seconds, and the public-API test compares the version to
  the installed distribution metadata (#43).

### Documentation

- **LangGraph tutorial refactors.** `examples/screencast/llm_compiler/`
  rewrites the LLMCompiler tutorial as GOAP: `$N` dependency references,
  the hand-written scheduler and the `Replan`-emitting joiner become
  preconditions, `executor="parallel"` and the observer's
  blacklist-and-replan loop. `examples/screencast/email_assistant/`
  rewrites `executive-ai-assistant`: three message-shape routers with
  `ValueError` fall-throughs and four Agent Inbox handlers become triage
  facts as preconditions, `require_human_approval=True` and a Pydantic
  form; a denied send or an invalid form is blacklisted and re-planned
  around, and a new process resumes a paused thread from the
  checkpointer. `examples/screencast/weather_alert/` rewrites the
  GenAI_Agents weather-disaster notebook: a router with an unreachable
  branch, an `input()` approval node and a swallowed SMTP failure become a
  sensor's facts as preconditions, `require_human_approval=True` on
  `approve_alert`, an `ActionQos` retry with an SMS fallback, and a
  `FunctionalStuckHandler` that relaxes the goal to "log the decision"
  when the operator denies the alert. Each refactor ships a condensed hermetic `before.py`,
  `after.py`, `after_disrupted.py`, a generated and executed notebook
  rendered in the docs, and an integration test that pins the paths, the
  gates, the disruptions and the async path.
- The API reference is generated from `langgoap.__all__` by
  `docs/generate_api_index.py`, grouped by the comment headers in
  `langgoap/__init__.py`, and a test fails when the page is stale; it
  documented 63 of the public names before (#66).
- The concepts page gains sections for pluggable strategies and MCTS,
  multi-goal decomposition, retries and QoS, human-in-the-loop and typed
  forms, stuck handlers, early termination, sensors / guards / resolvers,
  checkpointing, plan explanations, visualization, the CLI and
  deployment, and Deep Agents / tool interop; `myst.xref_missing` is no
  longer suppressed (#66).
- Catalog and stale-text sweep (#67): every basics notebook is rendered
  in the docs and listed in `examples/README.md`; the notebook counts on
  the docs landing page match the catalog; the incident screencast
  notebook is linked; the research-agent screencast uses the standard
  `python3` kernel; the CHANGELOG dates 0.1.1 and 0.1.2; the removed
  `LANGGOAP_RUN_LIVE_DEMO` gate, the deleted `SECURITY.md` link and the
  `cd langgoap` clone step are corrected; docstrings cite upstream
  repositories instead of the maintainer's private `research/` tree; the
  copyright year is 2026; the Jupyter image no longer installs the unused
  `langchain` package; the unused `bench` pytest marker is gone.
- **Versioned docs document their own release (#60).** The docs workflow
  builds each tag from its own git worktree and virtualenv instead of
  main's checkout, the version switcher's `populate` receives the URL it
  used to fetch `versions.json` (it threw a `ReferenceError` and left the
  menu empty), and the Sphinx toolchain is a uv dependency group
  (`uv sync --group docs`; `docs/requirements.txt` is gone).
- **README claims match the code (#62).** Pareto filtering is described
  as the standalone `pareto_plans` helper, `StoreExecutionHistory` is
  described as using the `BaseStore` `get`/`put` interface and tested with
  `InMemoryStore`, and the flagship screencast is described as three
  agent shapes plus a disruption run.

### Dependencies

- `uv.lock` refreshed to the current releases (#21): langgraph 1.2.22,
  langgraph-checkpoint 4.3.2, langgraph-checkpoint-postgres 3.2.1,
  langgraph-checkpoint-redis 0.6.0, langchain-core 1.8.0, langsmith
  0.14.17. Declared ranges are unchanged. A nightly CI job
  (`test-latest-dependencies`) now runs the suite against the newest
  resolvable versions.

### Deprecated

- `CSPRefinementStrategy` (call `refine_with_csp`) and
  `ActionSpec.is_async_execute()` (the executors pick the async path
  themselves) warn and will be removed in 0.3.0 (#63, #64).
- `langgoap.install_langgoap_serde` and `langgoap.LangGOAPSerializer` are
  no-op shims that emit `DeprecationWarning`;
  `langgoap.LANGGOAP_ALLOWED_MSGPACK_TYPES` is an empty tuple kept for
  import compatibility (a module constant cannot warn on access). All three
  will be removed in 0.3.0.

### Removed

- `LangGOAPRedisSerializer`: the custom Redis serializer imported the Redis
  backend into the core package; the JSON-native state (#17) makes every
  stock checkpointer serializer sufficient.

## [0.1.2] — 2026-05-15

### Fixed

- README images render on PyPI: the six relative image references were
  replaced with absolute `raw.githubusercontent.com` URLs.

### CI

- The TestPyPI reinstall step passes `--index-strategy unsafe-best-match`
  so the freshly uploaded wheel resolves against PyPI's dependencies.

## [0.1.1] — 2026-05-15

### Fixed

- `click` is a core runtime dependency (#6). `0.1.0` was uploaded to
  TestPyPI with it under a `[cli]` extra while the `langgoap` console
  script was always registered, and has been yanked.
- Docker-backed checkpointer tests skip when no daemon is reachable; the
  min-versions release check skips `ortools`.

### Changed

- Public API classes are spelled `LangGOAP*` (`LangGOAPSerializer`, ...)
  instead of `LangGoap*`.

### CI

- Test matrix across Ubuntu, macOS and Windows with a PR quality gate;
  release pipeline split into build, TestPyPI and PyPI stages;
  `actions/checkout`, `astral-sh/setup-uv` and `actions/setup-python`
  bumped to Node 24 releases.

Initial release. LangGOAP is a Goal-Oriented Action Planning framework
for LangGraph with constraint optimization, natural-language goal
interpretation, and a LangChain-first execution model in which the plan
*is* a compiled `StateGraph`.

`0.1.0` was uploaded to TestPyPI with a broken console script (`click`
sat under the `[cli]` extra while the `langgoap` entry point was
always registered) and has been yanked.  `0.1.1` is the first
installable release; no public API or behavior differs from the
`0.1.0` source tree.
