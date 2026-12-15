# Examples

Every example below is a runnable Jupyter notebook committed to the
repository under `examples/`.

## Flagship screencast

- `screencast/research_agent/screencast.ipynb` — four-way head-to-head (`create_react_agent` baseline vs. hand-wired `StateGraph` vs. LangGOAP vs. LangGOAP-under-disruption) with real OpenAI + Tavily costs and Tavily-key revocation as the climax.

## LangGraph tutorial refactors

Official LangGraph tutorials rewritten as GOAP. Each notebook runs the
condensed hand-wired original, the GOAP version and the GOAP version under
disruption, hermetically, backed by an integration test.

- `screencast/llm_compiler/llm_compiler_screencast.ipynb` — LLMCompiler: `$N` dependency references, a hand-written scheduler and a joiner that emits `Replan` become preconditions, `executor="parallel"` and the observer's blacklist-and-replan loop.
- `screencast/email_assistant/email_assistant_screencast.ipynb` — executive-ai-assistant: three message-shape routers with `ValueError` fall-throughs and four Agent Inbox handlers become triage facts as preconditions, `require_human_approval=True` and a Pydantic form; a denied send is re-planned around, and a new process resumes a paused thread.
- `screencast/weather_alert/weather_alert_screencast.ipynb` — GenAI_Agents weather disaster management: a router with an unreachable branch, an `input()` approval node and a swallowed SMTP failure become a sensor's facts as preconditions, `require_human_approval=True` on `approve_alert`, an `ActionQos` retry with an SMS fallback, and a stuck handler that relaxes the goal when the operator says no.

## Basics

Short primers — each notebook exercises a single mechanic.

- `plan_visualization.ipynb` — Mermaid, DOT, ASCII, and Gantt renderers over an A* → CSP plan.
- `nl_goal_interpreter.ipynb` — Plain-English request → `GoalSpec` via any `BaseChatModel`.
- `create_goap_agent_quickstart.ipynb` — The Layer A one-liner: LangChain tools + goal → compiled `StateGraph`.
- `termination_policies.ipynb` — `MaxCostPolicy`, `MaxActionsPolicy`, and `FirstOfPolicy` composition.
- `stuck_handlers.ipynb` — `FunctionalStuckHandler` and `MulticastStuckHandler` recovering planning failures.
- `typed_form_hitl.ipynb` — Typed-form `interrupt()` with Pydantic validation on resume.
- `action_qos.ipynb` — In-executor retry with `ActionQos` and exponential backoff.
- `cli.ipynb` — The `langgoap` CLI: `plan`, `actions`, `explain`, `visualize`, `deploy-init`.
- `goap_subgraph.ipynb` — Embedding a `GoapGraph` as a node of a larger `StateGraph` with `add_goap_subgraph`.
- `tracing.ipynb` — Observability hooks with `LoggingTracer`, `LangSmithTracer`, and `MultiTracer`.
- `stochastic_gridworld.ipynb` — `TransitionModel` separating declared effects from sampled dynamics on FrozenLake-4x4.
- `mcts_vs_astar_stochastic.ipynb` — When to use `MCTSStrategy` instead of A* on stochastic domains.
- `what_if_simulation.ipynb` — What-if analysis with `langgoap.simulation`: a carrier's peak-season surcharge, an outage and a break-even price, run through the real `GoapGraph`.
- `distill_from_recorded_runs.ipynb` — Distilling an agent's action model from its recorded runs (LangSmith run trees, OpenTelemetry spans) with `traces_from_runs`, `traces_from_langsmith` and `traces_from_otel`, no re-run needed.
- `distill_tool_actions.ipynb` — Distilling a ReAct agent at the level of its tool calls: `tool_steps` and `distill_tool_actions` recover tool steps, parallel supersteps, outcome classes and data dependencies from a `create_react_agent` over τ²-bench retail tools, with recorded model calls replayed offline, then the same on real Claude and Gemini traces read from OpenTelemetry GenAI spans with `traces_from_genai`.
- `learn_agent_from_conversations.ipynb` — Learning a GOAP agent from a ReAct agent's recorded conversations with `learn_tool_catalog`: what each tool needs and changes, values copied from its arguments, lookups as sensors, then goals no conversation had, reached by calling the same tools with no model in the loop.

## Tutorials

Complete end-to-end walkthroughs across three tiers of complexity.

**Tier 1 — Primers**

1. `directory_handler.ipynb` — GOAP basics on a file-system world state.
2. `robot_navigation.ipynb` — A* primer on a linear graph.
3. `hungry_agent.ipynb` — Natural-language goal + cost-driven action selection.
4. `from_routing_graphs_to_goap.ipynb` — Hand-wired LangGraph routing graph rewritten as a GOAP plan that absorbs runtime disruptions.

**Tier 2 — Workflows and constraint optimization**

5. `cloud_balancing.ipynb` — VM bin-packing with the `create_goap_agent` one-liner.
6. `vehicle_routing.ipynb` — Capacity-constrained routing with CSP temporal scheduling.
7. `nurse_rostering.ipynb` — Shift assignment with `HardSoftScore` and skill matching.
8. `project_job_scheduling.ipynb` — RCPSP with precedence constraints and makespan minimization.
9. `task_assigning.ipynb` — Ticket routing with the fluent `ConstraintBuilder`.
10. `sql_query_agent.ipynb` — The model writes the SQL from the schema and rewrites it from the error when it fails; read-only access and an `effect_validator` that rejects empty results.
11. `vulnerability_scanner.ipynb` — Phased discovery with action blacklisting.
12. `cost_bounded_research_agent.ipynb` — Token / USD budget enforced via `MaxCostPolicy`.
13. `personal_shopper_agent.ipynb` — Utility-maximizing planning with `UtilityStrategy` and `NirvanaGoal`.
14. `scheduled_delivery_confirmer.ipynb` — Typed-form HITL with Pydantic validation.
15. `deepagents_integration.ipynb` — Embed a `GoapGraph` as a `StructuredTool` or Deep Agents subagent.

**Tier 3 — Full-stack showcases**

16. `deep_research_agent.ipynb` — LLM-heavy research loop with `StoreExecutionHistory` and tracing.
17. `hierarchical_product_launch.ipynb` — `MultiGoal` sequential decomposition.
18. `content_builder_agent.ipynb` — Multi-objective CSP with conditional format generation.
19. `temporal_match_cellar.ipynb` — Durative actions with overlap constraints and parallel scheduling.
20. `flexible_job_shop.ipynb` — Every v0.1.0 feature in one notebook.
21. `supply_chain_disruption_mediator.ipynb` — Stuck handlers and goal relaxation under cascading disruption.
22. `code_review_agent_mcp_deployment.ipynb` — `langgoap deploy-init` scaffolds a `langgraph dev`-ready deployment with an `/mcp` endpoint.
23. `supply_chain_what_if.ipynb` — What-if simulation (peak surcharge, carrier outage, silent price rise) and a multi-objective knob search.
24. `learned_agent_vs_react.ipynb` — ReAct support agent on Claude Opus 5.5 against the GOAP agent `learn_tool_catalog` learns from its conversations: one model call turns each request into a goal, the planner calls the tools. Model calls, tokens, cost and correctness on five new requests, replayed offline from LLMTivo recordings.

```{toctree}
:hidden:
:maxdepth: 1
:caption: Flagship screencast

screencast/research_agent/screencast
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: LangGraph tutorial refactors

screencast/llm_compiler/llm_compiler_screencast
screencast/email_assistant/email_assistant_screencast
screencast/weather_alert/weather_alert_screencast
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Basics

basics/plan_visualization
basics/nl_goal_interpreter
basics/create_goap_agent_quickstart
basics/termination_policies
basics/stuck_handlers
basics/typed_form_hitl
basics/action_qos
basics/cli
basics/goap_subgraph
basics/tracing
basics/stochastic_gridworld
basics/mcts_vs_astar_stochastic
basics/what_if_simulation
basics/distill_from_recorded_runs
basics/distill_tool_actions
basics/learn_agent_from_conversations
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Tier 1 — Primers

tutorials/directory_handler
tutorials/robot_navigation
tutorials/hungry_agent
tutorials/from_routing_graphs_to_goap
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Tier 2 — Workflows and constraint optimization

tutorials/cloud_balancing
tutorials/vehicle_routing
tutorials/nurse_rostering
tutorials/project_job_scheduling
tutorials/task_assigning
tutorials/sql_query_agent
tutorials/vulnerability_scanner
tutorials/cost_bounded_research_agent
tutorials/personal_shopper_agent
tutorials/scheduled_delivery_confirmer
tutorials/deepagents_integration
```

```{toctree}
:hidden:
:maxdepth: 1
:caption: Tier 3 — Full-stack showcases

tutorials/deep_research_agent
tutorials/hierarchical_product_launch
tutorials/content_builder_agent
tutorials/temporal_match_cellar
tutorials/flexible_job_shop
tutorials/supply_chain_disruption_mediator
tutorials/supply_chain_what_if
tutorials/code_review_agent_mcp_deployment
tutorials/learned_agent_vs_react
```
