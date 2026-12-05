# Screencasts

Live-API and hermetic demos that contrast hand-written LangGraph agents with the same business logic expressed as LangGOAP plans, then run the GOAP versions through realistic disruptions to show automatic replanning.

## Flagship — the YouTube intro

### [`research_agent/`](research_agent/) — cost-bounded research agent

The featured demo. One brief, four agent shapes, real OpenAI + Tavily:

| Version | Shape | What it shows |
| --- | --- | --- |
| React baseline | `create_react_agent(llm, tools)` | Canonical LangGraph idiom — LLM decides everything |
| Hand-wired | Explicit `StateGraph` with dispatcher node | Senior-dev pattern after react proves unpredictable |
| LangGOAP planned | `GoapGraph` + `ConstraintSpec(cost_usd <= 2.00)` | Cost-aware, self-healing |
| Disrupted | All three, run under a revoked `TAVILY_API_KEY` | The climax: which one survives? |

Real OpenAI + Tavily calls, real USD costs on screen, real disruption (Tavily key revocation) handled without retry logic. Backed by [`tests/integration/test_screencast_research_agent.py`](../../tests/integration/test_screencast_research_agent.py) with both a fast mocked path (CI) and a gated live-API path.

```bash
# Mocked (fast, no API keys, runs in CI)
uv run pytest tests/integration/test_screencast_research_agent.py

# Live four-way head-to-head
export OPENAI_API_KEY=sk-... TAVILY_API_KEY=tvly-...
uv run python -m examples.screencast.research_agent.disrupted
```

Full breakdown: [`research_agent/README.md`](research_agent/README.md). Notebook companion: [`research_agent/screencast.ipynb`](research_agent/screencast.ipynb). Video script with timecodes: [`research_agent/script.md`](research_agent/script.md).

---

## Further case studies

Three paired demos focused on a single domain each, written for this repository. They use hermetic fixtures (no API keys required) and pair a hand-wired LangGraph baseline with the same logic as a LangGOAP plan, plus a disruption variant.

Each ships four files:

| File | Purpose |
| --- | --- |
| `before.py` | Hand-wired `StateGraph` with conditional edges encoding every fallback branch. Runs without LangGOAP. |
| `after.py` | The same scenario as a LangGOAP graph. Identical observable behaviour on the happy path; the routing code is gone. |
| `after_disrupted.py` | The GOAP version run under perturbation. No routing code changed; the planner replans. |
| `script.md` / `narrative.md` | Production artifacts. Not required for running the demo. |

Every case study has an integration test under [`tests/integration/`](../../tests/integration/) so the scripts stay runnable as the codebase evolves.

### [`incident/`](incident/) — emergent cost-based escalation

A pager fires. The agent triages, runs diagnostics, applies a remediation, and notifies stakeholders. In `after_disrupted.py`, the primary remediation fails its post-condition and the planner re-routes to a fallback path. The most explicit demonstration of GOAP discovering a multi-step recovery chain (`analyze_logs → apply_hotfix`) the dev did not script.

Integration test: [`tests/integration/test_screencast_incident.py`](../../tests/integration/test_screencast_incident.py).

### [`supply_chain/`](supply_chain/) — constraint optimisation under disruption

A 500-unit order must ship by Friday. The happy path picks the preferred vendor and standard shipping. Under disruption, the preferred vendor is out of stock and standard shipping is late; the planner switches to an alternate vendor and express shipping. Best illustration of a `ConstraintSpec`-style deadline driving the replan.

Integration test: [`tests/integration/test_screencast_supply_chain.py`](../../tests/integration/test_screencast_supply_chain.py).

### [`travel/`](travel/) — multi-modal rebooking

A multi-leg itinerary needs to land on time. Weather grounds the preferred flight; the planner reroutes through an alternate carrier and rebooks the downstream hotel. The most relatable narrative of the three.

Integration test: [`tests/integration/test_screencast_travel.py`](../../tests/integration/test_screencast_travel.py).

---

## Ported agents

Three demos take a published LangGraph agent, condense its control flow into
a hermetic `before.py`, and express the same business logic as a LangGOAP
plan in `after.py`; `after_disrupted.py` runs the plan through the failures
the original's routing hides. Each has a README with the side-by-side
contrast, a notebook generated from the scripts by `_build_notebook.py`, and
an integration test.

### [`email_assistant/`](email_assistant/) — three routers and a `ValueError`

Ported from `langchain-ai/executive-ai-assistant`: triage an email, then
ignore it, notify the owner, answer it or schedule the meeting it asks for,
with a human approving anything that leaves the mailbox. The GOAP version
replaces three routers that each end in `raise ValueError` with
preconditions, gates `send_email` behind `require_human_approval=True` and
the calendar invite behind a Pydantic form, and survives the human saying
no (blacklist and re-plan) and a crash mid-approval (resume from the
checkpointer).

Integration test: [`tests/integration/test_screencast_email_assistant.py`](../../tests/integration/test_screencast_email_assistant.py).

### [`llm_compiler/`](llm_compiler/) — the replan path nobody tested

Ported from LangGraph's LLMCompiler tutorial: two independent lookups and a
sum. Dependencies become preconditions, `executor="parallel"` runs the
lookups in one wave, and when the fast index fails the planner swaps in the
archive lookup and keeps the sibling result already obtained. With every
source down the run ends with `no_plan` and an explanation.

Integration test: [`tests/integration/test_screencast_llm_compiler.py`](../../tests/integration/test_screencast_llm_compiler.py).

### [`weather_alert/`](weather_alert/) — find the dead branch

Ported from the weather disaster management agent in
`NirDiamant/GenAI_Agents`: grade a forecast, brief the right department, get
a human to sign off on mild alerts and send the alert. The original has an
unreachable router branch, auto-approves a failed severity assessment, and
ends as if an alert had gone out when SMTP fails. The GOAP version picks the
department by preconditions, retries a dropped connection with `ActionQos`,
falls back to SMS when the relay rejects the message, and relaxes the goal
with a stuck handler when the operator denies the alert.

Integration test: [`tests/integration/test_screencast_weather_alert.py`](../../tests/integration/test_screencast_weather_alert.py).

---

## Running the case studies locally

```bash
uv run python examples/screencast/incident/before.py
uv run python examples/screencast/incident/after.py
uv run python examples/screencast/incident/after_disrupted.py
```

Or verify all three case-study variants in one shot:

```bash
uv run pytest tests/integration/test_screencast_incident.py -vv
uv run pytest tests/integration/test_screencast_supply_chain.py -vv
uv run pytest tests/integration/test_screencast_travel.py -vv
```
