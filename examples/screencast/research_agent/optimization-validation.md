# Live Optimization Validation

Run on 2026-12-10 with `gpt-4o-mini`, the three-ticker cohort AAPL/MSFT/GOOG,
and three paired repetitions:

```bash
uv run python -m examples.screencast.research_agent.optimize_live --repetitions 3
```

The initial simulation searched eight trials over Tavily versus DuckDuckGo
preference.
It selected DuckDuckGo as a front policy. On its fixed scenarios, both policies
had 100% success; the candidate's modeled cost per success was $0.0035 versus
$0.0275 for the hand-set Tavily policy, and modeled p95 latency was 4,000 ms
versus 5,000 ms.

The live comparison used the real model-backed research-agent actions and real
search providers. Both implementations completed all three runs with a
non-empty summary:

| Configuration | Success | Mean cost per success | Mean wall time | Mean tokens | Search calls per run |
| --- | ---: | ---: | ---: | ---: | --- |
| Hand-wired LangGraph, Tavily | 3/3 | $0.024706 | 8.80 s | 3,808 | 3 Tavily |
| LangGOAP, optimizer-selected DDG | 3/3 | $0.000324 | 12.32 s | 1,311 | 3 DDG |

The candidate cut metered spend by about 98.7% and tokens by about 65.6%, but
increased mean wall time by about 40.1%. It therefore **did not dominate** the
hand configuration across success, cost, and elapsed time on this live sample;
it exposed a cost/latency trade-off. The simulator assigned equal provider
latency and included a Tavily-outage scenario, while this live run measured the
normal path only. The simulator's latency assumption needs calibration from
the live provider timings before the notebook's live-dominance claim is met.

This initial run checks completion and operational metrics, not factual accuracy
of reported earnings. Treat the result as a smoke benchmark, not a general
provider ranking.

## Calibration update

`optimize_live.py` now makes search-only calls to both providers before
simulation, measures provider wait time directly, and uses the measured
three-ticker totals in the twin. This removes the equal-latency assumption from
the previous experiment. These timings are still a small, one-cohort sample;
they are not a stable estimate or a quality score. Re-run the command to record
the calibrated optimization and its paired live validation before treating the
issue's live-dominance acceptance item as complete.
