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

## Calibrated rerun

The updated script first made three search-only calls per provider, then used
those observed provider waits in the twin. Calibration measured 3.49 s for
Tavily and 8.78 s for DDG across the cohort (Tavily calibration spend: $0.024).
The optimizer still selected DDG on its front because it modeled substantially
lower cost and the Tavily outage scenario, while showing its higher latency:
modeled p95 was 11.78 s for DDG and 15.27 s for Tavily.

The subsequent three paired live runs completed 3/3 for both configurations:

| Configuration | Mean cost per success | Mean elapsed | Worst elapsed | Mean tokens |
| --- | ---: | ---: | ---: | ---: |
| Hand-wired LangGraph, Tavily | $0.024613 | 11.39 s | 14.43 s | 3,164 |
| LangGOAP, optimizer-selected DDG | $0.000344 | 17.60 s | 21.25 s | 1,426 |

DDG reduced measured agent spend by 98.6% and tokens by 55.0%, while increasing
mean elapsed time by 54.5%. The calibration calls are experiment overhead and
are excluded from per-run agent cost. The candidate still does not dominate the
hand configuration across success, cost, and elapsed time. Search latency is
based on only three requests/provider in one cohort, and the experiment checks
completion rather than factual accuracy; neither result supports a general
provider ranking. Issue #272's live-dominance acceptance item remains open.

## Bounded parallel-search iteration

The next candidate overlaps at most three DDG calls in the planner action and
calibrates the twin using the same concurrency limit. In a fresh three-run
comparison, concurrent DDG calibration took 2.19 s for the cohort versus 4.36 s
for the sequential Tavily baseline. Both paths again completed 3/3:

| Configuration | Mean cost per success | Mean elapsed | Worst elapsed | Mean tokens |
| --- | ---: | ---: | ---: | ---: |
| Hand-wired LangGraph, Tavily | $0.024640 | 10.06 s | 11.95 s | 3,364 |
| LangGOAP, bounded-parallel DDG | $0.000347 | 13.95 s | 15.51 s | 1,422 |

This iteration reduced the DDG path's mean wall time by 20.7% against the prior
calibrated sample, while retaining a 98.6% cost reduction and reducing tokens
by 57.7%. It remains 38.7% slower than the paired hand baseline, so live
dominance is still unmet. Three requests/provider and three paired runs are too
small to establish a stable latency ranking or factual accuracy.

## Budgeted paired live evaluation

Run on 2026-12-12 with the three-ticker AAPL/MSFT/GOOG cohort and ten matched
pairs, under a $2.00 maximum-spend setting. Calibration cost was $0.024; total
measured spend was $0.2756. The complete per-pair records and summary are in
[`evaluations/2026-12-12-pr314/`](evaluations/2026-12-12-pr314/).

Both policies succeeded in all ten runs. In the four pairs with scorable cited
EPS accuracy on both sides, the optimizer-selected policy scored 1.0 against
0.0 for the hand baseline (paired 95% CI for the difference: [1.0, 1.0]). Its
mean run cost was $0.000464 versus $0.024693, but p95 elapsed time was 19.53 s
versus 8.60 s. The paired p95 difference was +10.93 s (95% CI: [+0.57,
+11.14]). The Pareto gate therefore **fails**: factual accuracy and cost
improved, but the candidate regressed on latency. This small, three-ticker
cohort is evidence for this run only, not a general policy ranking.

## Two-pair follow-up and gate correction

A two-pair follow-up on 2026-12-12 selected DDG, deterministic comparison, and
four-way extraction. Both policies succeeded in 2/2 runs. Candidate mean cost
was $0.000422 per run versus $0.024724 for the Tavily/LLM baseline (98.3%
lower). Candidate p95 elapsed time was 25.57 s versus 9.49 s; the paired p95
difference was +16.08 s, with a wide 95% CI of [-0.81, +16.37]. EPS accuracy
was comparable on only one pair, where candidate scored 1.0 and baseline 0.0.
The sanitized records and summary are in
[`evaluations/2026-12-12-codex-retry/`](evaluations/2026-12-12-codex-retry/).

The first generated summary said “pass” because the old gate treated a CI that
crossed zero as non-regression. That interpretation was incorrect: the result
does not establish latency non-regression, and one scorable accuracy pair is
not enough to support the comparison. The corrected gate marks this run
**inconclusive**: every required metric needs at least three comparable pairs,
and its CI must rule out regression before the policy can pass. The two-pair
run is exploratory; it does not overturn the ten-pair latency regression or
meet issue #272's live-dominance acceptance.

## Combined same-policy analysis

The ten-pair PR #314 evaluation and this two-pair follow-up use the same
three-ticker cohort, model, benchmark, catalog, and baseline/candidate
policies. Pooling their 12 matched records gives 12/12 successful runs for
each policy. Candidate mean cost was $0.000457 per run versus $0.024698 for
the baseline (98.1% lower). Cited EPS accuracy was comparable on five pairs;
the candidate scored 1.0 versus 0.0 on each. Candidate p95 elapsed time was
25.57 s versus 9.49 s. The paired p95 difference was +16.08 s (95% CI:
[+0.57, +16.37]). The corrected gate therefore **fails** on latency; its
status is no longer inconclusive when the two same-policy samples are
combined. The aggregate is saved at
[`evaluations/2026-12-12-combined-follow-up/summary.json`](evaluations/2026-12-12-combined-follow-up/summary.json).

This establishes a latency regression for this fixed AAPL/MSFT/GOOG evaluation
cohort and policy pair. It does not establish a general policy ranking across
tickers, dates, or other applications; issue #272 remains open until the
advisor/simulator meets its broader acceptance criteria.
## Latency regression diagnosis

The paired measurements identify a real tail-latency regression, but not its
cause by themselves. The DDG implementation at that revision used the
`ddgs` default `auto` backend and allowed eight attempts with linear backoff,
up to 28 seconds of sleep per query. Auto can try multiple engines in
sequential batches, so a transient empty result or slow engine can dominate a
run's p95. Extraction timings were comparatively steady in the saved trials,
while the high-latency candidate runs varied substantially. This makes the
search retry path the strongest code-level cause indicated by the evidence;
the saved pair records did not include complete per-stage timings, so they do
not prove which individual request caused each outlier.

The implementation now uses the `ddgs` auto backend with a three-second
per-request timeout. Since auto can make several engine requests within one
call, the request timeout is not a strict whole-call deadline. A single
in-tool retry has been removed because the planner already replans through
budgeted Tavily after a search failure.

A live rerun on 2026-12-12 then showed that the pinned DuckDuckGo backend
returned no results for all three calibration queries. All seven evaluated
candidate runs consequently replanned through Tavily. In that run the
candidate's p95 elapsed time was 6.16 s versus 9.86 s for the baseline, with a
paired p95 difference of -3.70 s (95% CI: [-4.19, -2.74]). This supports the
overall candidate configuration, but does not validate DDG search latency:
both paths used Tavily, while the candidate also used parallel extraction and
deterministic comparison.

A subsequent seven-pair live run confirmed the auto backend returned results
in calibration (0/3 failures), but the candidate still failed the latency
gate: p95 elapsed was 11.07 s versus 9.35 s for the baseline, with a paired
difference of +1.72 s (95% CI: [+0.53, +2.61]). DDG was used successfully in
four pairs, with search stages lasting 2.47–5.25 s; three pairs fell back to
Tavily after DDG failure. The candidate improved factual accuracy (0.57 vs
0.00) and mean cost ($0.0108 vs $0.0247), but the latency regression is
conclusive on this cohort. Failed DDG attempts were missing from stage
timings, so paired records now preserve provider search durations. The
tool-level retry removal was then evaluated in a fresh seven-pair run on
2026-12-13. Calibration had one DDG failure out of three; the candidate used
DDG successfully in three pairs and fell back to Tavily in four. Candidate p95
elapsed was 7.79 s versus 9.12 s for the baseline. The paired difference was
-1.33 s (95% CI: [-2.77, -0.68]); mean cost fell from $0.02478 to $0.01431,
and factual accuracy rose from 0.00 to 0.43. The Pareto gate passed. This
confirms the end-to-end latency improvement for this cohort and policy
configuration. DDG search itself remains slower than Tavily when it succeeds;
the improvement comes from avoiding duplicate retries, parallel extraction,
and deterministic comparison. The three-ticker result should not be treated
as a general provider ranking.
