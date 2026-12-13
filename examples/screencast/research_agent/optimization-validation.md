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

## Hosted #321 audit run: rejected for missing accuracy evidence

GitHub Actions run [49150330443](https://github.com/LangGOAP/LangGOAP/actions/runs/49150330443)
completed ten pre-registered pairs on commit `4d77c2c6ff71e7696767d7281b04ecfb77e8cc67`.
It spent $0.39808 of the $0.60 cap. The old gate printed “pass” because both
arms had factual accuracy 0.0, but none of the 30 findings in either arm had a
benchmark-matching citation: each arm had zero scorable findings. That is not
evidence of equal accuracy. The record is retained in
[`evaluations/hosted-2026-12-13-unscorable/`](evaluations/hosted-2026-12-13-unscorable/)
and is rejected for #321 acceptance.

The frozen values were checked against their cited source records: Apple FY26
Q4 reported EPS $2.10 and FactSet consensus $1.99 ([Apple release](https://www.sec.gov/Archives/edgar/data/320193/000032019326000024/a8-kex991q4202609262026.htm),
[AP/FactSet](https://apnews.com/article/9698be9e0226091a537611382144eb44)); Microsoft FY27 Q1
reported EPS $4.92 and Bloomberg consensus $4.72 ([Microsoft release](https://www.microsoft.com/en-us/Investor/earnings/FY-2027-Q1/press-release-webcast),
[Bloomberg-based table](https://bbn.kiwoom.com/rfCC1723)); Alphabet FY26 Q3 reported EPS
$2.12 and FactSet estimate $3.02 ([SEC release](https://www.sec.gov/Archives/edgar/data/1652044/000165204426000080/googexhibit991q32026.htm),
[FactSet](https://advantage.factset.com/hubfs/Website/Resources%20Section/Research%20Desk/Earnings%20Insight/EarningsInsight_103026.pdf)).

The run also exposed two harness defects: the open-ended “latest quarter” task
let Microsoft drift to FY26 Q4, and the search stack returned non-reference
citations (including opaque Brave `/go/v1` paths). The evaluation gate now
requires at least ten scorable findings in each arm and ten matched ticker /
quarter findings across arms. Benchmark searches now pin the frozen quarter
and list its reference URLs; metasearch avoids Brave's opaque links. Per-finding
records retain the extracted EPS, verdict, citation, and score flags so the
next hosted run can be audited. A new paired run is required after these fixes.

The first corrected-query run, [49151824423](https://github.com/LangGOAP/LangGOAP/actions/runs/49151824423),
completed 10/10 pairs at $0.47218 on PR #326's initial revision. The pinned
quarter fixed Microsoft's period, and the candidate improved p95 latency
(4.22 s vs. 7.53 s) and mean cost ($0.01995 vs. $0.02487). Accuracy still had
zero scorable findings: Tavily returned unrelated hosts, and one cited
Microsoft result led to adjusted EPS despite the GAAP benchmark. The hardened
gate correctly marked this run **inconclusive**. Its full evidence is in
[`evaluations/hosted-2026-12-13-fixed-quarter-unscorable/`](evaluations/hosted-2026-12-13-fixed-quarter-unscorable/).
The next revision restricts Tavily to the frozen reference hosts and tells the
extractor to reject adjusted EPS when the benchmark requires GAAP diluted EPS.

The domain-restricted run [49152636845](https://github.com/LangGOAP/LangGOAP/actions/runs/49152636845)
completed 10/10 pairs at $0.49655, but still had zero scorable findings in
either arm. Restricting to both issuer and estimate hosts was too broad: Tavily
returned unrelated SEC filings for Apple and Alphabet, and Microsoft's issuer
page URL did not match the benchmark's frozen URL. Its evidence is retained in
[`evaluations/hosted-2026-12-13-domain-restricted-unscorable/`](evaluations/hosted-2026-12-13-domain-restricted-unscorable/).
The current revision searches only the frozen source that reports both actual
and consensus EPS for each ticker.

An earlier ten-pair attempt from commit `72a749d2efaf79c6e4f8f88b980bdbb0bef65a50`
is retained in [`evaluations/codex-321-live/`](evaluations/codex-321-live/).
It also had zero scorable findings in both arms and is not independent accuracy
evidence; its earlier “pass” is superseded by the coverage requirement above.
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


## Evidence boundary

Several later live runs were reported in shell output and in an untracked
local `research/` directory. Their raw pair records are not committed, so
their numerical outcomes and any pass claims are excluded from the evidence
here. The committed records are limited to the evaluation directories listed
above; none demonstrates the acceptance criterion in #272.

The next live result must come from the current script and be committed with
its optimizer trial records, calibration snapshot, code digest, live catalog
hashes, and alternating paired-run records. The script now refuses to run a
candidate unless the simulated front dominates the same hand LangGOAP policy
used as the live baseline. A successful gate on that fresh artifact will be
required before making a live-dominance claim.

## Current-revision attempt

On 2026-12-13, the current script was started with a $0.60 cap, ten requested
pairs, and a $0.06 per-pair reserve. Calibration stopped before the first
evaluation pair because this runner could not resolve `api.tavily.com`.
No paired artifact was produced, and no result is attributed to this attempt.

The same revision was then dispatched on GitHub Actions as run
[49167676010](https://github.com/LangGOAP/LangGOAP/actions/runs/49167676010).
GitHub Actions resolved Tavily, but Tavily rejected the configured key because
the plan's usage limit had been reached. Calibration again stopped before any
paired runs; the run produced no optimization or pair artifact and provides no
acceptance evidence. A fresh live run requires a Tavily key with available
usage. Do not treat a successful workflow dispatch or a calibration-only run
as satisfying the live paired acceptance criterion.

## Post-merge live run: still inconclusive

After #326 merged, workflow run [49160727410](https://github.com/LangGOAP/LangGOAP/actions/runs/49160727410)
completed all ten pairs at $0.5146 of the $0.60 cap. The Pareto gate correctly
remained **inconclusive**: neither arm produced ten scoreable matched findings.
Baseline extraction returned AAPL EPS 1.29/1.26 and MSFT reported EPS 4.65 with
no consensus; GOOG returned unknown values. The AAPL and MSFT citations were
on the expected publisher hosts but did not match the frozen URLs. The live
artifact is attached to that run; this run is not acceptance evidence.

The benchmark itself was rechecked against primary and contemporaneous sources:
Apple's SEC release reports Q4 diluted EPS of $2.10, Microsoft's investor
release reports FY27 Q1 diluted EPS of $4.92, Kiwoom's Bloomberg-based table
reports $4.92/$4.72 on a GAAP basis, and FactSet reports Alphabet Q3 EPS of
$2.12 versus $3.02. The extraction failure is therefore in evidence retrieval
and parsing, not a known mismatch in the frozen values.

The next revision fetches each pre-registered public source with Tavily's
advanced Extract API before model extraction. The expected values remain only
in the scorer; the model receives fetched source text, and each extracted
finding records the exact source URL. Extraction charges are metered and
included in live calibration. The workflow will commit each sanitized summary,
optimizer trial record, and paired JSONL to the selected branch, so the result
is durable and reviewable. At that point a fresh capped run was still needed;
the acceptance claim remained pending until the evidence below.

## Current-revision live acceptance run

Run [49175361108](https://github.com/LangGOAP/LangGOAP/actions/runs/49175361108)
completed the pre-registered 10/10 pairs at $0.7683069 under its $0.85 cap.
The optimizer selected the feasible simulated-front policy
`preferred_search=ddg`, deterministic comparison, and two extraction workers;
the hand baseline was the same LangGOAP graph with Tavily, LLM comparison, and
one extraction worker. Both arms succeeded in all ten pairs. Each arm produced
30/30 scoreable findings across the three frozen ticker-quarter cases; all EPS
values and verdicts were correct, and all 30 citations per arm matched a frozen
reference URL. Pair order alternated.

The paired gate **passed**. Candidate mean cost was $0.03574728 versus
$0.03580341 for baseline (difference -$0.00005613, 95% CI
[-$0.00005931, -$0.00005259]); candidate p95 elapsed time was 5.482 s versus
7.507 s (difference -2.025 s, 95% CI [-2.203, -1.941]). Success and factual
accuracy were 1.0 in both arms, with no measured regressions. The optimizer
trials, summary, and paired records are committed under
[`evaluations/codex-321-live/run-49175361108/`](evaluations/codex-321-live/run-49175361108/).

Interpret the result narrowly: the ten repetitions cover three unique
ticker-quarter cases, so they support this benchmarked comparison but do not
establish accuracy on a broader research workload. Also, DDG failed during
calibration for one of three ticker requests, and the candidate fell back to
Tavily in all ten live runs. The run validates the selected end-to-end policy
with its fallback, not a DDG search-speed or DDG accuracy advantage. The measured
latency improvement is consistent with parallel extraction and deterministic
comparison. No provider-specific advantage is claimed.
