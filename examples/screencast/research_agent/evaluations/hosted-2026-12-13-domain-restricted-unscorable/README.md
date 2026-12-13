# Hosted evaluation 49152636845

This ten-pair run used commit `8500bcd43b114f8430e5dcc94c5196539f7e4b22`,
the frozen AAPL/MSFT/GOOG cohort, and a $0.60 cap. It completed for
$0.4965507. It had 0/30 scorable findings in each arm, so the Pareto gate
returned `inconclusive` despite candidate improvements in mean cost
($0.02238 vs. $0.02487) and p95 latency (5.77 s vs. 8.53 s).

The host restriction included both issuer and consensus sources, but Tavily
returned unrelated SEC filings for AAPL and GOOG, while the Microsoft page did
not match the frozen canonical URL. The next revision narrows each benchmark to
the one frozen reference source that includes both actual and consensus values.
This run is not acceptance evidence for #321.
