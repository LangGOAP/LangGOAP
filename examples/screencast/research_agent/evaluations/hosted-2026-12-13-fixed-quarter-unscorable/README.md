# Hosted evaluation 49151824423

This ten-pair run used commit `64e13f513ab46f361b5445a9d6c0529241706ab1`,
`gpt-4o-mini`, the frozen AAPL/MSFT/GOOG cohort, and a $0.60 spend cap. It
completed all pairs at a total measured cost of $0.4721784.

The fixed-quarter prompt worked, and the candidate improved mean cost
($0.01995 vs. $0.02487) and p95 latency (4.22 s vs. 7.53 s). However, all 30
findings per arm remained unscorable because citations did not match the frozen
references or the extracted EPS basis was adjusted rather than GAAP. The
strengthened gate correctly returned `inconclusive`; this is not acceptance
evidence for #321.

The JSON, JSONL, and SQLite files are copied from the GitHub Actions artifact.
The commit and paths in the records identify the revision and runner location.
