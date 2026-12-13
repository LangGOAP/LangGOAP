# Hosted evaluation 49150330443

This ten-pair run used `gpt-4o-mini`, the frozen AAPL/MSFT/GOOG cohort, and a
$0.60 spend cap. Calibration plus measured pairs cost $0.39807915. The run was
executed on commit `4d77c2c6ff71e7696767d7281b04ecfb77e8cc67`.

The evaluator reported zero factual accuracy and zero scorable findings for
both arms. Its original Pareto gate passed on equal zero accuracy, lower
candidate cost, and lower candidate latency. Following that result, the gate
was tightened to require at least ten scorable findings per arm and ten
matched scorable ticker/quarter findings. This run therefore does not satisfy
the live acceptance criterion and must not be cited as a valid pass.

Files are the uploaded GitHub Actions artifact copied without changing their
contents: `summary.json`, `pairs.jsonl`, `optimization.json`, and the Optuna
SQLite study. Runner-local paths inside the JSON identify where those files
were generated; this directory is their committed evidence location.
