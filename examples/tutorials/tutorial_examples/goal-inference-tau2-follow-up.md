# τ² Goal Inference Follow-up Protocol

Status: the first preregistered live run is invalid (a harness bug, below); a valid
run is still needed. The metric was amended on 2026-12-15, before any valid run
([Amendment](#amendment-2026-12-15-score-planning-facts)).
The existing four scripted retail conversations remain too small to accept
the 0.90 precision and recall bars.

## Question and fixed decision rule

Evaluate whether inferred goals match the τ² reference actions, not merely the
actions a model happened to execute. Keep the existing scoring projection and
report precision and recall separately, over the reference facts outside the
excluded data families (see the amendment). Success requires both metrics to be
at least 0.90, no inferred goal for a no-change task, and every inferred goal
to be plannable with the distilled catalog. Do not tune inference against the
held-out tasks. Preserve all misses and unscorable tasks in the denominator.

## Sample and units

Use at least 20 distinct τ² retail task IDs with reference actions and usable
starting databases. A task ID is one evaluation unit; turns, tool calls, seeds,
or replay repetitions from the same task are not additional units. Record the
task IDs and source fixture revision before running inference. If fewer than
20 tasks can be replayed faithfully, report the run as exploratory and do not
make a pass/fail claim.

The first follow-up sample is preregistered in
`data/goal_inference_tau2_preregistered.json`: 20 task IDs drawn from the full
114-task retail set with `random.Random(328)`, including no-change and handoff
cases. It pins τ²-bench v1.0.1 and both source data blobs. Do not replace tasks
after inspecting their traces or outcomes.

The preregistered design keeps refunds and other changes outside the learned
catalog visible in the reference-target denominator. They are reported per
task as `reference_target_outside_catalog`; they must not be silently removed
from recall to make the threshold pass. A successful result must therefore
show the catalog can represent at least 90% of reference changes while every
inferred goal remains plannable.

Run the live harness with the pinned τ² source checkout and its bundled data:

```bash
git clone --depth 1 --branch v1.0.1 https://github.com/sierra-research/tau2-bench.git /tmp/tau2-bench-101
uv sync
uv pip install --python .venv/bin/python -e /tmp/tau2-bench-101
export TAU2_DATA_DIR=/tmp/tau2-bench-101/data
uv run python -m examples.tutorials.tutorial_examples.goal_inference_tau2_live \
  --max-spend-usd 5 \
  --output-dir research/live-evaluations/goal-inference-tau2/manual
```

The manual GitHub Actions workflow performs the same pinned install and commits
`summary.json`, `tasks.jsonl` and the recorded conversations to the selected
branch. A run that stops early is retained as a null result; it does not pass
the bars.

### Recorded conversations

A live run records every model call (the agent's, the simulated user's and τ²'s
own judge's) with [LLMTivo](https://github.com/integrallis/llmtivo), one tape
per task in `conversations/` beside the results. Calls are written as they are
made, so a run that dies keeps them. To score the same conversations again,
without network or API cost:

```bash
uv run python -m examples.tutorials.tutorial_examples.goal_inference_tau2_live \
  --max-spend-usd 5 \
  --replay-from <evaluation directory> \
  --output-dir research/live-evaluations/goal-inference-tau2/replay
```

A replay stops with an error if the harness asks a model anything the tape does
not answer. Its summary names its source in `replayed_from`. A replay corrects
how a recorded run was measured; it is not a new sample.

## Error attribution and reporting

For each task, record the reference-action target, successful agent writes,
inferred goal, catalog/planning result, and scoreability. Report (1) inference
versus τ² reference accuracy as the acceptance metric and (2) inference versus
agent-executed outcome as a diagnostic. The latter can identify agent errors;
it cannot satisfy the reference-accuracy bars. Keep payment-history refunds
and other noncatalog side effects visible as unmodelled outcomes, not silently
discarded conditions. Preserve task-level outcomes and aggregate counts in a
committed machine-readable artifact.

## Scope decision for noncatalog outcomes

Inferred **goals** contain only facts in the declared planning catalog. Refunds
and other effects outside that model remain visible as unmodelled outcomes;
the inference code must not silently promote them into goals or discard them
from the benchmark denominator.

As registered on 2026-12-13, the reference-action score included every changed
reference fact, so this scope decision did not waive a recall miss. The
amendment below reverses that for four named families. It is a change to the
registered metric, made openly and before any valid run, not a reading of the
original one.

## Amendment 2026-12-15: score planning facts

**Change.** Precision and recall count the reference facts outside four
families: `order_address`, `order_items`, `order_payment_history` and
`user_address`, listed as `excluded_data_families` in the registration. Those
changes stay in every task's row as `reference_target_data`. The registered
metric over all reference facts is still computed and reported as
`all_reference_precision` and `all_reference_recall`. The tasks, bars and other
rules are unchanged.

**Why.** `distill_actions` keeps a key whose values are mostly unique (an
address, an item list, a payment history) as data, not a planning fact, and
goals hold only planning facts. Under the original metric, inference that is
correct about everything it can represent still fails. On 20 retail tasks
**outside** the registered sample, run offline with an agent that performs
τ²'s reference actions and looks each order up first, precision was 1.000 and
recall 0.705 (67 of 95). Of the 28 misses, 27 were in these four families. The
twenty-eighth, `user_payment_methods`, stays scored. On that sample the amended
recall is 0.985.

**What it does not show.** That sample's agent is scripted, so these figures
bound what correct inference can score. They say nothing about how a model
agent will do. The families were chosen from that sample alone. The one run on
the registered tasks was invalid (below), and its scores carry no information
about these families.

## Current evidence boundary

The checked-in test exercises four scripted conversations, of which three
change state. Against reference actions it remains at precision 0.857 and
recall 0.667. Against agent-executed changes, the diagnostic is precision
1.000 and recall 0.778. This shows the recognized goals fit the executed
changes, but omit two of nine changed facts and do not establish reference
correctness.

The first live preregistered run covered all 20 registered task IDs and is
committed at
`research/live-evaluations/goal-inference-tau2/run-49208070519/evaluation-20261214T035941Z/`.
It recorded 1 inferred goal and 0 hits against 92 reference target facts, with
14 tasks marked unscoreable, at a model spend of $0.20816145.

**That run is invalid: it neither passes nor fails the bars.** The harness built
its messages without ids, and the trace reader told such messages apart by
their text alone. Tool-calling messages are usually empty text, so all but the
first in a conversation were dropped, and their tool results with them.
Inference never saw most of what the agent did. Tasks 44 and 61, for example,
earned full τ² reward, yet their orders are missing from the observed trace and
they are marked unscoreable. The run did not save its messages, so it cannot be
rescored. Its artifacts stay committed unchanged as a record of the failure.

Both causes are fixed and tested offline. Issue #322 remains open until a new
run of the same registered tasks, with the same bars and the amended metric, is
recorded. That run
will not be the first look at these tasks, but nothing about inference was
tuned on them: the fixes only stop messages from being dropped.
