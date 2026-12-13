# τ² Goal Inference Follow-up Protocol

Status: preregistered follow-up; data collection is not complete. The existing
four scripted retail conversations are not an adequate sample for accepting
the 0.90 precision and recall bars.

## Question and fixed decision rule

Evaluate whether inferred goals match the τ² reference actions, not merely the
actions a model happened to execute. Keep the existing scoring projection and
report precision and recall separately. Success requires both metrics to be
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
from the benchmark denominator. The τ² reference-action score continues to
include all changed reference facts, so this design choice does not waive the
current recall miss.

## Current evidence boundary

The checked-in test exercises four scripted conversations, of which three
change state. Against reference actions it remains at precision 0.857 and
recall 0.667. Against agent-executed changes, the diagnostic is precision
1.000 and recall 0.778. This shows the recognized goals fit the executed
changes, but omit two of nine changed facts and do not establish reference
correctness. No 20-task run or machine-readable multi-task artifact is checked
in yet, so issue #322 remains open.
