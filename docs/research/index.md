# External Agent Evaluation Subjects

Research note for [issue #273](https://github.com/LangGOAP/LangGOAP/issues/273).
Checked on 2026-12-10. Pin every subject to an immutable release or commit and
record it with the traces and evaluation output.

## Recommendation

Continue with τ-bench retail first, but keep two evaluation tracks separate:

1. **Regression track:** pin τ-bench `v1.0.1` for the existing retail tasks and
   #271/#299 goal-recovery follow-up. Do not move the current 1.x bars or task
   IDs while addressing the known low recall.
2. **Forward track:** evaluate τ-bench 2.0 `text-v1` as a new benchmark version.
   It changes prompts, communication checks, and judging; its scores are not
   comparable with 1.x. Begin with a pre-registered retail slice and report it
   as a new result, not as a rerun of the old criterion.

The 2.0 release lists 900 calls for `text-v1` and defaults its benchmark user
simulator to `gpt-5.5`; a full run should follow a small costed pilot. The
existing LangGraph retail wrapper and recorded calls make the pinned 1.x path
the fastest way to finish the goal-inference debugging first.

## Subject order

| Order | Subject | Evaluation value | Next step |
| --- | --- | --- | --- |
| 1 | τ-bench retail, `v1.0.1` (`fc0055dc4e0a`) | Known target database state; existing six-tool LangGraph wrapper and task-derived fixtures | Fix #299's observation/backfill gaps, then rerun the registered precision/recall bars |
| 2 | `agents-from-scratch` (`603fc7a4ac61`) | MIT email assistant with router + ReAct, mock tools, and response/tool/triage evaluators | Use its deterministic mock evaluation set for a second graph shape |
| 3 | `data-enrichment` (`c7b76542a68a`) | Structured state, validation, and a research loop | Evaluate distillation and goal inference on a non-conversational graph |

Keep open-deep-research and large multi-agent systems as later stress subjects;
their parallel graphs and long runs add cost before the core recovery metrics
are trustworthy.

## Recording and comparison rules

- Save the exact subject commit, task manifest, model/provider, prompts, and
  evaluator version alongside every run. Do not pool 1.x and 2.0 scores.
- Use recorded traces for regular CI and keep real model calls behind the
  `api` marker. Start with a small, fixed task sample and publish its cost.
- Tau-bench's domain assets are MIT-licensed, but review each source dataset's
  license and strip credentials or user data before publishing traces. Synthetic
  tasks do not by themselves grant redistribution rights to every recording.

## Sources

- [τ-bench 2.0 release and benchmark counts](https://github.com/sierra-research/tau2-bench/releases/tag/v2.0.0)
- [τ-bench 1.0.1 release](https://github.com/sierra-research/tau2-bench/releases/tag/v1.0.1)
- [Agents From Scratch at `603fc7a4ac61`](https://github.com/langchain-ai/agents-from-scratch/tree/603fc7a4ac6119004f43894395e504a1fefcc6c0)
- [Data Enrichment at `c7b76542a68a`](https://github.com/langchain-ai/data-enrichment/tree/c7b76542a68a1e05c5a2eac6ae996b6c120ebcce)
