# Third-party data

## `retail_db.json`, `retail_support_cassette.json`

`retail_db.json` is three customers and their orders from the retail database
of [τ²-bench](https://github.com/sierra-research/tau2-bench)
(`data/tau2/domains/retail/db.json`), MIT License, Copyright (c) 2025 Sierra
Research. `retail_support_cassette.json` holds gpt-4o-mini's answers to the
support agent in `retail_support.py`, recorded once; re-record with
`python -m tutorial_examples.retail_support`.

## `exgentic_tau2_retail.json.gz`

Seven τ²-bench retail conversations from the
[agent-llm-traces](https://huggingface.co/datasets/DiscoPosse/agent-llm-traces)
dataset collected by [Exgentic](https://www.exgentic.ai/), licensed under the
[Community Data License Agreement – Permissive, Version 2.0](https://cdla.dev/permissive-2-0/).
They are OpenTelemetry GenAI model-call spans of Claude Opus 4.5 and Gemini 3
Pro running the Claude Code harness against τ²'s retail tools over MCP.

Changes from the source, made by `traces[].spans` selection only:

- the sessions ending `5294f42f`, `55e1045b`, `a54fa260`, `56a29ac3`,
  `680ef044`, `b094a948` and `a1a7bb8c` from shards 26–28;
- only the `gen_ai.*` attributes listed in the file are kept, and
  `gen_ai.tool.definitions` only on each conversation's first span;
- `b094a948` and `a1a7bb8c` keep only their first and last spans (each span
  repeats the conversation so far, so the last one holds it all).

Span contents are otherwise unchanged.

## `exgentic_tau2_airline.json.gz`, `exgentic_tau2_telecom.json.gz`

Five τ²-bench airline and five telecom conversations from the same dataset
and license, by Claude Opus 4.5 and Gemini 3 Pro on the Claude Code harness.
They are the sessions ending:

- airline: `178d8bd2`, `3db0b212`, `0179d8ec`, `a0a2ae57` (the dataset's
  one failed airline tool call, a booking refused for insufficient
  balance) and `073eaf50`;
- telecom: `00643f5b`, `3c966fc1`, `40a775ff`, `17201d85` and `11aa0c4c`.
  The telecom conversations hold no failed tool call; the dataset has none.

Each keeps its first and last spans only. Each span repeats the
conversation so far, so the last one holds it all. Only `gen_ai.*`
attributes are kept, and `gen_ai.tool.definitions` only on the first span.
Span contents are otherwise unchanged.

## `fact_invention_proposer.json`, `fact_invention_judge.json`

gpt-4.1's fact proposals and gpt-4o-mini's verdicts for `fact_invention.py`,
run on the conversations above and recorded once. The judge cassette keeps
only request keys, not the prompts. Re-record with
`python -m tutorial_examples.fact_invention`.
