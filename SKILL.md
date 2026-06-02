---
name: prompt-quality-score
description: |
  Multi-judge static quality scoring for a library of LLM prompt templates.
  Reads a directory of prompts (one .txt per prompt key, grouped by source
  folder), grades each against an 8-dimension Prompt Quality Score (PQS) rubric
  using three independent signals: a deterministic regex heuristic (free,
  instant), an OpenAI-compatible API judge, and a second model (Claude Code
  itself) as judge B with no API key needed. Computes inter-judge agreement as a
  per-prompt confidence value and emits a ranked report with accept / revise /
  reject buckets. Use whenever the user says "evaluate the prompts", "score the
  prompts", "grade these prompts", "PQS run", "rate prompt quality", "judge the
  prompts", or asks how good their prompt library is.
metadata:
  rubric_version: v1.0.0
  trigger_phrases:
    - "evaluate the prompts"
    - "score the prompts"
    - "grade these prompts"
    - "judge the prompts"
    - "rate prompt quality"
    - "PQS"
    - "Prompt Quality Score"
    - "how good are these prompts"
    - "audit the prompt library"
---

# Prompt Quality Score — grade a prompt library across three independent judges

A repeatable pipeline that takes any directory of prompt templates and produces
a ranked quality score per prompt, using three independent judges so that
disagreement between them surfaces uncertainty as a quantified confidence value.

You (Claude Code) act as the **free second judge**: no API key needed for judge B —
you read each prompt against the same rubric the API judge sees and write your
scores into the cache.

## When to use

User says any of: "evaluate / score / grade / judge / audit the prompts", "PQS
run on …", "how good are the prompts in this project", "compare prompts across
LLM judges".

## Out of scope

- Single-prompt review — just read it and comment; no pipeline needed.
- Generating or rewriting prompts — PQS grades, it does not author.
- Behavioural eval (does the prompt produce correct outputs on real inputs) —
  that needs labelled test sets and is a separate workflow. PQS is the **static** half.

## Input shape

One `.txt` per prompt key, grouped by source folder:

```
prompts-readable/
  support/
    TICKET_ROUTER.txt
    REPLY_DRAFTER.txt
  rag/
    QA_WITH_CONTEXT.txt
```

If prompts are stored as escaped strings inside JSON/YAML, expand them to this
mirror first (one file per template).

## Prerequisites

```
pip install -e ".[openai]"     # API judge; or `pip install -e .` for heuristic + 2nd-judge only
```

API judge credentials (optional — Azure OpenAI or OpenAI), read from the project
`.env` or shell env:

```
AZURE_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_LLM [, OPENAI_API_VERSION]
  — or —
OPENAI_API_KEY [, PQS_JUDGE_MODEL]
```

No Anthropic key needed — you are judge B.

## Phases

### Phase 0 — Inventory & confirm (always)

```
pqs inventory --mirror <path>
```
Report counts per source + totals. **Pause** for confirmation before the API and
second-judge passes (they take time + tokens).

### Phase 1 — Heuristic (free, instant)

```
pqs heuristic --mirror <path>
```
Writes `output/llm-scores/heuristic.csv`. Show top-5 / bottom-5.

### Phase 2 — API judge (cached, resumable)

```
pqs judge --check                         # OK <model>  /  MISSING: <vars>
pqs judge --mirror <path> --sample 2      # sanity-check JSON shape first
pqs judge --mirror <path>                 # full run; re-run to resume
```
If creds are missing, ask whether to skip Phase 2 (heuristic + second judge still
produce a report) or fix `.env`.

### Phase 3 — Second judge (YOU grade into the cache)

1. Read the rubric: `pqs/rubrics/grading_rubric.md` (the same one the API judge sees).
2. Get the work list: `pqs claude --plan --mirror <path>` — batches of ~25, each line gives `<source>/<key>  sha=<...>  path=<...>`.
3. For each prompt: read its file, apply the rubric, write the strict JSON record to
   `output/llm-scores/cache/claude-code/<sha>.json` (envelope shape in the rubric file).
4. For large libraries (>100), spawn parallel subagents (cap ~4 in flight), each
   given the rubric path + a batch + the cache dir.
5. Verify: `pqs claude --check-coverage --mirror <path>`.

### Phase 4 — Merge & report

```
pqs report --mirror <path>        # REPORT.md/csv, per-dimension-disagreement.md, summary.md
pqs archive --mirror <path>       # browsable by-prompt/<source>/<key>.json + INDEX.md
```

Confidence = mean per-dimension agreement between the two LLM judges. Any prompt
with confidence < 0.8 → **REVIEW** bucket regardless of score. Read those first
via `per-dimension-disagreement.md`.

### Optional — deeper architectural pass

```
pqs analyze --mirror <path> [--sample N]
pqs analyze-report --mirror <path>
```
Per-prompt archetype, components present/missing/unnecessary, 10-category guardrail
audit, closed-vocabulary bad smells, prioritized recommendations.

## Tuning

Edit `pqs/rubrics/grading_rubric.md` freely. When you change it, bump
`RUBRIC_VERSION` in `pqs/llm_judges.py` — it's part of every cache key, so bumping
it invalidates the cache and forces a clean re-grade. Dimension weights live in
`_DIM_WEIGHTS` in `pqs/judge.py`.

## Failure modes

- **JSON mode unavailable** → ensure `OPENAI_API_VERSION >= 2024-08-01-preview`.
- **Coverage < 100% after a run** → a prompt was edited mid-run (sha changed) or a
  subagent failed; re-run, only the affected prompts re-grade.
- **One judge returns all 5/5** → it slipped into "be helpful" mode; re-check the
  rubric is loading and temperature is low.
- **High D3 (output) disagreement** → "output shape locked" is the most subjective
  dim; pin the threshold in the rubric and bump the version.
