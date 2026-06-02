# PQS — Architecture & Design Rationale

This document explains *why* Prompt Quality Score is built the way it is. The interesting engineering here is not the rubric (rubrics are easy to write and easy to argue about) — it's the **measurement system** around it: how to get a *trustworthy* quality signal across a large, drifting prompt library without paying for, or believing, a single model's opinion.

## 1. The problem statement

A production LLM application accretes prompt templates the way a codebase accretes functions. After a year you have hundreds: routers, RAG answerers, classifiers, extractors, report writers. They were written by different people, copy-pasted between features, edited in some places and not others. Nobody can tell you:

- Which ones interpolate untrusted user input **into an instruction line** (a prompt-injection hole).
- Which ones have **no fallback branch** and will confidently hallucinate when the context is empty.
- Which "the same" prompt has silently **drifted** into three incompatible versions across products.
- And critically: **which of those findings are reliable enough to act on** without a human re-reading every prompt.

Per-example evals (run the prompt, judge the output) don't answer this. They're behavioural and per-input; they tell you nothing about the *structural* health of the template itself, and they scale linearly in test-set cost. The need is a **static analyzer for prompts** — a linter with judgement.

## 2. The core design tension

A single LLM-as-judge is the obvious tool. It's also untrustworthy in exactly the ways that matter at scale:

- It has **systematic biases** (rewards verbosity, over-anchors on a declared role, drifts into "be helpful" mode and rates everything 5/5).
- It gives you **no calibration** — a 4/5 from one judge on one prompt is not comparable to a 4/5 on another, and you have no idea which scores to trust.

You cannot fix a biased ruler by reading it more carefully. You fix it by **measuring with a second, independent ruler and watching where they disagree.** That single decision drives the whole architecture.

## 3. Three judges, and why each exists

```
                 ┌─────────────────────────────────────────────┐
                 │              grading_rubric.md               │   ← single source of truth
                 │        (8 dims, 0–5, exact JSON shape)       │
                 └───────────────┬───────────────┬─────────────┘
                                 │               │
   ┌──────────────┐      ┌───────▼──────┐  ┌─────▼────────┐
   │  Heuristic   │      │  API judge   │  │ Second judge │
   │  (regex)     │      │  (model A)   │  │  (model B)   │
   │  D1..D8      │      │  D1..D7      │  │  D1..D7      │
   │  free        │      │  API cost    │  │  free        │
   └──────┬───────┘      └──────┬───────┘  └──────┬───────┘
          │                     │                 │
          │              ┌──────▼─────────────────▼──────┐
          │              │   inter-judge agreement →      │
          │              │   per-prompt CONFIDENCE        │
          └──────────────┴──────────────┬────────────────┘
                                         │
                              final_pqs + bucket + REVIEW flag
```

**Heuristic (deterministic).** Some quality signals are not opinions — they are facts. Unbalanced `{braces}`, a `{question}` variable interpolated without delimiters, casing that mixes `snake_case` and `PascalCase`, a 9,000-character prompt with no structure, two byte-identical "siblings" of the same key that have drifted. Regex nails these for free and instantly. It also owns **D8 (sibling consistency)**, which is *cross-prompt* and therefore invisible to a per-prompt LLM call. The heuristic runs first and grounds everything else.

**API judge (model A).** A strong general model reading the rubric catches what regex can't: a contradiction between two rules, a role that's declared but immediately undermined, a fallback that exists but is vague. This is the semantic layer.

**Second judge (model B), free.** This is the load-bearing design move. The judge abstraction is split into *"produce a judgement"* and *"call an API"*. The second judge (`ClaudeCodeJudge`) implements the first and explicitly refuses the second: it reads pre-graded JSON from the cache and reports "needs grading" on a miss. That inverts control — instead of the tool calling a second API, **the model already in the loop** (a Claude Code session, or any second model) reads each prompt against the *same rubric file* and writes its scores into the cache out of band. The result: a genuinely independent second LLM opinion with **zero marginal API cost** and real cross-model diversity (not a model agreeing with itself at temperature 0).

## 4. Why the rubric is a file, not a string in each judge

Both LLM judges load the **exact same** `grading_rubric.md`. This is non-negotiable and easy to get wrong. If judge A and judge B saw even slightly different wording, their disagreement would be measuring *the rubric difference*, not the prompt. By making the rubric a single artifact that every judge reads verbatim, the only variable left between judge A and judge B is **the model** — so disagreement isolates exactly the thing we want: model-level uncertainty about *this prompt*. The rubric file is also versioned (`RUBRIC_VERSION`) and that version is mixed into every cache key, so changing the rubric is a clean, total cache invalidation.

## 5. Confidence as a first-class output

The headline number is not the score — it's the confidence.

```python
per_dim_agreement = 1 - abs(scoreA[d] - scoreB[d]) / 5.0   # per dimension
confidence        = mean(per_dim_agreement for d in 7 LLM dims)
```

Then bucketing **gates on confidence before score**:

```python
if confidence is not None and confidence < 0.8:
    return "REVIEW"          # judges disagreed — a human must read this
# only otherwise do score thresholds (A/B/C/F) apply
```

This means PQS never tells you "this prompt is an A" when its two judges couldn't agree on it. A high score with low confidence is *more* dangerous than a low score — it's a false sense of safety — so it gets escalated, not rubber-stamped. The `per-dimension-disagreement.md` report then shows you *exactly* which dimension they split on and each judge's stated reason, so a human read is a 30-second decision, not a re-grade.

This is the part that makes PQS an *evaluation system* rather than a scoring script: it quantifies and surfaces its own uncertainty.

## 6. The cache: content-addressed, idempotent, resumable

Every judgement is persisted at:

```
cache/<judge_id>/<sha256(judge_id ∥ model ∥ rubric_version ∥ prompt_text)>.json
```

Consequences that fall out of this one choice:

- **Edit one prompt → re-grade one prompt.** Its text changes, its hash changes, every other prompt's cache still hits.
- **Resumable for free.** Rate-limited at prompt 400 of 800? Re-run the identical command — the 400 cached ones are skipped, only the rest call out. No checkpoint logic, no `--resume` flag; the cache *is* the checkpoint.
- **Rubric change → clean total invalidation.** Bump `RUBRIC_VERSION`; every key changes; the old cache is simply never read again (and stays on disk as an audit trail of how the old rubric scored).
- **Shareable.** Caches are content-addressed and machine-independent, so a teammate who checks out the repo gets the grades for free (or pays the API cost themselves if the cache is gitignored).
- **Failures are cached too.** A schema-invalid API response writes a `grades: null` record so the runner doesn't retry a structurally-broken prompt forever on every run.

The analyzer pass uses a *separate* version constant (`ANALYZER_RUBRIC_VERSION`) and cache namespace, so the cheap scoring pass and the expensive architectural pass never invalidate each other.

## 7. Robustness at the API boundary

The judge calls are forced into JSON mode (`response_format={"type":"json_object"}`) and then **validated against the exact expected shape** — every dimension present, every score an integer in `[0,5]`, `overall_concerns` a string. Invalid shape triggers a bounded retry; transient transport errors get exponential backoff; persistent failure is recorded rather than crashing the run. The validator is deliberately strict because a silently-malformed judgement would corrupt the agreement math downstream — better a recorded failure than a fake 0.

## 8. The two-pass structure (score, then analyze)

PQS separates a cheap **scoring** pass from an expensive **architectural** pass on purpose:

- **Pass 1 (`judge`/`report`)** grades all N prompts on the 8 numeric dimensions. Fast, runs across the whole library, produces the ranked triage list.
- **Pass 2 (`analyze`)** runs only when you want depth: per-prompt archetype classification, component present/missing/unnecessary inventory, a 10-category guardrail audit, and closed-vocabulary "bad smells". It dedupes by content hash so identical prompts are analyzed once, and it's primed with a regex pre-pass so the model confirms/extends known structural facts instead of rediscovering them.

You triage the whole library cheaply, then spend analyzer tokens only on the prompts pass 1 flagged.

## 9. What was deliberately left out

- **Behavioural eval.** PQS scores structure, not output correctness. Running prompts against labelled inputs is a different system with different costs; conflating them would make neither good.
- **Auto-rewriting.** PQS grades and explains; it does not edit prompts. The disagreement report is designed to make a *human's* rewrite decision fast, and keeping a human in that loop is the point.
- **A bespoke model client.** It speaks the OpenAI-compatible API so any Azure OpenAI deployment, OpenAI model, or compatible gateway works with no code change — the judge is pluggable, the rubric and cache are not.

## 10. Summary

The reusable idea here is not "LLM-as-judge". It's: **treat prompt quality as a measurement problem, measure it with independent rulers, and make the disagreement between those rulers a first-class, actionable output.** The content-addressed cache makes that affordable to run repeatedly over a large library; the free second judge makes cross-model diversity affordable at all; the single shared rubric makes the disagreement *mean* something. Everything else is plumbing in service of that one idea.
