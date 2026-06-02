# Prompt Quality Score (PQS)

**Static, multi-judge quality scoring for a *library* of LLM prompt templates — with inter-judge agreement turned into a per-prompt confidence signal.**

Most prompt "evals" answer *did this one prompt produce a good output on this one input?* PQS answers a different, neglected question:

> You have 50, 500, or 5,000 prompt templates wired into a production app. **Which ones are structurally unsafe, ambiguous, or rotting — and which findings can you trust?**

PQS reads a directory of prompt templates and grades each one against an 8-dimension rubric using **three independent judges**, then quantifies how much the judges *agreed* so you know which scores to trust and which to read yourself.

```
prompts-readable/         →   pqs heuristic   →   pqs judge   →   (2nd judge)   →   pqs report
  support/                    (free, instant)     (API)            (free)            REPORT.md
  rag/                         D1..D8 regex        LLM judge A      LLM judge B       + confidence
  classifier/                                                                         + buckets
```

---

## Why three judges

| Judge | Cost | Catches | Blind to |
|---|---|---|---|
| **Heuristic** (regex) | Free, instant | unbalanced braces, bare user-input interpolation, casing drift, byte-identical sibling drift, bloat | meaning, contradictions, archetype mismatch |
| **API judge** (Azure OpenAI / OpenAI) | API cost | semantic clarity, missing fallbacks, weak role anchoring | its own systematic biases |
| **Second judge** (a different model — e.g. the Claude Code session) | Free* | the same dimensions, *independently* | — |

\* The second judge makes **no API calls**. A second model reads each prompt against the *same rubric file* and writes its scores into the cache. That gives you a second independent LLM opinion without a second API bill.

**The key idea:** when two independent LLM judges read the same rubric and *disagree* on a prompt, that disagreement is signal. PQS turns per-dimension agreement into a `confidence` value, and any prompt whose judges disagree enough drops into a **REVIEW** bucket — those are the prompts a human should actually read.

```
per_dim_agreement  = 1 − |scoreA − scoreB| / 5
confidence         = mean(per_dim_agreement over the 7 LLM dimensions)
final_pqs          = 0.25 · heuristic  +  0.75 · mean(judgeA, judgeB)
```

---

## The 8 dimensions (PQS rubric v1.0.0)

| Dim | Name | What it checks | Weight |
|---|---|---|---:|
| D1 | Role & scope | role + domain + refusal boundary anchored | 10 |
| D2 | Clarity | unambiguous, ordered, non-contradictory | 15 |
| D3 | Output shape | format locked / machine-checkable | 15 |
| D4 | Variable hygiene | balanced braces, consistent casing | 10 |
| D5 | **User-input safety** | untrusted vars fenced in `<tag>{var}</tag>` | 10 |
| D6 | Fallback handling | "if unknown, respond exactly Y" | 10 |
| D7 | Token economy | dense, no filler | 10 |
| D8 | Sibling consistency | drift across copies of the same prompt key | 20 |

D5 (prompt-injection surface) and D8 (copy-paste drift across a library) are the two dimensions a single-prompt review almost never catches — and the two that bite hardest at scale.

---

## Install

```bash
git clone https://github.com/muasif80/prompt-quality-score.git
cd prompt-quality-score
pip install -e ".[openai]"     # or: pip install -e .   (heuristic + 2nd judge only, zero deps)
```

Python 3.10+. The heuristic and second-judge phases have **no dependencies**; only the API judge needs `openai` + `python-dotenv`.

## Quick start (runs on the bundled examples)

```bash
cd examples

# 1. Inventory — what are we grading?
pqs inventory --mirror prompts-readable

# 2. Heuristic — free, instant, no API
pqs heuristic --mirror prompts-readable

# 3. API judge — needs creds (see below). Sanity-check 2 first.
pqs judge --check
pqs judge --mirror prompts-readable --sample 2
pqs judge --mirror prompts-readable

# 4. Second judge — print the work list; a 2nd model grades into the cache
pqs claude --plan --mirror prompts-readable
#   ... grade each prompt against pqs/rubrics/grading_rubric.md, write JSON to
#       output/llm-scores/cache/claude-code/<sha>.json  ...
pqs claude --check-coverage --mirror prompts-readable

# 5. Merge → ranked report with confidence + buckets
pqs report --mirror prompts-readable
pqs archive --mirror prompts-readable      # human-browsable per-prompt JSON + INDEX.md
```

Want only a free run? `heuristic` + the second judge alone already produce a ranked report — skip step 3.

## Credentials (API judge only)

PQS auto-detects either backend from env or a project `.env`:

```ini
# Azure OpenAI
AZURE_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_API_KEY=...
AZURE_LLM=<your gpt-4o deployment name>
OPENAI_API_VERSION=2024-08-01-preview      # must be >= 2024-08-01-preview for JSON mode

# — or — vanilla OpenAI
OPENAI_API_KEY=...
PQS_JUDGE_MODEL=gpt-4o                      # optional, defaults to gpt-4o
```

No Anthropic key is required for the second judge — that judge *is* whatever second model you point at the cache.

---

## Input shape

One `.txt` file per prompt template, grouped by source folder. The folder is the prompt's "namespace" (e.g. team, product, or feature area):

```
prompts-readable/
  support/
    TICKET_ROUTER.txt
    REPLY_DRAFTER.txt
  rag/
    QA_WITH_CONTEXT.txt
  classifier/
    SENTIMENT.txt
    INTENT.txt
```

If your prompts live as escaped strings inside JSON/YAML config, expand them to this mirror first (one file per template). D8 (sibling consistency) compares files that share a `key` across different source folders — that's how it catches a prompt that was copy-pasted into three products and then edited in only two.

---

## What you get

- **`REPORT.md`** — every prompt ranked: `heuristic · API · 2nd-judge · final_pqs · confidence · bucket`
- **`per-dimension-disagreement.md`** — exactly where the two judges fought, with each one's reason. The highest-value page in the run.
- **`summary.md`** — bucket histogram + per-source roll-up.
- **`by-prompt/<source>/<key>.json`** — full combined verdict per prompt, browsable.

Buckets: **A** (≥85, conf ≥0.8) · **B** (≥70, conf ≥0.8) · **C** (≥50) · **F** (<50) · **REVIEW** (any score where confidence <0.8 → a human reads it).

### Optional second pass: architectural analysis

`pqs analyze` runs a deeper, more expensive per-prompt review against [`analysis_rubric.md`](pqs/rubrics/analysis_rubric.md): it classifies each prompt's **archetype** (router / rag / classifier / …), enumerates components **present / missing / unnecessary**, audits 10 **guardrail** categories, and flags **bad smells** from a closed vocabulary (`bare_user_input`, `no_fallback`, `contradictory_rules`, …). `pqs analyze-report` renders it into a ranked, browsable tree. A regex pre-pass feeds the LLM confirmed structural findings so it spends its tokens on the semantic problems regex can't see.

---

## Design notes

A few decisions worth calling out — the full rationale is in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md):

- **Content-addressed cache.** Every judgement is keyed by `sha256(judge_id + model + rubric_version + prompt_text)`. Editing one prompt re-grades only that prompt; bumping the rubric version invalidates everything cleanly. Runs are idempotent and resumable — rate-limited halfway through 800 prompts? Re-run; only the un-cached ones call out.
- **One rubric file, every judge.** Both LLM judges read the *same* `grading_rubric.md`. If their wording diverged, "disagreement" would be measuring the rubric, not the prompt. The single source of truth is what makes inter-judge agreement meaningful.
- **The free second judge.** Decoupling "produce a judgement" from "call an API" is what lets the model already in the loop (Claude Code, or any second model) serve as judge B for zero marginal cost — and gives you genuine cross-model diversity instead of self-agreement.
- **No baked-in identifiers.** Cross-namespace name-leak detection is opt-in via a local `pqs.namespaces.json` (gitignored). Nothing about any specific org ships in the tool.

---

## Scope

PQS is the **static** half of prompt evaluation — it grades structure by *reading* the template. It does **not** run prompts against labelled inputs and check outputs; that behavioural half needs test sets and is a separate workflow. PQS is what you run across a whole library to find the prompts worth that deeper attention first.

## Use as a Claude Code skill

This repo also ships as a [Claude Code](https://claude.com/claude-code) skill ([`SKILL.md`](SKILL.md)) — drop it in `~/.claude/skills/` and say *"score the prompts in this project"* to have Claude drive the whole pipeline (including acting as the free second judge) interactively.

## License

MIT — see [LICENSE](LICENSE).
