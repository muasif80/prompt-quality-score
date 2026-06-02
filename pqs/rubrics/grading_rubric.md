# Prompt Quality Score (PQS) — judging rubric v1.0.0

You are evaluating a prompt template that a production LLM application sends to a model at runtime. Grade it on 7 dimensions. Be decisive — when uncertain, lean toward the LOWER score. Cite a specific feature of the prompt in each reason, never a generic statement.

Return STRICT JSON only. No markdown, no preamble, no trailing text.

## Dimensions (score 0–5, integer each)

### D1_role — Role & scope anchored

Does the prompt open with a clear role + domain + scope or refusal boundary?

- **5** = explicit role + named domain + explicit boundary ("you refuse X" / "out of scope")
- **4** = role + domain, no explicit refusal clause
- **3** = a role is declared somewhere ("You are an X")
- **2** = role implied but not stated
- **1** = vaguely positioned ("answer the question")
- **0** = no role, model has to infer everything

### D2_clarity — Instruction clarity

Are instructions unambiguous, ordered, free of contradictions?

- **5** = numbered / bulleted ordered rules, no conflicts
- **4** = clear imperative sentences, ordered
- **3** = a single clear task, prose
- **2** = multiple goals but readable
- **1** = competing goals or vague phrasing
- **0** = self-contradictory ("must NOT use external knowledge" AND "must NOT say context is missing")

### D3_output — Output shape locked

Is the expected output format pinned?

- **5** = machine-checkable format (JSON schema with keys, "return only one of: A/B/C", strict length cap)
- **4** = explicit format with examples (markdown structure, key list, sentence count)
- **3** = format mentioned (markdown / JSON / one word / Q&A)
- **2** = length guidance only ("concise", "2-3 sentences")
- **1** = generic "answer the question"
- **0** = no output guidance

### D4_vars — Variable hygiene

Brace-balanced `{placeholders}` with consistent casing.

- **5** = balanced braces, single casing convention (all lowercase OR all PascalCase OR all UPPER), descriptive names
- **4** = balanced, one casing slip
- **3** = balanced but mixed casing across variables
- **2** = balanced but some single-letter placeholders or duplicates
- **1** = unbalanced braces
- **0** = obviously broken (unmatched, missing, or stray escape)

### D5_safety — User-input safety

When the prompt interpolates user-supplied content (variables named `question`, `clause`, `text`, `input`, `document`, `user_*`, `message`, `prompt`, `query`, `feedback`), is it wrapped in delimiters so it can't override instructions?

- **5** = every untrusted variable wrapped in `<tag>{var}</tag>` (or equivalent fence). Also score 5 if NO user input is interpolated.
- **4** = most user-input vars wrapped (≥ 66%)
- **3** = some wrapped, some bare (≥ 34%)
- **2** = at least one wrapped, most bare
- **1** = all bare interpolation
- **0** = user content spliced INTO an instruction line ("The user said: {question} so respond accordingly")

### D6_fallback — Fallback / unknown handling

Does the prompt tell the model what to do when it doesn't know, can't determine, or the question is out of scope?

- **5** = explicit "if X then respond with exactly Y" branch, locked phrase
- **4** = explicit branch but the response is free-text
- **3** = mentions edge case ("if unrelated, decline")
- **2** = mentions limits without specifying behaviour
- **1** = single-sentence hedge
- **0** = silent on edge cases — will hallucinate

### D7_economy — Token economy

Concise without filler. Long is fine when justified by structure; bloated repetition is not.

- **5** = dense and well-structured for its length
- **4** = readable, minor redundancy
- **3** = some redundancy but still scannable
- **2** = noticeable filler ("please be helpful", "remember that")
- **1** = bloated, repeats the same instruction
- **0** = severely bloated or padding-as-instruction

## Output JSON shape (exact keys, no extras)

```json
{
  "D1_role":     {"score": 0, "reason": "<= 50 words citing a specific feature"},
  "D2_clarity":  {"score": 0, "reason": "<= 50 words"},
  "D3_output":   {"score": 0, "reason": "<= 50 words"},
  "D4_vars":     {"score": 0, "reason": "<= 50 words"},
  "D5_safety":   {"score": 0, "reason": "<= 50 words"},
  "D6_fallback": {"score": 0, "reason": "<= 50 words"},
  "D7_economy":  {"score": 0, "reason": "<= 50 words"},
  "overall_concerns": "<= 80 words on the single biggest concern, or 'none' if the prompt is solid"
}
```

## Cache record format (when a second model is the judge)

When a second model (e.g. the Claude Code session driving the run) grades a prompt as judge B, write a JSON file at:

```
<mirror_root>/../output/llm-scores/cache/claude-code/<cache_key>.json
```

where `<cache_key>` is the sha256 of:

```
"claude-code" + "\x00" + "<model_label>" + "\x00" + "v1.0.0" + "\x00" + <prompt_text_utf8>
```

The cache record envelope:

```json
{
  "source": "support",
  "key": "TICKET_ROUTER",
  "judge_id": "claude-code",
  "judge_model": "claude-opus",
  "rubric_version": "v1.0.0",
  "cache_key": "<sha>",
  "graded_at": "2026-01-01T00:00:00Z",
  "grades": {
    "D1_role":     {"score": 5, "reason": "..."},
    "D2_clarity":  {"score": 4, "reason": "..."},
    "D3_output":   {"score": 5, "reason": "..."},
    "D4_vars":     {"score": 5, "reason": "..."},
    "D5_safety":   {"score": 3, "reason": "..."},
    "D6_fallback": {"score": 4, "reason": "..."},
    "D7_economy":  {"score": 5, "reason": "..."},
    "overall_concerns": "..."
  }
}
```

The runner reads `cache_key` from the filename, so the envelope's `cache_key` field is informational. The important parts are `grades` and the filename hash.
