"""
llm_judges.py — pluggable LLM judges for the Prompt Quality Score.

Two scoring judges plus one deeper analyzer:
  - OpenAIJudge      : calls an OpenAI-compatible chat endpoint (Azure OpenAI or
                       vanilla OpenAI) using env vars. JSON-mode, retried.
  - ClaudeCodeJudge  : DOES NOT call any API. It reads pre-graded JSON files
                       written by Claude Code (or any second model) into the
                       cache dir. Cache misses surface as `needs_grading=True`
                       so the orchestrator can fill the gap out of band.
  - OpenAIAnalyzer   : same endpoint, deeper architectural rubric, own cache
                       namespace and rubric version.

All judge results are persisted to a content-addressed cache keyed by
sha256(judge_id + judge_model + rubric_version + prompt_text). Re-runs after
edits only re-grade the changed prompts.

Rubric returned by each scoring judge (per prompt, one JSON object per call):
  {
    "D1_role":     {"score": 0..5, "reason": "<= 50 words"},
    "D2_clarity":  {...},
    "D3_output":   {...},
    "D4_vars":     {...},
    "D5_safety":   {...},
    "D6_fallback": {...},
    "D7_economy":  {...},
    "overall_concerns": "<= 80 words"
  }

D8 (sibling consistency) stays heuristic — it needs cross-prompt information
that a single-prompt judge call cannot see.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# Bump this whenever grading_rubric.md changes — invalidates the entire cache.
RUBRIC_VERSION = "v1.0.0"

# 7 LLM-scored dimensions (D8 stays heuristic).
LLM_DIMENSIONS = [
    "D1_role", "D2_clarity", "D3_output", "D4_vars",
    "D5_safety", "D6_fallback", "D7_economy",
]

_RUBRICS_DIR = Path(__file__).resolve().parent / "rubrics"
_RUBRIC_FILE = _RUBRICS_DIR / "grading_rubric.md"
_ANALYSIS_RUBRIC_FILE = _RUBRICS_DIR / "analysis_rubric.md"


def cache_key(prompt_text: str, judge_id: str, judge_model: str) -> str:
    """Content-addressed cache key. Stable across runs and machines."""
    h = hashlib.sha256()
    h.update(judge_id.encode())
    h.update(b"\x00")
    h.update(judge_model.encode())
    h.update(b"\x00")
    h.update(RUBRIC_VERSION.encode())
    h.update(b"\x00")
    h.update(prompt_text.encode("utf-8"))
    return h.hexdigest()


def rubric_system_prompt() -> str:
    """The instruction every scoring judge sees. Single source of truth."""
    if not _RUBRIC_FILE.is_file():
        raise FileNotFoundError(
            f"grading_rubric.md missing at {_RUBRIC_FILE}. "
            "This file is the canonical judge prompt — every judge must see "
            "identical wording for the scores to be comparable."
        )
    return _RUBRIC_FILE.read_text(encoding="utf-8")


def user_prompt_for_prompt(prompt_text: str) -> str:
    placeholders = sorted(set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", prompt_text)))
    placeholder_line = ", ".join(placeholders) if placeholders else "(none)"
    return (
        f"Placeholders used in this prompt: {placeholder_line}\n\n"
        f"<prompt_template>\n{prompt_text}\n</prompt_template>"
    )


def _validate_judge_json(obj) -> Optional[str]:
    """Return None if shape is good; otherwise return an error message."""
    if not isinstance(obj, dict):
        return f"expected dict, got {type(obj).__name__}"
    for dim in LLM_DIMENSIONS:
        if dim not in obj:
            return f"missing dimension: {dim}"
        sub = obj[dim]
        if not isinstance(sub, dict):
            return f"{dim} is not a dict"
        if "score" not in sub or "reason" not in sub:
            return f"{dim} missing score/reason"
        s = sub["score"]
        if not isinstance(s, int) or s < 0 or s > 5:
            return f"{dim}.score out of range: {s!r}"
    if "overall_concerns" not in obj or not isinstance(obj["overall_concerns"], str):
        return "missing overall_concerns string"
    return None


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------

@dataclass
class CachedJudgement:
    source: str
    key: str
    judge_id: str
    judge_model: str
    rubric_version: str
    cache_key: str
    graded_at: str
    grades: dict


def cache_path_for(cache_root: Path, judge_id: str, ck: str) -> Path:
    return cache_root / judge_id / f"{ck}.json"


def load_from_cache(cache_root: Path, judge_id: str, ck: str) -> Optional[dict]:
    p = cache_path_for(cache_root, judge_id, ck)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save_to_cache(cache_root: Path, judge_id: str, ck: str, record: dict) -> None:
    p = cache_path_for(cache_root, judge_id, ck)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")


# ---------------------------------------------------------------------------
# OpenAI-compatible judge (Azure OpenAI or vanilla OpenAI)
# ---------------------------------------------------------------------------

def _make_client(env: dict):
    """
    Build an OpenAI-compatible client.

    Azure mode (if AZURE_ENDPOINT + AZURE_OPENAI_API_KEY + AZURE_LLM are set):
        AzureOpenAI(api_key, api_version, azure_endpoint), model=deployment name.
    Vanilla OpenAI mode (if OPENAI_API_KEY is set):
        OpenAI(api_key), model=PQS_JUDGE_MODEL (default gpt-4o).

    Returns (client, model_label, deployment_or_model).
    """
    azure_endpoint = env.get("AZURE_ENDPOINT") or env.get("AZURE_OPENAI_ENDPOINT")
    azure_key = env.get("AZURE_OPENAI_API_KEY")
    azure_deployment = env.get("AZURE_LLM")
    if azure_endpoint and azure_key and azure_deployment:
        from openai import AzureOpenAI  # late import — keep module importable without the SDK
        api_version = (env.get("OPENAI_API_VERSION") or "2024-08-01-preview").strip()
        client = AzureOpenAI(api_key=azure_key, api_version=api_version, azure_endpoint=azure_endpoint)
        # cache label is the deployment name so different deployments don't collide
        return client, azure_deployment, azure_deployment

    openai_key = env.get("OPENAI_API_KEY")
    if openai_key:
        from openai import OpenAI
        model = env.get("PQS_JUDGE_MODEL", "gpt-4o")
        client = OpenAI(api_key=openai_key, base_url=env.get("OPENAI_BASE_URL") or None)
        return client, model, model

    raise RuntimeError(
        "No judge credentials found. Set either:\n"
        "  Azure:  AZURE_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_LLM [, OPENAI_API_VERSION]\n"
        "  OpenAI: OPENAI_API_KEY [, PQS_JUDGE_MODEL, OPENAI_BASE_URL]"
    )


def resolve_judge_model(env: Optional[dict] = None) -> str:
    """The cache label `_make_client` would pick, WITHOUT building a client.

    Report/archive steps need this to recompute cache keys for already-graded
    prompts. Mirror the precedence in `_make_client`: Azure deployment wins,
    else PQS_JUDGE_MODEL, else gpt-4o.
    """
    env = dict(env or os.environ)
    azure_deployment = env.get("AZURE_LLM")
    azure_ok = (env.get("AZURE_ENDPOINT") or env.get("AZURE_OPENAI_ENDPOINT")) \
        and env.get("AZURE_OPENAI_API_KEY") and azure_deployment
    if azure_ok:
        return azure_deployment
    return env.get("PQS_JUDGE_MODEL", "gpt-4o")


class OpenAIJudge:
    """Calls an OpenAI-compatible chat completion endpoint in JSON mode."""

    id = "openai-judge"

    def __init__(self, env: Optional[dict] = None):
        env = dict(env or os.environ)
        self.client, self.model, self._model_arg = _make_client(env)

    def grade(self, prompt_text: str, max_retries: int = 2) -> tuple[dict | None, str | None]:
        """Returns (parsed_grades, error_message). Exactly one is None."""
        system = rubric_system_prompt()
        user = user_prompt_for_prompt(prompt_text)

        last_err = None
        for attempt in range(max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self._model_arg,
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_tokens=900,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                content = resp.choices[0].message.content or ""
                obj = json.loads(content)
                err = _validate_judge_json(obj)
                if err is None:
                    return obj, None
                last_err = f"schema invalid: {err}"
            except json.JSONDecodeError as e:
                last_err = f"json decode: {e}"
            except Exception as e:  # transport / API errors
                last_err = f"api error: {e.__class__.__name__}: {e}"
                time.sleep(min(2 ** attempt, 10))  # exponential backoff on transients
        return None, last_err


# ---------------------------------------------------------------------------
# Analyzer — deeper architectural pass (separate rubric, separate cache)
# ---------------------------------------------------------------------------

ANALYZER_RUBRIC_VERSION = "v2.0.0"

_ANALYSIS_TOP_KEYS = {
    "prompt_archetype", "components", "guardrails", "bad_smells",
    "architectural_discrepancies", "recommendations", "scores", "overall_verdict",
}
_ANALYSIS_DIM_KEYS = {
    "D1_role", "D2_clarity", "D3_output", "D4_vars",
    "D5_safety", "D6_fallback", "D7_economy",
}


def analyzer_system_prompt() -> str:
    if not _ANALYSIS_RUBRIC_FILE.is_file():
        raise FileNotFoundError(f"analysis_rubric.md missing at {_ANALYSIS_RUBRIC_FILE}")
    return _ANALYSIS_RUBRIC_FILE.read_text(encoding="utf-8")


def _validate_analysis_json(obj) -> Optional[str]:
    if not isinstance(obj, dict):
        return f"expected dict, got {type(obj).__name__}"
    missing = _ANALYSIS_TOP_KEYS - set(obj.keys())
    if missing:
        return f"missing top-level keys: {sorted(missing)}"
    for k in ("components", "guardrails"):
        if not isinstance(obj[k], dict):
            return f"{k} is not a dict"
    if not isinstance(obj["bad_smells"], list):
        return "bad_smells is not a list"
    if not isinstance(obj["recommendations"], list):
        return "recommendations is not a list"
    scores = obj["scores"]
    if not isinstance(scores, dict):
        return "scores is not a dict"
    smissing = _ANALYSIS_DIM_KEYS - set(scores.keys())
    if smissing:
        return f"scores missing dims: {sorted(smissing)}"
    for d, v in scores.items():
        if not isinstance(v, int) or v < 0 or v > 5:
            return f"scores.{d} out of range: {v!r}"
    if not isinstance(obj["overall_verdict"], str):
        return "overall_verdict not a string"
    return None


def analyzer_user_message(prompt_text: str, prior_findings: dict | None = None) -> str:
    placeholders = sorted(set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", prompt_text)))
    placeholder_line = ", ".join(placeholders) if placeholders else "(none)"
    parts = [f"Placeholders used in this prompt: {placeholder_line}", ""]
    if prior_findings:
        parts.append("<prior_findings>")
        parts.append(json.dumps(prior_findings, ensure_ascii=False, indent=2))
        parts.append("</prior_findings>")
        parts.append("")
    parts.append("<prompt_template>")
    parts.append(prompt_text)
    parts.append("</prompt_template>")
    return "\n".join(parts)


class OpenAIAnalyzer:
    """Same endpoint as OpenAIJudge, but uses analysis_rubric.md and a different cache namespace."""

    id = "openai-analyzer"

    def __init__(self, env: Optional[dict] = None):
        env = dict(env or os.environ)
        self.client, self.model, self._model_arg = _make_client(env)

    def analyze(self, prompt_text: str, prior_findings: dict | None = None,
                max_retries: int = 2) -> tuple[dict | None, str | None]:
        system = analyzer_system_prompt()
        user = analyzer_user_message(prompt_text, prior_findings)
        last_err = None
        for attempt in range(max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self._model_arg,
                    response_format={"type": "json_object"},
                    temperature=0.1,
                    max_tokens=2200,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                )
                content = resp.choices[0].message.content or ""
                obj = json.loads(content)
                err = _validate_analysis_json(obj)
                if err is None:
                    return obj, None
                last_err = f"schema invalid: {err}"
            except json.JSONDecodeError as e:
                last_err = f"json decode: {e}"
            except Exception as e:
                last_err = f"api error: {e.__class__.__name__}: {e}"
                time.sleep(min(2 ** attempt, 10))
        return None, last_err


def analyzer_cache_key(prompt_text: str, judge_id: str, judge_model: str) -> str:
    """Cache key for the analyzer pass — uses ANALYZER_RUBRIC_VERSION so the v1 cache is untouched."""
    h = hashlib.sha256()
    h.update(judge_id.encode())
    h.update(b"\x00")
    h.update(judge_model.encode())
    h.update(b"\x00")
    h.update(ANALYZER_RUBRIC_VERSION.encode())
    h.update(b"\x00")
    h.update(prompt_text.encode("utf-8"))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Claude-Code judge (read-only — filled by a second model out of band)
# ---------------------------------------------------------------------------

class ClaudeCodeJudge:
    """
    Does NOT call any API. Reads pre-graded JSON from the cache. If the cache
    entry is missing, the orchestrator knows to have a second model (e.g. the
    current Claude Code session) grade it and write the result.

    This is what makes the second judge free: the model reading these
    instructions IS the judge, so no separate API key is required.
    """

    id = "claude-code"

    def __init__(self, model_label: str = "claude-opus"):
        self.model = model_label

    def grade(self, prompt_text: str, max_retries: int = 0) -> tuple[dict | None, str | None]:
        # Always "needs_grading" — the real grading happens out of band.
        return None, "needs_grading_via_second_model"


# ---------------------------------------------------------------------------
# Public registry
# ---------------------------------------------------------------------------

JUDGES = {
    "openai": OpenAIJudge,
    "claude": ClaudeCodeJudge,
}
