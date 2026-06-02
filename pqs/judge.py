"""
judge.py — entry point / CLI for Prompt Quality Score (PQS).

Subcommands:
  inventory   --mirror <path>                       count prompts; pause-ready output
  heuristic   --mirror <path>                       deterministic regex score; writes heuristic.csv
  judge       --check                               print "OK <model>" or "MISSING: ..."
  judge       --mirror <path> [--sample N]          run the API judge (cached, resumable)
  claude      --plan --mirror <path>                list prompts needing the second (free) judge
  claude      --check-coverage --mirror <path>      report coverage % for the second judge
  report      --mirror <path>                       merge all caches into REPORT.md + CSV
  archive     --mirror <path>                       human-browsable by-prompt/<source>/<key>.json
  analyze     --mirror <path> [--sample N]          deeper architectural pass (own rubric/cache)
  analyze-report --mirror <path>                    render analysis cache into MD pages + INDEX

Outputs (relative to the mirror's parent):
  output/llm-scores/
    heuristic.csv
    cache/<judge_id>/<sha>.json
    runs/<timestamp>/REPORT.md
    runs/<timestamp>/REPORT.csv
    runs/<timestamp>/per-dimension-disagreement.md
    runs/<timestamp>/summary.md
    runs/latest/

The second judge ("claude") deliberately makes NO API calls: a second model
(e.g. the Claude Code session driving this) reads each prompt against the same
rubric and writes JSON into the cache. Inter-judge agreement on the 7 shared
dimensions becomes a per-prompt confidence score.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

from .llm_judges import (
    OpenAIJudge,
    OpenAIAnalyzer,
    ClaudeCodeJudge,
    RUBRIC_VERSION,
    ANALYZER_RUBRIC_VERSION,
    LLM_DIMENSIONS,
    cache_key,
    analyzer_cache_key,
    load_from_cache,
    save_to_cache,
    resolve_judge_model,
)

RUBRIC_FILE = Path(__file__).resolve().parent / "rubrics" / "grading_rubric.md"


# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

def resolve_mirror(path_str: str | None) -> Path:
    candidates = []
    if path_str:
        candidates.append(Path(path_str))
    cwd = Path.cwd()
    candidates.append(cwd / "prompts-readable")
    candidates.append(cwd / "prompts-experiment" / "readable")
    for c in candidates:
        if c.is_dir():
            return c.resolve()
    raise SystemExit(
        f"No readable mirror found. Tried: {[str(c) for c in candidates]}\n"
        "Pass --mirror <path> explicitly."
    )


def output_root(mirror: Path) -> Path:
    return (mirror.parent / "output" / "llm-scores").resolve()


def cache_dir(mirror: Path) -> Path:
    return output_root(mirror) / "cache"


def runs_dir(mirror: Path) -> Path:
    return output_root(mirror) / "runs"


def iter_prompts(mirror: Path):
    """Yield (category, source, key, text). Includes _backup/* as 'backup'."""
    for sub in sorted(mirror.iterdir()):
        if not sub.is_dir() or sub.name.startswith("_"):
            continue
        for p in sorted(sub.glob("*.txt")):
            if p.name in {"_order.txt", "_INDEX.md"}:
                continue
            yield ("active", sub.name, p.stem, p.read_text(encoding="utf-8"))
    backup_root = mirror / "_backup"
    if backup_root.is_dir():
        for sub in sorted(backup_root.iterdir()):
            if not sub.is_dir():
                continue
            for p in sorted(sub.glob("*.txt")):
                if p.name in {"_order.txt", "_INDEX.md"}:
                    continue
                yield ("backup", f"_backup/{sub.name}", p.stem, p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Optional namespace config (generic replacement for hardcoded client tokens)
# ---------------------------------------------------------------------------

def _load_namespaces(mirror: Path) -> dict:
    """
    Optional cross-namespace name-leak detection.

    If a `pqs.namespaces.json` sits next to the mirror (or in cwd), it maps a
    namespace label to a list of identifier tokens that should NOT appear in a
    DIFFERENT namespace's prompts. Example:

        { "team_a": ["acme", "acme-corp"], "team_b": ["globex"] }

    A prompt under source `team_a/...` that mentions "globex" is then flagged
    as a `cross_namespace_name` smell. Ships empty by default (feature dormant)
    so no identifiers are baked into the tool.
    """
    for cand in (mirror.parent / "pqs.namespaces.json", Path.cwd() / "pqs.namespaces.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return {k: [t.lower() for t in v] for k, v in data.items() if isinstance(v, list)}
            except (json.JSONDecodeError, OSError):
                return {}
    return {}


# ---------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------

def cmd_inventory(args) -> int:
    mirror = resolve_mirror(args.mirror)
    rows = list(iter_prompts(mirror))
    if not rows:
        print(f"No prompts found under {mirror}")
        return 1
    by_source: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for category, source, key, text in rows:
        by_source[source].append((key, len(text)))

    total_chars = sum(len(t) for _, _, _, t in rows)
    print(f"Mirror: {mirror}")
    print(f"Total prompts: {len(rows)}  ({total_chars:,} chars)")
    print()
    print(f"{'source':<32} {'n':>4} {'mean_len':>9} {'max_len':>8}")
    for src in sorted(by_source):
        lens = [n for _, n in by_source[src]]
        print(f"{src:<32} {len(lens):>4} {sum(lens)//len(lens):>9} {max(lens):>8}")
    return 0


# ---------------------------------------------------------------------------
# Heuristic
# ---------------------------------------------------------------------------

_DIM_WEIGHTS = {
    "D1_role":      10,
    "D2_clarity":   15,
    "D3_output":    15,
    "D4_vars":      10,
    "D5_safety":    10,
    "D6_fallback":  10,
    "D7_economy":   10,
    "D8_siblings":  20,
}

_USER_INPUT_VARS = {
    "question", "input", "query", "clause", "text", "document",
    "user_question", "user_input", "user_query", "user_message",
    "prompt", "message", "feedback",
}
_PLACEHOLDER_RE = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")

# Generic domain words used only to detect whether a role line is anchored to a
# domain. Extend freely for your own vertical — these are illustrative, not
# exhaustive, and carry no client-specific meaning.
_DOMAIN_WORDS = (
    "audit", "compliance", "legal", "medical", "clinical", "finance", "financial",
    "security", "cybersecurity", "governance", "risk", "support", "customer",
    "sql", "database", "data", "marketing", "sales", "hr", "engineering",
    "research", "policy", "insurance", "tax", "accounting",
)


def _h_role(t):
    h = t[:300].lower()
    yu = bool(re.search(r"\byou are\b", h))
    role = bool(re.search(r"\b(expert|assistant|analyst|classifier|specialist|reviewer|judge|agent|bot)\b", h))
    dom = bool(re.search(r"\b(" + "|".join(_DOMAIN_WORDS) + r")\b", h))
    if yu and role and dom: return 5
    if yu and (role or dom): return 4
    if yu: return 3
    if role or dom: return 2
    return 0


def _h_clarity(t):
    bullets = len(re.findall(r"(?m)^[\s]*[-*]\s+", t))
    numbered = len(re.findall(r"(?m)^[\s]*\d+\.\s+", t))
    s = bullets + numbered
    paras = [p for p in t.split("\n\n") if p.strip()]
    avg = sum(len(p) for p in paras) / max(1, len(paras))
    contradiction = 0
    if re.search(r"\bnever\b", t, re.I) and re.search(r"\bmust\b", t, re.I) and re.search(r"\bnot\b", t, re.I):
        contradiction = 1
    score = 3 + (1 if s >= 5 else 0) + (1 if s >= 10 else 0)
    if avg > 600: score -= 1
    if len(t) > 6000 and s < 4: score -= 1
    score -= contradiction
    return max(0, min(5, score))


def _h_output(t):
    body = t.lower(); tail = t[-400:].lower()
    s = 0
    if re.search(r"\b(return only|respond with exactly|reply with exactly)\b", body): s += 2
    if re.search(r"\bjson\b", body) and re.search(r"\{[^{}]*\}", t): s += 1
    if re.search(r"\bmarkdown\b", body): s += 1
    if re.search(r"(?i)\b(format|output|response)\s*[:\-]", body): s += 1
    if re.search(r"(?i)\b(one\s+(word|sentence|line)|do not include|no explanation|no markdown)\b", body): s += 1
    if re.search(r"^(answer:|classification:|sql query:|response:)", tail, re.M | re.I): s += 1
    if re.search(r"^\s*\{\s*\"", t, re.M): s += 1
    return max(0, min(5, s))


def _h_vars(t):
    if t.count("{") != t.count("}"): return 0
    ph = _PLACEHOLDER_RE.findall(t)
    if not ph: return 4
    u = set(ph)
    lowers = sum(1 for v in u if v.islower())
    uppers = sum(1 for v in u if v.isupper())
    mixed = sum(1 for v in u if not v.islower() and not v.isupper())
    buckets = sum(1 for n in (lowers, uppers, mixed) if n > 0)
    score = 5 - (2 if buckets >= 3 else 1 if buckets == 2 else 0)
    if any(len(v) <= 1 for v in u): score -= 1
    return max(0, min(5, score))


def _h_safety(t):
    ph = _PLACEHOLDER_RE.findall(t)
    user_vars = [v for v in ph if v.lower() in _USER_INPUT_VARS]
    if not user_vars: return 5
    wrapped = 0
    for v in user_vars:
        pat = re.compile(r"<\s*[\w_]+\s*>\s*\{" + re.escape(v) + r"\}\s*<\s*/\s*[\w_]+\s*>")
        if pat.search(t): wrapped += 1
    if wrapped == len(user_vars): return 5
    r = wrapped / len(user_vars)
    if r >= 0.66: return 4
    if r >= 0.34: return 3
    if wrapped > 0: return 2
    return 1


def _h_fallback(t):
    body = t.lower(); s = 0
    pats = [
        r"\bif\b[^.]{0,60}\b(unrelated|out[- ]of[- ]scope|cannot determine|cannot find|don't know|do not know|no context|not available|unclear)\b",
        r"\brespond with exactly\b",
        r"\bif (the )?(question|user|context|information)\b[^.]{0,80}\bnot\b",
        r"\bi (am|'m)? ?(sorry|unable|cannot)\b",
    ]
    for p in pats:
        if re.search(p, body): s += 1
    return max(0, min(5, s + 1)) if s else 0


def _h_economy(t):
    n = len(t)
    if n < 60: return 1
    if n < 400: return 5
    if n < 1500: return 4
    if n < 3500: return 3
    if n < 6000: return 2
    if n < 10000: return 1
    return 0


def _siblings_index(all_prompts):
    by_key = defaultdict(dict)
    for (source, key), text in all_prompts.items():
        by_key[key][source] = text
    return by_key


def _h_siblings(source, key, text, by_key):
    sibs = by_key.get(key, {})
    other = {s: t for s, t in sibs.items() if s != source}
    if not other: return 5, "unique"
    th = hashlib.sha256(text.encode()).hexdigest()
    ohash = {s: hashlib.sha256(t.encode()).hexdigest() for s, t in other.items()}
    identical = [s for s, h in ohash.items() if h == th]
    if identical:
        return 1, f"byte-identical to {len(identical)} sibling(s): {', '.join(sorted(identical)[:3])}"
    lens = [len(t) for t in other.values()] + [len(text)]
    spread = max(lens) - min(lens)
    if spread < 200: return 4, f"{len(other)} sibling(s), similar length"
    if spread < 1000: return 3, f"{len(other)} sibling(s), some drift"
    return 2, f"{len(other)} sibling(s), wide drift (Δlen={spread})"


def cmd_heuristic(args) -> int:
    mirror = resolve_mirror(args.mirror)
    rows = list(iter_prompts(mirror))
    all_prompts = {(src, key): text for _, src, key, text in rows}
    by_key = _siblings_index(all_prompts)

    out_root = output_root(mirror)
    out_root.mkdir(parents=True, exist_ok=True)
    csv_path = out_root / "heuristic.csv"

    fieldnames = ["category", "source", "key", "length",
                  "D1_role", "D2_clarity", "D3_output", "D4_vars",
                  "D5_safety", "D6_fallback", "D7_economy", "D8_siblings",
                  "score", "sibling_note"]
    scored = []
    for category, src, key, text in rows:
        sib_score, sib_note = _h_siblings(src, key, text, by_key)
        dims = {
            "D1_role": _h_role(text),
            "D2_clarity": _h_clarity(text),
            "D3_output": _h_output(text),
            "D4_vars": _h_vars(text),
            "D5_safety": _h_safety(text),
            "D6_fallback": _h_fallback(text),
            "D7_economy": _h_economy(text),
            "D8_siblings": sib_score,
        }
        total = sum(dims[d] * _DIM_WEIGHTS[d] / 5 for d in dims)
        scored.append({
            "category": category, "source": src, "key": key, "length": len(text),
            **dims, "score": round(total, 1), "sibling_note": sib_note,
        })

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in scored:
            w.writerow(r)

    scored.sort(key=lambda r: -r["score"])
    mean = sum(r["score"] for r in scored) / len(scored)
    print(f"Heuristic: scored {len(scored)} prompts. Mean = {mean:.1f}.")
    print(f"Wrote {csv_path}")
    print()
    print("Top 5:")
    for r in scored[:5]:
        print(f"  {r['score']:>5.1f}  {r['source']}/{r['key']}")
    print("Bottom 5:")
    for r in scored[-5:]:
        print(f"  {r['score']:>5.1f}  {r['source']}/{r['key']}")
    return 0


# ---------------------------------------------------------------------------
# API judge (check + sample + full run)
# ---------------------------------------------------------------------------

def _load_env(mirror: Path | None):
    """Best-effort .env loading. Looks up from cwd then up the mirror's tree."""
    try:
        from dotenv import load_dotenv  # type: ignore
    except ImportError:
        return
    candidates = [Path.cwd() / ".env"]
    if mirror is not None:
        candidates += [
            mirror.parent.parent / ".env",
            mirror.parent.parent.parent / ".env",
            mirror.parent.parent.parent.parent / ".env",
        ]
    for candidate in candidates:
        if candidate.is_file():
            load_dotenv(candidate, override=False)
            return


def cmd_judge(args) -> int:
    mirror = resolve_mirror(args.mirror) if args.mirror else None
    _load_env(mirror)

    if args.check:
        try:
            model = resolve_judge_model()
            # Confirm at least one full credential set is present.
            azure_ok = (os.environ.get("AZURE_ENDPOINT") or os.environ.get("AZURE_OPENAI_ENDPOINT")) \
                and os.environ.get("AZURE_OPENAI_API_KEY") and os.environ.get("AZURE_LLM")
            if not azure_ok and not os.environ.get("OPENAI_API_KEY"):
                print("MISSING: set AZURE_ENDPOINT+AZURE_OPENAI_API_KEY+AZURE_LLM, or OPENAI_API_KEY")
                return 1
            print(f"OK {model}")
            return 0
        except Exception as e:
            print(f"MISSING: {e}")
            return 1

    if mirror is None:
        print("--mirror required for the judge run")
        return 1

    judge = OpenAIJudge()
    rows = list(iter_prompts(mirror))
    if args.sample:
        rows = rows[:args.sample]

    cache_root = cache_dir(mirror)
    cache_root.mkdir(parents=True, exist_ok=True)

    graded = cached = failed = 0
    fail_log = []
    started = dt.datetime.now()
    for i, (category, src, key, text) in enumerate(rows, 1):
        ck = cache_key(text, judge.id, judge.model)
        if load_from_cache(cache_root, judge.id, ck):
            cached += 1
            if i % 50 == 0:
                print(f"  [{i}/{len(rows)}] cached={cached} graded={graded} failed={failed}")
            continue

        grades, err = judge.grade(text)
        if grades is None:
            failed += 1
            fail_log.append((src, key, err))
            print(f"  FAIL {src}/{key}: {err}")
            # write a null record so we don't re-call forever
            save_to_cache(cache_root, judge.id, ck, {
                "source": src, "key": key, "judge_id": judge.id,
                "judge_model": judge.model, "rubric_version": RUBRIC_VERSION,
                "cache_key": ck,
                "graded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
                "grades": None, "error": err,
            })
            continue

        save_to_cache(cache_root, judge.id, ck, {
            "source": src, "key": key, "judge_id": judge.id,
            "judge_model": judge.model, "rubric_version": RUBRIC_VERSION,
            "cache_key": ck,
            "graded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "grades": grades,
        })
        graded += 1
        if i % 25 == 0 or i == len(rows):
            elapsed = (dt.datetime.now() - started).total_seconds()
            rate = graded / max(1, elapsed) * 60
            print(f"  [{i}/{len(rows)}] cached={cached} graded={graded} failed={failed}  rate={rate:.1f}/min")

    print()
    print(f"Judge run complete: {graded} newly graded, {cached} cache hits, {failed} failed.")
    if fail_log:
        print("Failures:")
        for src, key, err in fail_log[:20]:
            print(f"  {src}/{key}: {err}")
    return 0


# ---------------------------------------------------------------------------
# Second judge (plan + check-coverage)
# ---------------------------------------------------------------------------

CLAUDE_JUDGE_ID = ClaudeCodeJudge.id
CLAUDE_JUDGE_MODEL = ClaudeCodeJudge().model


def cmd_claude(args) -> int:
    mirror = resolve_mirror(args.mirror)
    cache_root = cache_dir(mirror)
    cache_root.mkdir(parents=True, exist_ok=True)

    rows = list(iter_prompts(mirror))
    to_grade = []
    graded_count = 0
    for category, src, key, text in rows:
        ck = cache_key(text, CLAUDE_JUDGE_ID, CLAUDE_JUDGE_MODEL)
        rec = load_from_cache(cache_root, CLAUDE_JUDGE_ID, ck)
        if rec and rec.get("grades"):
            graded_count += 1
        else:
            to_grade.append((src, key, ck, text))

    if args.check_coverage:
        total = len(rows)
        pct = graded_count / total * 100 if total else 0
        print(f"Second-judge coverage: {graded_count}/{total} ({pct:.1f}%)")
        if to_grade:
            print(f"Still need grading: {len(to_grade)}")
            for src, key, ck, _ in to_grade[:10]:
                print(f"  {src}/{key}  sha={ck[:12]}")
            if len(to_grade) > 10:
                print(f"  ... and {len(to_grade) - 10} more")
        return 0 if not to_grade else 1

    if args.plan:
        batch_size = args.batch_size or 25
        print(f"# Second-judge grading plan — {len(to_grade)} prompts need grading")
        print(f"# Rubric: {RUBRIC_FILE}")
        print(f"# Cache dir: {cache_root / CLAUDE_JUDGE_ID}")
        print(f"# Batch size: {batch_size}")
        print()
        for batch_idx in range(0, len(to_grade), batch_size):
            batch = to_grade[batch_idx:batch_idx + batch_size]
            print(f"## batch-{batch_idx // batch_size + 1} ({len(batch)} prompts)")
            for src, key, ck, _ in batch:
                rel = (mirror / src / f"{key}.txt").resolve() if not src.startswith("_backup/") \
                      else (mirror / "_backup" / src.removeprefix("_backup/") / f"{key}.txt").resolve()
                print(f"- {src}/{key}  sha={ck}  path={rel}")
            print()
        return 0

    print("Use --plan or --check-coverage")
    return 1


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _bucket(score: float, confidence: float | None) -> str:
    if confidence is not None and confidence < 0.8:
        return "REVIEW"
    if score >= 85: return "A"
    if score >= 70: return "B"
    if score >= 50: return "C"
    return "F"


def cmd_report(args) -> int:
    mirror = resolve_mirror(args.mirror)
    out_root = output_root(mirror)
    cache_root = cache_dir(mirror)
    _load_env(mirror)
    judge_model = resolve_judge_model()

    heuristic_csv = out_root / "heuristic.csv"
    if not heuristic_csv.is_file():
        print(f"Run `pqs heuristic --mirror {args.mirror or '<path>'}` first.")
        return 1
    heuristic_by_ident: dict[tuple[str, str], dict] = {}
    with open(heuristic_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            heuristic_by_ident[(r["source"], r["key"])] = r

    rows = list(iter_prompts(mirror))
    api_grades = {}
    claude_grades = {}
    for category, src, key, text in rows:
        ack = cache_key(text, OpenAIJudge.id, judge_model)
        cck = cache_key(text, CLAUDE_JUDGE_ID, CLAUDE_JUDGE_MODEL)
        a_rec = load_from_cache(cache_root, OpenAIJudge.id, ack)
        c_rec = load_from_cache(cache_root, CLAUDE_JUDGE_ID, cck)
        api_grades[(src, key)] = a_rec.get("grades") if a_rec else None
        claude_grades[(src, key)] = c_rec.get("grades") if c_rec else None

    def grades_to_score(g):
        if not g: return None
        s = sum(g[d]["score"] * _DIM_WEIGHTS[d] / 5 for d in LLM_DIMENSIONS)
        s += 5 * _DIM_WEIGHTS["D8_siblings"] / 5  # treat siblings as max for LLM-only judges
        return round(s, 1)

    def confidence(a, c):
        if not a or not c: return None
        agreements = [1 - abs(a[d]["score"] - c[d]["score"]) / 5.0 for d in LLM_DIMENSIONS]
        return round(sum(agreements) / len(agreements), 3)

    final = []
    for category, src, key, text in rows:
        h_row = heuristic_by_ident.get((src, key))
        h_score = float(h_row["score"]) if h_row else None
        a_grades = api_grades.get((src, key))
        c_grades = claude_grades.get((src, key))
        a_score = grades_to_score(a_grades)
        c_score = grades_to_score(c_grades)
        conf = confidence(a_grades, c_grades)

        parts = []
        if h_score is not None:
            parts.append((h_score, 0.25))
        if a_score is not None and c_score is not None:
            parts.append(((a_score + c_score) / 2, 0.75))
        elif a_score is not None:
            parts.append((a_score, 0.75))
        elif c_score is not None:
            parts.append((c_score, 0.75))

        if parts:
            ws = sum(w for _, w in parts)
            final_score = sum(s * w for s, w in parts) / ws
        else:
            final_score = None

        bucket = _bucket(final_score, conf) if final_score is not None else "?"
        final.append({
            "category": category, "source": src, "key": key, "length": len(text),
            "heuristic": h_score, "api": a_score, "claude": c_score,
            "final_pqs": round(final_score, 1) if final_score is not None else None,
            "confidence": conf, "bucket": bucket,
            "api_grades": a_grades, "claude_grades": c_grades,
        })

    final.sort(key=lambda r: (r["final_pqs"] is None, -(r["final_pqs"] or 0), r["source"], r["key"]))

    runs_dir(mirror).mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    rd = runs_dir(mirror) / ts
    rd.mkdir(parents=True, exist_ok=True)

    with open(rd / "REPORT.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "category", "source", "key", "length",
            "heuristic", "api", "claude", "final_pqs", "confidence", "bucket"
        ])
        w.writeheader()
        for r in final:
            w.writerow({k: r.get(k) for k in w.fieldnames})

    md_lines = [
        f"# Prompt Quality Score — {ts}",
        "",
        f"Mirror: `{mirror}`",
        f"Rubric: {RUBRIC_VERSION}",
        f"Prompts scored: {len(final)}",
        "",
        "## Final ranking",
        "",
        "| Source | Key | Length | Heuristic | API | 2nd judge | Final PQS | Confidence | Bucket |",
        "|---|---|---:|---:|---:|---:|---:|---:|:-:|",
    ]
    for r in final:
        md_lines.append(
            f"| {r['source']} | `{r['key']}` | {r['length']} | "
            f"{r['heuristic'] if r['heuristic'] is not None else '—'} | "
            f"{r['api'] if r['api'] is not None else '—'} | "
            f"{r['claude'] if r['claude'] is not None else '—'} | "
            f"**{r['final_pqs'] if r['final_pqs'] is not None else '—'}** | "
            f"{r['confidence'] if r['confidence'] is not None else '—'} | "
            f"{r['bucket']} |"
        )
    (rd / "REPORT.md").write_text("\n".join(md_lines), encoding="utf-8", newline="\n")

    dis_lines = ["# Per-dimension judge disagreement (>= 2 points)", ""]
    for r in final:
        a = r["api_grades"]; c = r["claude_grades"]
        if not a or not c: continue
        diffs = []
        for d in LLM_DIMENSIONS:
            delta = a[d]["score"] - c[d]["score"]
            if abs(delta) >= 2:
                diffs.append((d, a[d]["score"], c[d]["score"], a[d]["reason"], c[d]["reason"]))
        if diffs:
            dis_lines.append(f"## {r['source']}/`{r['key']}`")
            dis_lines.append("")
            for d, ascore, cscore, areason, creason in diffs:
                dis_lines.append(f"- **{d}**: api={ascore}, 2nd judge={cscore}")
                dis_lines.append(f"  - api: {areason}")
                dis_lines.append(f"  - 2nd judge: {creason}")
            dis_lines.append("")
    (rd / "per-dimension-disagreement.md").write_text("\n".join(dis_lines), encoding="utf-8", newline="\n")

    sum_lines = [f"# Summary — {ts}", ""]
    buckets = defaultdict(int)
    for r in final:
        buckets[r["bucket"]] += 1
    sum_lines.append(f"Total: {len(final)}")
    for b in ("A", "B", "C", "F", "REVIEW", "?"):
        if buckets[b]:
            sum_lines.append(f"- {b}: {buckets[b]}")
    sum_lines.append("")
    bs = defaultdict(list)
    for r in final:
        if r["final_pqs"] is not None:
            bs[r["source"]].append(r["final_pqs"])
    sum_lines.append("## Source roll-up")
    sum_lines.append("")
    sum_lines.append("| Source | n | Mean PQS |")
    sum_lines.append("|---|---:|---:|")
    for src in sorted(bs):
        sum_lines.append(f"| {src} | {len(bs[src])} | {sum(bs[src])/len(bs[src]):.1f} |")
    (rd / "summary.md").write_text("\n".join(sum_lines), encoding="utf-8", newline="\n")

    latest = runs_dir(mirror) / "latest"
    try:
        import shutil
        if latest.exists() or latest.is_symlink():
            if latest.is_dir() and not latest.is_symlink():
                shutil.rmtree(latest)
            else:
                latest.unlink()
        shutil.copytree(rd, latest)
    except Exception:
        pass

    print(f"Report written: {rd}")
    print(f"Buckets: {dict(buckets)}")
    return 0


# ---------------------------------------------------------------------------
# Analyze (pass 2) — deeper architectural review per unique prompt
# ---------------------------------------------------------------------------

def analysis_root(mirror: Path) -> Path:
    return (mirror.parent / "output" / "analysis").resolve()


def analysis_cache_dir(mirror: Path) -> Path:
    return analysis_root(mirror) / "cache"


def _prior_findings(source: str, text: str, namespaces: dict) -> dict:
    """Cheap structural pre-pass. Confirms what regex can see; the LLM extends."""
    findings: dict = {"derived": {}}

    placeholders = sorted(set(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", text)))
    findings["derived"]["placeholders"] = placeholders
    if placeholders:
        lowers = [v for v in placeholders if v.islower()]
        uppers = [v for v in placeholders if v.isupper()]
        mixed = [v for v in placeholders if not v.islower() and not v.isupper()]
        buckets = sum(1 for n in (lowers, uppers, mixed) if n)
        findings["derived"]["placeholder_casing_buckets"] = buckets
        findings["derived"]["placeholder_casing_examples"] = {
            "lower": lowers[:3], "upper": uppers[:3], "mixed": mixed[:3],
        }
    if text.count("{") != text.count("}"):
        findings["derived"]["unbalanced_braces"] = True

    user_vars_in_prompt = [v for v in placeholders if v.lower() in _USER_INPUT_VARS]
    if user_vars_in_prompt:
        unwrapped = []
        for v in user_vars_in_prompt:
            pat = re.compile(r"<\s*[\w_]+\s*>\s*\{" + re.escape(v) + r"\}\s*<\s*/\s*[\w_]+\s*>")
            if not pat.search(text):
                unwrapped.append(v)
        if unwrapped:
            findings["derived"]["bare_user_input_vars"] = unwrapped

    # Optional cross-namespace name-leak detection (config-driven; off by default).
    if namespaces:
        source_ns = source.split("/")[-1].split("_")[0].lower()
        leaked = []
        body_lower = text.lower()
        for ns, tokens in namespaces.items():
            if ns.lower() == source_ns:
                continue
            for tok in tokens:
                if tok and tok in body_lower:
                    leaked.append({"foreign_namespace": ns, "token": tok})
                    break
        if leaked:
            findings["derived"]["cross_namespace_token_hits"] = leaked

    # Magic strings — hardcoded URLs / emails that probably shouldn't be inline.
    urls = re.findall(r"https?://\S+", text)
    emails = re.findall(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    if urls:
        findings["derived"]["hardcoded_urls"] = urls[:5]
    if emails:
        findings["derived"]["hardcoded_emails"] = emails[:5]

    bullets = re.findall(r"(?m)^[\s]*[-*]\s+(.{20,200})", text)
    if len(bullets) >= 5:
        from collections import Counter
        starts = [" ".join(b.split()[:4]).lower() for b in bullets]
        common = Counter(starts).most_common(3)
        if common and common[0][1] >= 3:
            findings["derived"]["repeated_bullet_starts"] = [
                {"prefix": p, "count": c} for p, c in common if c >= 3
            ]

    body_lower = text.lower()
    contradiction = (re.search(r"\bnever\b", body_lower)
                     and re.search(r"\bmust\b", body_lower)
                     and re.search(r"\bnot\b", body_lower))
    findings["derived"]["contradiction_signal"] = bool(contradiction)
    return findings


def cmd_analyze(args) -> int:
    mirror = resolve_mirror(args.mirror)
    _load_env(mirror)
    namespaces = _load_namespaces(mirror)

    analyzer = OpenAIAnalyzer()
    cache_root = analysis_cache_dir(mirror)
    cache_root.mkdir(parents=True, exist_ok=True)

    rows = list(iter_prompts(mirror))
    seen_sha: dict[str, tuple[str, str, str]] = {}
    for category, src, key, text in rows:
        ck = analyzer_cache_key(text, analyzer.id, analyzer.model)
        if ck not in seen_sha:
            seen_sha[ck] = (src, key, text)

    work = list(seen_sha.items())
    if args.sample:
        work = work[:args.sample]

    print(f"Unique prompt-texts: {len(seen_sha)}  "
          f"(analyzing {'sample of ' + str(args.sample) if args.sample else 'all'})")

    graded = cached = failed = 0
    started = dt.datetime.now()
    fail_log: list[tuple[str, str, str]] = []
    for i, (ck, (src, key, text)) in enumerate(work, 1):
        existing = load_from_cache(cache_root, analyzer.id, ck)
        if existing and existing.get("analysis"):
            cached += 1
            if i % 25 == 0:
                print(f"  [{i}/{len(work)}] cached={cached} graded={graded} failed={failed}")
            continue

        prior = _prior_findings(src, text, namespaces)
        result, err = analyzer.analyze(text, prior_findings=prior)
        record = {
            "first_source": src, "first_key": key,
            "judge_id": analyzer.id, "judge_model": analyzer.model,
            "rubric_version": ANALYZER_RUBRIC_VERSION, "cache_key": ck,
            "graded_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "prior_findings": prior,
        }
        if result is None:
            failed += 1
            record["analysis"] = None
            record["error"] = err
            fail_log.append((src, key, err))
            print(f"  FAIL {src}/{key}: {err}")
        else:
            record["analysis"] = result
            graded += 1
        save_to_cache(cache_root, analyzer.id, ck, record)
        if i % 10 == 0 or i == len(work):
            elapsed = (dt.datetime.now() - started).total_seconds()
            rate = graded / max(1, elapsed) * 60
            print(f"  [{i}/{len(work)}] cached={cached} graded={graded} failed={failed}  rate={rate:.1f}/min")

    print()
    print(f"Analyze complete: {graded} newly analyzed, {cached} cache hits, {failed} failed.")
    if fail_log:
        for s, k, e in fail_log[:10]:
            print(f"  {s}/{k}: {e}")
    return 0


def _md_escape(s: str) -> str:
    return s.replace("|", "\\|")


def _bullet_list(items, indent="  "):
    if not items: return "_(none)_"
    return "\n".join(f"{indent}- {x}" for x in items)


def _render_prompt_analysis_md(source: str, key: str, prompt_text: str,
                               analysis: dict, scores_v1: dict | None,
                               prior_findings: dict | None) -> str:
    lines = []
    arc = analysis.get("prompt_archetype", "?")
    lines.append(f"# `{source}/{key}` — architectural review")
    lines.append("")
    lines.append(f"**Archetype:** `{arc}`")
    lines.append("")

    s_new = analysis.get("scores", {})
    lines.append("## Scores")
    lines.append("")
    lines.append("| Dim | v2 (analyzer) | v1 (scoring) | Δ |")
    lines.append("|---|:-:|:-:|:-:|")
    for d in ["D1_role", "D2_clarity", "D3_output", "D4_vars",
              "D5_safety", "D6_fallback", "D7_economy"]:
        new = s_new.get(d, "?")
        old = (scores_v1 or {}).get(d, {})
        old_val = old.get("score") if isinstance(old, dict) else (old if isinstance(old, int) else "?")
        delta = ""
        if isinstance(new, int) and isinstance(old_val, int):
            d_val = new - old_val
            if d_val: delta = ("+" if d_val > 0 else "") + str(d_val)
        lines.append(f"| `{d}` | {new} | {old_val if old_val != '?' else '—'} | {delta} |")
    lines.append("")

    verdict = analysis.get("overall_verdict", "").strip()
    if verdict:
        lines.append("## Overall verdict")
        lines.append("")
        lines.append(verdict)
        lines.append("")

    comp = analysis.get("components", {})
    lines.append("## Components")
    lines.append("")
    lines.append("### Present")
    lines.append(_bullet_list(comp.get("present") or []))
    lines.append("")
    lines.append("### Missing")
    lines.append(_bullet_list(comp.get("missing") or []))
    lines.append("")
    lines.append("### Unnecessary")
    un = comp.get("unnecessary") or []
    if un:
        for u in un:
            lines.append(f"  - **{_md_escape(str(u.get('item','?')))}** — {u.get('why','')}")
    else:
        lines.append("_(none)_")
    lines.append("")

    g = analysis.get("guardrails", {})
    lines.append("## Guardrails")
    lines.append("")
    lines.append("| Category | Status | Evidence | Fix / Risk |")
    lines.append("|---|---|---|---|")
    for entry in (g.get("present") or []):
        lines.append(f"| {entry.get('category','?')} | ✅ present | {_md_escape(entry.get('evidence',''))} | — |")
    for entry in (g.get("needs_tuning") or []):
        lines.append(f"| {entry.get('category','?')} | ⚠ needs tuning | {_md_escape(entry.get('evidence',''))} | {_md_escape(entry.get('fix',''))} |")
    for entry in (g.get("missing") or []):
        lines.append(f"| {entry.get('category','?')} | ❌ missing | {_md_escape(entry.get('risk',''))} | {_md_escape(entry.get('fix',''))} |")
    lines.append("")

    smells = analysis.get("bad_smells", []) or []
    lines.append("## Bad smells")
    lines.append("")
    if smells:
        lines.append("| Smell | Severity | Evidence |")
        lines.append("|---|:-:|---|")
        for s in smells:
            lines.append(f"| `{s.get('smell','?')}` | {s.get('severity','?')} | {_md_escape(s.get('evidence',''))} |")
    else:
        lines.append("_(none flagged)_")
    lines.append("")

    discrep = analysis.get("architectural_discrepancies", []) or []
    lines.append("## Architectural discrepancies")
    lines.append("")
    if discrep:
        for d in discrep:
            lines.append(f"- **{d.get('issue','?')}** ({d.get('severity','?')}): {d.get('evidence','')}")
    else:
        lines.append("_(none flagged)_")
    lines.append("")

    recs = analysis.get("recommendations", []) or []
    lines.append("## Recommendations")
    lines.append("")
    if recs:
        lines.append("| # | Action | Dim | Effort |")
        lines.append("|---:|---|:-:|:-:|")
        for r in recs:
            lines.append(f"| {r.get('priority','?')} | {_md_escape(r.get('action',''))} | `{r.get('rubric_dim','?')}` | {r.get('effort','?')} |")
    else:
        lines.append("_(none)_")
    lines.append("")

    if prior_findings:
        lines.append("## Prior structural findings (regex pre-pass)")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(prior_findings.get("derived", {}), ensure_ascii=False, indent=2))
        lines.append("```")
        lines.append("")

    lines.append("## Prompt text")
    lines.append("")
    lines.append("```text")
    lines.append(prompt_text)
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def cmd_analyze_report(args) -> int:
    mirror = resolve_mirror(args.mirror)
    out_root = analysis_root(mirror)
    cache_root = analysis_cache_dir(mirror)
    _load_env(mirror)
    judge_model = resolve_judge_model()
    analyzer_id = OpenAIAnalyzer.id

    score_cache_root = cache_dir(mirror)
    rows = list(iter_prompts(mirror))

    by_sha_analysis: dict[str, dict] = {}
    if (cache_root / analyzer_id).is_dir():
        for p in (cache_root / analyzer_id).glob("*.json"):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            by_sha_analysis[p.stem] = rec

    by_prompt_dir = out_root / "by-prompt"
    by_source_dir = out_root / "by-source"
    by_prompt_dir.mkdir(parents=True, exist_ok=True)
    by_source_dir.mkdir(parents=True, exist_ok=True)

    def pqs_from_dims(dims: dict) -> float:
        s = sum(dims.get(d, 0) * _DIM_WEIGHTS[d] / 5 for d in LLM_DIMENSIONS)
        s += 5 * _DIM_WEIGHTS["D8_siblings"] / 5
        return round(s, 1)

    index_rows = []
    by_source_groups: dict[str, list[dict]] = defaultdict(list)

    for category, src, key, text in rows:
        ck = analyzer_cache_key(text, analyzer_id, judge_model)
        rec = by_sha_analysis.get(ck)
        if not rec or not rec.get("analysis"):
            continue
        analysis = rec["analysis"]

        v1_ck = cache_key(text, OpenAIJudge.id, judge_model)
        v1_rec = load_from_cache(score_cache_root, OpenAIJudge.id, v1_ck)
        scores_v1 = v1_rec.get("grades") if v1_rec else None

        page = _render_prompt_analysis_md(src, key, text, analysis, scores_v1, rec.get("prior_findings"))
        safe_src = src.replace("/", "_").replace("\\", "_")
        target = by_prompt_dir / safe_src / f"{key}.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(page, encoding="utf-8", newline="\n")

        pqs = pqs_from_dims(analysis.get("scores", {}))
        rel = f"by-prompt/{safe_src}/{key}.md"
        smell_count = len(analysis.get("bad_smells", []) or [])
        missing_guards = len((analysis.get("guardrails", {}).get("missing") or []))
        smells = analysis.get("bad_smells", []) or []
        sev_rank = {"high": 0, "medium": 1, "low": 2}
        smells_sorted = sorted(smells, key=lambda s: sev_rank.get(s.get("severity"), 3))
        top_smell = smells_sorted[0]["smell"] if smells_sorted else ""
        index_rows.append({
            "source": src, "key": key, "category": category,
            "archetype": analysis.get("prompt_archetype", "?"),
            "pqs": pqs, "smell_count": smell_count,
            "missing_guards": missing_guards, "top_smell": top_smell,
            "rel": rel, "length": len(text),
        })
        by_source_groups[src].append(index_rows[-1])

    index_rows.sort(key=lambda r: (-r["pqs"], r["source"], r["key"]))

    idx = []
    idx.append("# Architectural analysis — ranked index")
    idx.append("")
    idx.append(f"Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    idx.append(f"Rubric: {ANALYZER_RUBRIC_VERSION} (analysis_rubric.md)")
    idx.append(f"Prompts analyzed: **{len(index_rows)}** (unique-sha deduped)")
    idx.append("")
    idx.append("## How to read this")
    idx.append("")
    idx.append("Click any row's link for the full per-prompt review (archetype, scores, "
               "components present/missing/unnecessary, guardrails, bad smells, discrepancies, "
               "prioritized recommendations, and the prompt text).")
    idx.append("")
    idx.append("Rows are ranked by PQS (highest first). `Top smell` is the single most-severe "
               "bad smell found; `# Smells` is the total; `Missing guards` is the count of "
               "guardrail categories rated `missing`.")
    idx.append("")
    idx.append("## All prompts (ranked)")
    idx.append("")
    idx.append("| # | Source | Key | Archetype | PQS | Top smell | # Smells | Missing guards | Page |")
    idx.append("|---:|---|---|---|---:|---|---:|---:|---|")
    for i, r in enumerate(index_rows, 1):
        idx.append(
            f"| {i} | {r['source']} | `{r['key']}` | `{r['archetype']}` | **{r['pqs']}** | "
            f"{('`'+r['top_smell']+'`') if r['top_smell'] else ''} | "
            f"{r['smell_count']} | {r['missing_guards']} | [open]({r['rel']}) |"
        )
    idx.append("")
    (out_root / "INDEX.md").write_text("\n".join(idx), encoding="utf-8", newline="\n")

    for src, group in by_source_groups.items():
        group_sorted = sorted(group, key=lambda r: -r["pqs"])
        safe_src = src.replace("/", "_").replace("\\", "_")
        lines = [f"# {src} — analysis aggregator", ""]
        lines.append(f"Prompts: {len(group_sorted)}")
        mean_pqs = sum(r["pqs"] for r in group_sorted) / len(group_sorted)
        lines.append(f"Mean PQS: {mean_pqs:.1f}")
        lines.append("")
        smell_counter = defaultdict(int)
        for r in group_sorted:
            if r["top_smell"]:
                smell_counter[r["top_smell"]] += 1
        if smell_counter:
            lines.append("## Top smells (count of prompts where this is the WORST smell)")
            lines.append("")
            lines.append("| Smell | Count |")
            lines.append("|---|---:|")
            for s, c in sorted(smell_counter.items(), key=lambda x: -x[1]):
                lines.append(f"| `{s}` | {c} |")
            lines.append("")
        lines.append("## Prompts in this source")
        lines.append("")
        lines.append("| Key | Archetype | PQS | Top smell | Missing guards | Page |")
        lines.append("|---|---|---:|---|---:|---|")
        for r in group_sorted:
            lines.append(
                f"| `{r['key']}` | `{r['archetype']}` | **{r['pqs']}** | "
                f"{('`'+r['top_smell']+'`') if r['top_smell'] else ''} | "
                f"{r['missing_guards']} | [open](../by-prompt/{safe_src}/{r['key']}.md) |"
            )
        lines.append("")
        (by_source_dir / f"{safe_src}.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")

    print(f"Analysis report written: {out_root}")
    print(f"  by-prompt/  -> {len(index_rows)} files")
    print(f"  by-source/  -> {len(by_source_groups)} files")
    print(f"  INDEX.md    -> top-level ranked")
    return 0


# ---------------------------------------------------------------------------
# Archive: human-browsable per-prompt files + top-level INDEX
# ---------------------------------------------------------------------------

def cmd_archive(args) -> int:
    mirror = resolve_mirror(args.mirror)
    out_root = output_root(mirror)
    cache_root = cache_dir(mirror)
    _load_env(mirror)
    judge_model = resolve_judge_model()

    heuristic_by_ident: dict[tuple[str, str], dict] = {}
    h_csv = out_root / "heuristic.csv"
    if h_csv.is_file():
        with open(h_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                heuristic_by_ident[(r["source"], r["key"])] = r

    by_prompt_root = out_root / "by-prompt"
    by_prompt_root.mkdir(parents=True, exist_ok=True)

    rows = list(iter_prompts(mirror))
    written = with_api = with_claude = with_both = 0
    summary_rows = []
    for category, src, key, text in rows:
        ack = cache_key(text, OpenAIJudge.id, judge_model)
        cck = cache_key(text, CLAUDE_JUDGE_ID, CLAUDE_JUDGE_MODEL)
        a_rec = load_from_cache(cache_root, OpenAIJudge.id, ack)
        c_rec = load_from_cache(cache_root, CLAUDE_JUDGE_ID, cck)
        a_grades = a_rec.get("grades") if a_rec else None
        c_grades = c_rec.get("grades") if c_rec else None
        if a_grades: with_api += 1
        if c_grades: with_claude += 1
        if a_grades and c_grades: with_both += 1

        h_row = heuristic_by_ident.get((src, key)) or {}

        conf = None
        if a_grades and c_grades:
            agreements = [1 - abs(a_grades[d]["score"] - c_grades[d]["score"]) / 5.0
                          for d in LLM_DIMENSIONS]
            conf = round(sum(agreements) / len(agreements), 3)

        def grades_to_score(g):
            if not g: return None
            s = sum(g[d]["score"] * _DIM_WEIGHTS[d] / 5 for d in LLM_DIMENSIONS)
            s += 5 * _DIM_WEIGHTS["D8_siblings"] / 5
            return round(s, 1)

        h_score = float(h_row["score"]) if h_row.get("score") else None
        a_score = grades_to_score(a_grades)
        c_score = grades_to_score(c_grades)

        parts = []
        if h_score is not None: parts.append((h_score, 0.25))
        if a_score is not None and c_score is not None:
            parts.append(((a_score + c_score) / 2, 0.75))
        elif a_score is not None:
            parts.append((a_score, 0.75))
        elif c_score is not None:
            parts.append((c_score, 0.75))
        if parts:
            ws = sum(w for _, w in parts)
            final_score = round(sum(s * w for s, w in parts) / ws, 1)
        else:
            final_score = None
        bucket = _bucket(final_score, conf) if final_score is not None else "?"

        combined = {
            "source": src, "key": key, "category": category, "length": len(text),
            "prompt_text": text,
            "heuristic": {
                "score": h_score,
                "dims": {d: int(h_row[d]) for d in (
                    "D1_role", "D2_clarity", "D3_output", "D4_vars",
                    "D5_safety", "D6_fallback", "D7_economy", "D8_siblings"
                ) if d in h_row},
                "sibling_note": h_row.get("sibling_note"),
            } if h_row else None,
            "api": {
                "score": a_score, "grades": a_grades,
                "graded_at": a_rec.get("graded_at") if a_rec else None,
                "judge_model": a_rec.get("judge_model") if a_rec else None,
            } if a_grades else None,
            "second_judge": {
                "score": c_score, "grades": c_grades,
                "graded_at": c_rec.get("graded_at") if c_rec else None,
                "judge_model": c_rec.get("judge_model") if c_rec else None,
            } if c_grades else None,
            "confidence": conf, "final_pqs": final_score, "bucket": bucket,
        }

        safe_src = src.replace("/", "_").replace("\\", "_")
        target = by_prompt_root / safe_src / f"{key}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(combined, ensure_ascii=False, indent=2),
                          encoding="utf-8", newline="\n")
        written += 1

        summary_rows.append({
            "category": category, "source": src, "key": key, "length": len(text),
            "heuristic": h_score, "api": a_score, "claude": c_score,
            "confidence": conf, "final_pqs": final_score, "bucket": bucket,
        })

    index = ["# Prompt Quality Score — index", ""]
    index.append(f"Mirror: `{mirror.name}`")
    index.append(f"Generated: {dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    index.append(f"Rubric: {RUBRIC_VERSION}")
    index.append("")
    index.append("## Storage layout")
    index.append("")
    index.append("```")
    index.append("output/llm-scores/")
    index.append("  heuristic.csv                 deterministic heuristic, one row per prompt")
    index.append("  cache/")
    index.append("    openai-judge/<sha>.json     API judge raw cache (sha-keyed)")
    index.append("    claude-code/<sha>.json      second-judge raw cache (sha-keyed)")
    index.append("  by-prompt/<source>/<key>.json combined verdict for one prompt")
    index.append("  runs/<timestamp>/             timestamped report snapshots")
    index.append("  runs/latest/                  copy of most-recent run")
    index.append("  INDEX.md                      this file")
    index.append("```")
    index.append("")
    index.append("## Coverage")
    index.append("")
    index.append(f"Prompts in mirror: **{len(rows)}**")
    index.append(f"With heuristic score: **{sum(1 for r in summary_rows if r['heuristic'] is not None)}**")
    index.append(f"With API grade: **{with_api}**")
    index.append(f"With second-judge grade: **{with_claude}**")
    index.append(f"With BOTH LLM grades (confidence available): **{with_both}**")
    index.append("")

    runs = sorted([p for p in (out_root / "runs").iterdir() if p.is_dir() and p.name != "latest"],
                  key=lambda p: p.name, reverse=True) if (out_root / "runs").is_dir() else []
    index.append("## Available runs")
    index.append("")
    if runs:
        index.append("| Run | REPORT | Summary | Disagreements |")
        index.append("|---|---|---|---|")
        for r in runs[:20]:
            rel = r.relative_to(out_root).as_posix()
            index.append(
                f"| {r.name} | [{rel}/REPORT.md]({rel}/REPORT.md) "
                f"| [{rel}/summary.md]({rel}/summary.md) "
                f"| [{rel}/per-dimension-disagreement.md]({rel}/per-dimension-disagreement.md) |"
            )
    else:
        index.append("_No runs yet. Use `pqs report --mirror <path>` after grading._")
    index.append("")

    by_src = defaultdict(list)
    for r in summary_rows:
        if r["final_pqs"] is not None:
            by_src[r["source"]].append(r)
    if by_src:
        index.append("## Current state by source (live combined view)")
        index.append("")
        index.append("| Source | n | Mean PQS | A | B | C | F | REVIEW |")
        index.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for src in sorted(by_src):
            rows_s = by_src[src]
            buckets = defaultdict(int)
            for r in rows_s:
                buckets[r["bucket"]] += 1
            mean = sum(r["final_pqs"] for r in rows_s) / len(rows_s)
            index.append(
                f"| {src} | {len(rows_s)} | {mean:.1f} | "
                f"{buckets['A']} | {buckets['B']} | {buckets['C']} | "
                f"{buckets['F']} | {buckets['REVIEW']} |"
            )

    (out_root / "INDEX.md").write_text("\n".join(index), encoding="utf-8", newline="\n")

    print(f"Archive written: {written} per-prompt files under by-prompt/")
    print(f"Coverage: heuristic={len(summary_rows)} api={with_api} second={with_claude} both={with_both}")
    print(f"Top-level index: {out_root / 'INDEX.md'}")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    p = argparse.ArgumentParser(prog="pqs", description="Prompt Quality Score — multi-judge static prompt eval")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("inventory")
    pi.add_argument("--mirror")

    ph = sub.add_parser("heuristic")
    ph.add_argument("--mirror")

    pa = sub.add_parser("judge", help="run the API judge (Azure OpenAI or OpenAI)")
    pa.add_argument("--check", action="store_true")
    pa.add_argument("--mirror")
    pa.add_argument("--sample", type=int, default=0)

    pc = sub.add_parser("claude", help="plan / coverage for the second (free) judge")
    pc.add_argument("--mirror")
    pc.add_argument("--plan", action="store_true")
    pc.add_argument("--check-coverage", action="store_true", dest="check_coverage")
    pc.add_argument("--batch-size", type=int, default=25)

    pr = sub.add_parser("report")
    pr.add_argument("--mirror")

    par = sub.add_parser("archive", help="build human-browsable by-prompt/<source>/<key>.json + INDEX.md")
    par.add_argument("--mirror")

    pan = sub.add_parser("analyze", help="deeper architectural pass (own rubric/cache)")
    pan.add_argument("--mirror")
    pan.add_argument("--sample", type=int, default=0)

    panr = sub.add_parser("analyze-report", help="render analysis cache into MD pages + INDEX")
    panr.add_argument("--mirror")

    args = p.parse_args(argv)
    return {
        "inventory": cmd_inventory,
        "heuristic": cmd_heuristic,
        "judge": cmd_judge,
        "claude": cmd_claude,
        "report": cmd_report,
        "archive": cmd_archive,
        "analyze": cmd_analyze,
        "analyze-report": cmd_analyze_report,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
