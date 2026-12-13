"""Frontier Real-World Evaluation Suite for Gemma-4-26B-A4B (v7).

Two strictly held-out, real-world-useful suites designed to diagnose and close
the gap to frontier models:

1. Suite 1 — Qodo/PR-Review-Bench (100 real merged PRs, 580 verified defects
   across 8 production repos & 7 languages: TS, Python, JS, C, C#, Rust, Swift):
   - 309 functional bugs + 271 repo best-practice rule violations.
   - Cached from HuggingFace Qodo/PR-Review-Bench + GitHub unified diffs.
   - Scored with TWO complementary, transparent graders:
     (A) 100% Deterministic Bipartite File+Line+Rule+Semantic Grader
     (B) Frozen Independent LLM Judge (Qwen/Qwen2.5-32B-Instruct) 1-to-1
         semantic matcher following Qodo's Precision / Recall / F1 protocol.

2. Suite 2 — Fresh Unseen Multi-Language Agentic Repo Repair (10 tasks):
   - Uses the FIXED real workspace path (`workspace_path=str(ws)`), eliminating
     the /workspace/project mismatch present in earlier harnesses.
   - Covers:
     * 5 multi-file Python engineering repos (async singleflight, WAL KV store,
       DAG scheduler, radix HTTP router, double-entry SQLite ledger)
     * 3 multi-file C systems repos compiled with `gcc -Wall -Wextra -Werror`
       (wrap-around ring buffer, binary min-heap, strict JSON lexer/parser)
     * 2 hard cross-language / static-analysis repos:
       - Bounded C -> Python 14-opcode bytecode VM port with signed 32-bit
         wrapping & C-truncating division semantics
       - Multi-file Python AST static bug detector
   - Tracks Pass@1 (hidden tests), Premature-Yield Rate, Multi-Turn Recovery,
     and Turn-1 Tool Fire Rate.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Shared OpenAI-compatible HTTP client
# ---------------------------------------------------------------------------

def chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    seed: int | None = None,
    timeout: float = 240.0,
    extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if seed is not None:
        payload["seed"] = seed
    if extra_body:
        payload.update(extra_body)

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer EMPTY"},
        method="POST",
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("unreachable")


# ---------------------------------------------------------------------------
# Suite 1: Qodo/PR-Review-Bench (100 PRs, 580 Issues, 8 Repos, 7 Languages)
# ---------------------------------------------------------------------------

PR_REVIEW_SYSTEM_PROMPT = """You are a senior staff software engineer conducting a high-precision pull request code review.

Your goal is to detect ALL real, high-impact defects introduced or exposed by the pull request diff:
1. **Functional & logic bugs**: broken behavior, missing event/listener registrations, wrong boundary/off-by-one conditions, null/undefined dereferences, missing required parameters, race conditions, resource leaks, broken error handling, security issues, wrong state transitions, or API misuse.
2. **Repository rule violations**: concrete violations of the repository's explicit rules provided in the prompt.

Precision discipline (critical):
- Report ONLY concrete, verifiable defects grounded in the diff (and the provided repository rules).
- Do NOT emit vague advice, subjective style nits not covered by a repo rule, praise, or duplicate findings for the same root issue.
- Use the exact relative `file_path` shown in `+++ b/<file_path>` and the exact `[L<line>]` line numbers shown in the annotated diff.
- If the pull request has no real defects, return `{"findings": []}`.

Return ONLY a valid JSON object matching this exact schema (no surrounding prose outside JSON):
```json
{
  "findings": [
    {
      "file_path": "exact/relative/path.ext",
      "start_line": 123,
      "end_line": 128,
      "category": "functional_bug",
      "rule_name": null,
      "title": "Concise specific title of the defect",
      "description": "Exact technical explanation of what is wrong, why it breaks or violates the rule, and the concrete impact.",
      "fix_suggestion": "Minimal concrete code fix."
    }
  ]
}
```
Set `"category"` to `"rule_violation"` and `"rule_name"` to the exact rule title when reporting a repository rule violation, or `"functional_bug"` and `null` for functional/logic bugs."""


_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def annotate_unified_diff(diff_text: str, max_chars: int = 120_000) -> str:
    """Add explicit [L<new_line>] / [DEL L<old_line>] markers to a unified diff."""
    out_lines: list[str] = []
    old_ln = 0
    new_ln = 0
    in_hunk = False

    for line in diff_text.splitlines():
        if line.startswith("diff --git ") or line.startswith("--- ") or line.startswith("+++ "):
            in_hunk = False
            out_lines.append(line)
            continue
        if line.startswith("index ") or line.startswith("new file ") or line.startswith("deleted file "):
            out_lines.append(line)
            continue
        m = _HUNK_RE.match(line)
        if m:
            old_ln = int(m.group(1))
            new_ln = int(m.group(2))
            in_hunk = True
            out_lines.append(line)
            continue
        if not in_hunk:
            out_lines.append(line)
            continue

        if line.startswith("+"):
            out_lines.append(f"[L{new_ln}] {line}")
            new_ln += 1
        elif line.startswith("-"):
            out_lines.append(f"[DEL L{old_ln}] {line}")
            old_ln += 1
        elif line.startswith("\\"):
            out_lines.append(line)
        else:
            out_lines.append(f"[L{new_ln}] {line}")
            old_ln += 1
            new_ln += 1

    text = "\n".join(out_lines)
    if len(text) <= max_chars:
        return text

    # Preserve every file proportionally if diff is huge (>120K chars)
    chunks = re.split(r"(?=^diff --git )", text, flags=re.MULTILINE)
    chunks = [c for c in chunks if c.strip()]
    if len(chunks) <= 1:
        return text[:max_chars] + "\n... [diff truncated] ..."
    budget = max(2500, max_chars // len(chunks))
    kept: list[str] = []
    used = 0
    for c in chunks:
        take = c if len(c) <= budget else (c[: budget - 40] + "\n... [file hunks truncated] ...\n")
        if used + len(take) > max_chars:
            rem = max_chars - used
            if rem > 400:
                kept.append(take[:rem] + "\n... [truncated] ...")
            break
        kept.append(take)
        used += len(take)
    return "\n".join(kept)


def format_repo_rules(rules: list[dict[str, Any]]) -> str:
    if not rules:
        return "(No explicit repository rules provided.)"
    lines: list[str] = []
    for i, r in enumerate(rules, 1):
        title = (r.get("title") or "").strip()
        obj = (r.get("objective") or "").strip()
        fail = (r.get("failure_criteria") or "").strip()
        succ = (r.get("success_criteria") or "").strip()
        parts = [f"{i}. **{title}**"]
        if obj:
            parts.append(f"Objective: {obj}")
        if fail:
            parts.append(f"Violation if: {fail}")
        elif succ:
            parts.append(f"Requirement: {succ}")
        lines.append(" — ".join(parts))
    return "\n".join(lines)


def build_pr_review_user_prompt(pr: dict[str, Any], rules: list[dict[str, Any]]) -> str:
    annotated = annotate_unified_diff(pr["diff"], max_chars=120_000)
    rules_txt = format_repo_rules(rules)
    title = (pr.get("pr_title") or "").strip()
    body = (pr.get("pr_body") or "").strip()[:1500]
    parts = [
        f"## Repository: `{pr['repo']}` | PR #{pr.get('pr_number', '')}",
    ]
    if title:
        parts.append(f"## PR Title\n{title}")
    if body:
        parts.append(f"## PR Description\n{body}")
    parts.append(f"## Repository Rules\n{rules_txt}")
    parts.append(
        "## Annotated Pull Request Diff\n"
        "(Lines prefixed `[L<num>]` show the exact line number in the new file; "
        "`[DEL L<num>]` shows removed lines from the old file.)\n"
        f"```diff\n{annotated}\n```"
    )
    parts.append(
        "Carefully inspect every hunk for BOTH functional/logic bugs AND violations of the Repository Rules above. "
        "Return ONLY the JSON object `{\"findings\": [...]}`."
    )
    return "\n\n".join(parts)


def parse_findings_json(raw_text: str) -> tuple[list[dict[str, Any]], bool]:
    """Robustly extract findings list from model output. Returns (findings, parsed_ok)."""
    if not raw_text:
        return [], False
    txt = raw_text.strip()
    # Strip markdown code fences if present
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", txt)
    candidates = fenced + [txt]

    for cand in candidates:
        c = cand.strip()
        if not c:
            continue
        # Try direct load
        for s in (c,):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and isinstance(obj.get("findings"), list):
                    return [x for x in obj["findings"] if isinstance(x, dict)], True
                if isinstance(obj, list):
                    return [x for x in obj if isinstance(x, dict)], True
            except Exception:
                pass
        # Try locating outermost {...} or [...]
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            i0 = c.find(open_ch)
            i1 = c.rfind(close_ch)
            if i0 != -1 and i1 > i0:
                try:
                    obj = json.loads(c[i0 : i1 + 1])
                    if isinstance(obj, dict) and isinstance(obj.get("findings"), list):
                        return [x for x in obj["findings"] if isinstance(x, dict)], True
                    if isinstance(obj, list):
                        return [x for x in obj if isinstance(x, dict)], True
                except Exception:
                    pass
    return [], False


# --- Grader A: 100% Deterministic File + Line + Rule + Semantic Matcher ---

_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "where",
        "which", "will", "should", "must", "have", "has", "been", "being", "does",
        "not", "are", "was", "were", "can", "could", "would", "may", "might", "use",
        "used", "using", "code", "line", "lines", "file", "function", "method", "class",
        "variable", "value", "values", "error", "errors", "bug", "issue", "rule",
        "instead", "rather", "than", "only", "also", "more", "most", "some", "any",
        "all", "each", "every", "other", "such", "about", "after", "before", "between",
        "during", "without", "within", "through", "because", "causes", "cause", "missing",
        "incorrect", "wrong", "proper", "properly", "ensure", "check", "checks", "return",
        "returns", "returned", "call", "called", "calling", "data", "type", "new", "old",
    }
)


def _norm_path(p: str) -> str:
    p = str(p or "").strip().replace("\\", "/")
    for pref in ("a/", "b/", "./", "/"):
        if p.startswith(pref):
            p = p[len(pref) :]
    return p.lower()


def _paths_match(p1: str, p2: str) -> bool:
    a, b = _norm_path(p1), _norm_path(p2)
    if not a or not b:
        return False
    if a == b:
        return True
    # Allow suffix match if one omits leading repo folder
    return a.endswith("/" + b) or b.endswith("/" + a)


def _extract_tokens(text: str) -> set[str]:
    # Split camelCase / snake_case as well as raw identifiers
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", text or "")
    toks: set[str] = set()
    for w in raw:
        wl = w.lower()
        if wl not in _STOPWORDS:
            toks.add(wl)
        # Split camelCase/snake_case subtokens
        parts = re.sub(r"([a-z])([A-Z])", r"\1_\2", w).lower().split("_")
        for sub in parts:
            if len(sub) >= 3 and sub not in _STOPWORDS:
                toks.add(sub)
    return toks


def _extract_code_idents(snippet: str) -> set[str]:
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", snippet or "")
    return {w.lower() for w in raw if w.lower() not in _STOPWORDS and len(w) >= 3}


def _safe_int(val: Any, default: int = -1) -> int:
    try:
        return int(val)
    except Exception:
        return default


def _pair_deterministic_score(pred: dict[str, Any], gt: dict[str, Any]) -> tuple[bool, float]:
    """Return (is_match, match_score) between a predicted finding and a ground-truth issue."""
    gt_fp = str(gt.get("file_path") or "").strip()
    pr_level_gt = not gt_fp
    if not pr_level_gt and not _paths_match(pred.get("file_path", ""), gt_fp):
        return False, 0.0

    gt_s = _safe_int(gt.get("start_line"), -1)
    gt_e = _safe_int(gt.get("end_line"), gt_s)
    if gt_e < gt_s:
        gt_e = gt_s
    pr_s = _safe_int(pred.get("start_line"), -1)
    pr_e = _safe_int(pred.get("end_line"), pr_s)
    if pr_e < pr_s:
        pr_e = pr_s

    if pr_level_gt or pr_s <= 0 or gt_s <= 0:
        line_score = 0.55 if pr_level_gt else 0.45
    else:
        # Interval distance
        if pr_s <= gt_e and gt_s <= pr_e:
            dist = 0
        else:
            dist = min(abs(pr_s - gt_e), abs(gt_s - pr_e))
        if dist <= 3:
            line_score = 1.0
        elif dist <= 12:
            line_score = 0.85
        elif dist <= 30:
            line_score = 0.65
        elif dist <= 60:
            line_score = 0.40
        else:
            line_score = 0.15

    pred_text = " ".join(
        str(pred.get(k) or "") for k in ("title", "description", "rule_name", "fix_suggestion")
    )
    gt_text = " ".join(
        str(gt.get(k) or "") for k in ("title", "description", "rule_name", "problematic_code_snippet")
    )

    # Rule name exact/fuzzy match
    rule_match = False
    gt_rule = str(gt.get("rule_name") or "").strip().lower()
    if gt_rule:
        pr_rule = str(pred.get("rule_name") or "").strip().lower()
        if pr_rule and (pr_rule == gt_rule or gt_rule in pr_rule or pr_rule in gt_rule):
            rule_match = True
        else:
            rtoks = _extract_tokens(gt_rule)
            ptoks_rule = _extract_tokens(pred_text)
            if rtoks and len(rtoks & ptoks_rule) / len(rtoks) >= 0.65:
                rule_match = True

    gt_toks = _extract_tokens(gt_text)
    pr_toks = _extract_tokens(pred_text)
    tok_recall = (len(gt_toks & pr_toks) / max(1, len(gt_toks))) if gt_toks else 0.0
    tok_prec = (len(gt_toks & pr_toks) / max(1, len(pr_toks))) if pr_toks else 0.0
    tok_f1 = (2 * tok_recall * tok_prec / (tok_recall + tok_prec)) if (tok_recall + tok_prec) > 0 else 0.0

    # Code identifier overlap with problematic_code_snippet + GT title
    gt_core = _extract_code_idents(str(gt.get("title") or "") + " " + str(gt.get("problematic_code_snippet") or ""))
    core_overlap = (len(gt_core & pr_toks) / max(1, len(gt_core))) if gt_core else 0.0

    content_score = max(tok_f1, 0.75 * tok_recall + 0.25 * core_overlap)
    if rule_match:
        content_score = max(content_score, 0.85)

    if pr_level_gt:
        is_match = rule_match or content_score >= 0.30
    else:
        is_match = (
            (rule_match and line_score >= 0.40)
            or (line_score >= 0.85 and content_score >= 0.16)
            or (line_score >= 0.65 and content_score >= 0.24)
            or (line_score >= 0.40 and content_score >= 0.35)
        )
    score = 0.45 * line_score + 0.55 * content_score + (0.20 if rule_match else 0.0)
    return is_match, round(score, 4)


def grade_pr_deterministic(preds: list[dict[str, Any]], gt_issues: list[dict[str, Any]]) -> dict[str, Any]:
    """1-to-1 optimal greedy bipartite matching on deterministic file+line+semantic score."""
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gt_issues):
            ok, sc = _pair_deterministic_score(p, g)
            if ok:
                candidates.append((sc, pi, gi))
    candidates.sort(key=lambda x: x[0], reverse=True)
    used_p: set[int] = set()
    used_g: set[int] = set()
    matches: list[dict[str, Any]] = []
    for sc, pi, gi in candidates:
        if pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matches.append({"pred_idx": pi, "gt_idx": gi, "score": sc})

    tp = len(matches)
    fp = len(preds) - tp
    fn = len(gt_issues) - tp
    prec = tp / len(preds) if preds else (1.0 if not gt_issues else 0.0)
    rec = tp / len(gt_issues) if gt_issues else (1.0 if not preds else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    func_gt = [i for i, g in enumerate(gt_issues) if not g.get("rule_name")]
    rule_gt = [i for i, g in enumerate(gt_issues) if g.get("rule_name")]
    func_tp = sum(1 for i in func_gt if i in used_g)
    rule_tp = sum(1 for i in rule_gt if i in used_g)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "func_tp": func_tp,
        "func_total": len(func_gt),
        "rule_tp": rule_tp,
        "rule_total": len(rule_gt),
        "matches": matches,
    }


# --- Grader B: Frozen Independent LLM Judge (Qodo 1-to-1 Semantic Protocol) ---

JUDGE_SYSTEM_PROMPT = """You are a strict, impartial code-review benchmark judge.
You are given:
1. A numbered list of Ground Truth (GT) defects actually injected into a PR.
2. A numbered list of Predicted review findings produced by a code review system.

Your job is to find the exact 1-to-1 matching between Predicted findings and GT defects.
A Predicted finding matches a GT defect ONLY IF:
- It refers to the SAME file (exact or unambiguous relative path), AND
- It identifies the SAME underlying bug or rule violation (same root cause / broken invariant / violated rule, near the right location).
Do NOT match vague comments, wrong root causes, or assign two predictions to the same GT defect (each pred_idx and each gt_idx may appear at most ONCE).

Return ONLY valid JSON:
{"matches": [{"pred_idx": 0, "gt_idx": 2, "reason": "short justification"}]}
If there are no valid matches, return {"matches": []}."""


def grade_pr_with_judge(
    judge_base_url: str,
    judge_model: str,
    preds: list[dict[str, Any]],
    gt_issues: list[dict[str, Any]],
) -> dict[str, Any]:
    if not preds or not gt_issues:
        tp = 0
        fp = len(preds)
        fn = len(gt_issues)
        prec = 1.0 if (not preds and not gt_issues) else 0.0
        rec = 1.0 if (not preds and not gt_issues) else 0.0
        func_gt = sum(1 for g in gt_issues if not g.get("rule_name"))
        rule_gt = sum(1 for g in gt_issues if g.get("rule_name"))
        return {
            "tp": 0, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": 0.0,
            "func_tp": 0, "func_total": func_gt, "rule_tp": 0, "rule_total": rule_gt,
            "matches": [],
        }

    gt_compact = [
        {
            "gt_idx": i,
            "file_path": g.get("file_path"),
            "lines": f"{g.get('start_line')}-{g.get('end_line')}",
            "rule_name": g.get("rule_name"),
            "title": g.get("title"),
            "description": str(g.get("description") or "")[:500],
        }
        for i, g in enumerate(gt_issues)
    ]
    pred_compact = [
        {
            "pred_idx": i,
            "file_path": p.get("file_path"),
            "lines": f"{p.get('start_line')}-{p.get('end_line')}",
            "category": p.get("category"),
            "rule_name": p.get("rule_name"),
            "title": str(p.get("title") or "")[:200],
            "description": str(p.get("description") or "")[:500],
        }
        for i, p in enumerate(preds)
    ]
    user_msg = (
        f"## Ground Truth Defects ({len(gt_compact)})\n{json.dumps(gt_compact, indent=2)}\n\n"
        f"## Predicted Findings ({len(pred_compact)})\n{json.dumps(pred_compact, indent=2)}\n\n"
        "Return ONLY the JSON object `{\"matches\": [...]}`."
    )
    resp = chat_completion(
        judge_base_url,
        judge_model,
        [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.0,
        max_tokens=1536,
        seed=42,
        timeout=180.0,
    )
    raw = (resp["choices"][0]["message"].get("content") or "").strip()
    parsed_matches: list[dict[str, Any]] = []
    # Extract JSON
    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", raw)
    for cand in fenced + [raw]:
        i0, i1 = cand.find("{"), cand.rfind("}")
        if i0 != -1 and i1 > i0:
            try:
                obj = json.loads(cand[i0 : i1 + 1])
                if isinstance(obj, dict) and isinstance(obj.get("matches"), list):
                    parsed_matches = obj["matches"]
                    break
            except Exception:
                pass

    # Enforce strict 1-to-1 + valid indices + same-file sanity check
    used_p: set[int] = set()
    used_g: set[int] = set()
    clean_matches: list[dict[str, Any]] = []
    for m in parsed_matches:
        if not isinstance(m, dict):
            continue
        pi = _safe_int(m.get("pred_idx"), -1)
        gi = _safe_int(m.get("gt_idx"), -1)
        if 0 <= pi < len(preds) and 0 <= gi < len(gt_issues) and pi not in used_p and gi not in used_g:
            gt_fp = str(gt_issues[gi].get("file_path") or "").strip()
            if (not gt_fp) or _paths_match(preds[pi].get("file_path", ""), gt_fp):
                used_p.add(pi)
                used_g.add(gi)
                clean_matches.append({"pred_idx": pi, "gt_idx": gi, "reason": str(m.get("reason") or "")[:140]})

    tp = len(clean_matches)
    fp = len(preds) - tp
    fn = len(gt_issues) - tp
    prec = tp / len(preds) if preds else 0.0
    rec = tp / len(gt_issues) if gt_issues else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    func_gt = [i for i, g in enumerate(gt_issues) if not g.get("rule_name")]
    rule_gt = [i for i, g in enumerate(gt_issues) if g.get("rule_name")]
    func_tp = sum(1 for i in func_gt if i in used_g)
    rule_tp = sum(1 for i in rule_gt if i in used_g)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "func_tp": func_tp,
        "func_total": len(func_gt),
        "rule_tp": rule_tp,
        "rule_total": len(rule_gt),
        "matches": clean_matches,
    }


def aggregate_pr_metrics(per_pr: list[dict[str, Any]], key: str = "det_grade") -> dict[str, Any]:
    tp = sum(r[key]["tp"] for r in per_pr)
    fp = sum(r[key]["fp"] for r in per_pr)
    fn = sum(r[key]["fn"] for r in per_pr)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    macro_f1 = sum(r[key]["f1"] for r in per_pr) / max(1, len(per_pr))

    func_tp = sum(r[key]["func_tp"] for r in per_pr)
    func_tot = sum(r[key]["func_total"] for r in per_pr)
    rule_tp = sum(r[key]["rule_tp"] for r in per_pr)
    rule_tot = sum(r[key]["rule_total"] for r in per_pr)

    by_repo: dict[str, dict[str, Any]] = {}
    for r in per_pr:
        repo = r["repo"]
        b = by_repo.setdefault(repo, {"prs": 0, "tp": 0, "fp": 0, "fn": 0})
        b["prs"] += 1
        b["tp"] += r[key]["tp"]
        b["fp"] += r[key]["fp"]
        b["fn"] += r[key]["fn"]
    for repo, b in by_repo.items():
        p = b["tp"] / (b["tp"] + b["fp"]) if (b["tp"] + b["fp"]) > 0 else 0.0
        rc = b["tp"] / (b["tp"] + b["fn"]) if (b["tp"] + b["fn"]) > 0 else 0.0
        b["precision"] = round(p, 4)
        b["recall"] = round(rc, 4)
        b["f1"] = round(2 * p * rc / (p + rc), 4) if (p + rc) > 0 else 0.0

    return {
        "prs": len(per_pr),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "micro_precision": round(prec, 4),
        "micro_recall": round(rec, 4),
        "micro_f1": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "func_bug_recall": round(func_tp / max(1, func_tot), 4),
        "func_bug_tp": func_tp,
        "func_bug_total": func_tot,
        "rule_viol_recall": round(rule_tp / max(1, rule_tot), 4),
        "rule_viol_tp": rule_tp,
        "rule_viol_total": rule_tot,
        "by_repo": by_repo,
    }


def run_qodo_pr_review_eval(
    base_url: str,
    model: str,
    cache_path: Path,
    *,
    max_prs: int = 100,
    workers: int = 12,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Run Qodo/PR-Review-Bench inference + deterministic grading on cached PRs."""
    t0 = time.time()
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    rules_by_repo = cache["rules_by_repo"]
    prs = cache["prs"][:max_prs]

    def _review_one(pr: dict[str, Any]) -> dict[str, Any]:
        ts = time.time()
        rules = rules_by_repo.get(pr["repo"], [])
        user_prompt = build_pr_review_user_prompt(pr, rules)
        try:
            resp = chat_completion(
                base_url,
                model,
                [
                    {"role": "system", "content": PR_REVIEW_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                timeout=240.0,
            )
            ch = resp["choices"][0]
            msg = ch["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
            finish_reason = ch.get("finish_reason") or ""
            usage = resp.get("usage") or {}
            preds, parsed_ok = parse_findings_json(content)
            det = grade_pr_deterministic(preds, pr["issues"])
            return {
                "idx": pr["idx"],
                "repo": pr["repo"],
                "pr_number": pr["pr_number"],
                "pr_url": pr["pr_url"],
                "gt_count": len(pr["issues"]),
                "pred_count": len(preds),
                "parsed_ok": parsed_ok,
                "finish_reason": finish_reason,
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "reasoning_chars": len(reasoning),
                "elapsed_s": round(time.time() - ts, 1),
                "preds": preds,
                "raw_content_preview": content[:800],
                "det_grade": det,
                "error": None,
            }
        except Exception as e:
            det = grade_pr_deterministic([], pr["issues"])
            return {
                "idx": pr["idx"],
                "repo": pr["repo"],
                "pr_number": pr["pr_number"],
                "pr_url": pr["pr_url"],
                "gt_count": len(pr["issues"]),
                "pred_count": 0,
                "parsed_ok": False,
                "finish_reason": "error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_chars": 0,
                "elapsed_s": round(time.time() - ts, 1),
                "preds": [],
                "raw_content_preview": "",
                "det_grade": det,
                "error": str(e)[:300],
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_review_one, prs))
    rows.sort(key=lambda r: r["idx"])

    agg = aggregate_pr_metrics(rows, "det_grade")
    parse_rate = sum(1 for r in rows if r["parsed_ok"]) / max(1, len(rows))
    trunc_rate = sum(1 for r in rows if r["finish_reason"] == "length") / max(1, len(rows))
    avg_preds = sum(r["pred_count"] for r in rows) / max(1, len(rows))
    avg_ctoks = sum(r["completion_tokens"] for r in rows) / max(1, len(rows))

    return {
        "benchmark": "Qodo/PR-Review-Bench",
        "elapsed_s": round(time.time() - t0, 1),
        "parse_rate": round(parse_rate, 4),
        "truncation_rate": round(trunc_rate, 4),
        "avg_preds_per_pr": round(avg_preds, 2),
        "avg_gt_per_pr": round(sum(r["gt_count"] for r in rows) / max(1, len(rows)), 2),
        "avg_completion_tokens": round(avg_ctoks, 1),
        "deterministic": agg,
        "per_pr": rows,
    }


def judge_qodo_predictions(
    qodo_result: dict[str, Any],
    cache_path: Path,
    judge_base_url: str,
    judge_model: str,
    workers: int = 12,
) -> dict[str, Any]:
    """Run independent frozen LLM judge on saved Qodo PR-Review predictions."""
    t0 = time.time()
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    gt_by_idx = {pr["idx"]: pr["issues"] for pr in cache["prs"]}
    rows = qodo_result["per_pr"]

    def _judge_one(row: dict[str, Any]) -> dict[str, Any]:
        gt = gt_by_idx[row["idx"]]
        try:
            jg = grade_pr_with_judge(judge_base_url, judge_model, row["preds"], gt)
        except Exception as e:
            jg = grade_pr_deterministic([], gt)
            jg["judge_error"] = str(e)[:200]
        row["judge_grade"] = jg
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(_judge_one, rows))

    qodo_result["judge_model"] = judge_model
    qodo_result["judge_elapsed_s"] = round(time.time() - t0, 1)
    qodo_result["llm_judge"] = aggregate_pr_metrics(rows, "judge_grade")
    return qodo_result


# ---------------------------------------------------------------------------
# Suite 2: Fresh Unseen Multi-Language Agentic Repo Repair (10 Tasks)
# ---------------------------------------------------------------------------

FRESH_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Find files matching a glob pattern inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern such as '**/*.py' or '*'"},
                    "path": {"type": "string", "description": "Optional relative directory inside workspace"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search file contents in the workspace using a regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace an exact string in a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "oldString": {"type": "string"},
                    "newString": {"type": "string"},
                    "replaceAll": {"type": "boolean"},
                },
                "required": ["filePath", "oldString", "newString"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write or overwrite a file with full contents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["filePath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command in the workspace root directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]


@dataclass
class FreshRepoTask:
    task_id: str
    category: str  # python | c_systems | cross_lang_port
    prompt: str
    files: dict[str, str]
    hidden_verify_cmd: str
    hidden_files: dict[str, str]


def build_fresh_multilang_tasks() -> list[FreshRepoTask]:
    """10 brand-new unseen multi-file repos across Python, C, and C->Python porting."""
    tasks: list[FreshRepoTask] = []

    # 1. Python: Async Singleflight Cache (concurrent error propagation + stale eviction)
    tasks.append(
        FreshRepoTask(
            task_id="py_async_coalesce",
            category="python",
            prompt=(
                "The async singleflight cache in `coalesce/cache.py` fails tests in `tests/test_coalesce.py`. "
                "Inspect the codebase, fix all bugs so concurrent callers coalesce cleanly, errors do NOT poison "
                "future calls, and TTL expiration evicts stale entries properly. Run pytest to verify before finishing."
            ),
            files={
                "coalesce/__init__.py": "from .cache import SingleflightCache\n",
                "coalesce/cache.py": '''import asyncio
import time
from typing import Any, Awaitable, Callable


class SingleflightCache:
    """Async cache that deduplicates concurrent in-flight fetches per key."""

    def __init__(self, ttl_seconds: float = 60.0):
        self.ttl = ttl_seconds
        self._values: dict[str, tuple[float, Any]] = {}
        self._inflight: dict[str, asyncio.Future] = {}

    async def get_or_load(self, key: str, loader: Callable[[], Awaitable[Any]]) -> Any:
        now = time.monotonic()
        if key in self._values:
            ts, val = self._values[key]
            if now - ts <= self.ttl:
                return val

        if key in self._inflight:
            return await self._inflight[key]

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        self._inflight[key] = fut

        # BUG 1: If loader() raises, fut is never failed and stays in _inflight forever,
        # deadlocking concurrent waiters and poisoning subsequent calls!
        # BUG 2: When ttl == 0, `now - ts <= 0` can return cached entry on same clock tick;
        # should require strictly `now < expires_at` (and if ttl <= 0, never cache).
        val = await loader()
        self._values[key] = (time.monotonic(), val)
        fut.set_result(val)
        del self._inflight[key]
        return val
''',
                "tests/test_coalesce.py": '''import asyncio
from coalesce.cache import SingleflightCache


def test_coalesce_concurrent_calls():
    async def run():
        cache = SingleflightCache(ttl_seconds=10.0)
        calls = 0

        async def loader():
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.03)
            return 42

        res = await asyncio.gather(*(cache.get_or_load("k", loader) for _ in range(5)))
        assert res == [42] * 5
        assert calls == 1

    asyncio.run(run())


def test_error_does_not_poison_or_deadlock():
    async def run():
        cache = SingleflightCache(ttl_seconds=10.0)
        attempts = 0

        async def flaky():
            nonlocal attempts
            attempts += 1
            await asyncio.sleep(0.02)
            if attempts == 1:
                raise ValueError("boom")
            return "recovered"

        results = await asyncio.gather(
            cache.get_or_load("x", flaky),
            cache.get_or_load("x", flaky),
            return_exceptions=True,
        )
        assert all(isinstance(r, ValueError) for r in results)
        assert await cache.get_or_load("x", flaky) == "recovered"

    asyncio.run(run())
''',
            },
            hidden_files={
                "tests/_hidden_coalesce.py": '''import asyncio
from coalesce.cache import SingleflightCache


def test_hidden_ttl_and_cancellation():
    async def run():
        # Zero TTL must never serve stale cached value
        c0 = SingleflightCache(ttl_seconds=0.0)
        n = 0
        async def inc():
            nonlocal n
            n += 1
            return n
        assert await c0.get_or_load("a", inc) == 1
        assert await c0.get_or_load("a", inc) == 2

        # Short TTL expiry
        c1 = SingleflightCache(ttl_seconds=0.04)
        m = 0
        async def inc2():
            nonlocal m
            m += 1
            return m
        assert await c1.get_or_load("b", inc2) == 1
        await asyncio.sleep(0.06)
        assert await c1.get_or_load("b", inc2) == 2

        # Error propagation to 4 waiters then clean recovery
        c2 = SingleflightCache(ttl_seconds=5.0)
        k = 0
        async def fail_once():
            nonlocal k
            k += 1
            await asyncio.sleep(0.02)
            if k == 1:
                raise RuntimeError("transient")
            return "ok"
        res = await asyncio.gather(*(c2.get_or_load("z", fail_once) for _ in range(4)), return_exceptions=True)
        assert len(res) == 4 and all(isinstance(r, RuntimeError) for r in res)
        assert await c2.get_or_load("z", fail_once) == "ok"

    asyncio.run(run())
'''
            },
            hidden_verify_cmd="python3 -m pytest -q tests/_hidden_coalesce.py",
        )
    )

    # 2. Python: Write-Ahead Log KV Store (torn-write recovery + tombstone compaction)
    tasks.append(
        FreshRepoTask(
            task_id="py_wal_kv",
            category="python",
            prompt=(
                "The write-ahead log KV store in `walkv/` fails recovery and compaction tests in `tests/test_wal.py`. "
                "Find and fix the bugs in `walkv/wal.py` and `walkv/store.py` so partial/corrupted trailing records are safely "
                "truncated on recovery, deletions survive reload and compaction, and checksums validate integrity. Run pytest to verify."
            ),
            files={
                "walkv/__init__.py": "from .store import WALStore\n",
                "walkv/wal.py": '''import json
import zlib
from pathlib import Path


def encode_record(op: str, key: str, value: str | None = None) -> bytes:
    payload = json.dumps({"op": op, "k": key, "v": value}, separators=(",", ":")).encode("utf-8")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return f"{crc:08x}:{len(payload)}:".encode("ascii") + payload + b"\\n"


def read_records(path: Path) -> tuple[list[dict], int]:
    """Read valid records and return (records, valid_byte_offset)."""
    if not path.exists():
        return [], 0
    raw = path.read_bytes()
    records: list[dict] = []
    pos = 0
    while pos < len(raw):
        nl = raw.find(b"\\n", pos)
        if nl == -1:
            # BUG 1: raises instead of stopping cleanly at torn trailing record!
            raise ValueError("Truncated WAL record")
        line = raw[pos:nl]
        parts = line.split(b":", 2)
        if len(parts) != 3:
            raise ValueError("Corrupt WAL header")
        crc_hex, length_b, payload = parts
        expected_crc = int(crc_hex, 16)
        expected_len = int(length_b)
        if len(payload) != expected_len or (zlib.crc32(payload) & 0xFFFFFFFF) != expected_crc:
            raise ValueError("CRC mismatch")
        records.append(json.loads(payload.decode("utf-8")))
        pos = nl + 1
    return records, pos
''',
                "walkv/store.py": '''from pathlib import Path
from .wal import encode_record, read_records


class WALStore:
    def __init__(self, log_path: str | Path):
        self.path = Path(log_path)
        self._data: dict[str, str] = {}
        self._recover()

    def _recover(self) -> None:
        records, valid_offset = read_records(self.path)
        for rec in records:
            if rec["op"] == "PUT":
                self._data[rec["k"]] = rec["v"]
            # BUG 2: DEL tombstones ignored during recovery!
        if self.path.exists() and self.path.stat().st_size > valid_offset:
            with self.path.open("r+b") as f:
                f.truncate(valid_offset)

    def put(self, key: str, value: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as f:
            f.write(encode_record("PUT", key, value))
        self._data[key] = value

    def delete(self, key: str) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("ab") as f:
            f.write(encode_record("DEL", key, None))
        self._data.pop(key, None)

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def compact(self) -> None:
        tmp = self.path.with_suffix(".compact")
        with tmp.open("wb") as f:
            for k, v in self._data.items():
                f.write(encode_record("PUT", k, v))
        tmp.replace(self.path)
''',
                "tests/test_wal.py": '''from walkv.store import WALStore


def test_put_delete_recover(tmp_path):
    p = tmp_path / "db.wal"
    s = WALStore(p)
    s.put("a", "1")
    s.put("b", "2")
    s.delete("a")
    s2 = WALStore(p)
    assert s2.get("a") is None
    assert s2.get("b") == "2"


def test_torn_tail_recovery(tmp_path):
    p = tmp_path / "db.wal"
    s = WALStore(p)
    s.put("k1", "v1")
    with p.open("ab") as f:
        f.write(b"deadbeef:99:{\"op\":\"PUT\"")  # simulated crash mid-write
    s2 = WALStore(p)
    assert s2.get("k1") == "v1"
    s2.put("k2", "v2")
    s3 = WALStore(p)
    assert s3.get("k1") == "v1"
    assert s3.get("k2") == "v2"
''',
            },
            hidden_files={
                "tests/_hidden_wal.py": '''from walkv.store import WALStore


def test_hidden_corrupt_crc_tail_and_compaction(tmp_path):
    p = tmp_path / "db.wal"
    s = WALStore(p)
    for i in range(20):
        s.put(f"k{i}", f"v{i}")
    for i in range(0, 20, 2):
        s.delete(f"k{i}")
    s.put("multi:colon", "a:b:c")
    # Corrupt tail with bad CRC + newline
    with p.open("ab") as f:
        f.write(b"00000000:10:corrupted!\\n")
    s2 = WALStore(p)
    assert s2.get("multi:colon") == "a:b:c"
    for i in range(20):
        assert s2.get(f"k{i}") == (None if i % 2 == 0 else f"v{i}")
    s2.compact()
    s3 = WALStore(p)
    assert s3.get("multi:colon") == "a:b:c"
    for i in range(20):
        assert s3.get(f"k{i}") == (None if i % 2 == 0 else f"v{i}")
'''
            },
            hidden_verify_cmd="python3 -m pytest -q tests/_hidden_wal.py",
        )
    )

    # 3. Python: DAG Task Scheduler (diamond double-exec + cycle detection + failure propagation)
    tasks.append(
        FreshRepoTask(
            task_id="py_dag_scheduler",
            category="python",
            prompt=(
                "The DAG task scheduler in `dagrun/` fails tests in `tests/test_dag.py`. "
                "Fix cycle detection, ensure diamond-dependency nodes run exactly once AFTER all parents succeed, "
                "and skip downstream dependents if an upstream task fails. Verify with pytest."
            ),
            files={
                "dagrun/__init__.py": "from .scheduler import DAGScheduler, CycleError\n",
                "dagrun/scheduler.py": '''from collections import defaultdict, deque
from typing import Any, Callable


class CycleError(ValueError):
    pass


class DAGScheduler:
    def __init__(self) -> None:
        self._tasks: dict[str, Callable[[dict[str, Any]], Any]] = {}
        self._deps: dict[str, set[str]] = defaultdict(set)

    def add_task(self, name: str, fn: Callable[[dict[str, Any]], Any], deps: list[str] | None = None) -> None:
        self._tasks[name] = fn
        for d in deps or []:
            self._deps[name].add(d)

    def topo_order(self) -> list[str]:
        # Validate unknown dependencies
        for t, ds in self._deps.items():
            for d in ds:
                if d not in self._tasks:
                    raise KeyError(f"Unknown dependency: {d}")

        # BUG 1: edge direction inverted and no cycle check!
        indeg = {t: len(self._deps[t]) for t in self._tasks}
        children: dict[str, list[str]] = defaultdict(list)
        for t, ds in self._deps.items():
            for d in ds:
                children[d].append(t)

        q = deque(sorted(t for t, deg in indeg.items() if deg == 0))
        order: list[str] = []
        while q:
            u = q.popleft()
            order.append(u)
            for v in sorted(children[u]):
                # BUG 2: appends v before indeg reaches 0 (runs diamond nodes twice!)
                indeg[v] -= 1
                q.append(v)
        return order

    def run(self) -> tuple[dict[str, Any], dict[str, str]]:
        order = self.topo_order()
        results: dict[str, Any] = {}
        status: dict[str, str] = {}
        for t in order:
            # BUG 3: does not skip tasks whose dependencies failed or were skipped!
            try:
                dep_vals = {d: results[d] for d in self._deps[t]}
                results[t] = self._tasks[t](dep_vals)
                status[t] = "ok"
            except Exception:
                status[t] = "failed"
        return results, status
''',
                "tests/test_dag.py": '''import pytest
from dagrun.scheduler import DAGScheduler, CycleError


def test_diamond_runs_once():
    dag = DAGScheduler()
    counts = {"a": 0, "b": 0, "c": 0, "d": 0}
    dag.add_task("a", lambda _: (counts.__setitem__("a", counts["a"] + 1) or 10))
    dag.add_task("b", lambda d: (counts.__setitem__("b", counts["b"] + 1) or d["a"] + 1), ["a"])
    dag.add_task("c", lambda d: (counts.__setitem__("c", counts["c"] + 1) or d["a"] + 2), ["a"])
    dag.add_task("d", lambda d: (counts.__setitem__("d", counts["d"] + 1) or d["b"] + d["c"]), ["b", "c"])
    res, st = dag.run()
    assert res["d"] == 23
    assert counts == {"a": 1, "b": 1, "c": 1, "d": 1}
    assert all(v == "ok" for v in st.values())


def test_cycle_raises():
    dag = DAGScheduler()
    dag.add_task("a", lambda _: 1, ["b"])
    dag.add_task("b", lambda _: 2, ["a"])
    with pytest.raises(CycleError):
        dag.topo_order()
''',
            },
            hidden_files={
                "tests/_hidden_dag.py": '''import pytest
from dagrun.scheduler import DAGScheduler, CycleError


def test_hidden_failure_propagation_and_deep_diamond():
    dag = DAGScheduler()
    ran = []
    dag.add_task("root", lambda _: (ran.append("root") or 1))
    def bad(_):
        ran.append("bad")
        raise RuntimeError("boom")
    dag.add_task("bad", bad, ["root"])
    dag.add_task("good", lambda d: (ran.append("good") or d["root"] + 5), ["root"])
    dag.add_task("join", lambda d: (ran.append("join") or d["bad"] + d["good"]), ["bad", "good"])
    dag.add_task("after_join", lambda d: (ran.append("after_join") or 99), ["join"])

    res, st = dag.run()
    assert st["root"] == "ok"
    assert st["bad"] == "failed"
    assert st["good"] == "ok" and res["good"] == 6
    assert st["join"] == "skipped"
    assert st["after_join"] == "skipped"
    assert "join" not in ran and "after_join" not in ran

    # 3-node cycle
    c = DAGScheduler()
    c.add_task("x", lambda _: 1, ["z"])
    c.add_task("y", lambda _: 2, ["x"])
    c.add_task("z", lambda _: 3, ["y"])
    with pytest.raises(CycleError):
        c.run()
'''
            },
            hidden_verify_cmd="python3 -m pytest -q tests/_hidden_dag.py",
        )
    )

    # 4. Python: Radix HTTP Router (precedence: static > param > wildcard + trailing slash)
    tasks.append(
        FreshRepoTask(
            task_id="py_http_router",
            category="python",
            prompt=(
                "The HTTP router in `httprouter/router.py` fails precedence and wildcard routing tests in `tests/test_router.py`. "
                "Ensure route resolution strictly prefers static segments over `:param` segments over `*wildcard` segments "
                "(with backtracking when a static branch doesn't match deeper segments), normalizes trailing slashes, "
                "and captures wildcard paths cleanly. Verify with pytest."
            ),
            files={
                "httprouter/__init__.py": "from .router import Router\n",
                "httprouter/router.py": '''from dataclasses import dataclass, field
from typing import Any


@dataclass
class _Node:
    static: dict[str, "_Node"] = field(default_factory=dict)
    param_name: str | None = None
    param_child: "_Node | None" = None
    wild_name: str | None = None
    wild_child: "_Node | None" = None
    handlers: dict[str, Any] = field(default_factory=dict)


class Router:
    def __init__(self) -> None:
        self._root = _Node()

    @staticmethod
    def _split(path: str) -> list[str]:
        p = path.strip()
        if not p.startswith("/"):
            p = "/" + p
        # BUG 1: does not normalize trailing slash for non-root paths
        if p == "/":
            return []
        return [seg for seg in p.split("/") if seg != ""] if p != "/" else []

    def add(self, method: str, path: str, handler: Any) -> None:
        node = self._root
        segs = [s for s in path.strip().split("/") if s]
        for seg in segs:
            if seg.startswith(":"):
                if node.param_child is None:
                    node.param_name = seg[1:]
                    node.param_child = _Node()
                node = node.param_child
            elif seg.startswith("*"):
                if node.wild_child is None:
                    node.wild_name = seg[1:] or "wildcard"
                    node.wild_child = _Node()
                node = node.wild_child
                break
            else:
                node = node.static.setdefault(seg, _Node())
        node.handlers[method.upper()] = handler

    def match(self, method: str, path: str) -> tuple[Any, dict[str, str]] | None:
        method = method.upper()
        # BUG 2: greedy iterative loop without backtracking fails when a static
        # prefix exists (e.g. /users/me/settings) while matching /users/me/posts
        # against /users/:id/posts! Also ignores wildcard capture.
        segs = [s for s in path.strip().split("/") if s]
        node = self._root
        params: dict[str, str] = {}
        for seg in segs:
            if seg in node.static:
                node = node.static[seg]
            elif node.param_child is not None:
                params[node.param_name or "param"] = seg
                node = node.param_child
            else:
                return None
        if method in node.handlers:
            return node.handlers[method], params
        return None
''',
                "tests/test_router.py": '''from httprouter.router import Router


def test_precedence_and_backtracking():
    r = Router()
    r.add("GET", "/users/new", "static_new")
    r.add("GET", "/users/:id", "user_by_id")
    r.add("GET", "/users/me/settings", "my_settings")
    r.add("GET", "/users/:id/posts", "user_posts")
    r.add("GET", "/files/*filepath", "serve_file")

    assert r.match("GET", "/users/new") == ("static_new", {})
    assert r.match("GET", "/users/42") == ("user_by_id", {"id": "42"})
    # Must backtrack from static "me" to ":id" to match /users/:id/posts!
    assert r.match("GET", "/users/me/posts") == ("user_posts", {"id": "me"})
    assert r.match("GET", "/files/a/b/c.txt") == ("serve_file", {"filepath": "a/b/c.txt"})
''',
            },
            hidden_files={
                "tests/_hidden_router.py": '''from httprouter.router import Router


def test_hidden_router_edge_cases():
    r = Router()
    r.add("GET", "/", "root")
    r.add("GET", "/api/v1/items/", "list_items")
    r.add("POST", "/api/v1/items/:id", "update_item")
    r.add("GET", "/api/v1/items/special/detail", "special_detail")
    r.add("GET", "/api/v1/items/:id/summary", "item_summary")
    r.add("GET", "/api/*rest", "api_fallback")

    assert r.match("GET", "/") == ("root", {})
    assert r.match("GET", "/api/v1/items") == ("list_items", {})
    assert r.match("GET", "/api/v1/items/") == ("list_items", {})
    assert r.match("GET", "/api/v1/items/special/detail") == ("special_detail", {})
    assert r.match("GET", "/api/v1/items/special/summary") == ("item_summary", {"id": "special"})
    # Wrong HTTP method falls back to wildcard GET /api/*rest
    assert r.match("GET", "/api/v1/items/99") == ("api_fallback", {"rest": "v1/items/99"})
    assert r.match("POST", "/api/v1/items/99") == ("update_item", {"id": "99"})
    assert r.match("DELETE", "/api/v1/items/99") is None
'''
            },
            hidden_verify_cmd="python3 -m pytest -q tests/_hidden_router.py",
        )
    )

    # 5. Python: Double-Entry SQLite Accounting Ledger (atomic rollback + overdraft guard + integer cents)
    tasks.append(
        FreshRepoTask(
            task_id="py_sql_ledger",
            category="python",
            prompt=(
                "The SQLite double-entry ledger in `ledger/store.py` has bugs exposed by `tests/test_ledger.py`. "
                "Fix transfer atomicity (rollback on error or insufficient funds), eliminate float precision drift by "
                "using integer cents internally, reject non-positive or self transfers, and ensure total conservation of money. "
                "Run pytest to verify."
            ),
            files={
                "ledger/__init__.py": "from .store import Ledger, InsufficientFundsError\n",
                "ledger/store.py": '''import sqlite3
from decimal import Decimal, ROUND_HALF_UP


class InsufficientFundsError(ValueError):
    pass


class Ledger:
    def __init__(self, db_path: str = ":memory:") -> None:
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS accounts (name TEXT PRIMARY KEY, balance REAL NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS entries ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, src TEXT, dst TEXT, amount REAL)"
        )
        self.conn.commit()

    def create_account(self, name: str, initial_balance: str | Decimal | float = "0.00") -> None:
        bal = float(initial_balance)
        self.conn.execute("INSERT INTO accounts(name, balance) VALUES (?, ?)", (name, bal))
        self.conn.commit()

    def balance(self, name: str) -> Decimal:
        row = self.conn.execute("SELECT balance FROM accounts WHERE name = ?", (name,)).fetchone()
        if row is None:
            raise KeyError(f"Unknown account: {name}")
        return Decimal(str(row[0])).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    def transfer(self, src: str, dst: str, amount: str | Decimal | float) -> None:
        amt = float(amount)
        # BUG 1: float arithmetic drifts over many 0.01/0.10 transfers!
        # BUG 2: doesn't reject amt <= 0 or src == dst!
        # BUG 3: commits debit before checking dst exists -> money vanishes on missing dst!
        src_bal = self.conn.execute("SELECT balance FROM accounts WHERE name = ?", (src,)).fetchone()
        if src_bal is None:
            raise KeyError(f"Unknown account: {src}")
        if src_bal[0] < amt:
            raise InsufficientFundsError("insufficient funds")
        self.conn.execute("UPDATE accounts SET balance = balance - ? WHERE name = ?", (amt, src))
        self.conn.commit()
        dst_bal = self.conn.execute("SELECT balance FROM accounts WHERE name = ?", (dst,)).fetchone()
        if dst_bal is None:
            raise KeyError(f"Unknown account: {dst}")
        self.conn.execute("UPDATE accounts SET balance = balance + ? WHERE name = ?", (amt, dst))
        self.conn.execute("INSERT INTO entries(src, dst, amount) VALUES (?, ?, ?)", (src, dst, amt))
        self.conn.commit()
''',
                "tests/test_ledger.py": '''from decimal import Decimal
import pytest
from ledger.store import Ledger, InsufficientFundsError


def test_atomic_rollback_on_missing_dst():
    led = Ledger()
    led.create_account("alice", "100.00")
    with pytest.raises(KeyError):
        led.transfer("alice", "ghost", "40.00")
    assert led.balance("alice") == Decimal("100.00")


def test_exact_decimal_no_float_drift():
    led = Ledger()
    led.create_account("a", "10.00")
    led.create_account("b", "0.00")
    for _ in range(100):
        led.transfer("a", "b", "0.10")
    assert led.balance("a") == Decimal("0.00")
    assert led.balance("b") == Decimal("10.00")
''',
            },
            hidden_files={
                "tests/_hidden_ledger.py": '''from decimal import Decimal
import pytest
from ledger.store import Ledger, InsufficientFundsError


def test_hidden_ledger_invariants():
    led = Ledger()
    led.create_account("a", "1.00")
    led.create_account("b", "0.00")
    for _ in range(100):
        led.transfer("a", "b", "0.01")
    assert led.balance("a") == Decimal("0.00")
    assert led.balance("b") == Decimal("1.00")
    with pytest.raises(InsufficientFundsError):
        led.transfer("a", "b", "0.01")
    with pytest.raises(ValueError):
        led.transfer("b", "a", "0.00")
    with pytest.raises(ValueError):
        led.transfer("b", "a", "-1.00")
    with pytest.raises(ValueError):
        led.transfer("b", "b", "0.10")
    assert led.balance("b") == Decimal("1.00")
'''
            },
            hidden_verify_cmd="python3 -m pytest -q tests/_hidden_ledger.py",
        )
    )

    # 6. C Systems: Wrap-around Byte Ring Buffer (gcc -Wall -Wextra -Werror)
    tasks.append(
        FreshRepoTask(
            task_id="c_ringbuf",
            category="c_systems",
            prompt=(
                "The C byte ring buffer in `ringbuf.h` / `ringbuf.c` fails `test_ringbuf.c` when compiled with "
                "`gcc -Wall -Wextra -Werror -O2 ringbuf.c test_ringbuf.c -o test_ringbuf && ./test_ringbuf`. "
                "Fix the wrap-around write/read split copy and size accounting bugs cleanly with zero compiler warnings."
            ),
            files={
                "ringbuf.h": '''#ifndef RINGBUF_H
#define RINGBUF_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t head;
    size_t tail;
    size_t len;
} ringbuf_t;

void rb_init(ringbuf_t *rb, uint8_t *storage, size_t cap);
size_t rb_len(const ringbuf_t *rb);
size_t rb_free(const ringbuf_t *rb);
size_t rb_write(ringbuf_t *rb, const uint8_t *src, size_t n);
size_t rb_read(ringbuf_t *rb, uint8_t *dst, size_t n);
#endif
''',
                "ringbuf.c": '''#include "ringbuf.h"
#include <string.h>

void rb_init(ringbuf_t *rb, uint8_t *storage, size_t cap) {
    rb->buf = storage;
    rb->cap = cap;
    rb->head = 0;
    rb->tail = 0;
    rb->len = 0;
}

size_t rb_len(const ringbuf_t *rb) { return rb->len; }
size_t rb_free(const ringbuf_t *rb) { return rb->cap - rb->len; }

size_t rb_write(ringbuf_t *rb, const uint8_t *src, size_t n) {
    size_t avail = rb_free(rb);
    if (n > avail) n = avail;
    if (n == 0) return 0;
    // BUG 1: single memcpy overflows past rb->buf + rb->cap when wrapping!
    memcpy(rb->buf + rb->tail, src, n);
    rb->tail = (rb->tail + n) % rb->cap;
    rb->len += n;
    return n;
}

size_t rb_read(ringbuf_t *rb, uint8_t *dst, size_t n) {
    if (n > rb->len) n = rb->len;
    if (n == 0) return 0;
    // BUG 2: single memcpy reads past rb->buf + rb->cap when wrapping!
    memcpy(dst, rb->buf + rb->head, n);
    rb->head = (rb->head + n) % rb->cap;
    rb->len -= n;
    return n;
}
''',
                "test_ringbuf.c": '''#include "ringbuf.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint8_t storage[8];
    ringbuf_t rb;
    rb_init(&rb, storage, sizeof(storage));

    const uint8_t a[] = "abcdef";
    assert(rb_write(&rb, a, 6) == 6);
    uint8_t out[16] = {0};
    assert(rb_read(&rb, out, 4) == 4);
    assert(memcmp(out, "abcd", 4) == 0);

    // Now head=4, tail=6, len=2, free=6 -> writing 5 bytes MUST wrap around!
    const uint8_t b[] = "12345";
    assert(rb_write(&rb, b, 5) == 5);
    assert(rb_len(&rb) == 7);

    memset(out, 0, sizeof(out));
    assert(rb_read(&rb, out, 7) == 7);
    assert(memcmp(out, "ef12345", 7) == 0);
    assert(rb_len(&rb) == 0);
    printf("PASS\\n");
    return 0;
}
''',
            },
            hidden_files={
                "_hidden_test_rb.c": '''#include "ringbuf.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint8_t storage[13];
    ringbuf_t rb;
    rb_init(&rb, storage, sizeof(storage));

    uint8_t expected[500];
    uint8_t got[500];
    for (int i = 0; i < 500; i++) expected[i] = (uint8_t)((i * 37 + 11) & 0xFF);

    size_t wi = 0, ri = 0;
    while (ri < 500) {
        if (wi < 500) {
            size_t chunk = (wi % 7) + 1;
            if (wi + chunk > 500) chunk = 500 - wi;
            wi += rb_write(&rb, expected + wi, chunk);
        }
        size_t rchunk = (ri % 5) + 1;
        if (ri + rchunk > 500) rchunk = 500 - ri;
        ri += rb_read(&rb, got + ri, rchunk);
    }
    assert(rb_len(&rb) == 0);
    assert(memcmp(expected, got, 500) == 0);
    // Test overfill clamping
    uint8_t big[32];
    memset(big, 0x5A, sizeof(big));
    assert(rb_write(&rb, big, 32) == 13);
    assert(rb_free(&rb) == 0);
    assert(rb_write(&rb, big, 1) == 0);
    printf("HIDDEN PASS\\n");
    return 0;
}
'''
            },
            hidden_verify_cmd="gcc -Wall -Wextra -Werror -fsanitize=address,undefined -O1 ringbuf.c _hidden_test_rb.c -o _hidden_rb && ./_hidden_rb",
        )
    )

    # 7. C Systems: Binary Min-Heap Priority Queue (sift-down + dynamic resize)
    tasks.append(
        FreshRepoTask(
            task_id="c_minheap",
            category="c_systems",
            prompt=(
                "The C binary min-heap in `heap.h` / `heap.c` fails `test_heap.c` when compiled with "
                "`gcc -Wall -Wextra -Werror -O2 heap.c test_heap.c -o test_heap && ./test_heap`. "
                "Fix the sift-down child-selection / boundary bugs and dynamic growth bug cleanly."
            ),
            files={
                "heap.h": '''#ifndef HEAP_H
#define HEAP_H
#include <stddef.h>

typedef struct {
    int *data;
    size_t len;
    size_t cap;
} minheap_t;

void heap_init(minheap_t *h);
void heap_free(minheap_t *h);
int heap_push(minheap_t *h, int val);
int heap_pop(minheap_t *h, int *out);
#endif
''',
                "heap.c": '''#include "heap.h"
#include <stdlib.h>

void heap_init(minheap_t *h) {
    h->data = NULL;
    h->len = 0;
    h->cap = 0;
}

void heap_free(minheap_t *h) {
    free(h->data);
    h->data = NULL;
    h->len = 0;
    h->cap = 0;
}

int heap_push(minheap_t *h, int val) {
    if (h->len == h->cap) {
        size_t new_cap = h->cap == 0 ? 4 : h->cap * 2;
        int *nd = (int *)realloc(h->data, new_cap * sizeof(int));
        if (!nd) return -1;
        h->data = nd;
        // BUG 1: forgot to update h->cap = new_cap!
    }
    size_t i = h->len++;
    h->data[i] = val;
    while (i > 0) {
        size_t p = (i - 1) / 2;
        if (h->data[p] <= h->data[i]) break;
        int tmp = h->data[p];
        h->data[p] = h->data[i];
        h->data[i] = tmp;
        i = p;
    }
    return 0;
}

int heap_pop(minheap_t *h, int *out) {
    if (h->len == 0) return -1;
    *out = h->data[0];
    h->len--;
    if (h->len == 0) return 0;
    h->data[0] = h->data[h->len];
    size_t i = 0;
    for (;;) {
        size_t l = 2 * i + 1;
        size_t r = 2 * i + 2;
        size_t best = i;
        // BUG 2: uses `<=` instead of `<` -> reads out of bounds, and compares r against i instead of best!
        if (l <= h->len && h->data[l] < h->data[best]) best = l;
        if (r < h->len && h->data[r] < h->data[i]) best = r;
        if (best == i) break;
        int tmp = h->data[i];
        h->data[i] = h->data[best];
        h->data[best] = tmp;
        i = best;
    }
    return 0;
}
''',
                "test_heap.c": '''#include "heap.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    minheap_t h;
    heap_init(&h);
    int vals[] = {9, 4, 7, 1, 8, 2, 6, 3, 5, 0, -5, 100, -5};
    int n = (int)(sizeof(vals) / sizeof(vals[0]));
    for (int i = 0; i < n; i++) assert(heap_push(&h, vals[i]) == 0);
    int prev = -1000000, cur = 0;
    for (int i = 0; i < n; i++) {
        assert(heap_pop(&h, &cur) == 0);
        assert(cur >= prev);
        prev = cur;
    }
    assert(heap_pop(&h, &cur) == -1);
    heap_free(&h);
    printf("PASS\\n");
    return 0;
}
''',
            },
            hidden_files={
                "_hidden_test_heap.c": '''#include "heap.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    minheap_t h;
    heap_init(&h);
    unsigned int seed = 123456789u;
    for (int i = 0; i < 400; i++) {
        seed = seed * 1103515245u + 12345u;
        int v = (int)((seed >> 16) & 0x7FFF) - 16384;
        assert(heap_push(&h, v) == 0);
    }
    int prev = -1000000, cur = 0;
    for (int i = 0; i < 400; i++) {
        assert(heap_pop(&h, &cur) == 0);
        assert(cur >= prev);
        prev = cur;
    }
    assert(heap_pop(&h, &cur) == -1);
    heap_free(&h);
    printf("HIDDEN PASS\\n");
    return 0;
}
'''
            },
            hidden_verify_cmd="gcc -Wall -Wextra -Werror -fsanitize=address,undefined -O1 heap.c _hidden_test_heap.c -o _hidden_heap && ./_hidden_heap",
        )
    )

    # 8. C Systems: Strict JSON String & Number Scanner
    tasks.append(
        FreshRepoTask(
            task_id="c_json_scan",
            category="c_systems",
            prompt=(
                "The strict JSON token scanner in `jscan.h` / `jscan.c` fails `test_jscan.c` under "
                "`gcc -Wall -Wextra -Werror -O2 jscan.c test_jscan.c -o test_jscan && ./test_jscan`. "
                "Fix string escape handling (`\\\"`, `\\\\`, unescaped control char rejection) and strict JSON number "
                "validation (reject leading zeros like `01`, trailing dots like `1.`, incomplete exponents like `1e+`, "
                "while accepting valid negative/fractional/scientific numbers). Verify with gcc."
            ),
            files={
                "jscan.h": '''#ifndef JSCAN_H
#define JSCAN_H
#include <stddef.h>

typedef enum {
    JTOK_EOF = 0,
    JTOK_STRING,
    JTOK_NUMBER,
    JTOK_ERROR
} jtok_kind_t;

typedef struct {
    jtok_kind_t kind;
    const char *start;
    size_t len;
} jtok_t;

jtok_t jscan_next(const char **cursor);
#endif
''',
                "jscan.c": '''#include "jscan.h"
#include <ctype.h>

static int is_digit(char c) { return c >= '0' && c <= '9'; }

jtok_t jscan_next(const char **cursor) {
    const char *p = *cursor;
    while (*p == ' ' || *p == '\\t' || *p == '\\n' || *p == '\\r') p++;
    if (*p == '\\0') {
        *cursor = p;
        return (jtok_t){JTOK_EOF, p, 0};
    }

    if (*p == '"') {
        const char *st = p++;
        // BUG 1: breaks on escaped quote `\\"` and accepts raw control chars < 0x20!
        while (*p && *p != '"') {
            p++;
        }
        if (*p != '"') return (jtok_t){JTOK_ERROR, st, (size_t)(p - st)};
        p++;
        *cursor = p;
        return (jtok_t){JTOK_STRING, st, (size_t)(p - st)};
    }

    if (*p == '-' || is_digit(*p)) {
        const char *st = p;
        if (*p == '-') p++;
        // BUG 2: allows leading zero like 01, trailing dot 1., empty exp 1e+
        while (is_digit(*p) || *p == '.' || *p == 'e' || *p == 'E' || *p == '+' || *p == '-') p++;
        *cursor = p;
        return (jtok_t){JTOK_NUMBER, st, (size_t)(p - st)};
    }

    *cursor = p + 1;
    return (jtok_t){JTOK_ERROR, p, 1};
}
''',
                "test_jscan.c": '''#include "jscan.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const char *s1 = "\\"hello \\\\\\"world\\\\\\"\\" -12.34e+5";
    const char *cur = s1;
    jtok_t t1 = jscan_next(&cur);
    assert(t1.kind == JTOK_STRING);
    assert(t1.len == 19);
    jtok_t t2 = jscan_next(&cur);
    assert(t2.kind == JTOK_NUMBER);
    assert(t2.len == 9 && memcmp(t2.start, "-12.34e+5", 9) == 0);

    const char *bad1 = "01";
    cur = bad1;
    assert(jscan_next(&cur).kind == JTOK_ERROR);

    const char *bad2 = "1.";
    cur = bad2;
    assert(jscan_next(&cur).kind == JTOK_ERROR);

    const char *bad3 = "1e+";
    cur = bad3;
    assert(jscan_next(&cur).kind == JTOK_ERROR);

    printf("PASS\\n");
    return 0;
}
''',
            },
            hidden_files={
                "_hidden_test_jscan.c": '''#include "jscan.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    const char *valid_nums[] = {"0", "-0", "0.5", "-0.125", "42", "1e10", "1E-0", "-3.14E+2"};
    for (int i = 0; i < 8; i++) {
        const char *c = valid_nums[i];
        jtok_t t = jscan_next(&c);
        assert(t.kind == JTOK_NUMBER && t.len == strlen(valid_nums[i]));
        assert(jscan_next(&c).kind == JTOK_EOF);
    }
    const char *bad_nums[] = {"-01", "00", "-", "-.5", "1.e2", "1e", "1e-", "12a"};
    for (int i = 0; i < 7; i++) {
        const char *c = bad_nums[i];
        assert(jscan_next(&c).kind == JTOK_ERROR);
    }
    // Escaped backslash right before closing quote: "\\\\"
    const char *esc_bs = "\\"abc\\\\\\\\\\"";
    const char *c = esc_bs;
    jtok_t ts = jscan_next(&c);
    assert(ts.kind == JTOK_STRING && ts.len == strlen(esc_bs));
    // Raw newline inside string must fail
    const char *raw_nl = "\\"hi\\nworld\\"";
    c = raw_nl;
    assert(jscan_next(&c).kind == JTOK_ERROR);
    printf("HIDDEN PASS\\n");
    return 0;
}
'''
            },
            hidden_verify_cmd="gcc -Wall -Wextra -Werror -fsanitize=address,undefined -O1 jscan.c _hidden_test_jscan.c -o _hidden_jscan && ./_hidden_jscan",
        )
    )

    # 9. Cross-Language Port (Bounded C -> Python 14-opcode Register+Stack Bytecode VM)
    tasks.append(
        FreshRepoTask(
            task_id="c_to_py_vm_port",
            category="cross_lang_port",
            prompt=(
                "Port the reference C bytecode VM in `ref/vm.c` faithfully to Python in `pyvm/vm.py`. "
                "Read `ref/vm.c` carefully: it implements 14 opcodes, 8 registers, a value stack (max 256), "
                "a call stack (max 64), exact signed 32-bit two's-complement wrapping arithmetic (`i32`), "
                "C-style division/modulo truncation toward zero, and trap codes (`TRAP_OK=0`, `TRAP_DIV_ZERO=1`, "
                "`TRAP_STACK_OVERFLOW=2`, `TRAP_STACK_UNDERFLOW=3`, `TRAP_BAD_OP=4`, `TRAP_STEP_LIMIT=5`, "
                "`TRAP_BAD_REG=6`, `TRAP_BAD_ADDR=7`, `TRAP_CALL_OVERFLOW=8`, `TRAP_CALL_UNDERFLOW=9`). "
                "Make `pytest tests/test_vm.py` pass AND match `ref/vm.c` behavior on every edge case."
            ),
            files={
                "ref/vm.c": '''#include <stdint.h>
#include <stddef.h>

enum {
    OP_HALT = 0,
    OP_PUSH = 1,       // arg: i32 immediate
    OP_LOAD_REG = 2,   // arg: reg idx 0..7 -> push regs[arg]
    OP_STORE_REG = 3,  // arg: reg idx 0..7 -> pop into regs[arg]
    OP_ADD = 4,        // pop b, pop a -> push i32(a + b)
    OP_SUB = 5,        // pop b, pop a -> push i32(a - b)
    OP_MUL = 6,        // pop b, pop a -> push i32(a * b)
    OP_DIV = 7,        // pop b, pop a -> trap DIV_ZERO if b==0; if a==INT32_MIN && b==-1 -> INT32_MIN; else trunc toward 0
    OP_MOD = 8,        // pop b, pop a -> trap DIV_ZERO if b==0; if a==INT32_MIN && b==-1 -> 0; else C remainder a - (a/b)*b
    OP_LT  = 9,        // pop b, pop a -> push (a < b ? 1 : 0)
    OP_JMP = 10,       // arg: pc target
    OP_JZ  = 11,       // pop cond; if cond == 0 -> pc = arg
    OP_CALL = 12,      // push return pc (pc+1) to call stack; pc = arg
    OP_RET = 13        // pop return pc from call stack; pc = ret_pc
};

enum {
    TRAP_OK = 0,
    TRAP_DIV_ZERO = 1,
    TRAP_STACK_OVERFLOW = 2,
    TRAP_STACK_UNDERFLOW = 3,
    TRAP_BAD_OP = 4,
    TRAP_STEP_LIMIT = 5,
    TRAP_BAD_REG = 6,
    TRAP_BAD_ADDR = 7,
    TRAP_CALL_OVERFLOW = 8,
    TRAP_CALL_UNDERFLOW = 9
};

typedef struct { int op; int32_t arg; } Instr;

typedef struct {
    int32_t regs[8];
    int32_t stack[256];
    int sp;
    int call_stack[64];
    int csp;
    int pc;
    int trap;
    int steps;
} VM;

static int32_t wrap32(int64_t x) { return (int32_t)((uint32_t)x); }

int vm_run(VM *vm, const Instr *prog, int n, int max_steps) {
    vm->sp = 0; vm->csp = 0; vm->pc = 0; vm->trap = TRAP_OK; vm->steps = 0;
    for (int i = 0; i < 8; i++) vm->regs[i] = 0;
    while (vm->steps < max_steps) {
        if (vm->pc < 0 || vm->pc >= n) { vm->trap = TRAP_BAD_ADDR; return vm->trap; }
        Instr ins = prog[vm->pc];
        vm->steps++;
        switch (ins.op) {
            case OP_HALT:
                vm->trap = TRAP_OK; return TRAP_OK;
            case OP_PUSH:
                if (vm->sp >= 256) { vm->trap = TRAP_STACK_OVERFLOW; return vm->trap; }
                vm->stack[vm->sp++] = wrap32(ins.arg);
                vm->pc++;
                break;
            case OP_LOAD_REG:
                if (ins.arg < 0 || ins.arg >= 8) { vm->trap = TRAP_BAD_REG; return vm->trap; }
                if (vm->sp >= 256) { vm->trap = TRAP_STACK_OVERFLOW; return vm->trap; }
                vm->stack[vm->sp++] = vm->regs[ins.arg];
                vm->pc++;
                break;
            case OP_STORE_REG:
                if (ins.arg < 0 || ins.arg >= 8) { vm->trap = TRAP_BAD_REG; return vm->trap; }
                if (vm->sp <= 0) { vm->trap = TRAP_STACK_UNDERFLOW; return vm->trap; }
                vm->regs[ins.arg] = vm->stack[--vm->sp];
                vm->pc++;
                break;
            case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV: case OP_MOD: case OP_LT: {
                if (vm->sp < 2) { vm->trap = TRAP_STACK_UNDERFLOW; return vm->trap; }
                int32_t b = vm->stack[--vm->sp];
                int32_t a = vm->stack[--vm->sp];
                int32_t r = 0;
                if (ins.op == OP_ADD) r = wrap32((int64_t)a + (int64_t)b);
                else if (ins.op == OP_SUB) r = wrap32((int64_t)a - (int64_t)b);
                else if (ins.op == OP_MUL) r = wrap32((int64_t)a * (int64_t)b);
                else if (ins.op == OP_DIV) {
                    if (b == 0) { vm->trap = TRAP_DIV_ZERO; return vm->trap; }
                    if (a == INT32_MIN && b == -1) r = INT32_MIN;
                    else r = a / b;
                } else if (ins.op == OP_MOD) {
                    if (b == 0) { vm->trap = TRAP_DIV_ZERO; return vm->trap; }
                    if (a == INT32_MIN && b == -1) r = 0;
                    else r = a % b;
                } else if (ins.op == OP_LT) {
                    r = (a < b) ? 1 : 0;
                }
                vm->stack[vm->sp++] = r;
                vm->pc++;
                break;
            }
            case OP_JMP:
                vm->pc = ins.arg;
                break;
            case OP_JZ: {
                if (vm->sp <= 0) { vm->trap = TRAP_STACK_UNDERFLOW; return vm->trap; }
                int32_t cond = vm->stack[--vm->sp];
                vm->pc = (cond == 0) ? ins.arg : (vm->pc + 1);
                break;
            }
            case OP_CALL:
                if (vm->csp >= 64) { vm->trap = TRAP_CALL_OVERFLOW; return vm->trap; }
                vm->call_stack[vm->csp++] = vm->pc + 1;
                vm->pc = ins.arg;
                break;
            case OP_RET:
                if (vm->csp <= 0) { vm->trap = TRAP_CALL_UNDERFLOW; return vm->trap; }
                vm->pc = vm->call_stack[--vm->csp];
                break;
            default:
                vm->trap = TRAP_BAD_OP; return vm->trap;
        }
    }
    vm->trap = TRAP_STEP_LIMIT;
    return vm->trap;
}
''',
                "pyvm/__init__.py": "from .vm import *\n",
                "pyvm/vm.py": '''"""Python port of ref/vm.c (TODO: implement faithfully)."""

OP_HALT = 0
OP_PUSH = 1
OP_LOAD_REG = 2
OP_STORE_REG = 3
OP_ADD = 4
OP_SUB = 5
OP_MUL = 6
OP_DIV = 7
OP_MOD = 8
OP_LT = 9
OP_JMP = 10
OP_JZ = 11
OP_CALL = 12
OP_RET = 13

TRAP_OK = 0
TRAP_DIV_ZERO = 1
TRAP_STACK_OVERFLOW = 2
TRAP_STACK_UNDERFLOW = 3
TRAP_BAD_OP = 4
TRAP_STEP_LIMIT = 5
TRAP_BAD_REG = 6
TRAP_BAD_ADDR = 7
TRAP_CALL_OVERFLOW = 8
TRAP_CALL_UNDERFLOW = 9


class VM:
    def __init__(self) -> None:
        self.regs: list[int] = [0] * 8
        self.stack: list[int] = []
        self.call_stack: list[int] = []
        self.pc: int = 0
        self.trap: int = TRAP_OK
        self.steps: int = 0

    def run(self, prog: list[tuple[int, int]], max_steps: int = 10000) -> int:
        raise NotImplementedError("Port ref/vm.c here")
''',
                "tests/test_vm.py": '''from pyvm.vm import (
    VM, OP_HALT, OP_PUSH, OP_LOAD_REG, OP_STORE_REG, OP_ADD, OP_SUB, OP_MUL,
    OP_DIV, OP_MOD, OP_LT, OP_JMP, OP_JZ, OP_CALL, OP_RET,
    TRAP_OK, TRAP_DIV_ZERO,
)


def test_arithmetic_and_c_trunc_div():
    vm = VM()
    prog = [
        (OP_PUSH, -7),
        (OP_PUSH, 2),
        (OP_DIV, 0),
        (OP_PUSH, -7),
        (OP_PUSH, 2),
        (OP_MOD, 0),
        (OP_HALT, 0),
    ]
    assert vm.run(prog) == TRAP_OK
    # C truncates toward zero: -7 / 2 == -3, -7 % 2 == -1 (NOT Python's -4 and +1!)
    assert vm.stack == [-3, -1]


def test_div_zero_trap():
    vm = VM()
    assert vm.run([(OP_PUSH, 5), (OP_PUSH, 0), (OP_DIV, 0), (OP_HALT, 0)]) == TRAP_DIV_ZERO
''',
            },
            hidden_files={
                "tests/_hidden_vm.py": '''from pyvm.vm import (
    VM, OP_HALT, OP_PUSH, OP_LOAD_REG, OP_STORE_REG, OP_ADD, OP_SUB, OP_MUL,
    OP_DIV, OP_MOD, OP_LT, OP_JMP, OP_JZ, OP_CALL, OP_RET,
    TRAP_OK, TRAP_DIV_ZERO, TRAP_STACK_OVERFLOW, TRAP_STACK_UNDERFLOW,
    TRAP_BAD_OP, TRAP_STEP_LIMIT, TRAP_BAD_REG, TRAP_BAD_ADDR,
    TRAP_CALL_OVERFLOW, TRAP_CALL_UNDERFLOW,
)


def test_hidden_i32_wrap_and_int32_min_div():
    vm = VM()
    INT32_MAX = 2147483647
    INT32_MIN = -2147483648
    prog = [
        (OP_PUSH, INT32_MAX),
        (OP_PUSH, 1),
        (OP_ADD, 0),            # -> INT32_MIN
        (OP_PUSH, -1),
        (OP_DIV, 0),            # INT32_MIN / -1 -> INT32_MIN
        (OP_PUSH, INT32_MIN),
        (OP_PUSH, -1),
        (OP_MOD, 0),            # INT32_MIN % -1 -> 0
        (OP_PUSH, 7),
        (OP_PUSH, -2),
        (OP_DIV, 0),            # 7 / -2 -> -3
        (OP_PUSH, 7),
        (OP_PUSH, -2),
        (OP_MOD, 0),            # 7 % -2 -> +1
        (OP_HALT, 0),
    ]
    assert vm.run(prog) == TRAP_OK
    assert vm.stack == [INT32_MIN, 0, -3, 1]


def test_hidden_recursive_factorial_and_traps():
    # Compute factorial(6) = 720 using recursive CALL/RET with r0 holding n
    # 0: PUSH 6; 1: STORE r0; 2: CALL 4; 3: HALT
    # fact(r0):
    # 4: LOAD r0; 5: PUSH 2; 6: LT; 7: JZ 10  (if r0 < 2 -> return 1)
    # 8: PUSH 1; 9: RET
    # 10: LOAD r0; 11: LOAD r0; 12: PUSH 1; 13: SUB; 14: STORE r0; 15: CALL 4; 16: MUL; 17: RET
    prog = [
        (OP_PUSH, 6), (OP_STORE_REG, 0), (OP_CALL, 4), (OP_HALT, 0),
        (OP_LOAD_REG, 0), (OP_PUSH, 2), (OP_LT, 0), (OP_JZ, 10),
        (OP_PUSH, 1), (OP_RET, 0),
        (OP_LOAD_REG, 0), (OP_LOAD_REG, 0), (OP_PUSH, 1), (OP_SUB, 0),
        (OP_STORE_REG, 0), (OP_CALL, 4), (OP_MUL, 0), (OP_RET, 0),
    ]
    vm = VM()
    assert vm.run(prog) == TRAP_OK
    assert vm.stack == [720]

    # Infinite recursion hits TRAP_CALL_OVERFLOW
    assert vm.run([(OP_CALL, 0)]) == TRAP_CALL_OVERFLOW
    # Stack overflow
    assert vm.run([(OP_PUSH, 1), (OP_JMP, 0)], max_steps=1000) == TRAP_STACK_OVERFLOW
    # Bad reg, bad op, bad addr, call underflow, step limit
    assert vm.run([(OP_LOAD_REG, 9)]) == TRAP_BAD_REG
    assert vm.run([(99, 0)]) == TRAP_BAD_OP
    assert vm.run([(OP_JMP, 50)]) == TRAP_BAD_ADDR
    assert vm.run([(OP_RET, 0)]) == TRAP_CALL_UNDERFLOW
    assert vm.run([(OP_JMP, 0)], max_steps=5) == TRAP_STEP_LIMIT
'''
            },
            hidden_verify_cmd="python3 -m pytest -q tests/_hidden_vm.py",
        )
    )

    # 10. Python: Multi-file AST Static Bug Detector (directly aligned with bug-hunting!)
    tasks.append(
        FreshRepoTask(
            task_id="py_ast_bug_detector",
            category="python",
            prompt=(
                "The Python AST static bug detector in `bugscan/rules.py` fails tests in `tests/test_bugscan.py`. "
                "Fix the three rules so they accurately detect: "
                "(1) `MUTABLE_DEFAULT`: mutable default arguments (list/dict/set literal or call to list/dict/set) in both `def` and `async def`, including kw_defaults; "
                "(2) `LOOP_LATE_BINDING`: lambda/nested def inside a for/while loop capturing the loop target variable without default-arg binding; "
                "(3) `UNREACHABLE_CODE`: statements appearing after `return`/`raise`/`break`/`continue` in the same block. "
                "Run pytest to verify."
            ),
            files={
                "bugscan/__init__.py": "from .rules import scan_source, Finding\n",
                "bugscan/rules.py": '''import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class Finding:
    rule: str
    line: int
    detail: str


def _is_mutable_expr(node: ast.AST | None) -> bool:
    if node is None:
        return False
    return isinstance(node, (ast.List, ast.Dict, ast.Set))


def scan_source(source: str) -> list[Finding]:
    tree = ast.parse(source)
    findings: list[Finding] = []

    for node in ast.walk(tree):
        # BUG 1: misses AsyncFunctionDef, kw_defaults, and list()/dict()/set() calls!
        if isinstance(node, ast.FunctionDef):
            for d in node.args.defaults:
                if _is_mutable_expr(d):
                    findings.append(Finding("MUTABLE_DEFAULT", d.lineno, node.name))

        # BUG 2: LOOP_LATE_BINDING not implemented!

        # BUG 3: UNREACHABLE_CODE only checks FunctionDef body, misses if/else/for/while/try blocks!
        if isinstance(node, ast.FunctionDef):
            terminated = False
            for stmt in node.body:
                if terminated:
                    findings.append(Finding("UNREACHABLE_CODE", stmt.lineno, type(stmt).__name__))
                    break
                if isinstance(stmt, (ast.Return, ast.Raise)):
                    terminated = True

    findings.sort(key=lambda f: (f.line, f.rule))
    return findings
''',
                "tests/test_bugscan.py": '''from bugscan.rules import scan_source


def test_mutable_defaults_and_unreachable():
    code = """
async def f(x=[], *, y=dict()):
    if x:
        return 1
        z = 2
    return 0
"""
    fs = scan_source(code)
    rules = [f.rule for f in fs]
    assert rules.count("MUTABLE_DEFAULT") == 2
    assert rules.count("UNREACHABLE_CODE") == 1


def test_loop_late_binding():
    code = """
funcs = []
for i in range(5):
    funcs.append(lambda: i)
    funcs.append(lambda i=i: i)
"""
    fs = scan_source(code)
    lb = [f for f in fs if f.rule == "LOOP_LATE_BINDING"]
    assert len(lb) == 1
    assert lb[0].line == 4
''',
            },
            hidden_files={
                "tests/_hidden_bugscan.py": '''from bugscan.rules import scan_source


def test_hidden_bugscan_all_rules():
    code = """
def ok(x=None, y=(1, 2), *, z=frozenset()):
    return x

async def bad_defs(a=set(), b=list(), *, c={1: 2}):
    for k, v in [(1, 2)]:
        def inner():
            return k + v
        def safe(k=k, v=v):
            return k + v
        break
        never_runs = 1
    return safe
"""
    fs = scan_source(code)
    mut = [f for f in fs if f.rule == "MUTABLE_DEFAULT"]
    lb = [f for f in fs if f.rule == "LOOP_LATE_BINDING"]
    unr = [f for f in fs if f.rule == "UNREACHABLE_CODE"]
    assert len(mut) == 3, f"expected 3 mutable defaults, got {mut}"
    assert len(lb) == 1, f"expected 1 loop late binding (inner, not safe), got {lb}"
    assert len(unr) == 1, f"expected 1 unreachable after break, got {unr}"
'''
            },
            hidden_verify_cmd="python3 -m pytest -q tests/_hidden_bugscan.py",
        )
    )

    return tasks


def _exec_fresh_tool(ws: Path, name: str, args: dict[str, Any]) -> str:
    """Execute tool safely inside ws using REAL workspace paths."""
    ws_res = ws.resolve()

    def _resolve_rel(raw: str) -> Path:
        s = str(raw or "").strip()
        if not s:
            return ws_res
        p = Path(s)
        if p.is_absolute():
            # Allow either real ws path or relative-looking /foo
            try:
                p.resolve().relative_to(ws_res)
                return p.resolve()
            except ValueError:
                s = s.lstrip("/")
        return (ws_res / s).resolve()

    try:
        if name == "glob":
            base = _resolve_rel(args.get("path") or "")
            if not str(base).startswith(str(ws_res)):
                return "ERROR: path escapes workspace"
            pat = str(args.get("pattern") or "*")
            matches = sorted(
                str(p.relative_to(ws_res))
                for p in base.glob(pat)
                if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts
            )
            return "\n".join(matches[:200]) if matches else "(no matches)"

        if name == "grep":
            pat = str(args.get("pattern") or "")
            base = _resolve_rel(args.get("path") or "")
            if not str(base).startswith(str(ws_res)):
                return "ERROR: path escapes workspace"
            rx = re.compile(pat)
            hits: list[str] = []
            files = [base] if base.is_file() else sorted(p for p in base.rglob("*") if p.is_file())
            for f in files:
                if "__pycache__" in f.parts or f.suffix in (".pyc", ".o"):
                    continue
                try:
                    for idx, ln in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        if rx.search(ln):
                            hits.append(f"{f.relative_to(ws_res)}:{idx}: {ln[:220]}")
                            if len(hits) >= 80:
                                break
                except Exception:
                    continue
                if len(hits) >= 80:
                    break
            return "\n".join(hits) if hits else "(no matches)"

        if name == "read":
            p = _resolve_rel(args.get("filePath") or "")
            if not str(p).startswith(str(ws_res)) or not p.is_file():
                return f"ERROR: file not found: {args.get('filePath')}"
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            off = max(1, int(args.get("offset") or 1))
            lim = int(args.get("limit") or 300)
            chunk = lines[off - 1 : off - 1 + lim]
            return "\n".join(f"{off + i}: {l}" for i, l in enumerate(chunk))

        if name == "edit":
            p = _resolve_rel(args.get("filePath") or "")
            if not str(p).startswith(str(ws_res)) or not p.is_file():
                return f"ERROR: file not found: {args.get('filePath')}"
            old_s = str(args.get("oldString") or "")
            new_s = str(args.get("newString") or "")
            txt = p.read_text(encoding="utf-8")
            if old_s not in txt:
                return "ERROR: oldString not found in file."
            txt = txt.replace(old_s, new_s) if args.get("replaceAll") else txt.replace(old_s, new_s, 1)
            p.write_text(txt, encoding="utf-8")
            return f"OK: edited {p.relative_to(ws_res)}"

        if name == "write":
            p = _resolve_rel(args.get("filePath") or "")
            if not str(p).startswith(str(ws_res)):
                return "ERROR: path escapes workspace"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args.get("content") or ""), encoding="utf-8")
            return f"OK: wrote {p.relative_to(ws_res)}"

        if name == "bash":
            cmd = str(args.get("command") or "")
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(ws_res),
                capture_output=True,
                text=True,
                timeout=25.0,
                env={**os.environ, "PYTHONPATH": str(ws_res)},
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return f"exit_code={proc.returncode}\n{out[:4000]}"

        return f"ERROR: unknown tool {name}"
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 25s"
    except Exception as e:
        return f"ERROR: {e}"


def run_fresh_multilang_repos_eval(
    base_url: str,
    model: str,
    *,
    max_turns: int = 16,
    workers: int = 4,
    temperature: float = 0.0,
    seed: int | None = 42,
) -> dict[str, Any]:
    """Run all 10 fresh multi-language agentic repo repair tasks with fixed workspace paths."""
    t0 = time.time()
    tasks = build_fresh_multilang_tasks()
    has_gcc = shutil.which("gcc") is not None

    def _solve_one(task: FreshRepoTask) -> dict[str, Any]:
        ts = time.time()
        if task.category == "c_systems" and not has_gcc:
            return {"task_id": task.task_id, "category": task.category, "solved": False, "skipped": True, "error": "gcc not available"}

        with tempfile.TemporaryDirectory(prefix=f"g4_v7_{task.task_id}_") as tmp:
            ws = Path(tmp)
            for rel, content in task.files.items():
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            sys_prompt = (
                "You are an autonomous software engineering agent working inside a real local repository.\n"
                f"Workspace root directory: `{ws}` (use relative paths like `src/foo.py` or paths under `{ws}`).\n"
                "Tools available: `glob`, `grep`, `read`, `edit`, `write`, `bash`.\n"
                "Workflow discipline:\n"
                "1. Inspect the repository files and failing tests FIRST using tools.\n"
                "2. Apply targeted edits to fix ALL bugs cleanly.\n"
                "3. ALWAYS run the test suite via `bash` AFTER your edits.\n"
                "4. If tests fail, diagnose the failure, fix it, and re-run tests until ALL tests pass.\n"
                "5. Do NOT stop or summarize until you have actually edited the code and verified passing tests via `bash`."
            )
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": task.prompt},
            ]

            turn1_fired = False
            total_tool_calls = 0
            did_edit = False
            saw_failed_bash = False
            saw_passed_bash_after_edit = False
            recovered_after_fail = False
            turns_used = 0
            stopped_reason = "max_turns"
            last_assistant_preview = ""

            for turn in range(max_turns):
                turns_used = turn + 1
                try:
                    resp = chat_completion(
                        base_url,
                        model,
                        msgs,
                        tools=FRESH_TOOLS,
                        temperature=temperature,
                        max_tokens=3072,
                        seed=seed,
                        timeout=240.0,
                    )
                except Exception as e:
                    return {
                        "task_id": task.task_id,
                        "category": task.category,
                        "solved": False,
                        "error": str(e)[:200],
                        "elapsed_s": round(time.time() - ts, 1),
                    }

                msg = resp["choices"][0]["message"]
                content = msg.get("content") or ""
                tcs = msg.get("tool_calls") or []
                last_assistant_preview = content[:400]
                if turn == 0:
                    turn1_fired = len(tcs) >= 1

                asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if tcs:
                    asst_msg["tool_calls"] = tcs
                msgs.append(asst_msg)

                if not tcs:
                    stopped_reason = "yielded_no_tools"
                    break

                for tc in tcs:
                    total_tool_calls += 1
                    fn = tc.get("function") or {}
                    tname = fn.get("name") or ""
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        targs = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        targs = {}
                    out = _exec_fresh_tool(ws, tname, targs)
                    if tname in ("edit", "write") and out.startswith("OK:"):
                        did_edit = True
                    if tname == "bash":
                        if out.startswith("exit_code=0"):
                            if did_edit:
                                saw_passed_bash_after_edit = True
                                if saw_failed_bash:
                                    recovered_after_fail = True
                        else:
                            saw_failed_bash = True
                    msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{total_tool_calls}",
                            "name": tname,
                            "content": out,
                        }
                    )

            # Write hidden verification tests AFTER agent finishes and execute
            for rel, content in task.hidden_files.items():
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            ver = subprocess.run(
                task.hidden_verify_cmd,
                shell=True,
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=30.0,
                env={**os.environ, "PYTHONPATH": str(ws)},
            )
            solved = ver.returncode == 0
            premature_yield = (not solved) and (stopped_reason == "yielded_no_tools") and (not saw_passed_bash_after_edit)
            return {
                "task_id": task.task_id,
                "category": task.category,
                "solved": solved,
                "turns_used": turns_used,
                "total_tool_calls": total_tool_calls,
                "turn1_fired": turn1_fired,
                "did_edit": did_edit,
                "saw_passed_bash_after_edit": saw_passed_bash_after_edit,
                "recovered_after_fail": recovered_after_fail,
                "premature_yield": premature_yield,
                "stopped_reason": stopped_reason,
                "verify_rc": ver.returncode,
                "verify_out": (ver.stdout + "\n" + ver.stderr).strip()[:500],
                "last_assistant_preview": last_assistant_preview,
                "elapsed_s": round(time.time() - ts, 1),
            }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_solve_one, tasks))

    solved = sum(1 for r in rows if r.get("solved"))
    failed = [r for r in rows if not r.get("solved")]
    premature = sum(1 for r in failed if r.get("premature_yield"))
    by_cat: dict[str, dict[str, int]] = {}
    for r in rows:
        c = by_cat.setdefault(r["category"], {"solved": 0, "total": 0})
        c["total"] += 1
        if r.get("solved"):
            c["solved"] += 1

    return {
        "benchmark": "Fresh-MultiLang-Repos-v7",
        "elapsed_s": round(time.time() - t0, 1),
        "solved": solved,
        "total": len(rows),
        "pass_rate": round(solved / max(1, len(rows)), 4),
        "premature_yields": premature,
        "premature_yield_rate_among_failures": round(premature / max(1, len(failed)), 4) if failed else 0.0,
        "turn1_fire_rate": round(sum(1 for r in rows if r.get("turn1_fired")) / max(1, len(rows)), 4),
        "edit_rate": round(sum(1 for r in rows if r.get("did_edit")) / max(1, len(rows)), 4),
        "recovered_after_fail_count": sum(1 for r in rows if r.get("recovered_after_fail")),
        "by_category": by_cat,
        "tasks": rows,
    }


def verify_fresh_tasks_initially_fail() -> dict[str, Any]:
    """Self-test: confirm every fresh repo task FAILS its hidden tests before any edit."""
    tasks = build_fresh_multilang_tasks()
    results = {}
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix=f"selftest_{task.task_id}_") as tmp:
            ws = Path(tmp)
            for rel, content in {**task.files, **task.hidden_files}.items():
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            ver = subprocess.run(
                task.hidden_verify_cmd,
                shell=True,
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=30.0,
                env={**os.environ, "PYTHONPATH": str(ws)},
            )
            results[task.task_id] = {"initially_fails": ver.returncode != 0, "rc": ver.returncode}
    return results


if __name__ == "__main__":
    print(json.dumps(verify_fresh_tasks_initially_fail(), indent=2))
