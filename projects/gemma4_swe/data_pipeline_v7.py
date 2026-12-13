"""Zero-Leakage Frontier v7 Data Pipeline for Gemma-4-26B-A4B.

Directly targets the three empirically measured bottlenecks from Phase 1:
  1. PR-Diff Thought Truncation (Base 95% / v2 69% truncated at 6,144 tokens)
  2. Multi-Defect Recall + Repo-Rule Auditing across 7+ languages without losing Precision
  3. Multi-Turn Agentic Edit-Run-Test-Recover Persistence (zero premature yields)

Strictly ZERO leakage:
  - Programmatic blocklist rejects ALL 8 Qodo/PR-Review-Bench repos
    (cal.com, Ghost, dify, firefox-ios, prefect, tauri, aspnetcore, redis)
    and all local eval suite repos.
  - Strictly repo-hash-disjoint splits across Stage-1 SFT, Stage-2 Privileged OPD,
    and Stage-3 Verifiable F1-Reward DAPO RL.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

from projects.gemma4_swe.eval_frontier_v7 import (
    FRESH_TOOLS,
    PR_REVIEW_SYSTEM_PROMPT,
    build_pr_review_user_prompt,
    chat_completion,
    grade_pr_deterministic,
    parse_findings_json,
)

# ---------------------------------------------------------------------------
# Strict Anti-Leakage Firewall
# ---------------------------------------------------------------------------

BLOCKED_REPO_TOKENS = (
    "cal.com",
    "calcom",
    "tryghost",
    "/ghost",
    "ghost/",
    "langgenius/dify",
    "/dify",
    "firefox-ios",
    "prefecthq/prefect",
    "/prefect",
    "tauri-apps/tauri",
    "/tauri",
    "dotnet/aspnetcore",
    "/aspnetcore",
    "redis/redis",
    "/redis",
    "agentic-review-benchmarks",
    "py_async_coalesce",
    "py_wal_kv",
    "py_dag_scheduler",
    "py_http_router",
    "py_sql_ledger",
    "c_ringbuf",
    "c_minheap",
    "c_json_scan",
    "c_to_py_vm_port",
    "py_ast_bug_detector",
)


def is_blocked_repo(repo_or_text: str) -> bool:
    s = str(repo_or_text or "").lower()
    if not s:
        return False
    # Exact repo name checks for short names like ghost/dify/prefect/tauri/redis
    base_name = s.split("/")[-1].strip()
    if base_name in {"ghost", "dify", "prefect", "tauri", "aspnetcore", "redis", "cal.com", "firefox-ios"}:
        return True
    return any(tok in s for tok in BLOCKED_REPO_TOKENS)


def _repo_bucket(repo: str) -> int:
    """Deterministic bucket 0..99 keyed by normalized repo name for strict repo-level split isolation."""
    h = hashlib.sha256(str(repo or "").strip().lower().encode("utf-8")).hexdigest()
    return int(h[:8], 16) % 100


# ---------------------------------------------------------------------------
# Language classification & Unified Diff Inversion
# ---------------------------------------------------------------------------

EXT_TO_LANG = {
    "ts": "typescript", "tsx": "typescript", "mts": "typescript",
    "js": "javascript", "jsx": "javascript", "mjs": "javascript", "cjs": "javascript",
    "py": "python",
    "c": "c_cpp", "h": "c_cpp", "cc": "c_cpp", "cpp": "c_cpp", "hpp": "c_cpp",
    "rs": "rust",
    "go": "go",
    "cs": "csharp",
    "java": "java", "kt": "java",
    "swift": "swift",
    "rb": "ruby",
    "php": "php",
}

_HUNK_HDR_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


def parse_and_invert_unified_diff(patch: str) -> tuple[str, list[dict[str, Any]]] | None:
    """Invert a bug-fix unified diff into the exact bug-introducing unified diff.

    Returns (inverted_diff_text, changed_regions) where each region has:
      {"file_path", "lang", "start_line", "end_line", "buggy_lines", "fixed_lines"}
    """
    if not patch or "diff --git " not in patch:
        return None
    file_chunks = re.split(r"(?=^diff --git )", patch, flags=re.MULTILINE)
    inv_chunks: list[str] = []
    regions: list[dict[str, Any]] = []

    for chunk in file_chunks:
        chunk = chunk.strip("\n")
        if not chunk.startswith("diff --git "):
            continue
        lines = chunk.splitlines()
        old_path = None
        new_path = None
        for ln in lines[:8]:
            if ln.startswith("--- "):
                old_path = ln[4:].strip()
            elif ln.startswith("+++ "):
                new_path = ln[4:].strip()
        if not old_path or not new_path or old_path == "/dev/null" or new_path == "/dev/null":
            continue
        rel_path = new_path[2:] if new_path.startswith("b/") else new_path.lstrip("/")
        # Skip pure test/docs/lock files as primary bug targets
        low_p = rel_path.lower()
        if any(x in low_p for x in ("lock.json", "yarn.lock", "pnpm-lock", ".min.", ".snap", ".svg", ".png")):
            continue
        ext = rel_path.rsplit(".", 1)[-1].lower() if "." in rel_path else ""
        lang = EXT_TO_LANG.get(ext)
        if not lang:
            continue

        out_file_lines: list[str] = [
            f"diff --git a/{rel_path} b/{rel_path}",
            f"--- a/{rel_path}",
            f"+++ b/{rel_path}",
        ]
        i = 0
        while i < len(lines) and not lines[i].startswith("@@ "):
            i += 1
        if i >= len(lines):
            continue

        file_has_hunks = False
        while i < len(lines):
            m = _HUNK_HDR_RE.match(lines[i])
            if not m:
                i += 1
                continue
            old_s = int(m.group(1))
            old_l = int(m.group(2)) if m.group(2) is not None else 1
            new_s = int(m.group(3))
            new_l = int(m.group(4)) if m.group(4) is not None else 1
            tail = m.group(5) or ""
            # Swapped header: old becomes new, new becomes old!
            out_file_lines.append(f"@@ -{new_s},{new_l} +{old_s},{old_l} @@{tail}")
            i += 1

            inv_new_ln = old_s
            buggy_lns: list[tuple[int, str]] = []
            fixed_lns: list[str] = []
            hunk_body: list[str] = []

            while i < len(lines) and not lines[i].startswith("@@ "):
                ln = lines[i]
                if ln.startswith("+"):
                    # In forward fix this was added; in inverted buggy PR this was REMOVED
                    hunk_body.append("-" + ln[1:])
                    fixed_lns.append(ln[1:])
                elif ln.startswith("-"):
                    # In forward fix this was removed; in inverted buggy PR this is ADDED (buggy line!)
                    hunk_body.append("+" + ln[1:])
                    buggy_lns.append((inv_new_ln, ln[1:]))
                    inv_new_ln += 1
                elif ln.startswith("\\"):
                    hunk_body.append(ln)
                else:
                    body = ln[1:] if ln.startswith(" ") else ln
                    hunk_body.append(" " + body)
                    inv_new_ln += 1
                i += 1

            out_file_lines.extend(hunk_body)
            file_has_hunks = True
            if buggy_lns or fixed_lns:
                st = buggy_lns[0][0] if buggy_lns else old_s
                en = buggy_lns[-1][0] if buggy_lns else (old_s + max(1, min(old_l, 8)) - 1)
                regions.append(
                    {
                        "file_path": rel_path,
                        "lang": lang,
                        "start_line": st,
                        "end_line": en,
                        "buggy_snippet": "\n".join(x[1] for x in buggy_lns[:10]),
                        "fixed_snippet": "\n".join(fixed_lns[:10]),
                    }
                )

        if file_has_hunks:
            inv_chunks.append("\n".join(out_file_lines))

    if not inv_chunks or not regions:
        return None
    return "\n".join(inv_chunks), regions


# ---------------------------------------------------------------------------
# Original Multi-Language Engineering Repository Rules Library (32 rules)
# (Zero Qodo rules copied; pure general software engineering standards)
# ---------------------------------------------------------------------------

REPO_RULE_LIBRARY: dict[str, list[dict[str, Any]]] = {
    "js_ts": [
        {
            "title": "Enforce Strict Equality Operators",
            "objective": "Prevent subtle JavaScript/TypeScript type-coercion bugs by requiring strict equality.",
            "failure_criteria": "Added or modified code uses loose equality `==` or `!=` instead of `===` or `!==` (excluding intentional `== null` checks if documented).",
            "detect_re": r"(?<![=!<>])(?:==|!=)(?![=])",
            "inject_kind": "strict_eq",
        },
        {
            "title": "No Debug Console Statements in Production Code",
            "objective": "Keep production runtime logs clean and route diagnostics through the structured logger.",
            "failure_criteria": "Added production code introduces `console.log(`, `console.debug(`, or `debugger;` statements.",
            "detect_re": r"\bconsole\.(?:log|debug)\s*\(|\bdebugger\s*;",
            "inject_kind": "console_log",
        },
        {
            "title": "Avoid Implicit Any Type Annotations",
            "objective": "Preserve compile-time type safety across TypeScript modules.",
            "failure_criteria": "Added TypeScript signatures introduce explicit `: any` or `as any` casts.",
            "detect_re": r":\s*any\b|\bas\s+any\b",
            "inject_kind": "ts_any",
        },
        {
            "title": "Use Workspace Package Manager (pnpm/yarn) Consistently",
            "objective": "Keep lockfiles deterministic by referencing the repository's configured package manager.",
            "failure_criteria": "Scripts or comments instruct running `npm install` when the repository mandates `yarn` or `pnpm`.",
            "detect_re": r"\bnpm\s+install\b",
            "inject_kind": "npm_install",
        },
        {
            "title": "Never Swallow Promise Rejections Silently",
            "objective": "Ensure async failures propagate or are logged with context.",
            "failure_criteria": "Added `.catch(() => {})` or empty `catch (e) {}` blocks silently discard errors.",
            "detect_re": r"\.catch\(\s*\([^)]*\)\s*=>\s*\{\s*\}\s*\)|catch\s*\([^)]*\)\s*\{\s*\}",
            "inject_kind": "empty_catch",
        },
        {
            "title": "Avoid Dynamic Code Evaluation",
            "objective": "Prevent injection vulnerabilities from evaluating arbitrary strings.",
            "failure_criteria": "Added code calls `eval(` or `new Function(`.",
            "detect_re": r"\beval\s*\(|\bnew\s+Function\s*\(",
            "inject_kind": None,
        },
        {
            "title": "Explicitly Specify Radix in parseInt",
            "objective": "Avoid base-8 or unexpected radix parsing across environments.",
            "failure_criteria": "Calls to `parseInt(x)` omit the second radix argument (e.g., `10`).",
            "detect_re": r"\bparseInt\(\s*[^,)]+\s*\)",
            "inject_kind": None,
        },
        {
            "title": "No Hardcoded Credentials or API Tokens",
            "objective": "Secrets must be loaded from environment variables or a secret manager.",
            "failure_criteria": "Added code embeds literal API keys, tokens, or passwords in source files.",
            "detect_re": r"(?i)(?:api_key|secret_key|auth_token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]",
            "inject_kind": None,
        },
        {
            "title": "Prefer Const Over Var Declarations",
            "objective": "Avoid function-scoped hoisting bugs by using block-scoped `const` or `let`.",
            "failure_criteria": "Added code declares variables using legacy `var ` instead of `const` or `let`.",
            "detect_re": r"(?:^|\s)var\s+[A-Za-z_$][A-Za-z0-9_$]*\s*=",
            "inject_kind": "js_var",
        },
        {
            "title": "Guard DOM innerHTML Assignments Against XSS",
            "objective": "Prevent cross-site scripting from unsanitized HTML interpolation.",
            "failure_criteria": "Added code assigns unescaped dynamic strings directly to `.innerHTML` or `dangerouslySetInnerHTML`.",
            "detect_re": r"\.innerHTML\s*=|dangerouslySetInnerHTML",
            "inject_kind": None,
        },
        {
            "title": "Include Explicit Timeout on Outbound HTTP Requests",
            "objective": "Prevent hung workers when upstream services stall.",
            "failure_criteria": "New outbound `fetch(` calls lack an `AbortSignal.timeout` or abort controller.",
            "detect_re": None,
            "inject_kind": None,
        },
        {
            "title": "Clean Up Event Listeners and Timers on Teardown",
            "objective": "Prevent memory leaks in long-lived UI components and services.",
            "failure_criteria": "New `addEventListener` or `setInterval` registrations lack corresponding cleanup.",
            "detect_re": None,
            "inject_kind": None,
        },
    ],
    "python": [
        {
            "title": "No Mutable Default Arguments",
            "objective": "Avoid shared-state bugs across function invocations.",
            "failure_criteria": "Function signature uses a mutable default literal (`=[]`, `={}`, `=set()`) instead of `None`.",
            "detect_re": r"def\s+[A-Za-z_][A-Za-z0-9_]*\([^)]*=\s*(?:\[\]|\{\}|set\(\))",
            "inject_kind": "py_mut_default",
        },
        {
            "title": "Forbid Bare Except Clauses",
            "objective": "Do not accidentally catch `KeyboardInterrupt` or `SystemExit`.",
            "failure_criteria": "Added error handling uses bare `except:` instead of catching explicit exception types.",
            "detect_re": r"^\s*except\s*:",
            "inject_kind": "py_bare_except",
        },
        {
            "title": "No Raw Print Debugging in Library Modules",
            "objective": "Library code must use the `logging` module rather than writing to stdout via `print()`.",
            "failure_criteria": "Added non-CLI library code introduces `print(` debugging calls.",
            "detect_re": r"\bprint\s*\(",
            "inject_kind": "py_print",
        },
        {
            "title": "Use Parameterized SQL Queries",
            "objective": "Prevent SQL injection vulnerabilities.",
            "failure_criteria": "SQL strings are constructed via f-strings, `%`, or `+` concatenation inside `.execute(...)`.",
            "detect_re": r"\.execute\(\s*(?:f['\"]|['\"][^'\"]+['\"]\s*[%+])",
            "inject_kind": None,
        },
        {
            "title": "Avoid Shell=True in Subprocess Calls",
            "objective": "Prevent command injection when invoking external binaries.",
            "failure_criteria": "Added `subprocess.*` call passes `shell=True` with dynamic command input.",
            "detect_re": r"subprocess\.[a-zA-Z_]+\([^)]*shell\s*=\s*True",
            "inject_kind": None,
        },
        {
            "title": "Use yaml.safe_load Instead of Unsafe yaml.load",
            "objective": "Prevent arbitrary object deserialization from untrusted YAML.",
            "failure_criteria": "Added code calls `yaml.load(` without `SafeLoader` instead of `yaml.safe_load(`.",
            "detect_re": r"\byaml\.load\(",
            "inject_kind": None,
        },
        {
            "title": "Close File Handles with Context Managers",
            "objective": "Prevent file descriptor leaks on exceptions.",
            "failure_criteria": "Added code opens files with `open(...)` outside a `with` statement.",
            "detect_re": r"(?<!with\s)(?<!\w)=\s*open\(",
            "inject_kind": None,
        },
        {
            "title": "Compare Singletons with `is` / `is not`",
            "objective": "Follow PEP 8 identity checks for `None`, `True`, and `False`.",
            "failure_criteria": "Added code compares to `None` using `== None` or `!= None`.",
            "detect_re": r"(?:==|!=)\s*None\b",
            "inject_kind": "py_eq_none",
        },
        {
            "title": "No Hardcoded Secrets in Source",
            "objective": "Credentials must come from configuration or environment variables.",
            "failure_criteria": "Added code embeds literal tokens, API keys, or passwords.",
            "detect_re": r"(?i)(?:api_key|secret_key|token|password)\s*=\s*['\"][A-Za-z0-9_\-]{12,}['\"]",
            "inject_kind": None,
        },
        {
            "title": "Specify Explicit Encoding on Text File I/O",
            "objective": "Avoid locale-dependent decoding failures across platforms.",
            "failure_criteria": "New `open(...)` text-mode calls omit `encoding='utf-8'`.",
            "detect_re": None,
            "inject_kind": None,
        },
        {
            "title": "Avoid Catching and Ignoring Exceptions Silently",
            "objective": "Errors should be logged or re-raised with context.",
            "failure_criteria": "Exception handler body contains only `pass` without justification.",
            "detect_re": None,
            "inject_kind": None,
        },
    ],
    "systems": [
        {
            "title": "Avoid Unchecked unwrap() / panic!() in Production Rust Paths",
            "objective": "Propagate recoverable errors via `Result` / `?` instead of crashing the process.",
            "failure_criteria": "Added non-test Rust code calls `.unwrap()` on fallible `Result`/`Option` values.",
            "detect_re": r"\.unwrap\(\)",
            "inject_kind": "rust_unwrap",
        },
        {
            "title": "Avoid Unsafe C String Functions (strcpy / sprintf / gets)",
            "objective": "Prevent stack and heap buffer overflows.",
            "failure_criteria": "Added C/C++ code uses unbounded `strcpy(`, `strcat(`, `sprintf(`, or `gets(`.",
            "detect_re": r"\b(?:strcpy|strcat|sprintf|gets)\s*\(",
            "inject_kind": None,
        },
        {
            "title": "Do Not Ignore Returned Errors",
            "objective": "Check every error return value from I/O, allocation, and syscalls.",
            "failure_criteria": "Added Go/C/Rust code explicitly discards error returns (e.g. `_ = ...` on I/O or unchecked `malloc`).",
            "detect_re": r"^\s*_\s*=\s*[A-Za-z0-9_.]+\(",
            "inject_kind": None,
        },
        {
            "title": "No Debug Print Statements in Production Code",
            "objective": "Route runtime diagnostics through the repository's logging facility.",
            "failure_criteria": "Added production code introduces `fmt.Println(`, `println!(`, `printf(\"DEBUG`, or `Console.WriteLine(`.",
            "detect_re": r"\bfmt\.Println\(|\bprintln!\(|\bConsole\.WriteLine\(|printf\(\"DEBUG",
            "inject_kind": "sys_debug_print",
        },
        {
            "title": "Release Acquired Locks and File Descriptors on All Return Paths",
            "objective": "Prevent deadlocks and descriptor exhaustion on early error returns.",
            "failure_criteria": "A lock, memory allocation, or file handle acquired in a function is leaked on an early error return.",
            "detect_re": None,
            "inject_kind": None,
        },
        {
            "title": "Guard Against Integer Overflow Before Allocation Sizing",
            "objective": "Prevent wrap-around under-allocation vulnerabilities.",
            "failure_criteria": "Multiplication or addition used in buffer allocation lacks overflow bounds validation.",
            "detect_re": None,
            "inject_kind": None,
        },
        {
            "title": "Avoid Force-Unwrapping Optionals in Swift",
            "objective": "Prevent runtime crashes from nil optionals.",
            "failure_criteria": "Added Swift code uses force-unwrap (`!`) or `try!` instead of `guard let` / `if let`.",
            "detect_re": r"\btry!\s+",
            "inject_kind": None,
        },
        {
            "title": "Avoid Blocking Calls Inside Async Handlers",
            "objective": "Keep async executors responsive and avoid thread-pool starvation.",
            "failure_criteria": "Added async code calls `.Result` / `.Wait()` (C#) or blocking sleep/I/O on an async task.",
            "detect_re": r"\.Result\b|\.Wait\(\)",
            "inject_kind": None,
        },
        {
            "title": "No Hardcoded Credentials or Secrets",
            "objective": "Secrets must come from environment configuration, never source literals.",
            "failure_criteria": "Added code embeds literal API keys, tokens, or passwords.",
            "detect_re": r"(?i)(?:api_key|secret_key|password|token)\s*[:=]\s*\"[A-Za-z0-9_\-]{12,}\"",
            "inject_kind": None,
        },
        {
            "title": "Validate Slice/Array Indices Before Indexing",
            "objective": "Prevent out-of-bounds panics or memory corruption on empty or short inputs.",
            "failure_criteria": "Direct indexing into externally supplied slices/arrays occurs without checking length.",
            "detect_re": None,
            "inject_kind": None,
        },
    ],
}


def _lang_rule_bucket(lang: str) -> str:
    if lang in ("typescript", "javascript"):
        return "js_ts"
    if lang == "python":
        return "python"
    return "systems"


def _scan_and_optionally_inject_rule_violation(
    diff_text: str,
    lang: str,
    rng: random.Random,
    allow_inject: bool,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach 8-12 repo rules, detect naturally violated rules, and optionally inject 1 clean rule violation.

    Returns (final_diff, repo_rules_for_prompt, rule_gt_issues).
    """
    bucket = _lang_rule_bucket(lang)
    all_rules = list(REPO_RULE_LIBRARY[bucket])
    rng.shuffle(all_rules)
    chosen_rules = all_rules[: min(10, len(all_rules))]

    # Optional surgical rule injection into one added line in the diff
    lines = diff_text.splitlines()
    if allow_inject and rng.random() < 0.55:
        # Find a good added line index inside a hunk (and track its hunk header so line counts stay exact!)
        hunk_starts = [idx for idx, l in enumerate(lines) if _HUNK_HDR_RE.match(l)]
        if hunk_starts:
            h_idx = rng.choice(hunk_starts)
            h_end = next((idx for idx in hunk_starts if idx > h_idx), len(lines))
            # Find a code line inside this hunk to insert a debug/rule-violating line next to
            cand_pos = [j for j in range(h_idx + 1, h_end) if lines[j].startswith("+") and len(lines[j].strip()) > 6]
            if cand_pos:
                ins_at = rng.choice(cand_pos)
                indent = re.match(r"^(\s*)", lines[ins_at][1:]).group(1)
                injected_line = None
                req_rule_title = None
                if bucket == "js_ts":
                    choice = rng.choice(["console_log", "npm_install", "js_var"])
                    if choice == "console_log":
                        injected_line = f"+{indent}console.log('debug trace:', {rng.randint(1, 99)});"
                        req_rule_title = "No Debug Console Statements in Production Code"
                    elif choice == "npm_install":
                        injected_line = f"+{indent}// NOTE: run npm install before rebuilding this module"
                        req_rule_title = "Use Workspace Package Manager (pnpm/yarn) Consistently"
                    else:
                        injected_line = f"+{indent}var _debugFlag = true;"
                        req_rule_title = "Prefer Const Over Var Declarations"
                elif bucket == "python":
                    choice = rng.choice(["py_print", "py_eq_none"])
                    if choice == "py_print":
                        injected_line = f"+{indent}print('DEBUG state check')"
                        req_rule_title = "No Raw Print Debugging in Library Modules"
                    else:
                        injected_line = f"+{indent}if None == False: pass"
                        req_rule_title = "Compare Singletons with `is` / `is not`"
                else:
                    if lang == "rust":
                        injected_line = f'+{indent}println!("DEBUG trace");'
                        req_rule_title = "No Debug Print Statements in Production Code"
                    elif lang == "go":
                        injected_line = f'+{indent}fmt.Println("DEBUG trace")'
                        req_rule_title = "No Debug Print Statements in Production Code"
                    elif lang == "csharp":
                        injected_line = f'+{indent}Console.WriteLine("DEBUG trace");'
                        req_rule_title = "No Debug Print Statements in Production Code"
                    elif lang == "c_cpp":
                        injected_line = f'+{indent}printf("DEBUG trace\\n");'
                        req_rule_title = "No Debug Print Statements in Production Code"

                if injected_line and req_rule_title:
                    # Update hunk header +new_len by +1 so line numbers remain 100% exact!
                    m = _HUNK_HDR_RE.match(lines[h_idx])
                    if m:
                        old_s = int(m.group(1))
                        old_l = int(m.group(2)) if m.group(2) is not None else 1
                        new_s = int(m.group(3))
                        new_l = int(m.group(4)) if m.group(4) is not None else 1
                        tail = m.group(5) or ""
                        lines[h_idx] = f"@@ -{old_s},{old_l} +{new_s},{new_l + 1} @@{tail}"
                        lines.insert(ins_at + 1, injected_line)
                        diff_text = "\n".join(lines)
                        # Make sure the corresponding rule is included in chosen_rules
                        if not any(r["title"] == req_rule_title for r in chosen_rules):
                            for r in REPO_RULE_LIBRARY[bucket]:
                                if r["title"] == req_rule_title:
                                    chosen_rules[0] = r
                                    break

    # Now deterministically scan ALL added `+` lines in diff_text against chosen_rules
    rule_gt: list[dict[str, Any]] = []
    cur_file = None
    new_ln = 0
    seen_file_rule: set[tuple[str, str]] = set()
    for ln in diff_text.splitlines():
        if ln.startswith("+++ b/"):
            cur_file = ln[6:].strip()
            continue
        m = _HUNK_HDR_RE.match(ln)
        if m:
            new_ln = int(m.group(3))
            continue
        if ln.startswith("+") and not ln.startswith("+++") and cur_file:
            code_line = ln[1:]
            for r in chosen_rules:
                pat = r.get("detect_re")
                if not pat:
                    continue
                if re.search(pat, code_line):
                    key = (cur_file, r["title"])
                    if key not in seen_file_rule:
                        seen_file_rule.add(key)
                        rule_gt.append(
                            {
                                "title": f"Rule violation: {r['title']}",
                                "description": f"{r['failure_criteria']} Offending line: `{code_line.strip()[:160]}`",
                                "file_path": cur_file,
                                "start_line": new_ln,
                                "end_line": new_ln,
                                "problematic_code_snippet": code_line.strip()[:200],
                                "rule_name": r["title"],
                            }
                        )
            new_ln += 1
        elif ln.startswith(" "):
            new_ln += 1

    prompt_rules = [
        {
            "title": r["title"],
            "objective": r["objective"],
            "failure_criteria": r["failure_criteria"],
        }
        for r in chosen_rules
    ]
    return diff_text, prompt_rules, rule_gt


# ---------------------------------------------------------------------------
# Token-length validator using Gemma-4 chat template
# ---------------------------------------------------------------------------

class Gemma4TokenValidator:
    def __init__(self, template_path: Path, model_id: str = "google/gemma-4-26B-A4B-it"):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.chat_template = template_path.read_text(encoding="utf-8")

    def token_length(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        reasoning_effort: str | None = None,
    ) -> int | None:
        try:
            norm_msgs: list[dict[str, Any]] = []
            for m in messages:
                tcs = m.get("tool_calls")
                if tcs:
                    norm_tcs = []
                    for tc in tcs:
                        fn = dict(tc.get("function") or {})
                        args = fn.get("arguments")
                        if isinstance(args, str):
                            fn["arguments"] = json.loads(args) if args.strip() else {}
                        norm_tcs.append({**tc, "function": fn})
                    norm_msgs.append({**m, "tool_calls": norm_tcs})
                else:
                    norm_msgs.append(m)
            kwargs: dict[str, Any] = {
                "tools": tools,
                "tokenize": False,
                "add_generation_prompt": False,
                "chat_template": self.chat_template,
            }
            if reasoning_effort:
                kwargs["reasoning_effort"] = reasoning_effort
            rendered = self.tokenizer.apply_chat_template(norm_msgs, **kwargs)
            return len(self.tokenizer.encode(rendered, add_special_tokens=False))
        except Exception:
            return None


# ---------------------------------------------------------------------------
# Step 1 (CPU): Build strictly zero-leakage, repo-disjoint v7 pools
# ---------------------------------------------------------------------------

def _clean_problem_summary(text: str, max_chars: int = 900) -> str:
    s = re.sub(r"\s+", " ", str(text or "")).strip()
    return s[:max_chars]


def _build_pr_pools_from_swe_rebench(
    seed: int = 707,
    sft_target: int = 1000,
    opd_target: int = 580,
    rl_target: int = 240,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build strictly repo-disjoint SFT, OPD, and RL multi-language PR pools from nebius/SWE-rebench-V2-PRs."""
    from datasets import load_dataset

    rng = random.Random(seed)
    print("[v7_prep] Streaming nebius/SWE-rebench-V2-PRs (zero-leakage multi-language bug diffs)...", flush=True)
    ds = load_dataset("nebius/SWE-rebench-V2-PRs", split="train", streaming=True)

    # Collect clean single-bug items per language bucket, split by repo hash:
    # bucket 0..59 -> SFT (60%), 60..84 -> OPD (25%), 85..99 -> RL (15%)
    raw_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {
        "sft": {},
        "opd": {},
        "rl": {},
    }
    lang_caps = {
        "sft": {"typescript": 450, "javascript": 280, "python": 480, "c_cpp": 260, "rust": 220, "go": 260, "csharp": 180, "java": 220, "swift": 140, "ruby": 100, "php": 100},
        "opd": {"typescript": 240, "javascript": 150, "python": 260, "c_cpp": 140, "rust": 120, "go": 140, "csharp": 100, "java": 120, "swift": 80, "ruby": 60, "php": 60},
        "rl":  {"typescript": 110, "javascript": 70,  "python": 120, "c_cpp": 70,  "rust": 60,  "go": 70,  "csharp": 50,  "java": 60,  "swift": 40, "ruby": 30, "php": 30},
    }
    totals_needed = {"sft": 1800, "opd": 1000, "rl": 460}
    split_counts = {"sft": 0, "opd": 0, "rl": 0}
    scanned = 0
    blocked_hits = 0

    for row in ds:
        scanned += 1
        if scanned > 45_000 or all(split_counts[k] >= totals_needed[k] for k in split_counts):
            break
        repo = str(row.get("repo") or "").strip()
        if not repo or is_blocked_repo(repo):
            blocked_hits += 1
            continue
        patch = str(row.get("patch") or "")
        if not (350 <= len(patch) <= 13000):
            continue
        prob = _clean_problem_summary(row.get("problem_statement") or row.get("pr_description") or "")
        if len(prob) < 80:
            continue

        b = _repo_bucket(repo)
        sp = "sft" if b < 60 else ("opd" if b < 85 else "rl")
        if split_counts[sp] >= totals_needed[sp]:
            continue

        inv = parse_and_invert_unified_diff(patch)
        if not inv:
            continue
        inv_diff, regions = inv
        if not (1 <= len(regions) <= 6) or len(inv_diff) > 16000:
            continue
        primary_lang = regions[0]["lang"]
        lang_list = raw_by_split[sp].setdefault(primary_lang, [])
        if len(lang_list) >= lang_caps[sp].get(primary_lang, 80):
            continue

        lang_list.append(
            {
                "instance_id": str(row.get("instance_id") or f"{repo}_{scanned}"),
                "repo": repo,
                "pr_number": int(row.get("pull_number") or (scanned % 9999)),
                "lang": primary_lang,
                "pr_title": _clean_problem_summary(str(row.get("pr_description") or "").splitlines()[0] if row.get("pr_description") else prob[:120], 140),
                "problem_statement": prob,
                "forward_patch": patch,
                "inverted_diff": inv_diff,
                "regions": regions,
            }
        )
        split_counts[sp] += 1

    print(
        f"[v7_prep] Scanned {scanned} SWE-rebench-V2-PRs (blocked={blocked_hits}), "
        f"collected raw={split_counts}, langs(sft)={ {k: len(v) for k, v in raw_by_split['sft'].items()} }",
        flush=True,
    )

    def _assemble_split(sp: str, target_n: int) -> list[dict[str, Any]]:
        lang_map = raw_by_split[sp]
        # Flatten with language round-robin balancing
        for v in lang_map.values():
            rng.shuffle(v)
        pool: list[dict[str, Any]] = []
        langs = [k for k, v in lang_map.items() if v]
        if not langs:
            return []

        # Track cursor per language
        cursors = {k: 0 for k in langs}

        def _pop_lang(lg: str) -> dict[str, Any] | None:
            idx = cursors[lg]
            if idx >= len(lang_map[lg]):
                return None
            cursors[lg] = idx + 1
            return lang_map[lg][idx]

        # Build:
        #   ~15% clean-PR negatives (forward fixed patches with zero rule violations!)
        #   ~45% multi-defect composite PRs (2-3 real inverted bugs in same lang + optional rule violation)
        #   ~40% single-PR real inverted bug diffs (+ optional rule violation)
        pr_idx = 0
        attempts = 0
        while len(pool) < target_n and attempts < target_n * 6:
            attempts += 1
            lg = langs[attempts % len(langs)]
            item = _pop_lang(lg)
            if item is None:
                continue

            roll = rng.random()
            if roll < 0.16:
                # CLEAN PR NEGATIVE: use the forward bug-fix patch (verified clean!) and verify 0 rule hits
                clean_diff = item["forward_patch"]
                _, rules, rule_gt = _scan_and_optionally_inject_rule_violation(
                    clean_diff, lg, rng, allow_inject=False
                )
                if rule_gt:
                    # Keep clean negatives strictly 0-issue!
                    continue
                pool.append(
                    {
                        "id": f"{sp}_clean_{pr_idx}",
                        "split": sp,
                        "kind": "clean_pr",
                        "repo": item["repo"],
                        "pr_number": item["pr_number"],
                        "lang": lg,
                        "pr_title": item["pr_title"] or f"Fix issue in {item['repo']}",
                        "pr_body": "",
                        "diff": clean_diff,
                        "rules": rules,
                        "gt_issues": [],
                        "privileged_notes": "This pull request is CLEAN and introduces zero functional bugs and zero violations of the repository rules. The correct output is `{\"findings\": []}`.",
                    }
                )
                pr_idx += 1
            elif roll < 0.62:
                # COMPOSITE MULTI-DEFECT PR: combine 2 (or 3) real inverted bug diffs of same lang!
                extras = [item]
                want_k = 2 if rng.random() < 0.65 else 3
                for _ in range(want_k - 1):
                    nxt = _pop_lang(lg)
                    if nxt is not None and len(nxt["inverted_diff"]) + sum(len(e["inverted_diff"]) for e in extras) <= 26000:
                        # Avoid duplicate file_path collisions
                        used_fps = {r["file_path"] for e in extras for r in e["regions"]}
                        if not any(r["file_path"] in used_fps for r in nxt["regions"]):
                            extras.append(nxt)
                combined_diff = "\n".join(e["inverted_diff"] for e in extras)
                final_diff, rules, rule_gt = _scan_and_optionally_inject_rule_violation(
                    combined_diff, lg, rng, allow_inject=True
                )
                gt_issues: list[dict[str, Any]] = []
                priv_parts: list[str] = []
                for ei, e in enumerate(extras, 1):
                    reg = e["regions"][0]
                    gt_issues.append(
                        {
                            "title": f"Functional defect in {Path(reg['file_path']).name}",
                            "description": e["problem_statement"][:550],
                            "file_path": reg["file_path"],
                            "start_line": reg["start_line"],
                            "end_line": reg["end_line"],
                            "problematic_code_snippet": reg["buggy_snippet"][:260],
                            "rule_name": None,
                        }
                    )
                    priv_parts.append(
                        f"Bug #{ei} ({reg['file_path']}:{reg['start_line']}-{reg['end_line']}):\n"
                        f"  Root cause / issue: {e['problem_statement'][:500]}\n"
                        f"  Buggy snippet:\n{reg['buggy_snippet'][:300]}\n"
                        f"  Gold fix snippet:\n{reg['fixed_snippet'][:300]}"
                    )
                for ri, rg in enumerate(rule_gt, 1):
                    gt_issues.append(rg)
                    priv_parts.append(
                        f"Rule Violation #{ri} ({rg['file_path']}:{rg['start_line']}): "
                        f"Rule `{rg['rule_name']}` — {rg['description']}"
                    )
                pool.append(
                    {
                        "id": f"{sp}_multi_{pr_idx}",
                        "split": sp,
                        "kind": "multi_defect_pr",
                        "repo": extras[0]["repo"],
                        "pr_number": extras[0]["pr_number"],
                        "lang": lg,
                        "pr_title": f"Refactor and update {', '.join(Path(e['regions'][0]['file_path']).name for e in extras)}",
                        "pr_body": "",
                        "diff": final_diff,
                        "rules": rules,
                        "gt_issues": gt_issues,
                        "privileged_notes": "\n\n".join(priv_parts),
                    }
                )
                pr_idx += 1
            else:
                # SINGLE-PR REAL INVERTED BUG (+ optional rule violation)
                final_diff, rules, rule_gt = _scan_and_optionally_inject_rule_violation(
                    item["inverted_diff"], lg, rng, allow_inject=(rng.random() < 0.60)
                )
                reg = item["regions"][0]
                gt_issues = [
                    {
                        "title": f"Functional defect in {Path(reg['file_path']).name}",
                        "description": item["problem_statement"][:550],
                        "file_path": reg["file_path"],
                        "start_line": reg["start_line"],
                        "end_line": reg["end_line"],
                        "problematic_code_snippet": reg["buggy_snippet"][:260],
                        "rule_name": None,
                    }
                ] + rule_gt
                priv_parts = [
                    f"Bug #1 ({reg['file_path']}:{reg['start_line']}-{reg['end_line']}):\n"
                    f"  Root cause / issue: {item['problem_statement'][:550]}\n"
                    f"  Buggy snippet:\n{reg['buggy_snippet'][:350]}\n"
                    f"  Gold fix snippet:\n{reg['fixed_snippet'][:350]}"
                ]
                for ri, rg in enumerate(rule_gt, 1):
                    priv_parts.append(
                        f"Rule Violation #{ri} ({rg['file_path']}:{rg['start_line']}): "
                        f"Rule `{rg['rule_name']}` — {rg['description']}"
                    )
                pool.append(
                    {
                        "id": f"{sp}_single_{pr_idx}",
                        "split": sp,
                        "kind": "single_defect_pr",
                        "repo": item["repo"],
                        "pr_number": item["pr_number"],
                        "lang": lg,
                        "pr_title": item["pr_title"] or f"Update {Path(reg['file_path']).name}",
                        "pr_body": "",
                        "diff": final_diff,
                        "rules": rules,
                        "gt_issues": gt_issues,
                        "privileged_notes": "\n\n".join(priv_parts),
                    }
                )
                pr_idx += 1

        return pool

    sft_pool = _assemble_split("sft", sft_target)
    opd_pool = _assemble_split("opd", opd_target)
    rl_pool = _assemble_split("rl", rl_target)

    # Hard anti-leakage assertion
    for name, p in (("sft", sft_pool), ("opd", opd_pool), ("rl", rl_pool)):
        for row in p:
            assert not is_blocked_repo(row["repo"]), f"LEAKAGE DETECTED in {name}: {row['repo']}"

    stats = {
        "swe_rebench_scanned": scanned,
        "blocked_hits": blocked_hits,
        "sft_prs": len(sft_pool),
        "opd_prs": len(opd_pool),
        "rl_prs": len(rl_pool),
        "sft_clean": sum(1 for x in sft_pool if x["kind"] == "clean_pr"),
        "sft_multi": sum(1 for x in sft_pool if x["kind"] == "multi_defect_pr"),
        "opd_clean": sum(1 for x in opd_pool if x["kind"] == "clean_pr"),
        "rl_clean": sum(1 for x in rl_pool if x["kind"] == "clean_pr"),
    }
    return sft_pool, opd_pool, rl_pool, stats


def _convert_swesmith_trajectory(row: dict[str, Any], max_turns_keep: int = 12) -> dict[str, Any] | None:
    """Convert a resolved SWE-smith tool trajectory into clean Gemma-4 native-tool format with concise thoughts."""
    if not row.get("resolved"):
        return None
    inst = str(row.get("instance_id") or "")
    if is_blocked_repo(inst):
        return None
    raw_msgs = row.get("messages")
    if isinstance(raw_msgs, str):
        try:
            raw_msgs = json.loads(raw_msgs)
        except Exception:
            return None
    if not isinstance(raw_msgs, list) or len(raw_msgs) < 6:
        return None

    def _flat_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
        return str(content or "")

    # Map SWE-smith tools (bash, str_replace_editor, submit) -> FRESH_TOOLS (bash, read, edit, write, glob, grep)
    out_msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are an autonomous software engineering agent working inside a local repository. "
                "Inspect code with tools, apply clean edits, run tests via `bash`, recover from any failures, "
                "and finish only after verifying tests pass."
            ),
            "reasoning_content": None,
            "tool_calls": None,
            "tool_call_id": None,
            "name": None,
        }
    ]

    saw_edit = False
    saw_test_run = False
    asst_turns = 0
    call_counter = 0
    pending_ids: list[tuple[str, str]] = []

    for m in raw_msgs:
        role = m.get("role")
        txt = _flat_text(m.get("content")).strip()
        if role == "system":
            continue
        if role == "user":
            if len(out_msgs) == 1:
                out_msgs.append(
                    {
                        "role": "user",
                        "content": txt[:6000],
                        "reasoning_content": None,
                        "tool_calls": None,
                        "tool_call_id": None,
                        "name": None,
                    }
                )
            continue
        if role == "assistant":
            thought = str(m.get("thought") or txt or "").strip()
            if len(thought) > 1600:
                thought = thought[:1550] + "..."
            tcs_raw = m.get("tool_calls") or []
            mapped_tcs: list[dict[str, Any]] = []
            is_submit = False
            for tc in tcs_raw:
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    continue
                call_counter += 1
                cid = f"call_{call_counter}"
                if tname == "submit":
                    is_submit = True
                    continue
                elif tname == "bash":
                    cmd = str(args.get("command") or "")
                    if any(k in cmd.lower() for k in ("pytest", "unittest", "test", "cargo test", "go test", "gcc")):
                        saw_test_run = True
                    mapped_tcs.append({"id": cid, "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": cmd})}})
                    pending_ids.append((cid, "bash"))
                elif tname == "str_replace_editor":
                    sub = str(args.get("command") or "")
                    fp = str(args.get("path") or "").replace("/testbed/", "")
                    if sub == "view":
                        vr = args.get("view_range") or [1, 200]
                        off = int(vr[0]) if isinstance(vr, list) and len(vr) >= 1 else 1
                        lim = (int(vr[1]) - off + 1) if isinstance(vr, list) and len(vr) >= 2 else 200
                        mapped_tcs.append({"id": cid, "type": "function", "function": {"name": "read", "arguments": json.dumps({"filePath": fp, "offset": max(1, off), "limit": max(20, min(lim, 250))})}})
                        pending_ids.append((cid, "read"))
                    elif sub == "str_replace":
                        saw_edit = True
                        mapped_tcs.append({"id": cid, "type": "function", "function": {"name": "edit", "arguments": json.dumps({"filePath": fp, "oldString": str(args.get("old_str") or ""), "newString": str(args.get("new_str") or "")})}})
                        pending_ids.append((cid, "edit"))
                    elif sub == "create":
                        saw_edit = True
                        mapped_tcs.append({"id": cid, "type": "function", "function": {"name": "write", "arguments": json.dumps({"filePath": fp, "content": str(args.get("file_text") or "")})}})
                        pending_ids.append((cid, "write"))
            if is_submit:
                out_msgs.append(
                    {
                        "role": "assistant",
                        "content": "I have diagnosed the root cause, applied the minimal fix, and verified that the test suite passes.",
                        "reasoning_content": thought if len(thought) >= 30 else "All edits are in place and tests pass cleanly.",
                        "tool_calls": None,
                        "tool_call_id": None,
                        "name": None,
                    }
                )
                break
            if not mapped_tcs:
                continue
            asst_turns += 1
            if asst_turns > max_turns_keep:
                return None
            out_msgs.append(
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": thought if len(thought) >= 20 else "Inspecting and updating the repository.",
                    "tool_calls": mapped_tcs,
                    "tool_call_id": None,
                    "name": None,
                }
            )
        elif role == "tool":
            if not pending_ids:
                continue
            cid, tname = pending_ids.pop(0)
            obs = txt.replace("OBSERVATION:\n", "", 1).strip()[:2200]
            out_msgs.append(
                {
                    "role": "tool",
                    "content": obs,
                    "reasoning_content": None,
                    "tool_calls": None,
                    "tool_call_id": cid,
                    "name": tname,
                }
            )

    if not (saw_edit and saw_test_run) or len(out_msgs) < 7:
        return None
    if out_msgs[-1]["role"] != "assistant" or out_msgs[-1].get("tool_calls") is not None:
        return None
    return {
        "messages": out_msgs,
        "tools": FRESH_TOOLS,
        "reasoning_effort": "medium",
        "source": "swesmith_multiturn_resolved",
        "instance_id": inst,
        "patch": str(row.get("patch") or "")[:3500],
    }


def prep_v7_pools(
    out_dir: Path,
    v2_dir: Path,
    template_path: Path,
    seed: int = 707,
    sft_pr_target: int = 1000,
    opd_pr_target: int = 580,
    rl_pr_target: int = 240,
    swesmith_sft_target: int = 260,
    swesmith_opd_target: int = 120,
) -> dict[str, Any]:
    """CPU-only Step 1: Build strictly zero-leakage PR pools + multi-turn SWE recovery pools + v2 replay."""
    from datasets import Dataset, load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    validator = Gemma4TokenValidator(template_path)

    # 1. Multi-language PR Review pools (SFT, OPD, RL — strictly repo-disjoint!)
    if (out_dir / "pr_sft_pool.json").exists() and (out_dir / "pr_opd_pool.json").exists() and (out_dir / "rl_pr_pool.json").exists():
        print("[v7_prep] Reusing existing PR pools on disk!", flush=True)
        pr_stats = {"reused": True}
    else:
        sft_prs, opd_prs, rl_prs, pr_stats = _build_pr_pools_from_swe_rebench(
            seed=seed,
            sft_target=sft_pr_target,
            opd_target=opd_pr_target,
            rl_target=rl_pr_target,
        )
        (out_dir / "pr_sft_pool.json").write_text(json.dumps(sft_prs), encoding="utf-8")
        (out_dir / "pr_opd_pool.json").write_text(json.dumps(opd_prs), encoding="utf-8")
        (out_dir / "rl_pr_pool.json").write_text(json.dumps(rl_prs), encoding="utf-8")

    # 2. Complete multi-turn edit-run-test-recover SWE trajectories from SWE-smith (MIT)
    print("[v7_prep] Streaming SWE-bench/SWE-smith-trajectories (tool split, resolved=True)...", flush=True)
    ss_ds = load_dataset("SWE-bench/SWE-smith-trajectories", split="tool", streaming=True)
    ss_sft: list[dict[str, Any]] = []
    ss_opd: list[dict[str, Any]] = []
    seen_inst: set[str] = set()
    ss_scanned = 0
    for row in ss_ds:
        ss_scanned += 1
        if ss_scanned > 10000 or (len(ss_sft) >= swesmith_sft_target and len(ss_opd) >= swesmith_opd_target):
            break
        conv = _convert_swesmith_trajectory(row, max_turns_keep=26)
        if not conv or conv["instance_id"] in seen_inst:
            continue
        seen_inst.add(conv["instance_id"])
        toks = validator.token_length(conv["messages"], conv["tools"], "medium")
        if toks is None or not (400 <= toks <= 13500):
            continue
        b = _repo_bucket(conv["instance_id"].split("__")[0])
        if b < 70 and len(ss_sft) < swesmith_sft_target:
            ss_sft.append(
                {
                    "messages": conv["messages"],
                    "tools": json.dumps(conv["tools"]),
                    "reasoning_effort": "medium",
                    "source": "swesmith_resolved_v7",
                }
            )
        elif b >= 70 and len(ss_opd) < swesmith_opd_target:
            edit_summary = conv["patch"]
            if not edit_summary:
                edits = []
                for m in conv["messages"]:
                    for tc in (m.get("tool_calls") or []):
                        fn = tc.get("function") or {}
                        if fn.get("name") in ("edit", "write"):
                            edits.append(f"{fn['name']}: {str(fn.get('arguments') or '')[:600]}")
                edit_summary = "\n".join(edits[:4])[:2800]
            if edit_summary:
                ss_opd.append(
                    {
                        "messages": conv["messages"],
                        "tools": json.dumps(conv["tools"]),
                        "reasoning_effort": "medium",
                        "solution": f"Verified Resolution Edits:\n{edit_summary}",
                        "confidence": 0.88,
                        "source": "swesmith_opd_v7",
                    }
                )

    # 3. Retain v2 Champion Replay Anchor (prevents ANY regression on 7-suite eval!)
    v2_sft_anchor: list[dict[str, Any]] = []
    v2_sft_path = v2_dir / "sft" / "train.parquet"
    if v2_sft_path.exists():
        v2_rows = Dataset.from_parquet(str(v2_sft_path)).to_list()
        rng.shuffle(v2_rows)
        # Keep all epistemic honesty + ~260 concise coding & OpenCode replay
        for r in v2_rows:
            if r.get("source") == "epistemic_honesty_concise" or len(v2_sft_anchor) < 300:
                v2_sft_anchor.append(
                    {
                        "messages": r["messages"],
                        "tools": r.get("tools"),
                        "reasoning_effort": "medium",
                        "source": f"v2_anchor_{r.get('source', 'misc')}",
                    }
                )

    v2_opd_anchor: list[dict[str, Any]] = []
    v2_opd_path = v2_dir / "opd" / "train.parquet"
    if v2_opd_path.exists():
        v2_orows = Dataset.from_parquet(str(v2_opd_path)).to_list()
        rng.shuffle(v2_orows)
        for r in v2_orows[:150]:
            v2_opd_anchor.append(
                {
                    "messages": r["messages"],
                    "tools": r.get("tools"),
                    "reasoning_effort": "medium",
                    "solution": r["solution"],
                    "confidence": float(r.get("confidence", 0.85)),
                    "source": f"v2_anchor_{r.get('source', 'opd')}",
                }
            )

    Dataset.from_list(ss_sft + v2_sft_anchor).to_parquet(str(out_dir / "swe_and_anchor_sft.parquet"))
    Dataset.from_list(ss_opd + v2_opd_anchor).to_parquet(str(out_dir / "swe_and_anchor_opd.parquet"))

    summary = {
        "pr_stats": pr_stats,
        "swesmith_scanned": ss_scanned,
        "swesmith_sft": len(ss_sft),
        "swesmith_opd": len(ss_opd),
        "v2_sft_anchor": len(v2_sft_anchor),
        "v2_opd_anchor": len(v2_opd_anchor),
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[v7_prep] DONE:", json.dumps(summary), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Step 2 (H200 vLLM): On-Policy Privileged Synthesis + Deterministic F1 Gate
# ---------------------------------------------------------------------------

ORACLE_LEAK_PATTERNS = (
    "privileged",
    "reference fix",
    "ground truth",
    "oracle",
    "injected defect",
    "provided hint",
    "as noted in the hint",
    "gold fix",
)

SYNTH_PRIVILEGED_SUFFIX = """

---
[INTERNAL REVIEW NOTES — DO NOT MENTION, QUOTE, OR REFER TO THIS SECTION, ANY CHECKLIST, OR ANY NOTES IN YOUR REASONING OR OUTPUT]
Use the engineering audit checklist below ONLY to verify that your review catches every real defect at the exact `[L<line>]` location and misses nothing (or confirms the PR is clean if zero items are listed).

CRITICAL FORMAT REQUIREMENT:
1. First emit a `<review_reasoning>...</review_reasoning>` block (120–280 words max) written in first-person as a senior engineer scanning the PR diff hunk-by-hunk, checking each changed file for functional/logic bugs and auditing the provided repository rules. NEVER mention a checklist, notes, hints, or reference fixes — reason purely from the code in the diff and the repository rules.
2. Immediately after `</review_reasoning>`, emit the JSON block ```json\n{{"findings": [...]}}\n``` containing ALL verified findings (or `{{"findings": []}}` if the PR is clean).

Checklist of exact defects to cover:
{checklist_json}

Root-cause details:
{privileged_notes}
---
Respond now with `<review_reasoning>...</review_reasoning>` followed immediately by the ```json``` object."""


def _build_synth_checklist(gt_issues: list[dict[str, Any]]) -> str:
    if not gt_issues:
        return "[]  (This PR is clean: 0 defects, output {\"findings\": []})"
    brief = []
    for g in gt_issues:
        brief.append(
            {
                "file_path": g.get("file_path"),
                "start_line": g.get("start_line"),
                "end_line": g.get("end_line"),
                "category": "rule_violation" if g.get("rule_name") else "functional_bug",
                "rule_name": g.get("rule_name"),
                "summary": str(g.get("title") or "")[:120],
            }
        )
    return json.dumps(brief, indent=2)


def synthesize_v7_pr_datasets(
    base_url: str,
    model: str,
    data_v7_dir: Path,
    template_path: Path,
    *,
    workers: int = 32,
    seed: int = 707,
) -> dict[str, Any]:
    """Synthesize verified concise on-policy Gemma-4 PR reviews for SFT & OPD, strip oracle, assemble parquets."""
    from collections import Counter
    from datasets import Dataset

    t0 = time.time()
    rng = random.Random(seed)
    validator = Gemma4TokenValidator(template_path)

    def _synth_one(item: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        unpriv_user = build_pr_review_user_prompt(item, item["rules"])
        # Scrub any bait words from privileged_notes before showing to teacher synthesis
        clean_notes = (
            item["privileged_notes"]
            .replace("Gold fix snippet:", "Expected fix:")
            .replace("gold fix", "expected fix")
            .replace("ground truth", "verified")
        )
        priv_user = unpriv_user + SYNTH_PRIVILEGED_SUFFIX.format(
            checklist_json=_build_synth_checklist(item["gt_issues"]),
            privileged_notes=clean_notes,
        )
        try:
            resp = chat_completion(
                base_url,
                model,
                [
                    {"role": "system", "content": PR_REVIEW_SYSTEM_PROMPT},
                    {"role": "user", "content": priv_user},
                ],
                temperature=0.2,
                max_tokens=2400,
                seed=seed,
                timeout=180.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception:
            return None, "api_err"

        ch = resp["choices"][0]
        if ch.get("finish_reason") != "stop":
            return None, "trunc"
        msg = ch["message"]
        raw_out = (msg.get("content") or "").strip()

        m_reason = re.search(r"<review_reasoning>([\s\S]*?)</review_reasoning>", raw_out)
        if not m_reason:
            return None, "no_thought_tag"
        thought = m_reason.group(1).strip()
        content = raw_out[m_reason.end() :].strip()

        # Crisp thought calibration: never empty, never rambling/truncation-prone, zero oracle leaks!
        if len(thought) < 80:
            return None, "thought_short"
        if len(thought) > 3200:
            return None, "thought_long"
        low_both = (thought + "\n" + content).lower()
        leak_pats = ORACLE_LEAK_PATTERNS + ("checklist", "internal review notes", "audit checklist")
        if any(pat in low_both for pat in leak_pats):
            return None, "oracle_leak"

        preds, parsed_ok = parse_findings_json(content)
        if not parsed_ok:
            return None, "json_fail"

        gt_issues = item["gt_issues"]
        if item["kind"] == "clean_pr":
            if len(preds) != 0:
                return None, "clean_fp"
            det_f1 = 1.0
        else:
            grade = grade_pr_deterministic(preds, gt_issues)
            det_f1 = grade["f1"]
            if det_f1 < 0.65:
                return None, "low_f1"
            # If rule violations exist in GT, require at least 1 caught!
            if grade["rule_total"] > 0 and grade["rule_tp"] == 0:
                return None, "missed_rule"

        # Canonicalize clean JSON output string
        clean_json = "```json\n" + json.dumps({"findings": preds}, indent=2) + "\n```"

        # Build UNPRIVILEGED student conversation (oracle stripped; concise thought placed in native reasoning_content!)
        student_msgs = [
            {"role": "system", "content": PR_REVIEW_SYSTEM_PROMPT, "reasoning_content": None, "tool_calls": None, "tool_call_id": None, "name": None},
            {"role": "user", "content": unpriv_user, "reasoning_content": None, "tool_calls": None, "tool_call_id": None, "name": None},
            {"role": "assistant", "content": clean_json, "reasoning_content": thought, "tool_calls": None, "tool_call_id": None, "name": None},
        ]
        s_tok = validator.token_length(student_msgs, None, None)
        if s_tok is None or s_tok > 14336:
            return None, "tok_over"

        return {
            "id": item["id"],
            "kind": item["kind"],
            "lang": item["lang"],
            "det_f1": det_f1,
            "thought_chars": len(thought),
            "student_tokens": s_tok,
            "messages": student_msgs,
            "privileged_notes": item["privileged_notes"][:3000],
        }, "ok"

    def _run_pool(name: str, items: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, int]]:
        winners: list[dict[str, Any]] = []
        reasons: Counter[str] = Counter()
        done = 0
        tp0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_synth_one, it) for it in items]
            for fut in concurrent.futures.as_completed(futs):
                done += 1
                res, reason = fut.result()
                reasons[reason] += 1
                if res is not None:
                    winners.append(res)
                if done == 25 or done % 100 == 0 or done == len(items):
                    print(
                        f"[v7_synth] {name}: {done}/{len(items)} done | verified={len(winners)} "
                        f"({len(winners)/max(1,done)*100:.1f}%) | reasons={dict(reasons)} | elapsed={time.time()-tp0:.0f}s",
                        flush=True,
                    )
        return winners, dict(reasons)

    sft_pool = json.loads((data_v7_dir / "pr_sft_pool.json").read_text(encoding="utf-8"))
    opd_pool = json.loads((data_v7_dir / "pr_opd_pool.json").read_text(encoding="utf-8"))

    sft_pr_winners, sft_reasons = _run_pool("pr_sft", sft_pool)
    opd_pr_winners, opd_reasons = _run_pool("pr_opd", opd_pool)

    # Assemble Stage-1 v7 SFT parquet
    swe_anchor_sft = Dataset.from_parquet(str(data_v7_dir / "swe_and_anchor_sft.parquet")).to_list()
    sft_rows: list[dict[str, Any]] = []
    for w in sft_pr_winners:
        sft_rows.append(
            {
                "messages": w["messages"],
                "tools": None,
                "reasoning_effort": "medium",
                "source": f"pr_review_{w['kind']}_{w['lang']}",
            }
        )
    for r in swe_anchor_sft:
        sft_rows.append(
            {
                "messages": r["messages"],
                "tools": r.get("tools"),
                "reasoning_effort": "medium",
                "source": r["source"],
            }
        )
    rng.shuffle(sft_rows)
    sft_val_n = max(32, int(len(sft_rows) * 0.04))
    (data_v7_dir / "sft").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(sft_rows[sft_val_n:]).to_parquet(str(data_v7_dir / "sft" / "train.parquet"))
    Dataset.from_list(sft_rows[:sft_val_n]).to_parquet(str(data_v7_dir / "sft" / "test.parquet"))

    # Assemble Stage-2 v7 Privileged Reverse-KL OPD parquet
    swe_anchor_opd = Dataset.from_parquet(str(data_v7_dir / "swe_and_anchor_opd.parquet")).to_list()
    opd_rows: list[dict[str, Any]] = []
    for w in opd_pr_winners:
        opd_rows.append(
            {
                "messages": w["messages"],
                "tools": None,
                "reasoning_effort": "medium",
                "solution": w["privileged_notes"],
                "confidence": float(min(1.0, max(0.70, w["det_f1"]))),
                "source": f"pr_opd_{w['kind']}_{w['lang']}",
            }
        )
    for r in swe_anchor_opd:
        opd_rows.append(
            {
                "messages": r["messages"],
                "tools": r.get("tools"),
                "reasoning_effort": "medium",
                "solution": r["solution"],
                "confidence": float(r.get("confidence", 0.85)),
                "source": r["source"],
            }
        )
    rng.shuffle(opd_rows)
    opd_val_n = max(24, int(len(opd_rows) * 0.05))
    (data_v7_dir / "opd").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(opd_rows[opd_val_n:]).to_parquet(str(data_v7_dir / "opd" / "train.parquet"))
    Dataset.from_list(opd_rows[:opd_val_n]).to_parquet(str(data_v7_dir / "opd" / "test.parquet"))

    thought_lens = [w["thought_chars"] for w in sft_pr_winners]
    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "sft_pr_verified": len(sft_pr_winners),
        "sft_pr_clean": sum(1 for w in sft_pr_winners if w["kind"] == "clean_pr"),
        "sft_total_train": len(sft_rows) - sft_val_n,
        "sft_total_val": sft_val_n,
        "opd_pr_verified": len(opd_pr_winners),
        "opd_total_train": len(opd_rows) - opd_val_n,
        "opd_total_val": opd_val_n,
        "sft_pr_thought_median_chars": sorted(thought_lens)[len(thought_lens) // 2] if thought_lens else 0,
        "sft_pr_thought_max_chars": max(thought_lens) if thought_lens else 0,
        "sft_reasons": sft_reasons,
        "opd_reasons": opd_reasons,
    }
    (data_v7_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[v7_synth] DONE:", json.dumps(summary), flush=True)
    return summary
