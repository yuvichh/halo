"""Zero-Leakage Frontier v7b Dense Multi-File / Multi-Rule PR Audit Data Pipeline.

Directly addresses the exact empirical bottleneck measured on v7 Stage-1 SFT:
  - v7 Stage-1 eliminated truncation (95% -> 1.0%) and achieved 85.14% Precision,
    but averaged only 0.74 preds/PR (50/100 empty `[]`) vs 5.8 GT/PR because Stage-1
    PRs averaged ~1.6 defects/PR with 21.6% clean negatives.
  - v7b constructs dense, realistic 4-10 file production PRs (4-8 verified defects/PR:
    3-5 real inverted bugs from nebius/SWE-rebench-V2-PRs + 1-3 multi-file repo-rule
    violations, only 5% clean-PR negatives) with systematic File-by-File + Rule-by-Rule
    internal audit reasoning inside Gemma-4's native `<|channel>thought` channel.

Strictly ZERO leakage:
  - Reuses the programmatic Qodo 8-repo + eval-repo firewall (`is_blocked_repo`)
    with hard assertions on every single generated PR.
  - Strictly repo-hash-disjoint splits across SFT (0..59), OPD (60..84), and RL (85..99).
"""

from __future__ import annotations

import concurrent.futures
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from projects.gemma4_swe.data_pipeline_v7 import (
    ORACLE_LEAK_PATTERNS,
    REPO_RULE_LIBRARY,
    Gemma4TokenValidator,
    _clean_problem_summary,
    _HUNK_HDR_RE,
    _lang_rule_bucket,
    _repo_bucket,
    is_blocked_repo,
    parse_and_invert_unified_diff,
)
from projects.gemma4_swe.eval_frontier_v7 import (
    PR_REVIEW_SYSTEM_PROMPT,
    build_pr_review_user_prompt,
    chat_completion,
    grade_pr_deterministic,
    parse_findings_json,
)


def _inject_multiple_rule_violations(
    diff_text: str,
    lang: str,
    rng: random.Random,
    inject_k: int,
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach 10-12 repo rules, inject up to `inject_k` DISTINCT rule violations into DISTINCT hunks,
    updating every hunk header so `[L<num>]` line numbers stay 100% exact, then scan deterministically.
    """
    bucket = _lang_rule_bucket(lang)
    all_rules = list(REPO_RULE_LIBRARY[bucket])
    rng.shuffle(all_rules)
    chosen_rules = all_rules[: min(11, len(all_rules))]

    # Candidate surgical injections per language bucket (each matches its rule's detect_re!)
    if bucket == "js_ts":
        inject_templates = [
            ("No Debug Console Statements in Production Code", lambda ind: f"+{ind}console.log('trace:', {rng.randint(10, 99)});"),
            ("Use Workspace Package Manager (pnpm/yarn) Consistently", lambda ind: f"+{ind}// TODO: run npm install after updating deps"),
            ("Prefer Const Over Var Declarations", lambda ind: f"+{ind}var _tmpState = null;"),
            ("Enforce Strict Equality Operators", lambda ind: f"+{ind}if (typeof _tmpFlag != 'undefined' && _tmpFlag == 1) {{}}"),
            ("Never Swallow Promise Rejections Silently", lambda ind: f"+{ind}Promise.resolve().catch(() => {{}});"),
            ("Explicitly Specify Radix in parseInt", lambda ind: f"+{ind}const _parsedLimit = parseInt('10');"),
        ]
        if lang == "typescript":
            inject_templates.append(("Avoid Implicit Any Type Annotations", lambda ind: f"+{ind}const _rawPayload: any = undefined;"))
    elif bucket == "python":
        inject_templates = [
            ("No Raw Print Debugging in Library Modules", lambda ind: f"+{ind}print('DEBUG trace state')"),
            ("Compare Singletons with `is` / `is not`", lambda ind: f"+{ind}if None == False: pass"),
            ("Forbid Bare Except Clauses", lambda ind: f"+{ind}try:\n+{ind}    pass\n+{ind}except:\n+{ind}    pass"),
            ("No Mutable Default Arguments", lambda ind: f"+{ind}def _collect_items(buf=[]): return buf"),
        ]
    else:
        inject_templates = []
        if lang == "rust":
            inject_templates = [
                ("No Debug Print Statements in Production Code", lambda ind: f'+{ind}println!("DEBUG trace");'),
                ("Avoid Unchecked unwrap() / panic!() in Production Rust Paths", lambda ind: f'+{ind}let _chk = Some(1).unwrap();'),
            ]
        elif lang == "go":
            inject_templates = [
                ("No Debug Print Statements in Production Code", lambda ind: f'+{ind}fmt.Println("DEBUG trace")'),
                ("Do Not Ignore Returned Errors", lambda ind: f'+{ind}_ = fmt.Sprintf("check")'),
            ]
        elif lang == "csharp":
            inject_templates = [
                ("No Debug Print Statements in Production Code", lambda ind: f'+{ind}Console.WriteLine("DEBUG trace");'),
                ("Avoid Blocking Calls Inside Async Handlers", lambda ind: f'+{ind}var _ = System.Threading.Tasks.Task.CompletedTask.Wait();'),
            ]
        elif lang == "c_cpp":
            inject_templates = [
                ("No Debug Print Statements in Production Code", lambda ind: f'+{ind}printf("DEBUG trace\\n");'),
                ("Avoid Unsafe C String Functions (strcpy / sprintf / gets)", lambda ind: f'+{ind}/* strcpy(dst, src); */ sprintf(buf, "%s", "ok");'),
            ]
        elif lang == "swift":
            inject_templates = [
                ("Avoid Force-Unwrapping Optionals in Swift", lambda ind: f'+{ind}let _ = try! JSONSerialization.data(withJSONObject: [])'),
            ]

    lines = diff_text.splitlines()
    if inject_k > 0 and inject_templates:
        rng.shuffle(inject_templates)
        selected_templates = inject_templates[: min(inject_k, len(inject_templates))]

        # Find all hunk header indices; prefer injecting into DISTINCT files/hunks from bottom to top
        # so earlier line indices don't shift when inserting!
        hunk_starts = [idx for idx, l in enumerate(lines) if _HUNK_HDR_RE.match(l)]
        # Map each hunk to its file header so we spread injections across different files
        hunk_info: list[tuple[int, int, str]] = []
        cur_f = ""
        for idx, l in enumerate(lines):
            if l.startswith("+++ b/"):
                cur_f = l[6:].strip()
            elif _HUNK_HDR_RE.match(l):
                h_end = next((x for x in hunk_starts if x > idx), len(lines))
                hunk_info.append((idx, h_end, cur_f))

        # Pick distinct files first
        rng.shuffle(hunk_info)
        picked_hunks: list[tuple[int, int, str]] = []
        used_files: set[str] = set()
        for hi in hunk_info:
            if hi[2] not in used_files:
                picked_hunks.append(hi)
                used_files.add(hi[2])
            if len(picked_hunks) >= len(selected_templates):
                break
        # Sort descending by hunk start index so insertions never shift earlier indices!
        picked_hunks.sort(key=lambda x: x[0], reverse=True)

        required_titles: list[str] = []
        for (h_idx, h_end, _fpath), (r_title, mk_line) in zip(picked_hunks, selected_templates):
            cand_pos = [j for j in range(h_idx + 1, h_end) if lines[j].startswith("+") and len(lines[j].strip()) > 6]
            if not cand_pos:
                continue
            ins_at = rng.choice(cand_pos)
            indent = re.match(r"^(\s*)", lines[ins_at][1:]).group(1)
            raw_ins = mk_line(indent)
            ins_lines = raw_ins.splitlines()
            m = _HUNK_HDR_RE.match(lines[h_idx])
            if not m:
                continue
            old_s = int(m.group(1))
            old_l = int(m.group(2)) if m.group(2) is not None else 1
            new_s = int(m.group(3))
            new_l = int(m.group(4)) if m.group(4) is not None else 1
            tail = m.group(5) or ""
            lines[h_idx] = f"@@ -{old_s},{old_l} +{new_s},{new_l + len(ins_lines)} @@{tail}"
            for offset, iln in enumerate(ins_lines):
                lines.insert(ins_at + 1 + offset, iln)
            required_titles.append(r_title)

        diff_text = "\n".join(lines)
        # Ensure all injected rule titles are present in chosen_rules
        for req_t in required_titles:
            if not any(r["title"] == req_t for r in chosen_rules):
                for r in REPO_RULE_LIBRARY[bucket]:
                    if r["title"] == req_t:
                        chosen_rules.append(r)
                        break
        rng.shuffle(chosen_rules)

    # Deterministically scan ALL added `+` lines in diff_text against chosen_rules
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


def prep_v7b_dense_pools(
    out_dir: Path,
    v7_dir: Path,
    seed: int = 777,
    sft_target: int = 760,
    opd_target: int = 420,
    rl_target: int = 220,
) -> dict[str, Any]:
    """CPU Step 1: Build dense 4-8 defect multi-file PR pools across 7+ languages with 0% Qodo leakage."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    print("[v7b_prep] Streaming nebius/SWE-rebench-V2-PRs for dense 4-8 defect multi-file PRs...", flush=True)
    ds = load_dataset("nebius/SWE-rebench-V2-PRs", split="train", streaming=True)

    raw_by_split: dict[str, dict[str, list[dict[str, Any]]]] = {"sft": {}, "opd": {}, "rl": {}}
    # Generous supply per split so we can compose 3-5 bugs per PR across all Qodo languages
    lang_caps = {
        "sft": {"typescript": 750, "javascript": 480, "python": 750, "c_cpp": 450, "rust": 420, "go": 420, "csharp": 350, "java": 300, "swift": 280, "ruby": 180, "php": 180},
        "opd": {"typescript": 420, "javascript": 280, "python": 420, "c_cpp": 260, "rust": 240, "go": 240, "csharp": 200, "java": 180, "swift": 160, "ruby": 100, "php": 100},
        "rl":  {"typescript": 240, "javascript": 160, "python": 240, "c_cpp": 150, "rust": 140, "go": 140, "csharp": 120, "java": 100, "swift": 100, "ruby": 60, "php": 60},
    }
    totals_needed = {"sft": 3200, "opd": 1800, "rl": 960}
    split_counts = {"sft": 0, "opd": 0, "rl": 0}
    scanned = 0
    blocked_hits = 0

    for row in ds:
        scanned += 1
        if scanned > 80_000 or all(split_counts[k] >= totals_needed[k] for k in split_counts):
            break
        repo = str(row.get("repo") or "").strip()
        if not repo or is_blocked_repo(repo):
            blocked_hits += 1
            continue
        patch = str(row.get("patch") or "")
        # Compact single-bug hunks (300..6500 chars) pack 3-5 bugs cleanly into a 10K-13K token PR!
        if not (300 <= len(patch) <= 6500):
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
        if not (1 <= len(regions) <= 4) or len(inv_diff) > 7500:
            continue
        primary_lang = regions[0]["lang"]
        lang_list = raw_by_split[sp].setdefault(primary_lang, [])
        if len(lang_list) >= lang_caps[sp].get(primary_lang, 100):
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
        f"[v7b_prep] Scanned {scanned} rows (blocked={blocked_hits}), raw={split_counts}, "
        f"sft_langs={ {k: len(v) for k, v in raw_by_split['sft'].items()} }",
        flush=True,
    )

    def _assemble_dense(sp: str, target_n: int) -> list[dict[str, Any]]:
        lang_map = raw_by_split[sp]
        for v in lang_map.values():
            rng.shuffle(v)
        langs = [k for k, v in lang_map.items() if len(v) >= 4]
        if not langs:
            return []
        cursors = {k: 0 for k in langs}

        def _pop(lg: str) -> dict[str, Any] | None:
            idx = cursors[lg]
            if idx >= len(lang_map[lg]):
                return None
            cursors[lg] = idx + 1
            return lang_map[lg][idx]

        pool: list[dict[str, Any]] = []
        pr_idx = 0
        attempts = 0
        while len(pool) < target_n and attempts < target_n * 8:
            attempts += 1
            lg = langs[attempts % len(langs)]
            first = _pop(lg)
            if first is None:
                continue

            roll = rng.random()
            if roll < 0.05:
                # 5% CLEAN multi-file PR (2 clean forward patches combined, strictly 0 rule violations)
                clean_parts = [first["forward_patch"]]
                used_fps = {r["file_path"] for r in first["regions"]}
                nxt = _pop(lg)
                if nxt is not None and not any(r["file_path"] in used_fps for r in nxt["regions"]):
                    if len(clean_parts[0]) + len(nxt["forward_patch"]) <= 18000:
                        clean_parts.append(nxt["forward_patch"])
                clean_diff = "\n".join(clean_parts)
                _, rules, rule_gt = _inject_multiple_rule_violations(clean_diff, lg, rng, inject_k=0)
                if rule_gt:
                    continue
                pool.append(
                    {
                        "id": f"{sp}_clean_{pr_idx}",
                        "split": sp,
                        "kind": "clean_pr",
                        "repo": first["repo"],
                        "pr_number": first["pr_number"],
                        "lang": lg,
                        "pr_title": first["pr_title"] or f"Refactor {first['repo']} modules",
                        "pr_body": "",
                        "diff": clean_diff,
                        "rules": rules,
                        "gt_issues": [],
                        "privileged_notes": "This pull request is CLEAN and introduces zero functional bugs and zero violations of the repository rules. The correct output is `{\"findings\": []}`.",
                    }
                )
                pr_idx += 1
                continue

            # 20% medium (2-3 bugs + 1-2 rules), 75% dense multi-file (3-5 bugs + 2-3 rules -> 5-8 GT defects!)
            want_bugs = rng.choice([2, 3]) if roll < 0.25 else rng.choice([3, 4, 4, 5])
            inject_k = rng.choice([1, 2]) if roll < 0.25 else rng.choice([2, 2, 3])

            extras = [first]
            used_fps = {r["file_path"] for r in first["regions"]}
            cur_len = len(first["inverted_diff"])
            for _ in range(want_bugs - 1):
                nxt = _pop(lg)
                if nxt is None:
                    break
                if cur_len + len(nxt["inverted_diff"]) > 24000:
                    continue
                if any(r["file_path"] in used_fps for r in nxt["regions"]):
                    continue
                extras.append(nxt)
                used_fps.update(r["file_path"] for r in nxt["regions"])
                cur_len += len(nxt["inverted_diff"])

            combined_diff = "\n".join(e["inverted_diff"] for e in extras)
            final_diff, rules, rule_gt = _inject_multiple_rule_violations(combined_diff, lg, rng, inject_k=inject_k)
            # Re-compute exact line ranges of each functional bug after rule injections?
            # Because injected rule lines may have shifted line numbers slightly inside a hunk,
            # we locate each bug's file_path & updated line range directly from `final_diff`!
            file_hunk_ranges: dict[str, list[tuple[int, int]]] = {}
            cf = None
            nl = 0
            for ln in final_diff.splitlines():
                if ln.startswith("+++ b/"):
                    cf = ln[6:].strip()
                else:
                    hm = _HUNK_HDR_RE.match(ln)
                    if hm and cf:
                        st = int(hm.group(3))
                        cnt = int(hm.group(4)) if hm.group(4) is not None else 1
                        file_hunk_ranges.setdefault(cf, []).append((st, st + max(1, cnt) - 1))

            gt_issues: list[dict[str, Any]] = []
            priv_parts: list[str] = []
            for ei, e in enumerate(extras, 1):
                reg = e["regions"][0]
                fp = reg["file_path"]
                st, en = reg["start_line"], reg["end_line"]
                if fp in file_hunk_ranges:
                    # Keep within the updated hunk range
                    hs, he = file_hunk_ranges[fp][0]
                    st = max(hs, min(st, he))
                    en = max(st, min(en + 3, he))
                gt_issues.append(
                    {
                        "title": f"Functional defect in {Path(fp).name}",
                        "description": e["problem_statement"][:480],
                        "file_path": fp,
                        "start_line": st,
                        "end_line": en,
                        "problematic_code_snippet": reg["buggy_snippet"][:220],
                        "rule_name": None,
                    }
                )
                priv_parts.append(
                    f"Bug #{ei} ({fp}:{st}-{en}):\n"
                    f"  Root cause: {e['problem_statement'][:420]}\n"
                    f"  Buggy snippet:\n{reg['buggy_snippet'][:240]}\n"
                    f"  Expected fix:\n{reg['fixed_snippet'][:240]}"
                )
            for ri, rg in enumerate(rule_gt[:4], 1):
                gt_issues.append(rg)
                priv_parts.append(
                    f"Rule Violation #{ri} ({rg['file_path']}:{rg['start_line']}): "
                    f"Rule `{rg['rule_name']}` — {rg['description'][:240]}"
                )

            kind = "dense_multifile_pr" if len(gt_issues) >= 4 else "medium_multifile_pr"
            pool.append(
                {
                    "id": f"{sp}_dense_{pr_idx}",
                    "split": sp,
                    "kind": kind,
                    "repo": extras[0]["repo"],
                    "pr_number": extras[0]["pr_number"],
                    "lang": lg,
                    "pr_title": f"Update {', '.join(Path(e['regions'][0]['file_path']).name for e in extras[:4])}",
                    "pr_body": "",
                    "diff": final_diff,
                    "rules": rules,
                    "gt_issues": gt_issues,
                    "privileged_notes": "\n\n".join(priv_parts),
                }
            )
            pr_idx += 1

        return pool

    sft_pool = _assemble_dense("sft", sft_target)
    opd_pool = _assemble_dense("opd", opd_target)
    rl_pool = _assemble_dense("rl", rl_target)

    # Hard anti-leakage assertion on every single PR
    for name, p in (("sft", sft_pool), ("opd", opd_pool), ("rl", rl_pool)):
        for row in p:
            assert not is_blocked_repo(row["repo"]), f"LEAKAGE DETECTED in {name}: {row['repo']}"

    (out_dir / "pr_sft_pool.json").write_text(json.dumps(sft_pool), encoding="utf-8")
    (out_dir / "pr_opd_pool.json").write_text(json.dumps(opd_pool), encoding="utf-8")
    (out_dir / "rl_pr_pool.json").write_text(json.dumps(rl_pool), encoding="utf-8")

    def _avg_gt(p: list[dict[str, Any]]) -> float:
        return round(sum(len(x["gt_issues"]) for x in p) / max(1, len(p)), 2)

    summary = {
        "scanned": scanned,
        "blocked_hits": blocked_hits,
        "sft_prs": len(sft_pool),
        "sft_avg_gt": _avg_gt(sft_pool),
        "sft_clean": sum(1 for x in sft_pool if x["kind"] == "clean_pr"),
        "opd_prs": len(opd_pool),
        "opd_avg_gt": _avg_gt(opd_pool),
        "opd_clean": sum(1 for x in opd_pool if x["kind"] == "clean_pr"),
        "rl_prs": len(rl_pool),
        "rl_avg_gt": _avg_gt(rl_pool),
        "rl_clean": sum(1 for x in rl_pool if x["kind"] == "clean_pr"),
        "reuses_swe_anchor_from": str(v7_dir),
    }
    (out_dir / "prep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[v7b_prep] DONE:", json.dumps(summary), flush=True)
    return summary


DENSE_SYNTH_SUFFIX = """

---
[INTERNAL REVIEW NOTES — DO NOT MENTION, QUOTE, OR REFER TO THIS SECTION, ANY CHECKLIST, OR ANY NOTES IN YOUR REASONING OR OUTPUT]
Use the engineering audit guide below ONLY to ensure your review systematically inspects EVERY modified file and EVERY repository rule, catching EVERY real defect at its exact `[L<line>]` location (or confirming the PR is clean if zero items are listed).

CRITICAL FORMAT REQUIREMENT:
1. First emit a `<review_reasoning>...</review_reasoning>` block (200–520 words max) structured as a disciplined senior engineer's systematic audit:
   - **File-by-file functional scan:** briefly walk through EVERY changed file in the diff, identifying concrete functional/logic/security/error-handling bugs at exact `[L<line>]` locations.
   - **Repository rules scan:** explicitly audit the diff against the provided Repository Rules and flag every concrete violation with its exact rule title and `[L<line>]`.
   - NEVER mention any checklist, notes, hints, or reference fixes — reason purely from the code in the diff and the repository rules.
2. Immediately after `</review_reasoning>`, emit the ```json``` block containing `{{"findings": [...]}}` with EVERY verified defect listed (never stop after 1–2 findings when multiple files or rules have real defects; emit `{{"findings": []}}` ONLY if truly clean).

Exact defects to cover:
{checklist_json}

Root-cause details:
{privileged_notes}
---
Respond now with `<review_reasoning>...</review_reasoning>` followed immediately by the ```json``` object."""


def _build_dense_checklist(gt_issues: list[dict[str, Any]]) -> str:
    if not gt_issues:
        return '[]  (This PR is clean: 0 defects, output {"findings": []})'
    brief = [
        {
            "file_path": g.get("file_path"),
            "start_line": g.get("start_line"),
            "end_line": g.get("end_line"),
            "category": "rule_violation" if g.get("rule_name") else "functional_bug",
            "rule_name": g.get("rule_name"),
            "summary": str(g.get("title") or "")[:120],
        }
        for g in gt_issues
    ]
    return json.dumps(brief, indent=2)


def synthesize_v7b_dense_datasets(
    base_url: str,
    model: str,
    data_v7b_dir: Path,
    v7_anchor_dir: Path,
    template_path: Path,
    *,
    workers: int = 32,
    seed: int = 777,
) -> dict[str, Any]:
    """Synthesize exhaustive file-by-file + rule-by-rule on-policy Gemma-4 PR audits, strip oracle, save parquets."""
    from datasets import Dataset

    t0 = time.time()
    rng = random.Random(seed)
    validator = Gemma4TokenValidator(template_path)

    def _synth_one(item: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
        unpriv_user = build_pr_review_user_prompt(item, item["rules"])
        clean_notes = (
            item["privileged_notes"]
            .replace("Gold fix snippet:", "Expected fix:")
            .replace("gold fix", "expected fix")
            .replace("ground truth", "verified")
        )
        priv_user = unpriv_user + DENSE_SYNTH_SUFFIX.format(
            checklist_json=_build_dense_checklist(item["gt_issues"]),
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
                max_tokens=3600,
                seed=seed,
                timeout=180.0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
        except Exception:
            return None, "api_err"

        ch = resp["choices"][0]
        if ch.get("finish_reason") != "stop":
            return None, "trunc"
        raw_out = (ch["message"].get("content") or "").strip()

        m_reason = re.search(r"<review_reasoning>([\s\S]*?)</review_reasoning>", raw_out)
        if not m_reason:
            return None, "no_thought_tag"
        thought = m_reason.group(1).strip()
        content = raw_out[m_reason.end() :].strip()

        if len(thought) < 120:
            return None, "thought_short"
        if len(thought) > 4800:
            return None, "thought_long"
        low_both = (thought + "\n" + content).lower()
        leak_pats = ORACLE_LEAK_PATTERNS + ("checklist", "internal review notes", "audit guide")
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
            if det_f1 < 0.70 or grade["recall"] < 0.65:
                return None, "low_f1"
            if grade["rule_total"] > 0 and grade["rule_tp"] < max(1, (grade["rule_total"] + 1) // 2):
                return None, "missed_rule"

        clean_json = "```json\n" + json.dumps({"findings": preds}, indent=2) + "\n```"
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
            "n_findings": len(preds),
            "det_f1": det_f1,
            "thought_chars": len(thought),
            "student_tokens": s_tok,
            "messages": student_msgs,
            "privileged_notes": item["privileged_notes"][:3400],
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
                    avg_f = sum(w["n_findings"] for w in winners) / max(1, len(winners))
                    print(
                        f"[v7b_synth] {name}: {done}/{len(items)} done | verified={len(winners)} "
                        f"({len(winners)/max(1,done)*100:.1f}%) | avg_findings={avg_f:.2f} | "
                        f"reasons={dict(reasons)} | elapsed={time.time()-tp0:.0f}s",
                        flush=True,
                    )
        return winners, dict(reasons)

    sft_pool = json.loads((data_v7b_dir / "pr_sft_pool.json").read_text(encoding="utf-8"))
    opd_pool = json.loads((data_v7b_dir / "pr_opd_pool.json").read_text(encoding="utf-8"))

    sft_pr_winners, sft_reasons = _run_pool("pr_sft_dense", sft_pool)
    opd_pr_winners, opd_reasons = _run_pool("pr_opd_dense", opd_pool)

    # Combine with SWE-smith multi-turn trajectories + v2 anchors from data_v7
    swe_anchor_sft = Dataset.from_parquet(str(v7_anchor_dir / "swe_and_anchor_sft.parquet")).to_list()
    sft_rows: list[dict[str, Any]] = []
    for w in sft_pr_winners:
        sft_rows.append(
            {
                "messages": w["messages"],
                "tools": None,
                "reasoning_effort": "medium",
                "source": f"pr_dense_{w['kind']}_{w['lang']}",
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
    (data_v7b_dir / "sft").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(sft_rows[sft_val_n:]).to_parquet(str(data_v7b_dir / "sft" / "train.parquet"))
    Dataset.from_list(sft_rows[:sft_val_n]).to_parquet(str(data_v7b_dir / "sft" / "test.parquet"))

    swe_anchor_opd = Dataset.from_parquet(str(v7_anchor_dir / "swe_and_anchor_opd.parquet")).to_list()
    opd_rows: list[dict[str, Any]] = []
    for w in opd_pr_winners:
        opd_rows.append(
            {
                "messages": w["messages"],
                "tools": None,
                "reasoning_effort": "medium",
                "solution": w["privileged_notes"],
                "confidence": float(min(1.0, max(0.72, w["det_f1"]))),
                "source": f"pr_dense_opd_{w['kind']}_{w['lang']}",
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
    (data_v7b_dir / "opd").mkdir(parents=True, exist_ok=True)
    Dataset.from_list(opd_rows[opd_val_n:]).to_parquet(str(data_v7b_dir / "opd" / "train.parquet"))
    Dataset.from_list(opd_rows[:opd_val_n]).to_parquet(str(data_v7b_dir / "opd" / "test.parquet"))

    thought_lens = [w["thought_chars"] for w in sft_pr_winners]
    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "sft_pr_verified": len(sft_pr_winners),
        "sft_pr_avg_findings": round(sum(w["n_findings"] for w in sft_pr_winners) / max(1, len(sft_pr_winners)), 2),
        "sft_pr_clean": sum(1 for w in sft_pr_winners if w["kind"] == "clean_pr"),
        "sft_total_train": len(sft_rows) - sft_val_n,
        "sft_total_val": sft_val_n,
        "opd_pr_verified": len(opd_pr_winners),
        "opd_pr_avg_findings": round(sum(w["n_findings"] for w in opd_pr_winners) / max(1, len(opd_pr_winners)), 2),
        "opd_total_train": len(opd_rows) - opd_val_n,
        "opd_total_val": opd_val_n,
        "sft_pr_thought_median_chars": sorted(thought_lens)[len(thought_lens) // 2] if thought_lens else 0,
        "sft_reasons": sft_reasons,
        "opd_reasons": opd_reasons,
    }
    (data_v7b_dir / "synth_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[v7b_synth] DONE:", json.dumps(summary), flush=True)
    return summary
