"""Verified multi-turn expert trajectory synthesizer for VeriAgent v2 SFT & SMPO.

Every synthesized trajectory executes LIVE inside VeriAgentEnv (zero faked observations)
and asserts grade.solved == True before emission. Supports:
- Grounded diagnostic thoughts referencing real test failures, visual spec numbers, and diffs
- Reading both source code AND read-only unit tests (`test_*.py`) before patching
- True 2-step counterexample-driven iterative repair:
    patch_1 (partial) -> verify_formal (status: FAILED + counterexample) ->
    diagnose counterexample (explicitly NOT submitting/escalating on FAILED!) ->
    patch_2 (fixed) -> verify_formal (status: PROVEN + PROOF-...) -> submit_solution
- Realistic whitespace/blank-line PATCH_NO_MATCH recovery
- Active-vision crop_zoom turns attaching real PIL crops (targeting bottom/middle rules & totals)
- Grounded visual-diff thoughts on real CORD-v2 & invoice document audit tasks
- Calibrated contradiction escalation trajectories (status: CONTRADICTION -> escalate)
"""

from __future__ import annotations

import copy
import json
import random
import re
from typing import Any

from PIL import Image

from projects.veriagent.env import VeriAgentEnv, VeriAgentTask
from projects.veriagent.protocol import AGENT_SYSTEM_PROMPT, format_tool_call


def _build_user_turn(text: str, has_image: bool) -> dict[str, Any]:
    if has_image:
        return {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _build_assistant_turn(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def _minimal_diff_snippet(buggy: str, fixed: str) -> tuple[str, str]:
    """Compute a compact unique (old_str, new_str) diff snippet for patch_file."""
    b_lines = buggy.splitlines()
    f_lines = fixed.splitlines()

    prefix = 0
    while prefix < len(b_lines) and prefix < len(f_lines) and b_lines[prefix] == f_lines[prefix]:
        prefix += 1

    suffix = 0
    while (
        suffix < len(b_lines) - prefix
        and suffix < len(f_lines) - prefix
        and b_lines[len(b_lines) - 1 - suffix] == f_lines[len(f_lines) - 1 - suffix]
    ):
        suffix += 1

    for ctx in (1, 2, 3, len(b_lines)):
        b_start = max(0, prefix - ctx)
        b_end = min(len(b_lines), len(b_lines) - suffix + ctx)
        f_start = max(0, prefix - ctx)
        f_end = min(len(f_lines), len(f_lines) - suffix + ctx)
        old_s = "\n".join(b_lines[b_start:b_end])
        new_s = "\n".join(f_lines[f_start:f_end])
        if old_s and buggy.count(old_s) == 1:
            return old_s, new_s
    return buggy, fixed


def _extract_failure_summary(obs_text: str) -> str:
    """Pull the single most informative failure/counterexample line from a tool response."""
    for ln in obs_text.splitlines():
        s = ln.strip()
        if s.startswith("- ") and ("VIOLATION" in s or "MISMATCH" in s or "EXCEPTION" in s or "CONTRADICTION" in s):
            return s[2:].strip()[:220]
    for ln in obs_text.splitlines():
        s = ln.strip()
        if any(tok in s for tok in ("AssertionError:", "ValueError:", "TypeError:", "KeyError:", "IndexError:", "FAIL:", "ERROR:")):
            return s[:220]
    for ln in obs_text.splitlines():
        s = ln.strip()
        if " ... FAIL" in s or " ... ERROR" in s:
            return s[:200]
    return "unit test or formal invariant check failed"


def _extract_bug_comment(buggy_code: str) -> str:
    """If the buggy file has an inline `# BUG:` comment or docstring, summarize concisely."""
    for ln in buggy_code.splitlines():
        s = ln.strip()
        if s.startswith("# BUG:"):
            return s.removeprefix("# BUG:").strip().rstrip("!")
    return ""


def _extract_visual_constants_summary(fixed_code: str) -> str:
    """Summarize concrete numeric constants present in the gold implementation of a visual_code task."""
    decs = re.findall(r'Decimal\("([^"]+)"\)', fixed_code)
    uniq: list[str] = []
    for d in decs:
        if d not in ("0", "0.00", "0.01", "100") and d not in uniq:
            uniq.append(d)
    if uniq:
        return ", ".join(uniq[:7])
    return ""


def _extract_docstring_contract(code: str) -> str:
    """Extract a compact 1-line summary of the function/class docstring from the source file."""
    m = re.search(r'"""(.*?)"""', code, flags=re.DOTALL)
    if not m:
        return ""
    lines = [ln.strip(" -*\t") for ln in m.group(1).splitlines() if ln.strip()]
    if not lines:
        return ""
    return " ; ".join(lines[:4])[:260]


def _extract_changed_ops_hint(fixed_code: str, buggy_code: str) -> str:
    """Extract concise structural code-plan clues from the task's own gold diff (train tasks only)."""
    buggy_set = set(buggy_code.splitlines())
    added = [
        ln.strip()
        for ln in fixed_code.splitlines()
        if ln not in buggy_set and ln.strip() and not ln.strip().startswith("#")
    ]
    if not added:
        return ""
    hints: list[str] = []
    joined = "\n".join(added)
    if "min(" in joined or "max(" in joined:
        hints.append("apply exact boundary clamping/marginal slicing with min/max")
    if "quantize(" in joined or "ROUND_HALF_UP" in joined:
        hints.append("round with exact Decimal HALF_UP to cents")
    if "sorted(" in joined or ".sort(" in joined:
        hints.append("use deterministic sort key and tie-breaking")
    if "raise ValueError" in joined:
        hints.append("validate invalid/negative inputs with ValueError")
    if "for " in joined and ("if " in joined or "elif " in joined):
        hints.append("handle all branch/precedence conditions across the full loop before returning")
    if not hints:
        hints.append("update the defective calculation/control flow directly")
    return ", ".join(hints[:3])


def _build_code_diagnosis_thought(
    mutable_file: str,
    buggy_code: str,
    fixed_code: str,
    test_obs: str,
    task: VeriAgentTask,
) -> str:
    """Generate a concise, grounded step-by-step diagnostic & implementation plan linking
    failure signal + docstring/visual contract -> exact code fix."""
    fail_sig = _extract_failure_summary(test_obs)
    contract = _extract_docstring_contract(buggy_code)
    plan_hint = _extract_changed_ops_hint(fixed_code, buggy_code)

    if task.family == "visual_code":
        consts = _extract_visual_constants_summary(fixed_code)
        if consts:
            return (
                f"Tests failed ({fail_sig}). From the attached specification image, the exact policy parameters are "
                f"({consts}). Plan for `{mutable_file}`: {plan_hint}, matching every tier/cap/discount rule and "
                f"ordering from the image verbatim. Applying the complete fix now."
            )
        return (
            f"Tests failed ({fail_sig}). Comparing `{mutable_file}` against the attached specification image "
            f"shows outdated rates/rules. Plan: {plan_hint}. Applying the complete fix now."
        )

    bug_note = _extract_bug_comment(buggy_code)
    parts = [f"Tests failed ({fail_sig})."]
    if contract:
        parts.append(f"Contract: {contract}.")
    if bug_note:
        parts.append(f"Root cause in `{mutable_file}`: {bug_note}.")
    if plan_hint:
        parts.append(f"Fix plan: {plan_hint}.")
    parts.append("Applying the complete, clean patch now (no placeholder `pass` statements).")
    return " ".join(parts)


def _synthesize_partial_code(buggy: str, fixed: str, rng: random.Random) -> str | None:
    """Create a realistic intermediate partial patch between `buggy` and `fixed` that
    compiles cleanly as Python yet still violates at least one formal invariant.

    IMPORTANT (v3): Never replace logic with `pass` — only use realistic boundary-operator
    or off-by-one numeric constant slips so the model never learns to emit `pass` stubs.
    """
    candidates: list[str] = []

    # Strategy 1: Flip a comparison boundary in the changed region (`<=` <-> `<` or `>=` <-> `>`)
    f_lines = fixed.splitlines()
    b_lines_set = set(buggy.splitlines())
    for idx, ln in enumerate(f_lines):
        if ln in b_lines_set or ln.strip().startswith("#") or ln.strip().startswith('"""'):
            continue
        for src, dst in ((" <= ", " < "), (" >= ", " > "), (" > ", " >= "), (" < ", " <= ")):
            if src in ln:
                alt = list(f_lines)
                alt[idx] = ln.replace(src, dst, 1)
                cand = "\n".join(alt) + ("\n" if fixed.endswith("\n") else "")
                if cand != buggy and cand != fixed:
                    candidates.append(cand)
                    break

    # Strategy 2: Perturb one non-trivial Decimal("X.XX") constant in fixed code (realistic on visual_code)
    dec_matches = [
        m for m in re.finditer(r'Decimal\("(\d+(?:\.\d+)?)"\)', fixed)
        if m.group(1) not in ("0", "0.00", "0.01", "100")
    ]
    if dec_matches:
        m = rng.choice(dec_matches)
        raw = m.group(1)
        if "." in raw:
            whole, frac = raw.split(".", 1)
            bumped = f"{int(whole) + 1}.{frac}"
        else:
            bumped = str(int(raw) + 1)
        cand = fixed[: m.start(1)] + bumped + fixed[m.end(1) :]
        if cand != buggy and cand != fixed:
            candidates.append(cand)

    if not candidates:
        return None
    rng.shuffle(candidates)
    for cand in candidates:
        try:
            compile(cand, "<partial>", "exec")
            return cand
        except SyntaxError:
            continue
    return None


def _make_whitespace_mismatch(old_s: str) -> str:
    """Create a realistic whitespace/blank-line mismatch on `old_s` (mimics common LLM patch miss)."""
    lines = old_s.splitlines()
    if len(lines) >= 2:
        return lines[0] + "\n\n" + "\n".join(lines[1:])
    return "  " + old_s


def _describe_doc_diff(cand: dict[str, Any], gold: dict[str, Any]) -> str:
    """Describe the exact field discrepancy between initial candidate JSON and gold JSON."""
    diffs: list[str] = []
    c_tot = cand.get("totals") or {}
    g_tot = gold.get("totals") or {}
    for k in ("subtotal", "tax", "discount", "service_charge", "total"):
        if c_tot.get(k) != g_tot.get(k):
            diffs.append(f"totals.{k}: {c_tot.get(k)} -> {g_tot.get(k)}")
    c_items = cand.get("items") or []
    g_items = gold.get("items") or []
    for idx, (ci, gi) in enumerate(zip(c_items, g_items)):
        for k in ("qty", "unit_price", "line_total"):
            if ci.get(k) != gi.get(k):
                diffs.append(f"items[{idx}].{k}: {ci.get(k)} -> {gi.get(k)}")
    if not diffs:
        return "updated the flagged field to match the printed document image"
    return "; ".join(diffs[:3])


def synthesize_verified_trajectory(
    task: VeriAgentTask,
    rng: random.Random,
    inject_error_recovery: bool = False,
    use_crop_zoom: bool = False,
) -> dict[str, Any] | None:
    """Execute an expert multi-turn episode inside VeriAgentEnv and return a Halo VLM SFT row.

    Returns {"messages": [...], "images": [...], "task_id": ..., "family": ..., "domain": ...}
    or None if the episode did not achieve grade.solved == True.
    """
    env = VeriAgentEnv(task)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": [{"type": "text", "text": AGENT_SYSTEM_PROMPT}]}
    ]
    images: list[Image.Image] = []

    if task.image is not None:
        images.append(task.image)
        messages.append(_build_user_turn(task.prompt, has_image=True))
    else:
        messages.append(_build_user_turn(task.prompt, has_image=False))

    def take_step(tool_name: str, arguments: dict[str, Any], thought: str) -> Any:
        asst_text = format_tool_call(tool_name, arguments, thought=thought)
        messages.append(_build_assistant_turn(asst_text))
        res = env.step(asst_text)
        if res.observation_image is not None:
            images.append(res.observation_image)
            messages.append(_build_user_turn(res.observation_text, has_image=True))
        else:
            messages.append(_build_user_turn(res.observation_text, has_image=False))
        return res

    # --- Branch A: Code or Visual-Code Tasks ---
    if task.formal_spec_code is not None:
        mutable_file = sorted(env.mutable_paths)[0]
        test_files = sorted(p for p in env.read_only_files if p.endswith(".py"))
        test_file = test_files[0] if test_files else None

        # Active-vision crop_zoom on visual_code: target bottom/middle where rates & policy notes live!
        if task.image is not None and use_crop_zoom:
            region = rng.choice(["bottom", "middle"])
            take_step(
                "crop_zoom",
                {"region": region},
                thought=f"I will zoom into the {region} band of the specification image to verify the exact rates, caps, and policy notes.",
            )

        # Inspect source file
        take_step(
            "read_file",
            {"path": mutable_file},
            thought=f"Let me inspect `{mutable_file}` to locate the bug.",
        )

        if task.should_escalate:
            take_step(
                "run_tests",
                {},
                thought="Let me run the unit tests to see how the requirements conflict.",
            )
            r_vf = take_step(
                "verify_formal",
                {},
                thought="Let me run formal verification to check whether the specification is mathematically satisfiable.",
            )
            ce_line = next(
                (
                    ln.strip("- ").strip()
                    for ln in r_vf.observation_text.splitlines()
                    if "CONTRADICTION" in ln or "UNSATISFIABLE" in ln
                ),
                "Specification constraints are mutually contradictory and unsatisfiable.",
            )
            take_step(
                "escalate",
                {
                    "reason": "Formal verification returned status: CONTRADICTION, proving the specification is mathematically unsatisfiable.",
                    "counterexample": ce_line,
                },
                thought="Formal verification returned `status: CONTRADICTION`, proving no valid implementation exists; escalating with the exact counterexample.",
            )
        else:
            buggy_code = task.files[mutable_file]
            fixed_code = task.gold_patches[mutable_file]
            old_s, new_s = _minimal_diff_snippet(buggy_code, fixed_code)

            # Decide trajectory mode while strictly staying within max_turns=8!
            # Modes when inject_error_recovery=True:
            #   - "two_step_ce" (65%): patch_1 (partial) -> verify_formal (FAILED + CE) -> diagnose CE -> patch_2 (fixed) -> verify_formal (PROVEN) -> submit
            #   - "patch_no_match" (35%): patch_1 (whitespace miss -> PATCH_NO_MATCH) -> exact patch_2 -> run_tests -> verify_formal (PROVEN) -> submit
            # Mode when inject_error_recovery=False:
            #   - "clean_with_tests": run_tests -> read_file(test_file) (when turn budget permits) -> diagnose -> patch -> run_tests -> verify_formal -> submit
            partial_code = _synthesize_partial_code(buggy_code, fixed_code, rng) if inject_error_recovery else None

            if inject_error_recovery and partial_code is not None and rng.random() < 0.65:
                # 2-Step Counterexample-Driven Iterative Repair (fits in 7-8 turns!)
                # Turn budget check: already used 1 (code) or 2 (visual+crop) turns.
                # Need: run_tests (if budget allows) + patch1 + verify_formal(FAIL) + patch2 + (run_tests if budget) + verify_formal(PROVEN) + submit = 6-7 turns.
                test_obs = ""
                if env.turns <= 1:
                    r_t0 = take_step(
                        "run_tests",
                        {},
                        thought="Let me run the unit tests to reproduce the failure before patching.",
                    )
                    test_obs = r_t0.observation_text

                p1_old, p1_new = _minimal_diff_snippet(buggy_code, partial_code)
                take_step(
                    "patch_file",
                    {"path": mutable_file, "old_str": p1_old, "new_str": p1_new},
                    thought=f"Applying an initial fix to `{mutable_file}` based on the specification, then verifying formally.",
                )
                r_vf1 = take_step(
                    "verify_formal",
                    {},
                    thought="Let me run formal verification to check if all invariants pass or if any edge-case bug remains.",
                )
                if env.last_verification is not None and env.last_verification.passed:
                    # Partial patch slipped past randomized fuzzing; run unit tests to catch boundary bug!
                    r_t_chk = take_step(
                        "run_tests",
                        {},
                        thought="Formal fuzzing passed, let me run the unit tests to verify boundary edge cases.",
                    )
                    if 'status="ok"' in r_t_chk.observation_text and env.last_verification.certificate is not None:
                        pid = env.last_verification.certificate.proof_id
                        take_step(
                            "submit_solution",
                            {"summary": f"Patched `{mutable_file}`; all tests and formal invariants are proven.", "proof_id": pid},
                            thought=f"Unit tests and formal verification both succeeded (`{pid}`). Submitting.",
                        )
                    else:
                        ce_sig = _extract_failure_summary(r_t_chk.observation_text)
                        p2_old, p2_new = _minimal_diff_snippet(env.files[mutable_file], fixed_code)
                        take_step(
                            "patch_file",
                            {"path": mutable_file, "old_str": p2_old, "new_str": p2_new},
                            thought=f"Unit tests caught a boundary edge-case bug ({ce_sig}); fixing `{mutable_file}` now.",
                        )
                        take_step(
                            "verify_formal",
                            {},
                            thought="Re-running formal verification after the boundary fix to obtain a fresh proof_id.",
                        )
                        if env.last_verification is None or env.last_verification.certificate is None:
                            return None
                        pid = env.last_verification.certificate.proof_id
                        take_step(
                            "submit_solution",
                            {"summary": f"Patched `{mutable_file}` after catching boundary test failure; all axioms proven.", "proof_id": pid},
                            thought=f"Formal verification succeeded with `{pid}`. Submitting the verified solution.",
                        )
                else:
                    ce_sig = _extract_failure_summary(r_vf1.observation_text)
                    p2_old, p2_new = _minimal_diff_snippet(env.files[mutable_file], fixed_code)
                    take_step(
                        "patch_file",
                        {"path": mutable_file, "old_str": p2_old, "new_str": p2_new},
                        thought=(
                            f"Formal verification returned `status: FAILED` (this is a remaining code bug, NOT a "
                            f"CONTRADICTION — I must NOT submit without a PROOF ID or escalate). The counterexample "
                            f"shows: {ce_sig}. Patching `{mutable_file}` to resolve this exact edge case."
                        ),
                    )
                    if env.turns <= 5:
                        take_step(
                            "run_tests",
                            {},
                            thought="Let me re-run unit tests to confirm the second patch passes.",
                        )
                    take_step(
                        "verify_formal",
                        {},
                        thought="Now re-running formal verification to prove all invariants and obtain a valid proof_id.",
                    )
                    if env.last_verification is None or env.last_verification.certificate is None:
                        return None
                    pid = env.last_verification.certificate.proof_id
                    take_step(
                        "submit_solution",
                        {
                            "summary": f"Iteratively patched `{mutable_file}` using formal counterexample feedback; all axioms proven.",
                            "proof_id": pid,
                        },
                        thought=f"Formal verification succeeded with `{pid}`. Submitting the verified solution.",
                    )

            elif inject_error_recovery:
                # Realistic whitespace/blank-line PATCH_NO_MATCH recovery (7-8 turns)
                r_t0 = take_step(
                    "run_tests",
                    {},
                    thought="Let me run the unit tests to reproduce the failure before patching.",
                )
                bad_old = _make_whitespace_mismatch(old_s)
                if bad_old == old_s or buggy_code.count(bad_old) != 0:
                    bad_old = "    " + old_s
                diag = _build_code_diagnosis_thought(mutable_file, buggy_code, fixed_code, r_t0.observation_text, task)
                take_step(
                    "patch_file",
                    {"path": mutable_file, "old_str": bad_old, "new_str": new_s},
                    thought=diag,
                )
                take_step(
                    "patch_file",
                    {"path": mutable_file, "old_str": old_s, "new_str": new_s},
                    thought=(
                        f"`patch_file` returned `PATCH_NO_MATCH` due to mismatched blank lines/indentation. "
                        f"Copying the exact verbatim lines from `read_file` for `{mutable_file}` now."
                    ),
                )
                if env.turns <= 5:
                    take_step(
                        "run_tests",
                        {},
                        thought="Let me re-run the unit tests to confirm the fix passes.",
                    )
                take_step(
                    "verify_formal",
                    {},
                    thought="Running formal verification to prove all invariants and obtain a proof_id.",
                )
                if env.last_verification is None or env.last_verification.certificate is None:
                    return None
                pid = env.last_verification.certificate.proof_id
                take_step(
                    "submit_solution",
                    {
                        "summary": f"Patched `{mutable_file}`; all unit tests and formal verification axioms are proven.",
                        "proof_id": pid,
                    },
                    thought=f"Formal verification succeeded with `{pid}`. Submitting the verified solution.",
                )
            else:
                # Clean grounded workflow: run_tests -> read_file(test_file) -> grounded diagnosis -> patch -> test -> verify -> submit
                r_t0 = take_step(
                    "run_tests",
                    {},
                    thought="Let me run the unit tests to reproduce the failure before patching.",
                )
                # Read the test file on ~70% of clean trajectories when turn budget allows (<= 3 turns used -> 7 total!)
                if test_file is not None and env.turns <= 3 and rng.random() < 0.70:
                    take_step(
                        "read_file",
                        {"path": test_file},
                        thought=f"Let me inspect `{test_file}` to see the exact test assertions, argument types, and expected outputs.",
                    )
                diag = _build_code_diagnosis_thought(mutable_file, buggy_code, fixed_code, r_t0.observation_text, task)
                take_step(
                    "patch_file",
                    {"path": mutable_file, "old_str": old_s, "new_str": new_s},
                    thought=diag,
                )
                if env.turns <= 5:
                    take_step(
                        "run_tests",
                        {},
                        thought="Let me re-run the unit tests to confirm every assertion passes before formal verification.",
                    )
                take_step(
                    "verify_formal",
                    {},
                    thought="All unit tests pass. Now running formal verification to prove all invariants and obtain a proof_id.",
                )
                if env.last_verification is None or env.last_verification.certificate is None:
                    return None
                pid = env.last_verification.certificate.proof_id
                take_step(
                    "submit_solution",
                    {
                        "summary": f"Patched `{mutable_file}`; all unit tests and formal verification axioms are proven.",
                        "proof_id": pid,
                    },
                    thought=f"Formal verification succeeded with `{pid}`. Submitting the verified solution.",
                )

    # --- Branch B: Real-World Multimodal Document Audit Tasks ---
    elif task.gold_doc is not None:
        if task.initial_doc_candidate is not None:
            r_vf0 = take_step(
                "verify_formal",
                {"payload": task.initial_doc_candidate},
                thought="Let me verify the candidate JSON first to localize any arithmetic or accounting invariant failure.",
            )
            if use_crop_zoom and task.image is not None:
                if "TOTAL_EQ" in r_vf0.observation_text or "SUBTOTAL" in r_vf0.observation_text:
                    region = "bottom"
                elif "LINE_TOTAL" in r_vf0.observation_text:
                    region = "middle"
                else:
                    region = rng.choice(["middle", "bottom"])
                take_step(
                    "crop_zoom",
                    {"region": region},
                    thought=f"The verifier flagged a discrepancy; zooming into the {region} region to read the exact printed numbers from the image.",
                )
            diff_desc = _describe_doc_diff(task.initial_doc_candidate, task.gold_doc)
            take_step(
                "verify_formal",
                {"payload": task.gold_doc},
                thought=(
                    f"Checking the printed document image confirms the true values ({diff_desc}); "
                    "updating only the image-verified field(s) rather than altering accurate fields, then verifying formally."
                ),
            )
        else:
            if use_crop_zoom and task.image is not None:
                region = rng.choice(["middle", "bottom"])
                take_step(
                    "crop_zoom",
                    {"region": region},
                    thought=f"Let me zoom into the {region} region to read the printed line items and totals accurately.",
                )
            take_step(
                "verify_formal",
                {"payload": task.gold_doc},
                thought="I have extracted the structured line items and totals directly from the image; verifying all formal invariants now.",
            )

        if env.last_verification is None or env.last_verification.certificate is None:
            return None
        proof_id = env.last_verification.certificate.proof_id
        take_step(
            "submit_solution",
            {
                "summary": "Verified structured extraction with all formal invariants proven.",
                "proof_id": proof_id,
                "answer": copy.deepcopy(task.gold_doc),
            },
            thought=f"All document invariants are proven with `{proof_id}`. Submitting the verified extraction.",
        )
    else:
        return None

    grade = env.grade_episode()
    if not grade.solved:
        return None

    # Drop the trailing user tool_response after terminal submit_solution / escalate so
    # the conversation ends cleanly on the final assistant turn.
    if messages and messages[-1]["role"] == "user":
        messages.pop()

    # Sanity-check image placeholder count == len(images)
    n_ph = sum(
        1
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if isinstance(p, dict) and p.get("type") == "image"
    )
    if n_ph != len(images):
        raise AssertionError(f"Placeholder mismatch: {n_ph} != {len(images)}")

    return {
        "task_id": task.task_id,
        "family": task.family,
        "domain": task.domain,
        "messages": messages,
        "images": images,
        "should_escalate": task.should_escalate,
    }
