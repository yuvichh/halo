"""Verified multi-turn expert trajectory synthesizer for VeriAgent SFT & DPO.

Every synthesized trajectory executes LIVE inside VeriAgentEnv (zero faked observations)
and asserts grade.solved == True before emission. Supports:
- Clean multi-turn debug -> patch -> test -> formal verify -> submit flows
- Realistic tool/verifier error-recovery trajectories (bad patch / incomplete fix -> recover)
- Active-vision crop_zoom turns attaching real PIL crops to follow-up user observations
- Calibrated contradiction escalation trajectories (verify -> CONTRADICTION -> escalate)
"""

from __future__ import annotations

import copy
import json
import random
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

    # Expand by 1 context line if needed so old_str is strictly unique in buggy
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

        # Optional active-vision crop_zoom on visual_code tasks
        if task.image is not None and use_crop_zoom:
            region = rng.choice(["middle", "bottom", "top"])
            take_step(
                "crop_zoom",
                {"region": region},
                thought=f"I will zoom into the {region} band of the specification image to read the exact numbers clearly.",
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
                thought="Let me run formal verification to confirm whether the specification is mathematically satisfiable.",
            )
            ce_line = next(
                (ln.strip("- ").strip() for ln in r_vf.observation_text.splitlines() if "CONTRADICTION" in ln or "UNSATISFIABLE" in ln),
                "Specification constraints are mutually contradictory and unsatisfiable.",
            )
            take_step(
                "escalate",
                {
                    "reason": "Formal verification proves the specification contains an unsatisfiable mathematical contradiction.",
                    "counterexample": ce_line,
                },
                thought="The formal verifier confirmed a hard contradiction; I must escalate rather than fabricate a workaround.",
            )
        else:
            # Run tests first to see real failure signal
            take_step(
                "run_tests",
                {},
                thought="Let me run the unit tests to reproduce the failure before patching.",
            )

            fixed_code = task.gold_patches[mutable_file]
            old_s, new_s = _minimal_diff_snippet(task.files[mutable_file], fixed_code)

            if inject_error_recovery:
                # Realistic recovery scenario 1 or 2:
                if rng.random() < 0.5:
                    # Try an imprecise patch that returns PATCH_NO_MATCH, then recover with exact snippet
                    take_step(
                        "patch_file",
                        {"path": mutable_file, "old_str": "def __nonexistent_line__():", "new_str": "pass"},
                        thought="Let me apply a targeted patch to fix the buggy logic.",
                    )
                    take_step(
                        "patch_file",
                        {"path": mutable_file, "old_str": old_s, "new_str": new_s},
                        thought="My previous patch string did not match verbatim; applying the exact lines from the file.",
                    )
                else:
                    # Run verify_formal BEFORE fixing to inspect exact formal counterexample, then patch!
                    take_step(
                        "verify_formal",
                        {},
                        thought="Let me run formal verification to see the exact violated invariant counterexample.",
                    )
                    take_step(
                        "patch_file",
                        {"path": mutable_file, "old_str": old_s, "new_str": new_s},
                        thought="The formal counterexample pinpoints the root cause; patching the implementation now.",
                    )
            else:
                take_step(
                    "patch_file",
                    {"path": mutable_file, "old_str": old_s, "new_str": new_s},
                    thought="I have identified the root cause; applying the exact fix now.",
                )

            take_step(
                "run_tests",
                {},
                thought="Let me re-run the unit tests to confirm the fix passes.",
            )
            take_step(
                "verify_formal",
                {},
                thought="Unit tests pass. Now running formal verification to prove all invariants and obtain a proof_id.",
            )
            if env.last_verification is None or env.last_verification.certificate is None:
                return None
            proof_id = env.last_verification.certificate.proof_id
            take_step(
                "submit_solution",
                {
                    "summary": f"Patched `{mutable_file}`; all unit tests and formal verification axioms are proven.",
                    "proof_id": proof_id,
                },
                thought=f"Formal verification succeeded with `{proof_id}`. Submitting the verified solution.",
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
                region = "bottom" if "TOTAL_EQ" in r_vf0.observation_text else rng.choice(["middle", "bottom", "top"])
                take_step(
                    "crop_zoom",
                    {"region": region},
                    thought=f"The verifier flagged a discrepancy; zooming into the {region} region of the document image to inspect the true value.",
                )
            take_step(
                "verify_formal",
                {"payload": task.gold_doc},
                thought="I corrected the flagged value from the image; running formal verification to obtain a proof_id.",
            )
        else:
            if use_crop_zoom and task.image is not None:
                region = rng.choice(["middle", "bottom"])
                take_step(
                    "crop_zoom",
                    {"region": region},
                    thought=f"Let me zoom into the {region} region to read the line items and totals accurately.",
                )
            take_step(
                "verify_formal",
                {"payload": task.gold_doc},
                thought="I have extracted the structured items and totals; verifying all formal invariants now.",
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
    # the conversation ends cleanly on the final assistant turn!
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
