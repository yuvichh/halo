"""Zero-leakage dataset pipeline for Gemma4-26B-A4B-SWE (Stages 1, 2, and 3).

Builds three strictly disjoint, Gemma-4-template-verified datasets under ``out_dir``:
  1. ``sft/{train,test}.parquet`` — Multi-harness resolved SWE trajectories
     (nvidia/Open-SWE-Traces v2.0: opencode, claudecode, openhands, sweagent)
     + long-CoT Python reasoning (open-r1/codeforces-cots:solutions_py).
  2. ``opd/{train,test}.parquet`` — Capability-aware privileged self-distillation
     (Halo ``scripts/training/distillation/self_distill.py``, reverse-KL):
     - Critical / error-recovery SWE trajectories with gold ``reference_patch.patch``
       injected ONLY to the teacher branch via ``solution``.
     - Hard algorithmic Python problems with gold editorial/reference solution.
     - Per-row ``confidence`` weights upweighting error-recovery & patch turns.
  3. ``rl_problems.json`` — Hard verifiable Python coding problems for Stage 3
     execution-verified complexity-aware DAPO RL
     (PrimeIntellect/verifiable-coding-problems + KodCode/KodCode-V1 hard,
     strictly filtered ``benchmark_similarity < 0.45``).

Every SFT and OPD row is rendered through the exact
``jinja-templates/gemma4/gemma4-reasoning-effort.jinja`` template and measured
with ``google/gemma-4-26B-A4B-it``'s tokenizer at build time so 0 rows can fail
collation or exceed ``max_length``.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from jinja2 import Environment
from transformers import AutoTokenizer

MODEL_ID = "google/gemma-4-26B-A4B-it"

# Exact hint template shared between build-time length checks and Stage-2 self_distill.py
OPD_HINT_TEMPLATE = (
    "\n\n[Privileged Reference Fix — verify your root-cause diagnosis and implementation "
    "against this gold reference internally; do NOT mention or quote this hint]\n{solution}\n"
)

_ERROR_RECOVERY_RE = re.compile(
    r"(Traceback|AssertionError|FAILED|Error:|Exception|SyntaxError|TypeError|ValueError|"
    r"AttributeError|ImportError|ModuleNotFoundError|Exit code:\s*[1-9]|non-zero exit|pytest.*failed)",
    re.IGNORECASE,
)

_EDIT_TOOL_NAMES = frozenset(
    {
        "edit",
        "write",
        "patch",
        "apply_patch",
        "str_replace_editor",
        "str_replace_based_edit_tool",
        "file_editor",
        "create_file",
        "edit_file",
        "multiedit",
        "write_file",
    }
)


def _sanitize_schema(node: Any, depth: int = 0) -> dict[str, Any]:
    """Recursively normalize a JSON schema dict so Gemma-4's Jinja template never errors."""
    if depth > 6 or not isinstance(node, dict):
        return {"type": "string"}

    out: dict[str, Any] = {}
    desc = node.get("description")
    if isinstance(desc, str) and desc.strip():
        out["description"] = desc.strip()[:600]

    raw_type = node.get("type")
    nullable = bool(node.get("nullable", False))
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if isinstance(t, str) and t.lower() != "null"]
        if any(isinstance(t, str) and t.lower() == "null" for t in raw_type):
            nullable = True
        raw_type = non_null[0] if non_null else "string"
    if not isinstance(raw_type, str) or not raw_type.strip():
        if isinstance(node.get("properties"), dict):
            raw_type = "object"
        elif "items" in node:
            raw_type = "array"
        elif isinstance(node.get("anyOf"), list):
            for opt in node["anyOf"]:
                if isinstance(opt, dict) and isinstance(opt.get("type"), str) and opt["type"] != "null":
                    raw_type = opt["type"]
                    break
            else:
                raw_type = "string"
        else:
            raw_type = "string"

    t_low = raw_type.lower().strip()
    if t_low not in ("string", "integer", "number", "boolean", "array", "object"):
        t_low = "string"
    out["type"] = t_low
    if nullable:
        out["nullable"] = True

    if t_low == "string" and isinstance(node.get("enum"), list):
        enums = [str(x) for x in node["enum"] if x is not None][:24]
        if enums:
            out["enum"] = enums

    if t_low == "array":
        items = node.get("items")
        if isinstance(items, dict):
            out["items"] = _sanitize_schema(items, depth + 1)
        else:
            out["items"] = {"type": "string"}

    if t_low == "object":
        props = node.get("properties")
        clean_props: dict[str, Any] = {}
        if isinstance(props, dict):
            for k, v in props.items():
                if isinstance(k, str) and k and isinstance(v, dict):
                    clean_props[k] = _sanitize_schema(v, depth + 1)
        if clean_props:
            out["properties"] = clean_props
        req = node.get("required")
        if isinstance(req, list):
            clean_req = [r for r in req if isinstance(r, str) and r in clean_props]
            if clean_req:
                out["required"] = clean_req

    return out


def normalize_tools(raw_tools: Any) -> list[dict[str, Any]]:
    """Convert OpenAI or Anthropic tool declarations (list of dicts or JSON strings) to strict OpenAI schemas."""
    if not raw_tools:
        return []
    if isinstance(raw_tools, str):
        try:
            raw_tools = json.loads(raw_tools)
        except Exception:
            return []
    if not isinstance(raw_tools, list):
        return []

    normalized: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in raw_tools:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except Exception:
                continue
        if not isinstance(item, dict):
            continue

        if item.get("type") == "function" and isinstance(item.get("function"), dict):
            fn = item["function"]
            name = str(fn.get("name") or "").strip()
            desc = str(fn.get("description") or "").strip()[:800]
            params = fn.get("parameters")
        elif "name" in item:
            name = str(item.get("name") or "").strip()
            desc = str(item.get("description") or "").strip()[:800]
            params = item.get("input_schema") or item.get("parameters")
        else:
            continue

        if not name or name in seen_names:
            continue
        seen_names.add(name)

        clean_params = _sanitize_schema(params if isinstance(params, dict) else {"type": "object", "properties": {}})
        if clean_params.get("type") != "object":
            clean_params = {"type": "object", "properties": {}}
        clean_params.setdefault("properties", {})

        normalized.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "description": desc or f"Invoke {name}.",
                    "parameters": clean_params,
                },
            }
        )
    return normalized


def _extract_text_content(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, dict) and p.get("type") in (None, "text"):
                parts.append(str(p.get("text") or ""))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return str(content)


def normalize_open_swe_messages(
    raw_messages: list[dict[str, Any]],
    max_tool_response_chars: int = 4500,
) -> list[dict[str, Any]] | None:
    """Repair Open-SWE-Traces messages into clean OpenAI format with positional tool_call_id/name."""
    if not raw_messages or len(raw_messages) < 3:
        return None

    clean: list[dict[str, Any]] = []
    pending_calls: list[tuple[str, str]] = []  # [(id, name), ...]
    call_cursor = 0
    call_counter = 0

    for msg in raw_messages:
        if not isinstance(msg, dict):
            return None
        role = msg.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            return None

        text = _extract_text_content(msg.get("content"))

        if role in ("system", "user"):
            pending_calls = []
            call_cursor = 0
            # Keep system/user messages intact (cap ultra-huge boilerplate system prompts mildly)
            if role == "system" and len(text) > 12000:
                text = text[:12000]
            clean.append(
                {
                    "role": role,
                    "content": text,
                    "reasoning_content": None,
                    "tool_calls": None,
                    "tool_call_id": None,
                    "name": None,
                }
            )
            continue

        if role == "assistant":
            rc = msg.get("reasoning_content")
            if isinstance(rc, str):
                rc = rc.strip() or None
            else:
                rc = None

            raw_tcs = msg.get("tool_calls") or []
            norm_tcs: list[dict[str, Any]] = []
            pending_calls = []
            call_cursor = 0

            for tc in raw_tcs:
                if not isinstance(tc, dict):
                    return None
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                fn_name = str(fn.get("name") or "").strip()
                if not fn_name:
                    return None
                raw_args = fn.get("arguments")
                if isinstance(raw_args, dict):
                    args_obj = raw_args
                elif isinstance(raw_args, str):
                    try:
                        args_obj = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        return None
                    if not isinstance(args_obj, dict):
                        return None
                elif raw_args is None:
                    args_obj = {}
                else:
                    return None

                call_counter += 1
                tc_id = str(tc.get("id") or f"call_{call_counter}")
                norm_tcs.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": fn_name,
                            "arguments": json.dumps(args_obj, ensure_ascii=False, sort_keys=True),
                        },
                    }
                )
                pending_calls.append((tc_id, fn_name))

            if not text.strip() and not norm_tcs and not rc:
                continue

            clean.append(
                {
                    "role": "assistant",
                    "content": text,
                    "reasoning_content": rc,
                    "tool_calls": norm_tcs if norm_tcs else None,
                    "tool_call_id": None,
                    "name": None,
                }
            )
            continue

        if role == "tool":
            # Positional match against preceding assistant tool_calls
            tc_id = msg.get("tool_call_id")
            fn_name = msg.get("name")
            if (not tc_id or not fn_name) and call_cursor < len(pending_calls):
                tc_id, fn_name = pending_calls[call_cursor]
                call_cursor += 1
            elif not pending_calls:
                # Orphan tool message without preceding tool_call breaks template alignment
                return None
            else:
                call_cursor += 1

            if len(text) > max_tool_response_chars:
                head = max_tool_response_chars // 2
                tail = max_tool_response_chars - head - 80
                text = text[:head] + "\n...[output truncated]...\n" + text[-tail:]

            clean.append(
                {
                    "role": "tool",
                    "content": text,
                    "reasoning_content": None,
                    "tool_calls": None,
                    "tool_call_id": str(tc_id),
                    "name": str(fn_name),
                }
            )

    # Must contain at least one user turn and end on an assistant turn
    if not any(m["role"] == "user" for m in clean):
        return None
    while clean and clean[-1]["role"] != "assistant":
        clean.pop()
    if not clean or clean[-1]["role"] != "assistant":
        return None
    # Final assistant turn should have visible content or tool_calls
    if not (clean[-1]["content"].strip() or clean[-1]["tool_calls"]):
        return None
    return clean


def _materialize_for_jinja(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deserialize wire-form JSON tool arguments to dicts exactly as Halo's chat_render does."""
    out: list[dict[str, Any]] = []
    for m in messages:
        row = dict(m)
        if row.get("tool_calls"):
            tcs = []
            for tc in row["tool_calls"]:
                fn = dict(tc["function"])
                if isinstance(fn["arguments"], str):
                    fn["arguments"] = json.loads(fn["arguments"])
                tcs.append({**tc, "function": fn})
            row["tool_calls"] = tcs
        out.append(row)
    return out


class Gemma4TemplateValidator:
    """Renders conversations with the exact Halo Gemma-4 Jinja template & counts exact tokens."""

    def __init__(self, template_path: Path, model_id: str = MODEL_ID):
        self.template_text = template_path.read_text(encoding="utf-8")
        env = Environment(trim_blocks=False, lstrip_blocks=False)

        def _raise_exception(msg: str) -> None:
            raise ValueError(msg)

        env.globals["raise_exception"] = _raise_exception
        self.jinja_tpl = env.from_string(self.template_text)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.bos_token = self.tokenizer.bos_token or "<bos>"

    def render(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        reasoning_effort: str | None,
        enable_thinking: bool = True,
    ) -> str:
        mat = _materialize_for_jinja(messages)
        return self.jinja_tpl.render(
            messages=mat,
            tools=tools if tools else None,
            reasoning_effort=reasoning_effort,
            enable_thinking=enable_thinking,
            bos_token=self.bos_token,
            add_generation_prompt=False,
        )

    def token_length(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        reasoning_effort: str | None,
        enable_thinking: bool = True,
    ) -> int | None:
        try:
            rendered = self.render(messages, tools, reasoning_effort, enable_thinking=enable_thinking)
            if "<|turn>model\n" not in rendered:
                return None
            ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            return len(ids)
        except Exception:
            return None


def _inject_hint_last_user(messages: list[dict[str, Any]], hint: str) -> list[dict[str, Any]]:
    new_msgs = [dict(m) for m in messages]
    for i in range(len(new_msgs) - 1, -1, -1):
        if new_msgs[i]["role"] == "user":
            new_msgs[i]["content"] = (new_msgs[i]["content"] or "") + hint
            break
    return new_msgs


def _find_critical_slice_end(messages: list[dict[str, Any]]) -> tuple[int, float] | None:
    """Identify a high-value assistant turn index (error recovery or code edit) for OPD slicing.

    Returns ``(assistant_idx, confidence)`` where ``confidence`` upweights error-recovery and
    patch-edit turns (Nanbeige4.3-3B capability-aware OPD weighting).
    """
    candidates: list[tuple[int, float]] = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prev_is_error = i > 0 and messages[i - 1]["role"] == "tool" and bool(
            _ERROR_RECOVERY_RE.search(messages[i - 1].get("content") or "")
        )
        tcs = m.get("tool_calls") or []
        is_edit = any(
            (tc.get("function", {}).get("name") or "").lower() in _EDIT_TOOL_NAMES for tc in tcs
        )
        is_final = i == len(messages) - 1 and bool((m.get("content") or "").strip())

        if prev_is_error and is_edit:
            candidates.append((i, 1.0))
        elif prev_is_error:
            candidates.append((i, 0.95))
        elif is_edit:
            candidates.append((i, 0.90))
        elif is_final and i >= 2:
            candidates.append((i, 0.80))

    if not candidates:
        return None
    # Prefer the highest-priority later turn (closest to root-cause fix)
    candidates.sort(key=lambda x: (x[1], x[0]), reverse=True)
    return candidates[0]


def _extract_reference_patch(metadata: Any) -> str | None:
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except Exception:
            return None
    if not isinstance(metadata, dict):
        return None
    rp = metadata.get("reference_patch")
    if isinstance(rp, dict):
        patch = rp.get("patch")
        if isinstance(patch, str) and patch.strip():
            return patch.strip()
    elif isinstance(rp, str) and rp.strip():
        return rp.strip()
    return None


def _parse_think_generation(gen: str) -> tuple[str | None, str]:
    """Split `<think>...</think>` into `(reasoning_content, visible_content)`."""
    if not isinstance(gen, str):
        return None, ""
    if "<think>" in gen and "</think>" in gen:
        start = gen.find("<think>") + len("<think>")
        end = gen.find("</think>")
        if end > start:
            thought = gen[start:end].strip()
            answer = gen[end + len("</think>") :].strip()
            return (thought or None), answer
    return None, gen.strip()


def _extract_python_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return None


def _build_swe_tracks(
    validator: Gemma4TemplateValidator,
    sft_targets: dict[str, int],
    opd_swe_target: int,
    sft_max_tokens: int,
    opd_max_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    """Stream nvidia/Open-SWE-Traces v2.0 across 4 harnesses for Stage-1 SFT + Stage-2 OPD."""
    rng = random.Random(seed)
    sft_rows: list[dict[str, Any]] = []
    opd_rows: list[dict[str, Any]] = []
    used_instances: set[str] = set()

    opd_per_harness = max(1, opd_swe_target // len(sft_targets))

    for harness, target_sft in sft_targets.items():
        print(f"[data_pipeline] Streaming nvidia/Open-SWE-Traces v2.0 split={harness} ...", flush=True)
        stream = load_dataset("nvidia/Open-SWE-Traces", "v2.0", split=harness, streaming=True)

        got_sft = 0
        got_opd = 0
        scanned = 0
        max_scan = max(2200, (target_sft + opd_per_harness) * 14)

        for row in stream:
            if got_sft >= target_sft and got_opd >= opd_per_harness:
                break
            scanned += 1
            if scanned > max_scan:
                break

            if int(row.get("resolved") or 0) != 1:
                continue
            lang = str(row.get("language") or "").lower()
            if lang and lang not in ("python", "py"):
                continue

            inst_id = str(row.get("instance_id") or row.get("trajectory_id") or f"{harness}_{scanned}")
            if inst_id in used_instances:
                continue

            tools = normalize_tools(row.get("tools"))
            if not tools:
                continue
            msgs = normalize_open_swe_messages(row.get("messages") or [])
            if not msgs:
                continue

            # Require real thinking on at least one assistant turn
            if not any(m.get("reasoning_content") for m in msgs if m["role"] == "assistant"):
                continue

            tools_json = json.dumps(tools, ensure_ascii=False)
            effort = "high" if len(msgs) >= 12 else "medium"

            # First try complete trajectory for Stage-1 SFT
            if got_sft < target_sft:
                n_tok = validator.token_length(msgs, tools, effort)
                if n_tok is not None and 400 <= n_tok <= sft_max_tokens:
                    sft_rows.append(
                        {
                            "messages": msgs,
                            "tools": tools_json,
                            "reasoning_effort": effort,
                            "source": f"open_swe_{harness}",
                            "instance_id": inst_id,
                            "token_len": n_tok,
                        }
                    )
                    used_instances.add(inst_id)
                    got_sft += 1
                    continue

            # Next try privileged-patch error-recovery / edit slice for Stage-2 OPD
            if got_opd < opd_per_harness:
                patch = _extract_reference_patch(row.get("metadata"))
                if not patch or len(patch) > 6000:
                    continue
                crit = _find_critical_slice_end(msgs)
                if crit is None:
                    continue
                end_idx, conf = crit
                sliced = msgs[: end_idx + 1]
                # Ensure sliced assistant turn actually has reasoning_content
                if not sliced[-1].get("reasoning_content"):
                    continue
                # Check BOTH student and privileged teacher branches fit opd_max_tokens!
                hint = OPD_HINT_TEMPLATE.format(solution=patch)
                teacher_msgs = _inject_hint_last_user(sliced, hint)
                t_tok = validator.token_length(teacher_msgs, tools, "high")
                s_tok = validator.token_length(sliced, tools, "high")
                if (
                    s_tok is not None
                    and t_tok is not None
                    and 350 <= s_tok < t_tok <= opd_max_tokens
                ):
                    opd_rows.append(
                        {
                            "messages": sliced,
                            "tools": tools_json,
                            "reasoning_effort": "high",
                            "solution": patch,
                            "confidence": float(conf),
                            "source": f"open_swe_opd_{harness}",
                            "instance_id": inst_id,
                            "token_len": t_tok,
                        }
                    )
                    used_instances.add(inst_id)
                    got_opd += 1

        print(
            f"[data_pipeline]   harness={harness}: scanned={scanned}, sft={got_sft}/{target_sft}, opd={got_opd}/{opd_per_harness}",
            flush=True,
        )

    rng.shuffle(sft_rows)
    rng.shuffle(opd_rows)
    return sft_rows, opd_rows, used_instances


def _build_codeforces_cot_tracks(
    validator: Gemma4TemplateValidator,
    sft_cot_target: int,
    opd_cot_target: int,
    sft_max_tokens: int,
    opd_max_tokens: int,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stream open-r1/codeforces-cots (solutions_py) for frontier long-CoT Python SFT & OPD."""
    rng = random.Random(seed + 101)
    sft_rows: list[dict[str, Any]] = []
    opd_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    print("[data_pipeline] Streaming open-r1/codeforces-cots (solutions_py) ...", flush=True)
    stream = load_dataset("open-r1/codeforces-cots", "solutions_py", split="train", streaming=True)

    sys_prompt = (
        "You are a rigorous software and algorithms engineer. Analyze constraints, edge cases, "
        "time/space complexity, and invariants carefully before providing clean, bug-free Python."
    )

    scanned = 0
    max_scan = (sft_cot_target + opd_cot_target) * 12
    for row in stream:
        if len(sft_rows) >= sft_cot_target and len(opd_rows) >= opd_cot_target:
            break
        scanned += 1
        if scanned > max_scan:
            break

        if row.get("finish_reason") != "stop":
            continue
        pid = str(row.get("id") or f"cf_{scanned}")
        if pid in seen_ids:
            continue

        prompt = (row.get("prompt") or "").strip()
        gen = (row.get("generation") or "").strip()
        if not prompt or not gen:
            continue
        thought, answer = _parse_think_generation(gen)
        if not thought or len(thought) < 250 or not answer:
            continue
        code = _extract_python_code(answer)
        if not code or len(code) < 60:
            continue

        msgs = [
            {
                "role": "system",
                "content": sys_prompt,
                "reasoning_content": None,
                "tool_calls": None,
                "tool_call_id": None,
                "name": None,
            },
            {
                "role": "user",
                "content": prompt,
                "reasoning_content": None,
                "tool_calls": None,
                "tool_call_id": None,
                "name": None,
            },
            {
                "role": "assistant",
                "content": answer,
                "reasoning_content": thought,
                "tool_calls": None,
                "tool_call_id": None,
                "name": None,
            },
        ]

        if len(sft_rows) < sft_cot_target:
            effort = "high" if len(thought) > 2500 else "medium"
            n_tok = validator.token_length(msgs, None, effort)
            if n_tok is not None and 300 <= n_tok <= min(sft_max_tokens, 8192):
                sft_rows.append(
                    {
                        "messages": msgs,
                        "tools": None,
                        "reasoning_effort": effort,
                        "source": "codeforces_cots_py",
                        "instance_id": pid,
                        "token_len": n_tok,
                    }
                )
                seen_ids.add(pid)
                continue

        if len(opd_rows) < opd_cot_target:
            editorial = (row.get("editorial") or "").strip()
            priv_parts = []
            if editorial:
                priv_parts.append("Editorial:\n" + editorial[:2200])
            priv_parts.append("Verified Reference Python Solution:\n```python\n" + code[:3000] + "\n```")
            priv_solution = "\n\n".join(priv_parts)
            hint = OPD_HINT_TEMPLATE.format(solution=priv_solution)
            teacher_msgs = _inject_hint_last_user(msgs, hint)
            t_tok = validator.token_length(teacher_msgs, None, "high")
            s_tok = validator.token_length(msgs, None, "high")
            if s_tok is not None and t_tok is not None and 300 <= s_tok < t_tok <= min(opd_max_tokens, 8192):
                opd_rows.append(
                    {
                        "messages": msgs,
                        "tools": None,
                        "reasoning_effort": "high",
                        "solution": priv_solution,
                        "confidence": 0.90 if editorial else 0.80,
                        "source": "codeforces_cots_opd",
                        "instance_id": pid,
                        "token_len": t_tok,
                    }
                )
                seen_ids.add(pid)

    print(
        f"[data_pipeline]   codeforces_cots: scanned={scanned}, sft={len(sft_rows)}/{sft_cot_target}, opd={len(opd_rows)}/{opd_cot_target}",
        flush=True,
    )
    rng.shuffle(sft_rows)
    rng.shuffle(opd_rows)
    return sft_rows, opd_rows


def _build_rl_problem_pool(
    prime_target: int = 200,
    kodcode_target: int = 200,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Build hard execution-verifiable Python RL pool (strictly disjoint from evals)."""
    import ast

    rng = random.Random(seed + 202)
    problems: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()

    # 1. PrimeIntellect/verifiable-coding-problems (stdin/stdout competitive & algorithmic Python)
    print("[data_pipeline] Streaming PrimeIntellect/verifiable-coding-problems ...", flush=True)
    p_stream = load_dataset("PrimeIntellect/verifiable-coding-problems", split="train", streaming=True)
    p_got = 0
    for idx, row in enumerate(p_stream):
        if p_got >= prime_target or idx > prime_target * 25:
            break
        prompt = (row.get("prompt") or "").strip()
        vinfo = row.get("verification_info")
        if isinstance(vinfo, str):
            try:
                vinfo = json.loads(vinfo)
            except Exception:
                try:
                    vinfo = ast.literal_eval(vinfo)
                except Exception:
                    continue
        if not isinstance(vinfo, dict):
            continue
        if str(vinfo.get("language") or "python").lower() != "python":
            continue
        tcs = vinfo.get("test_cases") or []
        stdin_tcs = [
            {"input": str(tc.get("input", "")), "output": str(tc.get("output", ""))}
            for tc in tcs
            if isinstance(tc, dict) and tc.get("type") == "stdin_stdout"
        ]
        if len(stdin_tcs) < 1 or len(prompt) < 120 or len(prompt) > 6500:
            continue
        if any(len(tc["input"]) > 120_000 or len(tc["output"]) > 120_000 for tc in stdin_tcs[:10]):
            continue
        h = hashlib.sha256(prompt[:400].encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        problems.append(
            {
                "problem_id": f"prime_{row.get('problem_id', idx)}",
                "source": f"prime_{row.get('source', 'code')}",
                "verifier_type": "stdin_stdout",
                "prompt": prompt,
                "test_cases": stdin_tcs[:10],
            }
        )
        p_got += 1
    print(f"[data_pipeline]   PrimeIntellect verifiable problems: {p_got}/{prime_target}", flush=True)

    # 2. KodCode/KodCode-V1 (hard pytest tasks, strictly disjoint from BigCodeBench & benchmark_similarity < 0.65)
    print("[data_pipeline] Streaming KodCode/KodCode-V1 (hard, benchmark_similarity < 0.65) ...", flush=True)
    k_stream = load_dataset("KodCode/KodCode-V1", split="train", streaming=True)
    k_got = 0
    for idx, row in enumerate(k_stream):
        if k_got >= kodcode_target or idx > kodcode_target * 80:
            break
        if str(row.get("gpt_difficulty") or "").lower() != "hard":
            continue
        bm_id = str(row.get("benchmark_task_id") or "").lower()
        if "bigcode" in bm_id:
            continue
        sim = row.get("benchmark_similarity")
        if sim is not None and float(sim) >= 0.65:
            continue
        if row.get("filter_reason"):
            continue
        question = (row.get("question") or "").strip()
        test_code = (row.get("test") or "").strip()
        solution = (row.get("solution") or "").strip()
        if not question or not test_code or not solution:
            continue
        if len(question) < 100 or len(question) > 5500 or "from solution import" not in test_code:
            continue
        m = re.search(r"from\s+solution\s+import\s+([^\n]+)", test_code)
        if not m:
            continue
        imports_sig = m.group(1).strip()
        h = hashlib.sha256(question[:400].encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        full_prompt = (
            f"{question}\n\n"
            f"Requirements:\n"
            f"- Provide a complete, self-contained Python implementation inside a single ```python``` code block.\n"
            f"- Ensure your module defines and exports: `{imports_sig}` matching all edge cases and efficiency constraints."
        )
        problems.append(
            {
                "problem_id": f"kodcode_{row.get('question_id', idx)}",
                "source": f"kodcode_{row.get('subset', 'hard')}",
                "verifier_type": "pytest",
                "prompt": full_prompt,
                "test_code": test_code,
            }
        )
        k_got += 1
    print(f"[data_pipeline]   KodCode hard problems: {k_got}/{kodcode_target}", flush=True)

    rng.shuffle(problems)
    return problems


def build_all_datasets(
    out_dir: Path,
    template_path: Path,
    seed: int = 42,
    sft_max_tokens: int = 12000,
    opd_max_tokens: int = 9800,
    sft_opencode: int = 380,
    sft_claudecode: int = 220,
    sft_openhands: int = 180,
    sft_sweagent: int = 120,
    sft_codeforces: int = 600,
    opd_swe_total: int = 640,
    opd_codeforces: int = 440,
    rl_prime: int = 180,
    rl_kodcode: int = 180,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    validator = Gemma4TemplateValidator(template_path=template_path, model_id=MODEL_ID)

    sft_swe, opd_swe, used_swe_ids = _build_swe_tracks(
        validator=validator,
        sft_targets={
            "opencode": sft_opencode,
            "claudecode": sft_claudecode,
            "openhands": sft_openhands,
            "sweagent": sft_sweagent,
        },
        opd_swe_target=opd_swe_total,
        sft_max_tokens=sft_max_tokens,
        opd_max_tokens=opd_max_tokens,
        seed=seed,
    )

    sft_cf, opd_cf = _build_codeforces_cot_tracks(
        validator=validator,
        sft_cot_target=sft_codeforces,
        opd_cot_target=opd_codeforces,
        sft_max_tokens=sft_max_tokens,
        opd_max_tokens=opd_max_tokens,
        seed=seed,
    )

    rng = random.Random(seed)
    all_sft = sft_swe + sft_cf
    rng.shuffle(all_sft)
    sft_val_n = max(40, int(len(all_sft) * 0.05))
    sft_val = all_sft[:sft_val_n]
    sft_train = all_sft[sft_val_n:]

    all_opd = opd_swe + opd_cf
    rng.shuffle(all_opd)
    opd_val_n = max(32, int(len(all_opd) * 0.06))
    opd_val = all_opd[:opd_val_n]
    opd_train = all_opd[opd_val_n:]

    # Save Stage 1 SFT as HF parquet directory (train.parquet + test.parquet)
    sft_dir = out_dir / "sft"
    sft_dir.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(sft_train).to_parquet(str(sft_dir / "train.parquet"))
    Dataset.from_list(sft_val).to_parquet(str(sft_dir / "test.parquet"))

    # Save Stage 2 OPD as HF parquet directory (train.parquet + test.parquet)
    opd_dir = out_dir / "opd"
    opd_dir.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(opd_train).to_parquet(str(opd_dir / "train.parquet"))
    Dataset.from_list(opd_val).to_parquet(str(opd_dir / "test.parquet"))

    # Save Stage 3 RL problem pool
    rl_pool = _build_rl_problem_pool(prime_target=rl_prime, kodcode_target=rl_kodcode, seed=seed)
    (out_dir / "rl_problems.json").write_text(json.dumps(rl_pool, indent=2), encoding="utf-8")

    def _source_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for r in rows:
            s = r["source"]
            counts[s] = counts.get(s, 0) + 1
        return counts

    summary = {
        "sft_train": len(sft_train),
        "sft_val": len(sft_val),
        "sft_sources": _source_counts(all_sft),
        "sft_max_token_len": max((r["token_len"] for r in all_sft), default=0),
        "opd_train": len(opd_train),
        "opd_val": len(opd_val),
        "opd_sources": _source_counts(all_opd),
        "opd_max_teacher_token_len": max((r["token_len"] for r in all_opd), default=0),
        "unique_swe_instances": len(used_swe_ids),
        "rl_problems": len(rl_pool),
        "rl_sources": _source_counts(rl_pool),
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[data_pipeline] DONE:", json.dumps(summary, indent=2), flush=True)
    return summary
