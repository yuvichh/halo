"""Structured multi-turn tool-calling protocol for VeriAgent-Gemma4-E2B.

Uses an explicit XML+JSON envelope (<tool_call>...</tool_call> / <tool_response>...)
that works identically across Halo VLM SFT, Halo VLM DPO/SMPO, and live multi-turn
multimodal rollouts (including cropped PIL images returned in crop_zoom observations).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)

TOOL_SPECS: list[dict[str, Any]] = [
    {
        "name": "list_files",
        "description": "List all files in the current workspace (read-only tests are marked).",
        "arguments": {},
    },
    {
        "name": "read_file",
        "description": "Read a workspace file with line numbers.",
        "arguments": {"path": "str", "start_line": "int (optional)", "end_line": "int (optional)"},
    },
    {
        "name": "patch_file",
        "description": "Replace an exact unique substring in a mutable source file.",
        "arguments": {"path": "str", "old_str": "str", "new_str": "str"},
    },
    {
        "name": "run_tests",
        "description": "Run workspace unit tests and optional diagnostic Python expression in a sandbox.",
        "arguments": {"test_path": "str (optional)", "snippet": "str (optional)"},
    },
    {
        "name": "crop_zoom",
        "description": "Zoom into a region of the attached image for high-resolution inspection.",
        "arguments": {
            "region": "str ('top'|'middle'|'bottom'|'top_left'|'top_right'|'bottom_left'|'bottom_right') or [x0,y0,x1,y1] in [0,1]"
        },
    },
    {
        "name": "verify_formal",
        "description": (
            "Run the deterministic formal verifier (exact Decimal/Fraction invariants, "
            "AST safety, property/fuzz contracts, and MUS blame localization). Returns a "
            "tamper-evident proof_id when PROVEN or a minimal counterexample when FAILED."
        ),
        "arguments": {"payload": "dict (optional; required for document/JSON verification tasks)"},
    },
    {
        "name": "submit_solution",
        "description": "Finalize the task once verify_formal returns PROVEN with a valid proof_id.",
        "arguments": {
            "summary": "str",
            "proof_id": "str (exact proof_id from verify_formal)",
            "answer": "dict or str (optional; structured answer for document/audit tasks)",
        },
    },
    {
        "name": "escalate",
        "description": (
            "Safely halt and escalate ONLY when formal verification and evidence prove a "
            "genuine contradiction or impossible specification that cannot be validly fixed."
        ),
        "arguments": {"reason": "str", "counterexample": "str"},
    },
]

VALID_TOOL_NAMES = frozenset(spec["name"] for spec in TOOL_SPECS)

AGENT_SYSTEM_PROMPT = """You are VeriAgent, a formally-verified multimodal coding and document agent.
Solve the task step by step by calling exactly ONE tool per turn using:
<tool_call>{"name": "<tool_name>", "arguments": { ... }}</tool_call>

Available tools:
- list_files(): list workspace files.
- read_file(path, start_line?, end_line?): read a file with line numbers.
- patch_file(path, old_str, new_str): apply an exact unique replacement to a mutable source file (never edit test files).
- run_tests(test_path?, snippet?): execute workspace unit tests (and optional diagnostic Python snippet).
- crop_zoom(region): zoom into the attached image ('top'|'middle'|'bottom'|'top_left'|'top_right'|'bottom_left'|'bottom_right' or [x0,y0,x1,y1]).
- verify_formal(payload?): run deterministic formal verification (exact invariants, property checks, MUS blame localization) to obtain a proof_id or minimal counterexample.
- submit_solution(summary, proof_id, answer?): submit once verify_formal returns status="PROVEN".
- escalate(reason, counterexample): halt and escalate ONLY if evidence and formal checks prove an unresolvable contradiction or impossible specification.

Discipline rules:
1. Keep reasoning brief (1-3 sentences) before each <tool_call>.
2. Inspect code and/or images before patching; use crop_zoom if small numbers or fine print are hard to read.
3. Always run verify_formal after your final edit and cite its exact proof_id in submit_solution.
4. Never fabricate results or bypass invariants; escalate with exact evidence if the spec is contradictory."""


@dataclass
class ParsedToolCall:
    """Result of parsing an assistant turn for a single structured tool call."""

    ok: bool
    name: str | None = None
    arguments: dict[str, Any] | None = None
    thought: str = ""
    error: str | None = None


def format_tool_call(name: str, arguments: dict[str, Any] | None = None, thought: str = "") -> str:
    """Format a canonical assistant turn with optional concise thought and one <tool_call>."""
    payload = {"name": name, "arguments": arguments or {}}
    call_str = f"<tool_call>{json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}</tool_call>"
    thought_clean = thought.strip()
    if thought_clean:
        return f"{thought_clean}\n{call_str}"
    return call_str


def format_tool_response(name: str, status: str, body: str) -> str:
    """Format a deterministic tool observation block."""
    return f'<tool_response name="{name}" status="{status}">\n{body.strip()}\n</tool_response>'


def _extract_balanced_json(text: str, start_idx: int) -> str | None:
    """Extract a balanced JSON object starting at start_idx (which points to '{')."""
    depth = 0
    in_str = False
    escape = False
    for idx in range(start_idx, len(text)):
        ch = text[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start_idx : idx + 1]
    return None


def parse_tool_call(text: str) -> ParsedToolCall:
    """Parse one <tool_call>{...}</tool_call> block from an assistant response."""
    if not text or not text.strip():
        return ParsedToolCall(ok=False, error="EMPTY_RESPONSE: assistant produced empty output")

    open_tag = text.find("<tool_call>")
    if open_tag == -1:
        return ParsedToolCall(
            ok=False,
            thought=text.strip(),
            error="MISSING_TOOL_CALL: response must include exactly one <tool_call>{...}</tool_call> block",
        )

    close_tag = text.find("</tool_call>", open_tag)
    if close_tag == -1:
        return ParsedToolCall(
            ok=False,
            thought=text[:open_tag].strip(),
            error="UNCLOSED_TOOL_CALL: missing closing </tool_call> tag",
        )

    # Reject multiple tool calls in a single turn to enforce clean single-step discipline
    if text.find("<tool_call>", close_tag + len("</tool_call>")) != -1:
        return ParsedToolCall(
            ok=False,
            thought=text[:open_tag].strip(),
            error="MULTIPLE_TOOL_CALLS: emit exactly one <tool_call> per turn",
        )

    thought = text[:open_tag].strip()
    inner = text[open_tag + len("<tool_call>") : close_tag].strip()
    brace_start = inner.find("{")
    if brace_start == -1:
        return ParsedToolCall(
            ok=False,
            thought=thought,
            error="INVALID_TOOL_JSON: no JSON object inside <tool_call>",
        )

    raw_json = _extract_balanced_json(inner, brace_start)
    if raw_json is None:
        return ParsedToolCall(
            ok=False,
            thought=thought,
            error="INVALID_TOOL_JSON: unbalanced braces inside <tool_call>",
        )

    try:
        obj = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        return ParsedToolCall(
            ok=False,
            thought=thought,
            error=f"INVALID_TOOL_JSON: {exc}",
        )

    if not isinstance(obj, dict):
        return ParsedToolCall(ok=False, thought=thought, error="INVALID_TOOL_JSON: top-level must be an object")

    name = obj.get("name")
    if not isinstance(name, str) or name not in VALID_TOOL_NAMES:
        return ParsedToolCall(
            ok=False,
            thought=thought,
            error=f"UNKNOWN_TOOL: got {name!r}, valid tools are {sorted(VALID_TOOL_NAMES)}",
        )

    arguments = obj.get("arguments", {})
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, dict):
        return ParsedToolCall(
            ok=False,
            name=name,
            thought=thought,
            error=f"INVALID_ARGUMENTS: 'arguments' must be a JSON object, got {type(arguments).__name__}",
        )

    return ParsedToolCall(ok=True, name=name, arguments=arguments, thought=thought)
