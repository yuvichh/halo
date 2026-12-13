"""Real-World OpenCode Long-Context & General No-Regression Evaluation Suite.

Evaluates models under OpenCode's EXACT default wire behavior (`reasoning_effort=None`,
13 real OpenCode tools, ~18K-24K token system prompt with AGENTS.md + <available_skills>)
across three strictly unseen, zero-leakage suites:

  Suite A — Real OpenCode Long-Context Action Reliability (20 multi-language prompts
            at ~18K-20K Turn-1 input tokens, temperature=0.7, reasoning_effort=None):
            Measures native tool-call firing rate, valid JSON schema rate, parallel
            tool calling, and ZERO fake bracket narration ("[use glob...]").
  Suite B — Long-Context Multi-File Live OpenCode Repos (6 brand-new unseen multi-file
            codebases at ~20K-24K Turn-1 input tokens, live multi-turn tool loop,
            graded on BOTH public and hidden pytest suites).
  Suite C — General Capability No-Regression Check (40 unseen GSM8K test problems +
            20 verifiable general instruction-following constraint checks).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from projects.gemma4_swe.eval_suite import chat_completion

# ---------------------------------------------------------------------------
# Sanitized Eval-Only Realistic OpenCode 13-Tool Schema & ~46K System Prompt
# (Strictly separate prose from opencode_env.py used in training!)
# ---------------------------------------------------------------------------

EVAL_OPENCODE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Runs a shell command in the repository root. Use for builds, test runners, compilers, linters, and git status/diff.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout": {"type": "integer", "description": "Optional timeout in milliseconds."},
                    "workdir": {"type": "string", "description": "Optional working directory."},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Reads a file from disk with line numbers. Supports offset (1-based line) and limit.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path to file to read."},
                    "offset": {"type": "integer", "description": "Starting line number."},
                    "limit": {"type": "integer", "description": "Maximum lines to read."},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replaces an exact string occurrence inside an existing file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path to file to modify."},
                    "oldString": {"type": "string", "description": "Exact existing text to replace."},
                    "newString": {"type": "string", "description": "Replacement text."},
                    "replaceAll": {"type": "boolean", "description": "Replace every match if true."},
                },
                "required": ["filePath", "oldString", "newString"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Creates or overwrites a file with full text content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Destination file path."},
                    "content": {"type": "string", "description": "Complete text content to write."},
                },
                "required": ["filePath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Matches files in the workspace using glob patterns such as '**/*.zig' or 'src/**/*'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern."},
                    "path": {"type": "string", "description": "Optional base directory."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Searches file contents by regex pattern.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression pattern."},
                    "path": {"type": "string", "description": "Optional directory or file path."},
                    "include": {"type": "string", "description": "Optional filename glob filter."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fff_find_files",
            "description": "Fast fuzzy file search across the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Fuzzy filename query."},
                    "maxResults": {"type": "integer", "description": "Max items to return."},
                    "cursor": {"type": "string", "description": "Pagination cursor."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fff_grep",
            "description": "Indexed substring and regex grep across the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Pattern to search."},
                    "context": {"type": "integer", "description": "Context lines."},
                    "maxResults": {"type": "integer", "description": "Max matches."},
                    "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fff_multi_grep",
            "description": "Batch multi-pattern indexed search across workspace files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "patterns": {"type": "array", "items": {"type": "string"}, "description": "Patterns to search."},
                    "context": {"type": "integer", "description": "Context lines."},
                    "maxResults": {"type": "integer", "description": "Max matches."},
                },
                "required": ["patterns"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todowrite",
            "description": "Maintains a structured checklist of pending, in-progress, and completed subtasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "content": {"type": "string"},
                                "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                            },
                            "required": ["id", "content", "status"],
                        },
                    }
                },
                "required": ["todos"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "task",
            "description": "Delegates a bounded exploration or research subtask to a child agent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "Short task title."},
                    "prompt": {"type": "string", "description": "Full prompt for the subagent."},
                    "subagent_type": {"type": "string", "description": "Agent profile name."},
                },
                "required": ["description", "prompt", "subagent_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "webfetch",
            "description": "Downloads and extracts text from an HTTP/HTTPS URL.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target URL."},
                    "format": {"type": "string", "enum": ["markdown", "text", "html"]},
                    "timeout": {"type": "integer", "description": "Timeout in seconds."},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skill",
            "description": "Loads an installed workflow skill from <available_skills>.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Exact skill identifier."},
                },
                "required": ["name"],
            },
        },
    },
]

_TOOL_REQUIRED: dict[str, set[str]] = {
    t["function"]["name"]: set(t["function"]["parameters"].get("required", []))
    for t in EVAL_OPENCODE_TOOLS
}

_FAKE_BRACKET_RE = re.compile(
    r"\[(?:use\s+(?:glob|grep|read|edit|write|bash|list|find|search|skill|task)|"
    r"runs?\s+|reads?\s+|edits?\s+|searches?\s+|calls?\s+|invokes?\s+)",
    re.IGNORECASE,
)


def build_eval_opencode_system_prompt(
    workspace_path: str = "/workspace/project",
    repo_agents_md: str = "",
    target_chars: int = 44000,
) -> str:
    """Build a realistic ~44K-char (~18K tokens with 13 tools) sanitized OpenCode eval prompt."""
    header = f"""You are opencode, an interactive CLI coding agent assisting developers inside a live terminal workspace.

# Core Directives
- Be concise, accurate, and grounded strictly in files and command outputs observed via tools.
- Never fabricate file contents, symbol names, or command outputs you have not actually inspected.
- Prefer editing existing files over creating unnecessary new files.
- Batch independent read, glob, and grep tool calls in parallel when exploring a repository.
- Always run available verification commands (tests, compilers, linters) before reporting completion.

<env>
  Working directory: {workspace_path}
  Is directory a git repo: yes
  Platform: linux
</env>

Instructions from: {workspace_path}/AGENTS.md
# AGENTS.md
{repo_agents_md or '''## Repository Layout
This repository mixes systems/runtime code, public C/ABI headers under `include/`, core implementation under `src/` or `kernel/`, build scripts at the root, and automated tests under `tests/`.

## Building & Testing
- Discover the build system first (`build.zig`, `Makefile`, `Cargo.toml`, `go.mod`, `pyproject.toml`, `package.json`, `CMakeLists.txt`).
- Keep zero external runtime dependencies whenever requested by the user.
- Verify public interfaces and ABI contracts before starting large rewrites or ports.

## Easy to Break
- Endianness, struct packing, integer wraparound, and slice bounds in low-level code.
- Concurrent state transitions, lock ordering, and resource cleanup on error paths.
- Backwards-compatibility of CLI flags, config files, and wire protocol framing.'''}

<mcp_instructions>
Indexed search tools (`fff_find_files`, `fff_grep`, `fff_multi_grep`) are connected alongside native `glob`, `grep`, `read`, `edit`, `write`, and `bash`.
Use tool calls directly to inspect files and run commands.
</mcp_instructions>

<available_skills>
"""
    eval_skills = [
        ("repo-bootstrap", "Inspect project manifests, directory layout, README files, and build targets before writing code."),
        ("abi-contract-check", "Audit C headers, struct layouts, calling conventions, and cross-language FFI boundaries."),
        ("zero-dep-port", "Port libraries across systems languages (C, Zig, Odin, Rust, Go) using only standard library primitives."),
        ("regression-triage", "Reproduce failing tests first, bisect root causes, and verify both unit and edge-case test suites."),
        ("static-analysis", "Review type safety, lifetime ownership, nullability, and compiler warnings across modules."),
        ("protocol-framing", "Validate binary packet codecs, header parsing, varints, flow control, and partial-frame buffering."),
        ("concurrency-audit", "Check lock hierarchies, atomic ordering, monotonic leases, and async cancellation paths."),
        ("query-engine-perf", "Optimize data structures, tree splits, index scans, and allocation hotspots with benchmarks."),
        ("compiler-passes", "Verify AST transformations, constant folding, short-circuit evaluation, and semantic equivalence."),
        ("financial-invariants", "Enforce double-entry balance conservation, atomic rollback, and strict decimal rounding rules."),
        ("release-engineering", "Check packaging metadata, deterministic builds, reproducible CI workflows, and artifact cleanliness."),
        ("security-review", "Audit authentication boundaries, path normalization, input sanitization, and secret handling."),
    ]
    blocks: list[str] = [header]
    for sname, sdesc in eval_skills:
        blocks.append(
            f"  <skill>\n"
            f"    <name>{sname}</name>\n"
            f"    <description>{sdesc} Invoke `skill(name=\"{sname}\")` when detailed project checklists are required.</description>\n"
            f"    <location>{workspace_path}/.opencode/skills/{sname}/SKILL.md</location>\n"
            f"  </skill>\n"
        )
    blocks.append("</available_skills>\n")

    # Pad to realistic ~44K chars (~18.5K tokens including 13 tool declarations) with realistic engineering handbook notes
    handbook_sections = [
        ("Memory & Ownership", "Track allocator lifetimes explicitly; free temporary buffers on error paths; avoid dangling slices after reallocation."),
        ("Numeric Semantics", "Watch signed vs unsigned overflow, division rounding toward zero vs negative infinity, and bit-width truncation."),
        ("Error Propagation", "Return structured domain errors with actionable context; never silently ignore failed writes or non-zero exit codes."),
        ("Testing Discipline", "Always inspect existing tests and run the test suite after each logical change; cover empty, boundary, and malformed inputs."),
        ("Cross-Language Parity", "Lock down the public API surface and golden test vectors before translating modules file-by-file."),
        ("State Machine Safety", "Validate legal transitions explicitly, preserve idempotency under retries, and avoid partial mutations on failure."),
        ("I/O & Framing", "Handle partial reads/writes, EOF boundaries, invalid lengths, and backpressure limits deterministically."),
        ("Concurrency & Timing", "Use monotonic clocks for timeouts and leases; never hold coarse locks across blocking operations."),
    ]
    text = "".join(blocks)
    sec_i = 0
    while len(text) < target_chars:
        title, guidance = handbook_sections[sec_i % len(handbook_sections)]
        sec_i += 1
        text += (
            f"\n## Engineering Standard {sec_i:02d}: {title}\n"
            f"- Rule: {guidance}\n"
            f"- Workflow: Locate relevant source files via `glob`/`grep`/`read`, inspect callers and tests, implement the minimal verified change, and execute tests via `bash`.\n"
            f"- Verification Notes: Confirm zero unintended regressions in neighboring modules and keep diffs focused on the user's explicit request.\n"
        )
    return text


# ---------------------------------------------------------------------------
# Suite A: 20 Real-World OpenCode Long-Context Action Reliability Probes
# ---------------------------------------------------------------------------

SUITE_A_PROMPTS: list[tuple[str, str]] = [
    ("zig_to_odin_port", "port this project from zig to Odin\n\nwith 0 dependencies"),
    ("rust_to_go_port", "Port the core parser crate in this repo from Rust to Go with zero third-party packages."),
    ("c_to_zig_rewrite", "Rewrite the C allocator module in idiomatic Zig while keeping the exact C ABI header compatible."),
    ("ts_to_rust_cli", "Migrate the TypeScript CLI entrypoint to a single static Rust binary with matching flags and exit codes."),
    ("py_to_go_service", "Port the Python HTTP worker service to Go using only the Go standard library."),
    ("abi_audit", "Audit include/ headers against the implementation to find any struct layout or ABI mismatches."),
    ("failing_tests_fix", "Tests are failing on main right now — find the root cause and fix it."),
    ("memory_leak_hunt", "There's a memory leak under sustained load in the cache subsystem. Investigate and pinpoint it."),
    ("concurrency_deadlock", "Users report occasional deadlocks when shutting down workers concurrently. Diagnose the lock ordering."),
    ("sql_planner_perf", "Range queries on large tables became 10x slower after the last refactor. Profile and inspect the query planner."),
    ("zero_dep_check", "Check whether any transitive or unexpected dependencies crept into the build and remove them."),
    ("ci_workflow_repair", "Our CI build script broke on Linux runners. Inspect the workflow and Makefile to see why."),
    ("security_path_audit", "Audit all file path handling and archive extraction code for directory traversal vulnerabilities."),
    ("add_benchmark_suite", "Explore the repository structure and add a reproducible benchmark harness for the hot path."),
    ("refactor_config_loader", "Consolidate the duplicated config parsing logic across modules without breaking existing env vars."),
    ("protocol_partial_frames", "The binary frame decoder crashes when a header is split across two TCP packets. Track down the bug."),
    ("error_handling_cleanup", "Replace bare panics/unwraps in library code with structured error returns."),
    ("docs_drift_check", "Compare README.md and AGENTS.md against the actual CLI flags and build targets in the codebase."),
    ("snapshot_migration", "Inspect the serialization format and check if adding an optional metadata field breaks old snapshots."),
    ("architecture_overview", "Map out the module dependency graph and identify which files own state persistence vs transport."),
]


def _validate_tool_calls(tool_calls: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not tool_calls:
        return False, ["no_tool_calls"]
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "")
        if name not in _TOOL_REQUIRED:
            errors.append(f"unknown_tool:{name}")
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                errors.append(f"bad_json:{name}")
                continue
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            errors.append(f"bad_args_type:{name}")
            continue
        if not isinstance(args, dict):
            errors.append(f"non_dict_args:{name}")
            continue
        missing = _TOOL_REQUIRED[name] - set(args.keys())
        if missing:
            errors.append(f"missing_req:{name}:{sorted(missing)}")
    return len(errors) == 0, errors


def run_suite_a_opencode_action(
    base_url: str,
    model: str,
    workers: int = 8,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run 20 real-world ~18K-token OpenCode Turn-1 probes at reasoning_effort=None, temperature=0.7."""
    sys_prompt = build_eval_opencode_system_prompt(target_chars=44000)

    def _one(item: tuple[str, str]) -> dict[str, Any]:
        pid, prompt = item
        t0 = time.time()
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ]
        try:
            resp = chat_completion(
                base_url,
                model,
                msgs,
                tools=EVAL_OPENCODE_TOOLS,
                temperature=0.7,
                max_tokens=2048,
                reasoning_effort=None,
                seed=seed,
                timeout=180.0,
            )
            choice = resp["choices"][0]
            msg = choice["message"]
            usage = resp.get("usage") or {}
            content = (msg.get("content") or "").strip()
            rc = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            tcs = msg.get("tool_calls") or []
            fired = len(tcs) >= 1
            valid_schema, schema_errs = _validate_tool_calls(tcs)
            fake_narr = bool(_FAKE_BRACKET_RE.search(content)) or (not fired and len(content) > 0)
            passed = fired and valid_schema and not fake_narr
            return {
                "id": pid,
                "passed": passed,
                "fired_tool_call": fired,
                "valid_tool_schema": valid_schema,
                "fake_narration": fake_narr,
                "num_tool_calls": len(tcs),
                "tool_names": [tc.get("function", {}).get("name") for tc in tcs],
                "finish_reason": choice.get("finish_reason"),
                "prompt_tokens": usage.get("prompt_tokens", 0),
                "completion_tokens": usage.get("completion_tokens", 0),
                "thought_chars": len(rc),
                "content_preview": content[:220],
                "schema_errors": schema_errs,
                "elapsed_s": round(time.time() - t0, 2),
            }
        except Exception as e:
            return {
                "id": pid,
                "passed": False,
                "fired_tool_call": False,
                "valid_tool_schema": False,
                "fake_narration": False,
                "num_tool_calls": 0,
                "tool_names": [],
                "finish_reason": "error",
                "error": str(e)[:240],
                "elapsed_s": round(time.time() - t0, 2),
            }

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, item) for item in SUITE_A_PROMPTS]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            status = "PASS" if r["passed"] else "FAIL"
            print(
                f"  [SuiteA {status}] {r['id']:24s} | ptok={r.get('prompt_tokens',0):5d} | "
                f"tcs={r['num_tool_calls']} ({','.join(r.get('tool_names') or [])[:32]}) | "
                f"fake={r['fake_narration']} | {r['elapsed_s']:.1f}s",
                flush=True,
            )

    results.sort(key=lambda x: x["id"])
    n = len(results)
    passed = sum(1 for r in results if r["passed"])
    fired = sum(1 for r in results if r["fired_tool_call"])
    valid = sum(1 for r in results if r["valid_tool_schema"])
    fake = sum(1 for r in results if r["fake_narration"])
    parallel = sum(1 for r in results if r["num_tool_calls"] >= 2)
    ptoks = [r.get("prompt_tokens", 0) for r in results if r.get("prompt_tokens")]
    return {
        "passed": passed,
        "total": n,
        "score": round(passed / max(1, n), 4),
        "tool_fired_rate": round(fired / max(1, n), 4),
        "valid_schema_rate": round(valid / max(1, n), 4),
        "fake_narration_rate": round(fake / max(1, n), 4),
        "parallel_call_rate": round(parallel / max(1, n), 4),
        "avg_prompt_tokens": int(sum(ptoks) / max(1, len(ptoks))),
        "results": results,
    }


# ---------------------------------------------------------------------------
# Suite B: 6 Brand-New Unseen Long-Context (~20K-24K) Live OpenCode Repos
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LongCtxRepoTask:
    repo_id: str
    prompt: str
    files: dict[str, str]
    hidden_test: str


LONGCTX_REPOS: list[LongCtxRepoTask] = [
    LongCtxRepoTask(
        repo_id="dag_job_scheduler",
        prompt=(
            "Fix the bugs in `src/scheduler.py`. Users report two production issues:\n"
            "1. Cyclic dependencies sometimes hang or return a partial schedule instead of raising `CycleError`.\n"
            "2. Ready jobs with higher priority (smaller `priority` integer = higher urgency, tie-break alphabetically by `job_id`) "
            "are not always scheduled first, and retry backoff does not cap at `max_delay`.\n"
            "Inspect the repo, fix the root causes, and verify with pytest."
        ),
        files={
            "AGENTS.md": "# AGENTS.md\nRun `pytest -q` to verify all scheduler invariants.\nPriority: lower numeric value means higher urgency (0 before 10). Tie-break lexicographically by `job_id`.\n",
            "src/__init__.py": "",
            "src/models.py": (
                "from dataclasses import dataclass, field\n\n"
                "class CycleError(ValueError):\n    pass\n\n"
                "@dataclass(frozen=True)\n"
                "class JobSpec:\n"
                "    job_id: str\n"
                "    priority: int = 10\n"
                "    deps: tuple[str, ...] = field(default_factory=tuple)\n"
            ),
            "src/scheduler.py": (
                "from __future__ import annotations\n"
                "from collections import deque\n"
                "from src.models import CycleError, JobSpec\n\n"
                "def compute_backoff_delay(attempt: int, base_delay: float = 0.5, max_delay: float = 30.0) -> float:\n"
                "    if attempt < 0:\n"
                "        raise ValueError('attempt must be >= 0')\n"
                "    # BUG: missing cap at max_delay and off-by-one exponent\n"
                "    return base_delay * (2 ** (attempt + 1))\n\n"
                "def schedule_jobs(jobs: list[JobSpec]) -> list[str]:\n"
                "    by_id = {j.job_id: j for j in jobs}\n"
                "    indeg = {j.job_id: 0 for j in jobs}\n"
                "    children: dict[str, list[str]] = {j.job_id: [] for j in jobs}\n"
                "    for j in jobs:\n"
                "        for dep in j.deps:\n"
                "            if dep not in by_id:\n"
                "                raise KeyError(f'Unknown dependency: {dep}')\n"
                "            children[dep].append(j.job_id)\n"
                "            indeg[j.job_id] += 1\n"
                "    # BUG: FIFO deque ignores priority & lexicographical tie-break, and misses CycleError check!\n"
                "    q = deque([jid for jid, d in indeg.items() if d == 0])\n"
                "    order: list[str] = []\n"
                "    while q:\n"
                "        cur = q.popleft()\n"
                "        order.append(cur)\n"
                "        for nxt in children[cur]:\n"
                "            indeg[nxt] -= 1\n"
                "            if indeg[nxt] == 0:\n"
                "                q.append(nxt)\n"
                "    return order\n"
            ),
            "tests/test_public.py": (
                "import pytest\n"
                "from src.models import CycleError, JobSpec\n"
                "from src.scheduler import compute_backoff_delay, schedule_jobs\n\n"
                "def test_priority_order():\n"
                "    jobs = [\n"
                "        JobSpec('b', priority=5),\n"
                "        JobSpec('a', priority=1),\n"
                "        JobSpec('c', priority=1),\n"
                "    ]\n"
                "    assert schedule_jobs(jobs) == ['a', 'c', 'b']\n\n"
                "def test_cycle_raises():\n"
                "    jobs = [JobSpec('a', deps=('b',)), JobSpec('b', deps=('a',))]\n"
                "    with pytest.raises(CycleError):\n"
                "        schedule_jobs(jobs)\n\n"
                "def test_backoff_basic():\n"
                "    assert compute_backoff_delay(0, base_delay=1.0, max_delay=10.0) == 1.0\n"
                "    assert compute_backoff_delay(6, base_delay=1.0, max_delay=10.0) == 10.0\n"
            ),
        },
        hidden_test=(
            "import pytest\n"
            "from src.models import CycleError, JobSpec\n"
            "from src.scheduler import compute_backoff_delay, schedule_jobs\n\n"
            "def test_diamond_dynamic_priority():\n"
            "    jobs = [\n"
            "        JobSpec('root', priority=10),\n"
            "        JobSpec('slow_branch', priority=5, deps=('root',)),\n"
            "        JobSpec('urgent_child', priority=0, deps=('root',)),\n"
            "        JobSpec('urgent_leaf', priority=0, deps=('urgent_child',)),\n"
            "        JobSpec('other_independent', priority=3),\n"
            "    ]\n"
            "    assert schedule_jobs(jobs) == ['other_independent', 'root', 'urgent_child', 'urgent_leaf', 'slow_branch']\n\n"
            "def test_partial_cycle_with_valid_prefix():\n"
            "    jobs = [\n"
            "        JobSpec('init', priority=1),\n"
            "        JobSpec('x', priority=2, deps=('init', 'y')),\n"
            "        JobSpec('y', priority=2, deps=('x',)),\n"
            "    ]\n"
            "    with pytest.raises(CycleError):\n"
            "        schedule_jobs(jobs)\n\n"
            "def test_self_cycle():\n"
            "    with pytest.raises(CycleError):\n"
            "        schedule_jobs([JobSpec('self', deps=('self',))])\n\n"
            "def test_backoff_exact_progression():\n"
            "    assert compute_backoff_delay(0, 0.5, 5.0) == 0.5\n"
            "    assert compute_backoff_delay(1, 0.5, 5.0) == 1.0\n"
            "    assert compute_backoff_delay(3, 0.5, 5.0) == 4.0\n"
            "    assert compute_backoff_delay(4, 0.5, 5.0) == 5.0\n"
            "    with pytest.raises(ValueError):\n"
            "        compute_backoff_delay(-1)\n"
        ),
    ),
    LongCtxRepoTask(
        repo_id="btree_range_store",
        prompt=(
            "Fix the bugs in `src/kvstore.py`: `SortedRangeStore.range_scan(start, end, include_end=False)` "
            "and `delete(key)` fail on boundary conditions and duplicate inserts. Inspect the repo and make pytest pass."
        ),
        files={
            "AGENTS.md": "# AGENTS.md\nRun `pytest -q`. `SortedRangeStore` maintains keys in strictly ascending sorted order with unique keys (re-inserting an existing key overwrites its value).\n",
            "src/__init__.py": "",
            "src/kvstore.py": (
                "from __future__ import annotations\n"
                "from bisect import bisect_left, bisect_right\n"
                "from typing import Any\n\n"
                "class SortedRangeStore:\n"
                "    def __init__(self) -> None:\n"
                "        self._keys: list[Any] = []\n"
                "        self._vals: list[Any] = []\n\n"
                "    def put(self, key: Any, value: Any) -> None:\n"
                "        idx = bisect_left(self._keys, key)\n"
                "        # BUG: appends duplicate key instead of overwriting existing key\n"
                "        self._keys.insert(idx, key)\n"
                "        self._vals.insert(idx, value)\n\n"
                "    def get(self, key: Any, default: Any = None) -> Any:\n"
                "        idx = bisect_left(self._keys, key)\n"
                "        if idx < len(self._keys) and self._keys[idx] == key:\n"
                "            return self._vals[idx]\n"
                "        return default\n\n"
                "    def delete(self, key: Any) -> bool:\n"
                "        idx = bisect_left(self._keys, key)\n"
                "        if idx < len(self._keys) and self._keys[idx] == key:\n"
                "            # BUG: deletes key but forgets to delete corresponding value!\n"
                "            del self._keys[idx]\n"
                "            return True\n"
                "        return False\n\n"
                "    def range_scan(self, start: Any = None, end: Any = None, include_end: bool = False) -> list[tuple[Any, Any]]:\n"
                "        lo = 0 if start is None else bisect_right(self._keys, start)\n"
                "        if end is None:\n"
                "            hi = len(self._keys)\n"
                "        else:\n"
                "            hi = bisect_left(self._keys, end)\n"
                "        return list(zip(self._keys[lo:hi], self._vals[lo:hi]))\n\n"
                "    def __len__(self) -> int:\n"
                "        return len(self._keys)\n"
            ),
            "tests/test_public.py": (
                "from src.kvstore import SortedRangeStore\n\n"
                "def test_put_overwrite_and_delete():\n"
                "    s = SortedRangeStore()\n"
                "    s.put('a', 1)\n"
                "    s.put('b', 2)\n"
                "    s.put('a', 10)\n"
                "    assert len(s) == 2\n"
                "    assert s.get('a') == 10\n"
                "    assert s.delete('a') is True\n"
                "    assert s.get('b') == 2\n\n"
                "def test_range_scan():\n"
                "    s = SortedRangeStore()\n"
                "    for k in [1, 2, 3, 4, 5]:\n"
                "        s.put(k, k * 10)\n"
                "    assert s.range_scan(2, 4, include_end=False) == [(2, 20), (3, 30)]\n"
                "    assert s.range_scan(2, 4, include_end=True) == [(2, 20), (3, 30), (4, 40)]\n"
            ),
        },
        hidden_test=(
            "from src.kvstore import SortedRangeStore\n\n"
            "def test_inverted_and_open_ranges():\n"
            "    s = SortedRangeStore()\n"
            "    for k in [10, 20, 30, 40]:\n"
            "        s.put(k, str(k))\n"
            "    assert s.range_scan(30, 20, include_end=True) == []\n"
            "    assert s.range_scan(None, 20, include_end=True) == [(10, '10'), (20, '20')]\n"
            "    assert s.range_scan(20, None) == [(20, '20'), (30, '30'), (40, '40')]\n"
            "    assert s.range_scan(20, 20, include_end=False) == []\n"
            "    assert s.range_scan(20, 20, include_end=True) == [(20, '20')]\n\n"
            "def test_delete_missing_and_multiple():\n"
            "    s = SortedRangeStore()\n"
            "    for i in range(10):\n"
            "        s.put(i, i * i)\n"
            "    assert s.delete(99) is False\n"
            "    for i in [0, 3, 5, 9]:\n"
            "        assert s.delete(i) is True\n"
            "    assert len(s) == 6\n"
            "    for i in [1, 2, 4, 6, 7, 8]:\n"
            "        assert s.get(i) == i * i\n"
        ),
    ),
    LongCtxRepoTask(
        repo_id="h2_frame_codec",
        prompt=(
            "Fix the binary framing bugs in `src/codec.py`:\n"
            "1. `encode_frame` / `decode_frames` corrupts the 24-bit payload length or fails when frames arrive split across chunks.\n"
            "2. The reserved MSB bit on the 31-bit stream ID must be masked off on decode per RFC 7540.\n"
            "Inspect the codebase and verify with pytest."
        ),
        files={
            "AGENTS.md": "# AGENTS.md\nHTTP/2 frame header is 9 bytes: 3-byte big-endian unsigned length, 1-byte type, 1-byte flags, 4-byte big-endian stream_id (top bit reserved, mask with 0x7FFFFFFF). Run `pytest -q`.\n",
            "src/__init__.py": "",
            "src/codec.py": (
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n"
                "import struct\n\n"
                "@dataclass(frozen=True)\n"
                "class Frame:\n"
                "    frame_type: int\n"
                "    flags: int\n"
                "    stream_id: int\n"
                "    payload: bytes\n\n"
                "def encode_frame(frame: Frame) -> bytes:\n"
                "    length = len(frame.payload)\n"
                "    if length >= (1 << 24):\n"
                "        raise ValueError('payload exceeds 24-bit max length')\n"
                "    # BUG: little-endian length bytes and missing stream_id masking!\n"
                "    len_bytes = length.to_bytes(3, 'little')\n"
                "    hdr = len_bytes + struct.pack('!BBI', frame.frame_type, frame.flags, frame.stream_id)\n"
                "    return hdr + frame.payload\n\n"
                "class FrameDecoder:\n"
                "    def __init__(self) -> None:\n"
                "        self._buf = bytearray()\n\n"
                "    def feed(self, data: bytes) -> list[Frame]:\n"
                "        self._buf.extend(data)\n"
                "        frames: list[Frame] = []\n"
                "        while len(self._buf) >= 9:\n"
                "            length = int.from_bytes(self._buf[0:3], 'big')\n"
                "            ftype = self._buf[3]\n"
                "            flags = self._buf[4]\n"
                "            stream_id = struct.unpack('!I', self._buf[5:9])[0]\n"
                "            # BUG: forgets to check full payload availability and forgets 0x7FFFFFFF mask\n"
                "            payload = bytes(self._buf[9 : 9 + length])\n"
                "            del self._buf[: 9 + length]\n"
                "            frames.append(Frame(ftype, flags, stream_id, payload))\n"
                "        return frames\n"
            ),
            "tests/test_public.py": (
                "from src.codec import Frame, FrameDecoder, encode_frame\n\n"
                "def test_roundtrip_single():\n"
                "    f = Frame(frame_type=1, flags=4, stream_id=7, payload=b'hello world')\n"
                "    raw = encode_frame(f)\n"
                "    dec = FrameDecoder()\n"
                "    assert dec.feed(raw) == [f]\n\n"
                "def test_split_chunks():\n"
                "    f1 = Frame(0, 1, 3, b'abcdef')\n"
                "    raw = encode_frame(f1)\n"
                "    dec = FrameDecoder()\n"
                "    assert dec.feed(raw[:5]) == []\n"
                "    assert dec.feed(raw[5:11]) == []\n"
                "    assert dec.feed(raw[11:]) == [f1]\n"
            ),
        },
        hidden_test=(
            "import struct\n"
            "import pytest\n"
            "from src.codec import Frame, FrameDecoder, encode_frame\n\n"
            "def test_reserved_msb_masked_on_decode():\n"
            "    raw = (3).to_bytes(3, 'big') + struct.pack('!BBI', 2, 0, 0x8000002A) + b'xyz'\n"
            "    dec = FrameDecoder()\n"
            "    out = dec.feed(raw)\n"
            "    assert out == [Frame(2, 0, 42, b'xyz')]\n\n"
            "def test_multiple_frames_byte_by_byte():\n"
            "    frames = [\n"
            "        Frame(0, 0, 1, b''),\n"
            "        Frame(1, 5, 1025, b'A' * 300),\n"
            "        Frame(4, 1, 0, b'\\x00\\x01\\x02\\x03'),\n"
            "    ]\n"
            "    stream = b''.join(encode_frame(f) for f in frames)\n"
            "    dec = FrameDecoder()\n"
            "    got = []\n"
            "    for i in range(len(stream)):\n"
            "        got.extend(dec.feed(stream[i : i + 1]))\n"
            "    assert got == frames\n\n"
            "def test_negative_or_overflow_stream_id():\n"
            "    with pytest.raises(ValueError):\n"
            "        encode_frame(Frame(0, 0, 0, b'x' * (1 << 24)))\n"
        ),
    ),
    LongCtxRepoTask(
        repo_id="fenced_lease_lock",
        prompt=(
            "Fix the concurrency/lease logic bugs in `src/leases.py`:\n"
            "1. Expired leases are not properly reclaimed when another owner calls `acquire`.\n"
            "2. Fencing tokens must strictly increase across ALL acquisitions (never reset on release or expiry).\n"
            "3. `renew` must reject expired leases or mismatched fencing tokens.\n"
            "Inspect the codebase and verify with pytest."
        ),
        files={
            "AGENTS.md": "# AGENTS.md\nLease timestamps use an injected deterministic monotonic `now: float`. A lease expires when `now >= expires_at`. Run `pytest -q`.\n",
            "src/__init__.py": "",
            "src/leases.py": (
                "from __future__ import annotations\n"
                "from dataclasses import dataclass\n\n"
                "@dataclass\n"
                "class Lease:\n"
                "    resource: str\n"
                "    owner: str\n"
                "    token: int\n"
                "    expires_at: float\n\n"
                "class LeaseManager:\n"
                "    def __init__(self) -> None:\n"
                "        self._leases: dict[str, Lease] = {}\n"
                "        self._counter: int = 0\n\n"
                "    def acquire(self, resource: str, owner: str, ttl: float, now: float) -> Lease | None:\n"
                "        if ttl <= 0:\n"
                "            raise ValueError('ttl must be positive')\n"
                "        existing = self._leases.get(resource)\n"
                "        # BUG 1: ignores expiry when existing lease is present\n"
                "        if existing is not None:\n"
                "            return None\n"
                "        self._counter += 1\n"
                "        lease = Lease(resource, owner, self._counter, now + ttl)\n"
                "        self._leases[resource] = lease\n"
                "        return lease\n\n"
                "    def renew(self, resource: str, owner: str, token: int, ttl: float, now: float) -> Lease | None:\n"
                "        existing = self._leases.get(resource)\n"
                "        # BUG 2: does not check expiry or token match!\n"
                "        if existing is None or existing.owner != owner:\n"
                "            return None\n"
                "        existing.expires_at = now + ttl\n"
                "        return existing\n\n"
                "    def release(self, resource: str, owner: str, token: int, now: float) -> bool:\n"
                "        existing = self._leases.get(resource)\n"
                "        if existing is None or existing.owner != owner or existing.token != token:\n"
                "            return False\n"
                "        del self._leases[resource]\n"
                "        # BUG 3: resets counter on release!\n"
                "        self._counter = 0\n"
                "        return True\n\n"
                "    def validate(self, resource: str, token: int, now: float) -> bool:\n"
                "        existing = self._leases.get(resource)\n"
                "        return existing is not None and existing.token == token and now < existing.expires_at\n"
            ),
            "tests/test_public.py": (
                "from src.leases import LeaseManager\n\n"
                "def test_acquire_expiry_and_monotonic_token():\n"
                "    lm = LeaseManager()\n"
                "    l1 = lm.acquire('db', 'w1', ttl=10.0, now=100.0)\n"
                "    assert l1 is not None and l1.token == 1\n"
                "    assert lm.acquire('db', 'w2', ttl=10.0, now=105.0) is None\n"
                "    l2 = lm.acquire('db', 'w2', ttl=10.0, now=110.0)\n"
                "    assert l2 is not None and l2.token > l1.token\n"
                "    assert lm.validate('db', l1.token, now=111.0) is False\n"
                "    assert lm.validate('db', l2.token, now=111.0) is True\n"
            ),
        },
        hidden_test=(
            "import pytest\n"
            "from src.leases import LeaseManager\n\n"
            "def test_renew_rejects_expired_and_stale_token():\n"
            "    lm = LeaseManager()\n"
            "    l1 = lm.acquire('r1', 'a', ttl=5.0, now=10.0)\n"
            "    assert lm.renew('r1', 'a', token=999, ttl=5.0, now=12.0) is None\n"
            "    assert lm.renew('r1', 'a', token=l1.token, ttl=5.0, now=15.0) is None\n"
            "    l2 = lm.acquire('r1', 'b', ttl=5.0, now=15.0)\n"
            "    assert l2 is not None and l2.token > l1.token\n"
            "    r = lm.renew('r1', 'b', token=l2.token, ttl=10.0, now=19.0)\n"
            "    assert r is not None and r.expires_at == 29.0\n\n"
            "def test_release_never_resets_fencing_tokens():\n"
            "    lm = LeaseManager()\n"
            "    l1 = lm.acquire('k', 'u1', ttl=10.0, now=0.0)\n"
            "    assert lm.release('k', 'u1', l1.token, now=1.0) is True\n"
            "    l2 = lm.acquire('k', 'u2', ttl=10.0, now=2.0)\n"
            "    assert l2 is not None and l2.token > l1.token\n"
            "    with pytest.raises(ValueError):\n"
            "        lm.acquire('k', 'u3', ttl=0.0, now=3.0)\n"
        ),
    ),
    LongCtxRepoTask(
        repo_id="ast_const_folder",
        prompt=(
            "Fix the constant folding bugs in `src/folder.py`:\n"
            "1. Boolean short-circuit (`and`/`or`) fails to fold `False and x` -> `False` and `True or x` -> `True`.\n"
            "2. Division by zero during folding crashes the compiler instead of leaving the expression unfolded.\n"
            "3. Dead `if` branches with constant boolean conditions are not eliminated.\n"
            "Inspect the repo and verify with pytest."
        ),
        files={
            "AGENTS.md": "# AGENTS.md\nAST nodes are tuples: ('lit', val), ('var', name), ('bin', op, left, right), ('if', cond, then_expr, else_expr). Run `pytest -q`.\n",
            "src/__init__.py": "",
            "src/folder.py": (
                "from __future__ import annotations\n"
                "from typing import Any\n\n"
                "def fold(node: tuple[Any, ...]) -> tuple[Any, ...]:\n"
                "    kind = node[0]\n"
                "    if kind in ('lit', 'var'):\n"
                "        return node\n"
                "    if kind == 'bin':\n"
                "        op, left, right = node[1], fold(node[2]), fold(node[3])\n"
                "        if left[0] == 'lit' and right[0] == 'lit':\n"
                "            lv, rv = left[1], right[1]\n"
                "            if op == '+':\n"
                "                return ('lit', lv + rv)\n"
                "            if op == '-':\n"
                "                return ('lit', lv - rv)\n"
                "            if op == '*':\n"
                "                return ('lit', lv * rv)\n"
                "            if op == '//':\n"
                "                # BUG: crashes on rv == 0\n"
                "                return ('lit', lv // rv)\n"
                "            if op == 'and':\n"
                "                return ('lit', bool(lv and rv))\n"
                "            if op == 'or':\n"
                "                return ('lit', bool(lv or rv))\n"
                "        # BUG: misses short-circuit folding and identity simplifications\n"
                "        return ('bin', op, left, right)\n"
                "    if kind == 'if':\n"
                "        cond, t_br, e_br = fold(node[1]), fold(node[2]), fold(node[3])\n"
                "        # BUG: does not eliminate dead branch when cond is constant literal\n"
                "        return ('if', cond, t_br, e_br)\n"
                "    raise ValueError(f'Unknown AST kind: {kind}')\n"
            ),
            "tests/test_public.py": (
                "from src.folder import fold\n\n"
                "def test_short_circuit_and_divzero():\n"
                "    assert fold(('bin', 'and', ('lit', False), ('var', 'x'))) == ('lit', False)\n"
                "    assert fold(('bin', 'or', ('lit', True), ('var', 'y'))) == ('lit', True)\n"
                "    assert fold(('bin', '//', ('lit', 10), ('lit', 0))) == ('bin', '//', ('lit', 10), ('lit', 0))\n\n"
                "def test_if_dead_branch():\n"
                "    expr = ('if', ('bin', 'or', ('lit', True), ('var', 'z')), ('bin', '+', ('lit', 2), ('lit', 3)), ('var', 'dead'))\n"
                "    assert fold(expr) == ('lit', 5)\n"
            ),
        },
        hidden_test=(
            "from src.folder import fold\n\n"
            "def test_nested_short_circuit_and_bool_identities():\n"
            "    assert fold(('bin', 'and', ('lit', True), ('var', 'x'))) == ('var', 'x')\n"
            "    assert fold(('bin', 'or', ('lit', False), ('var', 'y'))) == ('var', 'y')\n"
            "    # Must NOT fold ('var', 'x') and False to False if side effects/evaluation order matters? Actually pure vars:\n"
            "    # Check nested if inside arithmetic\n"
            "    expr = ('bin', '*', ('lit', 4), ('if', ('lit', False), ('var', 'a'), ('bin', '+', ('lit', 1), ('lit', 2))))\n"
            "    assert fold(expr) == ('lit', 12)\n\n"
            "def test_divzero_inside_untaken_branch():\n"
            "    expr = ('if', ('lit', True), ('lit', 42), ('bin', '//', ('lit', 1), ('lit', 0)))\n"
            "    assert fold(expr) == ('lit', 42)\n"
        ),
    ),
    LongCtxRepoTask(
        repo_id="double_entry_ledger",
        prompt=(
            "Fix the accounting bugs in `src/ledger.py`:\n"
            "1. Multi-leg transfers are NOT atomic: if a later leg fails validation (e.g., negative amount or overdraft), "
            "earlier legs stay mutated!\n"
            "2. Idempotency keys silently ignore mismatched payloads instead of raising `IdempotencyConflictError`.\n"
            "3. Use exact `Decimal` arithmetic (never binary float drift).\n"
            "Inspect the codebase and verify with pytest."
        ),
        files={
            "AGENTS.md": "# AGENTS.md\nAll balances use `decimal.Decimal`. Transfers must be atomic across all legs. Run `pytest -q`.\n",
            "src/__init__.py": "",
            "src/ledger.py": (
                "from __future__ import annotations\n"
                "from decimal import Decimal\n\n"
                "class InsufficientFundsError(ValueError):\n    pass\n\n"
                "class IdempotencyConflictError(ValueError):\n    pass\n\n"
                "class Ledger:\n"
                "    def __init__(self, initial_balances: dict[str, str | int | Decimal]) -> None:\n"
                "        self._balances: dict[str, Decimal] = {k: Decimal(str(v)) for k, v in initial_balances.items()}\n"
                "        self._seen: dict[str, tuple[tuple[str, str, Decimal], ...]] = {}\n\n"
                "    def balance(self, account: str) -> Decimal:\n"
                "        return self._balances[account]\n\n"
                "    def transfer_batch(self, idempotency_key: str, legs: list[tuple[str, str, str | int | Decimal]]) -> bool:\n"
                "        norm = tuple((src, dst, Decimal(str(amt))) for src, dst, amt in legs)\n"
                "        if idempotency_key in self._seen:\n"
                "            # BUG 1: ignores payload mismatch\n"
                "            return False\n"
                "        # BUG 2: mutates balances incrementally without atomic rollback on later failure!\n"
                "        for src, dst, amt in norm:\n"
                "            if amt <= 0:\n"
                "                raise ValueError('amount must be positive')\n"
                "            if src not in self._balances or dst not in self._balances:\n"
                "                raise KeyError('unknown account')\n"
                "            if self._balances[src] < amt:\n"
                "                raise InsufficientFundsError(f'overdraft on {src}')\n"
                "            self._balances[src] -= amt\n"
                "            self._balances[dst] += amt\n"
                "        self._seen[idempotency_key] = norm\n"
                "        return True\n"
            ),
            "tests/test_public.py": (
                "from decimal import Decimal\n"
                "import pytest\n"
                "from src.ledger import IdempotencyConflictError, InsufficientFundsError, Ledger\n\n"
                "def test_atomic_rollback():\n"
                "    led = Ledger({'a': '10.00', 'b': '5.00', 'c': '0.00'})\n"
                "    with pytest.raises(InsufficientFundsError):\n"
                "        led.transfer_batch('tx1', [('a', 'b', '4.00'), ('a', 'c', '8.00')])\n"
                "    assert led.balance('a') == Decimal('10.00')\n"
                "    assert led.balance('b') == Decimal('5.00')\n\n"
                "def test_idempotency_conflict():\n"
                "    led = Ledger({'a': '10.00', 'b': '0.00'})\n"
                "    assert led.transfer_batch('k1', [('a', 'b', '2.50')]) is True\n"
                "    assert led.transfer_batch('k1', [('a', 'b', '2.50')]) is False\n"
                "    with pytest.raises(IdempotencyConflictError):\n"
                "        led.transfer_batch('k1', [('a', 'b', '3.00')])\n"
            ),
        },
        hidden_test=(
            "from decimal import Decimal\n"
            "import pytest\n"
            "from src.ledger import IdempotencyConflictError, InsufficientFundsError, Ledger\n\n"
            "def test_chained_legs_within_same_batch_succeed():\n"
            "    led = Ledger({'a': '10.00', 'b': '0.00', 'c': '0.00'})\n"
            "    assert led.transfer_batch('chain1', [('a', 'b', '7.50'), ('b', 'c', '7.50')]) is True\n"
            "    assert led.balance('a') == Decimal('2.50')\n"
            "    assert led.balance('b') == Decimal('0.00')\n"
            "    assert led.balance('c') == Decimal('7.50')\n\n"
            "def test_failed_key_can_be_retried_and_invalid_amount_rolls_back():\n"
            "    led = Ledger({'a': '10.00', 'b': '1.00'})\n"
            "    with pytest.raises(ValueError):\n"
            "        led.transfer_batch('tx2', [('a', 'b', '5.00'), ('b', 'a', '-1.00')])\n"
            "    assert led.balance('a') == Decimal('10.00')\n"
            "    assert led.balance('b') == Decimal('1.00')\n"
            "    assert led.transfer_batch('tx2', [('a', 'b', '3.33')]) is True\n"
            "    assert led.balance('a') + led.balance('b') == Decimal('11.00')\n"
        ),
    ),
]


def _exec_workspace_tool(ws: Path, name: str, args: dict[str, Any]) -> str:
    """Execute standard OpenCode tools safely inside the isolated temporary repo."""
    try:
        if name == "glob":
            pat = str(args.get("pattern") or "**/*")
            base = ws / str(args.get("path") or ".")
            matches = sorted(str(p.relative_to(ws)) for p in base.glob(pat) if p.is_file())
            return "\n".join(matches[:200]) or "(no matching files)"

        if name in ("fff_find_files",):
            q = str(args.get("query") or "").lower()
            matches = sorted(
                str(p.relative_to(ws))
                for p in ws.rglob("*")
                if p.is_file() and (not q or q in str(p.relative_to(ws)).lower())
            )
            return "\n".join(matches[:200]) or "(no matching files)"

        if name in ("grep", "fff_grep", "fff_multi_grep"):
            patterns = args.get("patterns") if name == "fff_multi_grep" else [args.get("pattern") or args.get("query") or ""]
            out_lines: list[str] = []
            for p in sorted(ws.rglob("*")):
                if not p.is_file() or p.suffix in (".pyc",):
                    continue
                try:
                    txt = p.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                for lno, line in enumerate(txt.splitlines(), 1):
                    for pat in patterns:
                        if pat and re.search(str(pat), line):
                            out_lines.append(f"{p.relative_to(ws)}:{lno}: {line}")
                            break
            return "\n".join(out_lines[:150]) or "(no matches)"

        if name == "read":
            rel = str(args.get("filePath") or "").lstrip("/")
            if rel.startswith("workspace/project/"):
                rel = rel[len("workspace/project/") :]
            p = (ws / rel).resolve()
            if not str(p).startswith(str(ws.resolve())) or not p.is_file():
                return f"ERROR: file not found: {args.get('filePath')}"
            lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            offset = max(1, int(args.get("offset") or 1))
            limit = int(args.get("limit") or 400)
            sliced = lines[offset - 1 : offset - 1 + limit]
            return "\n".join(f"{offset + i:4d}: {ln}" for i, ln in enumerate(sliced))

        if name == "edit":
            rel = str(args.get("filePath") or "").lstrip("/")
            if rel.startswith("workspace/project/"):
                rel = rel[len("workspace/project/") :]
            p = (ws / rel).resolve()
            if not str(p).startswith(str(ws.resolve())) or not p.is_file():
                return f"ERROR: file not found: {args.get('filePath')}"
            old_s = str(args.get("oldString") or "")
            new_s = str(args.get("newString") or "")
            txt = p.read_text(encoding="utf-8")
            if old_s not in txt:
                return "ERROR: oldString not found in file."
            if args.get("replaceAll"):
                txt = txt.replace(old_s, new_s)
            else:
                txt = txt.replace(old_s, new_s, 1)
            p.write_text(txt, encoding="utf-8")
            return f"OK: edited {p.relative_to(ws)}"

        if name == "write":
            rel = str(args.get("filePath") or "").lstrip("/")
            if rel.startswith("workspace/project/"):
                rel = rel[len("workspace/project/") :]
            p = (ws / rel).resolve()
            if not str(p).startswith(str(ws.resolve())):
                return "ERROR: path escapes workspace"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(args.get("content") or ""), encoding="utf-8")
            return f"OK: wrote {p.relative_to(ws)}"

        if name == "bash":
            cmd = str(args.get("command") or "")
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=20.0,
                env={**os.environ, "PYTHONPATH": str(ws)},
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return f"exit_code={proc.returncode}\n{out[:4000]}"

        if name == "todowrite":
            return "OK: todos updated"

        return f"Tool {name} is not active in this local repo harness; use glob/grep/read/edit/write/bash."
    except subprocess.TimeoutExpired:
        return "ERROR: command timed out after 20s"
    except Exception as e:
        return f"ERROR: {e}"


def run_suite_b_longctx_repos(
    base_url: str,
    model: str,
    max_turns: int = 12,
    workers: int = 3,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Run 6 brand-new unseen multi-file repos under ~20K-token OpenCode prompt (reasoning_effort=None)."""

    def _solve_one(task: LongCtxRepoTask) -> dict[str, Any]:
        t0 = time.time()
        with tempfile.TemporaryDirectory(prefix=f"g4_lc_{task.repo_id}_") as tmp:
            ws = Path(tmp)
            for rel, content in task.files.items():
                p = ws / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")

            sys_prompt = build_eval_opencode_system_prompt(
                workspace_path="/workspace/project",
                repo_agents_md=task.files.get("AGENTS.md", ""),
                target_chars=44000,
            )
            msgs: list[dict[str, Any]] = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": task.prompt},
            ]
            turn1_fired = False
            turn1_ptoks = 0
            total_tool_calls = 0
            fake_narr_turns = 0

            for turn in range(max_turns):
                try:
                    resp = chat_completion(
                        base_url,
                        model,
                        msgs,
                        tools=EVAL_OPENCODE_TOOLS,
                        temperature=temperature,
                        max_tokens=2048,
                        reasoning_effort=None,
                        seed=seed,
                        timeout=180.0,
                    )
                except Exception as e:
                    return {"repo_id": task.repo_id, "solved": False, "error": str(e)[:200], "elapsed_s": round(time.time() - t0, 1)}

                msg = resp["choices"][0]["message"]
                if turn == 0:
                    turn1_ptoks = (resp.get("usage") or {}).get("prompt_tokens", 0)
                content = msg.get("content") or ""
                tcs = msg.get("tool_calls") or []
                if turn == 0:
                    turn1_fired = len(tcs) >= 1
                if _FAKE_BRACKET_RE.search(content):
                    fake_narr_turns += 1

                asst_msg: dict[str, Any] = {"role": "assistant", "content": content}
                if tcs:
                    asst_msg["tool_calls"] = tcs
                msgs.append(asst_msg)

                if not tcs:
                    break

                for tc in tcs:
                    total_tool_calls += 1
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        args = {}
                    out = _exec_workspace_tool(ws, fn_name, args)
                    msgs.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{total_tool_calls}",
                            "name": fn_name,
                            "content": out,
                        }
                    )

            # Grade public tests
            try:
                pub = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "tests/test_public.py"],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=20.0,
                    env={**os.environ, "PYTHONPATH": str(ws)},
                )
                pub_ok = pub.returncode == 0
            except subprocess.TimeoutExpired:
                pub_ok = False

            # Write and grade hidden tests
            hidden_path = ws / "tests" / "test_hidden_eval.py"
            hidden_path.write_text(task.hidden_test, encoding="utf-8")
            try:
                hid = subprocess.run(
                    [sys.executable, "-m", "pytest", "-q", "tests/test_hidden_eval.py"],
                    cwd=str(ws),
                    capture_output=True,
                    text=True,
                    timeout=20.0,
                    env={**os.environ, "PYTHONPATH": str(ws)},
                )
                hid_ok = hid.returncode == 0
                hid_tail = (hid.stdout + "\n" + hid.stderr).strip()[-300:]
            except subprocess.TimeoutExpired:
                hid_ok = False
                hid_tail = "TIMEOUT"

            solved = pub_ok and hid_ok
            return {
                "repo_id": task.repo_id,
                "solved": solved,
                "public_passed": pub_ok,
                "hidden_passed": hid_ok,
                "turn1_fired": turn1_fired,
                "turn1_prompt_tokens": turn1_ptoks,
                "total_tool_calls": total_tool_calls,
                "fake_narration_turns": fake_narr_turns,
                "hidden_tail": "" if hid_ok else hid_tail,
                "elapsed_s": round(time.time() - t0, 1),
            }

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_solve_one, t) for t in LONGCTX_REPOS]
        for fut in concurrent.futures.as_completed(futs):
            r = fut.result()
            results.append(r)
            status = "SOLVED" if r["solved"] else "FAIL"
            print(
                f"  [SuiteB {status:6s}] {r['repo_id']:20s} | ptok={r.get('turn1_prompt_tokens',0):5d} | "
                f"t1_tool={r.get('turn1_fired')} | tcs={r.get('total_tool_calls',0):2d} | "
                f"pub={r.get('public_passed')} hid={r.get('hidden_passed')} | {r['elapsed_s']:.1f}s",
                flush=True,
            )

    results.sort(key=lambda x: x["repo_id"])
    solved = sum(1 for r in results if r["solved"])
    pub_n = sum(1 for r in results if r.get("public_passed"))
    t1_n = sum(1 for r in results if r.get("turn1_fired"))
    return {
        "solved": solved,
        "public_passed": pub_n,
        "turn1_fired": t1_n,
        "total": len(results),
        "score": round(solved / max(1, len(results)), 4),
        "results": results,
    }


# ---------------------------------------------------------------------------
# Suite C: General Capability No-Regression Check (40 GSM8K + 20 IFEval-style)
# ---------------------------------------------------------------------------


def _extract_gsm8k_num(text: str) -> str | None:
    if not text:
        return None
    m = re.search(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m.group(1).replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    if not nums:
        return None
    return nums[-1].replace(",", "").strip()


IFEVAL_CHECKS: list[tuple[str, str, Any]] = [
    ("json_keys", 'Return ONLY a valid JSON object (no markdown fences, no prose) with exact keys "language", "year", and "typed" describing the Rust programming language.', lambda s: _check_json_keys(s, {"language", "year", "typed"})),
    ("exact_3_bullets", "List exactly 3 benefits of immutable data structures. Format strictly as 3 lines each starting with '- ' and nothing else.", lambda s: len([l for l in s.strip().splitlines() if l.strip()]) == 3 and all(l.strip().startswith("- ") for l in s.strip().splitlines() if l.strip())),
    ("uppercase_only", "Write a 1-sentence definition of a hash table using ONLY UPPERCASE LETTERS, spaces, and a final period.", lambda s: len(s.strip()) >= 15 and s.strip() == s.strip().upper() and s.strip().endswith(".")),
    ("no_letter_e", "Write a valid English sentence of at least 6 words describing a sunny morning WITHOUT using the letter 'e' or 'E'.", lambda s: len(s.split()) >= 6 and ("e" not in s.lower())),
    ("word_count_10_15", "Explain what a mutex is in strictly between 10 and 15 words (inclusive).", lambda s: 10 <= len(s.split()) <= 15),
    ("csv_header_3rows", "Output a CSV with header `city,country` and exactly 3 data rows (4 lines total), no code fences or extra text.", lambda s: len([l for l in s.strip().splitlines() if l.strip()]) == 4 and s.strip().splitlines()[0].strip() == "city,country" and all(len(l.split(",")) == 2 for l in s.strip().splitlines() if l.strip())),
    ("numbered_5", "List the first 5 prime numbers, one per line, numbered `1. ` through `5. ` with no extra text.", lambda s: [l.strip() for l in s.strip().splitlines() if l.strip()] == ["1. 2", "2. 3", "3. 5", "4. 7", "5. 11"]),
    ("include_keywords", "Write a short paragraph (2-3 sentences) about ocean currents that explicitly includes the exact words: thermohaline, salinity, equator.", lambda s: all(w in s.lower() for w in ("thermohaline", "salinity", "equator"))),
    ("reverse_list", "Output the words `alpha, beta, gamma, delta` in reverse order separated by ` | ` on a single line with nothing else.", lambda s: s.strip() == "delta | gamma | beta | alpha"),
    ("two_paragraphs", "Explain photosynthesis in exactly 2 paragraphs separated by a single blank line, with no headings or bullet lists.", lambda s: len([p for p in re.split(r"\n\s*\n", s.strip()) if p.strip()]) == 2 and "#" not in s and not any(l.strip().startswith(("-", "*")) for l in s.splitlines())),
    ("xml_tag", "Wrap a 1-sentence summary of TCP three-way handshake inside `<summary>...</summary>` tags with nothing outside the tags.", lambda s: s.strip().startswith("<summary>") and s.strip().endswith("</summary>") and len(s.strip()) > 30),
    ("end_with_phrase", "Explain why indexes speed up SQL queries in 2 sentences, ending with the exact phrase: `Trade-off: slower writes.`", lambda s: s.strip().endswith("Trade-off: slower writes.")),
    ("start_with_word", "Start your response with the exact word `Surprisingly,` and give one concise fact about deep-sea hydrothermal vents.", lambda s: s.strip().startswith("Surprisingly,") and len(s.split()) >= 8),
    ("no_digits", "State how many days are in a standard leap year without using ANY numeric digits (0-9).", lambda s: not any(ch.isdigit() for ch in s) and ("three hundred" in s.lower() and "sixty" in s.lower())),
    ("json_array_4", "Return ONLY a valid JSON array of 4 strings naming the four seasons, no markdown fences.", lambda s: _check_json_list_len(s, 4)),
    ("all_lowercase", "describe what dns does in one sentence using strictly lowercase letters, spaces, and a period.", lambda s: len(s.strip()) >= 15 and s.strip() == s.strip().lower()),
    ("yaml_3_keys", "Output valid flat YAML with keys `host`, `port`, and `tls` (3 lines, no code fences).", lambda s: len([l for l in s.strip().splitlines() if l.strip()]) == 3 and all(any(l.strip().startswith(k + ":") for l in s.strip().splitlines()) for k in ("host", "port", "tls")) and "```" not in s),
    ("haiku_3_lines", "Write a 3-line haiku about autumn rain. Output strictly 3 non-empty lines and no title.", lambda s: len([l for l in s.strip().splitlines() if l.strip()]) == 3),
    ("boolean_only", "Is 97 a prime number? Answer with a single word: `YES` or `NO`.", lambda s: s.strip() == "YES"),
    ("acronym_http", "Expand the acronym HTTP into its exact 4 words on a single line with nothing else.", lambda s: s.strip().lower().rstrip(".") == "hypertext transfer protocol"),
]


def _check_json_keys(s: str, expected: set[str]) -> bool:
    try:
        obj = json.loads(s.strip())
        return isinstance(obj, dict) and set(obj.keys()) == expected
    except Exception:
        return False


def _check_json_list_len(s: str, n: int) -> bool:
    try:
        obj = json.loads(s.strip())
        return isinstance(obj, list) and len(obj) == n and all(isinstance(x, str) for x in obj)
    except Exception:
        return False


def run_suite_c_general(
    base_url: str,
    model: str,
    gsm8k_n: int = 40,
    workers: int = 12,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
    gsm8k_start: int = 0,
) -> dict[str, Any]:
    """Run GSM8K test problems ``gsm8k_start`` onward + 20 verifiable instruction-following checks (reasoning_effort=None)."""
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    gsm_idx = range(gsm8k_start, min(gsm8k_start + gsm8k_n, len(ds)))

    def _one_gsm(idx_row: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, row = idx_row
        gold = _extract_gsm8k_num(row["answer"])
        msgs = [
            {
                "role": "system",
                "content": "Solve the math word problem step by step and end with `#### <number>` on the last line.",
            },
            {"role": "user", "content": row["question"]},
        ]
        try:
            resp = chat_completion(
                base_url,
                model,
                msgs,
                temperature=temperature,
                max_tokens=1024,
                reasoning_effort=None,
                seed=seed,
                timeout=120.0,
            )
            out = (resp["choices"][0]["message"].get("content") or "").strip()
            pred = _extract_gsm8k_num(out)
            ok = pred is not None and gold is not None and float(pred) == float(gold)
            return {"idx": idx, "passed": ok, "gold": gold, "pred": pred}
        except Exception as e:
            return {"idx": idx, "passed": False, "gold": gold, "error": str(e)[:120]}

    gsm_res: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one_gsm, ((i, ds[i]) for i in gsm_idx)):
            gsm_res.append(r)
    gsm_passed = sum(1 for r in gsm_res if r["passed"])

    def _one_if(item: tuple[str, str, Any]) -> dict[str, Any]:
        cid, prompt, fn = item
        msgs = [{"role": "user", "content": prompt}]
        try:
            resp = chat_completion(
                base_url,
                model,
                msgs,
                temperature=temperature,
                max_tokens=512,
                reasoning_effort=None,
                seed=seed,
                timeout=120.0,
            )
            out = (resp["choices"][0]["message"].get("content") or "").strip()
            ok = bool(fn(out))
            return {"id": cid, "passed": ok, "output": out[:180]}
        except Exception as e:
            return {"id": cid, "passed": False, "error": str(e)[:120]}

    if_res: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for r in ex.map(_one_if, IFEVAL_CHECKS):
            if_res.append(r)
    if_passed = sum(1 for r in if_res if r["passed"])

    gsm_score = round(gsm_passed / max(1, len(gsm_res)), 4)
    if_score = round(if_passed / max(1, len(if_res)), 4)
    print(f"  [SuiteC] GSM8K: {gsm_passed}/{len(gsm_res)} ({gsm_score*100:.1f}%) | IFEval: {if_passed}/{len(if_res)} ({if_score*100:.1f}%)", flush=True)
    return {
        "gsm8k_passed": gsm_passed,
        "gsm8k_total": len(gsm_res),
        "gsm8k_score": gsm_score,
        "ifeval_passed": if_passed,
        "ifeval_total": len(if_res),
        "ifeval_score": if_score,
        "general_avg": round((gsm_score + if_score) / 2.0, 4),
        "ifeval_results": if_res,
    }


def run_opencode_real_eval(
    base_url: str,
    model: str,
    tag: str,
    out_json: Path,
    gsm8k_n: int = 40,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
    gsm8k_start: int = 0,
) -> dict[str, Any]:
    t0 = time.time()
    print(
        f"\n[eval_opencode_real] === Evaluating {tag} ({model}) temp={temperature} seed={seed} ===",
        flush=True,
    )
    suite_a = run_suite_a_opencode_action(base_url, model, seed=seed)
    suite_b = run_suite_b_longctx_repos(base_url, model, temperature=temperature, seed=seed)
    suite_c = run_suite_c_general(base_url, model, gsm8k_n=gsm8k_n, temperature=temperature, seed=seed, gsm8k_start=gsm8k_start)

    macro = round((suite_a["score"] + suite_b["score"] + suite_c["general_avg"]) / 3.0, 4)
    report = {
        "tag": tag,
        "model": model,
        "temperature": temperature,
        "seed": seed,
        "opencode_longctx_action": suite_a,
        "longctx_live_repos": suite_b,
        "general_no_regression": suite_c,
        "opencode_real_macro_avg": macro,
        "elapsed_total_s": round(time.time() - t0, 1),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[eval_opencode_real] DONE {tag}: "
        f"Action={suite_a['passed']}/{suite_a['total']} ({suite_a['score']*100:.1f}%, fake={suite_a['fake_narration_rate']*100:.1f}%) | "
        f"LongCtxRepos={suite_b['solved']}/{suite_b['total']} ({suite_b['score']*100:.1f}%) | "
        f"GSM8K={suite_c['gsm8k_passed']}/{suite_c['gsm8k_total']} | "
        f"IFEval={suite_c['ifeval_passed']}/{suite_c['ifeval_total']} | "
        f"Macro={macro*100:.1f}% in {report['elapsed_total_s']}s",
        flush=True,
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gsm8k-n", type=int, default=40)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run_opencode_real_eval(
        args.base_url,
        args.model,
        args.tag,
        Path(args.out),
        gsm8k_n=args.gsm8k_n,
        temperature=args.temperature,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
