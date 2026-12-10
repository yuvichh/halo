"""Realistic, sanitized OpenCode long-context environment templates for v3 training.

Generates varied, authentic 10K-42K character OpenCode system prompts
(core CLI instructions + <env> + repo AGENTS.md + <mcp_instructions> +
<available_skills>) and standard OpenCode tool schemas so Gemma-4-26B-A4B
learns to emit immediate, well-formed native <|tool_call> blocks even under
16K-24K token OpenCode prompts and default reasoning_effort=None.

Zero personal paths, zero benchmark prompts, 100% generic software engineering context.
"""

from __future__ import annotations

import random
from typing import Any

OPENCODE_CORE_PROMPT = """You are opencode, an interactive CLI tool that helps users with software engineering tasks. Use the instructions below and the tools available to you to assist the user.

IMPORTANT: You must NEVER generate or guess URLs for the user unless you are confident that the URLs are for helping the user with programming. You may use URLs provided by the user in their messages or local files.

# Tone and style
- Only use emojis if the user explicitly requests it. Avoid using emojis in all communication unless asked.
- Your output will be displayed on a command line interface. Your responses should be short and concise. You can use Github-flavored markdown for formatting.
- Output text to communicate with the user; all text you output outside of tool use is displayed to the user. Only use tools to complete tasks. Never use tools like Bash or code comments as means to communicate with the user during the session.
- NEVER create files unless they are absolutely necessary for achieving your goal. ALWAYS prefer editing an existing file to creating a new one.
- Do not write fake tool invocations or narrated tool actions in plain text (for example "[use glob ...]" or "[runs ls ...]"). Whenever you need to inspect files, search code, run commands, or edit files, invoke the actual declared tool directly.

# Proactiveness
You are allowed to be proactive, but only when the user asks you to do something. You should strive to strike a balance between:
1. Doing the right thing when asked, including taking actions and follow-up actions.
2. Not surprising the user with actions you take without asking.

# Following conventions
When making changes to files, first understand the file's code conventions. Mimic code style, use existing libraries and utilities, and follow existing patterns.
- NEVER assume that a given library is available, even if it is well known. Whenever you write code that uses a library or framework, first check that this codebase already uses the given library (inspect package.json, Cargo.toml, go.mod, build.zig, pyproject.toml, Makefile, etc.).
- When you create a new component, first look at existing components to see how they are written; consider naming conventions, typing, imports, and structure.
- Always follow security best practices. Never introduce code that exposes or logs secrets and keys.

# Code style
- IMPORTANT: DO NOT ADD ANY COMMENTS unless asked or the surrounding codebase strongly requires docstrings on public APIs.

# Doing tasks
The user will primarily request you to perform software engineering tasks. This includes solving bugs, adding new functionality, refactoring code, porting modules between languages, explaining code, and more. For these tasks the following steps are recommended:
- Use the search and read tools to understand the codebase and the user's query. You are encouraged to use these tools extensively both in parallel and sequentially.
- Implement the solution using all tools available to you.
- Verify the solution if possible with tests. NEVER assume specific test frameworks or test scripts; check README, AGENTS.md, CI workflows, or build files to determine the exact test command.
- VERY IMPORTANT: When you have completed a task, run the lint, typecheck, and test commands if available in the repository to ensure your code is correct.
- NEVER commit changes unless the user explicitly asks you to.

# Tool usage policy
- When doing file search, prefer specialized search tools (glob, grep, read) over shell commands where appropriate.
- You have the capability to call multiple tools in a single response. When multiple independent read or search calls are needed, batch them in parallel in the same turn to maximize performance.
- Use specialized tools for file operations: Read to read files, Edit to modify existing files, Write to create new files, Bash to run build/test/git commands.
- Always inspect the repository structure and relevant files BEFORE making architectural claims or editing code.
"""

OPENCODE_STANDARD_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command in the workspace directory with optional timeout. Use for builds, tests, git inspection, and compiler checks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The shell command to execute."},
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
            "description": "Read a file from the local filesystem with line numbers. Supports offset and limit for large files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path to the file to read."},
                    "offset": {"type": "integer", "description": "Optional 1-based starting line number."},
                    "limit": {"type": "integer", "description": "Optional maximum number of lines to read."},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Perform an exact string replacement inside an existing file. Always read the file first so oldString matches verbatim.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path to the file to modify."},
                    "oldString": {"type": "string", "description": "Exact substring to replace."},
                    "newString": {"type": "string", "description": "Replacement text."},
                    "replaceAll": {"type": "boolean", "description": "Replace all occurrences if true."},
                },
                "required": ["filePath", "oldString", "newString"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write full content to a new or existing file on the local filesystem.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path to the file to write."},
                    "content": {"type": "string", "description": "Complete file contents."},
                },
                "required": ["filePath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "glob",
            "description": "Fast file pattern matching tool supporting glob patterns like '**/*.py' or 'src/**/*.rs'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Glob pattern to match files against."},
                    "path": {"type": "string", "description": "Optional directory to search in."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Fast regex content search across files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."},
                    "path": {"type": "string", "description": "Optional directory or file path."},
                    "include": {"type": "string", "description": "Optional file glob filter (e.g. '*.ts')."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todowrite",
            "description": "Create or update a structured task list for tracking progress on complex multi-step engineering tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "description": "Ordered list of todo items.",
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
            "description": "Launch a specialized subagent to explore codebases or run independent research tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "description": {"type": "string", "description": "Short 3-5 word summary of the subtask."},
                    "prompt": {"type": "string", "description": "Detailed instructions for the subagent."},
                    "subagent_type": {"type": "string", "description": "Subagent profile (explore, general)."},
                },
                "required": ["description", "prompt", "subagent_type"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "webfetch",
            "description": "Fetch a URL and return its content in markdown or plain text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Fully qualified HTTP/HTTPS URL."},
                    "format": {"type": "string", "enum": ["markdown", "text", "html"]},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "skill",
            "description": "Load a specialized workflow skill by name from the <available_skills> catalog.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Skill name from <available_skills>."},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fff_find_files",
            "description": "Fast fuzzy file finder indexed by git status and recency.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Fuzzy path or filename query."},
                    "maxResults": {"type": "integer", "description": "Maximum results to return."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fff_grep",
            "description": "Indexed text and regex search across the repository with context lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search pattern or literal string."},
                    "context": {"type": "integer", "description": "Lines of context around matches."},
                    "maxResults": {"type": "integer", "description": "Maximum matches to return."},
                },
                "required": ["query"],
            },
        },
    },
]

_AGENTS_MD_ARCHETYPES: list[str] = [
    """# AGENTS.md

## Repository Architecture
This repository contains a modular backend service with strict separation between transport adapters (`src/api/`), domain logic (`src/core/`), storage backends (`src/store/`), and CLI tooling (`cmd/`).

## Building and Testing
- Run unit tests fast before running integration suites.
- Keep public function signatures backwards-compatible unless the task explicitly asks for a breaking refactor.
- Never commit generated artifacts, coverage profiles, or temporary scratch files.

## Easy to Break
- Serialization schemas are versioned; adding required fields without defaults breaks existing snapshots.
- Concurrency primitives must not hold mutexes across I/O or external callbacks.
- All timeout and retry loops must respect cancellation contexts and enforce bounded backoff.

## Conventions
- Prefer small, focused edits over broad formatting rewrites.
- Every bug fix should be verified by reproducing the failure first, applying the minimal root-cause fix, and re-running the full relevant test suite.
- Document non-obvious invariants briefly only when surrounding code follows that style.
""",
    """# AGENTS.md

## Build & Verification Workflow
- Inspect `Makefile`, `pyproject.toml`, `Cargo.toml`, `go.mod`, or `package.json` to discover exact build, lint, and test targets.
- When modifying parser, protocol, or state-machine code, check boundary conditions: empty inputs, partial frames, integer overflow, Unicode normalization, and out-of-order events.

## Module Boundaries
- `internal/` packages must not import `cmd/` entrypoints.
- Core libraries must remain zero-dependency or strictly limited to dependencies declared in the manifest.
- Error types should carry actionable context without leaking secrets or stack traces into user responses.

## Review Checklist
1. Did you inspect all callers of modified symbols via grep/search?
2. Did you run the existing test suite plus targeted edge-case tests?
3. Are all temporary files cleaned up and git diff scoped cleanly to the task?
""",
    """# AGENTS.md

## Systems & Low-Level Engineering Guidelines
- Pay careful attention to memory ownership, lifetime bounds, integer widths, signedness, alignment, and endianness.
- When porting or rewriting modules across languages, start by reading the public header/interface contract and existing tests before writing any new code.
- Keep ABI structs packed or explicitly aligned according to the specification; never rely on compiler-dependent padding.
- Prefer deterministic error handling over panics/aborts in library code; propagate structured error codes or tagged unions cleanly.
- Verify zero external dependencies when requested by checking imports and build manifests.
""",
    """# AGENTS.md

## Distributed Systems & Data Engineering Conventions
- State transitions must be idempotent under duplicate delivery and safe under partial failure.
- Clock comparisons must use monotonic timers for durations/leases and UTC timestamps only for audit logs.
- Configuration parsing must validate ranges, reject unknown critical flags, and provide clear diagnostic errors.
- Avoid quadratic algorithms on unbounded user collections; document complexity assumptions when choosing data structures.
""",
]

_MCP_BLOCKS: list[str] = [
    """<mcp_instructions>
Search tools (fff_find_files, fff_grep) are available alongside standard glob/grep/read tools.
Prefer indexed file/content search for large repositories when locating definitions, references, or configuration files.
Always read exact line ranges before invoking edit so oldString matches verbatim.
</mcp_instructions>""",
    """<mcp_instructions>
Workspace indexer is active. You may issue parallel read/grep/glob calls in a single turn to gather context quickly.
Avoid shelling out to `find` or `cat` when native `glob` and `read` tools are available; reserve `bash` for builds, tests, compilers, and git commands.
</mcp_instructions>""",
]

_SKILL_CATALOG: list[tuple[str, str]] = [
    (
        "systematic-debugging",
        "Structured root-cause investigation workflow for test failures, regressions, race conditions, and crashes. Reproduce deterministically, isolate the failing invariant, inspect callers and state transitions, write a regression test, and verify the fix before concluding.",
    ),
    (
        "verification-before-completion",
        "Run fresh build, typecheck, linter, and unit/integration test commands after the final edit and inspect full command output before reporting completion.",
    ),
    (
        "codebase-architecture-audit",
        "Map module dependencies, entrypoints, ABI/API contracts, data models, and build configuration before planning large refactors or cross-language ports.",
    ),
    (
        "api-compatibility-review",
        "Audit public interfaces, wire formats, JSON/protobuf schemas, CLI flags, and semantic versioning constraints to prevent unintended breaking changes.",
    ),
    (
        "performance-profiling",
        "Identify hot paths, algorithmic complexity bottlenecks, excessive allocations, lock contention, and redundant I/O using benchmarks and deterministic profiling tools.",
    ),
    (
        "concurrency-safety",
        "Analyze mutex ordering, lock-free atomics, channel lifecycles, async cancellation safety, and thread-safety invariants across multi-threaded and event-loop code.",
    ),
    (
        "security-hardening",
        "Review untrusted input boundaries for injection, path traversal, SSRF, integer overflow, timing attacks, insecure deserialization, and credential leakage.",
    ),
    (
        "cross-language-porting",
        "Port libraries and runtimes cleanly between systems and application languages (C, Zig, Odin, Rust, Go, Python, TypeScript) by locking down the interface contract, memory model, test oracle, and zero-dependency constraints first.",
    ),
    (
        "database-migrations",
        "Design backwards-compatible schema migrations, index rollouts, transactional backfills, and rollback procedures without table locks or data loss.",
    ),
    (
        "parser-and-compiler-testing",
        "Validate lexers, parsers, AST transforms, bytecode emitters, and interpreters using golden tests, differential testing, malformed inputs, and edge-case fuzz cases.",
    ),
    (
        "git-history-forensics",
        "Use git log, git blame, git diff, and git bisect to trace when a regression was introduced and understand original author intent before changing subtle behavior.",
    ),
    (
        "ci-and-build-systems",
        "Diagnose and repair build manifests, dependency locks, CMake/Makefile/Bazel/Cargo/Zig/Python packaging pipelines, and reproducible test environments.",
    ),
    (
        "distributed-consensus-testing",
        "Test partition tolerance, leader election, log compaction, lease expiration, and idempotent retries under deterministic simulated faults.",
    ),
    (
        "observability-and-logging",
        "Add structured logging, metrics, error wrapping, and correlation IDs without noisy output or sensitive payload exposure.",
    ),
    (
        "memory-layout-and-abi",
        "Inspect struct padding, calling conventions, FFI boundaries, arena allocators, and buffer lifetimes when interfacing across C ABI boundaries.",
    ),
    (
        "test-suite-hygiene",
        "Eliminate flaky sleeps, shared global mutable state, port collisions, and non-deterministic ordering in unit and integration tests.",
    ),
    (
        "refactoring-safely",
        "Execute behavior-preserving structural refactors in small verified steps, updating all callers, tests, and type annotations cleanly.",
    ),
    (
        "documentation-sync",
        "Keep README usage examples, CLI flag tables, architecture diagrams, and configuration references synchronized with implementation changes.",
    ),
    (
        "networking-and-protocols",
        "Verify framing, flow control, backpressure, TLS configuration, timeouts, and partial-read handling in TCP/HTTP/gRPC/WebSocket implementations.",
    ),
    (
        "packaging-and-releases",
        "Validate wheel/binary packaging, entrypoints, minimal runtime dependencies, license headers, and clean workspace builds.",
    ),
]


def _render_skills_xml(skills: list[tuple[str, str]], rng: random.Random, pad_to_chars: int = 0) -> str:
    lines = ["<available_skills>"]
    for name, desc in skills:
        # Optionally expand realistic usage guidance to mimic large real-world skill catalogs
        extra = ""
        if pad_to_chars > 0:
            extra = (
                f" Trigger whenever working on {name.replace('-', ' ')} tasks in this workspace. "
                f"Load via the skill tool (`skill(name=\"{name}\")`) if specialized checklists, templates, "
                f"or project-specific conventions are needed before editing files or running verification commands."
            )
        lines.append("  <skill>")
        lines.append(f"    <name>{name}</name>")
        lines.append(f"    <description>{desc}{extra}</description>")
        lines.append(f"    <location>/workspace/.opencode/skills/{name}/SKILL.md</location>")
        lines.append("  </skill>")
    lines.append("</available_skills>")
    text = "\n".join(lines)

    # If caller requested a heavier realistic prompt (matching 20K-38K char real OpenCode catalogs),
    # append realistic per-project runbook / skill reference sections without repeating garbage.
    idx = 0
    runbook_topics = [
        ("build-targets", "Check build manifests before running tests. Prefer targeted module tests during iteration, then run the full test suite before finishing."),
        ("error-handling", "Propagate structured errors with file/line/operation context. Never swallow errors silently or mask failing assertions in test helpers."),
        ("dependency-policy", "Respect zero-dependency or pinned-manifest policies strictly. Inspect lockfiles and vendored modules before adding imports."),
        ("file-editing", "Always read files before editing. Make minimal surgical edits with exact context rather than rewriting unrelated sections."),
        ("search-strategy", "Start unfamiliar tasks by listing top-level files (glob) and reading README/AGENTS/interface headers in parallel."),
        ("porting-workflow", "When porting between languages, map the complete file tree and public contracts first, then port core data structures and tests incrementally."),
        ("regression-checks", "After fixing a bug, verify edge cases including empty input, boundary sizes, duplicate keys, concurrency, and invalid syntax."),
        ("cli-ergonomics", "Keep CLI flags, exit codes, and stdout/stderr separation consistent with existing subcommands and user documentation."),
    ]
    while len(text) < pad_to_chars and idx < 40:
        topic, body = runbook_topics[idx % len(runbook_topics)]
        sec_num = idx + 1
        text += (
            f"\n\n### Workspace Guideline {sec_num}: {topic}\n"
            f"- Scope: `/workspace/project` (module group {sec_num})\n"
            f"- Policy: {body}\n"
            f"- Verification: Inspect relevant source files and tests directly via tools before proposing or writing code changes.\n"
        )
        idx += 1
    return text


def build_realistic_opencode_system_prompt(
    original_system: str,
    rng: random.Random,
    target_chars: int = 24000,
) -> str:
    """Wrap an Open-SWE trajectory's original system prompt in realistic OpenCode long-context framing.

    Preserves the trajectory's original system instructions so every task-specific detail
    remains intact while exposing Gemma-4's global attention layers to realistic 14K-40K char
    OpenCode prompts (<env>, AGENTS.md, <mcp_instructions>, <available_skills>).
    """
    workspace_dir = rng.choice(["/workspace/project", "/workspace/repo", "/srv/work/repo", "/opt/dev/app"])
    platform = rng.choice(["linux", "darwin"])
    agents_md = rng.choice(_AGENTS_MD_ARCHETYPES)
    mcp_block = rng.choice(_MCP_BLOCKS)

    n_skills = rng.randint(10, len(_SKILL_CATALOG))
    chosen_skills = rng.sample(_SKILL_CATALOG, k=n_skills)

    env_block = (
        f"Here is some useful information about the environment you are running in:\n"
        f"<env>\n"
        f"  Working directory: {workspace_dir}\n"
        f"  Is directory a git repo: yes\n"
        f"  Platform: {platform}\n"
        f"</env>"
    )

    base = (
        f"{OPENCODE_CORE_PROMPT.strip()}\n\n"
        f"{env_block}\n\n"
        f"Instructions from: {workspace_dir}/AGENTS.md\n"
        f"{agents_md.strip()}\n\n"
        f"{mcp_block.strip()}\n\n"
    )
    orig_clean = (original_system or "").strip()
    if orig_clean:
        # Keep original harness instructions intact so tool semantics stay 100% consistent
        orig_section = f"\n\n# Session Harness Instructions\n{orig_clean}"
    else:
        orig_section = ""

    remaining = max(0, target_chars - len(base) - len(orig_section))
    skills_block = _render_skills_xml(chosen_skills, rng, pad_to_chars=remaining)
    return f"{base}{skills_block}{orig_section}"


def merge_with_opencode_tools(
    existing_tools: list[dict[str, Any]],
    rng: random.Random,
    min_total_tools: int = 11,
) -> list[dict[str, Any]]:
    """Keep all trajectory tools first and append non-colliding standard OpenCode tools.

    This ensures every tool actually invoked in the trajectory remains declared verbatim
    while matching OpenCode's realistic 11-14 tool schema footprint (~16K-24K chars).
    """
    merged = list(existing_tools)
    seen = {t.get("function", {}).get("name", "").lower() for t in merged}
    extras = list(OPENCODE_STANDARD_TOOLS)
    rng.shuffle(extras)
    for t in extras:
        if len(merged) >= min_total_tools:
            break
        name = t["function"]["name"].lower()
        if name not in seen:
            merged.append(t)
            seen.add(name)
    return merged
