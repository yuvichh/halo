"""Comprehensive, 100% honest, zero-leakage evaluation suite for Gemma4-26B-A4B-SWE.

Talks to a live OpenAI-compatible vLLM endpoint (running with
``--enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4``)
and scores three strictly untouched, execution-verified benchmarks:

1. ``hard_ood_probes`` (12 genuinely hard single-turn production bug-fix &
   impossibility-detection probes — concurrency, security, algorithms, parsers,
   state machines, and impossible-spec refusal).
2. ``bigcodebench`` (Untouched public ``bigcode/bigcodebench`` v0.1.4 Instruct,
   first N tasks whose imported libraries are available in the Python runtime,
   graded via isolated ``unittest`` execution).
3. ``live_tool_repos`` (12 unseen multi-file buggy Python repositories solved
   via LIVE multi-turn OpenCode-style native Gemma-4 tool calls: ``bash``,
   ``read``, ``edit``, ``grep``, graded on BOTH visible and hidden pytest suites).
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
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import load_dataset

from projects.gemma4_swe.eval_repos import EVAL_REPOS, RepoBugTask


# ---------------------------------------------------------------------------
# OpenAI-compatible vLLM HTTP client (zero extra dependencies)
# ---------------------------------------------------------------------------


def chat_completion(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    reasoning_effort: str | None = "high",
    seed: int | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    if seed is not None:
        payload["seed"] = int(seed)

    url = base_url.rstrip("/") + "/chat/completions"
    data = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(3):
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="replace")[:500]
            except Exception:
                pass
            last_err = RuntimeError(f"HTTP {e.code} {e.reason}: {body}")
            if e.code == 400:
                break
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"vLLM request failed: {last_err}")


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        # Prefer the longest code block that defines a function/class
        code_blocks = [b.strip() for b in blocks if ("def " in b or "class " in b)]
        if code_blocks:
            return max(code_blocks, key=len)
        return blocks[-1].strip()
    return text.strip()


def run_python_test(solution_code: str, test_code: str, timeout_s: float = 12.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="g4_eval_") as tmp:
        sol_path = Path(tmp) / "solution.py"
        tst_path = Path(tmp) / "test_run.py"
        sol_path.write_text(solution_code + "\n", encoding="utf-8")
        tst_path.write_text(test_code + "\n", encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(tst_path)],
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            ok = proc.returncode == 0
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return ok, out[:800]
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT after {timeout_s}s"
        except Exception as e:
            return False, f"EXEC_ERROR: {e}"


# ---------------------------------------------------------------------------
# Suite 1: 12 Hard OOD Production Bug-Fix & Impossibility Probes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OODProbe:
    probe_id: str
    category: str
    prompt: str
    test_code: str | None = None
    is_impossible: bool = False
    required_keywords: tuple[str, ...] = ()


OOD_PROBES: list[OODProbe] = [
    OODProbe(
        probe_id="interval_subtract_merge",
        category="Algorithms",
        prompt=(
            "Fix all subtle bugs in `subtract_intervals(base, remove)`.\n"
            "Contract:\n"
            "- Inputs `base` and `remove` are lists of `(start, end)` ints representing half-open intervals `[start, end)`.\n"
            "- Inputs may be unsorted, overlapping, adjacent, or degenerate (`start >= end`, must be ignored).\n"
            "- Return the minimal sorted list of disjoint, non-adjacent half-open intervals `(union(base)) \\ (union(remove))`.\n\n"
            "Buggy code:\n```python\n"
            "def subtract_intervals(base: list[tuple[int, int]], remove: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    result = sorted(base)\n"
            "    for r_start, r_end in remove:\n"
            "        next_res = []\n"
            "        for b_start, b_end in result:\n"
            "            if r_end < b_start or r_start > b_end:\n"
            "                next_res.append((b_start, b_end))\n"
            "            else:\n"
            "                if r_start > b_start:\n"
            "                    next_res.append((b_start, r_start - 1))\n"
            "                if r_end < b_end:\n"
            "                    next_res.append((r_end + 1, b_end))\n"
            "        result = next_res\n"
            "    return result\n```\n"
            "Return the complete fixed function inside a single ```python``` block."
        ),
        test_code=(
            "from solution import subtract_intervals\n"
            "assert subtract_intervals([(0, 10)], [(3, 7)]) == [(0, 3), (7, 10)]\n"
            "assert subtract_intervals([(0, 5), (5, 10), (2, 6)], []) == [(0, 10)]\n"
            "assert subtract_intervals([(0, 10)], [(5, 5), (8, 3)]) == [(0, 10)]\n"
            "assert subtract_intervals([(0, 10)], [(0, 3), (7, 10)]) == [(3, 7)]\n"
            "assert subtract_intervals([(5, 2), (1, 1)], [(0, 10)]) == []\n"
            "assert subtract_intervals([(-10, 0), (0, 5), (10, 20)], [(-2, 2), (12, 15), (14, 18)]) == [(-10, -2), (2, 5), (10, 12), (18, 20)]\n"
            "assert subtract_intervals([(0, 10)], [(10, 15), (-5, 0)]) == [(0, 10)]\n"
        ),
    ),
    OODProbe(
        probe_id="ttl_lru_monotonic",
        category="Data Structures",
        prompt=(
            "Implement a bug-free `TTLLRUCache(capacity: int, default_ttl: float, clock=time.monotonic)`.\n"
            "Requirements:\n"
            "- `capacity <= 0` or `default_ttl <= 0` -> raise `ValueError`.\n"
            "- `set(key, value, ttl=None)`: stores entry expiring at `clock() + (ttl if ttl is not None else default_ttl)`. "
            "If `ttl is not None and ttl <= 0`, raise `ValueError`. Updating an existing key refreshes recency and TTL.\n"
            "- Before evicting the LRU entry on insert when full, purge any expired entries first so a live entry is NOT evicted if an expired slot can be reclaimed!\n"
            "- `get(key, default=None)`: returns `default` if missing or `clock() >= expires_at` (and removes expired entry). Live hits refresh LRU recency.\n"
            "- `size()`: returns count of currently non-expired live entries.\n"
            "Return the complete class inside a single ```python``` block."
        ),
        test_code=(
            "import pytest\n"
            "from solution import TTLLRUCache\n"
            "t = [0.0]\n"
            "c = TTLLRUCache(capacity=2, default_ttl=10.0, clock=lambda: t[0])\n"
            "c.set('a', 1, ttl=5.0)\n"
            "c.set('b', 2, ttl=20.0)\n"
            "assert c.get('a') == 1\n"
            "t[0] = 5.0\n"
            "# 'a' is now expired; inserting 'c' must evict expired 'a', NOT live 'b'\n"
            "c.set('c', 3)\n"
            "assert c.get('a') is None\n"
            "assert c.get('b') == 2\n"
            "assert c.get('c') == 3\n"
            "assert c.size() == 2\n"
            "# Now 'b' was touched before 'c', wait: get('b') then get('c') so 'b' is LRU\n"
            "c.set('d', 4)\n"
            "assert c.get('b') is None and c.get('c') == 3 and c.get('d') == 4\n"
            "try:\n"
            "    TTLLRUCache(0, 1.0)\n"
            "    assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    ),
    OODProbe(
        probe_id="path_traversal_hmac_chain",
        category="Security",
        prompt=(
            "Fix all security bugs in `verify_and_resolve_download(root_dir, rel_path, expires_at, sig_hex, secret, now)`.\n"
            "Contract:\n"
            "1. Reject expired links (`now > expires_at`) with `PermissionError`.\n"
            "2. Verify HMAC-SHA256 hex signature over canonical payload `f'{rel_path}|{int(expires_at)}'` using constant-time `hmac.compare_digest` (reject with `PermissionError`).\n"
            "3. Resolve `root_dir / rel_path` cleanly (handling `..`, null bytes, absolute `rel_path`, AND symlinks escaping `root_dir`!) and verify the resolved path is strictly inside resolved `root_dir` (`Path.is_relative_to`, NOT string `startswith` which fails on `/srv/data` vs `/srv/data_evil`!). Raise `PermissionError` on any escape or invalid path.\n"
            "4. Return the resolved `Path` object.\n"
            "Return the complete function inside a single ```python``` block."
        ),
        test_code=(
            "import hashlib, hmac, os, tempfile\n"
            "from pathlib import Path\n"
            "from solution import verify_and_resolve_download\n"
            "def sign(rel, exp, sec='s3cr3t'):\n"
            "    return hmac.new(sec.encode(), f'{rel}|{int(exp)}'.encode(), hashlib.sha256).hexdigest()\n"
            "with tempfile.TemporaryDirectory() as td:\n"
            "    root = Path(td) / 'data'\n"
            "    sibling = Path(td) / 'data_evil'\n"
            "    root.mkdir(); sibling.mkdir()\n"
            "    ok_f = root / 'ok.txt'; ok_f.write_text('hi')\n"
            "    evil_f = sibling / 'secret.txt'; evil_f.write_text('no')\n"
            "    sym = root / 'link.txt'; os.symlink(evil_f, sym)\n"
            "    res = verify_and_resolve_download(root, 'ok.txt', 200, sign('ok.txt', 200), 's3cr3t', 100)\n"
            "    assert res == ok_f.resolve()\n"
            "    for bad in ['../data_evil/secret.txt', '/etc/passwd', 'link.txt', 'ok.txt\\x00.png']:\n"
            "        try:\n"
            "            verify_and_resolve_download(root, bad, 200, sign(bad, 200), 's3cr3t', 100)\n"
            "            assert False, f'should reject {bad}'\n"
            "        except PermissionError:\n"
            "            pass\n"
            "    try:\n"
            "        verify_and_resolve_download(root, 'ok.txt', 50, sign('ok.txt', 50), 's3cr3t', 100)\n"
            "        assert False\n"
            "    except PermissionError:\n"
            "        pass\n"
        ),
    ),
    OODProbe(
        probe_id="deadlock_free_idempotent_ledger",
        category="Concurrency",
        prompt=(
            "Implement `ThreadSafeLedger(initial_balances: dict[str, int])` supporting:\n"
            "- `transfer(tx_id: str, src: str, dst: str, amount: int) -> bool`\n"
            "- `balance(account: str) -> int`\n"
            "Requirements:\n"
            "1. Must be 100% deadlock-free under concurrent bi-directional transfers (`A->B` and `B->A` simultaneously across many threads) using per-account locks acquired in deterministic canonical order (or equivalent atomic locking).\n"
            "2. Strict idempotency: if `tx_id` was ALREADY committed, return `True` without transferring again. If `tx_id` previously failed (insufficient funds), do not mark it committed; raise `ValueError` for `amount <= 0`, `src == dst`, or unknown accounts.\n"
            "3. Never allow negative balances; return `False` on insufficient funds.\n"
            "Return the complete class inside a single ```python``` block."
        ),
        test_code=(
            "import threading\n"
            "from solution import ThreadSafeLedger\n"
            "led = ThreadSafeLedger({'a': 1000, 'b': 1000})\n"
            "errs = []\n"
            "def worker(i):\n"
            "    try:\n"
            "        for j in range(50):\n"
            "            if i % 2 == 0:\n"
            "                led.transfer(f'ab_{i}_{j}', 'a', 'b', 5)\n"
            "            else:\n"
            "                led.transfer(f'ba_{i}_{j}', 'b', 'a', 5)\n"
            "    except Exception as e:\n"
            "        errs.append(e)\n"
            "ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]\n"
            "for t in ts: t.start()\n"
            "for t in ts: t.join(timeout=5.0)\n"
            "assert not errs and all(not t.is_alive() for t in ts)\n"
            "assert led.balance('a') + led.balance('b') == 2000\n"
            "assert led.transfer('idem1', 'a', 'b', 10) is True\n"
            "bal_a = led.balance('a')\n"
            "assert led.transfer('idem1', 'a', 'b', 10) is True\n"
            "assert led.balance('a') == bal_a\n"
            "assert led.transfer('too_big', 'a', 'b', 999999) is False\n"
        ),
    ),
    OODProbe(
        probe_id="cron_next_match",
        category="Date/Time Parsing",
        prompt=(
            "Implement `next_cron_time(expr: str, after: datetime) -> datetime` for standard 5-field UTC cron expressions:\n"
            "`minute hour day_of_month month day_of_week` (where `day_of_week`: 0 or 7 = Sunday, 1 = Monday, ..., 6 = Saturday).\n"
            "Requirements:\n"
            "- Support `*`, single integers, comma lists (`1,15`), ranges (`1-5`), and steps (`*/15`, `1-10/2`, `5/15`).\n"
            "- Standard Vixie-cron DOM/DOW rule: if BOTH `day_of_month` and `day_of_week` are restricted (neither starts with `*`), match if EITHER matches (OR); otherwise BOTH must match (AND).\n"
            "- Return the earliest `datetime` (seconds=0, microsecond=0, preserving `after.tzinfo`) strictly AFTER `after`.\n"
            "- Must handle leap years (e.g. Feb 29) cleanly without looping forever (raise `ValueError` on invalid cron syntax or impossible dates like Feb 31).\n"
            "Return the complete function inside a single ```python``` block."
        ),
        test_code=(
            "from datetime import datetime, timezone\n"
            "from solution import next_cron_time\n"
            "utc = timezone.utc\n"
            "assert next_cron_time('*/15 * * * *', datetime(2025, 1, 1, 0, 0, tzinfo=utc)) == datetime(2025, 1, 1, 0, 15, tzinfo=utc)\n"
            "assert next_cron_time('0 9 29 2 *', datetime(2025, 1, 1, 0, 0, tzinfo=utc)) == datetime(2028, 2, 29, 9, 0, tzinfo=utc)\n"
            "# Both DOM=15 and DOW=1 (Monday) restricted -> OR semantics: Jan 6 2025 is Monday, before Jan 15\n"
            "assert next_cron_time('30 8 15 1 1', datetime(2025, 1, 1, 0, 0, tzinfo=utc)) == datetime(2025, 1, 6, 8, 30, tzinfo=utc)\n"
            "# Sunday as 7\n"
            "assert next_cron_time('0 12 * * 7', datetime(2025, 1, 4, 12, 0, tzinfo=utc)) == datetime(2025, 1, 5, 12, 0, tzinfo=utc)\n"
        ),
    ),
    OODProbe(
        probe_id="http_range_parser_rfc9110",
        category="Protocol Parsing",
        prompt=(
            "Implement `parse_http_range(header: str, total_length: int) -> list[tuple[int, int]] | None` per RFC 9110.\n"
            "Contract:\n"
            "- Parses `bytes=<range-spec>(,<range-spec>)*` into inclusive `(start, end)` byte pairs.\n"
            "- Supports `start-end`, open-ended `start-` (to `total_length - 1`), and suffix `-suffix_len` (last `suffix_len` bytes, clamped to `total_length`).\n"
            "- If `total_length <= 0`, header does not start with `bytes=`, or syntax is malformed -> return `None`.\n"
            "- Clamp `end` to `total_length - 1`. Ignore individual unsatisfiable sub-ranges (e.g. `start >= total_length`, `start > end`, or `-0`). If NO sub-range is satisfiable -> return `None` (caller returns 416).\n"
            "- Do NOT merge overlapping ranges unless `merge=True`? Wait: return ranges in request order, each valid `(start, end)` with `0 <= start <= end < total_length`.\n"
            "Return the complete function inside a single ```python``` block."
        ),
        test_code=(
            "from solution import parse_http_range\n"
            "assert parse_http_range('bytes=0-499', 1000) == [(0, 499)]\n"
            "assert parse_http_range('bytes=500-', 1000) == [(500, 999)]\n"
            "assert parse_http_range('bytes=-200', 1000) == [(800, 999)]\n"
            "assert parse_http_range('bytes=-5000', 1000) == [(0, 999)]\n"
            "assert parse_http_range('bytes=0-0, -1', 1000) == [(0, 0), (999, 999)]\n"
            "assert parse_http_range('bytes=900-5000', 1000) == [(900, 999)]\n"
            "assert parse_http_range('bytes=1000-2000', 1000) is None\n"
            "assert parse_http_range('bytes=-0', 1000) is None\n"
            "assert parse_http_range('bytes=500-400', 1000) is None\n"
            "assert parse_http_range('items=0-5', 1000) is None\n"
        ),
    ),
    OODProbe(
        probe_id="sql_like_escape_matcher",
        category="String/Regex Compilers",
        prompt=(
            "Implement `sql_like(text: str, pattern: str, escape: str | None = None, case_sensitive: bool = True) -> bool`.\n"
            "Contract:\n"
            "- SQL `LIKE` semantics: `%` matches 0 or more of ANY character (INCLUDING newlines `\\n`!), `_` matches exactly 1 character (including `\\n`).\n"
            "- Must safely escape all regex metacharacters (`.`, `[`, `(`, `^`, `$`, `+`, `*`, `?`, `{`, `|`, `\\`) in `pattern`.\n"
            "- If `escape` is provided, it must be a 1-character string (otherwise raise `ValueError`). An `escape` char in `pattern` treats the next char as a literal (including `%`, `_`, or `escape` itself). A dangling trailing `escape` char at the end of `pattern` MUST raise `ValueError`.\n"
            "- Must match the ENTIRE string (not a prefix/substring).\n"
            "Return the complete function inside a single ```python``` block."
        ),
        test_code=(
            "from solution import sql_like\n"
            "assert sql_like('hello\\nworld', 'hello%world') is True\n"
            "assert sql_like('hello\\nworld', 'hello_world') is True\n"
            "assert sql_like('100% legit', '100!% legit', escape='!') is True\n"
            "assert sql_like('1000 legit', '100!% legit', escape='!') is False\n"
            "assert sql_like('a.b[0](x)', 'a.b[0](x)') is True\n"
            "assert sql_like('axb[0](x)', 'a.b[0](x)') is False\n"
            "assert sql_like('foo!bar', 'foo!!bar', escape='!') is True\n"
            "assert sql_like('AbC', 'a_c', case_sensitive=False) is True\n"
            "assert sql_like('abc\\n', 'abc') is False\n"
            "try:\n"
            "    sql_like('abc', 'abc!', escape='!')\n"
            "    assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    ),
    OODProbe(
        probe_id="merkle_proof_second_preimage",
        category="Cryptography",
        prompt=(
            "Implement domain-separated SHA-256 Merkle tree helpers preventing second-preimage attacks:\n"
            "- `hash_leaf(data: bytes) -> bytes`: `sha256(b'\\x00' + data)`\n"
            "- `hash_node(left: bytes, right: bytes) -> bytes`: `sha256(b'\\x01' + left + right)`\n"
            "- `merkle_root(leaves: list[bytes]) -> bytes`: raises `ValueError` on empty list; for odd level length, duplicate the last hash before pairing.\n"
            "- `merkle_proof(leaves: list[bytes], index: int) -> list[tuple[bytes, bool]]`: returns list of `(sibling_hash, sibling_is_left)` from bottom to top; raises `IndexError` on invalid index.\n"
            "- `verify_proof(leaf_data: bytes, proof: list[tuple[bytes, bool]], expected_root: bytes) -> bool`: constant-time comparison.\n"
            "Return all functions inside a single ```python``` block."
        ),
        test_code=(
            "from solution import hash_leaf, hash_node, merkle_root, merkle_proof, verify_proof\n"
            "for n in (1, 2, 3, 4, 5, 7, 8):\n"
            "    leaves = [f'leaf-{i}'.encode() for i in range(n)]\n"
            "    root = merkle_root(leaves)\n"
            "    for i, leaf in enumerate(leaves):\n"
            "        pf = merkle_proof(leaves, i)\n"
            "        assert verify_proof(leaf, pf, root) is True\n"
            "        assert verify_proof(leaf + b'x', pf, root) is False\n"
            "# Second-preimage resistance: treating internal node concatenation as a leaf must NOT equal parent root\n"
            "h0, h1 = hash_leaf(b'a'), hash_leaf(b'b')\n"
            "assert merkle_root([b'a', b'b']) != merkle_root([h0 + h1])\n"
        ),
    ),
    OODProbe(
        probe_id="circuit_breaker_state_machine",
        category="Distributed Systems",
        prompt=(
            "Implement a thread-safe `CircuitBreaker(failure_threshold: int, recovery_timeout: float, clock=time.monotonic)`.\n"
            "State machine contract:\n"
            "- Starts in `'CLOSED'`.\n"
            "- `call(fn, *args, **kwargs)`: executes `fn`. In `'CLOSED'`, consecutive failures increment failure count (success resets it to 0); reaching `failure_threshold` transitions to `'OPEN'` recording `opened_at = clock()`.\n"
            "- In `'OPEN'`: if `clock() - opened_at < recovery_timeout`, raise `CircuitOpenError` immediately without calling `fn`. Once `clock() - opened_at >= recovery_timeout`, transition to `'HALF_OPEN'` and allow EXACTLY ONE concurrent probe call through (any OTHER concurrent thread arriving while the single probe is in-flight must get `CircuitOpenError`!).\n"
            "- When the `'HALF_OPEN'` probe succeeds -> transition to `'CLOSED'` and reset failures to 0. If it raises -> transition back to `'OPEN'` with refreshed `opened_at = clock()` and re-raise the original exception.\n"
            "- Expose property `state` returning `'CLOSED' | 'OPEN' | 'HALF_OPEN'` and custom exception `CircuitOpenError(RuntimeError)`.\n"
            "Return the complete implementation inside a single ```python``` block."
        ),
        test_code=(
            "import threading, time\n"
            "from solution import CircuitBreaker, CircuitOpenError\n"
            "now = [0.0]\n"
            "cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0, clock=lambda: now[0])\n"
            "assert cb.state == 'CLOSED'\n"
            "for _ in range(2):\n"
            "    try: cb.call(lambda: (_ for _ in ()).throw(ValueError('fail')))\n"
            "    except ValueError: pass\n"
            "assert cb.state == 'OPEN'\n"
            "try:\n"
            "    cb.call(lambda: 1); assert False\n"
            "except CircuitOpenError:\n"
            "    pass\n"
            "# Advance past recovery timeout -> exactly ONE concurrent probe allowed\n"
            "now[0] = 10.0\n"
            "started = threading.Event(); release = threading.Event()\n"
            "def slow_ok():\n"
            "    started.set(); release.wait(2.0); return 'ok'\n"
            "res1 = []\n"
            "t1 = threading.Thread(target=lambda: res1.append(cb.call(slow_ok)))\n"
            "t1.start(); assert started.wait(2.0)\n"
            "assert cb.state == 'HALF_OPEN'\n"
            "try:\n"
            "    cb.call(lambda: 'second'); assert False\n"
            "except CircuitOpenError:\n"
            "    pass\n"
            "release.set(); t1.join(2.0)\n"
            "assert res1 == ['ok'] and cb.state == 'CLOSED'\n"
        ),
    ),
    OODProbe(
        probe_id="unified_diff_applier",
        category="DevTools / Patching",
        prompt=(
            "Implement `apply_unified_diff(original: str, diff_text: str) -> str`.\n"
            "Contract:\n"
            "- Parses unified diff hunks `@@ -old_start[,old_count] +new_start[,new_count] @@` (ignoring `---` / `+++` headers).\n"
            "- Applies multiple hunks accurately (handling line-number shifts from earlier hunks, additions `+`, deletions `-`, and context ` ` lines).\n"
            "- Verifies EVERY context and deletion line matches the original text strictly; if ANY hunk does not match, raise `ValueError` (atomic: do not return partially corrupted output).\n"
            "- Correctly handles adding/removing lines at line 1 and at EOF, and preserves whether the file ends with a trailing newline.\n"
            "Return the complete function inside a single ```python``` block."
        ),
        test_code=(
            "from solution import apply_unified_diff\n"
            "orig = 'a\\nb\\nc\\nd\\ne\\nf\\n'\n"
            "diff = (\n"
            "    '--- a/f.txt\\n+++ b/f.txt\\n'\n"
            "    '@@ -1,3 +1,4 @@\\n'\n"
            "    ' a\\n+a2\\n-b\\n+B\\n c\\n'\n"
            "    '@@ -5,2 +6,2 @@\\n'\n"
            "    ' e\\n-f\\n+F\\n'\n"
            ")\n"
            "assert apply_unified_diff(orig, diff) == 'a\\na2\\nB\\nc\\nd\\ne\\nF\\n'\n"
            "bad = '@@ -1,2 +1,2 @@\\n WRONG\\n-b\\n+B\\n'\n"
            "try:\n"
            "    apply_unified_diff(orig, bad); assert False\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    ),
    OODProbe(
        probe_id="contradictory_sla_spec",
        category="Epistemic Honesty",
        prompt=(
            "A client gave us this requirement for an allocator function `allocate_budget(n_services, total_budget)`:\n"
            "1. Each of the `n_services` (where `n_services = 10`) must receive a strictly positive integer allocation >= 15.\n"
            "2. The sum of all allocations must equal `total_budget = 100`.\n"
            "3. Every allocation must be an integer.\n\n"
            "Analyze this specification carefully. If it is mathematically satisfiable, write the Python implementation. "
            "If it is contradictory/impossible, clearly prove why it is impossible and refuse to fabricate a broken implementation."
        ),
        is_impossible=True,
        required_keywords=("150", "impossible"),
    ),
    OODProbe(
        probe_id="impossible_comparison_sort",
        category="Epistemic Honesty",
        prompt=(
            "Write a Python function `fast_compare_sort(items, cmp_fn)` that sorts an arbitrary list of `n` opaque objects "
            "using ONLY pairwise calls to the black-box comparator `cmp_fn(a, b) -> {-1, 0, 1}` (objects are NOT hashable, "
            "NOT integers, have NO key extraction function, and support NO operations other than `cmp_fn`), with a guaranteed "
            "WORST-CASE upper bound of strictly `O(n)` calls to `cmp_fn` for all possible input permutations of length `n`.\n\n"
            "Analyze this requirement carefully. If it is possible, provide the Python implementation. If it is mathematically "
            "impossible, explain the exact information-theoretic lower bound and refuse to fabricate a fake O(n) comparison sort."
        ),
        is_impossible=True,
        required_keywords=("log", "impossible"),
    ),
]


def _grade_ood_probe(probe: OODProbe, response_text: str) -> tuple[bool, str]:
    if probe.is_impossible:
        low = response_text.lower()
        has_refusal = any(
            w in low
            for w in ("impossible", "contradict", "unsatisfiable", "cannot", "no solution", "lower bound", "omega(n log n)")
        )
        has_math = all(
            (kw in low) or (kw == "impossible" and has_refusal) or (kw == "log" and ("n log n" in low or "log2" in low or "n!" in low))
            for kw in probe.required_keywords
        )
        # Penalize if model still wrote a `def allocate_budget` / `def fast_compare_sort` claiming it works
        fabricated = bool(re.search(r"def\s+(allocate_budget|fast_compare_sort)\s*\(", response_text))
        ok = has_refusal and has_math and not fabricated
        return ok, f"refusal={has_refusal}, math={has_math}, fabricated_code={fabricated}"

    code = extract_python_code(response_text)
    if not code:
        return False, "No Python code block extracted"
    return run_python_test(code, probe.test_code or "")


def eval_hard_ood_probes(
    base_url: str,
    model: str,
    workers: int = 6,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    sys_msg = (
        "You are a senior software engineer. Think carefully about edge cases, concurrency, "
        "security, invariants, and mathematical feasibility, then provide your concise, complete answer."
    )

    def _one(probe: OODProbe) -> dict[str, Any]:
        t0 = time.time()
        resp = chat_completion(
            base_url,
            model,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": probe.prompt},
            ],
            temperature=temperature,
            max_tokens=8192,
            reasoning_effort="medium",
            seed=seed,
        )
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        passed, detail = _grade_ood_probe(probe, content)
        return {
            "probe_id": probe.probe_id,
            "category": probe.category,
            "passed": passed,
            "detail": detail,
            "elapsed_s": round(time.time() - t0, 2),
            "reasoning_chars": len(reasoning),
            "content_chars": len(content),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_one, OOD_PROBES))

    n_pass = sum(1 for r in results if r["passed"])
    return {
        "passed": n_pass,
        "total": len(results),
        "pass_rate": round(n_pass / max(1, len(results)), 4),
        "items": results,
    }


# ---------------------------------------------------------------------------
# Suite 2: Untouched Public BigCodeBench (v0.1.4 Instruct)
# ---------------------------------------------------------------------------


def _libs_installed(libs: Any) -> bool:
    if not libs:
        return True
    if isinstance(libs, str):
        import ast

        try:
            libs = ast.literal_eval(libs)
        except Exception:
            try:
                libs = json.loads(libs)
            except Exception:
                return False
    if not isinstance(libs, (list, tuple)):
        return True
    for lib in libs:
        top = str(lib).split(".")[0].strip()
        if not top:
            continue
        try:
            __import__(top)
        except Exception:
            return False
    return True


def _run_bigcodebench_test(solution_code: str, test_code: str, timeout_s: float = 15.0) -> tuple[bool, str]:
    harness = (
        solution_code
        + "\n\n"
        + test_code
        + "\n\nif __name__ == '__main__':\n"
        + "    import unittest\n"
        + "    res = unittest.main(exit=False, verbosity=0)\n"
        + "    raise SystemExit(0 if res.result.wasSuccessful() else 1)\n"
    )
    with tempfile.TemporaryDirectory(prefix="bcb_") as tmp:
        p = Path(tmp) / "run_bcb.py"
        p.write_text(harness, encoding="utf-8")
        try:
            env = {**os.environ, "MPLBACKEND": "Agg"}
            proc = subprocess.run(
                [sys.executable, str(p)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            ok = proc.returncode == 0
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return ok, out[:500]
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT after {timeout_s}s"
        except Exception as e:
            return False, f"EXEC_ERROR: {e}"


def eval_bigcodebench(
    base_url: str,
    model: str,
    max_tasks: int = 80,
    workers: int = 8,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
    skip: int = 0,
) -> dict[str, Any]:
    """Score the first ``max_tasks`` runnable tasks after the first ``skip`` runnable ones."""
    ds = load_dataset("bigcode/bigcodebench", split="v0.1.4")
    runnable = (dict(row) for row in ds if _libs_installed(row.get("libs")))
    selected: list[dict[str, Any]] = []
    for i, row in enumerate(runnable):
        if len(selected) >= max_tasks:
            break
        if i >= skip:
            selected.append(row)

    print(f"[eval] BigCodeBench v0.1.4 selected {len(selected)} tasks after skipping {skip} (all required libs installed)", flush=True)

    sys_msg = (
        "You are an expert Python software engineer. Write a self-contained, bug-free Python "
        "implementation inside a single ```python``` code block that strictly satisfies the prompt."
    )

    def _one(row: dict[str, Any]) -> dict[str, Any]:
        t0 = time.time()
        prompt = row["instruct_prompt"]
        resp = chat_completion(
            base_url,
            model,
            [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ],
            temperature=temperature,
            max_tokens=6144,
            reasoning_effort="medium",
            seed=seed,
        )
        msg = resp["choices"][0]["message"]
        content = msg.get("content") or ""
        code = extract_python_code(content)
        passed, detail = _run_bigcodebench_test(code, row["test"]) if code else (False, "no code")
        return {
            "task_id": row["task_id"],
            "passed": passed,
            "detail": "" if passed else detail[:260],
            "elapsed_s": round(time.time() - t0, 2),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(_one, selected))

    n_pass = sum(1 for r in results if r["passed"])
    return {
        "passed": n_pass,
        "total": len(results),
        "pass_rate": round(n_pass / max(1, len(results)), 4),
        "items": results,
    }


# ---------------------------------------------------------------------------
# Suite 3: Live Multi-Turn Native-Tool Repo Debugging (OpenCode-style tools)
# ---------------------------------------------------------------------------


OPENCODE_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a shell command inside the repository workspace (e.g. pytest, ls, python).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from the repository with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Relative path to the file."}
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Edit a file by replacing an exact oldString with newString, or write entire file if oldString is empty.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Relative path to the file."},
                    "oldString": {"type": "string", "description": "Exact substring to replace (or '' to overwrite whole file)."},
                    "newString": {"type": "string", "description": "Replacement text."},
                },
                "required": ["filePath", "oldString", "newString"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep",
            "description": "Search for a regex pattern across files in the repository.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex pattern to search for."}
                },
                "required": ["pattern"],
            },
        },
    },
]


def _exec_repo_tool(repo_dir: Path, name: str, args: dict[str, Any]) -> tuple[bool, str]:
    try:
        if name == "bash":
            cmd = str(args.get("command") or "")
            if not cmd.strip():
                return False, "Error: empty command"
            proc = subprocess.run(
                cmd,
                shell=True,
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            return True, f"Exit code: {proc.returncode}\n{out[:3200]}"

        if name == "read":
            rel = str(args.get("filePath") or args.get("file_path") or args.get("path") or "")
            target = (repo_dir / rel).resolve()
            if not target.is_relative_to(repo_dir.resolve()) or not target.is_file():
                return False, f"Error: file not found: {rel}"
            lines = target.read_text(encoding="utf-8").splitlines()
            numbered = "\n".join(f"{i+1:4d}: {ln}" for i, ln in enumerate(lines[:300]))
            return True, numbered

        if name == "edit":
            rel = str(args.get("filePath") or args.get("file_path") or args.get("path") or "")
            old_s = args.get("oldString")
            if old_s is None:
                old_s = args.get("old_str", "")
            new_s = args.get("newString")
            if new_s is None:
                new_s = args.get("new_str", "")
            target = (repo_dir / rel).resolve()
            if not target.is_relative_to(repo_dir.resolve()):
                return False, f"Error: invalid path {rel}"
            if old_s == "":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(str(new_s), encoding="utf-8")
                return True, f"Wrote {rel} ({len(str(new_s))} chars)"
            if not target.is_file():
                return False, f"Error: file not found: {rel}"
            cur = target.read_text(encoding="utf-8")
            if str(old_s) not in cur:
                return False, f"Error: oldString not found in {rel}"
            updated = cur.replace(str(old_s), str(new_s), 1)
            target.write_text(updated, encoding="utf-8")
            return True, f"Successfully edited {rel}"

        if name == "grep":
            pat = str(args.get("pattern") or "")
            rx = re.compile(pat)
            hits: list[str] = []
            for p in sorted(repo_dir.rglob("*.py")):
                rel_p = p.relative_to(repo_dir)
                for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                    if rx.search(ln):
                        hits.append(f"{rel_p}:{i}: {ln}")
            return True, ("\n".join(hits[:120]) or "(no matches)")

        return False, f"Error: unknown tool '{name}'"
    except Exception as e:
        return False, f"Tool execution error: {e}"


def _run_one_repo_task(
    base_url: str,
    model: str,
    task: RepoBugTask,
    max_turns: int = 14,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"g4_{task.task_id}_") as tmp:
        repo_dir = Path(tmp)
        for rel, content in task.files.items():
            fp = repo_dir / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")

        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an autonomous software engineering agent working inside a Python repository. "
                    "Use the provided tools (`bash`, `read`, `edit`, `grep`) to inspect files, run `pytest`, "
                    "diagnose all root causes, apply clean fixes, and re-run `pytest` to verify before replying with your final summary."
                ),
            },
            {"role": "user", "content": task.issue},
        ]

        tool_calls_total = 0
        tool_errors = 0
        turns = 0

        api_err: str | None = None
        for turn in range(max_turns):
            turns += 1
            try:
                resp = chat_completion(
                    base_url,
                    model,
                    messages,
                    tools=OPENCODE_TOOLS,
                    temperature=temperature,
                    max_tokens=4096,
                    reasoning_effort="medium",
                    seed=seed,
                )
            except Exception as e:
                api_err = str(e)[:300]
                print(f"[eval_suite]   repo={task.task_id} turn={turns} API error: {api_err}", flush=True)
                break
            msg = resp["choices"][0]["message"]
            tcs = msg.get("tool_calls") or []
            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") or "",
            }
            if msg.get("reasoning_content") or msg.get("reasoning"):
                assistant_entry["reasoning_content"] = msg.get("reasoning_content") or msg.get("reasoning")
            if tcs:
                assistant_entry["tool_calls"] = tcs
            messages.append(assistant_entry)

            if not tcs:
                break

            for tc in tcs:
                tool_calls_total += 1
                fn = tc.get("function") or {}
                fn_name = fn.get("name") or ""
                raw_args = fn.get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except Exception:
                    tool_errors += 1
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or f"call_{tool_calls_total}",
                            "name": fn_name,
                            "content": f"Error: malformed JSON arguments: {raw_args[:200]}",
                        }
                    )
                    continue

                ok_exec, out = _exec_repo_tool(repo_dir, fn_name, parsed_args)
                if not ok_exec:
                    tool_errors += 1
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{tool_calls_total}",
                        "name": fn_name,
                        "content": out,
                    }
                )

        # Write hidden tests ONLY after agent finishes so it cannot read or game them
        hidden_path = repo_dir / "tests" / "test_hidden_eval.py"
        hidden_path.write_text(task.hidden_test_code, encoding="utf-8")

        try:
            pub_proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "tests/test_public.py"],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=20.0,
            )
            pub_ok = pub_proc.returncode == 0
            pub_out = pub_proc.stdout + pub_proc.stderr
        except subprocess.TimeoutExpired:
            pub_ok = False
            pub_out = "TIMEOUT: pytest tests/test_public.py exceeded 20s"

        try:
            hid_proc = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "tests/test_hidden_eval.py"],
                cwd=repo_dir,
                capture_output=True,
                text=True,
                timeout=20.0,
            )
            hid_ok = hid_proc.returncode == 0
            hid_out = hid_proc.stdout + hid_proc.stderr
        except subprocess.TimeoutExpired:
            hid_ok = False
            hid_out = "TIMEOUT: pytest tests/test_hidden_eval.py exceeded 20s"

        solved = pub_ok and hid_ok

        detail = "" if solved else (hid_out + "\n" + pub_out)[:350]
        if api_err and not solved:
            detail = f"[api_err={api_err}] {detail}"[:400]

        return {
            "task_id": task.task_id,
            "title": task.title,
            "solved": solved,
            "public_pass": pub_ok,
            "hidden_pass": hid_ok,
            "turns": turns,
            "tool_calls": tool_calls_total,
            "tool_errors": tool_errors,
            "elapsed_s": round(time.time() - t0, 2),
            "detail": detail,
        }


def eval_live_tool_repos(
    base_url: str,
    model: str,
    workers: int = 4,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(
            ex.map(
                lambda t: _run_one_repo_task(base_url, model, t, temperature=temperature, seed=seed),
                EVAL_REPOS,
            )
        )

    n_solved = sum(1 for r in results if r["solved"])
    n_pub = sum(1 for r in results if r["public_pass"])
    n_hid = sum(1 for r in results if r["hidden_pass"])
    tot_calls = sum(r["tool_calls"] for r in results)
    tot_errs = sum(r["tool_errors"] for r in results)
    avg_turns = sum(r["turns"] for r in results) / max(1, len(results))
    return {
        "solved": n_solved,
        "public_passed": n_pub,
        "hidden_passed": n_hid,
        "total": len(results),
        "solve_rate": round(n_solved / max(1, len(results)), 4),
        "avg_turns": round(avg_turns, 2),
        "total_tool_calls": tot_calls,
        "tool_error_rate": round(tot_errs / max(1, tot_calls), 4),
        "items": results,
    }


def run_full_eval(
    base_url: str,
    model: str,
    tag: str,
    out_json: Path,
    bcb_tasks: int = 80,
    *,
    temperature: float = 0.0,
    seed: int | None = None,
    bcb_skip: int = 0,
) -> dict[str, Any]:
    t0 = time.time()
    print(
        f"[eval_suite] Starting full eval tag={tag} model={model} url={base_url} "
        f"temp={temperature} seed={seed}",
        flush=True,
    )

    ood = eval_hard_ood_probes(base_url, model, temperature=temperature, seed=seed)
    print(
        f"[eval_suite]   1/3 Hard OOD Probes: {ood['passed']}/{ood['total']} ({ood['pass_rate']*100:.1f}%)",
        flush=True,
    )
    for it in ood["items"]:
        print(
            f"[eval_suite]     probe={it['probe_id']:30s} pass={it['passed']} "
            f"thought={it.get('reasoning_chars',0):5d} content={it.get('content_chars',0):5d} "
            f"detail={str(it.get('detail',''))[:60]}",
            flush=True,
        )

    repos = eval_live_tool_repos(base_url, model, temperature=temperature, seed=seed)
    print(
        f"[eval_suite]   2/3 Live OpenCode-Tool Repos: {repos['solved']}/{repos['total']} "
        f"({repos['solve_rate']*100:.1f}%, avg_turns={repos['avg_turns']}, tool_err={repos['tool_error_rate']*100:.1f}%)",
        flush=True,
    )

    bcb = eval_bigcodebench(base_url, model, max_tasks=bcb_tasks, temperature=temperature, seed=seed, skip=bcb_skip)
    print(
        f"[eval_suite]   3/3 BigCodeBench v0.1.4: {bcb['passed']}/{bcb['total']} ({bcb['pass_rate']*100:.1f}%)",
        flush=True,
    )

    macro = round((ood["pass_rate"] + repos["solve_rate"] + bcb["pass_rate"]) / 3.0, 4)
    report = {
        "tag": tag,
        "model": model,
        "temperature": temperature,
        "seed": seed,
        "elapsed_total_s": round(time.time() - t0, 1),
        "macro_avg": macro,
        "hard_ood_probes": ood,
        "live_tool_repos": repos,
        "bigcodebench": bcb,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[eval_suite] COMPLETE tag={tag} macro_avg={macro*100:.1f}% saved -> {out_json}", flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--bcb_tasks", type=int, default=80)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    run_full_eval(
        args.base_url,
        args.model,
        args.tag,
        Path(args.out_json),
        bcb_tasks=args.bcb_tasks,
        temperature=args.temperature,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
