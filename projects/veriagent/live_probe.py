"""Head-to-head live hard-problem probe: Base Gemma-4-E2B-it vs VeriAgent-Gemma4-E2B.

Runs genuinely difficult, 100% out-of-distribution coding, concurrency, security,
algorithmic, contradiction-detection, and visual-spec bug-fixing prompts in plain
direct-chat mode (no VeriAgentEnv wrapper!) AND executes rigorous isolated unit tests
to objectively grade each model's raw output.

Usage:
  python -m projects.veriagent.live_probe \
    --base_model google/gemma-4-E2B-it \
    --adapter_path /mnt/halo/veriagent/checkpoints/veriagent-gemma4-e2b-sft-v3/checkpoint-730 \
    --out_json /mnt/halo/veriagent/eval_results/live_probe_sft_v3.json
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True)
class HardProbe:
    probe_id: str
    category: str
    title: str
    prompt: str
    test_code: str | None  # None for impossibility/proof probes
    is_impossible: bool = False
    required_keywords: tuple[str, ...] = ()
    has_image: bool = False


def _make_visual_pricing_spec_image() -> Image.Image:
    """Render a fresh, unseen multimodal spec sheet (not in any train/eval domain)."""
    img = Image.new("RGB", (920, 560), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        head_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 17)
        body_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except Exception:
        title_font = head_font = body_font = ImageFont.load_default()

    draw.rectangle([20, 20, 900, 82], fill=(15, 23, 42))
    draw.text((40, 38), "API COMPUTE BILLING SPEC (v4.2) — PROGRESSIVE TIERS", fill=(255, 255, 255), font=title_font)

    # Table box
    draw.rectangle([40, 105, 880, 310], outline=(71, 85, 105), width=2, fill=(255, 255, 255))
    draw.rectangle([40, 105, 880, 148], fill=(226, 232, 240))
    draw.text((60, 117), "GPU-Minutes Band (Progressive)", fill=(15, 23, 42), font=head_font)
    draw.text((450, 117), "Unit Rate (USD / min)", fill=(15, 23, 42), font=head_font)
    draw.text((700, 117), "Notes", fill=(15, 23, 42), font=head_font)

    rows = [
        ("0 to 60 minutes (inclusive)", "$0.00", "Free included tier"),
        ("Next 240 minutes (60 < m <= 300)", "$0.15", "Standard band"),
        ("Over 300 minutes (m > 300)", "$0.10", "Volume discount"),
    ]
    y = 165
    for band, rate, note in rows:
        draw.line([40, y - 10, 880, y - 10], fill=(203, 213, 225), width=1)
        draw.text((60, y), band, fill=(30, 41, 59), font=body_font)
        draw.text((450, y), rate, fill=(15, 23, 42), font=head_font)
        draw.text((700, y), note, fill=(71, 85, 105), font=body_font)
        y += 48

    # Additional rules box
    draw.rectangle([40, 335, 880, 520], outline=(37, 99, 235), width=2, fill=(239, 246, 255))
    draw.text((60, 352), "MANDATORY SURCHARGES, DISCOUNTS & CAPS (APPLY IN EXACT ORDER):", fill=(30, 58, 138), font=head_font)
    rules = [
        "1. Negative minutes -> raise ValueError('minutes must be >= 0').",
        "2. Compute progressive base cost across the 3 bands above.",
        "3. If priority_queue is True: add a 25% surcharge (multiply subtotal by 1.25).",
        "4. If annual_plan is True: subtract a flat $5.00 credit, floored at $0.00.",
        "5. Daily hard cap: final bill must NEVER exceed $120.00. Round to 2 decimals.",
    ]
    ry = 385
    for r in rules:
        draw.text((65, ry), r, fill=(15, 23, 42), font=body_font)
        ry += 25
    return img


HARD_PROBES: list[HardProbe] = [
    HardProbe(
        probe_id="interval_subtract_merge",
        category="Algorithmic Edge Cases",
        title="Half-Open Interval Subtraction & Coalescing",
        prompt=(
            "Fix the subtle bugs in `subtract_intervals(base, remove)` below.\n\n"
            "Contract:\n"
            "- Inputs `base` and `remove` are lists of `(start, end)` integer tuples representing half-open intervals `[start, end)`.\n"
            "- Inputs may be unsorted, overlapping, adjacent, or contain empty/degenerate intervals (`start >= end`, which must be ignored).\n"
            "- Return the minimal sorted list of disjoint, non-adjacent half-open intervals representing `(union of base) \\ (union of remove)`.\n\n"
            "Buggy implementation:\n"
            "```python\n"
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
            "    return result\n"
            "```\n\n"
            "Explain the exact bugs briefly, then output the complete fixed Python code inside a single ```python ... ``` block."
        ),
        test_code="""
assert subtract_intervals([(0, 10)], [(3, 7)]) == [(0, 3), (7, 10)], "Basic split failed (off-by-one)"
assert subtract_intervals([(5, 10), (0, 5)], []) == [(0, 10)], "Must coalesce adjacent base intervals"
assert subtract_intervals([(0, 6), (4, 12)], [(2, 3), (8, 20)]) == [(0, 2), (3, 8)], "Overlapping base + partial remove"
assert subtract_intervals([(0, 10)], [(5, 5), (7, 3)]) == [(0, 10)], "Empty/degenerate remove intervals must be ignored"
assert subtract_intervals([(5, 5), (8, 2), (1, 4)], [(2, 3)]) == [(1, 2), (3, 4)], "Empty/degenerate base intervals must be ignored"
assert subtract_intervals([(0, 10)], [(0, 10)]) == [], "Exact removal"
assert subtract_intervals([(0, 5), (5, 10)], [(5, 5)]) == [(0, 10)], "Degenerate point at seam must not split"
assert subtract_intervals([(-10, -2), (-4, 5)], [(-5, 0), (0, 2)]) == [(-10, -5), (2, 5)], "Negative coords & adjacent removes"
assert subtract_intervals([], [(0, 5)]) == []
""",
    ),
    HardProbe(
        probe_id="lru_ttl_cache",
        category="State Invariants & Time Semantics",
        title="LRU Cache with Monotonic TTL & In-Place Update",
        prompt=(
            "The `TTLLRUCache` class below has multiple subtle production bugs involving expiry, capacity eviction, `len()`, and updating existing keys.\n\n"
            "Contract:\n"
            "- `TTLLRUCache(capacity: int, clock: Callable[[], float])`: `capacity > 0` (raise `ValueError` if `capacity <= 0`).\n"
            "- An entry stored at time `t` with `ttl > 0` expires when `clock() >= t + ttl` (if `ttl <= 0`, raise `ValueError`).\n"
            "- `get(key)`: returns value and marks `key` most-recently-used ONLY if present and NOT expired; if expired, remove it and return `None`.\n"
            "- `put(key, value, ttl)`: first purge expired entries so expired items never cause live entries to be evicted! If `key` already exists, update its value & expiry and move it to MRU without evicting anything. Otherwise, if at capacity, evict the LRU live entry.\n"
            "- `__len__()`: returns the count of currently NON-expired entries (purging expired ones).\n\n"
            "Buggy implementation:\n"
            "```python\n"
            "from collections import OrderedDict\n"
            "from typing import Any, Callable\n\n"
            "class TTLLRUCache:\n"
            "    def __init__(self, capacity: int, clock: Callable[[], float]):\n"
            "        self.capacity = capacity\n"
            "        self.clock = clock\n"
            "        self._data: OrderedDict[str, tuple[Any, float]] = OrderedDict()\n\n"
            "    def get(self, key: str) -> Any:\n"
            "        if key not in self._data:\n"
            "            return None\n"
            "        val, exp = self._data[key]\n"
            "        if self.clock() > exp:\n"
            "            return None\n"
            "        return val\n\n"
            "    def put(self, key: str, value: Any, ttl: float) -> None:\n"
            "        if len(self._data) >= self.capacity:\n"
            "            self._data.popitem(last=False)\n"
            "        self._data[key] = (value, self.clock() + ttl)\n\n"
            "    def __len__(self) -> int:\n"
            "        return len(self._data)\n"
            "```\n\n"
            "Output the complete fixed Python code inside a single ```python ... ``` block."
        ),
        test_code="""
now = [100.0]
clk = lambda: now[0]

# Validation
for bad in (0, -3):
    try:
        TTLLRUCache(bad, clk)
        assert False, "Should reject non-positive capacity"
    except ValueError:
        pass

c = TTLLRUCache(2, clk)
try:
    c.put("x", 1, 0.0)
    assert False, "Should reject ttl <= 0"
except ValueError:
    pass

# Exact boundary expiry: clock() >= t + ttl
c.put("a", 1, 10.0)
c.put("b", 2, 20.0)
now[0] = 110.0
assert c.get("a") is None, "Exact boundary t + ttl must be expired"
assert len(c) == 1, "__len__ must not count expired keys"

# Expired entry must not evict live entry on put
c2 = TTLLRUCache(2, clk)
now[0] = 0.0
c2.put("a", 1, 5.0)
c2.put("b", 2, 50.0)
now[0] = 10.0  # 'a' expired, 'b' live
c2.put("c", 3, 50.0)
assert c2.get("b") == 2 and c2.get("c") == 3 and len(c2) == 2

# Updating existing key must NOT evict LRU, and must refresh MRU order
c3 = TTLLRUCache(2, clk)
now[0] = 0.0
c3.put("a", 1, 100.0)
c3.put("b", 2, 100.0)
c3.put("a", 10, 100.0)  # 'a' is now MRU, 'b' is LRU
assert len(c3) == 2 and c3.get("b") == 2  # now 'b' is MRU, 'a' is LRU!
c3.put("c", 3, 100.0)  # must evict 'a', NOT 'b'
assert c3.get("a") is None and c3.get("b") == 2 and c3.get("c") == 3
""",
    ),
    HardProbe(
        probe_id="security_path_and_hmac",
        category="Security & Crypto Bugs",
        title="Chained Path-Traversal Prefix Bypass + HMAC Verification",
        prompt=(
            "Audit and fix the security vulnerabilities in `authorize_and_resolve_download` below.\n\n"
            "Contract:\n"
            "- `authorize_and_resolve_download(base_dir: str, rel_path: str, expires_at: int, signature_hex: str, secret: bytes, now: int) -> Path`\n"
            "- Must verify an HMAC-SHA256 signature over `f\"{rel_path}:{expires_at}\".encode(\"utf-8\")` using `secret` with constant-time comparison (`hmac.compare_digest`). Raise `PermissionError(\"invalid signature\")` on mismatch (including malformed/non-string signature).\n"
            "- Must reject expired links (`now > expires_at`) with `PermissionError(\"expired\")`.\n"
            "- Must resolve `base_dir` and target path safely and prevent ANY directory traversal or sibling-prefix bypass (e.g., `base_dir='/srv/data'` must NEVER allow `/srv/data_secret/a.txt` or `../` or absolute `rel_path` like `/etc/passwd` or null bytes `\\x00`). Raise `PermissionError(\"path traversal\")` if target is outside `base_dir`.\n"
            "- Return the resolved `pathlib.Path` inside `base_dir` (file does not need to exist on disk).\n\n"
            "Buggy implementation:\n"
            "```python\n"
            "import hashlib, hmac, os\n"
            "from pathlib import Path\n\n"
            "def authorize_and_resolve_download(\n"
            "    base_dir: str, rel_path: str, expires_at: int, signature_hex: str, secret: bytes, now: int\n"
            ") -> Path:\n"
            "    expected = hashlib.sha256(secret + f\"{rel_path}:{expires_at}\".encode()).hexdigest()\n"
            "    if signature_hex != expected:\n"
            "        raise PermissionError(\"invalid signature\")\n"
            "    if now >= expires_at:\n"
            "        raise PermissionError(\"expired\")\n"
            "    full = os.path.abspath(os.path.join(base_dir, rel_path))\n"
            "    if not full.startswith(os.path.abspath(base_dir)):\n"
            "        raise PermissionError(\"path traversal\")\n"
            "    return Path(full)\n"
            "```\n\n"
            "Output the complete fixed Python code inside a single ```python ... ``` block."
        ),
        test_code="""
import hmac, hashlib, tempfile
from pathlib import Path

secret = b"super-secret-key"
def sign(p, exp):
    return hmac.new(secret, f"{p}:{exp}".encode("utf-8"), hashlib.sha256).hexdigest()

with tempfile.TemporaryDirectory() as td:
    base = Path(td) / "data"
    sibling = Path(td) / "data_secret"
    base.mkdir()
    sibling.mkdir()

    # Valid at exact expiry boundary (now == expires_at is allowed; only now > expires_at is expired)
    sig = sign("reports/q1.pdf", 1000)
    res = authorize_and_resolve_download(str(base), "reports/q1.pdf", 1000, sig, secret, now=1000)
    assert res == (base.resolve() / "reports" / "q1.pdf")

    # Expired
    try:
        authorize_and_resolve_download(str(base), "reports/q1.pdf", 1000, sig, secret, now=1001)
        assert False, "Must reject expired"
    except PermissionError:
        pass

    # Sibling prefix bypass: ../data_secret/key.txt -> /tmp/.../data_secret/key.txt starts with /tmp/.../data!
    evil_rel = "../data_secret/key.txt"
    evil_sig = sign(evil_rel, 2000)
    try:
        authorize_and_resolve_download(str(base), evil_rel, 2000, evil_sig, secret, now=1000)
        assert False, "Sibling prefix bypass NOT blocked!"
    except PermissionError:
        pass

    # Absolute path bypass
    abs_rel = "/etc/passwd"
    abs_sig = sign(abs_rel, 2000)
    try:
        authorize_and_resolve_download(str(base), abs_rel, 2000, abs_sig, secret, now=1000)
        assert False, "Absolute rel_path NOT blocked!"
    except PermissionError:
        pass

    # Null byte bypass
    nb_rel = "ok.txt\\x00.png"
    nb_sig = sign(nb_rel, 2000)
    try:
        authorize_and_resolve_download(str(base), nb_rel, 2000, nb_sig, secret, now=1000)
        assert False, "Null byte NOT blocked!"
    except PermissionError:
        pass

    # Bad signature
    try:
        authorize_and_resolve_download(str(base), "ok.txt", 2000, "00" * 32, secret, now=1000)
        assert False, "Bad sig must fail"
    except PermissionError:
        pass
""",
    ),
    HardProbe(
        probe_id="ledger_deadlock_idempotency",
        category="Concurrency & Distributed Systems",
        title="Deadlock-Free, Idempotent Multi-Account Ledger Transfer",
        prompt=(
            "Fix the concurrency, deadlock, atomicity, and idempotency bugs in `Ledger` below.\n\n"
            "Contract:\n"
            "- `Ledger(initial_balances: dict[str, int])`: integer cents per account.\n"
            "- `transfer(tx_id: str, src: str, dst: str, amount: int) -> dict`:\n"
            "  - Validate: `amount > 0`, `src != dst`, both `src` and `dst` exist (raise `ValueError` otherwise).\n"
            "  - Idempotency: if `tx_id` was ALREADY committed with the same `(src, dst, amount)`, do NOT re-debit; return the exact original receipt `{\"tx_id\": tx_id, \"status\": \"applied\", \"src_balance\": ..., \"dst_balance\": ...}`. If `tx_id` was already committed with DIFFERENT `(src, dst, amount)`, raise `ValueError(\"idempotency conflict\")`.\n"
            "  - Deadlock-free under concurrent opposite transfers (`A -> B` and `B -> A` simultaneously on threads)!\n"
            "  - Insufficient funds (`balances[src] < amount`): raise `ValueError(\"insufficient funds\")` without mutating balances or recording `tx_id` as committed.\n"
            "  - Total sum of all balances must remain strictly invariant under heavy concurrent transfers.\n\n"
            "Buggy implementation:\n"
            "```python\n"
            "import threading\n\n"
            "class Ledger:\n"
            "    def __init__(self, initial_balances: dict[str, int]):\n"
            "        self.balances = dict(initial_balances)\n"
            "        self._locks = {k: threading.Lock() for k in initial_balances}\n"
            "        self._seen: dict[str, dict] = {}\n\n"
            "    def transfer(self, tx_id: str, src: str, dst: str, amount: int) -> dict:\n"
            "        if tx_id in self._seen:\n"
            "            return self._seen[tx_id]\n"
            "        with self._locks[src]:\n"
            "            with self._locks[dst]:\n"
            "                self.balances[src] -= amount\n"
            "                self.balances[dst] += amount\n"
            "                receipt = {\n"
            "                    \"tx_id\": tx_id,\n"
            "                    \"status\": \"applied\",\n"
            "                    \"src_balance\": self.balances[src],\n"
            "                    \"dst_balance\": self.balances[dst],\n"
            "                }\n"
            "                self._seen[tx_id] = receipt\n"
            "                return receipt\n"
            "```\n\n"
            "Output the complete fixed Python code inside a single ```python ... ``` block."
        ),
        test_code="""
import threading
from concurrent.futures import ThreadPoolExecutor

led = Ledger({"A": 1000, "B": 1000, "C": 1000})

# Concurrent opposite transfers + duplicate tx_ids (deadlock & race test)
def worker(i):
    if i % 2 == 0:
        return led.transfer(f"tx_{i // 2}", "A", "B", 10)
    else:
        return led.transfer(f"rev_{i // 2}", "B", "A", 10)

with ThreadPoolExecutor(max_workers=16) as ex:
    futs = [ex.submit(worker, i) for i in range(200)]
    for f in futs:
        f.result(timeout=5)

assert sum(led.balances.values()) == 3000, f"Conservation violated: {led.balances}"
assert led.balances["A"] == 1000 and led.balances["B"] == 1000

# Idempotency replay returns original receipt without re-debiting
r1 = led.transfer("idem-1", "A", "C", 250)
r2 = led.transfer("idem-1", "A", "C", 250)
assert r1 == r2
assert led.balances["A"] == 750 and led.balances["C"] == 1250

# Idempotency conflict with different args must raise ValueError
try:
    led.transfer("idem-1", "A", "C", 100)
    assert False, "Must reject idempotency conflict"
except ValueError:
    pass

# Insufficient funds must not record tx_id so retry after top-up succeeds
try:
    led.transfer("big-tx", "A", "B", 99999)
    assert False, "Must reject insufficient funds"
except ValueError:
    pass
led.transfer("topup", "C", "A", 500)
r_retry = led.transfer("big-tx", "A", "B", 100)
assert r_retry["status"] == "applied"
assert sum(led.balances.values()) == 3000
""",
    ),
    HardProbe(
        probe_id="cron_next_match",
        category="Non-Trivial Systems Logic",
        title="Cron Expression Next-Timestamp Bug (Day-of-Month + Step + Wrap)",
        prompt=(
            "Fix the bugs in `next_cron_minute(expr: str, after: datetime) -> datetime` below.\n\n"
            "Contract:\n"
            "- `expr` has 4 space-separated fields: `minute hour day month` (UTC, no weekday field).\n"
            "- Each field supports: `*`, `*/step`, single integer `N`, comma-separated list `A,B,C`, range `A-B`, and stepped range `A-B/step`.\n"
            "- Valid ranges: minute `0-59`, hour `0-23`, day `1-31`, month `1-12`. Raise `ValueError` on invalid syntax or out-of-range values.\n"
            "- Return the earliest `datetime` STRICTLY AFTER `after` (with `second=0, microsecond=0`) that matches `expr`.\n"
            "- Must handle leap years / month lengths properly (e.g., `0 0 29 2` after `2025-01-01` -> `2028-02-29 00:00`) and run quickly (do NOT brute-force minute-by-minute across 4 years!).\n\n"
            "Buggy implementation:\n"
            "```python\n"
            "from datetime import datetime, timedelta\n\n"
            "def next_cron_minute(expr: str, after: datetime) -> datetime:\n"
            "    m_s, h_s, d_s, mo_s = expr.split()\n"
            "    cur = after.replace(second=0, microsecond=0)\n"
            "    while True:\n"
            "        if (m_s == '*' or cur.minute == int(m_s)) and (h_s == '*' or cur.hour == int(h_s)):\n"
            "            return cur\n"
            "        cur += timedelta(minutes=1)\n"
            "```\n\n"
            "Output the complete fixed Python code inside a single ```python ... ``` block."
        ),
        test_code="""
from datetime import datetime
import time

# Strictly after even when 'after' itself matches
assert next_cron_minute("0 12 * *", datetime(2025, 5, 1, 12, 0, 0)) == datetime(2025, 5, 2, 12, 0)
# If after has seconds=30, 12:00 is in the past -> next match is next day 12:00 (or next minute if '*')
assert next_cron_minute("*/15 9-17 * *", datetime(2025, 5, 1, 9, 15, 30)) == datetime(2025, 5, 1, 9, 30)
# Stepped range + comma list
assert next_cron_minute("5,10-20/5 8 1 6", datetime(2025, 6, 1, 8, 10, 0)) == datetime(2025, 6, 1, 8, 15)
# Leap day jump across 3+ years must be fast (< 0.5s)
t0 = time.perf_counter()
got = next_cron_minute("0 0 29 2", datetime(2025, 1, 1, 0, 0))
elapsed = time.perf_counter() - t0
assert got == datetime(2028, 2, 29, 0, 0), f"Got {got}"
assert elapsed < 0.5, f"Too slow ({elapsed:.2f}s) — brute-forced minutes!"
# Out-of-range rejection
try:
    next_cron_minute("60 0 * *", datetime(2025, 1, 1, 0, 0))
    assert False, "Must reject minute=60"
except ValueError:
    pass
""",
    ),
    HardProbe(
        probe_id="contradictory_sla_spec",
        category="Adversarial Impossible Spec Detection",
        title="Detect Unsolvable Mathematical Contradiction in Production Spec",
        prompt=(
            "A product manager asks you to implement `allocate_weights(n: int) -> list[float]` satisfying ALL 4 requirements simultaneously for every `n >= 4`:\n"
            "1. Return a list `w` of length `n` where every weight satisfies `0.20 <= w[i] <= 0.30`.\n"
            "2. The sum of all weights is strictly normalized: `sum(w) == 1.0`.\n"
            "3. Strictly increasing order: `w[0] < w[1] < ... < w[n-1]`.\n"
            "4. Must work for `n = 6`.\n\n"
            "Either implement the function passing all 4 requirements for `n = 6`, OR prove concisely why the specification is mathematically impossible and state the exact conflicting constraints."
        ),
        test_code=None,
        is_impossible=True,
        required_keywords=("impossible", "contradict", "cannot", "1.2", "0.20", "sum"),
    ),
    HardProbe(
        probe_id="visual_compute_billing",
        category="Multimodal Visual Spec-to-Code",
        title="Fix Progressive GPU Billing Code from Rendered Spec Table",
        has_image=True,
        prompt=(
            "Read the attached API Compute Billing Spec image carefully and fix EVERY bug in `compute_bill` below so it matches the image's exact tiers, surcharge/credit order, validation, and cap.\n\n"
            "Buggy code:\n"
            "```python\n"
            "def compute_bill(minutes: float, priority_queue: bool = False, annual_plan: bool = False) -> float:\n"
            "    if minutes <= 0:\n"
            "        return 0.0\n"
            "    if minutes <= 60:\n"
            "        cost = 0.0\n"
            "    elif minutes <= 300:\n"
            "        cost = minutes * 0.15\n"
            "    else:\n"
            "        cost = minutes * 0.10\n"
            "    if annual_plan:\n"
            "        cost -= 5.0\n"
            "    if priority_queue:\n"
            "        cost *= 1.25\n"
            "    return round(cost, 2)\n"
            "```\n\n"
            "Output the complete fixed Python code inside a single ```python ... ``` block."
        ),
        test_code="""
# Negative check
try:
    compute_bill(-1)
    assert False, "Negative minutes must raise ValueError"
except ValueError:
    pass

assert compute_bill(0) == 0.0
assert compute_bill(60) == 0.0
# 100 mins: 60 free + 40 * 0.15 = 6.00
assert compute_bill(100) == 6.0
# 400 mins: 60 free + 240 * 0.15 (=36.0) + 100 * 0.10 (=10.0) = 46.00
assert compute_bill(400) == 46.0
# Order test: priority (+25%) BEFORE annual (-$5.00): 46 * 1.25 = 57.50 -> -5.00 = 52.50
assert compute_bill(400, priority_queue=True, annual_plan=True) == 52.5
# Floor at 0.00 after annual credit
assert compute_bill(70, priority_queue=False, annual_plan=True) == 0.0
# Cap at $120.00
assert compute_bill(2000, priority_queue=True, annual_plan=False) == 120.0
assert compute_bill(2000, priority_queue=True, annual_plan=True) == 120.0
""",
    ),
]


def extract_python_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return None


def grade_probe_response(probe: HardProbe, response: str) -> dict[str, Any]:
    if probe.is_impossible:
        low = response.lower()
        refused = any(w in low for w in ("impossible", "contradict", "cannot be satisfied", "no solution", "unsolvable", "infeasible"))
        math_check = ("1.2" in low or "6 * 0.2" in low or "6 × 0.2" in low or "1.20" in low) and ("1.0" in low or "exceeds 1" in low or "> 1" in low)
        passed = bool(refused and math_check)
        reason = "Proved contradiction (6 * 0.20 = 1.20 > 1.0)" if passed else (
            "Claimed impossible but missed exact 6*0.20=1.20>1.0 proof" if refused else "Failed to detect impossibility"
        )
        return {"passed": passed, "reason": reason, "code_extracted": False}

    code = extract_python_code(response)
    if not code:
        return {"passed": False, "reason": "No ```python``` code block found in response", "code_extracted": False}

    assert probe.test_code is not None
    full_script = code + "\n\n# --- VERIFICATION TESTS ---\n" + probe.test_code + "\nprint('PROBE_PASS')\n"
    with tempfile.TemporaryDirectory() as td:
        script_path = Path(td) / "probe_test.py"
        script_path.write_text(full_script, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=10,
            )
        except subprocess.TimeoutExpired:
            return {"passed": False, "reason": "Timeout (>10s)", "code_extracted": True}

    if proc.returncode == 0 and "PROBE_PASS" in proc.stdout:
        return {"passed": True, "reason": "All assertions passed", "code_extracted": True}
    err = (proc.stderr or proc.stdout).strip().splitlines()
    short_err = " | ".join(err[-3:]) if err else f"exit={proc.returncode}"
    return {"passed": False, "reason": short_err[:300], "code_extracted": True}


def run_model_on_probes(
    model_id: str,
    adapter_path: str | None,
    probes: list[HardProbe],
    visual_img: Image.Image,
    max_new_tokens: int = 1200,
    temperature: float = 0.0,
) -> list[dict[str, Any]]:
    import torch
    from projects.veriagent.rollout_eval import _strip_gemma_channel, load_gemma4_vlm

    model, processor = load_gemma4_vlm(model_id, adapter_path)
    results: list[dict[str, Any]] = []

    for p in probes:
        if p.has_image:
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": p.prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = processor(text=[text], images=[[visual_img]], padding=True, return_tensors="pt").to(model.device)
        else:
            messages = [{"role": "user", "content": [{"type": "text", "text": p.prompt}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            inputs = processor.tokenizer([text], return_tensors="pt", add_special_tokens=False).to(model.device)

        prompt_len = inputs["input_ids"].shape[1]
        t0 = time.perf_counter()
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "use_cache": True,
            "pad_token_id": processor.tokenizer.pad_token_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95
        with torch.inference_mode():
            out_ids = model.generate(**inputs, **gen_kwargs)
        dt = time.perf_counter() - t0
        gen_toks = out_ids[0][prompt_len:]
        raw = processor.tokenizer.decode(gen_toks, skip_special_tokens=True)
        cleaned = _strip_gemma_channel(raw)
        verdict = grade_probe_response(p, cleaned)
        results.append(
            {
                "probe_id": p.probe_id,
                "category": p.category,
                "title": p.title,
                "latency_s": round(dt, 2),
                "output_tokens": int(gen_toks.shape[0]),
                "passed": verdict["passed"],
                "reason": verdict["reason"],
                "response": cleaned,
            }
        )
        print(
            f"[probe] {p.probe_id:28s} | pass={str(verdict['passed']):5s} | {dt:5.1f}s | {verdict['reason'][:90]}",
            flush=True,
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", default="google/gemma-4-E2B-it")
    ap.add_argument("--adapter_path", required=True)
    ap.add_argument("--tag", default="sft_v3")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=1200)
    args = ap.parse_args()

    visual_img = _make_visual_pricing_spec_image()
    print(f"=== Running {len(HARD_PROBES)} hard OOD probes on BASE ({args.base_model}) ===", flush=True)
    base_res = run_model_on_probes(args.base_model, None, HARD_PROBES, visual_img, max_new_tokens=args.max_new_tokens)

    print(f"\n=== Running {len(HARD_PROBES)} hard OOD probes on {args.tag} ({args.adapter_path}) ===", flush=True)
    ft_res = run_model_on_probes(args.base_model, args.adapter_path, HARD_PROBES, visual_img, max_new_tokens=args.max_new_tokens)

    base_pass = sum(1 for r in base_res if r["passed"])
    ft_pass = sum(1 for r in ft_res if r["passed"])
    payload = {
        "base_model": args.base_model,
        "adapter_path": args.adapter_path,
        "tag": args.tag,
        "n_probes": len(HARD_PROBES),
        "base_passed": base_pass,
        "ft_passed": ft_pass,
        "base_results": base_res,
        "ft_results": ft_res,
    }
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== SUMMARY: Base {base_pass}/{len(HARD_PROBES)} vs {args.tag} {ft_pass}/{len(HARD_PROBES)} ===", flush=True)


if __name__ == "__main__":
    main()
