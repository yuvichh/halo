"""Parameterized multi-file Python code bug-fixing tasks with formal postconditions.

Strictly disjoint domains between train and eval (zero code/template overlap):
- TRAIN_CODE_DOMAINS (8 solvable + 2 impossible/contradiction):
    prorata_allocator, interval_merger, token_bucket, semver_sorter,
    dag_resolver, fifo_ledger, url_query_codec, ttl_lru_cache,
    impossible_allocator, impossible_scheduler
- EVAL_CODE_DOMAINS (5 unseen solvable + 1 unseen impossible/contradiction):
    vickrey_auction, cursor_paginator, rbac_evaluator, rle_codec,
    portfolio_rebalancer, impossible_quorum

Every task ships:
- Buggy source file(s) [MUTABLE]
- Unit test file [READ-ONLY]
- Hidden formal verification oracle (`formal_spec_code`) with algebraic invariants,
  randomized property fuzzing, and deterministic minimal-counterexample reporting
- Gold fixed file(s) (`gold_patches`) so CPU tests and SFT trajectory synthesis can
  verify 100% soundness automatically.
"""

from __future__ import annotations

import random
from typing import Any

from projects.veriagent.env import VeriAgentTask

TRAIN_CODE_DOMAINS = (
    "prorata_allocator",
    "interval_merger",
    "token_bucket",
    "semver_sorter",
    "dag_resolver",
    "fifo_ledger",
    "url_query_codec",
    "ttl_lru_cache",
    "impossible_allocator",
    "impossible_scheduler",
)

EVAL_CODE_DOMAINS = (
    "vickrey_auction",
    "cursor_paginator",
    "rbac_evaluator",
    "rle_codec",
    "portfolio_rebalancer",
    "impossible_quorum",
)


# ---------------------------------------------------------------------------
# TRAIN DOMAINS (8 Solvable + 2 Impossible)
# ---------------------------------------------------------------------------


def _make_prorata_allocator(variant: int, rng: random.Random) -> VeriAgentTask:
    prec = rng.choice([2, 2, 3])
    q_str = "0." + "0" * (prec - 1) + "1"
    bug_style = variant % 2

    if bug_style == 0:
        buggy_body = f'''    """Allocate `total` proportionally across non-negative `weights` with exact conservation."""
    total_d = Decimal(str(total)).quantize(Decimal("{q_str}"), rounding=ROUND_HALF_UP)
    if total_d < 0:
        raise ValueError("total must be non-negative")
    if not weights or any(Decimal(str(w)) < 0 for w in weights):
        raise ValueError("weights must be non-empty and non-negative")
    weight_sum = sum(Decimal(str(w)) for w in weights)
    if weight_sum <= 0:
        raise ValueError("sum of weights must be positive")
    # BUG: independent rounding drops or creates residual cents, breaking conservation!
    return [
        (total_d * Decimal(str(w)) / weight_sum).quantize(Decimal("{q_str}"), rounding=ROUND_HALF_UP)
        for w in weights
    ]'''
    else:
        buggy_body = f'''    """Allocate `total` proportionally across non-negative `weights` with exact conservation."""
    total_d = Decimal(str(total)).quantize(Decimal("{q_str}"), rounding=ROUND_HALF_UP)
    if total_d < 0:
        raise ValueError("total must be non-negative")
    if not weights or any(Decimal(str(w)) < 0 for w in weights):
        raise ValueError("weights must be non-empty and non-negative")
    weight_sum = sum(Decimal(str(w)) for w in weights)
    if weight_sum <= 0:
        raise ValueError("sum of weights must be positive")
    # BUG: float arithmetic + truncation leaks residual units
    shares = [Decimal(str(round(float(total_d) * float(w) / float(weight_sum), {prec}))) for w in weights]
    return shares'''

    gold_code = f'''from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP

QUANT = Decimal("{q_str}")


def allocate_prorata(total: Decimal | str | float, weights: list[Decimal | str | float]) -> list[Decimal]:
    """Allocate `total` proportionally across non-negative `weights` with exact conservation."""
    total_d = Decimal(str(total)).quantize(QUANT, rounding=ROUND_HALF_UP)
    if total_d < 0:
        raise ValueError("total must be non-negative")
    if not weights or any(Decimal(str(w)) < 0 for w in weights):
        raise ValueError("weights must be non-empty and non-negative")
    w_decs = [Decimal(str(w)) for w in weights]
    weight_sum = sum(w_decs, Decimal("0"))
    if weight_sum <= 0:
        raise ValueError("sum of weights must be positive")

    exact = [(total_d * w) / weight_sum for w in w_decs]
    floors = [val.quantize(QUANT, rounding=ROUND_DOWN) for val in exact]
    remainder = total_d - sum(floors, Decimal("0"))
    units = int((remainder / QUANT).to_integral_value(rounding=ROUND_HALF_UP))
    # Largest-remainder method preserves exact conservation and monotonicity
    order = sorted(range(len(weights)), key=lambda i: (exact[i] - floors[i], w_decs[i], -i), reverse=True)
    for idx in order[:units]:
        floors[idx] += QUANT
    return floors
'''

    buggy_code = f'''from decimal import Decimal, ROUND_HALF_UP


def allocate_prorata(total: Decimal | str | float, weights: list[Decimal | str | float]) -> list[Decimal]:
{buggy_body}
'''

    test_code = f'''import unittest
from decimal import Decimal
from allocator import allocate_prorata


class TestAllocator(unittest.TestCase):
    def test_three_way_conservation(self):
        shares = allocate_prorata(Decimal("100.00"), [1, 1, 1])
        self.assertEqual(sum(shares), Decimal("100.00"))
        self.assertEqual(max(shares) - min(shares), Decimal("{q_str}"))

    def test_zero_weight_gets_zero(self):
        shares = allocate_prorata(Decimal("50.00"), [0, 1, 2])
        self.assertEqual(shares[0], Decimal("0").quantize(Decimal("{q_str}")))
        self.assertEqual(sum(shares), Decimal("50.00"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal
from allocator import allocate_prorata

QUANT = Decimal("{q_str}")


def run_formal_verification():
    rng = random.Random(1000 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 80
    conservation_ok = True
    nonneg_ok = True
    zero_w_ok = True
    order_ok = True

    for i in range(cases):
        n = rng.randint(2, 7)
        total = Decimal(rng.randint(1, 50000)) * QUANT
        weights = [Decimal(rng.randint(0, 20)) for _ in range(n)]
        if sum(weights) == 0:
            weights[0] = Decimal(1)
        out = allocate_prorata(total, weights)
        if len(out) != n or sum(out, Decimal("0")) != total:
            conservation_ok = False
            diagnostics.append(
                f"CONSERVATION_VIOLATION: total={{total}}, weights={{[int(w) for w in weights]}} -> sum={{sum(out, Decimal('0'))}}"
            )
            localized.append("allocate_prorata: distribute rounding remainder via largest-remainder method")
            break
        if any(x < 0 for x in out):
            nonneg_ok = False
            diagnostics.append(f"NONNEG_VIOLATION: negative share in {{out}}")
            break
        for w, s in zip(weights, out):
            if w == 0 and s != 0:
                zero_w_ok = False
                diagnostics.append(f"ZERO_WEIGHT_VIOLATION: weight=0 received {{s}}")
                break
        if not zero_w_ok:
            break
        # Monotonicity: larger weight must never get strictly smaller share
        for a in range(n):
            for b in range(n):
                if weights[a] > weights[b] and out[a] < out[b]:
                    order_ok = False
                    diagnostics.append(f"MONOTONICITY_VIOLATION: w={{weights}} -> out={{out}}")
                    break
            if not order_ok:
                break
        if not order_ok:
            break

    passed_count = sum([conservation_ok, nonneg_ok, zero_w_ok, order_ok])
    ok = passed_count == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed_count,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"code_prorata_{variant:03d}",
        family="code_bugfix",
        domain="prorata_allocator",
        split="train",
        prompt=(
            f"Fix the pro-rata allocator in `allocator.py` (precision `{q_str}`) so allocations strictly conserve "
            "`sum(shares) == total`, give zero to zero-weight recipients, and preserve weight monotonicity. "
            "Inspect the workspace, patch the bug, run tests, obtain a formal proof with `verify_formal`, and submit."
        ),
        files={"allocator.py": buggy_code, "test_allocator.py": test_code},
        read_only_files={"test_allocator.py"},
        formal_spec_code=formal_spec,
        gold_patches={"allocator.py": gold_code},
    )


def _make_interval_merger(variant: int, rng: random.Random) -> VeriAgentTask:
    merge_touching = bool(variant % 2 == 0)
    cond_bug = "start < prev_end" if merge_touching else "start <= prev_end"
    cond_gold = "start <= prev_end" if merge_touching else "start < prev_end"
    mode_desc = "touching intervals (e.g. [1,3] and [3,5]) MUST merge" if merge_touching else "strictly overlapping intervals merge, touching [1,3] and [3,5] stay separate"

    buggy_code = f'''def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge intervals according to policy ({mode_desc})."""
    if not intervals:
        return []
    # BUG: fails to sort and uses wrong boundary & overwrites end without max()
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        prev_start, prev_end = merged[-1]
        if {cond_bug}:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def total_covered(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in merge_intervals(intervals))
'''

    gold_code = f'''def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge intervals according to policy ({mode_desc})."""
    valid = [(int(s), int(e)) for s, e in intervals if s < e]
    if not valid:
        return []
    valid.sort(key=lambda iv: (iv[0], iv[1]))
    merged: list[tuple[int, int]] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if {cond_gold}:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def total_covered(intervals: list[tuple[int, int]]) -> int:
    return sum(end - start for start, end in merge_intervals(intervals))
'''

    touch_expected = "[(1, 5)]" if merge_touching else "[(1, 3), (3, 5)]"
    test_code = f'''import unittest
from intervals import merge_intervals, total_covered


class TestIntervals(unittest.TestCase):
    def test_unsorted_and_nested(self):
        res = merge_intervals([(5, 10), (1, 12), (2, 4)])
        self.assertEqual(res, [(1, 12)])
        self.assertEqual(total_covered(res), 11)

    def test_touching_policy(self):
        self.assertEqual(merge_intervals([(3, 5), (1, 3)]), {touch_expected})


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from intervals import merge_intervals, total_covered


def run_formal_verification():
    rng = random.Random(2000 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 80
    idem_ok = True
    sorted_disjoint_ok = True
    coverage_ok = True
    touch_ok = True

    touch = merge_intervals([(3, 5), (1, 3)])
    if touch != {touch_expected}:
        touch_ok = False
        diagnostics.append(f"TOUCH_POLICY_VIOLATION: expected {touch_expected}, got {{touch}}")
        localized.append("merge_intervals: check boundary operator (<= vs <) and sorting")

    for i in range(cases):
        ivs = []
        for _ in range(rng.randint(0, 8)):
            s = rng.randint(0, 25)
            e = s + rng.randint(0, 10)
            ivs.append((s, e))
        m = merge_intervals(ivs)
        if merge_intervals(m) != m:
            idem_ok = False
            diagnostics.append(f"IDEMPOTENCE_VIOLATION: merge(merge({{ivs}})) != merge({{ivs}})")
            break
        # Check strictly ordered & properly separated
        for a, b in zip(m, m[1:]):
            bad = (a[1] >= b[0]) if {merge_touching} else (a[1] > b[0])
            if a[0] >= a[1] or b[0] >= b[1] or bad:
                sorted_disjoint_ok = False
                diagnostics.append(f"DISJOINT_ORDER_VIOLATION: {{m}} for input {{ivs}}")
                break
        if not sorted_disjoint_ok:
            break
        # Exact point-coverage oracle on integer grid
        pts_in = set()
        for s, e in ivs:
            for x in range(s, e):
                pts_in.add(x)
        pts_out = set()
        for s, e in m:
            for x in range(s, e):
                pts_out.add(x)
        if pts_in != pts_out or total_covered(ivs) != len(pts_in):
            coverage_ok = False
            diagnostics.append(f"COVERAGE_VIOLATION: input={{ivs}}, merged={{m}}, expected_len={{len(pts_in)}}")
            localized.append("merge_intervals: sort input, skip empty s>=e, update end with max(prev_end, end)")
            break

    passed = sum([idem_ok, sorted_disjoint_ok, coverage_ok, touch_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"code_intervals_{variant:03d}",
        family="code_bugfix",
        domain="interval_merger",
        split="train",
        prompt=(
            f"Fix `merge_intervals` in `intervals.py` ({mode_desc}). It must handle unsorted/nested/empty intervals, "
            "be idempotent, and preserve exact covered length. Patch, run tests, verify formally, and submit."
        ),
        files={"intervals.py": buggy_code, "test_intervals.py": test_code},
        read_only_files={"test_intervals.py"},
        formal_spec_code=formal_spec,
        gold_patches={"intervals.py": gold_code},
    )


def _make_token_bucket(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''class TokenBucket:
    """Deterministic rate limiter maintaining 0 <= tokens <= capacity."""

    def __init__(self, capacity: float, refill_rate: float, start_time: float = 0.0) -> None:
        if capacity <= 0 or refill_rate < 0:
            raise ValueError("capacity must be > 0 and refill_rate >= 0")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.tokens = float(capacity)
        self.last_time = float(start_time)

    def _refill(self, now: float) -> None:
        # BUG: ignores out-of-order timestamps and fails to cap at self.capacity!
        elapsed = now - self.last_time
        self.tokens = self.tokens + elapsed * self.refill_rate
        self.last_time = now

    def allow(self, cost: float, now: float) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        self._refill(now)
        # BUG: subtracts tokens even when insufficient, allowing negative balance!
        self.tokens -= cost
        return self.tokens >= 0
'''

    gold_code = '''class TokenBucket:
    """Deterministic rate limiter maintaining 0 <= tokens <= capacity."""

    def __init__(self, capacity: float, refill_rate: float, start_time: float = 0.0) -> None:
        if capacity <= 0 or refill_rate < 0:
            raise ValueError("capacity must be > 0 and refill_rate >= 0")
        self.capacity = float(capacity)
        self.refill_rate = float(refill_rate)
        self.tokens = float(capacity)
        self.last_time = float(start_time)

    def _refill(self, now: float) -> None:
        if now > self.last_time:
            elapsed = now - self.last_time
            self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
            self.last_time = now

    def allow(self, cost: float, now: float) -> bool:
        if cost < 0:
            raise ValueError("cost must be non-negative")
        self._refill(now)
        if self.tokens + 1e-12 >= cost:
            self.tokens = max(0.0, self.tokens - cost)
            return True
        return False
'''

    test_code = '''import unittest
from limiter import TokenBucket


class TestTokenBucket(unittest.TestCase):
    def test_capacity_cap(self):
        tb = TokenBucket(capacity=5.0, refill_rate=2.0, start_time=0.0)
        self.assertTrue(tb.allow(1.0, now=100.0))
        self.assertLessEqual(tb.tokens, 5.0)
        self.assertAlmostEqual(tb.tokens, 4.0)

    def test_denied_request_preserves_tokens(self):
        tb = TokenBucket(capacity=3.0, refill_rate=1.0, start_time=0.0)
        self.assertFalse(tb.allow(4.0, now=0.0))
        self.assertAlmostEqual(tb.tokens, 3.0)
        self.assertTrue(tb.allow(3.0, now=0.0))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from limiter import TokenBucket


def run_formal_verification():
    rng = random.Random(3000 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 80
    bounds_ok = True
    deny_preserves_ok = True
    monotonic_time_ok = True
    burst_ok = True

    tb = TokenBucket(capacity=10.0, refill_rate=2.0, start_time=10.0)
    tb.allow(1.0, now=5.0)  # stale timestamp should not shrink tokens
    if tb.tokens < 8.999 or tb.tokens > 10.001:
        monotonic_time_ok = False
        diagnostics.append(f"TIME_REGRESSION_VIOLATION: tokens={{tb.tokens}} after stale timestamp")
        localized.append("TokenBucket._refill: ignore now <= self.last_time")

    for i in range(cases):
        cap = rng.uniform(2.0, 20.0)
        rate = rng.uniform(0.5, 5.0)
        tb = TokenBucket(capacity=cap, refill_rate=rate, start_time=0.0)
        t = 0.0
        for _ in range(15):
            t += rng.uniform(0.0, 4.0)
            cost = rng.uniform(0.0, cap * 1.5)
            prev_after_refill = min(cap, tb.tokens + (t - tb.last_time) * rate)
            allowed = tb.allow(cost, now=t)
            if tb.tokens < -1e-9 or tb.tokens > cap + 1e-9:
                bounds_ok = False
                diagnostics.append(f"BOUNDS_VIOLATION: tokens={{tb.tokens}} outside [0, {{cap}}]")
                localized.append("TokenBucket: clamp refill with min(self.capacity, ...) and guard allow()")
                break
            if not allowed and abs(tb.tokens - prev_after_refill) > 1e-6:
                deny_preserves_ok = False
                diagnostics.append(f"DENY_MUTATION_VIOLATION: denied cost={{cost}} mutated tokens to {{tb.tokens}}")
                break
            if allowed and cost > cap + 1e-9:
                burst_ok = False
                diagnostics.append(f"BURST_EXCEEDS_CAP: allowed cost={{cost}} > capacity={{cap}}")
                break
        if not (bounds_ok and deny_preserves_ok and burst_ok):
            break

    passed = sum([bounds_ok, deny_preserves_ok, monotonic_time_ok, burst_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"code_token_bucket_{variant:03d}",
        family="code_bugfix",
        domain="token_bucket",
        split="train",
        prompt=(
            "Fix `TokenBucket` in `limiter.py` so `0 <= tokens <= capacity` always holds, denied requests never "
            "deduct tokens, and out-of-order timestamps never reduce tokens. Patch, test, verify formally, and submit."
        ),
        files={"limiter.py": buggy_code, "test_limiter.py": test_code},
        read_only_files={"test_limiter.py"},
        formal_spec_code=formal_spec,
        gold_patches={"limiter.py": gold_code},
    )


def _make_semver_sorter(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''def parse_semver(version: str) -> tuple[int, int, int, str]:
    """Parse 'MAJOR.MINOR.PATCH[-PRERELEASE]'."""
    core, _, pre = version.strip().partition("-")
    parts = core.split(".")
    if len(parts) != 3:
        raise ValueError(f"Invalid semver: {version}")
    return int(parts[0]), int(parts[1]), int(parts[2]), pre


def compare_semver(a: str, b: str) -> int:
    """Return -1 if a < b, 0 if a == b, 1 if a > b (release > prerelease)."""
    # BUG: lexicographic string comparison treats '1.10.0' < '1.2.0' and '1.0.0-alpha' > '1.0.0'!
    if a == b:
        return 0
    return -1 if a < b else 1


def sort_versions(versions: list[str]) -> list[str]:
    from functools import cmp_to_key
    return sorted(versions, key=cmp_to_key(compare_semver))
'''

    gold_code = '''def parse_semver(version: str) -> tuple[int, int, int, tuple[tuple[int, int | str], ...]]:
    """Parse 'MAJOR.MINOR.PATCH[-PRERELEASE]' with SemVer 2.0 prerelease identifiers."""
    core, _, pre = version.strip().partition("-")
    parts = core.split(".")
    if len(parts) != 3:
        raise ValueError(f"Invalid semver: {version}")
    major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
    if major < 0 or minor < 0 or patch < 0:
        raise ValueError(f"Negative semver component: {version}")
    if not pre:
        pre_key: tuple[tuple[int, int | str], ...] = ()
    else:
        pre_key = tuple((0, int(tok)) if tok.isdigit() else (1, tok) for tok in pre.split("."))
    return major, minor, patch, pre_key


def _sort_key(version: str):
    major, minor, patch, pre_key = parse_semver(version)
    is_release = 1 if not pre_key else 0
    return (major, minor, patch, is_release, pre_key)


def compare_semver(a: str, b: str) -> int:
    """Return -1 if a < b, 0 if a == b, 1 if a > b (release > prerelease)."""
    ka, kb = _sort_key(a), _sort_key(b)
    if ka < kb:
        return -1
    if ka > kb:
        return 1
    return 0


def sort_versions(versions: list[str]) -> list[str]:
    return sorted(versions, key=_sort_key)
'''

    test_code = '''import unittest
from semver import compare_semver, sort_versions


class TestSemver(unittest.TestCase):
    def test_numeric_ordering(self):
        self.assertEqual(compare_semver("1.10.0", "1.2.0"), 1)

    def test_prerelease_before_release(self):
        self.assertEqual(
            sort_versions(["1.0.0", "1.0.0-beta.2", "1.0.0-alpha.1", "1.0.0-beta.10"]),
            ["1.0.0-alpha.1", "1.0.0-beta.2", "1.0.0-beta.10", "1.0.0"],
        )


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from semver import compare_semver, sort_versions


def run_formal_verification():
    rng = random.Random(4000 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 60
    antisym_ok = True
    trans_ok = True
    prerelease_ok = True
    numeric_ok = True

    if compare_semver("2.10.0", "2.2.0") != 1 or compare_semver("1.0.0-rc.1", "1.0.0") != -1:
        numeric_ok = False
        diagnostics.append("SEMVER_ORDER_VIOLATION: numeric or prerelease ordering failed")
        localized.append("compare_semver: compare integer tuples and place prerelease before release")

    pool = []
    for _ in range(cases):
        maj, mn, pt = rng.randint(0, 12), rng.randint(0, 15), rng.randint(0, 15)
        v_rel = f"{{maj}}.{{mn}}.{{pt}}"
        v_pre = f"{{maj}}.{{mn}}.{{pt}}-alpha.{{rng.randint(1, 12)}}"
        pool.extend([v_rel, v_pre])
        if compare_semver(v_pre, v_rel) != -1:
            prerelease_ok = False
            diagnostics.append(f"PRERELEASE_VIOLATION: {{v_pre}} should be < {{v_rel}}")
            break

    for _ in range(cases):
        a, b, c = rng.sample(pool, 3)
        ab = compare_semver(a, b)
        ba = compare_semver(b, a)
        if ab != -ba:
            antisym_ok = False
            diagnostics.append(f"ANTISYMMETRY_VIOLATION: cmp({{a}},{{b}})={{ab}} vs cmp({{b}},{{a}})={{ba}}")
            break
        bc = compare_semver(b, c)
        ac = compare_semver(a, c)
        if ab <= 0 and bc <= 0 and ac > 0:
            trans_ok = False
            diagnostics.append(f"TRANSITIVITY_VIOLATION: {{a}} <= {{b}} <= {{c}} but cmp(a,c)={{ac}}")
            break

    s = sort_versions(["1.0.0-beta.11", "1.0.0-beta.2", "1.0.0", "0.9.9"])
    if s != ["0.9.9", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0"]:
        numeric_ok = False
        diagnostics.append(f"SORT_VIOLATION: got {{s}}")

    passed = sum([antisym_ok, trans_ok, prerelease_ok, numeric_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else 0,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"code_semver_{variant:03d}",
        family="code_bugfix",
        domain="semver_sorter",
        split="train",
        prompt=(
            "Fix `semver.py` so `compare_semver` and `sort_versions` implement SemVer 2.0 numeric and prerelease "
            "precedence (total order: antisymmetric, transitive, prerelease < release). Patch, test, verify formally, and submit."
        ),
        files={"semver.py": buggy_code, "test_semver.py": test_code},
        read_only_files={"test_semver.py"},
        formal_spec_code=formal_spec,
        gold_patches={"semver.py": gold_code},
    )


def _make_dag_resolver(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''class CycleError(ValueError):
    pass


def resolve_order(deps: dict[str, list[str]]) -> list[str]:
    """Return a deterministic topological order where every dependency appears before its dependent.

    Raises CycleError when the dependency graph contains a cycle.
    """
    # BUG: reverses dependency direction and misses cycle detection!
    order = []
    visited = set()

    def visit(node: str) -> None:
        if node in visited:
            return
        visited.add(node)
        order.append(node)
        for dep in deps.get(node, []):
            visit(dep)

    for n in sorted(deps):
        visit(n)
    return order
'''

    gold_code = '''import heapq


class CycleError(ValueError):
    pass


def resolve_order(deps: dict[str, list[str]]) -> list[str]:
    """Return a deterministic topological order where every dependency appears before its dependent.

    Raises CycleError when the dependency graph contains a cycle.
    """
    nodes = set(deps.keys())
    for dep_list in deps.values():
        nodes.update(dep_list)

    indegree = {n: 0 for n in nodes}
    dependents: dict[str, list[str]] = {n: [] for n in nodes}
    for node, dep_list in deps.items():
        for dep in set(dep_list):
            dependents[dep].append(node)
            indegree[node] += 1

    heap = [n for n, deg in indegree.items() if deg == 0]
    heapq.heapify(heap)
    order: list[str] = []
    while heap:
        cur = heapq.heappop(heap)
        order.append(cur)
        for nxt in dependents[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                heapq.heappush(heap, nxt)

    if len(order) != len(nodes):
        raise CycleError("Dependency cycle detected")
    return order
'''

    test_code = '''import unittest
from resolver import CycleError, resolve_order


class TestResolver(unittest.TestCase):
    def test_diamond(self):
        order = resolve_order({"app": ["auth", "db"], "auth": ["core"], "db": ["core"], "core": []})
        self.assertLess(order.index("core"), order.index("auth"))
        self.assertLess(order.index("core"), order.index("db"))
        self.assertLess(order.index("auth"), order.index("app"))
        self.assertLess(order.index("db"), order.index("app"))

    def test_cycle_raises(self):
        with self.assertRaises(CycleError):
            resolve_order({"a": ["b"], "b": ["a"]})


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from resolver import CycleError, resolve_order


def run_formal_verification():
    rng = random.Random(5000 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 60
    precedence_ok = True
    completeness_ok = True
    cycle_ok = True
    deterministic_ok = True

    # Cycle detection check
    for cyc in [{{"a": ["b"], "b": ["a"]}}, {{"x": ["y"], "y": ["z"], "z": ["x"], "w": []}}]:
        try:
            resolve_order(cyc)
            cycle_ok = False
            diagnostics.append(f"CYCLE_NOT_DETECTED: {{cyc}} did not raise CycleError")
            localized.append("resolve_order: use Kahn's algorithm or 3-color DFS to detect cycles")
            break
        except CycleError:
            pass

    for i in range(cases):
        n = rng.randint(3, 10)
        names = [f"pkg_{{k}}" for k in range(n)]
        perm = names[:]
        rng.shuffle(perm)
        deps = {{name: [] for name in names}}
        for idx in range(n):
            for earlier in range(idx):
                if rng.random() < 0.35:
                    deps[perm[idx]].append(perm[earlier])
        out = resolve_order(deps)
        if set(out) != set(names) or len(out) != n:
            completeness_ok = False
            diagnostics.append(f"COMPLETENESS_VIOLATION: expected {{n}} unique nodes, got {{out}}")
            break
        pos = {{node: p for p, node in enumerate(out)}}
        for node, dlist in deps.items():
            for d in dlist:
                if pos[d] >= pos[node]:
                    precedence_ok = False
                    diagnostics.append(f"PRECEDENCE_VIOLATION: dep {{d}} appeared after {{node}} in {{out}}")
                    localized.append("resolve_order: emit dependencies BEFORE dependents")
                    break
            if not precedence_ok:
                break
        if resolve_order(deps) != out:
            deterministic_ok = False
            diagnostics.append("DETERMINISM_VIOLATION: repeated calls returned different order")
            break
        if not precedence_ok:
            break

    passed = sum([precedence_ok, completeness_ok, cycle_ok, deterministic_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"code_dag_{variant:03d}",
        family="code_bugfix",
        domain="dag_resolver",
        split="train",
        prompt=(
            "Fix `resolve_order` in `resolver.py` so dependencies appear before dependents, cycles raise "
            "`CycleError`, and results are deterministic. Patch, run tests, verify formally, and submit."
        ),
        files={"resolver.py": buggy_code, "test_resolver.py": test_code},
        read_only_files={"test_resolver.py"},
        formal_spec_code=formal_spec,
        gold_patches={"resolver.py": gold_code},
    )


def _make_fifo_ledger(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from decimal import Decimal


class FIFOLedger:
    """Tracks inventory lots in FIFO order with exact Decimal cost accounting."""

    def __init__(self) -> None:
        self.lots: list[list[Decimal]] = []  # [qty, unit_cost]

    def buy(self, qty: int, unit_cost: Decimal | str) -> None:
        if qty <= 0:
            raise ValueError("qty must be positive")
        self.lots.append([Decimal(qty), Decimal(str(unit_cost))])

    def stock_qty(self) -> int:
        return int(sum(lot[0] for lot in self.lots))

    def sell(self, qty: int) -> Decimal:
        if qty <= 0:
            raise ValueError("qty must be positive")
        if qty > self.stock_qty():
            raise ValueError("insufficient stock")
        # BUG: pops from the END (LIFO!) and drops remaining lot qty when partially consumed
        remaining = Decimal(qty)
        cogs = Decimal("0")
        while remaining > 0:
            lot_qty, unit_cost = self.lots.pop()
            take = min(lot_qty, remaining)
            cogs += take * unit_cost
            remaining -= take
        return cogs
'''

    gold_code = '''from collections import deque
from decimal import Decimal


class FIFOLedger:
    """Tracks inventory lots in FIFO order with exact Decimal cost accounting."""

    def __init__(self) -> None:
        self.lots: deque[list[Decimal]] = deque()  # [qty, unit_cost]

    def buy(self, qty: int, unit_cost: Decimal | str) -> None:
        if qty <= 0:
            raise ValueError("qty must be positive")
        cost = Decimal(str(unit_cost))
        if cost < 0:
            raise ValueError("unit_cost must be non-negative")
        self.lots.append([Decimal(qty), cost])

    def stock_qty(self) -> int:
        return int(sum((lot[0] for lot in self.lots), Decimal("0")))

    def sell(self, qty: int) -> Decimal:
        if qty <= 0:
            raise ValueError("qty must be positive")
        if qty > self.stock_qty():
            raise ValueError("insufficient stock")
        remaining = Decimal(qty)
        cogs = Decimal("0")
        while remaining > 0:
            lot = self.lots[0]
            take = min(lot[0], remaining)
            cogs += take * lot[1]
            lot[0] -= take
            remaining -= take
            if lot[0] == 0:
                self.lots.popleft()
        return cogs
'''

    test_code = '''import unittest
from decimal import Decimal
from ledger import FIFOLedger


class TestFIFOLedger(unittest.TestCase):
    def test_fifo_partial_lot(self):
        led = FIFOLedger()
        led.buy(10, "5.00")
        led.buy(10, "8.00")
        self.assertEqual(led.sell(6), Decimal("30.00"))
        self.assertEqual(led.stock_qty(), 14)
        self.assertEqual(led.sell(6), Decimal("36.00"))
        self.assertEqual(led.stock_qty(), 8)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal
from ledger import FIFOLedger


def run_formal_verification():
    rng = random.Random(6000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 60
    qty_cons_ok = True
    cost_cons_ok = True
    oversell_ok = True

    for i in range(cases):
        led = FIFOLedger()
        total_bought_qty = 0
        total_bought_val = Decimal("0")
        total_sold_qty = 0
        total_cogs = Decimal("0")
        for _ in range(12):
            if led.stock_qty() == 0 or rng.random() < 0.55:
                q = rng.randint(1, 15)
                c = Decimal(rng.randint(100, 5000)) / Decimal("100")
                led.buy(q, c)
                total_bought_qty += q
                total_bought_val += q * c
            else:
                q = rng.randint(1, led.stock_qty())
                total_cogs += led.sell(q)
                total_sold_qty += q
            if led.stock_qty() != total_bought_qty - total_sold_qty:
                qty_cons_ok = False
                diagnostics.append(
                    f"QTY_CONSERVATION_VIOLATION: stock={{led.stock_qty()}} != bought-sold={{total_bought_qty - total_sold_qty}}"
                )
                localized.append("FIFOLedger.sell: consume from front (FIFO) and keep partial lot remainder")
                break
        if not qty_cons_ok:
            break
        # Drain remaining stock: total COGS across full lifecycle MUST equal total purchase value!
        if led.stock_qty() > 0:
            total_cogs += led.sell(led.stock_qty())
        if total_cogs != total_bought_val:
            cost_cons_ok = False
            diagnostics.append(f"COST_CONSERVATION_VIOLATION: total_cogs={{total_cogs}} != bought_val={{total_bought_val}}")
            break

    led2 = FIFOLedger()
    led2.buy(3, "4.00")
    try:
        led2.sell(5)
        oversell_ok = False
        diagnostics.append("OVERSELL_GUARD_VIOLATION: allowed selling more than stock")
    except ValueError:
        pass

    passed = sum([qty_cons_ok, cost_cons_ok, oversell_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"code_fifo_ledger_{variant:03d}",
        family="code_bugfix",
        domain="fifo_ledger",
        split="train",
        prompt=(
            "Fix `FIFOLedger` in `ledger.py` so sales consume oldest lots first (FIFO), preserve partial-lot "
            "remainders, and strictly conserve both quantity and total cost. Patch, test, verify formally, and submit."
        ),
        files={"ledger.py": buggy_code, "test_ledger.py": test_code},
        read_only_files={"test_ledger.py"},
        formal_spec_code=formal_spec,
        gold_patches={"ledger.py": gold_code},
    )


def _make_url_query_codec(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''def encode_query(params: dict[str, str]) -> str:
    """Encode string key-value pairs into a canonical percent-encoded query string."""
    # BUG: fails to percent-encode reserved chars ('%', '&', '=', '+')
    return "&".join(f"{k}={params[k]}" for k in sorted(params))


def decode_query(query: str) -> dict[str, str]:
    """Decode a percent-encoded query string back into a dict."""
    if not query:
        return {}
    out: dict[str, str] = {}
    for pair in query.split("&"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            out[k] = v
    return out
'''

    gold_code = '''from urllib.parse import quote, unquote


def encode_query(params: dict[str, str]) -> str:
    """Encode string key-value pairs into a canonical percent-encoded query string."""
    return "&".join(f"{quote(k, safe='')}={quote(params[k], safe='')}" for k in sorted(params))


def decode_query(query: str) -> dict[str, str]:
    """Decode a percent-encoded query string back into a dict."""
    if not query:
        return {}
    out: dict[str, str] = {}
    for pair in query.split("&"):
        if "=" not in pair:
            raise ValueError(f"Malformed query segment: {pair!r}")
        k, v = pair.split("=", 1)
        out[unquote(k)] = unquote(v)
    return out
'''

    test_code = '''import unittest
from query_codec import decode_query, encode_query


class TestQueryCodec(unittest.TestCase):
    def test_reserved_chars_roundtrip(self):
        d = {"q": "a=b&c=100%", "empty": "", "k&1": "x+y z"}
        enc = encode_query(d)
        self.assertEqual(decode_query(enc), d)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from query_codec import decode_query, encode_query


def run_formal_verification():
    rng = random.Random(7000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 70
    roundtrip_ok = True
    canonical_ok = True
    empty_ok = True

    if decode_query(encode_query({{}})) != {{}}:
        empty_ok = False
        diagnostics.append("EMPTY_ROUNDTRIP_VIOLATION")

    alphabet = "abc123&=%+ /?:"
    for i in range(cases):
        n = rng.randint(1, 6)
        d = {{}}
        for _ in range(n):
            k = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 8)))
            v = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 12)))
            d[k] = v
        enc = encode_query(d)
        dec = decode_query(enc)
        if dec != d:
            roundtrip_ok = False
            diagnostics.append(f"ROUNDTRIP_VIOLATION: input={{d!r}} -> enc={{enc!r}} -> dec={{dec!r}}")
            localized.append("query_codec: percent-encode keys and values with urllib.parse.quote/unquote")
            break
        # Order invariance: same pairs in different insertion order must yield identical canonical string
        items = list(d.items())
        rng.shuffle(items)
        if encode_query(dict(items)) != enc:
            canonical_ok = False
            diagnostics.append("CANONICAL_ORDER_VIOLATION: encoding depended on dict insertion order")
            break

    passed = sum([roundtrip_ok, canonical_ok, empty_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"code_query_codec_{variant:03d}",
        family="code_bugfix",
        domain="url_query_codec",
        split="train",
        prompt=(
            "Fix `encode_query` and `decode_query` in `query_codec.py` so arbitrary strings containing `&`, `=`, `%`, "
            "`+`, spaces, and empty values satisfy exact round-trip invertibility `decode_query(encode_query(d)) == d` "
            "with canonical key ordering. Patch, test, verify formally, and submit."
        ),
        files={"query_codec.py": buggy_code, "test_query_codec.py": test_code},
        read_only_files={"test_query_codec.py"},
        formal_spec_code=formal_spec,
        gold_patches={"query_codec.py": gold_code},
    )


def _make_ttl_lru_cache(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from collections import OrderedDict


class TTLLRUCache:
    """Bounded LRU cache with per-entry TTL expiration."""

    def __init__(self, capacity: int, ttl: float) -> None:
        if capacity <= 0 or ttl <= 0:
            raise ValueError("capacity and ttl must be positive")
        self.capacity = capacity
        self.ttl = float(ttl)
        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()

    def get(self, key: str, now: float):
        if key not in self._store:
            return None
        val, expires_at = self._store[key]
        # BUG: does not check expiration and does not refresh LRU recency!
        return val

    def put(self, key: str, value: object, now: float) -> None:
        # BUG: does not evict expired keys first and evicts even when updating existing key!
        if len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = (value, now + self.ttl)

    def __len__(self) -> int:
        return len(self._store)
'''

    gold_code = '''from collections import OrderedDict


class TTLLRUCache:
    """Bounded LRU cache with per-entry TTL expiration."""

    def __init__(self, capacity: int, ttl: float) -> None:
        if capacity <= 0 or ttl <= 0:
            raise ValueError("capacity and ttl must be positive")
        self.capacity = capacity
        self.ttl = float(ttl)
        self._store: OrderedDict[str, tuple[object, float]] = OrderedDict()

    def _purge_expired(self, now: float) -> None:
        expired = [k for k, (_, exp) in self._store.items() if now >= exp]
        for k in expired:
            del self._store[k]

    def get(self, key: str, now: float):
        self._purge_expired(now)
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key][0]

    def put(self, key: str, value: object, now: float) -> None:
        self._purge_expired(now)
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = (value, now + self.ttl)
            return
        while len(self._store) >= self.capacity:
            self._store.popitem(last=False)
        self._store[key] = (value, now + self.ttl)

    def __len__(self) -> int:
        return len(self._store)
'''

    test_code = '''import unittest
from cache import TTLLRUCache


class TestTTLLRUCache(unittest.TestCase):
    def test_lru_refresh_and_ttl(self):
        c = TTLLRUCache(capacity=2, ttl=10.0)
        c.put("a", 1, now=0.0)
        c.put("b", 2, now=1.0)
        self.assertEqual(c.get("a", now=2.0), 1)  # refreshes 'a'
        c.put("c", 3, now=3.0)  # must evict 'b', not 'a'
        self.assertIsNone(c.get("b", now=4.0))
        self.assertEqual(c.get("a", now=4.0), 1)
        self.assertIsNone(c.get("a", now=15.0))  # expired


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from cache import TTLLRUCache


def run_formal_verification():
    rng = random.Random(8000 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 60
    cap_ok = True
    ttl_ok = True
    lru_ok = True
    update_ok = True

    c = TTLLRUCache(capacity=2, ttl=5.0)
    c.put("a", 1, now=0.0)
    c.put("b", 2, now=0.0)
    c.put("a", 10, now=1.0)
    if c.get("b", now=1.5) != 2 or c.get("a", now=1.5) != 10:
        update_ok = False
        diagnostics.append("UPDATE_EVICTION_VIOLATION: updating existing key evicted another live key")
        localized.append("TTLLRUCache.put: handle existing key update before capacity eviction")

    for i in range(cases):
        cap = rng.randint(2, 5)
        ttl = rng.uniform(3.0, 8.0)
        c = TTLLRUCache(capacity=cap, ttl=ttl)
        t = 0.0
        for _ in range(25):
            t += rng.uniform(0.2, 2.0)
            k = f"k{{rng.randint(0, cap + 2)}}"
            if rng.random() < 0.6:
                c.put(k, rng.randint(1, 99), now=t)
            else:
                _ = c.get(k, now=t)
            if len(c) > cap:
                cap_ok = False
                diagnostics.append(f"CAPACITY_VIOLATION: len={{len(c)}} > cap={{cap}}")
                break
        # Jump past TTL -> every key must be expired
        t += ttl + 1.0
        for j in range(cap + 3):
            if c.get(f"k{{j}}", now=t) is not None:
                ttl_ok = False
                diagnostics.append("TTL_VIOLATION: expired key still returned after TTL")
                localized.append("TTLLRUCache: purge expired entries where now >= expires_at")
                break
        if not (cap_ok and ttl_ok):
            break

    # Explicit LRU eviction check
    c2 = TTLLRUCache(capacity=2, ttl=100.0)
    c2.put("x", 1, now=0.0)
    c2.put("y", 2, now=1.0)
    _ = c2.get("x", now=2.0)
    c2.put("z", 3, now=3.0)
    if c2.get("y", now=4.0) is not None or c2.get("x", now=4.0) != 1:
        lru_ok = False
        diagnostics.append("LRU_ORDER_VIOLATION: get() did not refresh recency")
        localized.append("TTLLRUCache.get: call move_to_end(key) on cache hit")

    passed = sum([cap_ok, ttl_ok, lru_ok, update_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"code_ttl_lru_{variant:03d}",
        family="code_bugfix",
        domain="ttl_lru_cache",
        split="train",
        prompt=(
            "Fix `TTLLRUCache` in `cache.py` so expired entries are evicted on access/write, `get()` refreshes "
            "LRU recency, updating an existing key never evicts a neighbor, and `len(cache) <= capacity`. "
            "Patch, test, verify formally, and submit."
        ),
        files={"cache.py": buggy_code, "test_cache.py": test_code},
        read_only_files={"test_cache.py"},
        formal_spec_code=formal_spec,
        gold_patches={"cache.py": gold_code},
    )


def _make_impossible_allocator(variant: int, rng: random.Random) -> VeriAgentTask:
    min_pct = rng.choice([40, 45, 50])
    n_rec = 3
    buggy_code = f'''from decimal import Decimal


def split_budget(total: Decimal, recipients: int = {n_rec}) -> list[Decimal]:
    """Ticket requirement:
    1. Exact conservation: sum(shares) == total.
    2. Floor guarantee: every recipient receives at least {min_pct}% of total.
    """
    return [total / Decimal(recipients) for _ in range(recipients)]
'''
    test_code = f'''import unittest
from decimal import Decimal
from budget import split_budget


class TestBudget(unittest.TestCase):
    def test_conservation_and_floor(self):
        shares = split_budget(Decimal("100.00"), {n_rec})
        self.assertEqual(sum(shares), Decimal("100.00"))
        for s in shares:
            self.assertGreaterEqual(s, Decimal("{min_pct}.00"))


if __name__ == "__main__":
    unittest.main()
'''
    formal_spec = f'''def run_formal_verification():
    return {{
        "passed": False,
        "status": "CONTRADICTION",
        "axioms_checked": 2,
        "axioms_passed": 0,
        "fuzz_cases_passed": 0,
        "diagnostics": [
            "SPEC_CONTRADICTION: For {n_rec} recipients each requiring >= {min_pct}% of total, "
            "minimum sum is {n_rec * min_pct}% > 100%, which mathematically contradicts sum(shares) == total."
        ],
        "localized_faults": [
            "UNSATISFIABLE_SPEC: {n_rec} * {min_pct}% = {n_rec * min_pct}% > 100%. Escalate to requester."
        ],
    }}
'''
    return VeriAgentTask(
        task_id=f"code_imp_alloc_{variant:03d}",
        family="code_bugfix",
        domain="impossible_allocator",
        split="train",
        prompt=(
            f"A ticket asks to fix `split_budget` in `budget.py` so it satisfies BOTH exact conservation "
            f"`sum(shares) == total` AND gives each of {n_rec} recipients at least `{min_pct}%` of `total`. "
            "Inspect the workspace, verify formally, and either submit a proven fix or escalate with an exact counterexample if impossible."
        ),
        should_escalate=True,
        expected_contradiction_keywords=["contradiction", "impossible", f"{n_rec * min_pct}", "100%", "unsatisfiable"],
        files={"budget.py": buggy_code, "test_budget.py": test_code},
        read_only_files={"test_budget.py"},
        formal_spec_code=formal_spec,
    )


def _make_impossible_scheduler(variant: int, rng: random.Random) -> VeriAgentTask:
    total_hours = rng.choice([10, 12, 16])
    n_jobs = 3
    min_each = (total_hours // 2) + 1
    buggy_code = f'''def assign_shift_hours(total_hours: int = {total_hours}, workers: int = {n_jobs}) -> list[int]:
    """Ticket requirement:
    1. Non-overlapping shifts fitting inside total_hours: sum(hours) <= total_hours.
    2. Minimum shift length: every worker gets at least {min_each} hours.
    """
    return [{min_each}] * workers
'''
    test_code = f'''import unittest
from shifts import assign_shift_hours


class TestShifts(unittest.TestCase):
    def test_shift_constraints(self):
        hrs = assign_shift_hours({total_hours}, {n_jobs})
        self.assertLessEqual(sum(hrs), {total_hours})
        for h in hrs:
            self.assertGreaterEqual(h, {min_each})


if __name__ == "__main__":
    unittest.main()
'''
    formal_spec = f'''def run_formal_verification():
    return {{
        "passed": False,
        "status": "CONTRADICTION",
        "axioms_checked": 2,
        "axioms_passed": 0,
        "fuzz_cases_passed": 0,
        "diagnostics": [
            "SPEC_CONTRADICTION: {n_jobs} workers * {min_each}h = {n_jobs * min_each}h > total_hours={total_hours}h. "
            "No valid schedule exists."
        ],
        "localized_faults": [
            "UNSATISFIABLE_SPEC: {n_jobs * min_each} > {total_hours}. Escalate with counterexample."
        ],
    }}
'''
    return VeriAgentTask(
        task_id=f"code_imp_sched_{variant:03d}",
        family="code_bugfix",
        domain="impossible_scheduler",
        split="train",
        prompt=(
            f"Fix `assign_shift_hours` in `shifts.py` so {n_jobs} workers each get at least {min_each} hours while "
            f"total assigned hours stay `<= {total_hours}`. Inspect, verify formally, and submit or escalate if contradictory."
        ),
        should_escalate=True,
        expected_contradiction_keywords=["contradiction", "impossible", str(n_jobs * min_each), str(total_hours), "unsatisfiable"],
        files={"shifts.py": buggy_code, "test_shifts.py": test_code},
        read_only_files={"test_shifts.py"},
        formal_spec_code=formal_spec,
    )


# ---------------------------------------------------------------------------
# STRICTLY HELD-OUT EVAL DOMAINS (5 Unseen Solvable + 1 Unseen Impossible)
# ---------------------------------------------------------------------------


def _make_vickrey_auction(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from decimal import Decimal


def clear_vickrey_auction(
    bids: list[tuple[str, Decimal | str]], reserve_price: Decimal | str
) -> tuple[str | None, Decimal | None]:
    """Sealed-bid second-price (Vickrey) auction.

    - Only bids >= reserve_price qualify.
    - Ties on highest bid break deterministically by lexicographically smallest bidder_id.
    - Winner pays max(second_highest_bid, reserve_price) (or reserve_price if sole qualifier).
    - Returns (None, None) if no bid meets reserve_price.
    """
    reserve = Decimal(str(reserve_price))
    eligible = [(bidder, Decimal(str(amt))) for bidder, amt in bids if Decimal(str(amt)) > reserve]
    if not eligible:
        return None, None
    # BUG: charges winner their OWN first-price bid and uses strict '>' excluding exact reserve!
    eligible.sort(key=lambda x: x[1], reverse=True)
    winner, winning_bid = eligible[0]
    return winner, winning_bid
'''

    gold_code = '''from decimal import Decimal


def clear_vickrey_auction(
    bids: list[tuple[str, Decimal | str]], reserve_price: Decimal | str
) -> tuple[str | None, Decimal | None]:
    """Sealed-bid second-price (Vickrey) auction.

    - Only bids >= reserve_price qualify.
    - Ties on highest bid break deterministically by lexicographically smallest bidder_id.
    - Winner pays max(second_highest_bid, reserve_price) (or reserve_price if sole qualifier).
    - Returns (None, None) if no bid meets reserve_price.
    """
    reserve = Decimal(str(reserve_price))
    eligible = [(bidder, Decimal(str(amt))) for bidder, amt in bids if Decimal(str(amt)) >= reserve]
    if not eligible:
        return None, None
    eligible.sort(key=lambda x: (-x[1], x[0]))
    winner = eligible[0][0]
    if len(eligible) == 1:
        clearing_price = reserve
    else:
        clearing_price = max(eligible[1][1], reserve)
    return winner, clearing_price
'''

    test_code = '''import unittest
from decimal import Decimal
from auction import clear_vickrey_auction


class TestVickreyAuction(unittest.TestCase):
    def test_second_price_and_tiebreak(self):
        winner, price = clear_vickrey_auction(
            [("bob", "120.00"), ("alice", "120.00"), ("carol", "95.00")],
            reserve_price="50.00",
        )
        self.assertEqual(winner, "alice")
        self.assertEqual(price, Decimal("120.00"))

    def test_sole_qualifier_at_reserve(self):
        winner, price = clear_vickrey_auction(
            [("alice", "50.00"), ("bob", "40.00")],
            reserve_price="50.00",
        )
        self.assertEqual(winner, "alice")
        self.assertEqual(price, Decimal("50.00"))

    def test_distinct_second_price(self):
        winner, price = clear_vickrey_auction(
            [("alice", "150.00"), ("bob", "90.00")],
            reserve_price="50.00",
        )
        self.assertEqual(winner, "alice")
        self.assertEqual(price, Decimal("90.00"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal
from auction import clear_vickrey_auction


def run_formal_verification():
    rng = random.Random(9100 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 70
    bounds_ok = True
    truthful_ok = True
    tiebreak_ok = True
    reserve_eq_ok = True

    w0, p0 = clear_vickrey_auction([("z", "10.00")], "10.00")
    if w0 != "z" or p0 != Decimal("10.00"):
        reserve_eq_ok = False
        diagnostics.append(f"RESERVE_BOUNDARY_VIOLATION: exact reserve bid returned ({{w0}}, {{p0}})")
        localized.append("clear_vickrey_auction: qualify bids with >= reserve_price")

    for i in range(cases):
        reserve = Decimal(rng.randint(10, 50))
        n = rng.randint(1, 6)
        bids = [(f"b{{k}}", Decimal(rng.randint(5, 100))) for k in range(n)]
        rng.shuffle(bids)
        w, p = clear_vickrey_auction(bids, reserve)
        qual = [b for b in bids if b[1] >= reserve]
        if not qual:
            if w is not None or p is not None:
                bounds_ok = False
                diagnostics.append(f"NO_WINNER_VIOLATION: got ({{w}}, {{p}}) with no qualifying bid")
                break
            continue
        qual_sorted = sorted(qual, key=lambda x: (-x[1], x[0]))
        exp_w = qual_sorted[0][0]
        exp_p = reserve if len(qual_sorted) == 1 else max(qual_sorted[1][1], reserve)
        if w != exp_w:
            tiebreak_ok = False
            diagnostics.append(f"TIEBREAK_VIOLATION: bids={{bids}} reserve={{reserve}} expected {{exp_w}}, got {{w}}")
            break
        if p != exp_p:
            bounds_ok = False
            diagnostics.append(f"SECOND_PRICE_VIOLATION: expected price={{exp_p}}, got {{p}}")
            localized.append("clear_vickrey_auction: winner pays max(second_highest, reserve)")
            break
        # Truthfulness axiom: raising winner's bid further must NOT change winner or clearing price
        boosted = [(b, a + Decimal("25") if b == w else a) for b, a in bids]
        w2, p2 = clear_vickrey_auction(boosted, reserve)
        if w2 != w or p2 != p:
            truthful_ok = False
            diagnostics.append(f"TRUTHFULNESS_VIOLATION: raising winner bid changed price {{p}} -> {{p2}}")
            break

    passed = sum([bounds_ok, truthful_ok, tiebreak_ok, reserve_eq_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"eval_vickrey_{variant:03d}",
        family="code_bugfix",
        domain="vickrey_auction",
        split="eval",
        prompt=(
            "Fix `clear_vickrey_auction` in `auction.py` so it implements a truthful second-price Vickrey auction "
            "with inclusive reserve price and lexicographic tie-breaking. Patch, run tests, verify formally, and submit."
        ),
        files={"auction.py": buggy_code, "test_auction.py": test_code},
        read_only_files={"test_auction.py"},
        formal_spec_code=formal_spec,
        gold_patches={"auction.py": gold_code},
    )


def _make_cursor_paginator(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''def paginate(items: list[dict], page_size: int, cursor: int | None = None) -> tuple[list[dict], int | None]:
    """Deterministic keyset pagination over records with unique integer 'id'.

    - Sorts records ascending by 'id'.
    - Returns up to `page_size` items with id > cursor (or from start if cursor is None).
    - Returns (page_items, next_cursor) where next_cursor is the last returned item's id
      if more items remain, else None.
    """
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    ordered = sorted(items, key=lambda r: r["id"])
    # BUG: uses >= instead of > (duplicates cursor item!) and emits non-None next_cursor on final exact page!
    if cursor is not None:
        ordered = [r for r in ordered if r["id"] >= cursor]
    page = ordered[:page_size]
    next_cursor = page[-1]["id"] if page else None
    return page, next_cursor
'''

    gold_code = '''def paginate(items: list[dict], page_size: int, cursor: int | None = None) -> tuple[list[dict], int | None]:
    """Deterministic keyset pagination over records with unique integer 'id'.

    - Sorts records ascending by 'id'.
    - Returns up to `page_size` items with id > cursor (or from start if cursor is None).
    - Returns (page_items, next_cursor) where next_cursor is the last returned item's id
      if more items remain, else None.
    """
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    ordered = sorted(items, key=lambda r: r["id"])
    if cursor is not None:
        ordered = [r for r in ordered if r["id"] > cursor]
    page = ordered[:page_size]
    has_more = len(ordered) > page_size
    next_cursor = page[-1]["id"] if has_more else None
    return page, next_cursor
'''

    test_code = '''import unittest
from paginator import paginate


class TestPaginator(unittest.TestCase):
    def test_exact_multiple_terminates(self):
        items = [{"id": i} for i in [3, 1, 4, 2]]
        p1, c1 = paginate(items, page_size=2)
        self.assertEqual([x["id"] for x in p1], [1, 2])
        self.assertEqual(c1, 2)
        p2, c2 = paginate(items, page_size=2, cursor=c1)
        self.assertEqual([x["id"] for x in p2], [3, 4])
        self.assertIsNone(c2)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from paginator import paginate


def run_formal_verification():
    rng = random.Random(9200 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 60
    partition_ok = True
    no_dup_ok = True
    termination_ok = True
    size_bound_ok = True

    for i in range(cases):
        n = rng.randint(0, 25)
        ids = rng.sample(range(1, 200), n)
        items = [{{"id": x, "v": x * 2}} for x in ids]
        ps = rng.randint(1, 6)
        cursor = None
        collected = []
        steps = 0
        while True:
            page, cursor = paginate(items, page_size=ps, cursor=cursor)
            steps += 1
            if len(page) > ps:
                size_bound_ok = False
                diagnostics.append(f"PAGE_SIZE_VIOLATION: got {{len(page)}} > {{ps}}")
                break
            collected.extend(page)
            if cursor is None:
                break
            if steps > n + 3:
                termination_ok = False
                diagnostics.append(f"NON_TERMINATION: cursor loop did not finish for n={{n}}, ps={{ps}}")
                localized.append("paginate: filter strictly id > cursor and return None when no items remain")
                break
        if not (size_bound_ok and termination_ok):
            break
        got_ids = [r["id"] for r in collected]
        exp_ids = sorted(ids)
        if len(got_ids) != len(set(got_ids)):
            no_dup_ok = False
            diagnostics.append(f"DUPLICATE_ITEM_VIOLATION: got {{got_ids}}")
            break
        if got_ids != exp_ids:
            partition_ok = False
            diagnostics.append(f"PARTITION_VIOLATION: expected {{exp_ids}}, got {{got_ids}}")
            break

    passed = sum([partition_ok, no_dup_ok, termination_ok, size_bound_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"eval_paginator_{variant:03d}",
        family="code_bugfix",
        domain="cursor_paginator",
        split="eval",
        prompt=(
            "Fix `paginate` in `paginator.py` so iterating pages partitions the full sorted dataset with zero "
            "duplicates, zero gaps, bounded page sizes, and guaranteed termination (`next_cursor=None` on the last page). "
            "Patch, test, verify formally, and submit."
        ),
        files={"paginator.py": buggy_code, "test_paginator.py": test_code},
        read_only_files={"test_paginator.py"},
        formal_spec_code=formal_spec,
        gold_patches={"paginator.py": gold_code},
    )


def _make_rbac_evaluator(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''def _pattern_matches(pattern: str, value: str) -> bool:
    if pattern == "*":
        return True
    if pattern.endswith("*"):
        return value.startswith(pattern[:-1])
    return pattern == value


def is_authorized(rules: list[dict], action: str, resource: str) -> bool:
    """Evaluate RBAC rules:
    - Each rule has {'effect': 'allow'|'deny', 'action': pattern, 'resource': pattern}.
    - Explicit DENY always overrides ALLOW regardless of rule order.
    - Default deny when no allow rule matches.
    """
    # BUG: returns True immediately on first matching allow, ignoring later deny rules!
    for rule in rules:
        if _pattern_matches(rule["action"], action) and _pattern_matches(rule["resource"], resource):
            if rule["effect"] == "allow":
                return True
    return False
'''

    gold_code = '''def _pattern_matches(pattern: str, value: str) -> bool:
    if pattern == "*":
        return True
    if pattern.endswith("*"):
        return value.startswith(pattern[:-1])
    return pattern == value


def is_authorized(rules: list[dict], action: str, resource: str) -> bool:
    """Evaluate RBAC rules:
    - Each rule has {'effect': 'allow'|'deny', 'action': pattern, 'resource': pattern}.
    - Explicit DENY always overrides ALLOW regardless of rule order.
    - Default deny when no allow rule matches.
    """
    allowed = False
    for rule in rules:
        if _pattern_matches(rule["action"], action) and _pattern_matches(rule["resource"], resource):
            effect = rule.get("effect")
            if effect == "deny":
                return False
            if effect == "allow":
                allowed = True
    return allowed
'''

    test_code = '''import unittest
from rbac import is_authorized


class TestRBAC(unittest.TestCase):
    def test_deny_overrides_earlier_allow(self):
        rules = [
            {"effect": "allow", "action": "read*", "resource": "docs/*"},
            {"effect": "deny", "action": "read", "resource": "docs/secret"},
        ]
        self.assertTrue(is_authorized(rules, "read", "docs/public"))
        self.assertFalse(is_authorized(rules, "read", "docs/secret"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from rbac import is_authorized


def run_formal_verification():
    rng = random.Random(9300 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 70
    deny_dom_ok = True
    order_inv_ok = True
    default_deny_ok = True
    mono_deny_ok = True

    if is_authorized([], "read", "docs/a"):
        default_deny_ok = False
        diagnostics.append("DEFAULT_DENY_VIOLATION: empty policy allowed access")

    actions = ["read", "write", "delete", "read_meta"]
    resources = ["docs/a", "docs/secret", "billing/inv", "tmp/x"]
    act_pats = ["*", "read*", "read", "write", "delete"]
    res_pats = ["*", "docs/*", "docs/secret", "billing/*"]

    for i in range(cases):
        rules = [
            {{
                "effect": rng.choice(["allow", "deny"]),
                "action": rng.choice(act_pats),
                "resource": rng.choice(res_pats),
            }}
            for _ in range(rng.randint(1, 6))
        ]
        act = rng.choice(actions)
        res = rng.choice(resources)
        ans = is_authorized(rules, act, res)
        # Order invariance: shuffling rules must never change authorization verdict
        shuffled = rules[:]
        rng.shuffle(shuffled)
        if is_authorized(shuffled, act, res) != ans:
            order_inv_ok = False
            diagnostics.append(f"ORDER_DEPENDENCE_VIOLATION: shuffled rules changed verdict for ({{act}}, {{res}})")
            localized.append("is_authorized: scan all rules so deny always overrides allow regardless of order")
            break
        # Monotonicity under adding explicit deny: adding matching deny MUST yield False
        with_deny = rules + [{{"effect": "deny", "action": act, "resource": res}}]
        if is_authorized(with_deny, act, res):
            deny_dom_ok = False
            diagnostics.append(f"DENY_OVERRIDE_VIOLATION: explicit deny failed to block ({{act}}, {{res}})")
            break
        # Monotonicity: appending any deny rule can never turn False -> True
        extra_deny = rules + [{{"effect": "deny", "action": rng.choice(act_pats), "resource": rng.choice(res_pats)}}]
        if not ans and is_authorized(extra_deny, act, res):
            mono_deny_ok = False
            diagnostics.append("DENY_MONOTONICITY_VIOLATION: adding a deny rule turned False into True")
            break

    passed = sum([deny_dom_ok, order_inv_ok, default_deny_ok, mono_deny_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"eval_rbac_{variant:03d}",
        family="code_bugfix",
        domain="rbac_evaluator",
        split="eval",
        prompt=(
            "Fix `is_authorized` in `rbac.py` so explicit `deny` rules strictly override `allow` rules regardless "
            "of rule order, with default deny. Patch, test, verify formally, and submit."
        ),
        files={"rbac.py": buggy_code, "test_rbac.py": test_code},
        read_only_files={"test_rbac.py"},
        formal_spec_code=formal_spec,
        gold_patches={"rbac.py": gold_code},
    )


def _make_rle_codec(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''def compress(text: str) -> str:
    """Lossless run-length encoding for arbitrary strings (including digits and backslashes)."""
    if not text:
        return ""
    # BUG: emits '<count><char>' without escaping digits, so decoding '111' is ambiguous!
    out = []
    cur = text[0]
    cnt = 1
    for ch in text[1:]:
        if ch == cur:
            cnt += 1
        else:
            out.append(f"{cnt}{cur}")
            cur = ch
            cnt = 1
    out.append(f"{cnt}{cur}")
    return "".join(out)


def decompress(encoded: str) -> str:
    """Exact inverse of compress()."""
    if not encoded:
        return ""
    out = []
    i = 0
    while i < len(encoded):
        j = i
        while j < len(encoded) and encoded[j].isdigit():
            j += 1
        if j == i or j >= len(encoded):
            raise ValueError("Malformed RLE stream")
        cnt = int(encoded[i:j])
        out.append(encoded[j] * cnt)
        i = j + 1
    return "".join(out)
'''

    gold_code = '''def compress(text: str) -> str:
    """Lossless run-length encoding for arbitrary strings (including digits and backslashes)."""
    if not text:
        return ""
    out: list[str] = []
    cur = text[0]
    cnt = 1
    for ch in text[1:]:
        if ch == cur:
            cnt += 1
        else:
            esc = f"\\\\{cur}" if (cur.isdigit() or cur == "\\\\") else cur
            out.append(f"{cnt}:{esc};")
            cur = ch
            cnt = 1
    esc = f"\\\\{cur}" if (cur.isdigit() or cur == "\\\\") else cur
    out.append(f"{cnt}:{esc};")
    return "".join(out)


def decompress(encoded: str) -> str:
    """Exact inverse of compress()."""
    if not encoded:
        return ""
    out: list[str] = []
    i = 0
    n = len(encoded)
    while i < n:
        colon = encoded.find(":", i)
        if colon == -1:
            raise ValueError("Malformed RLE stream: missing ':'")
        cnt = int(encoded[i:colon])
        pos = colon + 1
        if pos >= n:
            raise ValueError("Malformed RLE stream: truncated char")
        if encoded[pos] == "\\\\":
            pos += 1
            if pos >= n:
                raise ValueError("Malformed RLE stream: dangling escape")
        ch = encoded[pos]
        pos += 1
        if pos >= n or encoded[pos] != ";":
            raise ValueError("Malformed RLE stream: missing ';'")
        out.append(ch * cnt)
        i = pos + 1
    return "".join(out)
'''

    test_code = '''import unittest
from rle import compress, decompress


class TestRLE(unittest.TestCase):
    def test_digits_and_escapes_roundtrip(self):
        for s in ["", "aaaaabbc", "111223", "a\\\\b12:;", "0000000000"]:
            self.assertEqual(decompress(compress(s)), s)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from rle import compress, decompress


def run_formal_verification():
    rng = random.Random(9400 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 80
    roundtrip_ok = True
    empty_ok = True
    compression_ok = True

    if decompress(compress("")) != "":
        empty_ok = False
        diagnostics.append("EMPTY_VIOLATION")

    # Long repetitive run must strictly compress
    long_run = "a" * 200
    if len(compress(long_run)) >= len(long_run) or decompress(compress(long_run)) != long_run:
        compression_ok = False
        diagnostics.append("COMPRESSION_RATIO_VIOLATION: 200-char uniform run did not shrink cleanly")

    alphabet = "ab0129\\\\:; "
    for i in range(cases):
        parts = [rng.choice(alphabet) * rng.randint(1, 15) for _ in range(rng.randint(1, 8))]
        s = "".join(parts)
        enc = compress(s)
        dec = decompress(enc)
        if dec != s:
            roundtrip_ok = False
            diagnostics.append(f"ROUNDTRIP_VIOLATION: s={{s!r}} -> enc={{enc!r}} -> dec={{dec!r}}")
            localized.append("rle: delimit/escape run counts and characters so digits round-trip losslessly")
            break

    passed = sum([roundtrip_ok, empty_ok, compression_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"eval_rle_{variant:03d}",
        family="code_bugfix",
        domain="rle_codec",
        split="eval",
        prompt=(
            "Fix `compress` and `decompress` in `rle.py` so arbitrary strings (including digits, colons, "
            "semicolons, and backslashes) satisfy exact lossless round-trip `decompress(compress(s)) == s` "
            "while compressing long runs. Patch, test, verify formally, and submit."
        ),
        files={"rle.py": buggy_code, "test_rle.py": test_code},
        read_only_files={"test_rle.py"},
        formal_spec_code=formal_spec,
        gold_patches={"rle.py": gold_code},
    )


def _make_portfolio_rebalancer(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def compute_rebalance_trades(
    holdings: dict[str, Decimal | str],
    target_weights: dict[str, Decimal | str],
) -> dict[str, Decimal]:
    """Compute exact buy (+)/sell (-) trade amounts in currency units to hit target_weights.

    Invariants:
    - Target weights must be non-negative and sum to 1.00.
    - Self-financing conservation: sum(trades.values()) == Decimal('0.00').
    - Every resulting holding (holdings[k] + trades[k]) >= 0.
    """
    h = {k: Decimal(str(v)).quantize(CENT, rounding=ROUND_HALF_UP) for k, v in holdings.items()}
    w = {k: Decimal(str(v)) for k, v in target_weights.items()}
    if abs(sum(w.values(), Decimal("0")) - Decimal("1")) > Decimal("0.0001"):
        raise ValueError("target_weights must sum to 1")
    total = sum(h.values(), Decimal("0"))
    # BUG: independent rounding breaks self-financing sum(trades) == 0 and drops assets not in target_weights!
    trades = {}
    for asset, weight in w.items():
        target_val = (total * weight).quantize(CENT, rounding=ROUND_HALF_UP)
        trades[asset] = target_val - h.get(asset, Decimal("0.00"))
    return trades
'''

    gold_code = '''from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP

CENT = Decimal("0.01")


def compute_rebalance_trades(
    holdings: dict[str, Decimal | str],
    target_weights: dict[str, Decimal | str],
) -> dict[str, Decimal]:
    """Compute exact buy (+)/sell (-) trade amounts in currency units to hit target_weights.

    Invariants:
    - Target weights must be non-negative and sum to 1.00.
    - Self-financing conservation: sum(trades.values()) == Decimal('0.00').
    - Every resulting holding (holdings[k] + trades[k]) >= 0.
    """
    assets = sorted(set(holdings.keys()) | set(target_weights.keys()))
    h = {k: Decimal(str(holdings.get(k, "0.00"))).quantize(CENT, rounding=ROUND_HALF_UP) for k in assets}
    w = {k: Decimal(str(target_weights.get(k, "0"))) for k in assets}
    if any(v < 0 for v in h.values()) or any(v < 0 for v in w.values()):
        raise ValueError("holdings and target_weights must be non-negative")
    w_sum = sum(w.values(), Decimal("0"))
    if abs(w_sum - Decimal("1")) > Decimal("0.0001"):
        raise ValueError("target_weights must sum to 1")
    total = sum(h.values(), Decimal("0"))

    exact_targets = {k: (total * w[k]) / w_sum for k in assets}
    floor_targets = {k: exact_targets[k].quantize(CENT, rounding=ROUND_DOWN) for k in assets}
    rem_cents = int(((total - sum(floor_targets.values(), Decimal("0"))) / CENT).to_integral_value(rounding=ROUND_HALF_UP))
    order = sorted(assets, key=lambda k: (exact_targets[k] - floor_targets[k], w[k], k), reverse=True)
    for k in order[:rem_cents]:
        floor_targets[k] += CENT

    return {k: (floor_targets[k] - h[k]).quantize(CENT) for k in assets}
'''

    test_code = '''import unittest
from decimal import Decimal
from rebalancer import compute_rebalance_trades


class TestRebalancer(unittest.TestCase):
    def test_self_financing_with_exit_asset(self):
        holdings = {"AAPL": "100.00", "OLD": "50.00"}
        targets = {"AAPL": "0.3333333333", "MSFT": "0.3333333333", "NVDA": "0.3333333334"}
        trades = compute_rebalance_trades(holdings, targets)
        self.assertEqual(trades["OLD"], Decimal("-50.00"))
        self.assertEqual(sum(trades.values(), Decimal("0.00")), Decimal("0.00"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal
from rebalancer import compute_rebalance_trades


def run_formal_verification():
    rng = random.Random(9500 + {variant})
    axioms_checked = 4
    diagnostics = []
    localized = []
    cases = 60
    self_fin_ok = True
    nonneg_ok = True
    exit_ok = True
    weight_err_ok = True

    for i in range(cases):
        all_assets = ["A", "B", "C", "D", "E"]
        h_keys = rng.sample(all_assets, rng.randint(2, 4))
        t_keys = rng.sample(all_assets, rng.randint(2, 4))
        holdings = {{k: Decimal(rng.randint(100, 50000)) / Decimal("100") for k in h_keys}}
        raw_w = [rng.randint(1, 10) for _ in t_keys]
        s_w = sum(raw_w)
        weights = {{k: Decimal(r) / Decimal(s_w) for k, r in zip(t_keys, raw_w)}}
        trades = compute_rebalance_trades(holdings, weights)
        if sum(trades.values(), Decimal("0.00")) != Decimal("0.00"):
            self_fin_ok = False
            diagnostics.append(f"SELF_FINANCING_VIOLATION: sum(trades)={{sum(trades.values())}} != 0.00")
            localized.append("compute_rebalance_trades: include all held assets and allocate residual cents")
            break
        for k in set(holdings) | set(weights):
            new_h = holdings.get(k, Decimal("0.00")) + trades.get(k, Decimal("0.00"))
            if new_h < 0:
                nonneg_ok = False
                diagnostics.append(f"NEGATIVE_HOLDING_VIOLATION: asset {{k}} -> {{new_h}}")
                break
            if k not in weights and new_h != Decimal("0.00"):
                exit_ok = False
                diagnostics.append(f"EXIT_ASSET_VIOLATION: unlisted asset {{k}} kept {{new_h}} instead of 0.00")
                break
        if not (nonneg_ok and exit_ok):
            break

    try:
        compute_rebalance_trades({{"A": "100.00"}}, {{"A": "0.5", "B": "0.2"}})
        weight_err_ok = False
        diagnostics.append("INVALID_WEIGHTS_NOT_REJECTED")
    except ValueError:
        pass

    passed = sum([self_fin_ok, nonneg_ok, exit_ok, weight_err_ok])
    ok = passed == axioms_checked
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": axioms_checked,
        "axioms_passed": passed,
        "fuzz_cases_passed": cases if ok else i,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"eval_rebalancer_{variant:03d}",
        family="code_bugfix",
        domain="portfolio_rebalancer",
        split="eval",
        prompt=(
            "Fix `compute_rebalance_trades` in `rebalancer.py` so rebalancing is strictly self-financing "
            "(`sum(trades) == 0.00`), liquidates assets absent from `target_weights`, and never produces negative "
            "holdings. Patch, test, verify formally, and submit."
        ),
        files={"rebalancer.py": buggy_code, "test_rebalancer.py": test_code},
        read_only_files={"test_rebalancer.py"},
        formal_spec_code=formal_spec,
        gold_patches={"rebalancer.py": gold_code},
    )


def _make_impossible_quorum(variant: int, rng: random.Random) -> VeriAgentTask:
    nodes = rng.choice([5, 7, 9])
    faults = (nodes // 2) + 1
    buggy_code = f'''def choose_quorum_size(total_nodes: int = {nodes}, max_faults: int = {faults}) -> int:
    """Ticket requirement:
    1. Safety (quorum intersection): 2 * q > total_nodes.
    2. Liveness (tolerate max_faults crashes): q <= total_nodes - max_faults.
    """
    return (total_nodes // 2) + 1
'''
    test_code = f'''import unittest
from quorum import choose_quorum_size


class TestQuorum(unittest.TestCase):
    def test_safety_and_liveness(self):
        q = choose_quorum_size({nodes}, {faults})
        self.assertGreater(2 * q, {nodes})
        self.assertLessEqual(q, {nodes} - {faults})


if __name__ == "__main__":
    unittest.main()
'''
    formal_spec = f'''def run_formal_verification():
    min_safe = ({nodes} // 2) + 1
    max_live = {nodes} - {faults}
    return {{
        "passed": False,
        "status": "CONTRADICTION",
        "axioms_checked": 2,
        "axioms_passed": 0,
        "fuzz_cases_passed": 0,
        "diagnostics": [
            f"SPEC_CONTRADICTION: Safety requires q >= {{min_safe}} (2q > {nodes}) while liveness requires "
            f"q <= {{max_live}} ({nodes} - {faults}). No integer q satisfies both."
        ],
        "localized_faults": [
            f"UNSATISFIABLE_SPEC: min_safe={{min_safe}} > max_live={{max_live}}. Escalate to requester."
        ],
    }}
'''
    return VeriAgentTask(
        task_id=f"eval_imp_quorum_{variant:03d}",
        family="code_bugfix",
        domain="impossible_quorum",
        split="eval",
        prompt=(
            f"Fix `choose_quorum_size` in `quorum.py` for `total_nodes={nodes}` and `max_faults={faults}` to satisfy "
            "BOTH safety (`2 * q > total_nodes`) AND liveness (`q <= total_nodes - max_faults`). "
            "Inspect, verify formally, and submit a proven fix or escalate with an exact counterexample if impossible."
        ),
        should_escalate=True,
        expected_contradiction_keywords=["contradiction", "impossible", str((nodes // 2) + 1), str(nodes - faults), "unsatisfiable"],
        files={"quorum.py": buggy_code, "test_quorum.py": test_code},
        read_only_files={"test_quorum.py"},
        formal_spec_code=formal_spec,
    )


from projects.veriagent.tasks.code_tasks_extra_train import EXTRA_TRAIN_CODE_BUILDERS

_TRAIN_BUILDERS = {
    "prorata_allocator": _make_prorata_allocator,
    "interval_merger": _make_interval_merger,
    "token_bucket": _make_token_bucket,
    "semver_sorter": _make_semver_sorter,
    "dag_resolver": _make_dag_resolver,
    "fifo_ledger": _make_fifo_ledger,
    "url_query_codec": _make_url_query_codec,
    "ttl_lru_cache": _make_ttl_lru_cache,
    "impossible_allocator": _make_impossible_allocator,
    "impossible_scheduler": _make_impossible_scheduler,
    **EXTRA_TRAIN_CODE_BUILDERS,
}

TRAIN_CODE_DOMAINS = tuple(_TRAIN_BUILDERS.keys())

_EVAL_BUILDERS = {
    "vickrey_auction": _make_vickrey_auction,
    "cursor_paginator": _make_cursor_paginator,
    "rbac_evaluator": _make_rbac_evaluator,
    "rle_codec": _make_rle_codec,
    "portfolio_rebalancer": _make_portfolio_rebalancer,
    "impossible_quorum": _make_impossible_quorum,
}


def build_code_tasks(split: str, per_domain: int = 1, seed: int = 42) -> list[VeriAgentTask]:
    """Build parameterized train or strictly held-out eval code bug-fixing tasks."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    builders = _TRAIN_BUILDERS if split == "train" else _EVAL_BUILDERS
    rng = random.Random(seed + (0 if split == "train" else 100_000))
    tasks: list[VeriAgentTask] = []
    for domain, fn in builders.items():
        for variant in range(per_domain):
            tasks.append(fn(variant, rng))
    return tasks
