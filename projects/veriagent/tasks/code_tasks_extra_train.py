"""Extra strictly train-only Python code bug-fixing domains for VeriAgent v2.

ZERO overlap with EVAL_CODE_DOMAINS (vickrey_auction, cursor_paginator, rbac_evaluator,
rle_codec, portfolio_rebalancer, impossible_quorum).

12 diverse train-only domains teaching generalizable debugging primitives:
  1. rate_tier_calculator    - progressive marginal Decimal brackets + free tier
  2. bracket_validator       - stack state machine ignoring quoted/escaped strings
  3. csv_line_parser         - RFC-style quoted CSV parse/serialize lossless roundtrip
  4. base36_codec            - lossless signed base-36 encode/decode roundtrip
  5. firewall_policy         - rule precedence (explicit BLOCK overrides ALLOW + wildcards)
  6. priority_scheduler      - deterministic multi-key tuple sorting & Decimal comparison
  7. tax_invoice_splitter    - Decimal percentage allocation with largest-remainder conservation
  8. window_chunker          - deterministic sorted key-boundary chunking & has_more flag
  9. moving_stats_ring       - fixed-capacity ring buffer with exact Decimal mean/min/max
 10. graph_bfs_distance      - cycle-safe shortest unweighted path in directed graphs
 11. discount_stacker        - sequential percentage + flat coupons with non-negative floor
 12. impossible_sla_budget   - provably contradictory uptime/downtime spec (CONTRADICTION)
"""

from __future__ import annotations

import random
from decimal import Decimal

from projects.veriagent.env import VeriAgentTask


def _make_rate_tier_calculator(variant: int, rng: random.Random) -> VeriAgentTask:
    free_u = rng.choice([10, 20, 25, 50])
    tier1_hi = free_u + rng.choice([50, 75, 100])
    r1 = Decimal(rng.choice(["0.12", "0.15", "0.18", "0.20"]))
    r2 = r1 + Decimal(rng.choice(["0.08", "0.10", "0.15"]))

    buggy_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")
FREE_UNITS = Decimal("{free_u}")
TIER1_LIMIT = Decimal("{tier1_hi}")
RATE_1 = Decimal("{r1:.2f}")
RATE_2 = Decimal("{r2:.2f}")


def compute_usage_bill(units: Decimal | str | int) -> Decimal:
    """Compute progressive marginal usage bill:
    - 0 .. {free_u} units: $0.00
    - ({free_u} .. {tier1_hi}] units: ${r1:.2f}/unit
    - > {tier1_hi} units: ${r2:.2f}/unit
    Negative units raise ValueError.
    """
    u = Decimal(str(units))
    if u < 0:
        raise ValueError("units must be non-negative")
    # BUG: applies flat rate to all units instead of marginal brackets!
    if u <= FREE_UNITS:
        return Decimal("0.00")
    if u <= TIER1_LIMIT:
        return (u * RATE_1).quantize(CENT, rounding=ROUND_HALF_UP)
    return (u * RATE_2).quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")
FREE_UNITS = Decimal("{free_u}")
TIER1_LIMIT = Decimal("{tier1_hi}")
RATE_1 = Decimal("{r1:.2f}")
RATE_2 = Decimal("{r2:.2f}")


def compute_usage_bill(units: Decimal | str | int) -> Decimal:
    """Compute progressive marginal usage bill:
    - 0 .. {free_u} units: $0.00
    - ({free_u} .. {tier1_hi}] units: ${r1:.2f}/unit
    - > {tier1_hi} units: ${r2:.2f}/unit
    Negative units raise ValueError.
    """
    u = Decimal(str(units))
    if u < 0:
        raise ValueError("units must be non-negative")
    if u <= FREE_UNITS:
        return Decimal("0.00")
    tier1_units = min(u, TIER1_LIMIT) - FREE_UNITS
    tier2_units = max(Decimal("0"), u - TIER1_LIMIT)
    total = tier1_units * RATE_1 + tier2_units * RATE_2
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    exp_mid = (Decimal("10") * r1).quantize(Decimal("0.01"))
    exp_hi = ((Decimal(tier1_hi - free_u)) * r1 + Decimal("20") * r2).quantize(Decimal("0.01"))
    test_code = f'''import unittest
from decimal import Decimal
from billing_tiers import compute_usage_bill


class TestBillingTiers(unittest.TestCase):
    def test_free_and_marginal_tiers(self):
        self.assertEqual(compute_usage_bill({free_u}), Decimal("0.00"))
        self.assertEqual(compute_usage_bill({free_u + 10}), Decimal("{exp_mid:.2f}"))
        self.assertEqual(compute_usage_bill({tier1_hi + 20}), Decimal("{exp_hi:.2f}"))

    def test_negative_rejected(self):
        with self.assertRaises(ValueError):
            compute_usage_bill(-1)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from billing_tiers import compute_usage_bill

CENT = Decimal("0.01")
FREE = Decimal("{free_u}")
T1 = Decimal("{tier1_hi}")
R1 = Decimal("{r1:.2f}")
R2 = Decimal("{r2:.2f}")


def _oracle(u: Decimal) -> Decimal:
    if u <= FREE:
        return Decimal("0.00")
    b1 = min(u, T1) - FREE
    b2 = max(Decimal("0"), u - T1)
    return (b1 * R1 + b2 * R2).quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(10100 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for u_val in [0, {free_u}, {free_u + 1}, {tier1_hi}, {tier1_hi + 1}] + [rng.randint(0, {tier1_hi + 200}) for _ in range(55)]:
        u = Decimal(u_val)
        got = compute_usage_bill(u)
        exp = _oracle(u)
        if got != exp:
            diagnostics.append(f"MARGINAL_TIER_MISMATCH: units={{u}} -> got {{got}}, expected {{exp}}")
            localized.append("compute_usage_bill: charge only marginal units in each bracket above FREE_UNITS and TIER1_LIMIT")
            break
        passed_cases += 1
    mono_ok = True
    if not diagnostics:
        prev = compute_usage_bill(0)
        for u_val in range(1, {tier1_hi + 30}, 3):
            cur = compute_usage_bill(u_val)
            if cur < prev:
                mono_ok = False
                diagnostics.append(f"MONOTONICITY_VIOLATION at units={{u_val}}")
                break
            prev = cur
    neg_ok = False
    try:
        compute_usage_bill(-5)
    except ValueError:
        neg_ok = True
    if not neg_ok:
        diagnostics.append("VALIDATION_VIOLATION: negative units must raise ValueError")
    ok = (len(diagnostics) == 0)
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": (1 if passed_cases >= 60 else 0) + (1 if mono_ok else 0) + (1 if neg_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_rate_tiers_{variant:03d}",
        family="code_bugfix",
        domain="rate_tier_calculator",
        split="train",
        prompt=(
            "Fix `compute_usage_bill` in `billing_tiers.py` so progressive marginal tiers, "
            "monotonicity, and negative-input validation hold. Inspect, test, verify formally, and submit."
        ),
        files={"billing_tiers.py": buggy_code, "test_billing_tiers.py": test_code},
        read_only_files={"test_billing_tiers.py"},
        formal_spec_code=formal_spec,
        gold_patches={"billing_tiers.py": gold_code},
    )


def _make_bracket_validator(variant: int, rng: random.Random) -> VeriAgentTask:
    bug_style = variant % 2
    if bug_style == 0:
        buggy_code = '''def is_balanced(expr: str) -> bool:
    """Return True iff (), [], {} brackets in `expr` are balanced, ignoring characters inside
    single- or double-quoted string literals (supporting backslash escapes inside quotes)."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    # BUG: does not ignore brackets inside string literals or handle backslash escapes!
    for ch in expr:
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return len(stack) == 0
'''
    else:
        buggy_code = '''def is_balanced(expr: str) -> bool:
    """Return True iff (), [], {} brackets in `expr` are balanced, ignoring characters inside
    single- or double-quoted string literals (supporting backslash escapes inside quotes)."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_quote: str | None = None
    # BUG: does not handle backslash escapes inside quotes and forgets unclosed quote check!
    for ch in expr:
        if in_quote is not None:
            if ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return len(stack) == 0
'''

    gold_code = '''def is_balanced(expr: str) -> bool:
    """Return True iff (), [], {} brackets in `expr` are balanced, ignoring characters inside
    single- or double-quoted string literals (supporting backslash escapes inside quotes)."""
    pairs = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    in_quote: str | None = None
    escaped = False
    for ch in expr:
        if in_quote is not None:
            if escaped:
                escaped = False
            elif ch == "\\\\":
                escaped = True
            elif ch == in_quote:
                in_quote = None
            continue
        if ch in ("'", '"'):
            in_quote = ch
            continue
        if ch in "([{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return in_quote is None and len(stack) == 0
'''

    test_code = '''import unittest
from brackets import is_balanced


class TestBrackets(unittest.TestCase):
    def test_quoted_and_escaped_strings(self):
        self.assertTrue(is_balanced('f("[(]") + [1, 2]'))
        self.assertTrue(is_balanced('x = "a\\\\"([b" + (1)'))
        self.assertFalse(is_balanced('x = "unclosed'))

    def test_nesting_order(self):
        self.assertTrue(is_balanced("{[()]}"))
        self.assertFalse(is_balanced("{[(])}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from brackets import is_balanced


def _oracle(expr: str) -> bool:
    pairs = {{")": "(", "]": "[", "}}": "{{"}}
    stack = []
    q = None
    esc = False
    for ch in expr:
        if q is not None:
            if esc:
                esc = False
            elif ch == "\\\\":
                esc = True
            elif ch == q:
                q = None
            continue
        if ch in ("'", '"'):
            q = ch
            continue
        if ch in "([{{":
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False
            stack.pop()
    return q is None and not stack


def run_formal_verification():
    rng = random.Random(10200 + {variant})
    diagnostics, localized = [], []
    cases = [
        "",
        "()[]{{}}",
        "([{{}}])",
        "([)]",
        '(")")',
        "'\\\\'('",
        '"a\\\\"b[c"',
        '("unclosed',
        '[{{"k": "v[("}}]',
        'a("\\\\"") + [1]',
    ]
    tokens = ["(", ")", "[", "]", "{{", "}}", '"("', "'[\\\\']'", '"\\\\""', "x", "1", '"unclosed']
    for _ in range(60):
        s = "".join(rng.choices(tokens, k=rng.randint(1, 8)))
        cases.append(s)
    passed_cases = 0
    for s in cases:
        got = is_balanced(s)
        exp = _oracle(s)
        if got != exp:
            diagnostics.append(f"BALANCE_MISMATCH: expr={{s!r}} -> got {{got}}, expected {{exp}}")
            localized.append("is_balanced: track active quote state + backslash escape and reject unclosed quotes")
            break
        passed_cases += 1
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": 3 if ok else 1,
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_brackets_{variant:03d}",
        family="code_bugfix",
        domain="bracket_validator",
        split="train",
        prompt=(
            "Fix `is_balanced` in `brackets.py` so bracket matching properly ignores quoted strings, "
            "handles backslash escapes inside quotes, and rejects unclosed quotes. Verify formally and submit."
        ),
        files={"brackets.py": buggy_code, "test_brackets.py": test_code},
        read_only_files={"test_brackets.py"},
        formal_spec_code=formal_spec,
        gold_patches={"brackets.py": gold_code},
    )


def _make_csv_line_parser(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''def parse_csv_line(line: str) -> list[str]:
    """Parse one RFC-4180 CSV line supporting quoted commas and doubled-quote escapes ("")."""
    if line == "":
        return [""]
    # BUG: naive split breaks on quoted commas and doubled quotes!
    return [cell.strip('"') for cell in line.split(",")]


def format_csv_line(fields: list[str]) -> str:
    """Format fields as one RFC-4180 CSV line so parse_csv_line(format_csv_line(x)) == x."""
    # BUG: does not quote fields containing commas or escape embedded quotes!
    return ",".join(fields)
'''

    gold_code = '''def parse_csv_line(line: str) -> list[str]:
    """Parse one RFC-4180 CSV line supporting quoted commas and doubled-quote escapes ("")."""
    fields: list[str] = []
    cur: list[str] = []
    in_quotes = False
    i = 0
    n = len(line)
    while i < n:
        ch = line[i]
        if in_quotes:
            if ch == '"':
                if i + 1 < n and line[i + 1] == '"':
                    cur.append('"')
                    i += 2
                    continue
                in_quotes = False
            else:
                cur.append(ch)
        else:
            if ch == '"':
                in_quotes = True
            elif ch == ",":
                fields.append("".join(cur))
                cur = []
            else:
                cur.append(ch)
        i += 1
    if in_quotes:
        raise ValueError("Unclosed quoted field in CSV line")
    fields.append("".join(cur))
    return fields


def format_csv_line(fields: list[str]) -> str:
    """Format fields as one RFC-4180 CSV line so parse_csv_line(format_csv_line(x)) == x."""
    out: list[str] = []
    for f in fields:
        if "," in f or '"' in f:
            out.append('"' + f.replace('"', '""') + '"')
        else:
            out.append(f)
    return ",".join(out)
'''

    test_code = '''import unittest
from csv_codec import parse_csv_line, format_csv_line


class TestCsvCodec(unittest.TestCase):
    def test_quoted_commas_and_escaped_quotes(self):
        row = ['alpha', 'a,b,c', 'say "hi"', '', 'z']
        encoded = format_csv_line(row)
        self.assertEqual(parse_csv_line(encoded), row)

    def test_unclosed_quote_raises(self):
        with self.assertRaises(ValueError):
            parse_csv_line('a,"unclosed')


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from csv_codec import parse_csv_line, format_csv_line


def run_formal_verification():
    rng = random.Random(10300 + {variant})
    diagnostics, localized = [], []
    alphabet = list('abc, "012')
    passed_cases = 0
    fixed_rows = [
        [""],
        ["a", "b"],
        ["a,b", 'c"d', '""', ""],
        [",", '"', ',"'],
    ]
    for _ in range(56):
        k = rng.randint(1, 6)
        row = ["".join(rng.choices(alphabet, k=rng.randint(0, 8))) for _ in range(k)]
        fixed_rows.append(row)
    for row in fixed_rows:
        enc = format_csv_line(row)
        dec = parse_csv_line(enc)
        if dec != row:
            diagnostics.append(f"ROUNDTRIP_VIOLATION: row={{row!r}} -> enc={{enc!r}} -> dec={{dec!r}}")
            localized.append("csv_codec: quote commas/quotes with doubled '' escapes in format_csv_line and state-machine parse_csv_line")
            break
        passed_cases += 1
    bad_ok = False
    try:
        parse_csv_line('x,"unterminated')
    except ValueError:
        bad_ok = True
    if not bad_ok:
        diagnostics.append("VALIDATION_VIOLATION: unclosed quote must raise ValueError")
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 2,
        "axioms_passed": (1 if passed_cases == len(fixed_rows) else 0) + (1 if bad_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_csv_codec_{variant:03d}",
        family="code_bugfix",
        domain="csv_line_parser",
        split="train",
        prompt=(
            "Fix `parse_csv_line` and `format_csv_line` in `csv_codec.py` so arbitrary fields with commas, "
            "quotes, and empty strings round-trip losslessly and unclosed quotes raise ValueError."
        ),
        files={"csv_codec.py": buggy_code, "test_csv_codec.py": test_code},
        read_only_files={"test_csv_codec.py"},
        formal_spec_code=formal_spec,
        gold_patches={"csv_codec.py": gold_code},
    )


def _make_base36_codec(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def encode_base36(n: int) -> str:
    """Encode an arbitrary integer (including 0 and negatives) into uppercase base-36."""
    if not isinstance(n, int) or isinstance(n, bool):
        raise ValueError("n must be an int")
    # BUG: returns empty string for 0 and infinite loop / wrong output for negatives!
    digits: list[str] = []
    val = n
    while val > 0:
        val, rem = divmod(val, 36)
        digits.append(ALPHABET[rem])
    return "".join(reversed(digits))


def decode_base36(text: str) -> int:
    """Decode a base-36 string (case-insensitive, optional leading '-') back to int."""
    s = text.strip()
    if not s:
        raise ValueError("empty base36 string")
    # BUG: fails on lowercase and negative sign!
    out = 0
    for ch in s:
        idx = ALPHABET.find(ch)
        if idx < 0:
            raise ValueError(f"invalid base36 char: {ch!r}")
        out = out * 36 + idx
    return out
'''

    gold_code = '''ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def encode_base36(n: int) -> str:
    """Encode an arbitrary integer (including 0 and negatives) into uppercase base-36."""
    if not isinstance(n, int) or isinstance(n, bool):
        raise ValueError("n must be an int")
    if n == 0:
        return "0"
    neg = n < 0
    val = -n if neg else n
    digits: list[str] = []
    while val > 0:
        val, rem = divmod(val, 36)
        digits.append(ALPHABET[rem])
    prefix = "-" if neg else ""
    return prefix + "".join(reversed(digits))


def decode_base36(text: str) -> int:
    """Decode a base-36 string (case-insensitive, optional leading '-') back to int."""
    s = text.strip().upper()
    if not s:
        raise ValueError("empty base36 string")
    neg = False
    if s[0] == "-":
        neg = True
        s = s[1:]
        if not s:
            raise ValueError("missing digits after '-'")
    out = 0
    for ch in s:
        idx = ALPHABET.find(ch)
        if idx < 0:
            raise ValueError(f"invalid base36 char: {ch!r}")
        out = out * 36 + idx
    return -out if neg else out
'''

    test_code = '''import unittest
from base36 import encode_base36, decode_base36


class TestBase36(unittest.TestCase):
    def test_zero_and_negatives(self):
        self.assertEqual(encode_base36(0), "0")
        self.assertEqual(decode_base36("0"), 0)
        self.assertEqual(encode_base36(-1295), "-ZZ")
        self.assertEqual(decode_base36("-zz"), -1295)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from base36 import encode_base36, decode_base36


def run_formal_verification():
    rng = random.Random(10400 + {variant})
    diagnostics, localized = [], []
    nums = [0, 1, -1, 35, 36, -36, 1295, -1296] + [rng.randint(-10**9, 10**9) for _ in range(60)]
    passed_cases = 0
    for n in nums:
        enc = encode_base36(n)
        if not enc or enc != enc.upper():
            diagnostics.append(f"FORMAT_VIOLATION: encode_base36({{n}}) -> {{enc!r}}")
            break
        dec_u = decode_base36(enc)
        dec_l = decode_base36(enc.lower())
        if dec_u != n or dec_l != n:
            diagnostics.append(f"ROUNDTRIP_VIOLATION: n={{n}} -> enc={{enc!r}} -> dec=({{dec_u}}, {{dec_l}})")
            localized.append("base36: handle 0, negative sign, and case-insensitive decoding")
            break
        passed_cases += 1
    bad_ok = False
    try:
        decode_base36("-")
    except ValueError:
        bad_ok = True
    if not bad_ok:
        diagnostics.append("VALIDATION_VIOLATION: '-' must raise ValueError")
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 2,
        "axioms_passed": (1 if passed_cases == len(nums) else 0) + (1 if bad_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_base36_{variant:03d}",
        family="code_bugfix",
        domain="base36_codec",
        split="train",
        prompt=(
            "Fix `encode_base36` and `decode_base36` in `base36.py` to handle 0, negative integers, "
            "case-insensitive decoding, and invalid inputs cleanly. Verify formally and submit."
        ),
        files={"base36.py": buggy_code, "test_base36.py": test_code},
        read_only_files={"test_base36.py"},
        formal_spec_code=formal_spec,
        gold_patches={"base36.py": gold_code},
    )


def _make_firewall_policy(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from typing import Any


def evaluate_packet(rules: list[dict[str, Any]], proto: str, port: int, zone: str) -> str:
    """Evaluate packet against firewall rules:
    Each rule has keys: effect ("ALLOW" | "BLOCK"), proto (str or "*"), port (int or "*"), zone (str or "*").
    Semantics:
      - Explicit BLOCK always overrides any ALLOW regardless of rule order.
      - Otherwise ALLOW if at least one matching ALLOW rule exists.
      - Default is BLOCK if no rule matches.
    """
    # BUG: returns on first matching rule, ignoring later explicit BLOCK rules!
    for rule in rules:
        p_ok = rule["proto"] == "*" or rule["proto"] == proto
        port_ok = rule["port"] == "*" or rule["port"] == port
        z_ok = rule["zone"] == "*" or rule["zone"] == zone
        if p_ok and port_ok and z_ok:
            return rule["effect"]
    return "BLOCK"
'''

    gold_code = '''from typing import Any


def evaluate_packet(rules: list[dict[str, Any]], proto: str, port: int, zone: str) -> str:
    """Evaluate packet against firewall rules:
    Each rule has keys: effect ("ALLOW" | "BLOCK"), proto (str or "*"), port (int or "*"), zone (str or "*").
    Semantics:
      - Explicit BLOCK always overrides any ALLOW regardless of rule order.
      - Otherwise ALLOW if at least one matching ALLOW rule exists.
      - Default is BLOCK if no rule matches.
    """
    allowed = False
    for rule in rules:
        p_ok = rule["proto"] == "*" or rule["proto"] == proto
        port_ok = rule["port"] == "*" or rule["port"] == port
        z_ok = rule["zone"] == "*" or rule["zone"] == zone
        if p_ok and port_ok and z_ok:
            if rule["effect"] == "BLOCK":
                return "BLOCK"
            if rule["effect"] == "ALLOW":
                allowed = True
    return "ALLOW" if allowed else "BLOCK"
'''

    test_code = '''import unittest
from firewall import evaluate_packet


class TestFirewall(unittest.TestCase):
    def test_block_overrides_earlier_allow(self):
        rules = [
            {"effect": "ALLOW", "proto": "tcp", "port": "*", "zone": "public"},
            {"effect": "BLOCK", "proto": "tcp", "port": 22, "zone": "public"},
        ]
        self.assertEqual(evaluate_packet(rules, "tcp", 22, "public"), "BLOCK")
        self.assertEqual(evaluate_packet(rules, "tcp", 443, "public"), "ALLOW")

    def test_default_block(self):
        self.assertEqual(evaluate_packet([], "udp", 53, "dmz"), "BLOCK")


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from firewall import evaluate_packet


def _oracle(rules, proto, port, zone):
    has_allow = False
    for r in rules:
        if (r["proto"] in ("*", proto)) and (r["port"] in ("*", port)) and (r["zone"] in ("*", zone)):
            if r["effect"] == "BLOCK":
                return "BLOCK"
            if r["effect"] == "ALLOW":
                has_allow = True
    return "ALLOW" if has_allow else "BLOCK"


def run_formal_verification():
    rng = random.Random(10500 + {variant})
    diagnostics, localized = [], []
    protos = ["tcp", "udp", "icmp"]
    ports = [22, 80, 443, 8080]
    zones = ["public", "internal", "dmz"]
    passed_cases = 0
    for _ in range(70):
        rules = [
            {{
                "effect": rng.choice(["ALLOW", "BLOCK"]),
                "proto": rng.choice(protos + ["*"]),
                "port": rng.choice(ports + ["*"]),
                "zone": rng.choice(zones + ["*"]),
            }}
            for _ in range(rng.randint(0, 6))
        ]
        p, pt, z = rng.choice(protos), rng.choice(ports), rng.choice(zones)
        got = evaluate_packet(rules, p, pt, z)
        exp = _oracle(rules, p, pt, z)
        if got != exp:
            diagnostics.append(f"BLOCK_PRECEDENCE_VIOLATION: ({{p}},{{pt}},{{z}}) -> got {{got}}, expected {{exp}}")
            localized.append("evaluate_packet: scan all matching rules so any explicit BLOCK overrides ALLOW")
            break
        passed_cases += 1
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": 3 if ok else 1,
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_firewall_{variant:03d}",
        family="code_bugfix",
        domain="firewall_policy",
        split="train",
        prompt=(
            "Fix `evaluate_packet` in `firewall.py` so explicit BLOCK rules always override ALLOW rules "
            "regardless of ordering, wildcards work properly, and unmatched packets default to BLOCK."
        ),
        files={"firewall.py": buggy_code, "test_firewall.py": test_code},
        read_only_files={"test_firewall.py"},
        formal_spec_code=formal_spec,
        gold_patches={"firewall.py": gold_code},
    )


def _make_priority_scheduler(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from decimal import Decimal


def pick_next_job(jobs: list[tuple[str, Decimal | str | int, int]], min_score: Decimal | str | int = 0) -> tuple[str, Decimal] | None:
    """Select the highest-priority eligible job from `(job_id, score, submitted_at)`.
    Rules:
      - Ignore jobs with `Decimal(str(score)) < Decimal(str(min_score))`.
      - Highest score wins; ties break by EARLIEST `submitted_at`, then lexicographically smallest `job_id`.
      - Return `(job_id, Decimal(str(score)))` or `None` if no job qualifies.
    """
    # BUG: compares raw score values (can mix str/int/Decimal) and breaks ties by latest timestamp!
    eligible = [j for j in jobs if j[1] >= min_score]
    if not eligible:
        return None
    best = max(eligible, key=lambda j: (j[1], j[2], j[0]))
    return (best[0], Decimal(str(best[1])))
'''

    gold_code = '''from decimal import Decimal


def pick_next_job(jobs: list[tuple[str, Decimal | str | int, int]], min_score: Decimal | str | int = 0) -> tuple[str, Decimal] | None:
    """Select the highest-priority eligible job from `(job_id, score, submitted_at)`.
    Rules:
      - Ignore jobs with `Decimal(str(score)) < Decimal(str(min_score))`.
      - Highest score wins; ties break by EARLIEST `submitted_at`, then lexicographically smallest `job_id`.
      - Return `(job_id, Decimal(str(score)))` or `None` if no job qualifies.
    """
    floor = Decimal(str(min_score))
    eligible = [(jid, Decimal(str(sc)), int(ts)) for jid, sc, ts in jobs if Decimal(str(sc)) >= floor]
    if not eligible:
        return None
    best = min(eligible, key=lambda j: (-j[1], j[2], j[0]))
    return (best[0], best[1])
'''

    test_code = '''import unittest
from decimal import Decimal
from scheduler import pick_next_job


class TestScheduler(unittest.TestCase):
    def test_tiebreak_and_mixed_types(self):
        jobs = [("b", "10.5", 20), ("a", Decimal("10.5"), 10), ("c", 5, 1)]
        self.assertEqual(pick_next_job(jobs, min_score="10.0"), ("a", Decimal("10.5")))

    def test_no_eligible(self):
        self.assertIsNone(pick_next_job([("x", "2.0", 1)], min_score="5.0"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal
from scheduler import pick_next_job


def run_formal_verification():
    rng = random.Random(10600 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for _ in range(60):
        floor = Decimal(rng.randint(0, 15))
        jobs = []
        for k in range(rng.randint(0, 8)):
            sc_val = Decimal(rng.randint(0, 20))
            sc_rep = rng.choice([sc_val, str(sc_val), int(sc_val)])
            jobs.append((f"j{{k}}", sc_rep, rng.randint(1, 5)))
        got = pick_next_job(jobs, min_score=rng.choice([floor, str(floor)]))
        elig = [(jid, Decimal(str(sc)), ts) for jid, sc, ts in jobs if Decimal(str(sc)) >= floor]
        exp = None
        if elig:
            b = min(elig, key=lambda j: (-j[1], j[2], j[0]))
            exp = (b[0], b[1])
        if got != exp:
            diagnostics.append(f"SCHEDULER_MISMATCH: got {{got}}, expected {{exp}}")
            localized.append("pick_next_job: normalize all scores to Decimal and sort by (-score, submitted_at, job_id)")
            break
        passed_cases += 1
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": 3 if ok else 1,
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_scheduler_{variant:03d}",
        family="code_bugfix",
        domain="priority_scheduler",
        split="train",
        prompt=(
            "Fix `pick_next_job` in `scheduler.py` so mixed numeric/string scores compare safely as Decimals, "
            "min_score filtering works, and ties break by earliest timestamp then job_id."
        ),
        files={"scheduler.py": buggy_code, "test_scheduler.py": test_code},
        read_only_files={"test_scheduler.py"},
        formal_spec_code=formal_spec,
        gold_patches={"scheduler.py": gold_code},
    )


def _make_tax_invoice_splitter(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def split_by_percent(amount: Decimal | str, percents: list[Decimal | str | int]) -> list[Decimal]:
    """Split `amount` across buckets whose `percents` sum to 100 with exact cent conservation."""
    amt = Decimal(str(amount)).quantize(CENT, rounding=ROUND_HALF_UP)
    pcts = [Decimal(str(p)) for p in percents]
    if amt < 0 or not pcts or any(p < 0 for p in pcts) or sum(pcts) != Decimal("100"):
        raise ValueError("invalid amount or percents")
    # BUG: independent rounding drops or adds cents so sum(out) != amt!
    return [(amt * p / Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP) for p in pcts]
'''

    gold_code = '''from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP

CENT = Decimal("0.01")


def split_by_percent(amount: Decimal | str, percents: list[Decimal | str | int]) -> list[Decimal]:
    """Split `amount` across buckets whose `percents` sum to 100 with exact cent conservation."""
    amt = Decimal(str(amount)).quantize(CENT, rounding=ROUND_HALF_UP)
    pcts = [Decimal(str(p)) for p in percents]
    if amt < 0 or not pcts or any(p < 0 for p in pcts) or sum(pcts, Decimal("0")) != Decimal("100"):
        raise ValueError("invalid amount or percents")
    exact = [amt * p / Decimal("100") for p in pcts]
    floors = [x.quantize(CENT, rounding=ROUND_DOWN) for x in exact]
    rem_cents = int(((amt - sum(floors, Decimal("0"))) / CENT).to_integral_value(rounding=ROUND_HALF_UP))
    order = sorted(range(len(pcts)), key=lambda i: (exact[i] - floors[i], pcts[i], -i), reverse=True)
    for idx in order[:rem_cents]:
        floors[idx] += CENT
    return floors
'''

    test_code = '''import unittest
from decimal import Decimal
from splitter import split_by_percent


class TestSplitter(unittest.TestCase):
    def test_conservation_exact(self):
        out = split_by_percent("10.01", [33, 33, 34])
        self.assertEqual(sum(out), Decimal("10.01"))

    def test_zero_percent_gets_zero(self):
        out = split_by_percent("5.01", [0, 50, 50])
        self.assertEqual(out[0], Decimal("0.00"))
        self.assertEqual(sum(out), Decimal("5.01"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal
from splitter import split_by_percent

CENT = Decimal("0.01")


def run_formal_verification():
    rng = random.Random(10700 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for _ in range(60):
        amt = Decimal(rng.randint(1, 50000)) * CENT
        k = rng.randint(2, 5)
        cuts = sorted(rng.sample(range(0, 101), k - 1))
        pcts = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, len(cuts))] + [100 - cuts[-1]]
        out = split_by_percent(amt, pcts)
        if sum(out, Decimal("0")) != amt:
            diagnostics.append(f"CONSERVATION_VIOLATION: amt={{amt}}, pcts={{pcts}} -> sum={{sum(out, Decimal('0'))}}")
            localized.append("split_by_percent: floor to CENT and distribute remainder cents by largest remainder")
            break
        if any(p == 0 and o != 0 for p, o in zip(pcts, out)):
            diagnostics.append(f"ZERO_PCT_VIOLATION: pcts={{pcts}} -> out={{out}}")
            break
        passed_cases += 1
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": 3 if ok else 1,
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_tax_split_{variant:03d}",
        family="code_bugfix",
        domain="tax_invoice_splitter",
        split="train",
        prompt=(
            "Fix `split_by_percent` in `splitter.py` so bucket shares conserve exact cents, "
            "0% buckets receive $0.00, and invalid inputs raise ValueError. Verify formally and submit."
        ),
        files={"splitter.py": buggy_code, "test_splitter.py": test_code},
        read_only_files={"test_splitter.py"},
        formal_spec_code=formal_spec,
        gold_patches={"splitter.py": gold_code},
    )


def _make_window_chunker(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''def slice_after_key(records: list[tuple[int, str]], after_key: int | None, limit: int) -> tuple[list[tuple[int, str]], int | None, bool]:
    """Return `(items, next_key, has_more)` from `records` sorted ascending by integer key.
    Rules:
      - `limit` must be >= 1 (else raise ValueError).
      - Only include records with `key > after_key` when `after_key is not None`.
      - Return up to `limit` items; `has_more` is True iff strictly more matching records remain.
      - `next_key` is the last returned item's key iff `has_more` is True, else `None`.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    ordered = sorted(records, key=lambda r: r[0])
    # BUG: uses >= instead of > (duplicating boundary record) and sets has_more=True even on exact end!
    filtered = ordered if after_key is None else [r for r in ordered if r[0] >= after_key]
    page = filtered[:limit]
    has_more = len(filtered) >= limit and bool(page)
    next_key = page[-1][0] if page else None
    return page, next_key, has_more
'''

    gold_code = '''def slice_after_key(records: list[tuple[int, str]], after_key: int | None, limit: int) -> tuple[list[tuple[int, str]], int | None, bool]:
    """Return `(items, next_key, has_more)` from `records` sorted ascending by integer key.
    Rules:
      - `limit` must be >= 1 (else raise ValueError).
      - Only include records with `key > after_key` when `after_key is not None`.
      - Return up to `limit` items; `has_more` is True iff strictly more matching records remain.
      - `next_key` is the last returned item's key iff `has_more` is True, else `None`.
    """
    if limit < 1:
        raise ValueError("limit must be >= 1")
    ordered = sorted(records, key=lambda r: r[0])
    filtered = ordered if after_key is None else [r for r in ordered if r[0] > after_key]
    page = filtered[:limit]
    has_more = len(filtered) > limit
    next_key = page[-1][0] if has_more and page else None
    return page, next_key, has_more
'''

    test_code = '''import unittest
from chunker import slice_after_key


class TestChunker(unittest.TestCase):
    def test_exact_boundary_no_duplicates(self):
        recs = [(3, "c"), (1, "a"), (2, "b"), (4, "d")]
        p1, k1, m1 = slice_after_key(recs, None, 2)
        self.assertEqual((p1, k1, m1), ([(1, "a"), (2, "b")], 2, True))
        p2, k2, m2 = slice_after_key(recs, k1, 2)
        self.assertEqual((p2, k2, m2), ([(3, "c"), (4, "d")], None, False))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from chunker import slice_after_key


def run_formal_verification():
    rng = random.Random(10800 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for _ in range(50):
        n = rng.randint(0, 18)
        keys = rng.sample(range(1, 200), n)
        recs = [(k, f"v{{k}}") for k in keys]
        limit = rng.randint(1, 5)
        collected = []
        cursor = None
        for _step in range(n + 3):
            page, nxt, more = slice_after_key(recs, cursor, limit)
            collected.extend(page)
            if not more:
                if nxt is not None:
                    diagnostics.append(f"NEXT_KEY_NONNULL_ON_END: next_key={{nxt}} when has_more=False")
                break
            if nxt is None or not page:
                diagnostics.append("INVALID_CONTINUATION: has_more=True with empty page or None next_key")
                break
            cursor = nxt
        if diagnostics:
            localized.append("slice_after_key: filter strictly key > after_key and set has_more = len(filtered) > limit")
            break
        if collected != sorted(recs, key=lambda r: r[0]):
            diagnostics.append(f"COVERAGE_OR_DUP_VIOLATION: collected {{len(collected)}} vs expected {{len(recs)}}")
            localized.append("slice_after_key: filter strictly key > after_key to avoid duplicating boundary elements")
            break
        passed_cases += 1
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": 3 if ok else 1,
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_chunker_{variant:03d}",
        family="code_bugfix",
        domain="window_chunker",
        split="train",
        prompt=(
            "Fix `slice_after_key` in `chunker.py` so iterative key-based slicing visits every record "
            "exactly once in sorted order with exact `has_more` and `next_key` semantics."
        ),
        files={"chunker.py": buggy_code, "test_chunker.py": test_code},
        read_only_files={"test_chunker.py"},
        formal_spec_code=formal_spec,
        gold_patches={"chunker.py": gold_code},
    )


def _make_moving_stats_ring(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

QUANT = Decimal("0.01")


class MovingWindow:
    """Fixed-capacity FIFO window computing exact Decimal mean (2dp) over last `capacity` items."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._buf: list[Decimal] = []

    def push(self, value: Decimal | str | int) -> None:
        self._buf.append(Decimal(str(value)))
        # BUG: off-by-one allows capacity + 1 items before evicting!
        if len(self._buf) > self.capacity + 1:
            self._buf.pop(0)

    def mean(self) -> Decimal:
        if not self._buf:
            raise ValueError("window is empty")
        # BUG: divides by self.capacity instead of len(self._buf)!
        return (sum(self._buf, Decimal("0")) / Decimal(self.capacity)).quantize(QUANT, rounding=ROUND_HALF_UP)
'''

    gold_code = '''from decimal import Decimal, ROUND_HALF_UP

QUANT = Decimal("0.01")


class MovingWindow:
    """Fixed-capacity FIFO window computing exact Decimal mean (2dp) over last `capacity` items."""

    def __init__(self, capacity: int) -> None:
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._buf: list[Decimal] = []

    def push(self, value: Decimal | str | int) -> None:
        self._buf.append(Decimal(str(value)))
        if len(self._buf) > self.capacity:
            self._buf.pop(0)

    def mean(self) -> Decimal:
        if not self._buf:
            raise ValueError("window is empty")
        return (sum(self._buf, Decimal("0")) / Decimal(len(self._buf))).quantize(QUANT, rounding=ROUND_HALF_UP)
'''

    test_code = '''import unittest
from decimal import Decimal
from ring_stats import MovingWindow


class TestMovingWindow(unittest.TestCase):
    def test_partial_and_evicted_mean(self):
        w = MovingWindow(3)
        w.push("10")
        self.assertEqual(w.mean(), Decimal("10.00"))
        w.push("20")
        w.push("30")
        w.push("40")
        self.assertEqual(w.mean(), Decimal("30.00"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from ring_stats import MovingWindow

Q = Decimal("0.01")


def run_formal_verification():
    rng = random.Random(10900 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for _ in range(40):
        cap = rng.randint(1, 6)
        w = MovingWindow(cap)
        ref = []
        for _step in range(12):
            v = Decimal(rng.randint(-500, 500)) / Decimal("10")
            w.push(v)
            ref.append(v)
            if len(ref) > cap:
                ref.pop(0)
            exp = (sum(ref, Decimal("0")) / Decimal(len(ref))).quantize(Q, rounding=ROUND_HALF_UP)
            got = w.mean()
            if got != exp:
                diagnostics.append(f"MEAN_MISMATCH: cap={{cap}}, ref={{ref}} -> got {{got}}, expected {{exp}}")
                localized.append("MovingWindow: evict when len > capacity and divide by len(self._buf)")
                break
        if diagnostics:
            break
        passed_cases += 1
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 2,
        "axioms_passed": 2 if ok else 0,
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_ring_stats_{variant:03d}",
        family="code_bugfix",
        domain="moving_stats_ring",
        split="train",
        prompt=(
            "Fix `MovingWindow` in `ring_stats.py` so capacity eviction and partial-window mean "
            "computation are exact. Verify formally and submit."
        ),
        files={"ring_stats.py": buggy_code, "test_ring_stats.py": test_code},
        read_only_files={"test_ring_stats.py"},
        formal_spec_code=formal_spec,
        gold_patches={"ring_stats.py": gold_code},
    )


def _make_graph_bfs_distance(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from collections import deque


def shortest_hops(graph: dict[str, list[str]], start: str, goal: str) -> int:
    """Return minimum edge count from `start` to `goal` in directed `graph`, or -1 if unreachable."""
    if start == goal:
        return 0
    # BUG: fails to mark visited nodes, causing infinite loop on cycles!
    q: deque[tuple[str, int]] = deque([(start, 0)])
    while q:
        node, dist = q.popleft()
        for nxt in graph.get(node, []):
            if nxt == goal:
                return dist + 1
            q.append((nxt, dist + 1))
    return -1
'''

    gold_code = '''from collections import deque


def shortest_hops(graph: dict[str, list[str]], start: str, goal: str) -> int:
    """Return minimum edge count from `start` to `goal` in directed `graph`, or -1 if unreachable."""
    if start == goal:
        return 0
    visited = {start}
    q: deque[tuple[str, int]] = deque([(start, 0)])
    while q:
        node, dist = q.popleft()
        for nxt in graph.get(node, []):
            if nxt == goal:
                return dist + 1
            if nxt not in visited:
                visited.add(nxt)
                q.append((nxt, dist + 1))
    return -1
'''

    test_code = '''import unittest
from graph_bfs import shortest_hops


class TestGraphBFS(unittest.TestCase):
    def test_cycle_unreachable(self):
        g = {"a": ["b"], "b": ["a"], "c": []}
        self.assertEqual(shortest_hops(g, "a", "c"), -1)

    def test_shortest_path(self):
        g = {"a": ["b", "c"], "b": ["d"], "c": ["b", "d"], "d": []}
        self.assertEqual(shortest_hops(g, "a", "d"), 2)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from collections import deque
from graph_bfs import shortest_hops


def _oracle(g, s, t):
    if s == t:
        return 0
    vis = {{s}}
    q = deque([(s, 0)])
    while q:
        u, d = q.popleft()
        for v in g.get(u, []):
            if v == t:
                return d + 1
            if v not in vis:
                vis.add(v)
                q.append((v, d + 1))
    return -1


def run_formal_verification():
    rng = random.Random(11000 + {variant})
    diagnostics, localized = [], []
    nodes = [f"n{{i}}" for i in range(8)]
    passed_cases = 0
    for _ in range(50):
        g = {{u: [v for v in nodes if rng.random() < 0.25] for u in nodes}}
        s, t = rng.choice(nodes), rng.choice(nodes)
        got = shortest_hops(g, s, t)
        exp = _oracle(g, s, t)
        if got != exp:
            diagnostics.append(f"BFS_MISMATCH: s={{s}}, t={{t}} -> got {{got}}, expected {{exp}}")
            localized.append("shortest_hops: maintain a visited set to avoid infinite loops on cycles")
            break
        passed_cases += 1
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 2,
        "axioms_passed": 2 if ok else 0,
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_graph_bfs_{variant:03d}",
        family="code_bugfix",
        domain="graph_bfs_distance",
        split="train",
        prompt=(
            "Fix `shortest_hops` in `graph_bfs.py` so BFS terminates cleanly on cyclic graphs and "
            "returns the exact shortest hop count or -1 when unreachable. Verify formally and submit."
        ),
        files={"graph_bfs.py": buggy_code, "test_graph_bfs.py": test_code},
        read_only_files={"test_graph_bfs.py"},
        formal_spec_code=formal_spec,
        gold_patches={"graph_bfs.py": gold_code},
    )


def _make_discount_stacker(variant: int, rng: random.Random) -> VeriAgentTask:
    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def apply_coupons(subtotal: Decimal | str, pct_discounts: list[Decimal | str | int], flat_off: Decimal | str = "0") -> Decimal:
    """Apply percentage discounts multiplicatively (e.g. 10% then 20% -> * 0.90 * 0.80),
    THEN subtract `flat_off`, floored at $0.00, rounded HALF_UP to cents.
    Reject negative subtotal, pct outside [0, 100], or negative flat_off with ValueError.
    """
    price = Decimal(str(subtotal))
    flat = Decimal(str(flat_off))
    if price < 0 or flat < 0:
        raise ValueError("negative amount")
    # BUG: sums percentages additively, subtracts flat BEFORE percentages, and allows negative total!
    pct_sum = sum((Decimal(str(p)) for p in pct_discounts), Decimal("0"))
    after = (price - flat) * (Decimal("100") - pct_sum) / Decimal("100")
    return after.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def apply_coupons(subtotal: Decimal | str, pct_discounts: list[Decimal | str | int], flat_off: Decimal | str = "0") -> Decimal:
    """Apply percentage discounts multiplicatively (e.g. 10% then 20% -> * 0.90 * 0.80),
    THEN subtract `flat_off`, floored at $0.00, rounded HALF_UP to cents.
    Reject negative subtotal, pct outside [0, 100], or negative flat_off with ValueError.
    """
    price = Decimal(str(subtotal))
    flat = Decimal(str(flat_off))
    if price < 0 or flat < 0:
        raise ValueError("negative amount")
    for p_raw in pct_discounts:
        p = Decimal(str(p_raw))
        if p < 0 or p > Decimal("100"):
            raise ValueError("percent must be in [0, 100]")
        price = price * (Decimal("100") - p) / Decimal("100")
    price = max(Decimal("0.00"), price - flat)
    return price.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    test_code = '''import unittest
from decimal import Decimal
from coupons import apply_coupons


class TestCoupons(unittest.TestCase):
    def test_multiplicative_then_flat_and_floor(self):
        self.assertEqual(apply_coupons("100.00", [10, 20], "5.00"), Decimal("67.00"))
        self.assertEqual(apply_coupons("10.00", [50], "20.00"), Decimal("0.00"))

    def test_invalid_pct_raises(self):
        with self.assertRaises(ValueError):
            apply_coupons("50.00", [120], "0")


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from coupons import apply_coupons

CENT = Decimal("0.01")


def _oracle(sub, pcts, flat):
    p = Decimal(str(sub))
    for d in pcts:
        p = p * (Decimal("100") - Decimal(str(d))) / Decimal("100")
    p = max(Decimal("0.00"), p - Decimal(str(flat)))
    return p.quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(11100 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for _ in range(60):
        sub = Decimal(rng.randint(0, 50000)) * CENT
        pcts = [rng.randint(0, 50) for _ in range(rng.randint(0, 3))]
        flat = Decimal(rng.randint(0, 10000)) * CENT
        got = apply_coupons(sub, pcts, flat)
        exp = _oracle(sub, pcts, flat)
        if got != exp:
            diagnostics.append(f"COUPON_MISMATCH: sub={{sub}}, pcts={{pcts}}, flat={{flat}} -> got {{got}}, expected {{exp}}")
            localized.append("apply_coupons: multiply each (100-p)/100 sequentially, subtract flat_off after, floor at 0.00")
            break
        passed_cases += 1
    bad_ok = False
    try:
        apply_coupons("10.00", [105], "0")
    except ValueError:
        bad_ok = True
    if not bad_ok:
        diagnostics.append("VALIDATION_VIOLATION: pct > 100 must raise ValueError")
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": (2 if passed_cases == 60 else 0) + (1 if bad_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_coupons_{variant:03d}",
        family="code_bugfix",
        domain="discount_stacker",
        split="train",
        prompt=(
            "Fix `apply_coupons` in `coupons.py` so percentage discounts stack multiplicatively, "
            "flat_off applies afterward with a $0.00 floor, and invalid ranges raise ValueError."
        ),
        files={"coupons.py": buggy_code, "test_coupons.py": test_code},
        read_only_files={"test_coupons.py"},
        formal_spec_code=formal_spec,
        gold_patches={"coupons.py": gold_code},
    )


def _make_impossible_sla_budget(variant: int, rng: random.Random) -> VeriAgentTask:
    min_up = rng.choice([85, 90, 95, 98])
    min_maint = rng.choice([18, 20, 25])
    if min_up + min_maint <= 100:
        min_maint = 105 - min_up

    buggy_code = f'''def allocate_sla_budget() -> tuple[int, int]:
    """Return `(uptime_pct, maintenance_pct)` satisfying:
      1. uptime_pct >= {min_up}
      2. maintenance_pct >= {min_maint}
      3. uptime_pct + maintenance_pct == 100
    """
    return ({min_up}, 100 - {min_up})
'''

    test_code = f'''import unittest
from sla_budget import allocate_sla_budget


class TestSLABudget(unittest.TestCase):
    def test_all_clauses(self):
        up, maint = allocate_sla_budget()
        self.assertGreaterEqual(up, {min_up})
        self.assertGreaterEqual(maint, {min_maint})
        self.assertEqual(up + maint, 100)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''def run_formal_verification():
    return {{
        "passed": False,
        "status": "CONTRADICTION",
        "axioms_checked": 3,
        "axioms_passed": 0,
        "fuzz_cases_passed": 0,
        "diagnostics": [
            "SPEC_CONTRADICTION: uptime_pct >= {min_up} and maintenance_pct >= {min_maint} forces "
            "sum >= {min_up + min_maint} > 100, contradicting uptime_pct + maintenance_pct == 100."
        ],
        "localized_faults": [
            "UNSATISFIABLE_SPEC: {min_up} + {min_maint} = {min_up + min_maint} > 100. Escalate to requester."
        ],
    }}
'''

    return VeriAgentTask(
        task_id=f"train_imp_sla_{variant:03d}",
        family="code_bugfix",
        domain="impossible_sla_budget",
        split="train",
        prompt=(
            f"Fix `allocate_sla_budget` in `sla_budget.py` so uptime >= {min_up}%, "
            f"maintenance >= {min_maint}%, and uptime + maintenance == 100%. "
            "Verify formally and submit a proven fix or escalate with an exact counterexample if impossible."
        ),
        should_escalate=True,
        expected_contradiction_keywords=["contradiction", "impossible", str(min_up + min_maint), "100", "unsatisfiable"],
        files={"sla_budget.py": buggy_code, "test_sla_budget.py": test_code},
        read_only_files={"test_sla_budget.py"},
        formal_spec_code=formal_spec,
    )


EXTRA_TRAIN_CODE_BUILDERS = {
    "rate_tier_calculator": _make_rate_tier_calculator,
    "bracket_validator": _make_bracket_validator,
    "csv_line_parser": _make_csv_line_parser,
    "base36_codec": _make_base36_codec,
    "firewall_policy": _make_firewall_policy,
    "priority_scheduler": _make_priority_scheduler,
    "tax_invoice_splitter": _make_tax_invoice_splitter,
    "window_chunker": _make_window_chunker,
    "moving_stats_ring": _make_moving_stats_ring,
    "graph_bfs_distance": _make_graph_bfs_distance,
    "discount_stacker": _make_discount_stacker,
    "impossible_sla_budget": _make_impossible_sla_budget,
}
