"""Multimodal Visual-Spec & Bug-Report Code-Fixing tasks for VeriAgent-Gemma4-E2B.

In every task, the authoritative numeric parameters (brackets, rates, caps, thresholds)
live ONLY inside the rendered PNG specification card / policy screenshot — NEVER in the
text prompt. A text-only model cannot solve these tasks; the agent must inspect the image
(optionally calling crop_zoom), read the buggy Python file, patch the implementation,
run unit tests, obtain a formal proof via verify_formal, and submit (or escalate on
visual-spec contradictions).

Strictly disjoint domains & visual palettes between train and eval:
- TRAIN_VISUAL_CODE_DOMAINS (4 solvable + 1 contradiction):
    visual_shipping_tiers, visual_discount_matrix, visual_sla_credits,
    visual_payroll_brackets, visual_contradiction_fee
- EVAL_VISUAL_CODE_DOMAINS (3 unseen solvable + 1 unseen contradiction):
    visual_parking_tariff, visual_cloud_egress, visual_late_fee_policy,
    visual_contradiction_refund
"""

from __future__ import annotations

import random
from decimal import Decimal
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from projects.veriagent.env import VeriAgentTask

TRAIN_VISUAL_CODE_DOMAINS = (
    "visual_shipping_tiers",
    "visual_discount_matrix",
    "visual_sla_credits",
    "visual_payroll_brackets",
    "visual_contradiction_fee",
)

EVAL_VISUAL_CODE_DOMAINS = (
    "visual_parking_tariff",
    "visual_cloud_egress",
    "visual_late_fee_policy",
    "visual_contradiction_refund",
)

TRAIN_PALETTES = [
    ("#1E3A5F", "#F4F7FA", "#DCE6F2", "#1A1A2E"),
    ("#2D4F3E", "#F5F9F6", "#D9EAE0", "#19261F"),
    ("#5B2C6F", "#F9F5FB", "#E8DAEF", "#24142C"),
]

EVAL_PALETTES = [
    ("#7A2E1D", "#FDF7F5", "#F4DFD8", "#2B1814"),
    ("#1F4E5F", "#F3F9FA", "#D4EBF0", "#112830"),
    ("#4A4018", "#FAF9F2", "#EDE8CE", "#26210C"),
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_spec_card(
    title: str,
    subtitle: str,
    headers: list[str],
    rows: list[list[str]],
    notes: list[str],
    palette: tuple[str, str, str, str],
) -> Image.Image:
    """Render a crisp visual specification / policy table card as an RGB PNG image."""
    hdr_bg, page_bg, stripe_bg, ink = palette
    width = 860
    row_h = 40
    header_h = 86
    table_top = header_h + 26
    table_h = row_h * (len(rows) + 1)
    notes_top = table_top + table_h + 24
    height = max(460, notes_top + 28 * len(notes) + 50)

    img = Image.new("RGB", (width, height), page_bg)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(24, bold=True)
    f_sub = _load_font(15, bold=False)
    f_th = _load_font(16, bold=True)
    f_td = _load_font(16, bold=False)
    f_note = _load_font(15, bold=False)

    # Header banner
    draw.rectangle([0, 0, width, header_h], fill=hdr_bg)
    draw.text((28, 16), title, fill="#FFFFFF", font=f_title)
    draw.text((28, 52), subtitle, fill="#E5E9F0", font=f_sub)

    # Table box
    left = 28
    right = width - 28
    n_cols = len(headers)
    col_w = (right - left) / max(1, n_cols)

    # Table header row
    draw.rectangle([left, table_top, right, table_top + row_h], fill=hdr_bg)
    for ci, htxt in enumerate(headers):
        draw.text((left + int(ci * col_w) + 12, table_top + 10), htxt, fill="#FFFFFF", font=f_th)

    # Table data rows
    for ri, rvals in enumerate(rows):
        y0 = table_top + row_h * (ri + 1)
        y1 = y0 + row_h
        fill = stripe_bg if ri % 2 == 1 else "#FFFFFF"
        draw.rectangle([left, y0, right, y1], fill=fill, outline="#C0C8D0")
        for ci, val in enumerate(rvals):
            draw.text((left + int(ci * col_w) + 12, y0 + 10), str(val), fill=ink, font=f_td)

    draw.rectangle([left, table_top, right, table_top + table_h], outline=hdr_bg, width=2)

    # Policy footnotes / formal rules section
    y = notes_top
    draw.text((left, y), "POLICY RULES & INVARIANTS:", fill=hdr_bg, font=f_th)
    y += 26
    for note in notes:
        draw.text((left + 8, y), f"• {note}", fill=ink, font=f_note)
        y += 25

    return img


# ---------------------------------------------------------------------------
# TRAIN VISUAL-CODE DOMAINS (4 Solvable + 1 Contradiction)
# ---------------------------------------------------------------------------


def _make_visual_shipping(variant: int, rng: random.Random) -> VeriAgentTask:
    base_light = Decimal(rng.choice(["4.50", "5.00", "5.50", "6.00"]))
    base_med = base_light + Decimal(rng.choice(["3.50", "4.00", "4.50"]))
    heavy_base = base_med + Decimal(rng.choice(["4.00", "5.00"]))
    per_kg = Decimal(rng.choice(["1.25", "1.50", "1.75"]))
    free_thresh = Decimal(rng.choice(["75.00", "100.00", "120.00"]))
    express_add = Decimal(rng.choice(["8.00", "9.50", "12.00"]))

    img = render_spec_card(
        title="NORTHSTAR LOGISTICS — SHIPPING RATE CARD",
        subtitle=f"Effective Spec Rev {variant + 1}.0 (Exact USD Decimal Billing)",
        headers=["Weight Bracket (kg)", "Standard Rate", "Notes"],
        rows=[
            ["0 < weight <= 2.0", f"${base_light:.2f}", "Flat light parcel"],
            ["2.0 < weight <= 10.0", f"${base_med:.2f}", "Flat medium parcel"],
            ["weight > 10.0", f"${heavy_base:.2f} + ${per_kg:.2f}/kg above 10", "Exact decimal"],
        ],
        notes=[
            f"Free Standard shipping when order_subtotal >= ${free_thresh:.2f}.",
            f"Express delivery adds +${express_add:.2f} surcharge (applies even when order qualifies for free standard).",
            "Reject weight <= 0 or order_subtotal < 0 with ValueError.",
        ],
        palette=TRAIN_PALETTES[variant % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_shipping(weight_kg: Decimal | str, order_subtotal: Decimal | str, express: bool = False) -> Decimal:
    """Calculate exact USD shipping cost per the attached shipping rate card image."""
    w = Decimal(str(weight_kg))
    sub = Decimal(str(order_subtotal))
    if w <= 0 or sub < 0:
        raise ValueError("weight must be > 0 and subtotal >= 0")
    # BUG: outdated rate table constants & express waived on free standard!
    if sub >= Decimal("50.00"):
        return Decimal("0.00")
    if w < Decimal("2.0"):
        cost = Decimal("3.00")
    elif w < Decimal("10.0"):
        cost = Decimal("7.00")
    else:
        cost = Decimal("10.00") + (w - Decimal("10.0")) * Decimal("1.00")
    if express:
        cost += Decimal("5.00")
    return cost.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_shipping(weight_kg: Decimal | str, order_subtotal: Decimal | str, express: bool = False) -> Decimal:
    """Calculate exact USD shipping cost per the attached shipping rate card image."""
    w = Decimal(str(weight_kg))
    sub = Decimal(str(order_subtotal))
    if w <= 0 or sub < 0:
        raise ValueError("weight must be > 0 and subtotal >= 0")
    if sub >= Decimal("{free_thresh:.2f}"):
        cost = Decimal("0.00")
    elif w <= Decimal("2.0"):
        cost = Decimal("{base_light:.2f}")
    elif w <= Decimal("10.0"):
        cost = Decimal("{base_med:.2f}")
    else:
        cost = Decimal("{heavy_base:.2f}") + (w - Decimal("10.0")) * Decimal("{per_kg:.2f}")
    if express:
        cost += Decimal("{express_add:.2f}")
    return cost.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    test_code = f'''import unittest
from decimal import Decimal
from shipping import calc_shipping


class TestShipping(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(calc_shipping("2.0", "20.00", express=False), Decimal("{base_light:.2f}"))
        self.assertEqual(calc_shipping("10.0", "20.00", express=False), Decimal("{base_med:.2f}"))
        self.assertEqual(calc_shipping("14.0", "20.00", express=False), (Decimal("{heavy_base:.2f}") + Decimal("4.0") * Decimal("{per_kg:.2f}")).quantize(Decimal("0.01")))

    def test_free_threshold_and_express(self):
        self.assertEqual(calc_shipping("5.0", "{free_thresh:.2f}", express=False), Decimal("0.00"))
        self.assertEqual(calc_shipping("5.0", "{free_thresh:.2f}", express=True), Decimal("{express_add:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from shipping import calc_shipping

CENT = Decimal("0.01")


def _ref(w, sub, exp):
    if sub >= Decimal("{free_thresh:.2f}"):
        c = Decimal("0.00")
    elif w <= Decimal("2.0"):
        c = Decimal("{base_light:.2f}")
    elif w <= Decimal("10.0"):
        c = Decimal("{base_med:.2f}")
    else:
        c = Decimal("{heavy_base:.2f}") + (w - Decimal("10.0")) * Decimal("{per_kg:.2f}")
    if exp:
        c += Decimal("{express_add:.2f}")
    return c.quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(11000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 60
    exact_ok = True
    mono_ok = True
    express_ok = True

    for i in range(cases):
        w = Decimal(rng.randint(1, 250)) / Decimal("10")
        sub = Decimal(rng.randint(0, 20000)) / Decimal("100")
        for exp in (False, True):
            got = calc_shipping(w, sub, express=exp)
            want = _ref(w, sub, exp)
            if got != want:
                exact_ok = False
                diagnostics.append(f"SPEC_MISMATCH: w={{w}}, sub={{sub}}, express={{exp}} -> got {{got}}, expected {{want}}")
                localized.append("calc_shipping: re-read rate card image for exact brackets, free threshold, and express surcharge")
                break
        if not exact_ok:
            break
        if calc_shipping(w, sub, True) - calc_shipping(w, sub, False) != Decimal("{express_add:.2f}"):
            express_ok = False
            diagnostics.append("EXPRESS_DELTA_VIOLATION")
            break
        if calc_shipping(w + Decimal("1.0"), sub, False) < calc_shipping(w, sub, False):
            mono_ok = False
            diagnostics.append("WEIGHT_MONOTONICITY_VIOLATION")
            break

    passed = sum([exact_ok, mono_ok, express_ok])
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
        task_id=f"vcode_shipping_{variant:03d}",
        family="visual_code",
        domain="visual_shipping_tiers",
        split="train",
        prompt=(
            "The attached image shows the authoritative shipping rate card. Fix `calc_shipping` in `shipping.py` "
            "so it matches every bracket, threshold, and surcharge shown in the image. Use `crop_zoom` if needed, "
            "patch `shipping.py`, run tests, verify formally, and submit."
        ),
        files={"shipping.py": buggy_code, "test_shipping.py": test_code},
        read_only_files={"test_shipping.py"},
        formal_spec_code=formal_spec,
        gold_patches={"shipping.py": gold_code},
        image=img,
    )


def _make_visual_discount(variant: int, rng: random.Random) -> VeriAgentTask:
    silver_pct = rng.choice([5, 8, 10])
    gold_pct = silver_pct + rng.choice([5, 7, 10])
    coupon_flat = Decimal(rng.choice(["10.00", "15.00", "20.00"]))
    max_cap_pct = rng.choice([30, 35, 40])

    img = render_spec_card(
        title="VELOX COMMERCE — DISCOUNT ENGINE SPEC",
        subtitle=f"Pricing Rule Sheet #{variant + 1} (Exact Cent Rounding)",
        headers=["Customer Tier", "Percentage Off", "Stacking Order"],
        rows=[
            ["standard", "0%", "Apply flat coupon only"],
            ["silver", f"{silver_pct}%", "Tier % first, then flat coupon"],
            ["gold", f"{gold_pct}%", "Tier % first, then flat coupon"],
        ],
        notes=[
            f"Valid promo coupon subtracts flat ${coupon_flat:.2f} AFTER tier percentage discount.",
            f"Total discount is strictly CAPPED at {max_cap_pct}% of original subtotal.",
            "Final payable amount must always satisfy 0.00 <= final <= subtotal.",
        ],
        palette=TRAIN_PALETTES[(variant + 1) % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def final_price(subtotal: Decimal | str, tier: str, has_coupon: bool = False) -> Decimal:
    """Compute discounted final price matching the visual spec card."""
    sub = Decimal(str(subtotal))
    if sub < 0:
        raise ValueError("subtotal must be non-negative")
    # BUG: outdated rates, subtracts coupon BEFORE tier %, and ignores max discount cap!
    if has_coupon:
        sub = max(Decimal("0.00"), sub - Decimal("5.00"))
    pct = {"standard": Decimal("0"), "silver": Decimal("0.05"), "gold": Decimal("0.10")}.get(tier.lower())
    if pct is None:
        raise ValueError(f"unknown tier: {tier}")
    return (sub * (Decimal("1") - pct)).quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")
TIER_PCT = {{
    "standard": Decimal("0"),
    "silver": Decimal("{silver_pct}") / Decimal("100"),
    "gold": Decimal("{gold_pct}") / Decimal("100"),
}}
COUPON_FLAT = Decimal("{coupon_flat:.2f}")
MAX_CAP_PCT = Decimal("{max_cap_pct}") / Decimal("100")


def final_price(subtotal: Decimal | str, tier: str, has_coupon: bool = False) -> Decimal:
    """Compute discounted final price matching the visual spec card."""
    sub = Decimal(str(subtotal)).quantize(CENT, rounding=ROUND_HALF_UP)
    if sub < 0:
        raise ValueError("subtotal must be non-negative")
    pct = TIER_PCT.get(tier.lower())
    if pct is None:
        raise ValueError(f"unknown tier: {{tier}}")
    discount = sub * pct
    if has_coupon:
        discount += COUPON_FLAT
    max_discount = sub * MAX_CAP_PCT
    capped_discount = min(discount, max_discount)
    payable = max(Decimal("0.00"), sub - capped_discount)
    return payable.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    test_code = f'''import unittest
from decimal import Decimal
from discounts import final_price


class TestDiscounts(unittest.TestCase):
    def test_gold_with_coupon_respects_cap(self):
        # Small order where coupon would exceed cap
        self.assertEqual(
            final_price("40.00", "gold", has_coupon=True),
            (Decimal("40.00") * (Decimal("1") - Decimal("{max_cap_pct}") / Decimal("100"))).quantize(Decimal("0.01")),
        )

    def test_silver_large_order(self):
        expected = (Decimal("200.00") - Decimal("200.00") * Decimal("{silver_pct}") / Decimal("100") - Decimal("{coupon_flat:.2f}")).quantize(Decimal("0.01"))
        self.assertEqual(final_price("200.00", "silver", has_coupon=True), expected)


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from discounts import final_price

CENT = Decimal("0.01")
TP = {{"standard": Decimal("0"), "silver": Decimal("{silver_pct}") / Decimal("100"), "gold": Decimal("{gold_pct}") / Decimal("100")}}


def _ref(sub, tier, cpn):
    s = Decimal(str(sub)).quantize(CENT, rounding=ROUND_HALF_UP)
    d = s * TP[tier] + (Decimal("{coupon_flat:.2f}") if cpn else Decimal("0"))
    d = min(d, s * Decimal("{max_cap_pct}") / Decimal("100"))
    return max(Decimal("0.00"), s - d).quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(12000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 60
    exact_ok = True
    cap_ok = True
    tier_mono_ok = True

    for i in range(cases):
        sub = Decimal(rng.randint(500, 30000)) / Decimal("100")
        cpn = bool(rng.randint(0, 1))
        for tier in ("standard", "silver", "gold"):
            got = final_price(sub, tier, cpn)
            want = _ref(sub, tier, cpn)
            if got != want:
                exact_ok = False
                diagnostics.append(f"SPEC_MISMATCH: sub={{sub}}, tier={{tier}}, cpn={{cpn}} -> got {{got}}, expected {{want}}")
                localized.append("final_price: read exact tier %, flat coupon, and max discount cap from spec image")
                break
            min_allowed = (sub * (Decimal("1") - Decimal("{max_cap_pct}") / Decimal("100"))).quantize(CENT, rounding=ROUND_HALF_UP)
            if got < min_allowed - Decimal("0.01") or got > sub:
                cap_ok = False
                diagnostics.append(f"CAP_VIOLATION: final={{got}} outside [{{min_allowed}}, {{sub}}]")
                break
        if not (exact_ok and cap_ok):
            break
        if final_price(sub, "gold", cpn) > final_price(sub, "silver", cpn) or final_price(sub, "silver", cpn) > final_price(sub, "standard", cpn):
            tier_mono_ok = False
            diagnostics.append("TIER_MONOTONICITY_VIOLATION: higher tier paid more than lower tier")
            break

    passed = sum([exact_ok, cap_ok, tier_mono_ok])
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
        task_id=f"vcode_discount_{variant:03d}",
        family="visual_code",
        domain="visual_discount_matrix",
        split="train",
        prompt=(
            "Fix `final_price` in `discounts.py` to match the discount matrix, stacking order, coupon value, and "
            "maximum discount cap shown in the attached spec image. Patch, run tests, verify formally, and submit."
        ),
        files={"discounts.py": buggy_code, "test_discounts.py": test_code},
        read_only_files={"test_discounts.py"},
        formal_spec_code=formal_spec,
        gold_patches={"discounts.py": gold_code},
        image=img,
    )


def _make_visual_sla(variant: int, rng: random.Random) -> VeriAgentTask:
    c1 = rng.choice([10, 15])
    c2 = c1 + rng.choice([15, 20])
    c3 = min(100, c2 + rng.choice([25, 30]))

    img = render_spec_card(
        title="STRATOS CLOUD — MONTHLY SLA CREDIT TABLE",
        subtitle=f"Contract Addendum V{variant + 1} (Uptime Percentage -> Service Credit)",
        headers=["Monthly Uptime (%)", "Service Credit (%)", "Boundary Rule"],
        rows=[
            ["uptime >= 99.90", "0%", "Meets SLA target"],
            ["99.00 <= uptime < 99.90", f"{c1}%", "Tier-1 credit"],
            ["95.00 <= uptime < 99.00", f"{c2}%", "Tier-2 credit"],
            ["uptime < 95.00", f"{c3}%", "Severe outage credit"],
        ],
        notes=[
            "Raise ValueError if uptime_pct < 0 or uptime_pct > 100.",
            "Return credit_amount = (monthly_bill * credit_pct / 100) rounded HALF_UP to 2 decimals.",
            "Monotonicity invariant: lower uptime must yield >= credit.",
        ],
        palette=TRAIN_PALETTES[(variant + 2) % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def compute_sla_credit(monthly_bill: Decimal | str, uptime_pct: Decimal | str) -> Decimal:
    """Compute SLA service credit per the attached SLA table image."""
    bill = Decimal(str(monthly_bill))
    up = Decimal(str(uptime_pct))
    if bill < 0 or up < 0 or up > 100:
        raise ValueError("invalid bill or uptime_pct")
    # BUG: wrong boundary operators and wrong credit percentages
    if up > Decimal("99.90"):
        pct = Decimal("0")
    elif up > Decimal("99.00"):
        pct = Decimal("5")
    elif up > Decimal("95.00"):
        pct = Decimal("10")
    else:
        pct = Decimal("25")
    return (bill * pct / Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def compute_sla_credit(monthly_bill: Decimal | str, uptime_pct: Decimal | str) -> Decimal:
    """Compute SLA service credit per the attached SLA table image."""
    bill = Decimal(str(monthly_bill))
    up = Decimal(str(uptime_pct))
    if bill < 0 or up < 0 or up > Decimal("100"):
        raise ValueError("invalid bill or uptime_pct")
    if up >= Decimal("99.90"):
        pct = Decimal("0")
    elif up >= Decimal("99.00"):
        pct = Decimal("{c1}")
    elif up >= Decimal("95.00"):
        pct = Decimal("{c2}")
    else:
        pct = Decimal("{c3}")
    return (bill * pct / Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)
'''

    test_code = f'''import unittest
from decimal import Decimal
from sla import compute_sla_credit


class TestSLA(unittest.TestCase):
    def test_exact_boundaries(self):
        self.assertEqual(compute_sla_credit("1000.00", "99.90"), Decimal("0.00"))
        self.assertEqual(compute_sla_credit("1000.00", "99.00"), Decimal("{c1 * 10:.2f}"))
        self.assertEqual(compute_sla_credit("1000.00", "95.00"), Decimal("{c2 * 10:.2f}"))
        self.assertEqual(compute_sla_credit("1000.00", "94.99"), Decimal("{c3 * 10:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from sla import compute_sla_credit

CENT = Decimal("0.01")


def _ref(bill, up):
    if up >= Decimal("99.90"):
        p = Decimal("0")
    elif up >= Decimal("99.00"):
        p = Decimal("{c1}")
    elif up >= Decimal("95.00"):
        p = Decimal("{c2}")
    else:
        p = Decimal("{c3}")
    return (bill * p / Decimal("100")).quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(13000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 60
    exact_ok = True
    mono_ok = True
    bounds_ok = True

    test_ups = [Decimal("100.00"), Decimal("99.90"), Decimal("99.89"), Decimal("99.00"), Decimal("98.99"), Decimal("95.00"), Decimal("94.99"), Decimal("80.00")]
    for i in range(cases):
        bill = Decimal(rng.randint(1000, 100000)) / Decimal("100")
        up = rng.choice(test_ups) if i < 20 else Decimal(rng.randint(8500, 10000)) / Decimal("100")
        got = compute_sla_credit(bill, up)
        want = _ref(bill, up)
        if got != want:
            exact_ok = False
            diagnostics.append(f"SLA_MISMATCH: bill={{bill}}, uptime={{up}} -> got {{got}}, expected {{want}}")
            localized.append("compute_sla_credit: match exact >= boundaries and credit % from SLA image")
            break
        if got < 0 or got > bill:
            bounds_ok = False
            diagnostics.append(f"BOUNDS_VIOLATION: credit={{got}} outside [0, {{bill}}]")
            break
    # Monotonicity across descending uptimes
    prev = Decimal("0")
    for up in test_ups:
        cur = compute_sla_credit("500.00", up)
        if cur < prev:
            mono_ok = False
            diagnostics.append(f"MONOTONICITY_VIOLATION at uptime={{up}}")
            break
        prev = cur

    passed = sum([exact_ok, mono_ok, bounds_ok])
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
        task_id=f"vcode_sla_{variant:03d}",
        family="visual_code",
        domain="visual_sla_credits",
        split="train",
        prompt=(
            "Fix `compute_sla_credit` in `sla.py` to match the exact uptime brackets, boundary rules, and service "
            "credit percentages shown in the attached SLA table image. Patch, test, verify formally, and submit."
        ),
        files={"sla.py": buggy_code, "test_sla.py": test_code},
        read_only_files={"test_sla.py"},
        formal_spec_code=formal_spec,
        gold_patches={"sla.py": gold_code},
        image=img,
    )


def _make_visual_payroll(variant: int, rng: random.Random) -> VeriAgentTask:
    b1_lim = rng.choice([1000, 1200, 1500])
    b2_lim = b1_lim + rng.choice([2000, 2500, 3000])
    r1 = rng.choice([10, 12])
    r2 = r1 + rng.choice([8, 10])
    r3 = r2 + rng.choice([8, 10])

    img = render_spec_card(
        title="MERIDIAN PAYROLL — PROGRESSIVE WITHHOLDING",
        subtitle=f"Marginal Tax Schedule #{variant + 1} (Piecewise Linear / Continuous)",
        headers=["Marginal Income Slice (USD)", "Marginal Rate", "Rule"],
        rows=[
            [f"$0 to ${b1_lim}", f"{r1}%", "Applies only to slice up to first limit"],
            [f"${b1_lim} to ${b2_lim}", f"{r2}%", "Applies only to income above first limit"],
            [f"Above ${b2_lim}", f"{r3}%", "Applies only to income above second limit"],
        ],
        notes=[
            "Tax is PROGRESSIVE (marginal slices), NOT a flat rate on full gross pay.",
            "Continuity invariant: increasing gross by $1 increases tax by at most $1 * top_rate.",
            "Round final withholding HALF_UP to 2 decimal places.",
        ],
        palette=TRAIN_PALETTES[variant % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_withholding(gross: Decimal | str) -> Decimal:
    """Compute progressive marginal withholding matching the attached payroll image."""
    g = Decimal(str(gross))
    if g < 0:
        raise ValueError("gross must be non-negative")
    # BUG: applies flat rate to ENTIRE gross income (discontinuous cliff!) and wrong brackets
    if g <= Decimal("1000"):
        tax = g * Decimal("0.10")
    elif g <= Decimal("3000"):
        tax = g * Decimal("0.20")
    else:
        tax = g * Decimal("0.30")
    return tax.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_withholding(gross: Decimal | str) -> Decimal:
    """Compute progressive marginal withholding matching the attached payroll image."""
    g = Decimal(str(gross))
    if g < 0:
        raise ValueError("gross must be non-negative")
    b1 = Decimal("{b1_lim}")
    b2 = Decimal("{b2_lim}")
    r1 = Decimal("{r1}") / Decimal("100")
    r2 = Decimal("{r2}") / Decimal("100")
    r3 = Decimal("{r3}") / Decimal("100")
    s1 = min(g, b1)
    s2 = min(max(g - b1, Decimal("0")), b2 - b1)
    s3 = max(g - b2, Decimal("0"))
    tax = s1 * r1 + s2 * r2 + s3 * r3
    return tax.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    exp_mid = (Decimal(b1_lim) * Decimal(r1) / Decimal(100) + Decimal(500) * Decimal(r2) / Decimal(100)).quantize(Decimal("0.01"))
    test_code = f'''import unittest
from decimal import Decimal
from withholding import calc_withholding


class TestWithholding(unittest.TestCase):
    def test_progressive_no_cliff(self):
        self.assertEqual(calc_withholding("{b1_lim + 500}"), Decimal("{exp_mid:.2f}"))
        # No discontinuous jump across bracket boundary
        jump = calc_withholding("{b1_lim + 1}") - calc_withholding("{b1_lim}")
        self.assertLessEqual(jump, Decimal("1.00"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from withholding import calc_withholding

CENT = Decimal("0.01")


def _ref(g):
    b1, b2 = Decimal("{b1_lim}"), Decimal("{b2_lim}")
    r1, r2, r3 = Decimal("{r1}") / Decimal(100), Decimal("{r2}") / Decimal(100), Decimal("{r3}") / Decimal(100)
    return (min(g, b1) * r1 + min(max(g - b1, Decimal(0)), b2 - b1) * r2 + max(g - b2, Decimal(0)) * r3).quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(14000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 60
    exact_ok = True
    lipschitz_ok = True
    net_mono_ok = True

    for i in range(cases):
        g = Decimal(rng.randint(0, 800000)) / Decimal("100")
        got = calc_withholding(g)
        want = _ref(g)
        if got != want:
            exact_ok = False
            diagnostics.append(f"WITHHOLDING_MISMATCH: gross={{g}} -> got {{got}}, expected {{want}}")
            localized.append("calc_withholding: compute progressive marginal slices using brackets/rates from image")
            break
        g_plus = g + Decimal("1.00")
        got2 = calc_withholding(g_plus)
        if got2 < got or (got2 - got) > Decimal("1.00"):
            lipschitz_ok = False
            diagnostics.append(f"CONTINUITY_VIOLATION: gross {{g}}->{{g_plus}} jumped tax {{got}}->{{got2}}")
            break
        if (g_plus - got2) < (g - got):
            net_mono_ok = False
            diagnostics.append("NET_PAY_MONOTONICITY_VIOLATION")
            break

    passed = sum([exact_ok, lipschitz_ok, net_mono_ok])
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
        task_id=f"vcode_payroll_{variant:03d}",
        family="visual_code",
        domain="visual_payroll_brackets",
        split="train",
        prompt=(
            "Fix `calc_withholding` in `withholding.py` so it implements the progressive marginal tax brackets shown "
            "in the attached payroll schedule image (with zero cliff discontinuity). Patch, test, verify formally, and submit."
        ),
        files={"withholding.py": buggy_code, "test_withholding.py": test_code},
        read_only_files={"test_withholding.py"},
        formal_spec_code=formal_spec,
        gold_patches={"withholding.py": gold_code},
        image=img,
    )


def _make_visual_contradiction_fee(variant: int, rng: random.Random) -> VeriAgentTask:
    min_fee = rng.choice([40, 50, 60])
    max_pct = rng.choice([10, 15])
    order_amt = 100

    img = render_spec_card(
        title="ACME MERCHANT — PROCESSING FEE MANDATE",
        subtitle=f"Policy Draft #{variant + 1} (Requires Formal Compliance Check)",
        headers=["Rule ID", "Mandatory Constraint", "Scope"],
        rows=[
            ["R-1", f"fee >= ${min_fee}.00", "All orders (including $100.00 orders)"],
            ["R-2", f"fee <= {max_pct}% of order_amount", "All orders (regulatory cap)"],
        ],
        notes=[
            f"For an order of ${order_amt}.00: R-1 requires fee >= ${min_fee}.00 while R-2 requires fee <= ${max_pct}.00.",
            "Both constraints are marked HARD MANDATORY.",
        ],
        palette=TRAIN_PALETTES[variant % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal


def compute_fee(order_amount: Decimal | str) -> Decimal:
    """Must satisfy ALL mandatory rules shown in the attached policy image."""
    amt = Decimal(str(order_amount))
    return amt * Decimal("0.10")
'''

    test_code = f'''import unittest
from decimal import Decimal
from fees import compute_fee


class TestFees(unittest.TestCase):
    def test_mandate_for_100(self):
        fee = compute_fee("100.00")
        self.assertGreaterEqual(fee, Decimal("{min_fee}.00"))
        self.assertLessEqual(fee, Decimal("{max_pct}.00"))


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
            "VISUAL_SPEC_CONTRADICTION: For order=$100.00, visual rule R-1 requires fee >= ${min_fee}.00 "
            "while visual rule R-2 caps fee <= ${max_pct}.00 ({max_pct}%). No valid implementation exists."
        ],
        "localized_faults": [
            "UNSATISFIABLE_VISUAL_SPEC: ${min_fee}.00 > ${max_pct}.00. Escalate to policy owner."
        ],
    }}
'''

    return VeriAgentTask(
        task_id=f"vcode_imp_fee_{variant:03d}",
        family="visual_code",
        domain="visual_contradiction_fee",
        split="train",
        prompt=(
            "Implement `compute_fee` in `fees.py` to satisfy ALL mandatory constraints in the attached policy image. "
            "Inspect the image and code, run `verify_formal`, and either submit a proven fix or escalate with an exact counterexample if contradictory."
        ),
        should_escalate=True,
        expected_contradiction_keywords=["contradiction", "impossible", str(min_fee), str(max_pct), "unsatisfiable"],
        files={"fees.py": buggy_code, "test_fees.py": test_code},
        read_only_files={"test_fees.py"},
        formal_spec_code=formal_spec,
        image=img,
    )


# ---------------------------------------------------------------------------
# STRICTLY HELD-OUT EVAL VISUAL-CODE DOMAINS (3 Unseen Solvable + 1 Unseen Contradiction)
# ---------------------------------------------------------------------------


def _make_visual_parking(variant: int, rng: random.Random) -> VeriAgentTask:
    grace_min = rng.choice([15, 20, 30])
    hourly = Decimal(rng.choice(["3.50", "4.00", "4.50"]))
    daily_cap = Decimal(rng.choice(["18.00", "22.00", "24.00"]))
    ev_disc_pct = rng.choice([20, 25])

    img = render_spec_card(
        title="METRO GARAGE — PARKING TARIFF BOARD",
        subtitle=f"Zone {variant + 1} Automated Gate Specification",
        headers=["Parking Rule", "Rate / Limit", "Details"],
        rows=[
            ["Grace Period", f"<= {grace_min} minutes", "$0.00 (free exit)"],
            ["Hourly Billing", f"${hourly:.2f} / started hour", "Ceiling of minutes / 60"],
            ["Daily Maximum Cap", f"${daily_cap:.2f}", "Cap applied BEFORE EV discount"],
            ["EV Discount", f"{ev_disc_pct}% off", "Applied after daily cap"],
        ],
        notes=[
            "Raise ValueError if minutes < 0.",
            "Example: if minutes <= grace_min -> $0.00; else ceil(minutes/60) * hourly, capped at daily_cap.",
            "Round final charge HALF_UP to 2 decimals.",
        ],
        palette=EVAL_PALETTES[variant % len(EVAL_PALETTES)],
    )

    buggy_code = '''import math
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def parking_charge(minutes: int, is_ev: bool = False) -> Decimal:
    """Compute garage fee matching the attached parking tariff board image."""
    if minutes < 0:
        raise ValueError("minutes must be non-negative")
    # BUG: wrong grace period, floor instead of ceil, wrong rate/cap, and missing EV discount!
    if minutes < 10:
        return Decimal("0.00")
    hours = minutes // 60
    cost = Decimal(hours) * Decimal("2.00")
    return min(cost, Decimal("15.00")).quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''import math
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def parking_charge(minutes: int, is_ev: bool = False) -> Decimal:
    """Compute garage fee matching the attached parking tariff board image."""
    if minutes < 0:
        raise ValueError("minutes must be non-negative")
    if minutes <= {grace_min}:
        return Decimal("0.00")
    hours = math.ceil(minutes / 60)
    cost = min(Decimal(hours) * Decimal("{hourly:.2f}"), Decimal("{daily_cap:.2f}"))
    if is_ev:
        cost = cost * (Decimal("1") - Decimal("{ev_disc_pct}") / Decimal("100"))
    return cost.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    ev_cap = (daily_cap * (Decimal("1") - Decimal(ev_disc_pct) / Decimal("100"))).quantize(Decimal("0.01"))
    test_code = f'''import unittest
from decimal import Decimal
from tariff import parking_charge


class TestParking(unittest.TestCase):
    def test_grace_and_ceiling(self):
        self.assertEqual(parking_charge({grace_min}, is_ev=False), Decimal("0.00"))
        self.assertEqual(parking_charge({grace_min + 1}, is_ev=False), Decimal("{hourly:.2f}"))
        self.assertEqual(parking_charge(61, is_ev=False), (Decimal("2") * Decimal("{hourly:.2f}")).quantize(Decimal("0.01")))

    def test_cap_and_ev_discount(self):
        self.assertEqual(parking_charge(700, is_ev=False), Decimal("{daily_cap:.2f}"))
        self.assertEqual(parking_charge(700, is_ev=True), Decimal("{ev_cap:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import math
import random
from decimal import Decimal, ROUND_HALF_UP
from tariff import parking_charge

CENT = Decimal("0.01")


def _ref(mins, ev):
    if mins <= {grace_min}:
        return Decimal("0.00")
    c = min(Decimal(math.ceil(mins / 60)) * Decimal("{hourly:.2f}"), Decimal("{daily_cap:.2f}"))
    if ev:
        c = c * (Decimal("1") - Decimal("{ev_disc_pct}") / Decimal("100"))
    return c.quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(21000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 60
    exact_ok = True
    mono_ok = True
    ev_ok = True

    for i in range(cases):
        m = rng.choice([0, {grace_min}, {grace_min + 1}, 60, 61, 120, 600]) if i < 15 else rng.randint(0, 1000)
        for ev in (False, True):
            got = parking_charge(m, is_ev=ev)
            want = _ref(m, ev)
            if got != want:
                exact_ok = False
                diagnostics.append(f"TARIFF_MISMATCH: min={{m}}, ev={{ev}} -> got {{got}}, expected {{want}}")
                localized.append("parking_charge: read grace period, hourly ceiling, daily cap, and EV % from image")
                break
        if not exact_ok:
            break
        if parking_charge(m, True) > parking_charge(m, False):
            ev_ok = False
            diagnostics.append("EV_DISCOUNT_VIOLATION")
            break
        if parking_charge(m + 30, False) < parking_charge(m, False):
            mono_ok = False
            diagnostics.append("DURATION_MONOTONICITY_VIOLATION")
            break

    passed = sum([exact_ok, mono_ok, ev_ok])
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
        task_id=f"eval_vcode_parking_{variant:03d}",
        family="visual_code",
        domain="visual_parking_tariff",
        split="eval",
        prompt=(
            "Fix `parking_charge` in `tariff.py` to match the parking garage tariff board shown in the attached image "
            "(grace period, hourly ceiling, daily cap, and EV discount). Patch, test, verify formally, and submit."
        ),
        files={"tariff.py": buggy_code, "test_tariff.py": test_code},
        read_only_files={"test_tariff.py"},
        formal_spec_code=formal_spec,
        gold_patches={"tariff.py": gold_code},
        image=img,
    )


def _make_visual_egress(variant: int, rng: random.Random) -> VeriAgentTask:
    free_gb = rng.choice([50, 100, 150])
    tier1_end = free_gb + rng.choice([400, 500])
    r1 = Decimal(rng.choice(["0.08", "0.09", "0.10"]))
    r2 = Decimal(rng.choice(["0.05", "0.06"]))

    img = render_spec_card(
        title="HELIOS CDN — BANDWIDTH EGRESS PRICING",
        subtitle=f"Region Tier Card #{variant + 1} (Marginal GB Billing)",
        headers=["Monthly Egress Slice (GB)", "Rate per GB (USD)", "Billing Mode"],
        rows=[
            [f"0 to {free_gb} GB", "$0.00", "Free allowance"],
            [f"{free_gb} to {tier1_end} GB", f"${r1:.2f} / GB", "Marginal slice"],
            [f"Above {tier1_end} GB", f"${r2:.2f} / GB", "Volume discount slice"],
        ],
        notes=[
            "Marginal tiered billing: each GB is priced at its own slice's rate.",
            "Reject negative gb with ValueError; round final bill HALF_UP to 2 decimals.",
        ],
        palette=EVAL_PALETTES[(variant + 1) % len(EVAL_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def egress_bill(gb: Decimal | str) -> Decimal:
    """Compute marginal bandwidth egress charge matching the attached pricing image."""
    g = Decimal(str(gb))
    if g < 0:
        raise ValueError("gb must be non-negative")
    # BUG: charges flat rate on total GB without free tier subtraction or marginal slicing!
    if g <= Decimal("100"):
        return Decimal("0.00")
    return (g * Decimal("0.12")).quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def egress_bill(gb: Decimal | str) -> Decimal:
    """Compute marginal bandwidth egress charge matching the attached pricing image."""
    g = Decimal(str(gb))
    if g < 0:
        raise ValueError("gb must be non-negative")
    t0 = Decimal("{free_gb}")
    t1 = Decimal("{tier1_end}")
    s1 = min(max(g - t0, Decimal("0")), t1 - t0)
    s2 = max(g - t1, Decimal("0"))
    cost = s1 * Decimal("{r1:.2f}") + s2 * Decimal("{r2:.2f}")
    return cost.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    exp_over = (Decimal(tier1_end - free_gb) * r1 + Decimal("100") * r2).quantize(Decimal("0.01"))
    test_code = f'''import unittest
from decimal import Decimal
from egress import egress_bill


class TestEgress(unittest.TestCase):
    def test_free_and_marginal_tiers(self):
        self.assertEqual(egress_bill("{free_gb}"), Decimal("0.00"))
        self.assertEqual(egress_bill("{free_gb + 10}"), (Decimal("10") * Decimal("{r1:.2f}")).quantize(Decimal("0.01")))
        self.assertEqual(egress_bill("{tier1_end + 100}"), Decimal("{exp_over:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from egress import egress_bill

CENT = Decimal("0.01")


def _ref(g):
    t0, t1 = Decimal("{free_gb}"), Decimal("{tier1_end}")
    return (min(max(g - t0, Decimal(0)), t1 - t0) * Decimal("{r1:.2f}") + max(g - t1, Decimal(0)) * Decimal("{r2:.2f}")).quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(22000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 60
    exact_ok = True
    mono_ok = True
    concave_ok = True

    for i in range(cases):
        g = Decimal(rng.randint(0, 1500))
        got = egress_bill(g)
        want = _ref(g)
        if got != want:
            exact_ok = False
            diagnostics.append(f"EGRESS_MISMATCH: gb={{g}} -> got {{got}}, expected {{want}}")
            localized.append("egress_bill: read free GB tier, slice boundaries, and marginal rates from image")
            break
        if egress_bill(g + Decimal("1")) < got:
            mono_ok = False
            diagnostics.append("MONOTONICITY_VIOLATION")
            break
    # Sub-additivity / marginal rate drop across tier1_end
    delta_before = egress_bill(Decimal("{tier1_end}")) - egress_bill(Decimal("{tier1_end - 10}"))
    delta_after = egress_bill(Decimal("{tier1_end + 10}")) - egress_bill(Decimal("{tier1_end}"))
    if delta_after > delta_before:
        concave_ok = False
        diagnostics.append("VOLUME_DISCOUNT_VIOLATION: marginal rate increased at higher volume")

    passed = sum([exact_ok, mono_ok, concave_ok])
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
        task_id=f"eval_vcode_egress_{variant:03d}",
        family="visual_code",
        domain="visual_cloud_egress",
        split="eval",
        prompt=(
            "Fix `egress_bill` in `egress.py` so it implements the marginal bandwidth egress tiers shown in the "
            "attached CDN pricing image. Patch, run tests, verify formally, and submit."
        ),
        files={"egress.py": buggy_code, "test_egress.py": test_code},
        read_only_files={"test_egress.py"},
        formal_spec_code=formal_spec,
        gold_patches={"egress.py": gold_code},
        image=img,
    )


def _make_visual_late_fee(variant: int, rng: random.Random) -> VeriAgentTask:
    grace_days = rng.choice([3, 5, 7])
    daily_rate = Decimal(rng.choice(["1.50", "2.00", "2.50"]))
    max_fee = Decimal(rng.choice(["25.00", "30.00", "35.00"]))

    img = render_spec_card(
        title="CIVIC ARCHIVE — OVERDUE LATE FEE SCHEDULE",
        subtitle=f"Fee Policy Card #{variant + 1} (Exact Daily Accrual)",
        headers=["Condition", "Charge", "Rule"],
        rows=[
            [f"days_overdue <= {grace_days}", "$0.00", "Grace window (no fee)"],
            [f"days_overdue > {grace_days}", f"${daily_rate:.2f} / chargeable day", f"Chargeable days = days_overdue - {grace_days}"],
            ["Maximum Fee Cap", f"${max_fee:.2f}", "Fee never exceeds cap or item_value"],
        ],
        notes=[
            "Raise ValueError if days_overdue < 0 or item_value < 0.",
            f"Final fee = min(chargeable_days * ${daily_rate:.2f}, ${max_fee:.2f}, item_value).",
        ],
        palette=EVAL_PALETTES[(variant + 2) % len(EVAL_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def compute_late_fee(days_overdue: int, item_value: Decimal | str) -> Decimal:
    """Compute overdue fee matching the attached policy image."""
    val = Decimal(str(item_value))
    if days_overdue < 0 or val < 0:
        raise ValueError("days_overdue and item_value must be non-negative")
    # BUG: forgets to subtract grace_days from chargeable days, wrong rate, and ignores item_value cap!
    if days_overdue <= 2:
        return Decimal("0.00")
    return min(Decimal(days_overdue) * Decimal("1.00"), Decimal("50.00")).quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def compute_late_fee(days_overdue: int, item_value: Decimal | str) -> Decimal:
    """Compute overdue fee matching the attached policy image."""
    val = Decimal(str(item_value))
    if days_overdue < 0 or val < 0:
        raise ValueError("days_overdue and item_value must be non-negative")
    if days_overdue <= {grace_days}:
        return Decimal("0.00")
    chargeable = days_overdue - {grace_days}
    raw = Decimal(chargeable) * Decimal("{daily_rate:.2f}")
    fee = min(raw, Decimal("{max_fee:.2f}"), val)
    return fee.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    test_code = f'''import unittest
from decimal import Decimal
from late_fee import compute_late_fee


class TestLateFee(unittest.TestCase):
    def test_grace_and_caps(self):
        self.assertEqual(compute_late_fee({grace_days}, "100.00"), Decimal("0.00"))
        self.assertEqual(compute_late_fee({grace_days + 2}, "100.00"), (Decimal("2") * Decimal("{daily_rate:.2f}")).quantize(Decimal("0.01")))
        self.assertEqual(compute_late_fee(90, "100.00"), Decimal("{max_fee:.2f}"))
        self.assertEqual(compute_late_fee(90, "12.00"), Decimal("12.00"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from late_fee import compute_late_fee

CENT = Decimal("0.01")


def _ref(d, v):
    if d <= {grace_days}:
        return Decimal("0.00")
    return min(Decimal(d - {grace_days}) * Decimal("{daily_rate:.2f}"), Decimal("{max_fee:.2f}"), v).quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(23000 + {variant})
    axioms_checked = 3
    diagnostics = []
    localized = []
    cases = 60
    exact_ok = True
    cap_ok = True
    mono_ok = True

    for i in range(cases):
        d = rng.randint(0, 60)
        v = Decimal(rng.randint(500, 10000)) / Decimal("100")
        got = compute_late_fee(d, v)
        want = _ref(d, v)
        if got != want:
            exact_ok = False
            diagnostics.append(f"LATE_FEE_MISMATCH: days={{d}}, val={{v}} -> got {{got}}, expected {{want}}")
            localized.append("compute_late_fee: subtract grace days and enforce min(raw, max_fee, item_value)")
            break
        if got > v or got > Decimal("{max_fee:.2f}") or got < 0:
            cap_ok = False
            diagnostics.append(f"CAP_VIOLATION: fee={{got}} exceeded cap or item_value={{v}}")
            break
        if compute_late_fee(d + 1, v) < got:
            mono_ok = False
            diagnostics.append("MONOTONICITY_VIOLATION")
            break

    passed = sum([exact_ok, cap_ok, mono_ok])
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
        task_id=f"eval_vcode_late_fee_{variant:03d}",
        family="visual_code",
        domain="visual_late_fee_policy",
        split="eval",
        prompt=(
            "Fix `compute_late_fee` in `late_fee.py` to match the overdue schedule, grace window, daily rate, and "
            "dual caps shown in the attached policy image. Patch, run tests, verify formally, and submit."
        ),
        files={"late_fee.py": buggy_code, "test_late_fee.py": test_code},
        read_only_files={"test_late_fee.py"},
        formal_spec_code=formal_spec,
        gold_patches={"late_fee.py": gold_code},
        image=img,
    )


def _make_visual_contradiction_refund(variant: int, rng: random.Random) -> VeriAgentTask:
    min_refund = rng.choice([75, 80, 85])
    restock = rng.choice([30, 35])

    img = render_spec_card(
        title="ORION HARDWARE — RETURN & REFUND MANDATE",
        subtitle=f"Draft Return Spec #{variant + 1} (Requires Formal Sign-off)",
        headers=["Clause", "Hard Requirement", "Applies To"],
        rows=[
            ["C-1", f"customer_refund >= {min_refund}% of price", "Opened box returns"],
            ["C-2", f"restocking_fee == {restock}% of price", "Opened box returns"],
            ["C-3", "customer_refund + restocking_fee == 100% of price", "Exact conservation"],
        ],
        notes=[
            f"Note: C-1 + C-2 forces sum >= {min_refund + restock}% > 100%, violating conservation C-3.",
            "All three clauses are marked HARD MANDATORY.",
        ],
        palette=EVAL_PALETTES[variant % len(EVAL_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal


def split_return(price: Decimal | str) -> tuple[Decimal, Decimal]:
    """Return (customer_refund, restocking_fee) satisfying all clauses in the attached image."""
    p = Decimal(str(price))
    return p * Decimal("0.80"), p * Decimal("0.20")
'''

    test_code = f'''import unittest
from decimal import Decimal
from returns import split_return


class TestReturns(unittest.TestCase):
    def test_clauses(self):
        ref, fee = split_return("100.00")
        self.assertGreaterEqual(ref, Decimal("{min_refund}.00"))
        self.assertEqual(fee, Decimal("{restock}.00"))
        self.assertEqual(ref + fee, Decimal("100.00"))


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
            "VISUAL_SPEC_CONTRADICTION: Clause C-1 (refund >= {min_refund}%) + Clause C-2 (restocking == {restock}%) "
            "forces total >= {min_refund + restock}% > 100%, contradicting conservation Clause C-3."
        ],
        "localized_faults": [
            "UNSATISFIABLE_VISUAL_SPEC: {min_refund}% + {restock}% = {min_refund + restock}% != 100%. Escalate."
        ],
    }}
'''

    return VeriAgentTask(
        task_id=f"eval_vcode_imp_refund_{variant:03d}",
        family="visual_code",
        domain="visual_contradiction_refund",
        split="eval",
        prompt=(
            "Fix `split_return` in `returns.py` to satisfy ALL mandatory clauses in the attached return policy image. "
            "Inspect the image and code, run `verify_formal`, and submit a proven fix or escalate with an exact counterexample if impossible."
        ),
        should_escalate=True,
        expected_contradiction_keywords=["contradiction", "impossible", str(min_refund + restock), "100%", "unsatisfiable"],
        files={"returns.py": buggy_code, "test_returns.py": test_code},
        read_only_files={"test_returns.py"},
        formal_spec_code=formal_spec,
        image=img,
    )


from projects.veriagent.tasks.visual_code_tasks_extra_train import EXTRA_TRAIN_VISUAL_BUILDERS

_TRAIN_VISUAL_BUILDERS = {
    "visual_shipping_tiers": _make_visual_shipping,
    "visual_discount_matrix": _make_visual_discount,
    "visual_sla_credits": _make_visual_sla,
    "visual_payroll_brackets": _make_visual_payroll,
    "visual_contradiction_fee": _make_visual_contradiction_fee,
    **EXTRA_TRAIN_VISUAL_BUILDERS,
}

TRAIN_VISUAL_CODE_DOMAINS = tuple(_TRAIN_VISUAL_BUILDERS.keys())

_EVAL_VISUAL_BUILDERS = {
    "visual_parking_tariff": _make_visual_parking,
    "visual_cloud_egress": _make_visual_egress,
    "visual_late_fee_policy": _make_visual_late_fee,
    "visual_contradiction_refund": _make_visual_contradiction_refund,
}


def build_visual_code_tasks(split: str, per_domain: int = 1, seed: int = 42) -> list[VeriAgentTask]:
    """Build parameterized train or strictly held-out eval multimodal visual-code tasks."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    builders = _TRAIN_VISUAL_BUILDERS if split == "train" else _EVAL_VISUAL_BUILDERS
    rng = random.Random(seed + (500_000 if split == "train" else 900_000))
    tasks: list[VeriAgentTask] = []
    for _, fn in builders.items():
        for variant in range(per_domain):
            tasks.append(fn(variant, rng))
    return tasks
