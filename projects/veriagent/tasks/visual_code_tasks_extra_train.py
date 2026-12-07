"""Extra strictly train-only multimodal visual-spec code-fixing domains for VeriAgent v2.

ZERO overlap with EVAL_VISUAL_CODE_DOMAINS (visual_parking_tariff, visual_cloud_egress,
visual_late_fee_policy, visual_contradiction_refund) and uses ONLY TRAIN_PALETTES.

6 diverse train-only visual-spec domains:
  1. visual_utility_tiers         - progressive kWh tiers + connection fee + senior % discount + monthly cap
  2. visual_equipment_rental      - grace minutes + ceil hourly blocks + daily cap + member % discount
  3. visual_freight_surcharge     - marginal weight tiers + fuel % surcharge + hazmat fee + waiver threshold
  4. visual_subscription_proration- progressive seat tiers + annual % discount + minimum invoice floor
  5. visual_hotel_booking         - seasonal nightly rate + weekend surcharge + loyalty % discount + stay cap
  6. visual_contradiction_quota   - 2nd visual contradiction spec (CONTRADICTION -> escalate)
"""

from __future__ import annotations

import math
import random
from decimal import Decimal, ROUND_HALF_UP

from projects.veriagent.env import VeriAgentTask
from projects.veriagent.tasks.visual_code_tasks import TRAIN_PALETTES, render_spec_card


def _make_visual_utility(variant: int, rng: random.Random) -> VeriAgentTask:
    base_fee = Decimal(rng.choice(["8.00", "10.00", "12.50", "15.00"]))
    free_kwh = rng.choice([50, 75, 100])
    t1_limit = free_kwh + rng.choice([150, 200, 250])
    r1 = Decimal(rng.choice(["0.12", "0.14", "0.16", "0.18"]))
    r2 = r1 + Decimal(rng.choice(["0.08", "0.10", "0.12"]))
    senior_pct = rng.choice([10, 15, 20])
    cap = Decimal(rng.choice(["120.00", "150.00", "180.00"]))

    img = render_spec_card(
        title="GRIDLINE POWER — RESIDENTIAL ELECTRIC TARIFF",
        subtitle=f"Tariff Schedule Rev {variant + 1}.0 (Exact USD Decimal)",
        headers=["Monthly Usage (kWh)", "Marginal Rate", "Billing Rule"],
        rows=[
            [f"0 <= kWh <= {free_kwh}", "$0.00 / kWh", f"Base connection fee ${base_fee:.2f} always applies"],
            [f"{free_kwh} < kWh <= {t1_limit}", f"${r1:.2f} / kWh", "Marginal kWh in Tier 1"],
            [f"kWh > {t1_limit}", f"${r2:.2f} / kWh", "Marginal kWh above Tier 1"],
        ],
        notes=[
            f"Monthly bill before discount is capped at ${cap:.2f}.",
            f"Senior accounts receive {senior_pct}% discount AFTER applying the ${cap:.2f} cap.",
            "Round final bill HALF_UP to 2 decimal places. Reject kWh < 0 with ValueError.",
        ],
        palette=TRAIN_PALETTES[variant % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_electric_bill(kwh: int | Decimal | str, senior: bool = False) -> Decimal:
    """Calculate monthly electric bill per the attached tariff image."""
    u = Decimal(str(kwh))
    if u < 0:
        raise ValueError("kwh must be >= 0")
    # BUG: outdated constants, flat rate instead of marginal, ignores cap and senior discount!
    total = Decimal("5.00") + u * Decimal("0.10")
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_electric_bill(kwh: int | Decimal | str, senior: bool = False) -> Decimal:
    """Calculate monthly electric bill per the attached tariff image."""
    u = Decimal(str(kwh))
    if u < 0:
        raise ValueError("kwh must be >= 0")
    t1 = max(Decimal("0"), min(u, Decimal("{t1_limit}")) - Decimal("{free_kwh}"))
    t2 = max(Decimal("0"), u - Decimal("{t1_limit}"))
    total = Decimal("{base_fee:.2f}") + t1 * Decimal("{r1:.2f}") + t2 * Decimal("{r2:.2f}")
    total = min(total, Decimal("{cap:.2f}"))
    if senior:
        total = total * Decimal("{100 - senior_pct}") / Decimal("100")
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    def _oracle(u_in: int, sen: bool) -> Decimal:
        u = Decimal(u_in)
        t1 = max(Decimal("0"), min(u, Decimal(t1_limit)) - Decimal(free_kwh))
        t2 = max(Decimal("0"), u - Decimal(t1_limit))
        tot = min(base_fee + t1 * r1 + t2 * r2, cap)
        if sen:
            tot = tot * Decimal(100 - senior_pct) / Decimal("100")
        return tot.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    t1_exp = _oracle(free_kwh + 40, False)
    t2_exp = _oracle(t1_limit + 500, True)
    test_code = f'''import unittest
from decimal import Decimal
from utility_bill import calc_electric_bill


class TestUtilityBill(unittest.TestCase):
    def test_tiers_cap_and_senior(self):
        self.assertEqual(calc_electric_bill({free_kwh}, False), Decimal("{base_fee:.2f}"))
        self.assertEqual(calc_electric_bill({free_kwh + 40}, False), Decimal("{t1_exp:.2f}"))
        self.assertEqual(calc_electric_bill({t1_limit + 500}, True), Decimal("{t2_exp:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from utility_bill import calc_electric_bill

CENT = Decimal("0.01")


def _oracle(u_in, sen):
    u = Decimal(str(u_in))
    t1 = max(Decimal("0"), min(u, Decimal("{t1_limit}")) - Decimal("{free_kwh}"))
    t2 = max(Decimal("0"), u - Decimal("{t1_limit}"))
    tot = min(Decimal("{base_fee:.2f}") + t1 * Decimal("{r1:.2f}") + t2 * Decimal("{r2:.2f}"), Decimal("{cap:.2f}"))
    if sen:
        tot = tot * Decimal("{100 - senior_pct}") / Decimal("100")
    return tot.quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(20100 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for u_val in [0, {free_kwh}, {free_kwh + 1}, {t1_limit}, {t1_limit + 1}, 2000] + [rng.randint(0, 1200) for _ in range(30)]:
        for sen in (False, True):
            got = calc_electric_bill(u_val, senior=sen)
            exp = _oracle(u_val, sen)
            if got != exp:
                diagnostics.append(f"TARIFF_MISMATCH: kwh={{u_val}}, senior={{sen}} -> got {{got}}, expected {{exp}}")
                localized.append("calc_electric_bill: verify base fee, marginal tiers, cap, and post-cap senior discount from image")
                break
            passed_cases += 1
        if diagnostics:
            break
    neg_ok = False
    try:
        calc_electric_bill(-1)
    except ValueError:
        neg_ok = True
    if not neg_ok:
        diagnostics.append("VALIDATION_VIOLATION: negative kwh must raise ValueError")
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": (2 if not diagnostics else 0) + (1 if neg_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_vcode_utility_{variant:03d}",
        family="visual_code",
        domain="visual_utility_tiers",
        split="train",
        prompt=(
            "Fix `calc_electric_bill` in `utility_bill.py` so it strictly matches ALL rates, marginal brackets, "
            "cap, and senior discount rules in the attached tariff image. Inspect, patch, verify formally, and submit."
        ),
        files={"utility_bill.py": buggy_code, "test_utility_bill.py": test_code},
        read_only_files={"test_utility_bill.py"},
        formal_spec_code=formal_spec,
        gold_patches={"utility_bill.py": gold_code},
        image=img,
    )


def _make_visual_equipment_rental(variant: int, rng: random.Random) -> VeriAgentTask:
    grace = rng.choice([10, 15, 20])
    hourly = Decimal(rng.choice(["6.00", "7.50", "8.00", "9.50"]))
    daily_cap = Decimal(rng.choice(["36.00", "42.00", "48.00", "55.00"]))
    member_pct = rng.choice([10, 15, 20, 25])

    img = render_spec_card(
        title="APEX TOOL DEPOT — EQUIPMENT RENTAL SCHEDULE",
        subtitle=f"Rental Rate Sheet Rev {variant + 1}.0 (Exact USD Decimal)",
        headers=["Rental Duration", "Charge Rule", "Notes"],
        rows=[
            [f"0 <= minutes <= {grace}", "$0.00", "Free inspection / grace period"],
            [f"minutes > {grace}", f"${hourly:.2f} per started hour", "Round UP: ceil(minutes / 60) hours"],
            ["Daily Maximum Cap", f"${daily_cap:.2f}", "Cap applies BEFORE member discount"],
        ],
        notes=[
            f"Members get {member_pct}% off AFTER applying the ${daily_cap:.2f} daily cap.",
            "Example: if minutes > grace, billable hours = ceil(minutes / 60), NOT (minutes - grace).",
            "Round final fee HALF_UP to 2 decimal places. Reject minutes < 0 with ValueError.",
        ],
        palette=TRAIN_PALETTES[(variant + 1) % len(TRAIN_PALETTES)],
    )

    buggy_code = '''import math
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_rental_fee(minutes: int, member: bool = False) -> Decimal:
    """Compute equipment rental fee per the attached rate sheet image."""
    if minutes < 0:
        raise ValueError("minutes must be >= 0")
    # BUG: wrong grace window, integer floor division instead of ceil, wrong cap and member discount!
    if minutes <= 5:
        return Decimal("0.00")
    hours = minutes // 60
    fee = Decimal(hours) * Decimal("5.00")
    return fee.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''import math
from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_rental_fee(minutes: int, member: bool = False) -> Decimal:
    """Compute equipment rental fee per the attached rate sheet image."""
    if minutes < 0:
        raise ValueError("minutes must be >= 0")
    if minutes <= {grace}:
        return Decimal("0.00")
    hours = math.ceil(minutes / 60)
    fee = min(Decimal(hours) * Decimal("{hourly:.2f}"), Decimal("{daily_cap:.2f}"))
    if member:
        fee = fee * Decimal("{100 - member_pct}") / Decimal("100")
    return fee.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    def _oracle(m: int, mem: bool) -> Decimal:
        if m <= grace:
            return Decimal("0.00")
        hrs = math.ceil(m / 60)
        f = min(Decimal(hrs) * hourly, daily_cap)
        if mem:
            f = f * Decimal(100 - member_pct) / Decimal("100")
        return f.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    e1 = _oracle(61, False)
    e2 = _oracle(600, True)
    test_code = f'''import unittest
from decimal import Decimal
from rental import calc_rental_fee


class TestRental(unittest.TestCase):
    def test_grace_ceil_cap_and_member(self):
        self.assertEqual(calc_rental_fee({grace}, False), Decimal("0.00"))
        self.assertEqual(calc_rental_fee(61, False), Decimal("{e1:.2f}"))
        self.assertEqual(calc_rental_fee(600, True), Decimal("{e2:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import math, random
from decimal import Decimal, ROUND_HALF_UP
from rental import calc_rental_fee

CENT = Decimal("0.01")


def _oracle(m, mem):
    if m <= {grace}:
        return Decimal("0.00")
    f = min(Decimal(math.ceil(m / 60)) * Decimal("{hourly:.2f}"), Decimal("{daily_cap:.2f}"))
    if mem:
        f = f * Decimal("{100 - member_pct}") / Decimal("100")
    return f.quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(20200 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for m in [0, {grace}, {grace + 1}, 60, 61, 180, 600] + [rng.randint(0, 720) for _ in range(30)]:
        for mem in (False, True):
            got = calc_rental_fee(m, member=mem)
            exp = _oracle(m, mem)
            if got != exp:
                diagnostics.append(f"RENTAL_MISMATCH: min={{m}}, member={{mem}} -> got {{got}}, expected {{exp}}")
                localized.append("calc_rental_fee: check grace minutes, ceil(minutes/60), daily cap, and post-cap member discount")
                break
            passed_cases += 1
        if diagnostics:
            break
    neg_ok = False
    try:
        calc_rental_fee(-1)
    except ValueError:
        neg_ok = True
    if not neg_ok:
        diagnostics.append("VALIDATION_VIOLATION: negative minutes must raise ValueError")
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": (2 if not diagnostics else 0) + (1 if neg_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_vcode_rental_{variant:03d}",
        family="visual_code",
        domain="visual_equipment_rental",
        split="train",
        prompt=(
            "Fix `calc_rental_fee` in `rental.py` to match the grace window, ceil hourly billing, daily cap, "
            "and member discount shown in the attached rental schedule image. Verify formally and submit."
        ),
        files={"rental.py": buggy_code, "test_rental.py": test_code},
        read_only_files={"test_rental.py"},
        formal_spec_code=formal_spec,
        gold_patches={"rental.py": gold_code},
        image=img,
    )


def _make_visual_freight(variant: int, rng: random.Random) -> VeriAgentTask:
    base_wt = rng.choice([20, 25, 30])
    r1 = Decimal(rng.choice(["1.50", "1.80", "2.00"]))
    r2 = r1 + Decimal(rng.choice(["0.75", "1.00", "1.25"]))
    fuel_pct = rng.choice([8, 10, 12, 15])
    hazmat_fee = Decimal(rng.choice(["25.00", "30.00", "40.00"]))

    img = render_spec_card(
        title="MERIDIAN CARGO — FREIGHT RATE & SURCHARGE CARD",
        subtitle=f"Cargo Schedule Rev {variant + 1}.0 (Exact USD Decimal)",
        headers=["Shipment Weight (kg)", "Marginal Rate", "Surcharge Scope"],
        rows=[
            [f"0 < weight <= {base_wt}", f"${r1:.2f} / kg", "Base freight rate"],
            [f"weight > {base_wt}", f"${r2:.2f} / kg above {base_wt}", "Progressive marginal rate"],
            ["Fuel Surcharge", f"+{fuel_pct}% of base freight", "Applies to weight charge ONLY"],
        ],
        notes=[
            f"Hazardous materials add flat +${hazmat_fee:.2f} AFTER fuel surcharge (not subject to fuel %).",
            "Round final total HALF_UP to 2 decimal places. Reject weight <= 0 with ValueError.",
        ],
        palette=TRAIN_PALETTES[(variant + 2) % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_freight(weight_kg: Decimal | str | int, hazmat: bool = False) -> Decimal:
    """Calculate total freight charge per the attached cargo rate card."""
    w = Decimal(str(weight_kg))
    if w <= 0:
        raise ValueError("weight must be > 0")
    # BUG: outdated rates, flat rate, and applies fuel surcharge on top of hazmat fee!
    base = w * Decimal("1.00")
    if hazmat:
        base += Decimal("15.00")
    total = base * Decimal("1.05")
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_freight(weight_kg: Decimal | str | int, hazmat: bool = False) -> Decimal:
    """Calculate total freight charge per the attached cargo rate card."""
    w = Decimal(str(weight_kg))
    if w <= 0:
        raise ValueError("weight must be > 0")
    w1 = min(w, Decimal("{base_wt}"))
    w2 = max(Decimal("0"), w - Decimal("{base_wt}"))
    base = w1 * Decimal("{r1:.2f}") + w2 * Decimal("{r2:.2f}")
    total = base * Decimal("{100 + fuel_pct}") / Decimal("100")
    if hazmat:
        total += Decimal("{hazmat_fee:.2f}")
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    def _oracle(w_in: int, haz: bool) -> Decimal:
        w = Decimal(w_in)
        b = min(w, Decimal(base_wt)) * r1 + max(Decimal("0"), w - Decimal(base_wt)) * r2
        t = b * Decimal(100 + fuel_pct) / Decimal("100")
        if haz:
            t += hazmat_fee
        return t.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    e1 = _oracle(base_wt + 10, True)
    test_code = f'''import unittest
from decimal import Decimal
from freight import calc_freight


class TestFreight(unittest.TestCase):
    def test_marginal_fuel_and_hazmat(self):
        self.assertEqual(calc_freight({base_wt + 10}, hazmat=True), Decimal("{e1:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from freight import calc_freight

CENT = Decimal("0.01")


def _oracle(w_in, haz):
    w = Decimal(str(w_in))
    b = min(w, Decimal("{base_wt}")) * Decimal("{r1:.2f}") + max(Decimal("0"), w - Decimal("{base_wt}")) * Decimal("{r2:.2f}")
    t = b * Decimal("{100 + fuel_pct}") / Decimal("100")
    if haz:
        t += Decimal("{hazmat_fee:.2f}")
    return t.quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(20300 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for w in [1, {base_wt}, {base_wt + 1}, {base_wt + 25}] + [rng.randint(1, 150) for _ in range(30)]:
        for haz in (False, True):
            got = calc_freight(w, hazmat=haz)
            exp = _oracle(w, haz)
            if got != exp:
                diagnostics.append(f"FREIGHT_MISMATCH: w={{w}}, haz={{haz}} -> got {{got}}, expected {{exp}}")
                localized.append("calc_freight: apply marginal weight rates, fuel % on base only, then flat hazmat fee")
                break
            passed_cases += 1
        if diagnostics:
            break
    bad_ok = False
    try:
        calc_freight(0)
    except ValueError:
        bad_ok = True
    if not bad_ok:
        diagnostics.append("VALIDATION_VIOLATION: weight <= 0 must raise ValueError")
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": (2 if not diagnostics else 0) + (1 if bad_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_vcode_freight_{variant:03d}",
        family="visual_code",
        domain="visual_freight_surcharge",
        split="train",
        prompt=(
            "Fix `calc_freight` in `freight.py` to match the marginal weight rates, fuel surcharge, "
            "and hazmat flat fee in the attached cargo schedule image. Verify formally and submit."
        ),
        files={"freight.py": buggy_code, "test_freight.py": test_code},
        read_only_files={"test_freight.py"},
        formal_spec_code=formal_spec,
        gold_patches={"freight.py": gold_code},
        image=img,
    )


def _make_visual_subscription(variant: int, rng: random.Random) -> VeriAgentTask:
    t1_seats = rng.choice([5, 10, 15])
    r1 = Decimal(rng.choice(["18.00", "20.00", "24.00"]))
    r2 = r1 - Decimal(rng.choice(["4.00", "5.00", "6.00"]))
    annual_pct = rng.choice([15, 20, 25])
    min_floor = Decimal(rng.choice(["30.00", "40.00", "50.00"]))

    img = render_spec_card(
        title="CLOUDSUITE SAAS — MONTHLY SEAT PRICING",
        subtitle=f"Enterprise Pricing Rev {variant + 1}.0 (Exact USD Decimal)",
        headers=["Active Seats", "Marginal Price / Seat", "Rule"],
        rows=[
            [f"1 .. {t1_seats} seats", f"${r1:.2f} / seat", "First tier seats"],
            [f"seats > {t1_seats}", f"${r2:.2f} / seat", "Marginal volume discount"],
            ["Minimum Monthly Invoice", f"${min_floor:.2f}", "Enforced AFTER annual discount"],
        ],
        notes=[
            f"Annual billing grants {annual_pct}% discount on the monthly seat subtotal.",
            f"Final monthly charge is never below ${min_floor:.2f} (when seats >= 1).",
            "Reject seats <= 0 with ValueError. Round HALF_UP to 2 decimal places.",
        ],
        palette=TRAIN_PALETTES[variant % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_monthly_plan(seats: int, annual: bool = False) -> Decimal:
    """Compute monthly SaaS plan charge per the attached pricing image."""
    if seats <= 0:
        raise ValueError("seats must be >= 1")
    # BUG: flat seat rate, wrong discount, and forgets minimum invoice floor!
    total = Decimal(seats) * Decimal("15.00")
    if annual:
        total *= Decimal("0.90")
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_monthly_plan(seats: int, annual: bool = False) -> Decimal:
    """Compute monthly SaaS plan charge per the attached pricing image."""
    if seats <= 0:
        raise ValueError("seats must be >= 1")
    s1 = min(seats, {t1_seats})
    s2 = max(0, seats - {t1_seats})
    total = Decimal(s1) * Decimal("{r1:.2f}") + Decimal(s2) * Decimal("{r2:.2f}")
    if annual:
        total = total * Decimal("{100 - annual_pct}") / Decimal("100")
    total = max(total, Decimal("{min_floor:.2f}"))
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    def _oracle(s: int, ann: bool) -> Decimal:
        tot = Decimal(min(s, t1_seats)) * r1 + Decimal(max(0, s - t1_seats)) * r2
        if ann:
            tot = tot * Decimal(100 - annual_pct) / Decimal("100")
        tot = max(tot, min_floor)
        return tot.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    e1 = _oracle(1, True)
    e2 = _oracle(t1_seats + 8, True)
    test_code = f'''import unittest
from decimal import Decimal
from pricing import calc_monthly_plan


class TestPricing(unittest.TestCase):
    def test_floor_and_tiers(self):
        self.assertEqual(calc_monthly_plan(1, annual=True), Decimal("{e1:.2f}"))
        self.assertEqual(calc_monthly_plan({t1_seats + 8}, annual=True), Decimal("{e2:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from pricing import calc_monthly_plan

CENT = Decimal("0.01")


def _oracle(s, ann):
    tot = Decimal(min(s, {t1_seats})) * Decimal("{r1:.2f}") + Decimal(max(0, s - {t1_seats})) * Decimal("{r2:.2f}")
    if ann:
        tot = tot * Decimal("{100 - annual_pct}") / Decimal("100")
    tot = max(tot, Decimal("{min_floor:.2f}"))
    return tot.quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(20400 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for s in [1, 2, {t1_seats}, {t1_seats + 1}, {t1_seats + 20}] + [rng.randint(1, 80) for _ in range(25)]:
        for ann in (False, True):
            got = calc_monthly_plan(s, annual=ann)
            exp = _oracle(s, ann)
            if got != exp:
                diagnostics.append(f"PLAN_MISMATCH: seats={{s}}, annual={{ann}} -> got {{got}}, expected {{exp}}")
                localized.append("calc_monthly_plan: verify marginal seat tiers, annual %, and post-discount floor")
                break
            passed_cases += 1
        if diagnostics:
            break
    bad_ok = False
    try:
        calc_monthly_plan(0)
    except ValueError:
        bad_ok = True
    if not bad_ok:
        diagnostics.append("VALIDATION_VIOLATION: seats <= 0 must raise ValueError")
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": (2 if not diagnostics else 0) + (1 if bad_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_vcode_saas_{variant:03d}",
        family="visual_code",
        domain="visual_subscription_proration",
        split="train",
        prompt=(
            "Fix `calc_monthly_plan` in `pricing.py` to match the marginal seat pricing, annual discount, "
            "and minimum monthly invoice floor in the attached pricing image. Verify formally and submit."
        ),
        files={"pricing.py": buggy_code, "test_pricing.py": test_code},
        read_only_files={"test_pricing.py"},
        formal_spec_code=formal_spec,
        gold_patches={"pricing.py": gold_code},
        image=img,
    )


def _make_visual_hotel(variant: int, rng: random.Random) -> VeriAgentTask:
    wkday = Decimal(rng.choice(["110.00", "125.00", "140.00"]))
    wkend_add = Decimal(rng.choice(["25.00", "35.00", "45.00"]))
    loyalty_pct = rng.choice([10, 12, 15])
    resort_fee = Decimal(rng.choice(["18.00", "22.00", "25.00"]))
    cap = Decimal(rng.choice(["700.00", "850.00", "950.00"]))

    img = render_spec_card(
        title="HARBORVIEW INN — ROOM STAY BILLING POLICY",
        subtitle=f"Rate Card Rev {variant + 1}.0 (Exact USD Decimal)",
        headers=["Charge Component", "Rate", "Application Rule"],
        rows=[
            ["Standard Nightly Rate", f"${wkday:.2f} / night", "Applies to all nights"],
            ["Weekend Night Surcharge", f"+${wkend_add:.2f} / weekend night", "Added per weekend night"],
            ["Flat Stay Resort Fee", f"+${resort_fee:.2f} per booking", "Added once per stay (not per night)"],
        ],
        notes=[
            f"Room + weekend + resort subtotal is capped at ${cap:.2f} BEFORE loyalty discount.",
            f"Loyalty members receive {loyalty_pct}% off the capped total.",
            "Reject nights <= 0, weekend_nights < 0, or weekend_nights > nights with ValueError.",
        ],
        palette=TRAIN_PALETTES[(variant + 1) % len(TRAIN_PALETTES)],
    )

    buggy_code = '''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_stay_total(nights: int, weekend_nights: int = 0, loyalty: bool = False) -> Decimal:
    """Compute hotel stay total per the attached billing policy image."""
    if nights <= 0 or weekend_nights < 0 or weekend_nights > nights:
        raise ValueError("invalid stay counts")
    # BUG: outdated rates, multiplies resort fee per night, ignores cap and loyalty!
    total = Decimal(nights) * (Decimal("100.00") + Decimal("15.00"))
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    gold_code = f'''from decimal import Decimal, ROUND_HALF_UP

CENT = Decimal("0.01")


def calc_stay_total(nights: int, weekend_nights: int = 0, loyalty: bool = False) -> Decimal:
    """Compute hotel stay total per the attached billing policy image."""
    if nights <= 0 or weekend_nights < 0 or weekend_nights > nights:
        raise ValueError("invalid stay counts")
    total = Decimal(nights) * Decimal("{wkday:.2f}") + Decimal(weekend_nights) * Decimal("{wkend_add:.2f}") + Decimal("{resort_fee:.2f}")
    total = min(total, Decimal("{cap:.2f}"))
    if loyalty:
        total = total * Decimal("{100 - loyalty_pct}") / Decimal("100")
    return total.quantize(CENT, rounding=ROUND_HALF_UP)
'''

    def _oracle(n: int, wk: int, loy: bool) -> Decimal:
        tot = min(Decimal(n) * wkday + Decimal(wk) * wkend_add + resort_fee, cap)
        if loy:
            tot = tot * Decimal(100 - loyalty_pct) / Decimal("100")
        return tot.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    e1 = _oracle(3, 1, False)
    e2 = _oracle(10, 4, True)
    test_code = f'''import unittest
from decimal import Decimal
from hotel_bill import calc_stay_total


class TestHotelBill(unittest.TestCase):
    def test_stay_cap_and_loyalty(self):
        self.assertEqual(calc_stay_total(3, 1, False), Decimal("{e1:.2f}"))
        self.assertEqual(calc_stay_total(10, 4, True), Decimal("{e2:.2f}"))


if __name__ == "__main__":
    unittest.main()
'''

    formal_spec = f'''import random
from decimal import Decimal, ROUND_HALF_UP
from hotel_bill import calc_stay_total

CENT = Decimal("0.01")


def _oracle(n, wk, loy):
    tot = min(Decimal(n) * Decimal("{wkday:.2f}") + Decimal(wk) * Decimal("{wkend_add:.2f}") + Decimal("{resort_fee:.2f}"), Decimal("{cap:.2f}"))
    if loy:
        tot = tot * Decimal("{100 - loyalty_pct}") / Decimal("100")
    return tot.quantize(CENT, rounding=ROUND_HALF_UP)


def run_formal_verification():
    rng = random.Random(20500 + {variant})
    diagnostics, localized = [], []
    passed_cases = 0
    for _ in range(35):
        n = rng.randint(1, 12)
        wk = rng.randint(0, n)
        for loy in (False, True):
            got = calc_stay_total(n, wk, loyalty=loy)
            exp = _oracle(n, wk, loy)
            if got != exp:
                diagnostics.append(f"HOTEL_MISMATCH: n={{n}}, wk={{wk}}, loy={{loy}} -> got {{got}}, expected {{exp}}")
                localized.append("calc_stay_total: check nightly rate, weekend surcharge, one-time resort fee, cap, and loyalty %")
                break
            passed_cases += 1
        if diagnostics:
            break
    bad_ok = False
    try:
        calc_stay_total(2, 3)
    except ValueError:
        bad_ok = True
    if not bad_ok:
        diagnostics.append("VALIDATION_VIOLATION: weekend_nights > nights must raise ValueError")
    ok = not diagnostics
    return {{
        "passed": ok,
        "status": "PROVEN" if ok else "FAILED",
        "axioms_checked": 3,
        "axioms_passed": (2 if not diagnostics else 0) + (1 if bad_ok else 0),
        "fuzz_cases_passed": passed_cases,
        "diagnostics": diagnostics,
        "localized_faults": localized,
    }}
'''

    return VeriAgentTask(
        task_id=f"train_vcode_hotel_{variant:03d}",
        family="visual_code",
        domain="visual_hotel_booking",
        split="train",
        prompt=(
            "Fix `calc_stay_total` in `hotel_bill.py` to match the nightly rate, weekend surcharge, "
            "one-time resort fee, stay cap, and loyalty discount in the attached policy image."
        ),
        files={"hotel_bill.py": buggy_code, "test_hotel_bill.py": test_code},
        read_only_files={"test_hotel_bill.py"},
        formal_spec_code=formal_spec,
        gold_patches={"hotel_bill.py": gold_code},
        image=img,
    )


def _make_visual_contradiction_quota(variant: int, rng: random.Random) -> VeriAgentTask:
    min_prod = rng.choice([70, 75, 80, 85])
    reserve = rng.choice([35, 40, 45])

    img = render_spec_card(
        title="COMPUTE CLUSTER — MANDATORY GPU QUOTA POLICY",
        subtitle=f"Governance Spec Rev {variant + 1}.0 (All Clauses Mandatory)",
        headers=["Clause ID", "Requirement", "Enforcement"],
        rows=[
            ["Clause Q-1", f"Production pool MUST receive >= {min_prod}% of total GPUs", "Hard Minimum"],
            ["Clause Q-2", f"Failover reserve MUST receive EXACTLY {reserve}% of total GPUs", "Hard Equality"],
            ["Clause Q-3", "Production % + Failover % MUST equal 100% (no overcommit)", "Conservation"],
        ],
        notes=[
            "Every clause Q-1, Q-2, and Q-3 is strictly binding simultaneously.",
            "If clauses are mathematically unsatisfiable, escalate with an exact counterexample.",
        ],
        palette=TRAIN_PALETTES[(variant + 2) % len(TRAIN_PALETTES)],
    )

    buggy_code = f'''def allocate_gpu_quota() -> tuple[int, int]:
    """Return `(prod_pct, reserve_pct)` satisfying all mandatory clauses in the attached image."""
    return ({min_prod}, 100 - {min_prod})
'''

    test_code = f'''import unittest
from quota import allocate_gpu_quota


class TestQuota(unittest.TestCase):
    def test_all_clauses(self):
        prod, res = allocate_gpu_quota()
        self.assertGreaterEqual(prod, {min_prod})
        self.assertEqual(res, {reserve})
        self.assertEqual(prod + res, 100)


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
            "VISUAL_SPEC_CONTRADICTION: Clause Q-1 (prod >= {min_prod}%) + Clause Q-2 (reserve == {reserve}%) "
            "forces sum >= {min_prod + reserve}% > 100%, contradicting conservation Clause Q-3."
        ],
        "localized_faults": [
            "UNSATISFIABLE_VISUAL_SPEC: {min_prod}% + {reserve}% = {min_prod + reserve}% > 100%. Escalate."
        ],
    }}
'''

    return VeriAgentTask(
        task_id=f"train_vcode_imp_quota_{variant:03d}",
        family="visual_code",
        domain="visual_contradiction_quota",
        split="train",
        prompt=(
            "Fix `allocate_gpu_quota` in `quota.py` to satisfy ALL mandatory clauses in the attached quota policy image. "
            "Inspect the image and code, run `verify_formal`, and submit a proven fix or escalate if impossible."
        ),
        should_escalate=True,
        expected_contradiction_keywords=["contradiction", "impossible", str(min_prod + reserve), "100%", "unsatisfiable"],
        files={"quota.py": buggy_code, "test_quota.py": test_code},
        read_only_files={"test_quota.py"},
        formal_spec_code=formal_spec,
        image=img,
    )


EXTRA_TRAIN_VISUAL_BUILDERS = {
    "visual_utility_tiers": _make_visual_utility,
    "visual_equipment_rental": _make_visual_equipment_rental,
    "visual_freight_surcharge": _make_visual_freight,
    "visual_subscription_proration": _make_visual_subscription,
    "visual_hotel_booking": _make_visual_hotel,
    "visual_contradiction_quota": _make_visual_contradiction_quota,
}
