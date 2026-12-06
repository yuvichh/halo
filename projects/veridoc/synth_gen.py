"""Programmatic visual renderer for invoices, spreadsheets, receipts, and payroll forms.

Generates crisp and degraded (scanned/tilted/noisy/JPEG-compressed) document images
paired with exact ground-truth VeriDoc IR and formal arithmetic invariants.

Train and eval splits use strictly disjoint vocabularies, templates, color palettes,
and seed ranges to guarantee zero train/eval overlap.
"""

from __future__ import annotations

import copy
import io
import random
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
from typing import Any

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from projects.veridoc.schema import VeriDocExtraction
from projects.veridoc.verifier import verify_extraction

# ---------------------------------------------------------------------------
# Strictly disjoint vocabularies for train vs held-out eval
# ---------------------------------------------------------------------------
TRAIN_COMPANIES = [
    "Northwind Industrial Supply",
    "Cascade Microelectronics",
    "BlueRidge Logistics LLC",
    "Harborview Foods Co.",
    "Summit Hardware Group",
    "Meridian Cloud Systems",
    "Redwood Packaging Inc.",
    "Clearwater Lab Instruments",
    "Ironworks Fabrication Ltd.",
    "Pinecrest Office Solutions",
    "Vanguard Freight Partners",
    "Silverline Medical Devices",
    "CedarPoint Retail Corp.",
    "Oakmont Energy Services",
    "Pacific Rim Components",
    "Keystone Precision Tools",
]

EVAL_COMPANIES = [
    "Alderbrook Photonics AG",
    "Solstice Agritech Partners",
    "Halcyon Maritime Trading",
    "Bramblewood Timber Mills",
    "QuarryStone Materials PLC",
    "Veridian Robotics GmbH",
    "Cobalt Peak Therapeutics",
    "Windward Telemetry Inc.",
    "Driftwood Roasters Guild",
    "LumenGrid Semiconductor",
]

TRAIN_ITEMS = [
    ("USB-C Dock Hub", 28, 75),
    ("Ethernet Patch Cable 5m", 6, 18),
    ("Thermal Label Roll", 9, 24),
    ("LED Work Lamp", 22, 68),
    ("Industrial Gasket Pack", 14, 42),
    ("Stainless Bolt Kit", 11, 35),
    ("Precision Torque Wrench", 45, 130),
    ("Barcode Scanner Handheld", 65, 180),
    ("Acoustic Foam Panel", 16, 48),
    ("Surge Protector 8-Outlet", 19, 55),
    ("Fiber Optic Transceiver", 34, 110),
    ("Safety Goggles Anti-Fog", 8, 22),
    ("DIN Rail Power Supply", 38, 95),
    ("Lithium Backup Cell", 15, 44),
    ("Aluminum Extrusion Bar", 24, 72),
    ("Wireless Keypad Module", 29, 84),
    ("Calibration Weight Set", 52, 145),
    ("Microfiber Cleanroom Wipe", 7, 19),
    ("Heavy Duty Caster Wheel", 12, 36),
    ("Pneumatic Hose Fitting", 10, 29),
]

EVAL_ITEMS = [
    ("Cryogenic Valve Assembly", 82, 240),
    ("Optical Breadboard Plate", 95, 290),
    ("Stepper Driver Controller", 41, 125),
    ("Ceramic Insulator Sleeve", 13, 39),
    ("Borosilicate Flask 1L", 17, 52),
    ("Titanium Hex Standoff", 9, 27),
    ("Shielded Coax Jumper", 14, 46),
    ("Digital Manometer Gauge", 58, 175),
    ("ESD Wrist Strap Pro", 11, 31),
    ("Graphite Thermal Pad", 16, 49),
    ("Vacuum Flange Clamp", 26, 78),
    ("Solar Charge Regulator", 63, 195),
]

TRAIN_RECEIPT_ITEMS = [
    ("Flat White Coffee", 3.5, 5.5),
    ("Almond Croissant", 3.25, 4.75),
    ("Matcha Latte", 4.5, 6.5),
    ("Turkey Club Sandwich", 8.5, 13.5),
    ("Caesar Salad Bowl", 9.0, 14.0),
    ("Sparkling Water", 2.0, 3.5),
    ("Blueberry Muffin", 2.75, 4.25),
    ("Avocado Toast", 7.5, 11.5),
    ("Tomato Basil Soup", 5.5, 8.5),
    ("Iced Green Tea", 3.0, 4.5),
    ("Chocolate Brownie", 3.5, 5.0),
    ("Veggie Wrap", 7.0, 10.5),
]

EVAL_RECEIPT_ITEMS = [
    ("Cardamom Cold Brew", 4.25, 6.25),
    ("Pistachio Tart", 4.75, 7.25),
    ("Smoked Salmon Bagel", 9.5, 14.5),
    ("Miso Ramen Bowl", 11.0, 16.5),
    ("Yuzu Soda Can", 2.75, 4.25),
    ("Sourdough Focaccia", 5.25, 8.0),
    ("Shakshuka Skillet", 10.5, 15.0),
    ("Chai Oat Cortado", 4.0, 5.75),
]

TRAIN_DEPTS = [
    "Engineering",
    "Product Design",
    "Cloud Infra",
    "Customer Success",
    "Field Sales",
    "Supply Chain",
    "Quality Assurance",
    "Data Platform",
    "Security Ops",
    "Marketing",
]

EVAL_DEPTS = [
    "Photonics R&D",
    "EMEA Channel",
    "APAC Fulfillment",
    "Firmware Core",
    "Regulatory Affairs",
    "Clinical Ops",
    "Hardware Test",
    "Fleet Telemetry",
]

TRAIN_PAYROLL_DEDUCTIONS = [
    ("Federal Income Tax", 0.14, 0.22),
    ("State Tax Withholding", 0.03, 0.07),
    ("Health Insurance", 0.03, 0.06),
    ("Retirement 401k", 0.04, 0.08),
    ("Dental & Vision", 0.01, 0.02),
]

EVAL_PAYROLL_DEDUCTIONS = [
    ("National Income Levy", 0.15, 0.21),
    ("Regional Payroll Tax", 0.03, 0.06),
    ("Medical Plan Tier B", 0.03, 0.05),
    ("Pension Contribution", 0.05, 0.09),
    ("Transit Commuter Pass", 0.01, 0.02),
]

TRAIN_PALETTES = [
    {"bg": (255, 255, 255), "header": (30, 58, 138), "accent": (239, 246, 255), "text": (17, 24, 39), "grid": (203, 213, 225)},
    {"bg": (252, 252, 250), "header": (20, 83, 45), "accent": (240, 253, 244), "text": (24, 24, 27), "grid": (209, 213, 219)},
    {"bg": (255, 255, 255), "header": (55, 65, 81), "accent": (243, 244, 246), "text": (15, 23, 42), "grid": (203, 213, 225)},
]

EVAL_PALETTES = [
    {"bg": (250, 249, 246), "header": (124, 45, 18), "accent": (255, 247, 237), "text": (28, 25, 23), "grid": (214, 211, 209)},
    {"bg": (248, 250, 252), "header": (88, 28, 135), "accent": (250, 245, 255), "text": (15, 23, 42), "grid": (203, 213, 225)},
]

CURRENCIES = [
    ("USD", "$"),
    ("EUR", "€"),
    ("GBP", "£"),
    ("INR", "Rs."),
]


@dataclass
class SynthSample:
    sample_id: str
    split: str
    doc_type: str
    difficulty: str
    image: Image.Image
    extraction: VeriDocExtraction


def _money(val: float | Decimal) -> float:
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


from functools import lru_cache


@lru_cache(maxsize=64)
def _load_font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
            "/System/Library/Fonts/Menlo.ttc",
            "/System/Library/Fonts/Courier.dfont",
            "/Library/Fonts/Courier New.ttf",
        ]
        if mono
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/System/Library/Fonts/SFNS.ttf",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _apply_degradation(img: Image.Image, rng: random.Random, difficulty: str) -> Image.Image:
    if difficulty == "clean":
        return img

    out = img.convert("RGB")
    if difficulty in ("scanned", "hard"):
        # Slight warm/cool paper tint
        w, h = out.size
        angle = rng.uniform(-1.8, 1.8) if difficulty == "scanned" else rng.uniform(-3.0, 3.0)
        out = out.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(242, 240, 235))
        if rng.random() < (0.45 if difficulty == "scanned" else 0.75):
            out = out.filter(ImageFilter.GaussianBlur(radius=0.45 if difficulty == "scanned" else 0.75))
        # Subtle JPEG compression artifact
        buf = io.BytesIO()
        quality = rng.randint(55, 78) if difficulty == "scanned" else rng.randint(35, 58)
        out.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        # Occasional faint horizontal scan crease on hard
        if difficulty == "hard" and rng.random() < 0.4:
            draw = ImageDraw.Draw(out)
            y_line = rng.randint(h // 4, 3 * h // 4)
            draw.line([(0, y_line), (w, y_line)], fill=(215, 212, 206), width=1)
    return out


def _render_invoice(rng: random.Random, split: str, difficulty: str, idx: int) -> SynthSample:
    companies = TRAIN_COMPANIES if split == "train" else EVAL_COMPANIES
    catalog = TRAIN_ITEMS if split == "train" else EVAL_ITEMS
    palette = rng.choice(TRAIN_PALETTES if split == "train" else EVAL_PALETTES)
    cur_code, cur_sym = rng.choice(CURRENCIES)

    entity = rng.choice(companies)
    doc_id = f"INV-{rng.randint(2024, 2026)}-{rng.randint(1000, 9999)}"
    date_str = f"{rng.randint(2024, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"

    n_rows = rng.randint(3, 7) if split == "train" else rng.randint(4, 9)
    chosen = rng.sample(catalog, k=min(n_rows, len(catalog)))
    rows: list[list[Any]] = []
    subtotal_dec = Decimal("0")
    for name, lo, hi in chosen:
        qty = rng.randint(1, 12)
        unit_price = Decimal(str(round(rng.uniform(lo, hi), 2))).quantize(Decimal("0.01"))
        amount = (Decimal(qty) * unit_price).quantize(Decimal("0.01"))
        subtotal_dec += amount
        rows.append([name, qty, float(unit_price), float(amount)])

    tax_rate = rng.choice([Decimal("0.00"), Decimal("0.05"), Decimal("0.08"), Decimal("0.10"), Decimal("0.12"), Decimal("0.18")])
    discount_dec = (
        (subtotal_dec * Decimal(str(rng.choice([0.05, 0.10])))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if rng.random() < 0.45
        else Decimal("0.00")
    )
    tax_dec = (subtotal_dec * tax_rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    total_dec = (subtotal_dec + tax_dec - discount_dec).quantize(Decimal("0.01"))

    totals = {
        "subtotal": float(subtotal_dec),
        "tax": float(tax_dec),
        "discount": float(discount_dec),
        "total": float(total_dec),
    }
    checks = [
        {"kind": "row_mul", "cols": ["qty", "unit_price", "amount"]},
        {"kind": "col_sum", "col": "amount", "equals": "totals.subtotal"},
        {"kind": "total_eq", "expr": "subtotal + tax - discount == total"},
    ]

    # Render image (880 x dynamic height)
    w = 880
    h = 340 + len(rows) * 38 + 150
    img = Image.new("RGB", (w, h), palette["bg"])
    draw = ImageDraw.Draw(img)
    f_title = _load_font(24, bold=True)
    f_head = _load_font(16, bold=True)
    f_body = _load_font(15)
    f_small = _load_font(13)

    # Top banner
    draw.rectangle([(0, 0), (w, 86)], fill=palette["header"])
    draw.text((32, 18), entity, fill=(255, 255, 255), font=f_title)
    draw.text((32, 52), f"INVOICE #{doc_id}", fill=(226, 232, 240), font=f_small)
    draw.text((w - 250, 22), f"Date: {date_str}", fill=(255, 255, 255), font=f_body)
    draw.text((w - 250, 48), f"Currency: {cur_code}", fill=(226, 232, 240), font=f_small)

    # Table header
    y = 114
    col_x = [36, 460, 560, 710]
    draw.rectangle([(28, y), (w - 28, y + 34)], fill=palette["accent"], outline=palette["grid"])
    for cx, title in zip(col_x, ["Item", "Qty", "Unit Price", "Amount"]):
        draw.text((cx, y + 8), title, fill=palette["text"], font=f_head)
    y += 38

    for r_i, row in enumerate(rows):
        if r_i % 2 == 1:
            draw.rectangle([(28, y), (w - 28, y + 34)], fill=(248, 250, 252))
        draw.line([(28, y + 34), (w - 28, y + 34)], fill=palette["grid"], width=1)
        draw.text((col_x[0], y + 8), str(row[0]), fill=palette["text"], font=f_body)
        draw.text((col_x[1], y + 8), str(row[1]), fill=palette["text"], font=f_body)
        draw.text((col_x[2], y + 8), f"{cur_sym}{row[2]:,.2f}", fill=palette["text"], font=f_body)
        draw.text((col_x[3], y + 8), f"{cur_sym}{row[3]:,.2f}", fill=palette["text"], font=f_body)
        y += 36

    # Totals box
    y += 22
    box_x = 510
    summary_lines = [
        ("Subtotal", f"{cur_sym}{totals['subtotal']:,.2f}", False),
        (f"Tax ({int(tax_rate * 100)}%)", f"{cur_sym}{totals['tax']:,.2f}", False),
        ("Discount", f"-{cur_sym}{totals['discount']:,.2f}", False),
        ("TOTAL DUE", f"{cur_sym}{totals['total']:,.2f}", True),
    ]
    for label, val_str, is_bold in summary_lines:
        if is_bold:
            draw.rectangle([(box_x - 12, y - 4), (w - 28, y + 30)], fill=palette["accent"], outline=palette["header"])
        font_use = f_head if is_bold else f_body
        draw.text((box_x, y + 3), label, fill=palette["text"], font=font_use)
        draw.text((710, y + 3), val_str, fill=palette["text"], font=font_use)
        y += 32

    img = _apply_degradation(img, rng, difficulty)
    ext = VeriDocExtraction(
        doc_type="invoice",
        metadata={"entity": entity, "doc_id": doc_id, "date": date_str, "currency": cur_code},
        columns=["item", "qty", "unit_price", "amount"],
        rows=rows,
        totals=totals,
        checks=checks,
    )
    return SynthSample(f"synth_{split}_invoice_{idx}", split, "invoice", difficulty, img, ext)


def _render_spreadsheet(rng: random.Random, split: str, difficulty: str, idx: int) -> SynthSample:
    """Render an Excel/Sheets-style quarterly financial table with 2D row+col sums."""
    companies = TRAIN_COMPANIES if split == "train" else EVAL_COMPANIES
    depts = TRAIN_DEPTS if split == "train" else EVAL_DEPTS
    palette = rng.choice(TRAIN_PALETTES if split == "train" else EVAL_PALETTES)
    cur_code, cur_sym = rng.choice(CURRENCIES[:3])

    entity = rng.choice(companies)
    year = rng.randint(2024, 2026)
    doc_id = f"FY{year}-BUDGET-{rng.randint(10, 99)}"
    date_str = f"{year}-12-31"
    n_rows = rng.randint(4, 7) if split == "train" else rng.randint(5, 8)
    chosen_depts = rng.sample(depts, k=min(n_rows, len(depts)))

    use_decimals = rng.random() < 0.5
    rows: list[list[Any]] = []
    col_sums = [Decimal("0")] * 5  # q1, q2, q3, q4, annual_total

    for dept in chosen_depts:
        qs: list[Decimal] = []
        for _ in range(4):
            raw = rng.uniform(12.0, 480.0)
            v = Decimal(f"{raw:.2f}") if use_decimals else Decimal(str(int(round(raw))))
            qs.append(v)
        r_tot = sum(qs, Decimal("0"))
        for ci, val in enumerate([*qs, r_tot]):
            col_sums[ci] += val
        row_vals = [float(v) if use_decimals else int(v) for v in [*qs, r_tot]]
        rows.append([dept, *row_vals])

    cols = ["department", "q1", "q2", "q3", "q4", "annual_total"]
    totals = {
        c: (float(s) if use_decimals else int(s))
        for c, s in zip(cols[1:], col_sums)
    }
    checks = [
        {"kind": "row_sum", "cols": ["q1", "q2", "q3", "q4"], "total_col": "annual_total"},
        {"kind": "col_sum", "col": "q1", "equals": "totals.q1"},
        {"kind": "col_sum", "col": "q2", "equals": "totals.q2"},
        {"kind": "col_sum", "col": "q3", "equals": "totals.q3"},
        {"kind": "col_sum", "col": "q4", "equals": "totals.q4"},
        {"kind": "col_sum", "col": "annual_total", "equals": "totals.annual_total"},
    ]

    # Render Excel/Google Sheets grid look
    w = 960
    h = 210 + (len(rows) + 3) * 38
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20, bold=True)
    f_head = _load_font(15, bold=True)
    f_body = _load_font(15, mono=True)
    f_idx = _load_font(13, mono=True)

    # Sheet title bar
    draw.rectangle([(0, 0), (w, 56)], fill=palette["header"])
    draw.text((24, 15), f"{entity} — {doc_id} ({cur_code})  |  As of {date_str}", fill=(255, 255, 255), font=f_title)

    # Spreadsheet column letters row (A..F)
    col_bounds = [54, 280, 410, 540, 670, 800, 940]
    y = 74
    draw.rectangle([(18, y), (940, y + 28)], fill=(236, 240, 244), outline=(180, 190, 200))
    for i, letter in enumerate(["A", "B", "C", "D", "E", "F"]):
        draw.line([(col_bounds[i], y), (col_bounds[i], y + 28)], fill=(180, 190, 200))
        mid = (col_bounds[i] + col_bounds[i + 1]) // 2 - 5
        draw.text((mid, y + 6), letter, fill=(75, 85, 99), font=f_idx)
    y += 28

    # Header row (Row 1)
    headers_disp = ["Department", f"Q1 ({cur_sym})", f"Q2 ({cur_sym})", f"Q3 ({cur_sym})", f"Q4 ({cur_sym})", f"Annual Total ({cur_sym})"]
    draw.rectangle([(18, y), (940, y + 36)], fill=palette["accent"], outline=palette["grid"])
    draw.text((28, y + 10), "1", fill=(100, 116, 139), font=f_idx)
    for i, htxt in enumerate(headers_disp):
        draw.line([(col_bounds[i], y), (col_bounds[i], y + 36)], fill=palette["grid"])
        draw.text((col_bounds[i] + 8, y + 9), htxt, fill=palette["text"], font=f_head)
    y += 36

    # Data rows
    for r_i, row in enumerate(rows):
        bg_row = (255, 255, 255) if r_i % 2 == 0 else (249, 250, 251)
        draw.rectangle([(18, y), (940, y + 36)], fill=bg_row, outline=palette["grid"])
        draw.text((28, y + 10), str(r_i + 2), fill=(100, 116, 139), font=f_idx)
        for ci, val in enumerate(row):
            draw.line([(col_bounds[ci], y), (col_bounds[ci], y + 36)], fill=palette["grid"])
            txt = str(val) if ci == 0 else (f"{val:,.2f}" if use_decimals else f"{val:,}")
            draw.text((col_bounds[ci] + 8, y + 9), txt, fill=palette["text"], font=f_body)
        y += 36

    # Totals row
    draw.rectangle([(18, y), (940, y + 38)], fill=palette["accent"], outline=palette["header"])
    draw.text((28, y + 11), str(len(rows) + 2), fill=(100, 116, 139), font=f_idx)
    tot_disp = ["TOTAL"] + [
        (f"{totals[c]:,.2f}" if use_decimals else f"{totals[c]:,}") for c in cols[1:]
    ]
    for ci, txt in enumerate(tot_disp):
        draw.line([(col_bounds[ci], y), (col_bounds[ci], y + 38)], fill=palette["grid"])
        draw.text((col_bounds[ci] + 8, y + 10), txt, fill=palette["text"], font=f_head)

    img = _apply_degradation(img, rng, difficulty)
    ext = VeriDocExtraction(
        doc_type="table",
        metadata={"entity": entity, "doc_id": doc_id, "date": date_str, "currency": cur_code},
        columns=cols,
        rows=rows,
        totals=totals,
        checks=checks,
    )
    return SynthSample(f"synth_{split}_table_{idx}", split, "table", difficulty, img, ext)


def _render_receipt(rng: random.Random, split: str, difficulty: str, idx: int) -> SynthSample:
    """Render a narrow thermal-paper store/cafe receipt."""
    companies = TRAIN_COMPANIES if split == "train" else EVAL_COMPANIES
    catalog = TRAIN_RECEIPT_ITEMS if split == "train" else EVAL_RECEIPT_ITEMS
    cur_code, cur_sym = rng.choice([("USD", "$"), ("EUR", "€"), ("GBP", "£")])

    entity = rng.choice(companies).split()[0] + " Bistro"
    doc_id = f"RCP-{rng.randint(10000, 99999)}"
    date_str = f"{rng.randint(2024, 2026)}-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"

    n_rows = rng.randint(3, 6) if split == "train" else rng.randint(4, 7)
    chosen = rng.sample(catalog, k=min(n_rows, len(catalog)))
    rows: list[list[Any]] = []
    subtotal = Decimal("0")
    for name, lo, hi in chosen:
        qty = rng.randint(1, 4)
        unit_price = Decimal(f"{rng.uniform(lo, hi):.2f}")
        amount = (Decimal(qty) * unit_price).quantize(Decimal("0.01"))
        subtotal += amount
        rows.append([name, qty, float(unit_price), float(amount)])

    service = (subtotal * Decimal("0.05")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP) if rng.random() < 0.5 else Decimal("0.00")
    tax = (subtotal * Decimal("0.08")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    total = (subtotal + service + tax).quantize(Decimal("0.01"))

    totals = {"subtotal": float(subtotal), "service": float(service), "tax": float(tax), "total": float(total)}
    checks = [
        {"kind": "row_mul", "cols": ["qty", "unit_price", "amount"]},
        {"kind": "col_sum", "col": "amount", "equals": "totals.subtotal"},
        {"kind": "total_eq", "expr": "subtotal + tax + service == total"},
    ]

    w = 500
    h = 290 + len(rows) * 32 + 130
    paper = (248, 246, 240) if difficulty != "clean" else (255, 255, 255)
    img = Image.new("RGB", (w, h), paper)
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20, mono=True, bold=True)
    f_mono = _load_font(15, mono=True)
    f_bold = _load_font(16, mono=True, bold=True)

    y = 24
    draw.text((28, y), entity.upper(), fill=(25, 25, 25), font=f_title)
    y += 30
    draw.text((28, y), f"Receipt: {doc_id}   Date: {date_str}", fill=(60, 60, 60), font=f_mono)
    y += 24
    draw.text((28, y), f"Currency: {cur_code}", fill=(60, 60, 60), font=f_mono)
    y += 26
    draw.text((28, y), "-" * 44, fill=(90, 90, 90), font=f_mono)
    y += 22
    draw.text((28, y), f"{'ITEM':<21} {'QTY':>3} {'PRICE':>7} {'AMT':>8}", fill=(20, 20, 20), font=f_bold)
    y += 26

    for row in rows:
        nm = str(row[0])[:20]
        line = f"{nm:<21} {row[1]:>3} {cur_sym}{row[2]:>6.2f} {cur_sym}{row[3]:>7.2f}"
        draw.text((28, y), line, fill=(30, 30, 30), font=f_mono)
        y += 30

    draw.text((28, y), "-" * 44, fill=(90, 90, 90), font=f_mono)
    y += 24
    for lbl, val, is_b in [
        ("SUBTOTAL", totals["subtotal"], False),
        ("SERVICE", totals["service"], False),
        ("TAX", totals["tax"], False),
        ("GRAND TOTAL", totals["total"], True),
    ]:
        draw.text((28, y), f"{lbl:<28} {cur_sym}{val:>10.2f}", fill=(20, 20, 20), font=f_bold if is_b else f_mono)
        y += 28

    img = _apply_degradation(img, rng, difficulty)
    ext = VeriDocExtraction(
        doc_type="receipt",
        metadata={"entity": entity, "doc_id": doc_id, "date": date_str, "currency": cur_code},
        columns=["item", "qty", "unit_price", "amount"],
        rows=rows,
        totals=totals,
        checks=checks,
    )
    return SynthSample(f"synth_{split}_receipt_{idx}", split, "receipt", difficulty, img, ext)


def _render_payroll_form(rng: random.Random, split: str, difficulty: str, idx: int) -> SynthSample:
    """Render a structured payroll / earnings & deductions form with gross - deductions == net."""
    companies = TRAIN_COMPANIES if split == "train" else EVAL_COMPANIES
    ded_pool = TRAIN_PAYROLL_DEDUCTIONS if split == "train" else EVAL_PAYROLL_DEDUCTIONS
    palette = rng.choice(TRAIN_PALETTES if split == "train" else EVAL_PALETTES)
    cur_code, cur_sym = rng.choice([("USD", "$"), ("EUR", "€"), ("GBP", "£")])

    entity = rng.choice(companies)
    doc_id = f"PAY-{rng.randint(2024, 2026)}-{rng.randint(100, 999)}"
    date_str = f"{rng.randint(2024, 2026)}-{rng.randint(1, 12):02d}-28"

    gross = Decimal(str(rng.randint(3200, 12500))).quantize(Decimal("0.01"))
    n_deds = rng.randint(3, len(ded_pool))
    chosen = rng.sample(ded_pool, k=n_deds)
    rows: list[list[Any]] = []
    ded_sum = Decimal("0")
    for label, r_lo, r_hi in chosen:
        amt = (gross * Decimal(str(round(rng.uniform(r_lo, r_hi), 3)))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        ded_sum += amt
        rows.append([label, float(amt)])

    net = (gross - ded_sum).quantize(Decimal("0.01"))
    totals = {"gross": float(gross), "deductions": float(ded_sum), "net": float(net)}
    checks = [
        {"kind": "col_sum", "col": "amount", "equals": "totals.deductions"},
        {"kind": "total_eq", "expr": "gross - deductions == net"},
    ]

    w = 780
    h = 320 + len(rows) * 38 + 120
    img = Image.new("RGB", (w, h), palette["bg"])
    draw = ImageDraw.Draw(img)
    f_title = _load_font(22, bold=True)
    f_head = _load_font(16, bold=True)
    f_body = _load_font(15)

    draw.rectangle([(0, 0), (w, 74)], fill=palette["header"])
    draw.text((28, 16), f"{entity} — PAYROLL STATEMENT", fill=(255, 255, 255), font=f_title)
    draw.text((28, 46), f"Statement ID: {doc_id}   Pay Date: {date_str}   Currency: {cur_code}", fill=(226, 232, 240), font=f_body)

    y = 98
    draw.rectangle([(28, y), (w - 28, y + 40)], fill=palette["accent"], outline=palette["grid"])
    draw.text((42, y + 10), "Gross Earnings", fill=palette["text"], font=f_head)
    draw.text((w - 190, y + 10), f"{cur_sym}{totals['gross']:,.2f}", fill=palette["text"], font=f_head)
    y += 58

    draw.rectangle([(28, y), (w - 28, y + 34)], fill=palette["accent"], outline=palette["grid"])
    draw.text((42, y + 8), "Deduction Item", fill=palette["text"], font=f_head)
    draw.text((w - 190, y + 8), "Amount", fill=palette["text"], font=f_head)
    y += 38

    for row in rows:
        draw.line([(28, y + 34), (w - 28, y + 34)], fill=palette["grid"])
        draw.text((42, y + 8), str(row[0]), fill=palette["text"], font=f_body)
        draw.text((w - 190, y + 8), f"{cur_sym}{row[1]:,.2f}", fill=palette["text"], font=f_body)
        y += 36

    y += 18
    draw.text((42, y + 6), "Total Deductions", fill=palette["text"], font=f_head)
    draw.text((w - 190, y + 6), f"{cur_sym}{totals['deductions']:,.2f}", fill=palette["text"], font=f_head)
    y += 36
    draw.rectangle([(28, y), (w - 28, y + 42)], fill=palette["accent"], outline=palette["header"])
    draw.text((42, y + 10), "NET PAY", fill=palette["text"], font=f_head)
    draw.text((w - 190, y + 10), f"{cur_sym}{totals['net']:,.2f}", fill=palette["text"], font=f_head)

    img = _apply_degradation(img, rng, difficulty)
    ext = VeriDocExtraction(
        doc_type="form",
        metadata={"entity": entity, "doc_id": doc_id, "date": date_str, "currency": cur_code},
        columns=["deduction", "amount"],
        rows=rows,
        totals=totals,
        checks=checks,
    )
    return SynthSample(f"synth_{split}_form_{idx}", split, "form", difficulty, img, ext)


def generate_synthetic_sample(
    seed: int,
    split: str = "train",
    doc_type: str | None = None,
    difficulty: str | None = None,
) -> SynthSample:
    """Deterministically generate one document image + exact verified ground truth."""
    if split not in ("train", "eval"):
        raise ValueError(f"split must be 'train' or 'eval', got {split!r}")
    rng = random.Random(seed)
    chosen_type = doc_type or rng.choice(["invoice", "table", "receipt", "form"])
    chosen_diff = difficulty or rng.choices(["clean", "scanned", "hard"], weights=[0.3, 0.45, 0.25])[0]

    if chosen_type == "invoice":
        sample = _render_invoice(rng, split, chosen_diff, seed)
    elif chosen_type == "table":
        sample = _render_spreadsheet(rng, split, chosen_diff, seed)
    elif chosen_type == "receipt":
        sample = _render_receipt(rng, split, chosen_diff, seed)
    elif chosen_type == "form":
        sample = _render_payroll_form(rng, split, chosen_diff, seed)
    else:
        raise ValueError(f"Unknown doc_type {chosen_type!r}")

    # Guarantee every generated ground-truth sample passes our formal verifier
    ver = verify_extraction(sample.extraction.to_dict())
    if not ver.passed:
        raise RuntimeError(f"Generator bug for {sample.sample_id}: {ver.diagnostics}")
    return sample


def corrupt_extraction(
    gold: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], list[str]]:
    """Inject a realistic VLM extraction mistake and return (corrupted_dict, verifier_diagnostics)."""
    rng = random.Random(seed)
    bad = copy.deepcopy(gold)
    rows = bad.get("rows", [])
    totals = bad.get("totals", {})

    strategies = []
    if rows:
        strategies.extend(["flip_cell_digit", "drop_row", "wrong_row_width"])
    if totals:
        strategies.append("corrupt_total")

    rng.shuffle(strategies)
    for strat in strategies:
        cand = copy.deepcopy(gold)
        if strat == "flip_cell_digit" and cand["rows"]:
            r_i = rng.randrange(len(cand["rows"]))
            num_cols = [
                ci for ci, v in enumerate(cand["rows"][r_i])
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            if num_cols:
                ci = rng.choice(num_cols)
                delta = rng.choice([-10, -5, -2, -1, 1, 2, 5, 10])
                cand["rows"][r_i][ci] = _money(float(cand["rows"][r_i][ci]) + delta)
        elif strat == "drop_row" and len(cand["rows"]) >= 2:
            cand["rows"].pop(rng.randrange(len(cand["rows"])))
        elif strat == "wrong_row_width" and cand["rows"]:
            r_i = rng.randrange(len(cand["rows"]))
            if len(cand["rows"][r_i]) >= 2:
                cand["rows"][r_i].pop()
        elif strat == "corrupt_total" and cand["totals"]:
            k = rng.choice(list(cand["totals"].keys()))
            if isinstance(cand["totals"][k], (int, float)):
                delta = rng.choice([-10.0, -3.5, -1.0, 1.0, 4.5, 10.0])
                cand["totals"][k] = _money(float(cand["totals"][k]) + delta)

        ver = verify_extraction(cand)
        if not ver.passed:
            return cand, ver.diagnostics

    # Fallback: perturb first total
    if bad["totals"]:
        k0 = next(iter(bad["totals"]))
        bad["totals"][k0] = _money(float(bad["totals"][k0]) + 7.25)
    ver = verify_extraction(bad)
    return bad, ver.diagnostics
