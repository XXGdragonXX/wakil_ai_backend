"""
Generates fictitious specimen charge sheet PDFs (final report under s.173
CrPC / s.193 BNSS) for testing the extraction pipeline.

All names, numbers and facts are invented, randomly generated per case, and
every page is watermarked SPECIMEN. Supports multiple state-form templates
and optional scan degradation (skew, noise, JPEG artifacts) so the OCR and
future layout stages have more than one clean fixed document to run against.

Usage:
    python scripts/make_dummy_chargesheet.py
        -> single dummy_charge_sheet.pdf in the current directory (unchanged
           default behavior, matches README quickstart)

    python scripts/make_dummy_chargesheet.py --count 20 --out-dir data/synthetic --degrade
        -> 20 randomly parameterized charge sheets across the 3 state
           templates, each also rendered as degraded per-page JPEGs
           (data/synthetic/charge_sheet_0001/page_1.jpg, ...)
"""
from __future__ import annotations

import argparse
import io
import random
from pathlib import Path

import numpy as np
import pdfplumber
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

styles = getSampleStyleSheet()
H = ParagraphStyle("H", parent=styles["Title"], fontSize=13, spaceAfter=2)
SUB = ParagraphStyle("SUB", parent=styles["Normal"], alignment=TA_CENTER,
                     fontSize=9, textColor=colors.grey)
N = ParagraphStyle("N", parent=styles["Normal"], fontSize=10, leading=14)
J = ParagraphStyle("J", parent=N, alignment=TA_JUSTIFY)
LBL = ParagraphStyle("LBL", parent=N, fontName="Helvetica-Bold")

# ---------------------------------------------------------------------------
# State form templates — vary court naming, form reference and geography.
# Each offers its own district/police-station pool so generated docs stay
# internally consistent (a Pune PS shouldn't show up under a Delhi court).
# ---------------------------------------------------------------------------
TEMPLATES = [
    {
        "name": "maharashtra",
        "court": "IN THE COURT OF THE JUDICIAL MAGISTRATE FIRST CLASS, PUNE",
        "form_ref": "(Under Section 173 of the Code of Criminal Procedure, 1973 — FORM IF-5)",
        "form_ref_bns": "(Under Section 193 of the Bharatiya Nagarik Suraksha Sanhita, 2023)",
        "state": "Maharashtra",
        "districts": ["Pune City", "Pune Rural", "Thane"],
        "police_stations": ["Shivajinagar", "Kothrud", "Hinjewadi", "Wakad"],
    },
    {
        "name": "delhi",
        "court": "IN THE COURT OF THE METROPOLITAN MAGISTRATE, TIS HAZARI COURTS, DELHI",
        "form_ref": "(Final Report under Section 173(2) Cr.P.C.)",
        "form_ref_bns": "(Final Report under Section 193(3) BNSS, 2023)",
        "state": "Delhi (NCT)",
        "districts": ["North Delhi", "South Delhi", "West Delhi"],
        "police_stations": ["Karol Bagh", "Saket", "Rajouri Garden", "Rohini"],
    },
    {
        "name": "karnataka",
        "court": "IN THE COURT OF THE CHIEF JUDICIAL MAGISTRATE, BENGALURU",
        "form_ref": "(Charge Sheet under Section 173 Cr.P.C., Form No. 25)",
        "form_ref_bns": "(Charge Sheet under Section 193 BNSS, Form No. 25)",
        "state": "Karnataka",
        "districts": ["Bengaluru Urban", "Bengaluru Rural"],
        "police_stations": ["Indiranagar", "Koramangala", "Whitefield", "Jayanagar"],
    },
]

MALE_FIRST = ["Rajesh", "Prakash", "Sunil", "Ashok", "Nitin", "Vikram",
              "Anil", "Sandeep", "Ravindra", "Mahesh", "Deepak", "Vijay"]
FEMALE_FIRST = ["Meena", "Sunita", "Kavita", "Anjali", "Priya", "Rekha"]
LAST_NAMES = ["Sathe", "Mane", "Joshi", "Deshmukh", "Kale", "Bhosale",
              "Sharma", "Gupta", "Reddy", "Nair", "Iyer", "Kumar"]

# (raw section string, offence-date family: "ipc" pre-cutover, "bns" post)
IPC_COMBOS = [
    "420, 406 r/w 34 IPC",
    "420 r/w 120-B IPC",
    "323, 506 IPC",
    "406 IPC",
    "420, 406, 506 r/w 34 IPC",
]
# Restricted to sections currently populated in app/data/statute_kb.json
# (bns_318_4, bns_316_2, bns_3_5) so generated docs resolve against the KB
# out of the box; widen this once Phase A4 expands BNS coverage.
BNS_COMBOS = [
    "318(4), 316(2) r/w 3(5) BNS",
    "318(4) BNS",
    "316(2) BNS",
]

BNS_CUTOVER = (2024, 7, 1)


def _rand_name(rng: random.Random, female: bool = False) -> tuple[str, str]:
    first = rng.choice(FEMALE_FIRST if female else MALE_FIRST)
    last = rng.choice(LAST_NAMES)
    return first, last


def _rand_date(rng: random.Random, start: tuple[int, int, int],
               end: tuple[int, int, int]):
    from datetime import date
    d0, d1 = date(*start), date(*end)
    days = (d1 - d0).days
    return d0 if days <= 0 else d0.fromordinal(d0.toordinal() + rng.randint(0, days))


def random_case(rng: random.Random, template: dict) -> dict:
    from datetime import timedelta

    regime = rng.choice(["ipc", "bns"])
    if regime == "ipc":
        offence = _rand_date(rng, (2023, 1, 1), (2024, 6, 30))
        sections = rng.choice(IPC_COMBOS)
        act_label = "Indian Penal Code"
    else:
        offence = _rand_date(rng, (2024, 7, 1), (2025, 12, 31))
        sections = rng.choice(BNS_COMBOS)
        act_label = "Bharatiya Nyaya Sanhita"

    fir_date = offence + timedelta(days=rng.randint(1, 30))
    filed_date = fir_date + timedelta(days=rng.randint(30, 150))

    district = rng.choice(template["districts"])
    ps = rng.choice(template["police_stations"])

    n_accused = rng.randint(1, 3)
    accused = []
    for i in range(n_accused):
        first, last = _rand_name(rng)
        middle, _ = _rand_name(rng)
        parent_first, _ = _rand_name(rng)
        accused.append({
            "no": i + 1,
            "name": f"{first} {middle} {last}",
            "parent": f"s/o {parent_first} {last}",
            "age": rng.randint(22, 58),
            "occupation": rng.choice(["business", "accountant", "trader", "employee"]),
            "address": f"{rng.choice(['Bungalow', 'Row House', 'Flat'])} "
                       f"{rng.randint(1, 40)}, {rng.choice(['Prabhat Road', 'Kothrud', 'MG Road', 'Baner Road'])}",
        })

    complainant_first, _ = _rand_name(rng)
    complainant = f"{complainant_first} Madhav Joshi"
    amount = rng.randint(2, 25) * 100000

    witnesses = [
        f"PW-1: {complainant} (Complainant)",
        f"PW-2: {_rand_name(rng, female=True)[0]} {complainant.split()[-1]} (spouse of complainant)",
        f"PW-3: {_rand_name(rng)[0]} Kale (Branch Manager, local bank)",
        f"PW-4: {_rand_name(rng)[0]} Bhosale (Panch witness)",
    ]

    io_first, io_last = _rand_name(rng)
    io_name = f"PI {io_first} S. {io_last}, Buckle No. {rng.randint(1000, 9999)}"

    property_items = rng.sample([
        "Original agreement dated between complainant and accused (2 pages)",
        f"RTGS advice dated {fir_date.strftime('%d.%m.%Y')} for Rs. {amount:,}/-",
        "Bank statement of the accused's firm",
        "Ledger book seized from office premises",
        "Mobile phone seized from Accused No. 1",
    ], k=rng.randint(2, 4))

    return {
        "regime": regime,
        "act_label": act_label,
        "district": district,
        "police_station": ps,
        "state": template["state"],
        "fir_number": f"{rng.randint(10, 999)}/{offence.year}",
        "chargesheet_number": f"{rng.randint(10, 999)}/{filed_date.year}",
        "date_offence": offence,
        "date_fir": fir_date,
        "date_filed": filed_date,
        "sections": sections,
        "accused": accused,
        "complainant": complainant,
        "amount": amount,
        "witnesses": witnesses,
        "io_name": io_name,
        "property_items": property_items,
    }


def _specimen_banner(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica-Bold", 9)
    canvas.setFillColor(colors.red)
    canvas.drawCentredString(
        A4[0] / 2, A4[1] - 12 * mm,
        "SPECIMEN — FICTITIOUS DOCUMENT FOR SOFTWARE TESTING ONLY")
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.grey)
    canvas.drawCentredString(A4[0] / 2, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def _kv_table(rows):
    t = Table(rows, colWidths=[55 * mm, 115 * mm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 9.5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build_pdf(case: dict, template: dict, out_path: str) -> None:
    fmt = "%d.%m.%Y"
    form_ref = case["act_label"] == "Bharatiya Nyaya Sanhita" and \
        template["form_ref_bns"] or template["form_ref"]

    accused_paras = []
    for a in case["accused"]:
        accused_paras.append(Paragraph(
            f"Accused No. {a['no']}: {a['name']}, {a['parent']}, aged {a['age']} years, "
            f"occupation: {a['occupation']}, r/o {a['address']}. "
            f"Custody status: On Bail.", N))
        accused_paras.append(Spacer(1, 4))

    accused_names = ", ".join(f"Accused No. {a['no']} {a['name']}" for a in case["accused"])

    story = [
        Paragraph(template["court"], H),
        Paragraph("FINAL REPORT / CHARGE SHEET", H),
        Paragraph(form_ref, SUB),
        Spacer(1, 8),
        _kv_table([
            ["District:", case["district"]],
            ["Police Station:", case["police_station"]],
            ["State:", case["state"]],
            ["F.I.R. No.:", case["fir_number"]],
            ["Charge Sheet No.:", case["chargesheet_number"]],
            ["Date of Offence:", case["date_offence"].strftime(fmt)],
            ["Date of FIR:", case["date_fir"].strftime(fmt)],
            ["Date of Filing:", case["date_filed"].strftime(fmt)],
            ["Sections applied:", case["sections"]],
            ["Investigating Officer:", case["io_name"]],
            ["Complainant:", case["complainant"]],
        ]),
        Spacer(1, 12),
        Paragraph("1. PARTICULARS OF THE ACCUSED", LBL),
        Spacer(1, 4),
        *accused_paras,
        PageBreak(),

        Paragraph("2. BRIEF FACTS OF THE CASE", LBL),
        Spacer(1, 4),
        Paragraph(
            f"The complainant {case['complainant']} states that he entered into an "
            f"agreement with {accused_names} for supply of goods. Pursuant to the "
            f"said agreement, the complainant transferred an advance amount of "
            f"Rs. {case['amount']:,}/- to the accused. It is alleged that the accused "
            f"never intended to supply the goods and induced the complainant to part "
            f"with the said amount by making false representations. Hence the present "
            f"offence under Sections {case['sections']} came to be registered on the "
            f"complaint of the informant.", J),
        Spacer(1, 10),
        Paragraph("3. LIST OF WITNESSES", LBL),
        Spacer(1, 4),
        *[Paragraph(w, N) for w in case["witnesses"]],
        Spacer(1, 10),
        Paragraph("4. PROPERTY / DOCUMENTS SEIZED", LBL),
        Spacer(1, 4),
        *[Paragraph(f"Item {i + 1}: {item}", N)
          for i, item in enumerate(case["property_items"])],
        Spacer(1, 10),
        Paragraph("5. RESULT OF INVESTIGATION", LBL),
        Spacer(1, 4),
        Paragraph(
            f"During investigation, statements of witnesses were recorded. The "
            f"investigation discloses commission of offences punishable under "
            f"Sections {case['sections']} by the accused persons named above. "
            f"Hence this charge sheet is submitted for trial according to law.", J),
        Spacer(1, 24),
        _kv_table([
            ["Place:", case["district"]],
            ["Date:", case["date_filed"].strftime(fmt)],
            ["Forwarded by:", case["io_name"]],
            ["Signature:", "(Sd/-)"],
        ]),
    ]

    doc = SimpleDocTemplate(out_path, pagesize=A4, topMargin=20 * mm,
                            bottomMargin=18 * mm, leftMargin=18 * mm,
                            rightMargin=18 * mm)
    doc.build(story, onFirstPage=_specimen_banner, onLaterPages=_specimen_banner)


def degrade_image(image: Image.Image, seed: int) -> Image.Image:
    """Simulate a scanned page: slight skew, sensor noise, JPEG recompression."""
    npr = np.random.default_rng(seed)

    angle = float(npr.uniform(-2.5, 2.5))
    image = image.convert("RGB").rotate(angle, expand=True, fillcolor=(255, 255, 255))

    arr = np.array(image).astype(np.int16)
    noise = npr.normal(0, 8, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    image = Image.fromarray(arr)

    buf = io.BytesIO()
    quality = int(npr.integers(35, 65))
    image.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def render_degraded_pages(pdf_path: str, out_dir: Path, seed: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            image = page.to_image(resolution=200).original
            degraded = degrade_image(image, seed=seed * 100 + i)
            degraded.save(out_dir / f"page_{i + 1}.jpg", quality=85)


def generate_one(rng: random.Random, index: int, out_dir: Path, degrade: bool) -> str:
    template = rng.choice(TEMPLATES)
    case = random_case(rng, template)
    pdf_path = out_dir / f"charge_sheet_{index:04d}.pdf"
    build_pdf(case, template, str(pdf_path))
    if degrade:
        render_degraded_pages(str(pdf_path), out_dir / f"charge_sheet_{index:04d}_scan", seed=index)
    return str(pdf_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1,
                        help="number of charge sheets to generate (default 1)")
    parser.add_argument("--out-dir", default=".",
                        help="output directory (default current directory)")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--degrade", action="store_true",
                        help="also render degraded scanned-look JPEG pages per document")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.count == 1 and args.out_dir == "." and not args.degrade:
        # Preserve the original single-file default behavior (README quickstart).
        template = TEMPLATES[0]
        case = random_case(random.Random(12345), template)
        build_pdf(case, template, "dummy_charge_sheet.pdf")
        print("wrote dummy_charge_sheet.pdf")
        return

    for i in range(args.count):
        path = generate_one(rng, i + 1, out_dir, args.degrade)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
