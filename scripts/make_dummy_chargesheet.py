"""
Generates a fictitious specimen charge sheet PDF (final report under s.173
CrPC, Maharashtra-style form) for testing the extraction pipeline.

All names, numbers and facts are invented. The document is watermarked
SPECIMEN on every page. Extend this script into the synthetic-data generator:
parameterize the field values, add per-state form templates, then rasterize
and degrade (noise, skew, stamps) to train the layout model.
"""

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

OUT = "dummy_charge_sheet.pdf"

styles = getSampleStyleSheet()
H = ParagraphStyle("H", parent=styles["Title"], fontSize=13, spaceAfter=2)
SUB = ParagraphStyle("SUB", parent=styles["Normal"], alignment=TA_CENTER,
                     fontSize=9, textColor=colors.grey)
N = ParagraphStyle("N", parent=styles["Normal"], fontSize=10, leading=14)
J = ParagraphStyle("J", parent=N, alignment=TA_JUSTIFY)
LBL = ParagraphStyle("LBL", parent=N, fontName="Helvetica-Bold")


def specimen_banner(canvas, doc):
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


def kv_table(rows):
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


story = [
    Paragraph("IN THE COURT OF THE JUDICIAL MAGISTRATE FIRST CLASS, PUNE", H),
    Paragraph("FINAL REPORT / CHARGE SHEET", H),
    Paragraph("(Under Section 173 of the Code of Criminal Procedure, 1973 — FORM IF-5)", SUB),
    Spacer(1, 8),
    kv_table([
        ["District:", "Pune City"],
        ["Police Station:", "Shivajinagar"],
        ["State:", "Maharashtra"],
        ["F.I.R. No.:", "123/2024"],
        ["Charge Sheet No.:", "58/2024"],
        ["Date of Offence:", "15.03.2024"],
        ["Date of FIR:", "18.03.2024"],
        ["Date of Filing:", "30.07.2024"],
        ["Sections applied:", "420, 406 r/w 34 IPC"],
        ["Investigating Officer:", "PI Vikram S. Deshmukh, Buckle No. 4521"],
        ["Complainant:", "Sunil Madhav Joshi, aged 51, r/o Flat 302, Sahyadri "
                         "Residency, Baner Road, Pune"],
    ]),
    Spacer(1, 12),
    Paragraph("1. PARTICULARS OF THE ACCUSED", LBL),
    Spacer(1, 4),
    Paragraph("Accused No. 1: Rajesh Anil Sathe, s/o Anil Sathe, aged 42 years, "
              "occupation: business, r/o Bungalow 14, Prabhat Road, Pune. "
              "Custody status: On Bail (released on bail by order dated "
              "02.04.2024).", N),
    Spacer(1, 4),
    Paragraph("Accused No. 2: Prakash Dattatray Mane, s/o Dattatray Mane, aged "
              "39 years, occupation: accountant, r/o Row House 7, Kothrud, "
              "Pune. Custody status: On Bail (released on bail by order dated "
              "02.04.2024).", N),
    PageBreak(),

    Paragraph("2. BRIEF FACTS OF THE CASE", LBL),
    Spacer(1, 4),
    Paragraph(
        "The complainant Sunil Madhav Joshi states that in January 2024 he "
        "entered into an agreement with Accused No. 1 Rajesh Anil Sathe, "
        "proprietor of M/s Sahara Agro Traders, for the supply of 40 metric "
        "tonnes of turmeric. Pursuant to the said agreement, on 15.03.2024 the "
        "complainant transferred an advance amount of Rs. 18,50,000/- "
        "(Rupees Eighteen Lakh Fifty Thousand only) by RTGS to the current "
        "account of M/s Sahara Agro Traders. It is alleged that Accused No. 1, "
        "in connivance with Accused No. 2 Prakash Dattatray Mane, who "
        "maintained the accounts of the said firm, never intended to supply "
        "the goods and induced the complainant to part with the said amount "
        "by making false representations regarding available stock at the "
        "Vashi APMC godown.", J),
    Spacer(1, 4),
    Paragraph(
        "It is further alleged that upon demand, the accused persons failed "
        "to either supply the goods or refund the amount, and that part of "
        "the amount, namely Rs. 6,00,000/-, was transferred to the personal "
        "savings account of Accused No. 2 on 22.03.2024. Hence the present "
        "offence under Sections 420, 406 read with 34 of the Indian Penal "
        "Code came to be registered on the complaint of the informant.", J),
    Spacer(1, 10),
    Paragraph("3. LIST OF WITNESSES (u/s 173(2)(i)(d) CrPC)", LBL),
    Spacer(1, 4),
    Paragraph("PW-1: Sunil Madhav Joshi (Complainant)", N),
    Paragraph("PW-2: Meena Sunil Joshi (wife of complainant, present during "
              "negotiations)", N),
    Paragraph("PW-3: Ashok Ramchandra Kale (Branch Manager, Janata Sahakari "
              "Bank, Baner Branch)", N),
    Paragraph("PW-4: Nitin Vasant Bhosale (Panch witness)", N),
    Paragraph("PW-5: PI Vikram S. Deshmukh (Investigating Officer)", N),
    Spacer(1, 10),
    Paragraph("4. PROPERTY / DOCUMENTS SEIZED", LBL),
    Spacer(1, 4),
    kv_table([
        ["Item 1:", "Original agreement dated 12.01.2024 (2 pages)"],
        ["Item 2:", "RTGS advice dated 15.03.2024 for Rs. 18,50,000/-"],
        ["Item 3:", "Bank statement of M/s Sahara Agro Traders (Jan-Apr 2024)"],
        ["Item 4:", "Ledger book seized from office premises on 25.03.2024"],
    ]),
    PageBreak(),

    Paragraph("5. RESULT OF INVESTIGATION", LBL),
    Spacer(1, 4),
    Paragraph(
        "During investigation, statements of witnesses were recorded under "
        "Section 161 CrPC. Bank records were obtained under Section 91 CrPC. "
        "The investigation discloses commission of offences punishable under "
        "Sections 420, 406 read with 34 IPC by the accused persons named "
        "above. Sanction for prosecution: Not applicable. Hence this charge "
        "sheet is submitted for trial according to law.", J),
    Spacer(1, 10),
    Paragraph("6. LIST OF ANNEXURES", LBL),
    Spacer(1, 4),
    Paragraph("Annexure A: Copy of FIR No. 123/2024", N),
    Paragraph("Annexure B: Statements of witnesses u/s 161 CrPC (PW-1 to PW-4)", N),
    Paragraph("Annexure C: Seizure panchanama dated 25.03.2024", N),
    Paragraph("Annexure D: Bank records with certificate u/s 65-B, Indian "
              "Evidence Act", N),
    Spacer(1, 24),
    kv_table([
        ["Place:", "Pune"],
        ["Date:", "30.07.2024"],
        ["Forwarded by:", "PI Vikram S. Deshmukh, Police Station Shivajinagar, "
                          "Pune City"],
        ["Signature:", "(Sd/-)"],
    ]),
]

doc = SimpleDocTemplate(OUT, pagesize=A4, topMargin=20 * mm,
                        bottomMargin=18 * mm, leftMargin=18 * mm,
                        rightMargin=18 * mm)
doc.build(story, onFirstPage=specimen_banner, onLaterPages=specimen_banner)
print(f"wrote {OUT}")
