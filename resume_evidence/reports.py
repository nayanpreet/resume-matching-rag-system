"""JSON and minimal portable PDF export (reports remain local)."""
import json
from io import BytesIO
from xml.sax.saxutils import escape


def json_bytes(report: dict) -> bytes:
    return json.dumps(report, indent=2, ensure_ascii=False).encode("utf-8")


def _safe_markup(value: str) -> str:
    # Built-in fonts are not full Unicode: replace unsupported glyphs, don't crash.
    clean = str(value).translate(str.maketrans({"“": "\"", "”": "\"", "‘": "\'", "’": "\'",
                                             "—": " - ", "–": "-", "•": "-", "…": "..."}))
    return escape(clean.encode("latin-1", "replace").decode("latin-1"))


def pdf_bytes(report: dict) -> bytes:
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.enums import TA_CENTER
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepTogether
    from reportlab.lib.units import inch
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=(612, 792), leftMargin=48, rightMargin=48,
                            topMargin=46, bottomMargin=46)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="HeadingMainNew", parent=styles["Heading1"], fontSize=19, leading=23,
                              spaceAfter=15, textColor=colors.HexColor("#123551")))
    styles.add(ParagraphStyle(name="TinyEvidenceNew", parent=styles["Normal"], fontSize=9, leading=13, spaceAfter=6))
    blocks = [Paragraph("Resume Evidence Assessment", styles["HeadingMainNew"]),
              Paragraph(_safe_markup(report.get("disclaimer", "Self-assessment only")), styles["Italic"]), Spacer(1, 14)]
    for item in report.get("requirements", []):
        title = f"{item['id']} [{item['status'].replace('_',' ').title()}] - {item['source']}"
        parts = [Paragraph(_safe_markup(title), styles["Heading3"])]
        for atom in item.get("atoms", []):
            parts.append(Paragraph(_safe_markup(atom["qualification"] + " — " + atom["status"].replace("_", " ")),
                                   styles["TinyEvidenceNew"]))
            parts.append(Paragraph(_safe_markup("Reason: " + atom["reason"]), styles["TinyEvidenceNew"]))
            for evidence in atom.get("evidence", []):
                parts.append(Paragraph(_safe_markup(f"[{evidence['evidence_id']} / {evidence['section']}] “{evidence['quote']}”"),
                                       styles["TinyEvidenceNew"]))
            if atom.get("manual_review"):
                parts.append(Paragraph("Manual review recommended", styles["Italic"]))
        blocks += parts
        blocks.append(Spacer(1, 11))
    doc.build(blocks)
    return output.getvalue()
