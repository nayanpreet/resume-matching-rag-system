from io import BytesIO
import pytest
from resume_evidence.documents import quote_exists, extract_text, chunk_resume, DocumentError


def test_quote_whitespace_and_nonmatching():
    assert quote_exists("Python   and\nSQL", "Built Python and SQL dashboards")
    assert not quote_exists("AWS", "Azure deployment")
    assert not quote_exists("", "anything")


def test_txt_and_short_or_blank_errors():
    text = "EXPERIENCE\n• Built Python pipelines with SQL and charts to track sales by customer cohort."
    assert "Python" in extract_text(text.encode(), "resume.txt")
    assert chunk_resume(text)
    with pytest.raises(DocumentError):
        extract_text(b"", "resume.txt")
    with pytest.raises(DocumentError):
        extract_text(b"hello", "resume.txt")


def test_docx_table_and_paragraph():
    from docx import Document
    doc = Document()
    doc.add_paragraph("Experienced data analyst developed pipelines using Python for monthly reporting.")
    t = doc.add_table(rows=1, cols=2)
    t.cell(0, 0).text = "Education"
    t.cell(0, 1).text = "Information Systems degree"
    buf = BytesIO()
    doc.save(buf)
    txt = extract_text(buf.getvalue(), "resume.docx")
    assert "Information Systems" in txt and "Python" in txt


def test_pdf_text():
    from reportlab.pdfgen import canvas
    b = BytesIO()
    c = canvas.Canvas(b)
    c.drawString(50, 700, "Experienced analyst using Python and SQL for weekly dashboards and reporting.")
    c.save()
    txt = extract_text(b.getvalue(), "resume.pdf")
    assert "Python" in txt


def test_uppercase_technical_term_is_preserved():
    chunks = chunk_resume("SKILLS\nSQL\nPython development with production reporting experience and data analysis")
    assert any("SQL" in ch.text for ch in chunks)
