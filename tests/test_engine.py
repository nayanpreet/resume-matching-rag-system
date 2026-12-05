from pathlib import Path
from resume_evidence.config import Settings
from resume_evidence.documents import Chunk
from resume_evidence.engine import analyze_files, _validated_atom
from resume_evidence.requirements_engine import Atom
from resume_evidence.reports import json_bytes, pdf_bytes


class FakeLocalModel:
    def __init__(self):
        self.calls = 0
        self.metrics = []

    def json_chat(self, system, user, max_tokens=1900):
        self.calls += 1
        self.metrics.append({"wall_seconds": 0.001, "output_tokens": 80})
        if "JOB DESCRIPTION:" in user:
            return {"requirements": [{"source": "Experience using Python and SQL to analyze datasets.",
                "priority": "required", "logic": {"op":"AND", "children":[
                    {"op":"ATOM", "text":"Experience using Python to analyze datasets"},
                    {"op":"ATOM", "text":"Experience using SQL to analyze datasets"}]}}]}
        import re
        m = re.search(r"\[(E\d+)\] SECTION:[^\n]*\n([^\[]*Python[^\[]*)", user)
        # Fall back to locating any context block with quoted skills.
        if not m:
            m = re.search(r"\[(E\d+)\] SECTION:[^\n]*\n([^\[]*SQL[^\[]*)", user)
        eid = m.group(1) if m else "E100"
        quote = "Built SQL reporting views and Python data-quality checks supporting weekly business performance reviews."
        return {"assessments": [{"atom_id": aid, "status": "supported",
                 "evidence": [{"evidence_id": eid, "quote": quote}],
                 "reason": "Demonstrated in work experience", "missing_conditions": [], "uncertain": False}
                for aid in ["R1.A1", "R1.A2"]]}


def test_rejects_model_fabrication():
    atom = Atom("R1.A1", "AWS production deployment", "R1", "required")
    raw = {"status": "supported", "evidence": [{"evidence_id":"E1", "quote":"Deployed to AWS"}], "reason":"yes"}
    result = _validated_atom(raw, atom, {"E1": Chunk("E1", "Deployed to Azure", "Experience")})
    assert result["status"] == "not_established"
    assert result["manual_review"]
    assert not result["citation_valid"]


def test_end_to_end_mock_two_calls_and_exports():
    root = Path(__file__).resolve().parents[1]
    data = (root / "examples/sample_resume.txt").read_bytes()
    jd = "Candidate requirement: Experience using Python and SQL to analyze datasets."
    fake = FakeLocalModel()
    result = analyze_files([("resume.txt", data)], jd, fake, Settings())
    assert result["diagnostics"]["total_llm_calls"] == 2
    assert result["resumes"][0]["requirement_count"] == 1
    assert result["resumes"][0]["atomic_count"] == 2
    assert b"requirements" in json_bytes(result)
    assert pdf_bytes(result["resumes"][0]).startswith(b"%PDF")


def test_not_established_does_not_require_quote():
    atom = Atom("R1.A1", "Azure production deployment", "R1", "required")
    result = _validated_atom({"status":"not_established", "reason":"not documented"}, atom, {})
    assert result["status"] == "not_established"
    assert not result["manual_review"]


def test_multiple_resume_versions_share_one_jd_extraction():
    root = Path(__file__).resolve().parents[1]
    data = (root / "examples/sample_resume.txt").read_bytes()
    jd = "Candidate requirement: Experience using Python and SQL to analyze datasets."
    fake = FakeLocalModel()
    report = analyze_files([("v1.txt", data), ("v2.txt", data)], jd, fake, Settings())
    assert fake.calls == 3  # one extraction, then a batch assessment for each resume
    assert len(report["resumes"]) == 2
    assert all(r["counts"]["supported"] == 1 for r in report["resumes"])
