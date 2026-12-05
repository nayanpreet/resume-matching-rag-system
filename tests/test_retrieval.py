from resume_evidence.documents import Chunk
from resume_evidence.retrieval import Retriever, select_context
from resume_evidence.requirements_engine import Atom


def test_retriever_matches_specific_relevant_passage():
    chunks = [Chunk("E1", "Trained classifiers using scikit-learn and Python", "Projects"),
              Chunk("E2", "Deployed backend infrastructure on AWS with Docker", "Experience"),
              Chunk("E3", "Monitored monthly retail expenses and vendor bills", "Operations")]
    retriever = Retriever(chunks)
    assert retriever.search("Docker AWS deployment", 1)[0][0].id == "E2"
    atoms = [Atom("R1.A1", "Docker AWS deployment", "R1", "required")]
    selected, pointers = select_context(atoms, retriever, max_chars=500)
    assert "E2" in pointers["R1.A1"]
    assert len(selected) > 0
