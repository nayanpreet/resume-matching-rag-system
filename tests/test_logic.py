import pytest
from resume_evidence.requirements_engine import validate_node, aggregate, validate_requirements, flatten_atoms


def test_nested_and_or():
    node = validate_node({"op": "AND", "children": [
        {"op": "ATOM", "text": "Python"},
        {"op": "OR", "children": [{"op": "ATOM", "text": "AWS"}, {"op": "ATOM", "text": "Azure"}]},
    ]})
    node["children"][0]["id"] = "A"
    node["children"][1]["children"][0]["id"] = "B"
    node["children"][1]["children"][1]["id"] = "C"
    assert aggregate(node, {"A":"supported", "B":"not_established", "C":"supported"}) == "supported"
    assert aggregate(node, {"A":"supported", "B":"not_established", "C":"not_established"}) == "partial"
    assert aggregate(node, {"A":"not_established", "B":"not_established", "C":"not_established"}) == "not_established"
    assert aggregate(node, {"A":"not_established", "B":"not_established", "C":"supported"}) == "partial"


def test_bad_tree_rejected():
    with pytest.raises(ValueError):
        validate_node({"op":"OR", "children":[{"op":"ATOM","text":"SQL"}]})
    with pytest.raises(ValueError):
        validate_node({"op":"MAGIC", "children":[]})


def test_requirement_quotes_are_grounded_and_ids_unique():
    jd = "Requirements: Experience with Python and either AWS or Azure."
    obj = {"requirements": [{"source":"Experience with Python and either AWS or Azure.", "priority":"required",
        "logic":{"op":"AND", "children":[{"op":"ATOM", "text":"Experience with Python"},
        {"op":"OR", "children":[{"op":"ATOM", "text":"AWS experience"}, {"op":"ATOM", "text":"Azure experience"}]}]}}]}
    reqs = validate_requirements(obj, jd)
    assert [a.id for a in flatten_atoms(reqs)] == ["R1.A1", "R1.A2", "R1.A3"]
    assert reqs[0]["priority"] == "required"
    obj["requirements"][0]["source"] = "Extensive Kubernetes experience."
    with pytest.raises(ValueError, match="not found"):
        validate_requirements(obj, jd)


def test_requirements_check_invented_numbers():
    jd = "Must have 2 years of Python experience."
    reqs = validate_requirements({"requirements":[{"source":"2 years of Python experience", "logic":{"op":"ATOM", "text":"10 years of Python experience"}}]}, jd)
    assert reqs[0]["review_flags"]


def test_user_manual_override_must_be_from_jd():
    from resume_evidence.requirements_engine import requirement_from_user_lines
    jd = "Required: Experience with Python. Preferred: Knowledge of Excel."
    assert len(requirement_from_user_lines("Experience with Python.\nKnowledge of Excel.", jd)) == 2
    with pytest.raises(ValueError):
        requirement_from_user_lines("Made-up certification", jd)
