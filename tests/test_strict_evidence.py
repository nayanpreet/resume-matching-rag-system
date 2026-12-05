import pytest
from resume_evidence.engine import _validated_atom, _requirements_summary
from resume_evidence.documents import Chunk
from resume_evidence.requirements_engine import Atom


def assess(claim, passage, section='Experience', ids=None, **raw):
    atom = Atom('R1.A1', claim, 'R1', 'required')
    result = _validated_atom({'status':'supported','evidence_ids':ids if ids is not None else ['E1'], **raw}, atom, {'E1':Chunk('E1',passage,section)})
    return result

@pytest.mark.parametrize('claim,passage', [
    ('Experience developing REST APIs using FastAPI','Deployed ML models using REST APIs.'),
    ('Experience developing ML models using PyTorch','Built image classification models using MobileNetV2.'),
    ('Experience deploying applications using AWS','Deployed applications to Azure.'),
    ('Experience fine-tuning large language models using LoRA','Fine-tuned a Transformer-based NLP classifier.'),
    ('Experience implementing production ML model monitoring and detecting model drift','Improved business KPI monitoring and built production-ready ML workflows.'),
    ('Experience with Kubernetes and infrastructure-as-code tools such as Terraform','Used AWS and GCP for cloud migration.'),
    ('At least two years of professional experience in data engineering','Built data pipelines for enterprise analytics.'),
    ('At least 5 years of Python experience','2 years of Python experience.'),
    ('Experience preparing financial valuations','Prepared financial forecasts for quarterly budgeting.'),
])
def test_false_positive_downgraded(claim, passage):
    result = assess(claim,passage)
    assert result['status'] != 'supported'
    assert result['initial_status']=='supported'
    assert result['manual_review']

def test_valid_id_extracts_original_passage():
    passage='Developed REST APIs using FastAPI.'
    result=assess('Experience developing REST APIs using FastAPI',passage)
    assert result['status']=='supported'
    assert result['evidence'][0]['quote']==passage
    assert result['citation_valid']

def test_bad_id_rejected():
    result=assess('Experience using SQL','Used SQL',ids=['E99'])
    assert result['status']=='not_established' and not result['citation_valid']

def test_missing_conditions_block_full_support():
    result=assess('Experience using SQL','Used SQL',missing_conditions=['Duration unresolved'])
    assert result['status']=='partial'

def test_skills_only_not_practical_experience():
    result=assess('Experience developing ML models using Python','Python, ML, models','Technical Skills')
    assert result['status']!='supported'

def test_unresolved_logic_cannot_claim_full_coverage():
    req={'id':'R1','source':'Experience with Python and SQL','priority':'required','logic':{'op':'ATOM','text':'Experience with Python and SQL','id':'R1.A1'},'review_flags':['Compound wording retained intact; verify condition coverage manually.']}
    result=assess(req['source'],'Used Python and SQL.')
    assert _requirements_summary([req],{'R1.A1':result})[0]['status']=='partial'
