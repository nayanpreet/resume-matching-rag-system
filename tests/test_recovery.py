from resume_evidence.engine import _validated_atom, _run_assessment
from resume_evidence.requirements_engine import Atom, extract_requirements
from resume_evidence.documents import Chunk

def test_placeholder_removed():
    a=Atom('R1.A1','Python','R1','required')
    c=Chunk('E1','Python','PROJECTS')
    r=_validated_atom({'status':'supported','evidence_ids':['E1'],'missing_conditions':['short missing condition']},a,{'E1':c})
    assert r['missing_conditions']==[] and r['status']=='supported'

def test_missing_response_distinguished():
    a=Atom('R1.A1','Python','R1','required')
    r=_validated_atom(None,a,{})
    assert not r['assessment_available'] and not r['citation_valid']

def test_duplicate_response_rejected():
    a=Atom('R1.A1','Python','R1','required')
    class Client:
        def json_chat(self,*args,**kwargs):
            return {'assessments':[{'atom_id':a.id,'status':'supported'}]*2}
    assert not _run_assessment([a],[],{},Client())[a.id]['assessment_available']

def test_parallel_alternatives():
    from resume_evidence.requirements_engine import _simple_logic
    r=_simple_logic('Practical experience with computer vision, natural language processing, or time-series forecasting.')
    assert r['op']=='OR' and len(r['children'])==3
