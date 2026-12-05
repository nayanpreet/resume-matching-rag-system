from resume_evidence.requirements_engine import extract_requirements, flatten_atoms
from resume_evidence.ollama import ModelError

class Model:
    def __init__(self, obj): self.obj=obj; self.calls=0
    def json_chat(self,*args,**kwargs):
        self.calls+=1
        if isinstance(self.obj,Exception): raise self.obj
        return self.obj

JD='''# Required Qualifications
1. Strong programming proficiency in both Python and SQL.
2. Experience deploying applications using Docker and either AWS or Azure.
3. Experience with data preprocessing, feature engineering, and model evaluation.
# Preferred Qualifications
4. Experience with MLflow, Weights & Biases, or equivalent experiment-tracking tools.'''

def test_explicit_coverage_and_nested_logic():
    model=Model({'items':[{'id':3,'groups':[['Experience with data preprocessing'],['Experience with feature engineering'],['Experience with model evaluation']]}, {'id':4,'groups':[['Experience with MLflow','Experience with Weights & Biases','Experience with equivalent experiment-tracking tools']]}]})
    req=extract_requirements(JD,model)
    assert len(req)==4 and len(flatten_atoms(req))==11
    assert req[1]['logic']['children'][1]['op']=='OR'
    assert req[3]['priority']=='preferred'
    assert model.calls==0

def test_bad_single_row_does_not_flatten_others():
    req=extract_requirements(JD,Model({'items':[{'id':3,'groups':None},{'id':4,'groups':[['Experience with MLflow','Experience with Weights & Biases','Experience with equivalent experiment-tracking tools']]}]}))
    assert req[0]['logic']['op']=='AND' and req[1]['logic']['op']=='AND'
    assert not req[2]['review_flags'] and req[2]['logic']['op']=='AND'
    assert req[3]['logic']['op']=='OR'

def test_malformed_json_preserves_all_lines():
    req=extract_requirements(JD,Model(ModelError('invalid JSON')))
    assert len(req)==4 and req[2]['logic']['op']=='AND' and req[3]['logic']['op']=='OR'
    assert req[1]['logic']['children'][1]['op']=='OR'

def test_lost_named_condition_rejected():
    jd = "# Required Qualifications\n1. Build pipelines using Python and manage databases using SQL."
    req=extract_requirements(jd,Model({'items':[{'id':1,'groups':[['Build pipelines using Python']]}]}))
    assert req[0]['logic']['text']==req[0]['source'] and req[0]['review_flags']

def test_unresolved_model_error_is_flagged():
    jd = "# Required Qualifications\n1. Build pipelines using Python and manage databases using SQL."
    req=extract_requirements(jd,Model(ModelError('invalid JSON')))
    assert req[0]['logic']['op']=='ATOM' and req[0]['review_flags']
