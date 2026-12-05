from resume_evidence.engine import _validated_atom, _requirements_summary
from resume_evidence.requirements_engine import Atom, _simple_logic
from resume_evidence.documents import Chunk
from resume_evidence.retrieval import Retriever


def assess(claim, passages):
    atom = Atom('R1.A1', claim, 'R1', 'required')
    chunks = {f'E{i}': Chunk(f'E{i}', text, section) for i,(text,section) in enumerate(passages,1)}
    return _validated_atom({'status':'supported','evidence_ids':list(chunks)},atom,chunks)


def test_named_or_list():
    for source in ['Experience with MLflow, Weights & Biases, or equivalent experiment-tracking tools.',
                   'Experience with Excel, Tableau, or Power BI.']:
        logic = _simple_logic(source)
        assert logic['op']=='OR' and len(logic['children'])==3


def test_completed_degree_not_contaminated():
    result = assess("Bachelor's degree in Computer Science, Information Systems, Data Science, or a related field",[
        ('Bachelor of Technology in Computer Science – 2018 – 2022','EDUCATION'),
        ('Master of Science in Information Systems – Expected May 2026','EDUCATION')])
    assert result['status']=='supported', result
    assert all('Expected' not in x['quote'] for x in result['evidence'])


def test_unfinished_degree_remains_unresolved():
    result=assess("Master's degree in Information Systems", [('Master of Science in Information Systems – Expected May 2026','EDUCATION')])
    assert result['status']!='supported'


def test_exact_rare_anchor_retrieved():
    chunks=[Chunk(f'E{i}', 'Developed machine learning models using OpenCV and evaluated performance.', 'Experience') for i in range(10)]
    chunks.append(Chunk('E11','Fine-tuned a Transformer-based NLP classifier using PyTorch and HuggingFace.', 'Projects'))
    assert Retriever(chunks).search('Hands-on experience developing machine learning models using PyTorch',3)[0][0].id=='E11'


def test_irrelevant_practical_passage_cannot_validate_skills_list():
    result=assess('Experience with Kubernetes', [('Kubernetes, Docker','TECHNICAL SKILLS'),('Collaborated with business stakeholders','PROFESSIONAL EXPERIENCE')])
    assert result['status']!='supported'


def test_missing_assessment_visible_at_requirement_level():
    atom=Atom('R1.A1','Python','R1','required')
    req={'id':'R1','source':'Python','priority':'required','logic':{'op':'ATOM','id':atom.id,'text':atom.text}}
    assert not _requirements_summary([req],{atom.id:_validated_atom(None,atom,{})})[0]['assessment_complete']
