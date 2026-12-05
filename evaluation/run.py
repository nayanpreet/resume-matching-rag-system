"""Run the unchanged engine against synthetic profiles. Run from project root."""
import argparse, json, sys, time
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
LABELS=('supported','partial','not_established')
def summarize(rows):
    n=len(rows); correct=sum(r['expected']==r['actual'] for r in rows)
    positive=sum(r['actual']=='supported' for r in rows)
    tp=sum(r['actual']==r['expected']=='supported' for r in rows)
    gold=sum(r['expected']=='supported' for r in rows)
    return {'cases':n,'correct':correct,'accuracy':correct/n if n else None,'supported_precision':tp/positive if positive else None,'supported_recall':tp/gold if gold else None,'unavailable':sum(r['actual']=='unavailable' for r in rows),'confusion':{a:dict(Counter(r['actual'] for r in rows if r['expected']==a)) for a in LABELS}}
def norm(s): return ' '.join(s.casefold().strip().rstrip('.').split())
def main():
    p=argparse.ArgumentParser(); p.add_argument('--cloud',action='store_true'); p.add_argument('--limit',type=int,default=24); p.add_argument('--model',default='qwen2.5:3b'); p.add_argument('--output',type=Path,default=ROOT/'evaluation'/'baseline.json'); args=p.parse_args()
    if not 1<=args.limit<=24: p.error('--limit must be 1–24')
    from resume_evidence.engine import analyze_files
    from resume_evidence.config import Settings
    from resume_evidence.ollama import OllamaClient
    from resume_evidence.groq_client import GroqClient
    if args.cloud: args.model='openai/gpt-oss-120b'
    settings=Settings(model=args.model,mode='fast',retrieval='lexical'); client=GroqClient(args.model) if args.cloud else OllamaClient(model=args.model,base_url=settings.ollama_url)
    if args.model not in client.check(): raise SystemExit('Selected model not installed: '+args.model)
    cases=json.loads(Path(__file__).with_name('cases.json').read_text())[:args.limit]; rows=[]; runs=[]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for i,c in enumerate(cases,1):
        print(f'[{i}/{len(cases)}] {c["id"]} {c["domain"]}',flush=True)
        jd='Required Qualifications\n'+'\n'.join(f'{j}. {q["text"]}' for j,q in enumerate(c['requirements'],1)); start=time.perf_counter(); error=None; actual={}; report=None
        try:
            report=analyze_files([(c['id']+'.txt',c['resume'].encode())],jd,client,settings)
            for r in report['resumes'][0]['requirements']:
                key=norm(r['source']); actual[key]=r if key not in actual else None
        except Exception as exc: error=f'{type(exc).__name__}: {exc}'
        for q in c['requirements']:
            r=actual.get(norm(q['text']))
            status=r['status'] if r and r.get('assessment_complete',True) else 'unavailable'
            rows.append(dict(profile=c['id'],domain=c['domain'],qualification=q['text'],expected=q['expected'],actual=status,evidence=[e for a in (r or {}).get('atoms',[]) for e in a.get('evidence',[])],review_flags=(r or {}).get('review_flags',[])))
        runs.append(dict(profile=c['id'],seconds=round(time.perf_counter()-start,3),error=error,report=report))
        result=dict(model=args.model,mode='fast',planned_cases=len(cases)*5,summary=summarize(rows),by_domain={d:summarize([r for r in rows if r['domain']==d]) for d in sorted({r['domain'] for r in rows})},rows=rows,runs=runs)
        args.output.write_text(json.dumps(result,indent=2)+'\n'); print(result['summary'],flush=True)
    print('Saved:',args.output)
if __name__=='__main__': main()
