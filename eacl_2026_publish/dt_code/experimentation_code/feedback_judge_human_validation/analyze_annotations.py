#!/usr/bin/env python3
"""Compute two-human IRR and human agreement with both LLM judges."""
from __future__ import annotations
import argparse, csv, json
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
PRIVATE=HERE/'study_private_key.json'
DIMS=('rationale_faithfulness','non_revelation','pedagogical_appropriateness','diagnostic_correctness')

def load(path:Path)->dict:
    d=json.loads(path.read_text(encoding='utf-8'))
    if d.get('study_version')!='feedback-judge-human-validation-v1': raise ValueError(f'{path}: wrong study version')
    return d

def kappa(a,b,weighted=False):
    n=len(a); ca,cb=Counter(a),Counter(b)
    if weighted:
        loss=lambda x,y:((x-y)/2)**2
        observed=sum(loss(x,y) for x,y in zip(a,b))/n
        expected=sum((ca[x]/n)*(cb[y]/n)*loss(x,y) for x in range(3) for y in range(3))
        return None if expected==0 else 1-observed/expected
    observed=sum(x==y for x,y in zip(a,b))/n
    expected=sum((ca[x]/n)*(cb[x]/n) for x in range(3))
    return None if expected==1 else (observed-expected)/(1-expected)

def measures(a,b):
    return {'n':len(a),'exact_agreement':sum(x==y for x,y in zip(a,b))/len(a),'cohens_kappa':kappa(a,b),'quadratic_weighted_kappa':kappa(a,b,True),'mean_absolute_difference':sum(abs(x-y) for x,y in zip(a,b))/len(a)}

def main():
    ap=argparse.ArgumentParser();ap.add_argument('annotator_a',type=Path);ap.add_argument('annotator_b',type=Path);ap.add_argument('--phase',choices=('calibration','main'),default='main');args=ap.parse_args()
    left,right=load(args.annotator_a),load(args.annotator_b); key=load(PRIVATE)['items']
    la={i:r for i,r in left['annotations'].items() if r['phase']==args.phase}; rb={i:r for i,r in right['annotations'].items() if r['phase']==args.phase}
    expected=75 if args.phase=='main' else 24
    common=sorted(set(la)&set(rb)); revealed=(set(left.get('reveals',[]))|set(right.get('reveals',[]))) if args.phase=='calibration' else set(); common=[i for i in common if i not in revealed]
    if len(set(la)&set(rb))!=expected: raise ValueError(f'Both annotators must complete {expected} items; shared={len(set(la)&set(rb))}')
    report={'phase':args.phase,'annotators':[left['annotator'],right['annotator']],'n':len(common),'revealed_excluded':len(revealed),'human_human':{},'human_judge':{},'human_judge_by_pipeline':{}}
    for dim in DIMS:
        a=[la[i]['scores'][dim] for i in common];b=[rb[i]['scores'][dim] for i in common];report['human_human'][dim]=measures(a,b)
    for person,rows in ((left['annotator'],la),(right['annotator'],rb)):
        report['human_judge'][person]={}
        for dim in DIMS:
            human=[rows[i]['scores'][dim] for i in common];judge=[key[i]['judge_scores'][dim] for i in common];report['human_judge'][person][dim]=measures(human,judge)
        bypipe={}
        for pipeline in ('b0','b1','verifier'):
            ids=[i for i in common if key[i]['pipeline']==pipeline]
            bypipe[pipeline]={dim:measures([rows[i]['scores'][dim] for i in ids],[key[i]['judge_scores'][dim] for i in ids]) for dim in DIMS}
        report['human_judge_by_pipeline'][person]=bypipe
    out=HERE/f'{args.phase}_agreement_report.json';out.write_text(json.dumps(report,indent=2)+'\n')
    disagreements=HERE/f'{args.phase}_human_disagreements.csv'
    public=json.loads((HERE/'public'/'study.json').read_text()); lookup={r['item_id']:r for r in public[args.phase]}
    with disagreements.open('w',newline='',encoding='utf-8') as f:
        fields=['item_id','gold_label','rationale','feedback','dimension','annotator_a_score','annotator_b_score','judge_score','adjudicated_score'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
        for i in common:
            for dim in DIMS:
                if la[i]['scores'][dim]!=rb[i]['scores'][dim]:w.writerow({'item_id':i,'gold_label':key[i]['gold_label'],'rationale':lookup[i]['rationale'],'feedback':lookup[i]['feedback'],'dimension':dim,'annotator_a_score':la[i]['scores'][dim],'annotator_b_score':rb[i]['scores'][dim],'judge_score':key[i]['judge_scores'][dim],'adjudicated_score':''})
    print(json.dumps(report,indent=2));print(f'Report: {out}\nDisagreements: {disagreements}')
if __name__=='__main__':main()
