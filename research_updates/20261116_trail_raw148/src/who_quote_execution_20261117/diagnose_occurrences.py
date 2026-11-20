"""Post-score diagnosis: separate annotation delivery, model changes and decisions."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'runs/who_quote_index184_20261117_01'
PREP=ROOT/'runs/who_quote_occurrence_preflight184_20261117_01'

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    audit=load(OUT/'OFFLINE_AUDIT.json');scores=load(OUT/'SCORES.json');pred=load(OUT/'PREDICTIONS.json')
    assert audit['passed'] and scores['audit_sha256']==sha(OUT/'OFFLINE_AUDIT.json')
    assert audit['predictions_sha256']==sha(OUT/'PREDICTIONS.json')
    def identity(value):
        d=value['decision'];return None if d is None else (d['agent'],d['step'])
    changed_decisions=[];rows=[];fields=Counter();status_changes=[]
    for case,arms in pred.items():
        for stem in ('route','coverage'):
            if identity(arms[stem+'_parent'])!=identity(arms[stem+'_indexed']):changed_decisions.append((case,stem))
    for case in load(PREP/'COHORT.json'):
        for stem,parent in [('route','route_off'),('coverage','coverage')]:
            if not case['parents'][parent]['changed']:continue
            folder=OUT/'cases'/case['case'];base=folder/(stem+'_parent')/'after';child=folder/(stem+'_indexed')/'after'
            oldreq=load(base/'REQUEST.json');newreq=load(child/'REQUEST.json')
            assert 'quote_occurrence_index' not in json.dumps(oldreq) and 'quote_occurrence_index' in json.dumps(newreq)
            old=load(base/'RESULT.json');new=load(child/'RESULT.json')
            changed=sorted(k for k in set(old)|set(new) if old.get(k)!=new.get(k));fields.update(changed)
            statuses={k:{'before':old.get(k),'after':new.get(k)} for k in ('incumbent_status','alternative_status') if old.get(k)!=new.get(k)}
            if statuses:status_changes.append({'case':case['case'],'parent':stem,'changes':statuses})
            rows.append({'case':case['case'],'parent':stem,'annotation_delivered':True,'changed_response_fields':changed,
                         'changed_final_identity':identity(pred[case['case']][stem+'_parent'])!=identity(pred[case['case']][stem+'_indexed']),
                         'request_sha256':sha(child/'REQUEST.json'),'result_sha256':sha(child/'RESULT.json')})
    assert len(rows)==30
    report=dict(passed=True,scope='Post-score mechanism diagnosis; no new model calls or label-guided reranking',
        cases_per_comparison=184,changed_final_requests=30,unique_new_requests=16,
        annotation_delivered_slots=sum(x['annotation_delivered'] for x in rows),response_changed_slots=sum(bool(x['changed_response_fields']) for x in rows),
        changed_final_identities=changed_decisions,response_fields_changed=dict(fields),status_changes=status_changes,records=rows,
        disposition='Do not promote this annotation as an effective optimization: both predeclared comparisons are72/184 with no final prediction changes.',
        next_hypothesis='Inspect whether the Reader handoff classification and final responsibility rules distinguish executing inherited logic from independently choosing a new basis. Require observed decision/use evidence; repeated text alone cannot settle responsibility.',
        bounds='The 30 rows are variant slots, not30 independent tasks. Shared-response controls and public development exposure remain. No stable-gain, unseen/SOTA or new-RSI claim.',
        audit_sha256=sha(OUT/'OFFLINE_AUDIT.json'),predictions_sha256=sha(OUT/'PREDICTIONS.json'))
    target=ROOT/'reports/WHO_QUOTE_INDEX184_DIAGNOSIS_20261117.json'
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('records','status_changes')},ensure_ascii=False))

if __name__=='__main__':main()
