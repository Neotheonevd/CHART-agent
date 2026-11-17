"""Freeze all184 cases and exact changed requests before a future experiment."""
import json
import hashlib
from pathlib import Path
from occurrences import annotate

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PARENT=ROOT/'runs/who_coverage_full184_20261117_01'
OUT=ROOT/'runs/who_quote_occurrence_preflight184_20261117_01'

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def save(p,v):p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    assert not OUT.exists();OUT.mkdir()
    for name,pin in load(PARENT/'FROZEN.json').items():assert sha(PARENT/name)==pin,name
    cohort=load(PARENT/'COHORT.json');assert len(cohort)==184
    rows=[];unique={};pins={};by_parent={'coverage':0,'route_off':0}
    for item in cohort:
        case=item['case'];row={'case':case,'parents':{}}
        for arm in by_parent:
            folder=PARENT/'cases'/case/arm;path=folder/'after/REQUEST.json'
            for stage in ('before','judge','after'):
                for name in ('REQUEST.json','RESULT.json','CACHE.json','api.json'):
                    f=folder/stage/name
                    if f.exists():pins[str(f.relative_to(ROOT))]=sha(f)
            if not path.exists():
                row['parents'][arm]={'changed':False,'reason':'No terminal judge request; retain original parent outcome.'};continue
            request=load(path);body=json.loads(request['messages'][1]['content']);candidate=annotate(body)
            entry={'changed':candidate!=body,'parent_request_sha256':sha(path),'source':str(path.relative_to(ROOT))}
            if entry['changed']:
                by_parent[arm]+=1
                changed=json.loads(json.dumps(request));changed['messages'][1]['content']=json.dumps(candidate,ensure_ascii=False)
                key=digest(changed);unique.setdefault(key,changed);entry['candidate_request_hash']=key
                assert all(candidate[k]==v for k,v in body.items())
            row['parents'][arm]=entry
        rows.append(row)
    assert len(unique)<=30
    for key,request in unique.items():save(OUT/'requests'/f'{key}.json',request)
    save(OUT/'COHORT.json',rows);save(OUT/'PARENT_FILE_PINS.json',pins)
    protocol={'status':'Prepared only; no new model calls; execution adapter and exact source replay still required before dispatch.',
        'n':184,'parents':['coverage','route_off'],'paired_variants':'For each parent compare same original route/Reader/seed against that exact parent plus quote-occurrence metadata in the final judge only.',
        'selection':'All184 preserved. Trigger only exact Reader quote occurring at both candidate steps in already supplied final source_windows. No labels, scores or case IDs enter trigger.',
        'changed_by_parent':by_parent,'unique_changed_requests':len(unique),'max_new_model_calls':len(unique),
        'model':'deepseek-flash','thinking':'disabled','temperature':0,'max_output_tokens':2048,
        'budget':'Original3 slots/200000 logical tokens perarm retained; charge inherited before/Reader plus actual final. Extra input from metadata is disclosed. No extra trace reads.',
        'cache':'Exact unchanged requests and algorithm paths only. Identical changed requests across parent routes may share a new result, charged logically to both. No independent-sampling claim.',
        'stop':'No automatic request retry. Any unknown, authentication/rate-limit or cap issue stops new dispatch; retain status and all denominators.',
        'parent_predictions_sha256':sha(PARENT/'PREDICTIONS.json'),'parent_frozen_sha256':sha(PARENT/'FROZEN.json'),
        'cohort_sha256':sha(OUT/'COHORT.json'),'parent_pins_sha256':sha(OUT/'PARENT_FILE_PINS.json'),
        'code':{str(p.relative_to(ROOT)):sha(p) for p in HERE.glob('*.py')},
        'request_pins':{p.name:sha(p) for p in (OUT/'requests').glob('*.json')},
        'interpretation':'The original and coverage parents both scored72/184 but have different one-win/one-loss cases. Keep them distinct. No selection of the better parent after seeing results; report both paired effects and all184.',
        'new_calls':0,'accuracy_gain':None,'development_exposure':'All184 already used for development; not an unseen benchmark claim.'}
    save(OUT/'PROTOCOL.json',protocol);save(OUT/'PROTOCOL_FROZEN.json',{'sha256':sha(OUT/'PROTOCOL.json')})
    save(ROOT/'reports/WHO_QUOTE_OCCURRENCES_PREPARED_20261117.json',{'protocol':protocol,'directory':str(OUT),'protocol_sha256':sha(OUT/'PROTOCOL.json')})
    print(json.dumps({'prepared':str(OUT),'n':184,'changed_by_parent':by_parent,'unique_new_requests':len(unique),'new_calls':0}))


if __name__=='__main__':main()
