"""Label-free inventory of existing final inputs, with no new model calls."""
import hashlib
import json
from pathlib import Path
from occurrences import annotate

ROOT=Path(__file__).resolve().parents[2]

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def digest(v):return hashlib.sha256(json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def main():
    out=ROOT/'reports/WHO_QUOTE_OCCURRENCES_PREVIEW_20261117.json'
    source=ROOT/'runs/who_coverage_full184_20261117_01';cohort=load(source/'COHORT.json')
    assert len(cohort)==184
    rows=[];changed=[]
    for item in cohort:
        case=item['case']
        for arm in ('coverage','route_off'):
            path=source/'cases'/case/arm/'after/REQUEST.json'
            if not path.exists():continue
            request=load(path);packet=json.loads(request['messages'][1]['content']);new=annotate(packet)
            assert all(new[k]==v for k,v in packet.items())
            row={'case':case,'arm':arm,'request_sha256':digest(request),'changed':new!=packet}
            if row['changed']:
                metadata=new['quote_occurrence_index']
                row.update(entries=metadata['entries'],additional_utf8_bytes=len(json.dumps(metadata,ensure_ascii=False).encode()))
                changed.append(row)
            rows.append(row)
    report={'status':'Offline hypothesis preview only; no measured accuracy gain and no deployment',
        'hypothesis':'Explicit quote multiplicity may prevent repeated upstream operations being misattributed as newly authored downstream decisions. It never proves causality by text equality.',
        'inputs':'Already supplied final source_windows and verified Reader quote strings only. No full-log scan, no gold labels or score-based selection.',
        'n':184,'existing_final_requests':len(rows),'changed_by_arm':{a:sum(r['changed'] and r['arm']==a for r in rows) for a in ('coverage','route_off')},
        'all_request_pins':rows,'new_calls':0,'new_tokens':0,'changed':changed,
        'next':'Freeze label-free trigger and same-parent control on all184 before any paid calls. Apply only to final judge with all original fields unchanged; cache only exact unchanged paths. Distinguish coverage-parent ablation from comparison to the retained72 original route. Do not infer gain from the known103 diagnostic.'}
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('all_request_pins','changed')},ensure_ascii=False))
    print(json.dumps({'changed_cases':[(r['case'],r['arm']) for r in changed]},ensure_ascii=False))


if __name__=='__main__':main()
