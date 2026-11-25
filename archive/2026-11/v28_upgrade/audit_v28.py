"""Read-only compatibility audit; NO model requests and NO gold-label access."""
import hashlib
import json
from pathlib import Path

from v28_rsi.core import EXPECTED_CORE_SHA256, V28Checkpoint, canonical, immutable_source, original


def run():
    root=Path(__file__).resolve().parent
    rows=json.loads((root/'data/original_requests.json').read_text(encoding='utf-8'))['requests']
    report=[]
    for row in rows:
        state=V28Checkpoint(row['case'],row['request'])
        rebuilt=state.comparison_request()
        before=json.loads(row['request']['messages'][1]['content'])
        after=json.loads(rebuilt['messages'][1]['content'])
        report.append({'case':row['case'],'off_request_exact':state.legacy_request()==row['request'],
                       'rebuilt_request_exact':canonical(rebuilt)==canonical(row['request']),
                       'system_exact':rebuilt['messages'][0]==row['request']['messages'][0],
                       'candidate_population_exact':after['candidates']==before['candidates'],
                       'original_facts_exact':immutable_source(after)==immutable_source(before),
                       'settings_exact':{k:v for k,v in rebuilt.items() if k!='messages'}=={k:v for k,v in row['request'].items() if k!='messages'}})
    fields=('off_request_exact','rebuilt_request_exact','system_exact','candidate_population_exact','original_facts_exact','settings_exact')
    result={'original_core_sha256':EXPECTED_CORE_SHA256,'case_count':len(rows),
            'passed_counts':{field:sum(r[field] for r in report) for field in fields},'model_calls':0,
            'attribution_gold_loaded':False,'scope':'Original v28 frozen inference/preparation checkpoints; not a fresh full-front-end rerun.',
            'rows':report}
    (root/'COMPATIBILITY_AUDIT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},ensure_ascii=False))
    if not all(all(r[f] for f in fields) for r in report):raise AssertionError('v28 compatibility audit failed')


if __name__=='__main__':run()
