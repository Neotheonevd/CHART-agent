"""Freeze all184 before-candidate responses, new Reader requests and final templates."""
from basis_adapter import *
import argparse
import socket
import tempfile

class NeedGraphResponse(Exception):pass

def main(out):
    assert out.resolve().is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    rt=build();bank,slots,source_pins=parent_bank(rt)
    rows=load(PARENT/'COHORT.json');old=load(PARENT/'PREDICTIONS.json')
    assert len(rows)==184
    requests={};templates={};changed={};checked=[];controls=0;unchanged=0
    def body_hash(request):return digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])
    class Recorded:
        def __init__(self,case,arm):self.case,self.arm=case,arm
        def generate(self,folder,request,output=2048):
            assert output==2048
            parent,graph=ARMS[self.arm];stage=folder.name;slot=self.case+'/'+parent+'/'+stage
            packet=json.loads(request['messages'][1]['content']);active=graph and eligible(packet.get('candidate_steps',{}))
            key=body_hash(request);name=self.case+'/'+self.arm
            if active and stage=='judge':
                assert request['messages'][0]['content']==flow.ASSAY+READER_ADDENDUM
                baseline=copy.deepcopy(request);baseline['messages'][0]['content']=flow.ASSAY
                assert body_hash(baseline)==slots[slot]
                requests[key]=request;changed[name]={'reader_hash':key,'parent':parent}
                checked.append(slot);return {}
            if active and stage=='after':
                assert name in changed and packet['reader_receipt'] is None
                assert request['messages'][0]['content']==flow.FACT_REVIEW+FINAL_ADDENDUM
                before=PARENT/'cases'/self.case/parent/'after/REQUEST.json'
                if before.exists():
                    baseline=load(before);body=json.loads(baseline['messages'][1]['content']);body['reader_receipt']=None
                    assert body==packet
                templates[key]=request;changed[name]['final_null_receipt_template_hash']=key
                raise NeedGraphResponse()
            assert key==slots[slot];checked.append(slot)
            raw,_,_=bank[key]
            if raw is None:raise KnownInvalid()
            return copy.deepcopy(raw)
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as name,patch.object(socket.socket,'connect',side_effect=AssertionError('Offline graph preflight')):
        temp=Path(name).resolve();assert temp.is_relative_to(ROOT/'runs')
        for row in rows:
            src=PARENT/'cases'/row['case']
            for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:assert sha(src/name)==row[key]
            if row['invalid_frozen_seed']:continue
            public=load(src/'PUBLIC.json');seed=load(src/'SEED.json')
            for arm,(parent,graph) in ARMS.items():
                try:result=solve_variant(temp/row['case']/arm,row,public,seed,Recorded(row['case'],arm),arm)
                except NeedGraphResponse:assert graph
                except KnownInvalid:assert old[row['case']][parent]['status']=='completed_invalid'
                else:
                    assert canonical(result)==canonical(comparable_result(old[row['case']][parent])),(row['case'],arm)
                    unchanged+=graph
                if not graph:controls+=1
    assert controls==366 and all('final_null_receipt_template_hash' in v for v in changed.values())
    for key,value in requests.items():save(out/'reader_requests'/f'{key}.json',value)
    for key,value in templates.items():save(out/'final_templates'/f'{key}.json',value)
    save(out/'COHORT.json',rows);save(out/'ELIGIBLE.json',changed);save(out/'PARENT_SOURCE_PINS.json',source_pins)
    pins=dict(load(PARENT/'PROTOCOL.json')['code'])
    extra=[OWN.parent/'who_quote_execution_20261117/occurrence_adapter.py',OWN.parent/'who_quote_occurrences_20261117/occurrences.py',*OWN.glob('*.py')]
    pins.update({str(p.relative_to(ROOT)):sha(p) for p in extra})
    for path,pin in pins.items():assert sha(ROOT/path)==pin
    protocol=dict(status='Prepared offline, no new API calls. Full live runner, dynamic-final boundary and independent replay audit still required.',n=184,
        arms=ARMS,eligibility='Only original-proposed alternative later than incumbent; determined before changed Reader call, without labels, outcomes or old Reader output.',
        intervention='Same original source algorithm and two read windows. Reader produces typed basis graph; bound graph derives handoff and is consumed by the original host and final Judger. Earlier alternatives unchanged.',
        semantic_limit='Host checks provenance/time/type consistency, not semantic truth. Reader and Judger still make semantic judgments. Repeated text alone implies no causal link.',
        control='Retain both predeclared parents separately. Same before request, seed, source windows, original host/output rules and perarm3 slots/200000 tokens/output2048. Additional prompt/graph tokens disclosed.',
        cache='Exact complete shared responses only, all logical costs counted. No independent-sampling claim.',
        model='deepseek-flash',thinking='disabled',temperature=0,changed_case_arm_slots=len(changed),unique_new_reader_requests=len(requests),
        unique_final_templates=len(templates),max_new_calls=2*len(changed),max_new_tokens=200000*len(changed),actual_cost_cny=None,
        code=pins,parent_prediction_sha256=sha(PARENT/'PREDICTIONS.json'),parent_audit_sha256=sha(PARENT/'OFFLINE_AUDIT.json'),
        frozen_files={name:sha(out/name) for name in ('COHORT.json','ELIGIBLE.json','PARENT_SOURCE_PINS.json')},
        request_pins={str(p.relative_to(out)):sha(p) for sub in ('reader_requests','final_templates') for p in (out/sub).glob('*.json')},
        decision='All184 already exposed development tasks. Report both full paired comparisons and component activity. No forced positive ablation, no winner override, no new-RSI/SOTA/hidden-test claim.',
        stop='No unknown request retries. First unknown, budget breach, unscheduled request or local failure stops new dispatch; preserve all184 denominator.')
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',{'sha256':sha(out/'PROTOCOL.json')})
    report=dict(passed=True,n=184,original_parent_paths_replayed=controls,unchanged_graph_paths_replayed=unchanged,
        checked_original_request_slots=len(checked),changed_case_arm_slots=len(changed),unique_new_reader_requests=len(requests),unique_final_templates=len(templates),new_calls=0,
        prepared=str(out),protocol_sha256=sha(out/'PROTOCOL.json'))
    save(out/'PREFLIGHT.json',report);save(ROOT/'reports/WHO_BASIS_GRAPH184_PREPARED_20261117.json',report)
    print(json.dumps(report))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);args=ap.parse_args();main(args.out.resolve())
