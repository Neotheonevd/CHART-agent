"""Freeze and run both all184 parent-relative earlier-origin comparisons."""
from origin_adapter import *
import argparse
import os
import socket
import tempfile
import time
import traceback

class NeedOriginResponse(Exception):pass

def request_hash(rt,request):return digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])

def prepare(out):
    assert out.is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False,parents=True)
    rt=build();bank,parents,pins=parent_bank(rt);rows=load(PARENT/'COHORT.json');old=load(PARENT/'PREDICTIONS.json')
    assert len(rows)==184
    slots={};new={};changed=[];checks=[];controls=unchanged=0
    for row in rows:
        for arm,(parent,_) in ARMS.items():
            for stage in ('before','judge','after'):
                key=parents.get(row['case']+'/'+parent+'/'+stage)
                if key:slots[row['case']+'/'+arm+'/'+stage]=key
    class Recorded:
        def __init__(self,case,arm):self.case,self.arm=case,arm
        def generate(self,folder,request,output=2048):
            assert output==2048;parent,origin=ARMS[self.arm];slot=self.case+'/'+self.arm+'/'+folder.name;key=request_hash(rt,request)
            packet=json.loads(request['messages'][1]['content'])
            if origin and folder.name=='after' and eligible(packet):
                assert request['messages'][0]['content']==flow.FACT_REVIEW+ORIGIN_ADDENDUM
                original=copy.deepcopy(request);original['messages'][0]['content']=flow.FACT_REVIEW
                assert request_hash(rt,original)==parents[self.case+'/'+parent+'/after']
                new[key]=request;slots[slot]=key;changed.append(self.case+'/'+self.arm);raise NeedOriginResponse()
            assert key==slots[slot];checks.append(slot);raw,_,_=bank[key]
            if raw is None:raise KnownInvalid()
            return copy.deepcopy(raw)
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as name,patch.object(socket.socket,'connect',side_effect=AssertionError('Offline preflight')):
        temp=Path(name).resolve();assert temp.is_relative_to(ROOT/'runs')
        for row in rows:
            src=PARENT/'cases'/row['case'];dst=out/'cases'/row['case'];dst.mkdir(parents=True)
            for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:
                assert sha(src/name)==row[key];(dst/name).write_bytes((src/name).read_bytes())
            if row['invalid_frozen_seed']:continue
            for arm,(parent,origin) in ARMS.items():
                try:result=solve_variant(temp/row['case']/arm,row,load(src/'PUBLIC.json'),load(src/'SEED.json'),Recorded(row['case'],arm),arm)
                except NeedOriginResponse:assert origin
                except KnownInvalid:assert old[row['case']][parent]['status']=='completed_invalid'
                else:
                    assert canonical(result)==canonical(comparable_result(old[row['case']][parent])),(row['case'],arm)
                    unchanged+=origin
                if not origin:controls+=1
    assert controls==366 and len(changed)==len(set(changed))
    for key,request in new.items():save(out/'candidate_requests'/f'{key}.json',request)
    save(out/'COHORT.json',rows);save(out/'PARENT_SOURCE_PINS.json',pins)
    save(out/'CACHE_MANIFEST.json',dict(slots=slots,new_request_hashes=sorted(new),bank_hashes=sorted(bank),eligible_case_arm_slots=changed))
    for name in ('SEED_MANIFEST.json','HISTORICAL_UNKNOWN_HASHES.json'):(out/name).write_bytes((PARENT/name).read_bytes())
    code=dict(load(PARENT/'PROTOCOL.json')['code'])
    paths=[OWN/name for name in ('origin_adapter.py','test_origin.py','study_origin.py')]
    paths += [OWN.parent/'who_quote_execution_20261117/occurrence_adapter.py',OWN.parent/'who_quote_occurrences_20261117/occurrences.py']
    code.update({str(p.relative_to(ROOT)):sha(p) for p in paths})
    for rel,pin in code.items():assert sha(ROOT/rel)==pin
    p=dict(n=184,arms=ARMS,code=code,parent_prediction_sha256=sha(PARENT/'PREDICTIONS.json'),parent_audit_sha256=sha(PARENT/'OFFLINE_AUDIT.json'),
        frozen_files={name:sha(out/name) for name in ('COHORT.json','PARENT_SOURCE_PINS.json','CACHE_MANIFEST.json','SEED_MANIFEST.json','HISTORICAL_UNKNOWN_HASHES.json')},
        candidate_request_pins={p.name:sha(p) for p in (out/'candidate_requests').glob('*.json')},
        max_new_calls=len(new),max_new_tokens=200000*len(new),model='deepseek-flash',thinking='disabled',temperature=0,
        per_case_arm=dict(logical_slots=3,known_plus_reserved_tokens=200000,output_per_slot=2048),
        intervention='Original proposed earlier alternative directly produces the input consumed at incumbent step, supported by verified changed_input receipt. Final Judger can distinguish positively observed propagation from independent harmful choice. New ruling retains original claim/materiality/source/checkpoint validation with the corrected ownership direction.',
        unchanged='Seed, proposal, route, Reader, source windows, data permissions and all noneligible requests/host behavior are unchanged. No earliest-step preference and no label/case-ID trigger.',
        proof_limit='Source/time/type checks do not independently establish semantic causality. New ruling requires model assessment of positive propagation and material error; no guarantee of accuracy.',
        cache='Exact shared complete responses charged logically; not independently sampled controls.',
        stop='No restart of STARTED. First unknown, rejected request, budget breach or local error stops new dispatch; COMPLETE invalid responses remain misses without retry.',
        decision='Both predeclared parents retain all184 exposed development tasks. Report all wins/losses; no SOTA/hidden-test/stable-gain/RSI claim.',actual_cost_cny=None)
    save(out/'PROTOCOL.json',p);save(out/'PROTOCOL_FROZEN.json',{'sha256':sha(out/'PROTOCOL.json')})
    preflight=dict(passed=True,original_parent_paths_replayed=controls,unchanged_candidate_paths_replayed=unchanged,
        exact_original_request_slots=len(checks),changed_case_arm_slots=len(changed),unique_new_requests=len(new),new_calls=0)
    save(out/'PREFLIGHT.json',preflight);print(json.dumps(preflight))

def verify(out):
    p=load(out/'PROTOCOL.json');assert sha(out/'PROTOCOL.json')==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    for name,pin in p['frozen_files'].items():assert sha(out/name)==pin
    for name,pin in p['candidate_request_pins'].items():assert sha(out/'candidate_requests'/name)==pin
    assert sha(PARENT/'PREDICTIONS.json')==p['parent_prediction_sha256'] and sha(PARENT/'OFFLINE_AUDIT.json')==p['parent_audit_sha256']
    for rel,pin in load(out/'PARENT_SOURCE_PINS.json').items():assert sha(ROOT/rel)==pin
    rt=build();bank,parents,_=parent_bank(rt);manifest=load(out/'CACHE_MANIFEST.json');assert sorted(bank)==manifest['bank_hashes']
    for path in (out/'candidate_requests').glob('*.json'):assert request_hash(rt,load(path))==path.stem and path.stem in manifest['new_request_hashes']
    for slot,key in manifest['slots'].items():
        case,arm,stage=slot.split('/');parent,origin=ARMS[arm]
        if origin and case+'/'+arm in manifest['eligible_case_arm_slots'] and stage=='after':assert key in manifest['new_request_hashes']
        else:assert key==parents[case+'/'+parent+'/'+stage]
    rows=load(out/'COHORT.json')
    for row in rows:
        for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:assert sha(out/'cases'/row['case']/name)==row[key]
    return p,rows,bank,manifest

def live(out):
    p,rows,bank,manifest=verify(out);assert load(out/'PREFLIGHT.json')['passed'] and not (out/'STARTED.json').exists()
    rt=build(load(out/'HISTORICAL_UNKNOWN_HASHES.json'),max_calls=p['max_new_calls'],max_tokens=p['max_new_tokens'])
    configure();os.environ['DEEPSEEK_MODEL']='deepseek-flash'
    with (out/'STARTED.json').open('x',encoding='utf-8') as h:json.dump(dict(pid=os.getpid(),start=time.time()),h)
    inner=rt.StrictGate(out);install(inner,bank);gate=BoundaryGate(rt,inner,manifest);predictions={};error=None
    try:
        for index,row in enumerate(rows):
            folder=out/'cases'/row['case'];public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json');case={}
            for arm in ARMS:
                budget=CaseBudget(rt,gate)
                if row['invalid_frozen_seed']:value=dict(case=row['case'],decision=None,status='frozen_invalid_seed',valid=True,charges=[])
                else:
                    try:value=solve_variant(folder/arm,row,public,seed,budget,arm);value.update(valid=True,charges=budget.charges)
                    except Exception as exc:
                        last=budget.charges[-1]['stage'] if budget.charges else None;invalid=bool(last and complete_invalid(folder/arm/last))
                        value=dict(case=row['case'],decision=None,status='completed_invalid' if invalid else 'execution_failed',valid=False,error_type=type(exc).__name__,charges=budget.charges)
                        if not invalid:inner.stop=True;save(folder/arm/'LOCAL_ERROR.json',dict(error=type(exc).__name__,traceback=traceback.format_exc()))
                save(folder/arm/'PREDICTION.json',value);case[arm]=value
                if inner.stop:break
            predictions[row['case']]=case;save(folder/'PREDICTIONS.json',case)
            if (index+1)%16==0 or index==183:
                progress=dict(processed=len(predictions),scheduled=184,new_calls=inner.calls,new_tokens=inner.tokens,stopped=inner.stop)
                save(out/'PROGRESS.json',progress);print(json.dumps(progress),flush=True)
            if inner.stop:break
    except Exception as exc:inner.stop=True;error=type(exc).__name__;save(out/'LOCAL_ERROR.json',dict(error=error,traceback=traceback.format_exc()))
    finally:
        save(out/'PREDICTIONS.json',predictions);save(out/'FROZEN.json',{name:sha(out/name) for name in ('PROTOCOL.json','PREDICTIONS.json','SEED_MANIFEST.json')})
        summary=dict(processed=len(predictions),scheduled=184,new_calls=inner.calls,new_tokens=inner.tokens,unknown_reserved_tokens=inner.reserved,stopped=inner.stop,error=error,actual_cost_cny=None)
        save(out/'SUMMARY.json',summary);save(out/'DONE.json',summary);print(json.dumps(summary),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','live']);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    (prepare if args.phase=='prepare' else live)(args.out.resolve())
