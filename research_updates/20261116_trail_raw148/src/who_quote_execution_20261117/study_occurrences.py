"""Execute the preselected all184 two-parent annotation comparison, no retries."""
from occurrence_adapter import *
import argparse
import os
import socket
import tempfile
import time
import traceback


def prepare(out):
    assert out.resolve().is_relative_to(ROOT/'runs');out.mkdir(exist_ok=False,parents=True)
    rt=build();bank,parent_slots,source_pins=parent_bank(rt);slots,new=expected_slots(rt,parent_slots)
    rows=load(PARENT/'COHORT.json');old=load(PARENT/'PREDICTIONS.json');assert len(rows)==184
    checked=[];changed=[];unchanged=0;full=0
    class Recorded:
        def __init__(self,name,arm):self.name,self.arm=name,arm
        def generate(self,folder,request,output=2048):
            assert output==2048
            key=digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0]);slot=self.name+'/'+self.arm+'/'+folder.name
            assert slots[slot]==key;checked.append(slot)
            if key in new:
                assert request==new[key];changed.append(slot);raise NeedChangedResponse()
            raw,tokens,origin=bank[key]
            if raw is None:raise KnownInvalid()
            return copy.deepcopy(raw)
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as name,patch.object(socket.socket,'connect',side_effect=AssertionError('Offline preflight')):
        temp=Path(name).resolve();assert temp.is_relative_to(ROOT/'runs')
        for row in rows:
            src=PARENT/'cases'/row['case'];dst=out/'cases'/row['case'];dst.mkdir(parents=True)
            for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:
                assert sha(src/name)==row[key];(dst/name).write_bytes((src/name).read_bytes())
            if row['invalid_frozen_seed']:continue
            for arm,(parent,indexed) in ARMS.items():
                try:result=solve_variant(temp/row['case']/arm,row,load(src/'PUBLIC.json'),load(src/'SEED.json'),Recorded(row['case'],arm),arm)
                except NeedChangedResponse:assert indexed
                except KnownInvalid:assert old[row['case']][parent]['status']=='completed_invalid'
                else:
                    assert canonical(result)==canonical(comparable_result(old[row['case']][parent])),(row['case'],arm)
                    unchanged+=indexed
                if not indexed:full+=1
    assert len(changed)==30 and full==366
    save(out/'COHORT.json',rows);save(out/'PARENT_SOURCE_PINS.json',source_pins)
    manifest={'slots':slots,'new_request_hashes':sorted(new),'bank_hashes':sorted(bank)};save(out/'CACHE_MANIFEST.json',manifest)
    (out/'SEED_MANIFEST.json').write_bytes((PARENT/'SEED_MANIFEST.json').read_bytes())
    (out/'HISTORICAL_UNKNOWN_HASHES.json').write_bytes((PARENT/'HISTORICAL_UNKNOWN_HASHES.json').read_bytes())
    pins=dict(load(PARENT/'PROTOCOL.json')['code'])
    pins.update(load(PREPARED/'PROTOCOL.json')['code'])
    pins.update({str(path.relative_to(ROOT)):sha(path) for path in OWN.glob('*.py')})
    for rel,pin in pins.items():assert sha(ROOT/rel)==pin
    p=dict(n=184,arms=ARMS,scope='Two independently retained parents, each compared against its own exact final-input quote index. All184 exposed tasks retained.',
        prepared_protocol_sha256=sha(PREPARED/'PROTOCOL.json'),parent_prediction_sha256=sha(PARENT/'PREDICTIONS.json'),parent_audit_sha256=sha(PARENT/'OFFLINE_AUDIT.json'),
        frozen_files={name:sha(out/name) for name in ('COHORT.json','PARENT_SOURCE_PINS.json','CACHE_MANIFEST.json','SEED_MANIFEST.json','HISTORICAL_UNKNOWN_HASHES.json')},
        code=pins,max_new_calls=16,max_new_tokens=3200000,model='deepseek-flash',thinking='disabled',temperature=0,
        per_case_arm=dict(logical_slots=3,known_plus_reserved_tokens=200000,output_per_slot=2048),
        ordering='Fixed original184 order, route_parent, route_indexed, coverage_parent, coverage_indexed. Exact shared new requests reuse one complete result.',
        unchanged='Original source readers, route planning, state-flow receipt validators, final host gates, output parsing, inference permissions and seed. Only eligible final-input annotation differs.',
        stop='First unknown/request rejection/budget breach/local error stops new dispatch; no automatic retries. COMPLETE invalid output remains a miss. Keep184 denominator.',
        decision='Report both predeclared parent-relative changes, including losses. Do not select a preferred parent after seeing results. A few development improvements are not unseen/SOTA or stable gains.',
        actual_cost_cny=None)
    save(out/'PROTOCOL.json',p);save(out/'PROTOCOL_FROZEN.json',{'sha256':sha(out/'PROTOCOL.json')})
    report=dict(passed=True,original_parent_paths_replayed=full,model_requests_checked=len(checked),changed_final_slots=len(changed),unique_new_requests=16,
                unchanged_indexed_completed_paths=unchanged,known_invalid_responses_retained=True,no_model_calls=True)
    save(out/'PREFLIGHT.json',report);print(json.dumps(report))


def verify(out):
    p=load(out/'PROTOCOL.json');assert sha(out/'PROTOCOL.json')==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    for name,pin in p['frozen_files'].items():assert sha(out/name)==pin
    assert sha(PREPARED/'PROTOCOL.json')==p['prepared_protocol_sha256'] and sha(PARENT/'PREDICTIONS.json')==p['parent_prediction_sha256']
    assert sha(PARENT/'OFFLINE_AUDIT.json')==p['parent_audit_sha256']
    for rel,pin in load(out/'PARENT_SOURCE_PINS.json').items():assert sha(ROOT/rel)==pin
    rt=build();bank,parents,pins=parent_bank(rt);mapping,new=expected_slots(rt,parents);manifest=load(out/'CACHE_MANIFEST.json')
    assert mapping==manifest['slots'] and sorted(new)==manifest['new_request_hashes'] and sorted(bank)==manifest['bank_hashes']
    rows=load(out/'COHORT.json')
    for row in rows:
        for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:assert sha(out/'cases'/row['case']/name)==row[key]
    return p,rows,bank,manifest


def live(out):
    p,rows,bank,manifest=verify(out);assert load(out/'PREFLIGHT.json')['passed']
    assert not (out/'STARTED.json').exists(),'Never restart a started paid experiment'
    rt=build(load(out/'HISTORICAL_UNKNOWN_HASHES.json'),max_calls=16,max_tokens=3200000)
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
                        last=budget.charges[-1]['stage'] if budget.charges else None
                        invalid=bool(last and complete_invalid(folder/arm/last))
                        value=dict(case=row['case'],decision=None,status='completed_invalid' if invalid else 'execution_failed',valid=False,error_type=type(exc).__name__,charges=budget.charges)
                        if not invalid:inner.stop=True
                save(folder/arm/'PREDICTION.json',value);case[arm]=value
                if inner.stop:break
            predictions[row['case']]=case;save(folder/'PREDICTIONS.json',case)
            if (index+1)%16==0 or index==183:
                progress=dict(processed=len(predictions),scheduled=184,new_calls=inner.calls,new_tokens=inner.tokens,stopped=inner.stop)
                save(out/'PROGRESS.json',progress);print(json.dumps(progress),flush=True)
            if inner.stop:break
    except Exception as exc:
        inner.stop=True;error=type(exc).__name__;save(out/'LOCAL_ERROR.json',dict(error=error,traceback=traceback.format_exc()))
    finally:
        save(out/'PREDICTIONS.json',predictions)
        save(out/'FROZEN.json',{name:sha(out/name) for name in ('PROTOCOL.json','PREDICTIONS.json','SEED_MANIFEST.json')})
        result=dict(processed=len(predictions),scheduled=184,new_calls=inner.calls,new_tokens=inner.tokens,unknown_reserved_tokens=inner.reserved,stopped=inner.stop,error=error,actual_cost_cny=None)
        save(out/'SUMMARY.json',result);save(out/'DONE.json',result);print(json.dumps(result),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','live']);ap.add_argument('--out',type=Path,required=True);args=ap.parse_args()
    (prepare if args.phase=='prepare' else live)(args.out.resolve())
