"""Bounded original-source all184 graph study, both fixed parent comparisons."""
import sys
from pathlib import Path
OWN=Path(__file__).resolve().parent
sys.path.insert(0,str(OWN.parent/'who_basis_graph_20261117'))
from basis_adapter import *
import argparse
import os
import time
import traceback
OWN=Path(__file__).resolve().parent
PREPARED=ROOT/'runs/who_basis_graph_preflight184_20261117_01'

def request_hash(rt,request):return digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])

def null_receipt_template(request):
    value=copy.deepcopy(request)
    assert len(value['messages'])==2 and value['messages'][0]['role']=='system' and value['messages'][1]['role']=='user'
    packet=json.loads(value['messages'][1]['content']);assert 'reader_receipt' in packet
    packet['reader_receipt']=None;value['messages'][1]['content']=json.dumps(packet,ensure_ascii=False)
    return value

def verify_prepared():
    p=load(PREPARED/'PROTOCOL.json');assert sha(PREPARED/'PROTOCOL.json')==load(PREPARED/'PROTOCOL_FROZEN.json')['sha256']
    assert load(PREPARED/'PREFLIGHT.json')['passed']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    for rel,pin in {**p['frozen_files'],**p['request_pins']}.items():assert sha(PREPARED/rel)==pin
    for rel,pin in load(PREPARED/'PARENT_SOURCE_PINS.json').items():assert sha(ROOT/rel)==pin
    assert sha(PARENT/'PREDICTIONS.json')==p['parent_prediction_sha256'] and sha(PARENT/'OFFLINE_AUDIT.json')==p['parent_audit_sha256']
    return p

def manifest_for(rt,oldslots):
    prepared=verify_prepared();changed=load(PREPARED/'ELIGIBLE.json');slots={};readers={};templates={}
    for arm,(parent,_) in ARMS.items():
        for slot,key in oldslots.items():
            case,oldarm,stage=slot.split('/')
            if parent==oldarm:slots[case+'/'+arm+'/'+stage]=key
    for name,entry in changed.items():
        assert name.split('/')[1].endswith('_graph')
        request=load(PREPARED/'reader_requests'/(entry['reader_hash']+'.json'))
        template=load(PREPARED/'final_templates'/(entry['final_null_receipt_template_hash']+'.json'))
        assert request_hash(rt,request)==entry['reader_hash'] and request_hash(rt,template)==entry['final_null_receipt_template_hash']
        readers[name]=entry['reader_hash'];templates[name]=template
    assert len(readers)==prepared['changed_case_arm_slots']==208
    return dict(original_slots=slots,new_reader_slots=readers,final_templates=templates)

def dispatch_mode(rt,folder,request,manifest):
    case,arm,stage=folder.parts[-3:];name=case+'/'+arm;slot=name+'/'+stage;key=request_hash(rt,request)
    assert arm in ARMS and stage in ('before','judge','after')
    if name in manifest['new_reader_slots'] and stage=='judge':
        assert key==manifest['new_reader_slots'][name],'Unfrozen Reader request'
        return 'candidate'
    if name in manifest['new_reader_slots'] and stage=='after':
        assert null_receipt_template(request)==manifest['final_templates'][name],'Changed final source/proposal/prompt outside intervention'
        return 'candidate'
    assert manifest['original_slots'].get(slot)==key,'Changed original request has no network fallback'
    return 'cache'

class BoundaryGate:
    def __init__(self,rt,inner,manifest):self.rt,self.inner,self.manifest=rt,inner,manifest
    def generate(self,folder,request,output=2048):
        assert output==2048;mode=dispatch_mode(self.rt,folder,request,self.manifest)
        key=request_hash(self.rt,request)
        if mode=='cache':assert key in self.inner.bank or key in self.inner.invalid_bank,'Missing known original response'
        return self.inner.generate(folder,request,output=output)
    def accounting(self,folder):return self.inner.accounting(folder)

def prepare(out):
    prepared=verify_prepared();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    rt=build();bank,oldslots,pins=parent_bank(rt);manifest=manifest_for(rt,oldslots)
    rows=load(PREPARED/'COHORT.json');assert len(rows)==184
    for row in rows:
        src=PARENT/'cases'/row['case'];dest=out/'cases'/row['case'];dest.mkdir(parents=True)
        for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:
            assert sha(src/name)==row[key];(dest/name).write_bytes((src/name).read_bytes())
    save(out/'COHORT.json',rows);save(out/'CACHE_MANIFEST.json',manifest);save(out/'PARENT_SOURCE_PINS.json',pins)
    for name in ('SEED_MANIFEST.json','HISTORICAL_UNKNOWN_HASHES.json'):(out/name).write_bytes((PARENT/name).read_bytes())
    code=dict(prepared['code']);code.update({str(p.relative_to(ROOT)):sha(p) for p in (OWN/'study_graph.py',OWN/'test_boundary.py')})
    p=dict(n=184,arms=ARMS,prepared_protocol_sha256=sha(PREPARED/'PROTOCOL.json'),code=code,
        frozen_files={name:sha(out/name) for name in ('COHORT.json','CACHE_MANIFEST.json','PARENT_SOURCE_PINS.json','SEED_MANIFEST.json','HISTORICAL_UNKNOWN_HASHES.json')},
        max_new_calls=prepared['max_new_calls'],max_new_tokens=prepared['max_new_tokens'],model='deepseek-flash',thinking='disabled',temperature=0,
        per_case_arm=dict(logical_slots=3,known_plus_reserved_tokens=200000,output_per_slot=2048),
        ordering='All184 fixed original order, route_parent, route_graph, coverage_parent, coverage_graph. Exact completed requests shared and charged logically.',
        dynamic_final_boundary='Only Reader receipt can change inside the final payload; all other task, seed, source, hypothesis fields and final prompt match frozen null-receipt template. Whole source algorithm creates and validates the receipt.',
        stop='First unknown, unscheduled request, local error or budget breach stops new dispatch. No automatic retries, no restart of STARTED run. COMPLETE invalid output stays a miss.',
        claims='Two predeclared exposed-development comparisons. No unseen/SOTA, independent-sampling or new-RSI claim. Binding/type checks do not independently verify semantic entailment.',actual_cost_cny=None)
    save(out/'PROTOCOL.json',p);save(out/'PROTOCOL_FROZEN.json',{'sha256':sha(out/'PROTOCOL.json')})
    save(out/'PREFLIGHT.json',dict(passed=True,source_preflight_sha256=sha(PREPARED/'PREFLIGHT.json'),original_parent_paths_replayed=366,
        unchanged_graph_paths_replayed=158,changed_case_arm_slots=208,unique_new_reader_requests=109,unique_final_templates=109,new_calls=0))
    print(json.dumps(load(out/'PREFLIGHT.json')))

def verify(out):
    p=load(out/'PROTOCOL.json');assert sha(out/'PROTOCOL.json')==load(out/'PROTOCOL_FROZEN.json')['sha256']
    assert sha(PREPARED/'PROTOCOL.json')==p['prepared_protocol_sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    for name,pin in p['frozen_files'].items():assert sha(out/name)==pin
    for rel,pin in load(out/'PARENT_SOURCE_PINS.json').items():assert sha(ROOT/rel)==pin
    rt=build();bank,slots,_=parent_bank(rt);manifest=manifest_for(rt,slots)
    assert manifest==load(out/'CACHE_MANIFEST.json');rows=load(out/'COHORT.json')
    for row in rows:
        for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:assert sha(out/'cases'/row['case']/name)==row[key]
    return p,rows,bank,manifest

def live(out):
    p,rows,bank,manifest=verify(out);assert load(out/'PREFLIGHT.json')['passed']
    assert not (out/'STARTED.json').exists(),'Do not restart an attempted live run'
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
                        last=budget.charges[-1]['stage'] if budget.charges else None
                        invalid=bool(last and complete_invalid(folder/arm/last))
                        value=dict(case=row['case'],decision=None,status='completed_invalid' if invalid else 'execution_failed',valid=False,error_type=type(exc).__name__,charges=budget.charges)
                        if not invalid:
                            inner.stop=True;save(folder/arm/'LOCAL_ERROR.json',dict(error=type(exc).__name__,traceback=traceback.format_exc()))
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
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','live']);ap.add_argument('--out',required=True,type=Path);args=ap.parse_args()
    (prepare if args.phase=='prepare' else live)(args.out.resolve())
