"""Frozen184 conditional route ablation with exact cached parent and no retries."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import tempfile
import time
from coverage_route import *
from continue_full184 import complete_invalid,incumbent_proof

PARENT=ROOT/'runs/who_state_flow_full184_20261117_02'
PREVIEW=ROOT/'runs/who_coverage_preview184_20261117_01'
SEEDS=ROOT/'runs/who_structured_full184_20261116_01'
ARMS=('coverage','route_off')


class CompletedInvalid(Exception):pass
class NeedNewReader(Exception):pass


def parent_cache():
    for name,pin in load(PARENT/'FROZEN.json').items():assert sha(PARENT/name)==pin
    protocol=load(PARENT/'PROTOCOL.json')
    for rel,pin in protocol['code'].items():assert sha(ROOT/rel)==pin
    audit=load(PARENT/'OFFLINE_AUDIT.json');assert audit['passed'] and sha(PARENT/'PREDICTIONS.json')==audit['prediction_sha256']
    rt=build();bank={};manifest={};slots={}
    for name,item in audit['requests'].items():
        parts=Path(name).parts
        if parts[-2]!='full':continue
        folder=Path(item['origin']);request=load(folder/'REQUEST.json');journal=load(folder/'api.json')
        assert journal['calls']==1 and len(journal['receipts'])==1
        r=journal['receipts'][0];assert r['status']=='COMPLETE' and not r.get('budget_overrun')
        key=digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])
        assert key==r['request_hash']==item['request_hash']
        wire_path=folder/r['wire_response_file'];assert sha(wire_path)==r['response_sha256']
        wire=load(wire_path);assert wire['usage']['total_tokens']==r['usage']['total_tokens']==item['tokens']
        if r.get('output_valid') is False:
            assert not (folder/'RESULT.json').exists()
            try:json.loads(wire['choices'][0]['message']['content'])
            except json.JSONDecodeError:raw=None
            else:raise AssertionError('Invalid parent output unexpectedly parses')
        else:
            raw=load(folder/'RESULT.json');assert digest(raw)==r['parsed_response_hash']
            assert json.loads(wire['choices'][0]['message']['content'])==raw
        entry=(raw,item['tokens'],str(folder))
        if key in bank:assert bank[key]==entry
        bank[key]=entry;slots[parts[-3]+'/'+parts[-1]]=key
        manifest[key]=dict(origin=str(folder),tokens=item['tokens'],request_sha256=sha(folder/'REQUEST.json'),
            result_sha256=sha(folder/'RESULT.json') if raw is not None else None,journal_sha256=sha(folder/'api.json'),wire_sha256=sha(wire_path),completed_invalid=raw is None)
    assert len(slots)==523
    return bank,manifest,slots


def install(gate,bank):
    gate.bank={k:v for k,v in bank.items() if v[0] is not None}
    gate.invalid_bank={k:(v[1],v[2]) for k,v in bank.items() if v[0] is None}


def dispatch_mode(case,arm,stage,key,manifest):
    expected=manifest['slots'].get(case+'/'+stage)
    eligible=case in manifest['eligible']
    if arm=='route_off' or stage=='before' or not eligible:
        if key!=expected:raise ValueError('Frozen request changed outside the intervention; no fallback')
        return 'cache'
    if arm!='coverage' or stage not in ('judge','after'):raise ValueError('Unscheduled stage')
    if stage=='judge' and key!=manifest['new_reader_hashes'][case]:raise ValueError('Reader request differs from preview')
    return 'cache' if key in manifest['entries'] else 'new'


class BoundaryGate:
    def __init__(self,rt,inner,manifest):self.rt,self.inner,self.manifest=rt,inner,manifest
    def generate(self,folder,request,output=2048):
        case,arm,stage=folder.parts[-3:];assert output==2048
        key=digest(self.rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=output)).prepare(request)[0])
        mode=dispatch_mode(case,arm,stage,key,self.manifest)
        if mode=='cache' and key not in self.inner.bank and key not in self.inner.invalid_bank:raise ValueError('Missing frozen COMPLETE cache')
        return self.inner.generate(folder,request,output=output)
    def accounting(self,folder):return self.inner.accounting(folder)


def prepare(out):
    assert out.resolve().is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    preview=load(PREVIEW/'PREVIEW.json')
    for name,pin in preview['candidate_code_pins'].items():assert sha(TASK/name)==pin
    assert sha(PARENT/'PROTOCOL.json')==preview['parent_protocol_sha256']
    bank,entries,slots=parent_cache();rt=build()
    rows=load(PARENT/'COHORT.json');assert len(rows)==184
    eligible=[r['case'] for r in preview['records'] if r['changed']];assert len(eligible)==5
    seed_manifest=load(PARENT/'SEED_MANIFEST.json')
    for row in rows:
        src=PARENT/'cases'/row['case'];folder=out/'cases'/row['case'];folder.mkdir(parents=True)
        for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:
            assert sha(src/name)==row[key];(folder/name).write_bytes((src/name).read_bytes())
        assert incumbent_proof(SEEDS/row['case'])==seed_manifest[row['case']]
    save(out/'COHORT.json',rows);save(out/'SEED_MANIFEST.json',seed_manifest)
    manifest={'entries':entries,'slots':slots,'eligible':eligible,'new_reader_hashes':{}}
    parent=load(PARENT/'PREDICTIONS.json');checks=[];candidate_same=[];new_requests={}
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        temp=Path(tmp)
        class Recorded:
            def __init__(self,case,enabled):self.case,self.enabled=case,enabled
            def generate(self,folder,request,output=2048):
                key=digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=output)).prepare(request)[0]);stage=folder.name
                if self.enabled and self.case in eligible and stage=='judge':
                    assert key!=slots[self.case+'/judge'];new_requests[self.case]=request
                    manifest['new_reader_hashes'][self.case]=key;raise NeedNewReader()
                assert key==slots[self.case+'/'+stage]
                raw,tokens,origin=bank[key];checks.append((self.case,self.enabled,stage,key))
                if raw is None:raise CompletedInvalid()
                return copy.deepcopy(raw)
        for row in rows:
            name=row['case'];folder=out/'cases'/name
            if row['invalid_frozen_seed']:continue
            public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json')
            for enabled in (False,True):
                try:result=solve_route(temp/name/str(enabled),row,public,seed,Recorded(name,enabled),enabled)
                except NeedNewReader:assert enabled and name in eligible
                except CompletedInvalid:assert parent[name]['full']['status']=='completed_invalid'
                else:
                    expected={k:v for k,v in parent[name]['full'].items() if k not in ('charges','valid')}
                    if enabled:
                        assert name not in eligible
                        expected['policy_hash']=digest(COVERAGE_POLICY);candidate_same.append(name)
                    assert canonical(result)==canonical(expected),name
    assert set(new_requests)==set(eligible)
    for name,request in new_requests.items():save(out/'new_reader_requests'/f'{name}.json',request)
    save(out/'CACHE_MANIFEST.json',manifest)
    (out/'HISTORICAL_UNKNOWN_HASHES.json').write_bytes((PARENT/'HISTORICAL_UNKNOWN_HASHES.json').read_bytes())
    parent_protocol=load(PARENT/'PROTOCOL.json');pins=dict(parent_protocol['code'])
    for file in TASK.glob('*.py'):pins[file.relative_to(ROOT).as_posix()]=sha(file)
    for rel,pin in pins.items():
        assert sha(ROOT/rel)==pin;target=out/'code_snapshot'/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((ROOT/rel).read_bytes())
    protocol=dict(n=184,scope='All184 exposed Who tasks; conditional same-two-window route ablation of the fixed72 reference.',
        parent=str(PARENT),parent_protocol_sha256=sha(PARENT/'PROTOCOL.json'),parent_predictions_sha256=sha(PARENT/'PREDICTIONS.json'),
        preview_sha256=sha(PREVIEW/'PREVIEW.json'),code=pins,policy=COVERAGE_POLICY,
        cohort_sha256=sha(out/'COHORT.json'),seed_manifest_sha256=sha(out/'SEED_MANIFEST.json'),cache_manifest_sha256=sha(out/'CACHE_MANIFEST.json'),
        unknown_sha256=sha(out/'HISTORICAL_UNKNOWN_HASHES.json'),eligible_cases=eligible,eligible_n=5,max_new_calls=10,max_new_tokens=4000000,
        arms=list(ARMS),per_case_arm=dict(new_logical_slots=3,known_plus_reserved_tokens=200000,model_visible_directed_windows=2,output_per_slot=2048),
        deterministic_host_work='Both arms run at most7 source-window previews to compute redundancy and exact retention; host already has original trace. Only2 selected windows enter the Reader. This is NOT a two-total-source-inspection claim.',
        hypothesis='Use redundant read capacity to expose the incumbent query-centered window while preserving every original window in same-step evidence; no actor bans or new semantic veto.',
        unchanged='Original bootstrap, frozen before proposals, source quoting, relation/handoff validators, Judger prompts, final host gates, model settings and no-RSI fixed policies.',
        model='deepseek-flash',endpoint='https://api.deepseek.com',thinking='disabled',temperature=0,response_format='json_object',
        comparison='Original full local-competition method with route off is the paired reference. This is a route-component ablation, not another comparison to the cheaper one-call seed.',
        caching='Every unchanged COMPLETE request reused with full logical cost. Known COMPLETE invalid output reused as failure. Only5 changed Readers and their final Judgers can be new requests; no hash fallback.',
        denominator='All184 retained;1 frozen invalid seed and historical invalid completions remain misses unless genuinely changed input yields a valid new response.',
        acceptance='Strict positive full184 joint delta versus parent with zero lost parent-correct joint cases; separately report mechanism and failures. No unseen generalization or SOTA claim.',
        stop='First UNKNOWN, rejection, budget overrun or I/O error stops new dispatch. COMPLETE invalid ends case-arm as miss; never retry. Outstanding siblings may finish.',
        attribution_labels_in_inference=False,rsi=False,actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',{'sha256':sha(out/'PROTOCOL.json')})
    save(out/'PREFLIGHT.json',dict(passed=True,original_control_requests=sum(not x[1] for x in checks),candidate_cached_prefix_requests=sum(x[1] for x in checks),
        candidate_changed_readers=len(new_requests),same_complete_candidate_cases=len(candidate_same),all_control_results_replayed=True,
        failures_replayed_as_failures=True,boundary_tests=7,model_calls=0))
    print(json.dumps(dict(prepared=184,eligible=5,max_new_calls=10,preflight=load(out/'PREFLIGHT.json'))))


def verify(out):
    p=load(out/'PROTOCOL.json');assert sha(out/'PROTOCOL.json')==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    assert sha(PARENT/'PROTOCOL.json')==p['parent_protocol_sha256'] and sha(PARENT/'PREDICTIONS.json')==p['parent_predictions_sha256']
    assert sha(PREVIEW/'PREVIEW.json')==p['preview_sha256']
    for name,key in [('COHORT.json','cohort_sha256'),('SEED_MANIFEST.json','seed_manifest_sha256'),('CACHE_MANIFEST.json','cache_manifest_sha256'),('HISTORICAL_UNKNOWN_HASHES.json','unknown_sha256')]:assert sha(out/name)==p[key]
    bank,entries,slots=parent_cache();manifest=load(out/'CACHE_MANIFEST.json');assert entries==manifest['entries'] and slots==manifest['slots']
    rt=build();rows=load(out/'COHORT.json')
    for row in rows:
        folder=out/'cases'/row['case']
        for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256')]:assert sha(folder/name)==row[key]
    for case,key in manifest['new_reader_hashes'].items():
        body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(load(out/'new_reader_requests'/f'{case}.json'));assert digest(body)==key
    return p,rows,bank,manifest


def live(out):
    p,rows,bank,manifest=verify(out);assert load(out/'PREFLIGHT.json')['passed']
    assert not (out/'STARTED.json').exists(),'No restart of started experiment'
    rt=build(load(out/'HISTORICAL_UNKNOWN_HASHES.json'),max_calls=p['max_new_calls'],max_tokens=p['max_new_tokens'])
    configure();os.environ['DEEPSEEK_MODEL']='deepseek-flash'
    with (out/'STARTED.json').open('x',encoding='utf-8') as h:json.dump(dict(pid=os.getpid(),started_unix=time.time()),h)
    inner=rt.StrictGate(out);install(inner,bank);gate=BoundaryGate(rt,inner,manifest);predictions={};errors=[]
    def execute(row):
        folder=out/'cases'/row['case'];public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json');result={}
        # Control first makes accidental paid changes to it impossible at the dispatch boundary.
        for arm in ('route_off','coverage'):
            budget=CaseBudget(rt,gate)
            if row['invalid_frozen_seed']:value=dict(case=row['case'],decision=None,status='frozen_invalid_seed',valid=True,charges=[])
            else:
                try:
                    value=solve_route(folder/arm,row,public,seed,budget,arm=='coverage');value.update(valid=True,charges=budget.charges)
                except Exception as exc:
                    last=budget.charges[-1]['stage'] if budget.charges else None
                    invalid=bool(last and complete_invalid(folder/arm/last))
                    value=dict(case=row['case'],decision=None,status='completed_invalid' if invalid else 'execution_failed',
                               valid=False,error_type=type(exc).__name__,charges=budget.charges)
                    if not invalid:inner.stop=True
            result[arm]=value;save(folder/arm/'PREDICTION.json',value)
            if inner.stop:break
        save(folder/'PREDICTIONS.json',result);return result
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for index in range(0,len(rows),4):
                if inner.stop:break
                batch=rows[index:index+4];futures=[pool.submit(execute,r) for r in batch]
                for row,future in zip(batch,futures,strict=True):predictions[row['case']]=future.result()
                if (index+4)%32==0 or index+4>=len(rows):
                    value=dict(processed=len(predictions),scheduled=184,physical_calls=inner.calls,known_tokens=inner.tokens,stopped=inner.stop)
                    save(out/'PROGRESS.json',value);print(json.dumps(value),flush=True)
    except Exception as exc:inner.stop=True;errors.append(type(exc).__name__)
    finally:
        save(out/'PREDICTIONS.json',predictions)
        save(out/'FROZEN.json',{name:sha(out/name) for name in ('PROTOCOL.json','PREDICTIONS.json','SEED_MANIFEST.json')})
        save(out/'SUMMARY.json',dict(processed=len(predictions),scheduled=184,physical_calls=inner.calls,known_tokens=inner.tokens,
             unknown_reserved_tokens=inner.reserved,stopped=inner.stop,errors=errors,actual_cost_cny=None))
    print(json.dumps(load(out/'SUMMARY.json')),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','verify','live']);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();{'prepare':prepare,'verify':verify,'live':live}[args.phase](args.out.resolve())
