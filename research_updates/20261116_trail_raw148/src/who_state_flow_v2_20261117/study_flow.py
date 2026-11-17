"""Frozen public32 source-based state-flow pilot; no labels during inference."""
import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from types import SimpleNamespace
from adapter import *
from v28_rsi.core import canonical

SOURCE=ROOT/'runs/who_structured_full184_20261116_01'
SPLIT=ROOT/'reports/WHO_COMPARISON_SPLIT_20261116.json'
N=32
RECOVERY=ROOT/'runs/who_state_flow_dev32_20261117_02'


def recovery_cache(rt):
    """Only the 12 frozen COMPLETE responses; never seed a bank from UNKNOWN."""
    for name,pin in load(RECOVERY/'FROZEN.json').items():assert sha(RECOVERY/name)==pin
    bank={};manifest={}
    for path in sorted(RECOVERY.rglob('api.json')):
        receipts=load(path).get('receipts',[])
        for r in receipts:
            assert r['status']=='COMPLETE' and not r.get('budget_overrun')
            folder=path.parent;request=load(folder/'REQUEST.json');raw=load(folder/'RESULT.json')
            body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)
            assert digest(body)==r['request_hash'] and digest(raw)==r['parsed_response_hash']
            wire_path=folder/r['wire_response_file'];assert sha(wire_path)==r['response_sha256']
            wire=load(wire_path);assert json.loads(wire['choices'][0]['message']['content'])==raw
            assert wire['usage']['total_tokens']==r['usage']['total_tokens']
            key=r['request_hash'];assert key not in bank
            bank[key]=(raw,r['usage']['total_tokens'],str(folder))
            manifest[key]=dict(folder=str(folder),request_sha256=sha(folder/'REQUEST.json'),result_sha256=sha(folder/'RESULT.json'),
                               journal_sha256=sha(path),wire_sha256=sha(wire_path),tokens=r['usage']['total_tokens'])
    assert len(bank)==12 and sum(v[1] for v in bank.values())==38978
    return bank,manifest


def seed_receipt(folder):
    prediction=load(folder/'PREDICTION.json'); seed=load(folder/'RESULT.json')
    assert digest(seed)==prediction['parsed_response_hash'] and not prediction.get('completed_invalid')
    cache=load(folder/'CACHE.json') if (folder/'CACHE.json').exists() else None
    journal=Path(cache['source']) if cache else folder/'api.json'
    receipt=load(journal)['receipts']; assert len(receipt)==1
    r=receipt[0]; assert r['status']=='COMPLETE' and not r.get('budget_overrun')
    tree=ast.parse((HERE.parent/'who_structured_20261116/structured_transport.py').read_text(encoding='utf-8'))
    klass=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='HTTPDiagnosisProvider')
    node=next(n for n in klass.body if isinstance(n,ast.FunctionDef) and n.name=='prepare')
    ns={'canonical':canonical};exec(compile(ast.Module(body=[node],type_ignores=[]),'seed_original_prepare','exec'),ns)
    config=SimpleNamespace(model='deepseek-flash',max_output_tokens=1024,response_mode='json_object',
                           omit_temperature=True,deepseek_thinking_disabled=True)
    actual_body,_=ns['prepare'](SimpleNamespace(config=config),load(folder/'REQUEST.json'))
    assert digest(actual_body)==r['request_hash']
    assert load(folder/'REQUEST.json')==load(journal.parent/'REQUEST.json')
    assert r['request_hash']==prediction['request_hash'] and r['parsed_response_hash']==digest(seed)
    assert sha(journal.parent/r['wire_response_file'])==r['response_sha256']
    wire=load(journal.parent/r['wire_response_file'])
    assert json.loads(wire['choices'][0]['message']['content'])==seed
    assert wire['usage']['total_tokens']==r['usage']['total_tokens']
    return dict(journal=str(journal),journal_sha256=sha(journal),request_hash=r['request_hash'],
                wire_file=str(journal.parent/r['wire_response_file']),wire_sha256=r['response_sha256'],
                result_sha256=sha(folder/'RESULT.json'),request_sha256=sha(folder/'REQUEST.json'),
                origin_request_sha256=sha(journal.parent/'REQUEST.json'),logical_tokens=r['usage']['total_tokens'])


def prepare(out):
    assert out.resolve().is_relative_to(ROOT/'runs')
    out.mkdir(parents=True,exist_ok=False)
    dev=set(load(SPLIT)['development'])
    rows=[r for r in load(SOURCE/'COHORT.json') if r['case'] in dev];assert len(rows)==N
    rt=build(max_calls=4*N,max_tokens=12800000)
    _,recovery=recovery_cache(rt)
    save(out/'RECOVERY_CACHE.json',recovery)
    manifests={}; inputs=[]
    for row in rows:
        old=SOURCE/row['case']; folder=out/'cases'/row['case'];folder.mkdir(parents=True)
        assert sha(old/'PUBLIC.json')==row['public_sha256']
        public=load(old/'PUBLIC.json');seed=load(old/'RESULT.json'); proof=seed_receipt(old)
        bound,history,packet,cards=bootstrap(row['case'],public,seed)
        assert set(cards)==set(range(len(history)))
        for event in packet['original_events']:
            for q in event['excerpts']:assert q['text'] in history[event['step']]['content']
        request={'messages':[{'role':'system','content':flow.PROPOSE},{'role':'user','content':json.dumps(
            {**{k:packet[k] for k in ('task','reference_task_answer','incumbent')},'original_events':packet['original_events'],
             'step_catalog':packet['step_catalog'],'terminal_observations':flow.terminal_events(history)},ensure_ascii=False)}]}
        body,reserve=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)
        assert reserve<=200000
        save(folder/'PUBLIC.json',public);save(folder/'SEED.json',seed);save(folder/'BEFORE_REQUEST.json',request)
        row.update(public_sha256=sha(folder/'PUBLIC.json'),seed_sha256=sha(folder/'SEED.json'),before_sha256=sha(folder/'BEFORE_REQUEST.json'))
        manifests[row['case']]=proof
        inputs.append(dict(case=row['case'],all_source_steps=len(cards),initial_visible_events=len(packet['original_events']),
                           before_request_hash=digest(body),reserved_tokens=reserve))
    save(out/'COHORT.json',rows);save(out/'SEED_MANIFEST.json',manifests);save(out/'INPUT_AUDIT.json',inputs)
    tree=load(ROOT/'reports/COLLABORATOR_SOURCE_TREE_20261117.json'); assert not tree['truncated']
    blobs={x['path']:x['sha'] for x in tree['tree'] if x['type']=='blob'}
    pins={};verified=[]
    for p in sorted(set(code_paths())|{HERE.parent/'who_structured_20261116/structured_transport.py'}):
        rel=p.relative_to(ROOT).as_posix();pins[rel]=sha(p)
        if p.is_relative_to(UPSTREAM):
            name=p.relative_to(UPSTREAM).as_posix()
            assert blobs[name] in {blob(p.read_bytes()),blob(p.read_bytes().replace(b'\r\n',b'\n'))},name
            verified.append(dict(path=name,git_blob=blobs[name],local_sha256=sha(p),newline_only_normalization_allowed=True))
        dest=out/'code_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes())
    unknown=set(load(ROOT/'runs/trail_source_region_pilot16_20261117_01/HISTORICAL_UNKNOWN_HASHES.json')) if (ROOT/'runs/trail_source_region_pilot16_20261117_01/HISTORICAL_UNKNOWN_HASHES.json').exists() else set()
    for p in (ROOT/'runs').rglob('api.json'):
        for receipt in load(p).get('receipts',[]):
            if receipt.get('status') in ('UNKNOWN','IN_FLIGHT') and receipt.get('request_hash'):unknown.add(receipt['request_hash'])
    save(out/'HISTORICAL_UNKNOWN_HASHES.json',sorted(unknown))
    protocol=dict(n=N,scope='Actual collaborator state-flow code with explicitly new public bootstrap and fixed routes on previously exposed development32; not historical79 reproduction.',
        main='3166604ac0eaee0b6456e4a378c4aa02a7987c62',arms=list(ARMS),source=str(SOURCE),source_protocol_sha256=sha(SOURCE/'PROTOCOL.json'),
        code=pins,verified_upstream_git_blobs=verified,policy=POLICY,
        cohort_sha256=sha(out/'COHORT.json'),seed_manifest_sha256=sha(out/'SEED_MANIFEST.json'),split_sha256=sha(SPLIT),
        unknown_sha256=sha(out/'HISTORICAL_UNKNOWN_HASHES.json'),max_new_calls=116,max_physical_tokens=12800000-38978,
        recovery={'source':str(RECOVERY),'cache_sha256':sha(out/'RECOVERY_CACHE.json'),'prior_calls':12,'prior_known_tokens':38978,
                  'reason':'Original12requests COMPLETE; stopped on local duplicate cache-accounting key. Only bookkeeping fixed; same inference/policy/32cases. All prior full4 outcomes must replay identically before live.'},
        per_case_arm={'new_logical_slots':3,'known_plus_reserved_tokens':200000,'directed_read_attempts':2,'output_per_slot':2048},
        seed_cost='Add the actual same frozen one-call seed tokens to each arm; cannot be treated as free or regenerated.',
        coupling='Identical full/off proposal and Reader requests reuse exact COMPLETE response with full logical costs. Final requests differ. Up to4 new calls/case,6logical plus2seed slots across both arms.',
        intervention='Original StateFlowCase contrast=True vsFalse, preserving original FACT_SEPARATE prompt and bypass-only host gate. This is the collaborator local-competition bundle ablation, not only one prompt word.',
        differences=['Historical v28 SEED and Reader-route lineage unavailable. Bootstrap v28 card using actual prepare_payload from our frozen one-call incumbent, with empty draft/observations/evidence.',
                     'Explicit two-read fixed route POLICY replaces missing archived learned route. Both arms share it. No learning, shadow route or RSI gain claimed.',
                     '32 existing development IDs kept in prior full184 order, not redrawn by score; original183valid full184 seed is not re-evaluated here.',
                     'DeepSeek alias same but historical weight identity unverified; no claim to recover historical79 predictions.'],
        model='deepseek-flash',endpoint='https://api.deepseek.com',thinking='disabled',temperature=0,response_format='json_object',
        expansion='At least one strict paired joint gain over the frozen seed with zero joint losses, and no loss against no_local_competition; otherwise diagnose rather than auto-expand.',
        stop='First UNKNOWN, rejection, overrun or I/O failure stops new dispatch. Existing siblings may finish. No restart/retry. Model invalid COMPLETE output retained as failure, not resent.',
        inference_uses_attribution_labels=False,actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',{'sha256':sha(out/'PROTOCOL.json')})
    print(json.dumps(dict(prepared=N,max_new_calls=116,reused_prior_complete=12,verified_upstream_files=len(verified),model_calls=0)))


def verify(out):
    p=load(out/'PROTOCOL.json');assert sha(out/'PROTOCOL.json')==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin,rel
    for name,key in [('COHORT.json','cohort_sha256'),('SEED_MANIFEST.json','seed_manifest_sha256'),('HISTORICAL_UNKNOWN_HASHES.json','unknown_sha256')]:assert sha(out/name)==p[key]
    assert sha(SPLIT)==p['split_sha256'] and sha(SOURCE/'PROTOCOL.json')==p['source_protocol_sha256']
    assert sha(out/'RECOVERY_CACHE.json')==p['recovery']['cache_sha256']
    _,recovery=recovery_cache(build());assert recovery==load(out/'RECOVERY_CACHE.json')
    rows=load(out/'COHORT.json');manifest=load(out/'SEED_MANIFEST.json')
    for row in rows:
        folder=out/'cases'/row['case']
        for name,key in [('PUBLIC.json','public_sha256'),('SEED.json','seed_sha256'),('BEFORE_REQUEST.json','before_sha256')]:assert sha(folder/name)==row[key]
        assert seed_receipt(SOURCE/row['case'])==manifest[row['case']]
    return p,rows


def preflight(out):
    """Run both arms through the real cache boundary without any network."""
    import tempfile
    p,rows=verify(out);rt=build();bank,_=recovery_cache(rt)
    def forbidden(self,request):raise AssertionError('Offline preflight forbids network')
    rt.HTTPDiagnosisProvider.generate=forbidden
    checked=0;expected=load(RECOVERY/'PREDICTIONS.json')
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        gate=rt.StrictGate(Path(tmp));gate.bank=bank
        for row in rows[:4]:
            folder=out/'cases'/row['case'];public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json')
            budget=CaseBudget(rt,gate)
            result=solve(Path(tmp)/row['case'],row,public,seed,budget,True)
            original={k:v for k,v in expected[row['case']]['full'].items() if k not in ('charges','valid')}
            assert result==original
            assert len(budget.charges)==3 and budget.tokens>0;checked+=3
        assert gate.calls==0
    save(out/'RECOVERY_PREFLIGHT.json',dict(passed=True,exact_complete_requests=checked,exact_full_case_results=4,new_model_calls=0))
    print(json.dumps(dict(recovery_preflight_passed=True,exact_requests=checked,model_calls=0)))


def live(out):
    p,rows=verify(out)
    assert not (out/'STARTED.json').exists(),'Already attempted; never restart'
    assert load(out/'RECOVERY_PREFLIGHT.json')['passed']
    rt=build(load(out/'HISTORICAL_UNKNOWN_HASHES.json'),max_calls=p['max_new_calls'],max_tokens=p['max_physical_tokens'])
    configure();os.environ['DEEPSEEK_MODEL']='deepseek-flash'
    with (out/'STARTED.json').open('x',encoding='utf-8') as h:json.dump(dict(pid=os.getpid(),started_unix=time.time()),h)
    gate=rt.StrictGate(out);gate.bank,_=recovery_cache(rt);predictions={};errors=[]
    def execute(row):
        folder=out/'cases'/row['case'];public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json');value={}
        for arm in ARMS:
            budget=CaseBudget(rt,gate)
            try:
                value[arm]=solve(folder/arm,row,public,seed,budget,arm=='full')
                value[arm]['charges']=budget.charges
                value[arm]['valid']=True
            except Exception as exc:
                value[arm]=dict(case=row['case'],decision=None,status='execution_failed',valid=False,
                                error_type=type(exc).__name__,charges=budget.charges)
                # Framework faults and provider uncertainty are not invitations to continue paying.
                gate.stop=True
            save(folder/arm/'PREDICTION.json',value[arm])
            if gate.stop:break
        save(folder/'PREDICTIONS.json',value)
        return value
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start_index in range(0,len(rows),4):
                if gate.stop:break
                batch=rows[start_index:start_index+4]
                futures=[pool.submit(execute,row) for row in batch]
                for row,future in zip(batch,futures,strict=True):predictions[row['case']]=future.result()
                save(out/'PROGRESS.json',dict(processed=len(predictions),scheduled=N,physical_calls=gate.calls,
                                             known_tokens=gate.tokens,stopped=gate.stop))
                print(json.dumps(load(out/'PROGRESS.json')),flush=True)
    except Exception as exc:
        gate.stop=True;errors.append(type(exc).__name__)
    finally:
        save(out/'PREDICTIONS.json',predictions)
        save(out/'FROZEN.json',{name:sha(out/name) for name in ('PROTOCOL.json','PREDICTIONS.json','SEED_MANIFEST.json')})
        save(out/'SUMMARY.json',dict(processed=len(predictions),scheduled=N,physical_calls=gate.calls,known_tokens=gate.tokens,
                                     unknown_reserved_tokens=gate.reserved,stopped=gate.stop,errors=errors,actual_cost_cny=None))
    print(json.dumps(load(out/'SUMMARY.json')),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','verify','preflight','live']);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    {'prepare':prepare,'verify':verify,'preflight':preflight,'live':live}[args.phase](args.out.resolve())
