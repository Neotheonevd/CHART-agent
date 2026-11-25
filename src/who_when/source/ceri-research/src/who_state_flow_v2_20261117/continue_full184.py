"""Unchanged state-flow expansion after the predeclared32 gate passed."""
import tempfile
from study_flow import *

PILOT=ROOT/'runs/who_state_flow_dev32_20261117_03'
TOTAL=184
PARTIAL=ROOT/'runs/who_state_flow_full184_20261117_01'


def install_bank(gate,bank):
    gate.bank={k:v for k,v in bank.items() if v[0] is not None}
    gate.invalid_bank={k:(v[1],v[2]) for k,v in bank.items() if v[0] is None}


def complete_invalid(folder):
    if (folder/'CACHE.json').exists():
        return bool(load(folder/'CACHE.json').get('known_invalid_complete_output'))
    if not (folder/'api.json').exists():return False
    receipts=load(folder/'api.json').get('receipts',[])
    return len(receipts)==1 and receipts[0]['status']=='COMPLETE' and receipts[0].get('output_valid') is False and not receipts[0].get('budget_overrun')


def incumbent_proof(folder):
    prediction=load(folder/'PREDICTION.json')
    if not prediction.get('completed_invalid'):return seed_receipt(folder)
    assert not prediction['parsed'] and not (folder/'RESULT.json').exists()
    journal=load(folder/'api.json');assert journal['calls']==1 and len(journal['receipts'])==1
    r=journal['receipts'][0];assert r['status']=='COMPLETE' and r.get('output_valid') is False
    assert r['request_hash']==prediction['request_hash'] and not r.get('budget_overrun')
    body,_=build().HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=1024)).prepare(load(folder/'REQUEST.json'))
    body.pop('temperature',None);assert digest(body)==r['request_hash']
    wire=folder/r['wire_response_file'];assert sha(wire)==r['response_sha256']
    assert load(wire)['usage']['total_tokens']==r['usage']['total_tokens']
    return dict(completed_invalid=True,journal=str(folder/'api.json'),journal_sha256=sha(folder/'api.json'),
                request_sha256=sha(folder/'REQUEST.json'),wire_sha256=sha(wire),logical_tokens=r['usage']['total_tokens'],
                note='Frozen COMPLETE length-truncated invalid seed. Retain unresolved in both arms and denominator; no resend or invented incumbent.')


def pilot_cache():
    audit=load(PILOT/'OFFLINE_AUDIT.json');score=load(PILOT/'SCORES.json')
    assert audit['passed'] and score['expand'] and score['audit_sha256']==sha(PILOT/'OFFLINE_AUDIT.json')
    for name,pin in load(PILOT/'FROZEN.json').items():assert sha(PILOT/name)==pin
    rt=build();bank={};manifest={}
    for item in audit['requests'].values():
        folder=Path(item['origin']);request=load(folder/'REQUEST.json');result=load(folder/'RESULT.json')
        receipt=load(folder/'api.json')['receipts'];assert len(receipt)==1
        r=receipt[0];body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)
        assert r['status']=='COMPLETE' and digest(body)==r['request_hash']==item['request_hash']
        assert not r.get('budget_overrun') and digest(result)==r['parsed_response_hash']
        wire_path=folder/r['wire_response_file'];assert sha(wire_path)==r['response_sha256']
        wire=load(wire_path);assert json.loads(wire['choices'][0]['message']['content'])==result
        assert wire['usage']['total_tokens']==r['usage']['total_tokens']==item['tokens']
        key=r['request_hash'];bank[key]=(result,item['tokens'],str(folder))
        manifest[key]=dict(origin=str(folder),tokens=item['tokens'],request_sha256=sha(folder/'REQUEST.json'),
                           result_sha256=sha(folder/'RESULT.json'),journal_sha256=sha(folder/'api.json'),wire_sha256=sha(wire_path))
    assert len(bank)==119 and sum(v[1] for v in bank.values())==457431
    for name,pin in load(PARTIAL/'FROZEN.json').items():assert sha(PARTIAL/name)==pin
    for file in sorted(PARTIAL.rglob('api.json')):
        for r in load(file).get('receipts',[]):
            folder=file.parent;request=load(folder/'REQUEST.json')
            body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)
            assert r['status']=='COMPLETE' and not r.get('budget_overrun') and digest(body)==r['request_hash']
            wire_path=folder/r['wire_response_file'];assert sha(wire_path)==r['response_sha256']
            wire=load(wire_path);assert wire['usage']['total_tokens']==r['usage']['total_tokens']
            if r.get('output_valid') is False:
                assert not (folder/'RESULT.json').exists()
                try:json.loads(wire['choices'][0]['message']['content'])
                except json.JSONDecodeError:raw=None
                else:raise AssertionError('Invalid response was unexpectedly parseable')
            else:
                raw=load(folder/'RESULT.json');assert digest(raw)==r['parsed_response_hash']
                assert json.loads(wire['choices'][0]['message']['content'])==raw
            key=r['request_hash'];assert key not in bank
            bank[key]=(raw,r['usage']['total_tokens'],str(folder))
            manifest[key]=dict(origin=str(folder),tokens=r['usage']['total_tokens'],request_sha256=sha(folder/'REQUEST.json'),
                               result_sha256=sha(folder/'RESULT.json') if raw is not None else None,
                               journal_sha256=sha(file),wire_sha256=sha(wire_path),completed_invalid=raw is None)
    assert len(bank)==141 and sum(v[1] for v in bank.values())==524802
    return bank,manifest


def prepare_full(out):
    assert out.resolve().is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    pilot_protocol,_=verify(PILOT);bank,cache=pilot_cache();save(out/'PILOT_CACHE.json',cache)
    rows=copy.deepcopy(load(SOURCE/'COHORT.json'));assert len(rows)==TOTAL
    pilot_ids={r['case'] for r in load(PILOT/'COHORT.json')};manifest={};invalid=[]
    for row in rows:
        old=SOURCE/row['case'];folder=out/'cases'/row['case'];folder.mkdir(parents=True)
        assert sha(old/'PUBLIC.json')==row['public_sha256'];public=load(old/'PUBLIC.json');proof=incumbent_proof(old)
        seed={} if proof.get('completed_invalid') else load(old/'RESULT.json')
        if seed:bootstrap(row['case'],public,seed)
        else:invalid.append(row['case'])
        save(folder/'PUBLIC.json',public);save(folder/'SEED.json',seed)
        row.update(public_sha256=sha(folder/'PUBLIC.json'),seed_sha256=sha(folder/'SEED.json'),pilot_reuse=row['case'] in pilot_ids,
                   invalid_frozen_seed=not bool(seed))
        manifest[row['case']]=proof
    assert len(invalid)==1 and all(not r['pilot_reuse'] for r in rows if r['invalid_frozen_seed'])
    save(out/'COHORT.json',rows);save(out/'SEED_MANIFEST.json',manifest)
    unknown=set(load(PILOT/'HISTORICAL_UNKNOWN_HASHES.json'))
    save(out/'HISTORICAL_UNKNOWN_HASHES.json',sorted(unknown))
    pins={**pilot_protocol['code'],Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))}
    for rel,pin in pins.items():
        assert sha(ROOT/rel)==pin;dest=out/'code_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/rel).read_bytes())
    protocol={**pilot_protocol,'n':TOTAL,'scope':'Same frozen state-flow method expanded to exposed official184 after the predefined pilot gate. Own numbered JSON seed; not archived79 reproduction.',
        'code':pins,'cohort_sha256':sha(out/'COHORT.json'),'seed_manifest_sha256':sha(out/'SEED_MANIFEST.json'),
        'pilot_cache_sha256':sha(out/'PILOT_CACHE.json'),'unknown_sha256':sha(out/'HISTORICAL_UNKNOWN_HASHES.json'),
        'pilot':str(PILOT),'pilot_audit_sha256':sha(PILOT/'OFFLINE_AUDIT.json'),'pilot_score_sha256':sha(PILOT/'SCORES.json'),
        'max_new_calls':582,'max_physical_tokens':60400000-67371,'frozen_invalid_seed_cases':invalid,
        'cohort':'All184 original rows;32 prior pilot cases exactly replayed;152 remaining exposed cases, one invalid seed retained unresolved.',
        'recovery':{'source':str(PILOT),'partial':str(PARTIAL),'prior_calls':141,'prior_known_tokens':524802,
                    'completed_invalid':1,'rule':'Reuse all COMPLETE requests, including the invalid Reader as failure. No retry; resume only unsent bodies in a separate batch.'},
        'completed_invalid_policy':'A COMPLETE unparseable response ends that case-arm as a miss, is reused as the same failure in its paired arm, and never retried. Other independent cases proceed. UNKNOWN/rejected/overrun/I/O still stops the batch.',
        'fixed_method':'No new prompt, route, source access, or host gate changes following pilot labels. Original full/off StateFlowCase functions retained.',
        'missing_seed_policy':'Cannot execute source comparison without a frozen incumbent. COMPLETE invalid seed is a miss in all arms; retain denominator, do not retry.',
        'expansion':'Completed all184; use remaining152 separately. Do not promote if new correct cases are offset by losses. No further automatic batch implied.'}
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',{'sha256':sha(out/'PROTOCOL.json')})
    print(json.dumps(dict(prepared=TOTAL,reused_pilot_cases=32,reused_prior_calls=141,invalid_response_retained=1,invalid_seed_retained=1,max_new_calls=582)))


def verify_full(out):
    p=load(out/'PROTOCOL.json');assert sha(out/'PROTOCOL.json')==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    for name,key in [('COHORT.json','cohort_sha256'),('SEED_MANIFEST.json','seed_manifest_sha256'),('PILOT_CACHE.json','pilot_cache_sha256'),('HISTORICAL_UNKNOWN_HASHES.json','unknown_sha256')]:assert sha(out/name)==p[key]
    assert sha(PILOT/'OFFLINE_AUDIT.json')==p['pilot_audit_sha256'] and sha(PILOT/'SCORES.json')==p['pilot_score_sha256']
    bank,cache=pilot_cache();assert cache==load(out/'PILOT_CACHE.json')
    rows=load(out/'COHORT.json');manifest=load(out/'SEED_MANIFEST.json')
    for r in rows:
        f=out/'cases'/r['case'];assert sha(f/'PUBLIC.json')==r['public_sha256'] and sha(f/'SEED.json')==r['seed_sha256']
        assert incumbent_proof(SOURCE/r['case'])==manifest[r['case']]
    return p,rows,bank


def preflight_full(out):
    p,rows,bank=verify_full(out);rt=build();expected=load(PILOT/'PREDICTIONS.json');n=0
    def forbidden(self,request):raise AssertionError('No network in full184 preflight')
    rt.HTTPDiagnosisProvider.generate=forbidden
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        gate=rt.StrictGate(Path(tmp));install_bank(gate,bank)
        for row in rows:
            if not row['pilot_reuse']:continue
            f=out/'cases'/row['case']
            for arm in ARMS:
                budget=CaseBudget(rt,gate);result=solve(Path(tmp)/row['case']/arm,row,load(f/'PUBLIC.json'),load(f/'SEED.json'),budget,arm=='full')
                old={k:v for k,v in expected[row['case']][arm].items() if k not in ('charges','valid')}
                assert canonical(result)==canonical(old);n+=len(budget.charges)
        assert gate.calls==0 and n==180
        prior=load(PARTIAL/'PREDICTIONS.json');partial_count=0
        for row in rows:
            if row['case'] not in prior:continue
            f=out/'cases'/row['case']
            for arm,result in prior[row['case']].items():
                if not result['valid']:continue
                budget=CaseBudget(rt,gate);actual=solve(Path(tmp)/'partial'/row['case']/arm,row,load(f/'PUBLIC.json'),load(f/'SEED.json'),budget,arm=='full')
                old={k:v for k,v in result.items() if k not in ('charges','valid')}
                assert canonical(actual)==canonical(old);partial_count+=1
        invalid_key=next(k for k,v in bank.items() if v[0] is None)
        origin=Path(bank[invalid_key][2]);request=load(origin/'REQUEST.json');folder=Path(tmp)/'invalid-cache'
        try:CaseBudget(rt,gate).generate(folder,request)
        except ValueError:assert complete_invalid(folder)
        else:raise AssertionError('Invalid COMPLETE cache must remain a failure')
        assert gate.calls==0
    save(out/'PREFLIGHT.json',dict(passed=True,exact_pilot_requests=180,exact_pilot_case_arms=64,model_calls=0,
                                  exact_completed_partial_case_arms=partial_count,invalid_complete_reuse_verified=True,
                                  all184_public_inputs_verified=True,invalid_seed_retained=True))
    print(json.dumps(load(out/'PREFLIGHT.json')))


def live_full(out):
    p,rows,bank=verify_full(out);assert load(out/'PREFLIGHT.json')['passed']
    assert not (out/'STARTED.json').exists(),'Never restart a started batch'
    rt=build(load(out/'HISTORICAL_UNKNOWN_HASHES.json'),max_calls=p['max_new_calls'],max_tokens=p['max_physical_tokens'])
    configure();os.environ['DEEPSEEK_MODEL']='deepseek-flash'
    with (out/'STARTED.json').open('x',encoding='utf-8') as h:json.dump(dict(pid=os.getpid(),started_unix=time.time()),h)
    gate=rt.StrictGate(out);install_bank(gate,bank);predictions={};errors=[]
    def execute(row):
        f=out/'cases'/row['case'];public=load(f/'PUBLIC.json');seed=load(f/'SEED.json');value={}
        for arm in ARMS:
            budget=CaseBudget(rt,gate)
            if row['invalid_frozen_seed']:
                value[arm]=dict(case=row['case'],decision=None,status='frozen_invalid_seed',valid=True,charges=[])
            else:
                try:
                    value[arm]=solve(f/arm,row,public,seed,budget,arm=='full');value[arm].update(valid=True,charges=budget.charges)
                except Exception as exc:
                    last=budget.charges[-1]['stage'] if budget.charges else None
                    invalid=bool(last and complete_invalid(f/arm/last))
                    value[arm]=dict(case=row['case'],decision=None,status='completed_invalid' if invalid else 'execution_failed',
                                    valid=False,error_type=type(exc).__name__,charges=budget.charges)
                    if not invalid:gate.stop=True
            save(f/arm/'PREDICTION.json',value[arm])
            if gate.stop:break
        save(f/'PREDICTIONS.json',value);return value
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            for start_index in range(0,len(rows),4):
                if gate.stop:break
                batch=rows[start_index:start_index+4];futures=[pool.submit(execute,row) for row in batch]
                for row,future in zip(batch,futures,strict=True):predictions[row['case']]=future.result()
                save(out/'PROGRESS.json',dict(processed=len(predictions),scheduled=TOTAL,physical_calls=gate.calls,known_tokens=gate.tokens,stopped=gate.stop))
                print(json.dumps(load(out/'PROGRESS.json')),flush=True)
    except Exception as exc:gate.stop=True;errors.append(type(exc).__name__)
    finally:
        save(out/'PREDICTIONS.json',predictions)
        save(out/'FROZEN.json',{name:sha(out/name) for name in ('PROTOCOL.json','PREDICTIONS.json','SEED_MANIFEST.json')})
        save(out/'SUMMARY.json',dict(processed=len(predictions),scheduled=TOTAL,physical_calls=gate.calls,known_tokens=gate.tokens,
                                     unknown_reserved_tokens=gate.reserved,stopped=gate.stop,errors=errors,actual_cost_cny=None))
    print(json.dumps(load(out/'SUMMARY.json')),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','verify','preflight','live']);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();{'prepare':prepare_full,'verify':verify_full,'preflight':preflight_full,'live':live_full}[args.phase](args.out.resolve())
