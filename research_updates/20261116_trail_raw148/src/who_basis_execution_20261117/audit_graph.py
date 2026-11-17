"""Inspect actual wires/cache lineage, replay frozen algorithms, then score."""
from study_graph import *
from collections import Counter
from contextlib import ExitStack,redirect_stdout
import importlib.util
import io
import socket
import tempfile

def audit(out):
    p,rows,bank,manifest=verify(out);summary=load(out/'SUMMARY.json')
    assert summary['processed']==184 and not summary['stopped'] and summary['unknown_reserved_tokens']==0
    for name,pin in load(out/'FROZEN.json').items():assert sha(out/name)==pin
    predictions=load(out/'PREDICTIONS.json');assert set(predictions)=={r['case'] for r in rows}
    rt=build();inspected={};origins={};requests={};consumed=[];logical=Counter();costs=Counter();graphs={a:Counter() for a in ARMS}
    def inspect(folder,seen=()):
        folder=folder.resolve();assert folder.is_relative_to(ROOT/'runs') and folder not in seen
        if folder in inspected:return inspected[folder]
        req=load(folder/'REQUEST.json');body,reserved=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(req);key=digest(body)
        raw=load(folder/'RESULT.json') if (folder/'RESULT.json').exists() else None
        if (folder/'CACHE.json').exists():
            c=load(folder/'CACHE.json');assert c['request_hash']==key
            source=Path(c['reused_from']);source=source if source.is_absolute() else out/source
            assert request_hash(rt,load(source/'REQUEST.json'))==key
            original,tokens,origin=inspect(source,(*seen,folder));assert original==raw and tokens==c['logical_tokens']
        else:
            journal=load(folder/'api.json');assert journal['calls']==len(journal['receipts'])==1 and not journal['unknown_reserved_tokens']
            receipt=journal['receipts'][0];assert receipt['status']=='COMPLETE' and not receipt.get('budget_overrun')
            assert receipt['request_hash']==key and receipt['reserved_tokens']==reserved
            wire=folder/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256'];response=load(wire)
            assert response['usage']==receipt['usage'] and response['model']=='deepseek-flash'
            if raw is not None:assert json.loads(response['choices'][0]['message']['content'])==raw and digest(raw)==receipt['parsed_response_hash']
            else:
                assert receipt.get('output_valid') is False
                try:json.loads(response['choices'][0]['message']['content'])
                except json.JSONDecodeError:pass
                else:raise AssertionError('Expected malformed completed output')
            tokens=receipt['usage']['total_tokens'];assert tokens==journal['used_tokens'];origin=folder
            origins[str(folder)]={'key':key,'tokens':tokens,'response_sha256':receipt['response_sha256']}
        inspected[folder]=(raw,tokens,Path(origin));return inspected[folder]
    for row in rows:
        case=row['case'];assert set(predictions[case])==set(ARMS)
        for arm in ARMS:
            value=predictions[case][arm]
            if row['invalid_frozen_seed']:
                assert value['status']=='frozen_invalid_seed' and value['decision'] is None and not value['charges'];continue
            assert value['valid'] or value['status']=='completed_invalid'
            assert len(value['charges'])<=3
            for charge in value['charges']:
                folder=out/'cases'/case/arm/charge['stage'];raw,tokens,origin=inspect(folder)
                request=load(folder/'REQUEST.json');key=request_hash(rt,request);slot=case+'/'+arm+'/'+charge['stage']
                assert key==charge['request_hash'] and tokens==charge['logical_tokens']
                assert request==load(folder/'TERMINAL_REQUEST.json')
                if raw is not None:assert raw==load(folder/'TERMINAL_RESULT.json')
                mode=dispatch_mode(rt,folder,request,manifest)
                if origin.is_relative_to(out):assert mode=='candidate' and (case+'/'+arm) in manifest['new_reader_slots']
                requests[slot]={'request_hash':key,'origin':str(origin),'tokens':tokens};logical[arm]+=1;costs[arm]+=tokens
                if charge['stage']=='after' and arm.endswith('_graph'):
                    receipt=json.loads(request['messages'][1]['content']).get('reader_receipt') or {}
                    graph=receipt.get('basis_graph') or {}
                    graphs[arm][str(graph.get('status','not_applicable_or_no_verified_receipt'))+':'+str(graph.get('handoff'))]+=1
            assert sum(c['logical_tokens'] for c in value['charges'])<=200000
    new={path:value for path,value in origins.items() if Path(path).is_relative_to(out)}
    assert len(new)==summary['new_calls']<=p['max_new_calls']
    assert sum(v['tokens'] for v in new.values())==summary['new_tokens']<=p['max_new_tokens']
    journals=[load(q) for q in out.rglob('api.json')]
    assert sum(j['calls'] for j in journals)==len(new) and all(not j['unknown_reserved_tokens'] for j in journals)
    class Recorded:
        def generate(self,folder,request,output=2048):
            slot='/'.join(folder.parts[-3:]);actual=out/'cases'/Path(slot)
            assert output==2048 and load(actual/'REQUEST.json')==request;consumed.append(slot)
            if not (actual/'RESULT.json').exists():raise KnownInvalid()
            return load(actual/'RESULT.json')
    old=load(PARENT/'PREDICTIONS.json');unchanged=Counter()
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as name,ExitStack() as guard:
        temp=Path(name).resolve();assert temp.is_relative_to(ROOT/'runs')
        for target in ('connect','connect_ex'):guard.enter_context(patch.object(socket.socket,target,side_effect=AssertionError('Audit is offline')))
        for row in rows:
            folder=out/'cases'/row['case']
            for arm,(parent,graph) in ARMS.items():
                expected=predictions[row['case']][arm]
                if not row['invalid_frozen_seed']:
                    try:result=solve_variant(temp/row['case']/arm,row,load(folder/'PUBLIC.json'),load(folder/'SEED.json'),Recorded(),arm)
                    except KnownInvalid:assert expected['status']=='completed_invalid' and expected['decision'] is None
                    else:assert canonical(result)==canonical(comparable_result(expected)),(row['case'],arm)
                if not graph or row['case']+'/'+arm not in manifest['new_reader_slots']:
                    assert canonical(comparable_result(expected))==canonical(comparable_result(old[row['case']][parent]));unchanged[arm]+=1
    assert len(consumed)==len(set(consumed))==len(requests) and set(consumed)==set(requests)
    seed_tokens=sum(x['logical_tokens'] for x in load(out/'SEED_MANIFEST.json').values())
    report=dict(passed=True,n=184,arms=list(ARMS),exact_case_arm_replays=732,invalid_seed_retained_perarm=1,
        exact_request_replays=len(consumed),all_original_parent_outcomes_reproduced=True,unchanged_cases=dict(unchanged),graph_activity={a:dict(v) for a,v in graphs.items()},
        new_calls=summary['new_calls'],new_tokens=summary['new_tokens'],unknown=0,actual_cost_cny=None,
        logical_calls={a:logical[a]+184 for a in ARMS},logical_tokens={a:costs[a]+seed_tokens for a in ARMS},seed_tokens_perarm=seed_tokens,
        unique_inherited_responses=len(origins)-len(new),requests=requests,new_request_proofs=new,
        protocol_sha256=sha(out/'PROTOCOL.json'),predictions_sha256=sha(out/'PREDICTIONS.json'),audit_code_sha256=sha(Path(__file__)),
        bounds='All184 publicly exposed development tasks. Both predeclared parents retained. Shared-response paths, not independent samples. Graph checks binding/type, not semantic truth.')
    save(out/'OFFLINE_AUDIT.json',report);print(json.dumps({k:v for k,v in report.items() if k not in ('requests','new_request_proofs')}))

def score(out):
    a=load(out/'OFFLINE_AUDIT.json');assert a['passed'] and a['predictions_sha256']==sha(out/'PREDICTIONS.json')
    rows=load(out/'COHORT.json');pred=load(out/'PREDICTIONS.json');scorer=Path(r'F:\projects\asi\datasets\Agents_Failure_Attribution\Automated_FA\evaluate.py')
    seed_protocol=load(ROOT/'runs/who_structured_full184_20261116_01/PROTOCOL.json');assert sha(scorer)==seed_protocol['code']['evaluate.py']
    spec=importlib.util.spec_from_file_location('official_who_scorer',scorer);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    parsed={arm:{} for arm in ARMS}
    for arm in ARMS:
        for group in ('Algorithm-Generated','Hand-Crafted'):
            selected=[r for r in rows if r['group']==group];lines=[]
            for row in selected:
                d=pred[row['case']][arm]['decision']
                if d:lines.append(f"Prediction for {row['filename']}:\nAgent Name: {d['agent']}\nStep Number: {d['step']}\n")
            file=out/f'OFFICIAL_EXPORT_{arm}_{group}.txt';file.write_text('\n'.join(lines),encoding='utf-8')
            with redirect_stdout(io.StringIO()):values=mod.read_predictions(str(file))
            for row in selected:parsed[arm][row['case']]=values.get(row['filename'],{})
    results=[]
    for row in rows:
        assert sha(row['source'])==row['source_sha256'];truth=load(row['source']);item={'case':row['case'],'group':row['group']}
        for arm in ARMS:
            d=parsed[arm][row['case']];agent=d.get('predicted_agent')==str(truth['mistake_agent']);step=d.get('predicted_step')==str(truth['mistake_step'])
            item[arm]={'agent':agent,'step':step,'joint':agent and step,'parsed':bool(d)}
        results.append(item)
    totals={arm:{k:sum(r[arm][k] for r in results) for k in ('agent','step','joint','parsed')} for arm in ARMS};pairs={}
    for stem in ('route','coverage'):
        parent=stem+'_parent';child=stem+'_graph'
        wins=[r['case'] for r in results if r[child]['joint'] and not r[parent]['joint']]
        losses=[r['case'] for r in results if r[parent]['joint'] and not r[child]['joint']]
        pairs[stem]={'wins':wins,'losses':losses,'ties':184-len(wins)-len(losses)};assert totals[parent]['joint']==72
    result={'n':184,'scores':totals,'paired':pairs,'per_case':results,'scorer_sha256':sha(scorer),'audit_sha256':sha(out/'OFFLINE_AUDIT.json'),
            'interpretation':'Both full parent-relative changes reported. No hidden-test/generalization, stable-gain, historical79 replication or new-RSI claim.'}
    save(out/'SCORES.json',result);save(ROOT/'reports/WHO_BASIS_GRAPH184_SCORES_20261117.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='per_case'}))

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve();audit(out);score(out)
