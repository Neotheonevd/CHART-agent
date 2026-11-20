"""No-network request/wire audit, exact algorithm replay, then original-parser scoring."""
from collections import Counter
import contextlib
import importlib.util
import io
import tempfile
from study_flow import *


def audit(out):
    p,rows=verify(out);sealed=load(out/'FROZEN.json')
    for name,pin in sealed.items():assert sha(out/name)==pin
    summary=load(out/'SUMMARY.json');assert summary['processed']==N and not summary['stopped']
    predictions=load(out/'PREDICTIONS.json');assert set(predictions)=={r['case'] for r in rows}
    rt=build();requests={};origins={};logical=Counter();costs=Counter();prefix_equal=0
    def inspect(folder,visited=()):
        folder=folder.resolve();assert folder.is_relative_to(ROOT/'runs') and folder not in visited
        request=load(folder/'REQUEST.json');raw=load(folder/'RESULT.json')
        body,_=rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)
        key=digest(body)
        if (folder/'CACHE.json').exists():
            c=load(folder/'CACHE.json');assert c['request_hash']==key
            source=Path(c['reused_from']);source=source if source.is_absolute() else out/source
            original,tokens,origin=inspect(source,(*visited,folder))
            assert original==raw and tokens==c['logical_tokens']
        else:
            j=load(folder/'api.json');assert j['calls']==1 and len(j['receipts'])==1
            r=j['receipts'][0];assert r['status']=='COMPLETE' and not r.get('budget_overrun')
            assert r['request_hash']==key and r['parsed_response_hash']==digest(raw)
            wire_path=folder/r['wire_response_file'];assert sha(wire_path)==r['response_sha256']
            wire=load(wire_path);assert json.loads(wire['choices'][0]['message']['content'])==raw
            assert wire['usage']['total_tokens']==r['usage']['total_tokens']==j['used_tokens']
            assert not j['unknown_reserved_tokens']
            tokens=j['used_tokens'];origin=str(folder)
            origins[origin]=dict(request_hash=key,tokens=tokens,wire_sha256=r['response_sha256'])
        return raw,tokens,origin
    for row in rows:
        folder=out/'cases'/row['case'];arms=predictions[row['case']]
        assert set(arms)==set(ARMS) and all(v['valid'] for v in arms.values())
        assert arms['full']['detail']==arms['no_local_competition']['detail']
        assert arms['full']['state_flow']['independent_checks']==arms['no_local_competition']['state_flow']['independent_checks']
        for stage in ('before','judge'):
            a=folder/'full'/stage/'REQUEST.json';b=folder/'no_local_competition'/stage/'REQUEST.json'
            assert a.exists()==b.exists()
            if a.exists():assert load(a)==load(b);prefix_equal+=1
        for arm in ARMS:
            charges=arms[arm]['charges'];assert len(charges)<=3
            for charge in charges:
                current=folder/arm/charge['stage'];raw,tokens,origin=inspect(current)
                request=load(current/'REQUEST.json');assert request==load(current/'TERMINAL_REQUEST.json')
                assert raw==load(current/'TERMINAL_RESULT.json')
                key=digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])
                assert key==charge['request_hash'] and tokens==charge['logical_tokens']
                requests[str(current.relative_to(out))]=dict(request_hash=key,origin=origin,tokens=tokens)
                logical[arm]+=1;costs[arm]+=tokens
            assert costs[arm]>=0
    current_journals=[load(q) for q in out.rglob('api.json')]
    new_calls=sum(j['calls'] for j in current_journals);new_tokens=sum(j['used_tokens'] for j in current_journals)
    assert new_calls==summary['physical_calls'] and new_tokens==summary['known_tokens']
    assert all(r['status']=='COMPLETE' for j in current_journals for r in j['receipts'])
    assert len(origins)==new_calls+12 and sum(v['tokens'] for v in origins.values())==new_tokens+38978
    # Execute the unchanged collaborator method with only recorded responses.
    consumed=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        temp=Path(tmp)
        class Recorded:
            def generate(self,folder,request,output=2048):
                relative=folder.relative_to(temp);actual=out/relative
                assert canonical(request)==canonical(load(actual/'REQUEST.json'))
                assert output==2048
                consumed.append(str(relative));return load(actual/'RESULT.json')
        for row in rows:
            folder=out/'cases'/row['case'];public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json')
            for arm in ARMS:
                result=solve(temp/'cases'/row['case']/arm,row,public,seed,Recorded(),arm=='full')
                expected={k:v for k,v in predictions[row['case']][arm].items() if k not in ('charges','valid')}
                assert canonical(result)==canonical(expected),row['case']
    assert set(consumed)==set(requests) and len(consumed)==len(requests)
    seed_tokens=sum(v['logical_tokens'] for v in load(out/'SEED_MANIFEST.json').values())
    activity={a:dict(statuses=dict(Counter(v[a]['status'] for v in predictions.values())),
                     reader_statuses=dict(Counter(v[a]['detail'].get('reader_status','no_candidate') for v in predictions.values()))) for a in ARMS}
    report=dict(passed=True,n=N,all_cases_retained=True,exact_requests_checked=len(consumed),exact_case_arm_replays=64,
                shared_proposal_reader_requests_verified=prefix_equal,original_reader_and_sources_identical=True,
                actual_calls_current=new_calls,actual_tokens_current=new_tokens,prior_complete_calls=12,prior_complete_tokens=38978,
                actual_calls_combined=new_calls+12,actual_tokens_combined=new_tokens+38978,unknown_requests=0,
                actual_cost_cny=None,seed_calls_reused=32,seed_known_tokens=seed_tokens,
                logical_calls={a:logical[a]+32 for a in ARMS},logical_tokens={a:costs[a]+seed_tokens for a in ARMS},
                activity=activity,requests=requests,protocol_sha256=sha(out/'PROTOCOL.json'),prediction_sha256=sha(out/'PREDICTIONS.json'),
                no_api_in_audit=True,scope='Conditional new bootstrap and explicit fixed routes; not archived79/184 replication or RSI.')
    save(out/'OFFLINE_AUDIT.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('requests','activity')}))
    return report


def score(out):
    audited=load(out/'OFFLINE_AUDIT.json');assert audited['passed'] and sha(out/'PREDICTIONS.json')==audited['prediction_sha256']
    rows=load(out/'COHORT.json');p=load(out/'PREDICTIONS.json')
    scorer=Path(r'F:\projects\asi\datasets\Agents_Failure_Attribution\Automated_FA\evaluate.py')
    historical=load(SOURCE/'PROTOCOL.json')['code'];assert sha(scorer)==historical['evaluate.py']
    spec=importlib.util.spec_from_file_location('official_who_scorer',scorer);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    parsed={a:{} for a in (*ARMS,'seed')}
    for arm in parsed:
        for group in ('Algorithm-Generated','Hand-Crafted'):
            selected=[r for r in rows if r['group']==group];lines=[]
            for row in selected:
                decision=load(out/'cases'/row['case']/'SEED.json') if arm=='seed' else p[row['case']][arm]['decision']
                if decision:lines.append(f"Prediction for {row['filename']}:\nAgent Name: {decision['agent']}\nStep Number: {decision['step']}\n")
            target=out/f'OFFICIAL_EXPORT_{arm}_{group}.txt';target.write_text('\n'.join(lines),encoding='utf-8')
            with contextlib.redirect_stdout(io.StringIO()):read=module.read_predictions(str(target))
            for row in selected:parsed[arm][row['case']]=read.get(row['filename'],{})
    scored=[]
    for row in rows:
        assert sha(row['source'])==row['source_sha256']
        truth=load(row['source']) # No truth read before prediction seal and request replay.
        item=dict(case=row['case'],group=row['group'])
        for arm in parsed:
            decision=parsed[arm][row['case']];agent=decision.get('predicted_agent')==str(truth['mistake_agent']);step=decision.get('predicted_step')==str(truth['mistake_step'])
            item[arm]=dict(agent=agent,step=step,joint=agent and step,parsed=bool(decision))
        scored.append(item)
    def aggregate(items,arm):return dict(n=len(items),**{k:sum(r[arm][k] for r in items) for k in ('agent','step','joint','parsed')})
    summary={a:aggregate(scored,a) for a in parsed}
    paired={}
    for reference in ('seed','no_local_competition'):
        wins=[r['case'] for r in scored if r['full']['joint'] and not r[reference]['joint']]
        losses=[r['case'] for r in scored if r[reference]['joint'] and not r['full']['joint']]
        paired[reference]=dict(improved=len(wins),worsened=len(losses),unchanged=N-len(wins)-len(losses),wins=wins,losses=losses)
    expand=paired['seed']['improved']>0 and paired['seed']['worsened']==0 and paired['no_local_competition']['worsened']==0
    result=dict(n=N,scores=summary,groups={g:{a:aggregate([r for r in scored if r['group']==g],a) for a in parsed} for g in ('Algorithm-Generated','Hand-Crafted')},
                paired=paired,expand=expand,per_case=scored,original_scorer_sha256=sha(scorer),prediction_sha256=sha(out/'PREDICTIONS.json'),
                audit_sha256=sha(out/'OFFLINE_AUDIT.json'),scope='32 fixed previously development-exposed cases, source-based bootstrap, no historical79 reproduction, no unseen generalization or RSI claim.')
    save(out/'SCORES.json',result);save(ROOT/'reports/WHO_STATE_FLOW32_SCORES_20261117.json',result)
    print(json.dumps({k:result[k] for k in ('n','scores','paired','expand')}))


if __name__=='__main__':
    output=Path(sys.argv[1]).resolve();audit(output);score(output)
