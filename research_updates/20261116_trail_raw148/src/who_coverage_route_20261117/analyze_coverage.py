"""No-network request/wire audit, exact algorithm replay, then original-parser scoring."""
from collections import Counter
import contextlib
import importlib.util
import io
import tempfile
from study_coverage import *
N=184


def audit(out):
    p,rows,_,manifest=verify(out);sealed=load(out/'FROZEN.json')
    for name,pin in sealed.items():assert sha(out/name)==pin
    summary=load(out/'SUMMARY.json');assert summary['processed']==N and not summary['stopped']
    predictions=load(out/'PREDICTIONS.json');assert set(predictions)=={r['case'] for r in rows}
    rt=build();requests={};origins={};logical=Counter();costs=Counter();prefix_equal=0;changed=0;retained=0
    def inspect(folder,visited=()):
        folder=folder.resolve();assert folder.is_relative_to(ROOT/'runs') and folder not in visited
        request=load(folder/'REQUEST.json');raw=load(folder/'RESULT.json') if (folder/'RESULT.json').exists() else None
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
            assert r['request_hash']==key
            if raw is not None:assert r['parsed_response_hash']==digest(raw)
            else:assert r.get('output_valid') is False
            wire_path=folder/r['wire_response_file'];assert sha(wire_path)==r['response_sha256']
            wire=load(wire_path)
            if raw is not None:assert json.loads(wire['choices'][0]['message']['content'])==raw
            else:
                try:json.loads(wire['choices'][0]['message']['content'])
                except json.JSONDecodeError:pass
                else:raise AssertionError('Expected COMPLETE invalid response')
            assert wire['usage']['total_tokens']==r['usage']['total_tokens']==j['used_tokens']
            assert not j['unknown_reserved_tokens']
            tokens=j['used_tokens'];origin=str(folder)
            origins[origin]=dict(request_hash=key,tokens=tokens,wire_sha256=r['response_sha256'])
        return raw,tokens,origin
    for row in rows:
        folder=out/'cases'/row['case'];arms=predictions[row['case']]
        assert set(arms)==set(ARMS) and all(v['valid'] or v['status']=='completed_invalid' for v in arms.values())
        if row['invalid_frozen_seed']:
            assert all(v['status']=='frozen_invalid_seed' and v['decision'] is None and not v['charges'] for v in arms.values())
            continue
        if all(v['valid'] for v in arms.values()):
            route=load(folder/'coverage/ROUTE.json');control_route=load(folder/'route_off/ROUTE.json')
            assert route==control_route
            if route:
                assert route['host_window_previews']<=7
                assert arms['route_off']['detail']['dispatch']['actions']==route['old_plan']
                assert arms['coverage']['detail']['dispatch']['actions']==route['plan']
                if route['changed']:
                    changed+=1
                    public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json')
                    _,history,packet,_=bootstrap(row['case'],public,seed)
                    available=[*common_sources(history,packet).values(),*arms['coverage']['detail']['reads']]
                    assert all(r.get('status')!='read' or covered(r,available) for r in arms['route_off']['detail']['reads'])
                    retained+=1
        for stage in ('before',):
            a=folder/'coverage'/stage/'REQUEST.json';b=folder/'route_off'/stage/'REQUEST.json'
            assert a.exists()==b.exists()
            if a.exists():assert load(a)==load(b);prefix_equal+=1
        for arm in ARMS:
            charges=arms[arm]['charges'];assert len(charges)<=3
            for charge in charges:
                current=folder/arm/charge['stage'];raw,tokens,origin=inspect(current)
                request=load(current/'REQUEST.json');assert request==load(current/'TERMINAL_REQUEST.json')
                if raw is not None:assert raw==load(current/'TERMINAL_RESULT.json')
                else:assert not (current/'TERMINAL_RESULT.json').exists()
                key=digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])
                assert key==charge['request_hash'] and tokens==charge['logical_tokens']
                mode=dispatch_mode(row['case'],arm,charge['stage'],key,manifest)
                if mode=='new':assert arm=='coverage' and row['case'] in p['eligible_cases']
                requests[str(current.relative_to(out))]=dict(request_hash=key,origin=origin,tokens=tokens)
                logical[arm]+=1;costs[arm]+=tokens
            assert costs[arm]>=0
    current_journals=[load(q) for q in out.rglob('api.json')]
    new_calls=sum(j['calls'] for j in current_journals);new_tokens=sum(j['used_tokens'] for j in current_journals)
    assert new_calls==summary['physical_calls'] and new_tokens==summary['known_tokens']
    assert all(r['status']=='COMPLETE' for j in current_journals for r in j['receipts'])
    assert new_calls<=p['max_new_calls']
    new_origins={k:v for k,v in origins.items() if Path(k).is_relative_to(out)}
    old_origins={k:v for k,v in origins.items() if k not in new_origins}
    assert len(new_origins)==new_calls and sum(v['tokens'] for v in new_origins.values())==new_tokens
    assert len(old_origins)==len(manifest['entries'])
    # Execute the unchanged collaborator method with only recorded responses.
    consumed=[]
    with tempfile.TemporaryDirectory(dir=ROOT/'runs') as tmp:
        temp=Path(tmp)
        class CompletedInvalid(Exception):pass
        class Recorded:
            def generate(self,folder,request,output=2048):
                relative=folder.relative_to(temp);actual=out/relative
                assert canonical(request)==canonical(load(actual/'REQUEST.json'))
                assert output==2048
                consumed.append(str(relative))
                if not (actual/'RESULT.json').exists():raise CompletedInvalid()
                return load(actual/'RESULT.json')
        for row in rows:
            if row['invalid_frozen_seed']:continue
            folder=out/'cases'/row['case'];public=load(folder/'PUBLIC.json');seed=load(folder/'SEED.json')
            for arm in ARMS:
                expected={k:v for k,v in predictions[row['case']][arm].items() if k not in ('charges','valid')}
                try:result=solve_route(temp/'cases'/row['case']/arm,row,public,seed,Recorded(),arm=='coverage')
                except CompletedInvalid:
                    assert expected['status']=='completed_invalid' and expected['decision'] is None
                else:assert canonical(result)==canonical(expected),row['case']
    assert set(consumed)==set(requests) and len(consumed)==len(requests)
    seed_tokens=sum(v['logical_tokens'] for v in load(out/'SEED_MANIFEST.json').values())
    activity={a:dict(statuses=dict(Counter(v[a]['status'] for v in predictions.values())),
                     reader_statuses=dict(Counter(v[a].get('detail',{}).get('reader_status','no_candidate_or_invalid_seed') for v in predictions.values()))) for a in ARMS}
    # Removal control reproduces all original full-method outcomes.
    old=load(PARENT/'PREDICTIONS.json')
    for name,prior in old.items():
        take=lambda v:{k:x for k,x in v.items() if k not in ('charges','error_type')}
        assert canonical(take(prior['full']))==canonical(take(predictions[name]['route_off']))
        if name not in p['eligible_cases']:
            a=take(predictions[name]['coverage']);b=take(predictions[name]['route_off'])
            a.pop('policy_hash',None);b.pop('policy_hash',None)
            assert canonical(a)==canonical(b)
    report=dict(passed=True,n=N,all_cases_retained=True,exact_requests_checked=len(consumed),exact_case_arm_replays=366,
                invalid_seed_retained=1,all184_removal_control_outcomes_equal_parent=True,unchanged_cases_equal_parent=179,
                shared_proposal_requests_verified=prefix_equal,route_changed_cases=changed,all_prior_directed_evidence_retained_cases=retained,
                actual_new_calls=new_calls,actual_new_tokens=new_tokens,unknown_requests=0,
                unique_frozen_prefix_responses=len(old_origins),unique_frozen_prefix_tokens=sum(v['tokens'] for v in old_origins.values()),
                invalid_response_arm_failures={a:sum(v[a]['status']=='completed_invalid' for v in predictions.values()) for a in ARMS},
                actual_cost_cny=None,seed_calls_reused=184,seed_known_tokens=seed_tokens,
                logical_calls={a:logical[a]+184 for a in ARMS},logical_tokens={a:costs[a]+seed_tokens for a in ARMS},
                activity=activity,requests=requests,protocol_sha256=sha(out/'PROTOCOL.json'),prediction_sha256=sha(out/'PREDICTIONS.json'),
                no_api_in_audit=True,scope='Conditional two-window coverage-route change on exposed184. No historical79 replication, independent generalization or RSI.')
    save(out/'OFFLINE_AUDIT.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in ('requests','activity')}))
    return report


def score(out):
    audited=load(out/'OFFLINE_AUDIT.json');assert audited['passed'] and sha(out/'PREDICTIONS.json')==audited['prediction_sha256']
    rows=load(out/'COHORT.json');p=load(out/'PREDICTIONS.json')
    scorer=Path(r'F:\projects\asi\datasets\Agents_Failure_Attribution\Automated_FA\evaluate.py')
    historical=load(SEEDS/'PROTOCOL.json')['code'];assert sha(scorer)==historical['evaluate.py']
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
    for reference in ('seed','route_off'):
        wins=[r['case'] for r in scored if r['coverage']['joint'] and not r[reference]['joint']]
        losses=[r['case'] for r in scored if r[reference]['joint'] and not r['coverage']['joint']]
        paired[reference]=dict(improved=len(wins),worsened=len(losses),unchanged=N-len(wins)-len(losses),wins=wins,losses=losses)
    keep=paired['route_off']['improved']>0 and paired['route_off']['worsened']==0
    eligible=set(load(out/'PROTOCOL.json')['eligible_cases'])
    splits={name:{a:aggregate([r for r in scored if (r['case'] in eligible)==changed],a) for a in parsed}
            for name,changed in [('changed_route5',True),('unchanged179',False)]}
    result=dict(n=N,scores=summary,groups={g:{a:aggregate([r for r in scored if r['group']==g],a) for a in parsed} for g in ('Algorithm-Generated','Hand-Crafted')},
                paired=paired,retain_as_reference=keep,splits=splits,per_case=scored,original_scorer_sha256=sha(scorer),prediction_sha256=sha(out/'PREDICTIONS.json'),
                audit_sha256=sha(out/'OFFLINE_AUDIT.json'),scope='All184 previously exposed cases;5 route changes selected only by input coverage. Frozen proposals and same two-window budget; no unseen generalization or RSI claim.')
    save(out/'SCORES.json',result);save(ROOT/'reports/WHO_COVERAGE184_SCORES_20261117.json',result)
    print(json.dumps({k:result[k] for k in ('n','scores','paired','splits','retain_as_reference')}))


if __name__=='__main__':
    output=Path(sys.argv[1]).resolve();audit(output);score(output)
