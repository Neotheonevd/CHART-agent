"""Offline original-native replay, transport audit and subject-level checks."""
from study_resolver import *
sys.path.insert(0,str(TASK.parent/'tau2_probe_repair_20261117'))
from audit_probe import action_check
from collections import Counter


def audit(out):
    p,rows=verify(out);s=load(out/'SUMMARY.json');seal=load(out/'BRANCHES_FROZEN.json')
    assert s['error'] is None and s['scheduled']==s['scored']==s['processed']==8
    assert seal['sha256']==digest(seal['branches']) and seal['branches']==s['branches']
    details=[];ids=[];tokens=0;roles=Counter()
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network in audit')))
        for row in rows:
            folder=out/row['case'];safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));plan=load(folder/'PLAN.json')
            history=safe.initial_state.message_history;expected=inference_task(task);expected.initial_state.message_history=history;assert safe==expected
            assert [m.model_dump(mode='json') for m in history]==load(folder/'PREFIX.json')
            assert plan==load(PARENT/row['case']/'flat_facts/PLAN.json')
            pf=preflight(safe,plan);stored=load(folder/'READ_ONLY_PREFLIGHT.json')
            for key in ('initial','scripted_native_reads','resolution','first_native_request','environment_unchanged'):assert pf[key]==stored[key]
            assert row['activated']==pf['initial']['trigger']
            for arm in ARMS:
                enabled=arm=='line_resolver';fresh=enabled and row['activated']
                origin=folder/arm if fresh else PARENT/row['case']/'flat_facts'
                net=verify_network(origin/'network')
                if fresh:ids.extend(net['ids']);tokens+=net['tokens'];roles.update(net['roles'])
                for part in (origin/'network/calls').glob('call_*'):assert task.id not in canonical(load(part/'REQUEST.json')['messages'])
                frozen=load(origin/'TRAJECTORY_FROZEN.json');assert frozen['sha256']==digest(frozen['simulation'])
                sim=SimulationRun.model_validate(load(origin/'EVALUATED_SIMULATION.json'));raw=sim.model_dump(mode='json');raw['reward_info']=None;assert raw==frozen['simulation']
                assert [comparable(m) for m in sim.messages[:len(history)]]==[comparable(m) for m in history]
                exact=replay(origin,safe.model_copy(deep=True),task,plan,enabled,sim)
                if fresh:
                    first=load(sorted((origin/'network/calls').glob('call_*'))[0]/'REQUEST.json');assert first==pf['first_native_request']
                    assert exact['resolver_record']['resolution']==pf['resolution']
                    acquired=sim.messages[len(history):len(history)+len(stored['acquired_messages'])]
                    make=lambda m:N.messages.__dict__[{'assistant':'AssistantMessage','tool':'ToolMessage'}[m['role']]].model_validate(m)
                    assert [comparable(m) for m in acquired]==[comparable(make(m)) for m in stored['acquired_messages']]
                actions=action_check(folder/arm,task,history,sim)
                tool_calls=[tc for m in sim.messages[len(history):] if isinstance(m,(N.messages.AssistantMessage,N.messages.UserMessage)) and m.is_tool_call() for tc in m.tool_calls]
                subject_calls=[dict(name=tc.name,requestor=tc.requestor,arguments=tc.arguments,scripted=tc.id.startswith('entity_read_')) for tc in tool_calls if 'line_id' in tc.arguments or (tc.name=='get_details_by_id')]
                details.append(dict(case=row['case'],arm=arm,reused=not fresh,activated=row['activated'] if enabled else False,
                    exact=exact,**actions,subject_calls=subject_calls,calls=len(net['ids']),tokens=net['tokens']))
                print(json.dumps(dict(case=row['case'],arm=arm,reward=exact['reward'],exact_native_replay=True,reused=not fresh)),flush=True)
    assert len(ids)==len(set(ids))==s['physical_calls'] and tokens==s['known_tokens'] and not s['unknown_reserved_tokens']
    lookup={(r['case'],r['arm']):r for r in details}
    wins=[r['case'] for r in rows if lookup[(r['case'],'line_resolver')]['exact']['reward']==1 and lookup[(r['case'],'flat_reference')]['exact']['reward']!=1]
    losses=[r['case'] for r in rows if lookup[(r['case'],'flat_reference')]['exact']['reward']==1 and lookup[(r['case'],'line_resolver')]['exact']['reward']!=1]
    prefix=load(out/'PREFIX_COSTS.json');pcalls=sum(v['calls'] for v in prefix.values());ptokens=sum(v['known_tokens'] for v in prefix.values())
    ds=[d for d in load(out/'PLANNING_DISPOSITIONS.json') if d['arm']=='flat_facts'];planner_tokens=sum(d['tokens'] for d in ds);assert len(ds)==4
    costs={a:dict(native_calls=sum(d['calls'] for d in details if d['arm']==a),native_tokens=sum(d['tokens'] for d in details if d['arm']==a),
        logical_calls=pcalls+4+sum(d['calls'] for d in details if d['arm']==a),logical_tokens=ptokens+planner_tokens+sum(d['tokens'] for d in details if d['arm']==a),
        scripted_native_reads=sum((d['exact']['resolver_record'] or {}).get('scripted_native_reads',0) for d in details if d['arm']==a)) for a in ARMS}
    result=dict(passed=True,scope=p['scope'],scheduled=8,scored=8,arms=s['arms'],paired=dict(wins=wins,losses=losses,ties=4-len(wins)-len(losses)),
        physical_new_calls=len(ids),known_new_tokens=tokens,unknown=0,actual_cost_cny=None,roles=dict(roles),costs_by_arm=costs,
        historical_prefix_calls=pcalls,historical_prefix_tokens=ptokens,shared_planner_calls=4,shared_planner_tokens=planner_tokens,
        all_8_native_paths_replayed=True,all_noop_candidate_requests_identical=True,all_scripted_steps_read_only=True,
        code_and_protocol_frozen=True,protocol_sha256=sha(out/'PROTOCOL.json'),branches_sha256=sha(out/'BRANCHES_FROZEN.json'),cases=details,
        limits=['Same4 exposed development failures. All controls and exact-noop candidates reuse original responses; no independent fresh stochastic repetitions.',
            'Acquisition plus concise identity notice, not same-observation representation ablation. Extra native reads have no model call but are reported; actual token/call consumption can differ under equal caps.',
            'Engineered resolver, not model-learned skill or cross-task RSI. Fixed-future action deletions do not prove unique cause or an adaptive counterfactual.',
            'No first-pass full benchmark, original90-task collaboration comparison, SOTA or held-out generalization claim.'])
    save(out/'OFFLINE_AUDIT.json',result);save(ROOT/'reports/TAU2_LINE_RESOLVER4_AUDIT_20261117.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
