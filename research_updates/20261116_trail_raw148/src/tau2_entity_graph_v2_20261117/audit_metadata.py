"""Fair operational follow-up: preserve plans and replay every cached branch."""
from collections import Counter
from contextlib import ExitStack
import socket
from reference_metadata import *
from audit_graph import planning_wire,replay_branch,verify_network,action_check


def audit(out):
    p,rows=verify_metadata(out);s=load(out/'SUMMARY.json');seal=load(out/'BRANCHES_FROZEN.json');plans=load(out/'PLANS_FROZEN.json');ds=load(out/'PLANNING_DISPOSITIONS.json');meta=load(out/'CITATION_DIAGNOSTICS.json')
    assert s['scored']==s['scheduled']==s['processed']==8 and s['error'] is None
    assert seal['sha256']==digest(seal['branches']) and seal['branches']==s['branches'] and plans['sha256']==digest(plans['plans'])
    original_rows={r['case']:r for r in load(SOURCE/'COHORT.json')};prefixes=load(out/'PREFIX_COSTS.json');prior=load(PARENT_DONE/'OFFLINE_AUDIT.json')
    details=[];all_ids=[];new_ids=[];new_tokens=0;old_tokens=0;roles=Counter();pcost=Counter()
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network in audit')))
        for d in ds:
            part=Path(d['origin']);r=inspect_complete(part,Path(d['network']),d['receipt_index']);assert all(r[k]==d[k] for k in r)
            packet=load(out/d['case']/'PACKET.json');assert load(part/'REQUEST.json')==expected_request(packet,d['arm'])
            raw=json.loads(load(part/'RESULT.json')['content']);plan,diagnostic=validate_operational(raw,packet,d['arm'])
            assert plan==plans['plans'][d['case']+':'+d['arm']]==load(out/d['case']/d['arm']/'PLAN.json')
            assert diagnostic==meta[d['case']+':'+d['arm']]
            for key in raw:assert plan[key]==raw[key]
            pcost[d['arm']]+=r['tokens']
            all_ids.append(load(Path(d['network'])/'api.json')['receipts'][d['receipt_index']]['response_id'])
        for row in rows:
            folder=out/row['case'];history,cut=observe_cut(original_rows[row['case']]);evidence,graph=build(history)
            packet=load(folder/'PACKET.json');assert packet['evidence']==evidence and packet['entity_graph']==graph
            inputs=plan_payload(packet,'entity_graph');del inputs['entity_graph'];assert inputs==plan_payload(packet,'flat_facts')
            assert prefix_cost(original_rows[row['case']],history)==prefixes[row['case']]
            task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));expected=inference_task(task);expected.initial_state.message_history=history;assert safe==expected
            for arm in ARMS:
                target=folder/arm;origin=PARENT_DONE/row['case']/arm if arm=='entity_graph' else target
                if arm=='entity_graph':assert plans['plans'][row['case']+':'+arm]==load(origin/'PLAN.json')
                net=verify_network(origin/'network');all_ids.extend(net['ids'])
                if arm=='flat_facts':new_ids.extend(net['ids']);new_tokens+=net['tokens'];roles.update(net['roles'])
                else:old_tokens+=net['tokens']
                for part in (origin/'network/calls').glob('call_*'):assert task.id not in canonical(load(part/'REQUEST.json')['messages'])
                frozen=load(origin/'TRAJECTORY_FROZEN.json');assert frozen['sha256']==digest(frozen['simulation'])
                sim=SimulationRun.model_validate(load(origin/'EVALUATED_SIMULATION.json'));before=sim.model_dump(mode='json');before['reward_info']=None;assert before==frozen['simulation']
                assert [comparable(m) for m in sim.messages[:cut]]==[comparable(m) for m in history]
                replayed=replay_branch(origin,safe.model_copy(deep=True),task,plans['plans'][row['case']+':'+arm],sim)
                actions=action_check(target,task,history,sim)
                step=plans['plans'][row['case']+':'+arm]['probe']
                match=bool(step and any(a['name']==step['tool'] and a['requestor']==('assistant' if step['actor']=='agent' else 'user') for a in actions['continuation_actions']))
                details.append(dict(case=row['case'],arm=arm,source_branch=str(origin),reused=arm=='entity_graph',
                    optional_link_citation_audit=meta[row['case']+':'+arm],planned_step=step,planned_named_step_executed=match,**replayed,**actions))
                print(json.dumps(dict(case=row['case'],arm=arm,reward=replayed['reward'],exact_native_replay=True,reused=arm=='entity_graph')),flush=True)
    assert len(new_ids)==len(set(new_ids))==s['physical_calls'] and new_tokens==s['known_tokens'] and not s['unknown_reserved_tokens']
    assert len(all_ids)==len(set(all_ids))==prior['completed_method_calls']+len(new_ids)
    assert old_tokens==prior['costs_by_arm']['entity_graph']['native_tokens']
    lookup={(d['case'],d['arm']):d for d in details};baseline={r['case']:r['reward'] for r in load(SOURCE/'OFFLINE_AUDIT.json')['cases'] if r['arm']=='network_probe'}
    wins=[r['case'] for r in rows if lookup[(r['case'],'entity_graph')]['reward']==1 and lookup[(r['case'],'flat_facts')]['reward']!=1]
    losses=[r['case'] for r in rows if lookup[(r['case'],'flat_facts')]['reward']==1 and lookup[(r['case'],'entity_graph')]['reward']!=1]
    comparison={a:dict(wins=[r['case'] for r in rows if lookup[(r['case'],a)]['reward']==1 and baseline[r['case']]!=1],
        losses=[r['case'] for r in rows if lookup[(r['case'],a)]['reward']!=1 and baseline[r['case']]==1]) for a in ARMS}
    costs={}
    for a in ARMS:
        actual=[r for r in s['branches'] if r['arm']==a]
        nc=sum(v['physical_calls'] for v in actual);nt=sum(v['known_tokens'] for v in actual)
        costs[a]=dict(planning_calls=4,planning_tokens=pcost[a],native_calls=nc,native_tokens=nt,
            logical_calls=prior['inherited_prefix_calls']+4+nc,logical_tokens=prior['inherited_prefix_tokens']+pcost[a]+nt)
    result=dict(passed=True,scope=p['scope'],scheduled=8,scored=8,arms=s['arms'],graph_vs_flat=dict(wins=wins,losses=losses,ties=4-len(wins)-len(losses)),
        versus_old_probe_only=comparison,current_new_calls=len(new_ids),current_new_tokens=new_tokens,
        reused_graph_native_calls=prior['costs_by_arm']['entity_graph']['native_calls'],reused_graph_native_tokens=old_tokens,reused_plans=8,
        all_study_new_calls=prior['combined_new_calls']+len(new_ids),all_study_new_tokens=prior['combined_new_tokens']+new_tokens,
        unknown=0,actual_cost_cny=None,new_roles=dict(roles),costs_by_arm=costs,
        prefix_calls_per_arm=prior['inherited_prefix_calls'],prefix_tokens_per_arm=prior['inherited_prefix_tokens'],
        all_frozen_plan_fields_unchanged=True,all_common_facts_equal=True,all_8_native_paths_replayed=True,cases=details,
        adjacency_gain_observed=bool(wins) and not losses,
        protocol_sha256=sha(out/'PROTOCOL.json'),branches_sha256=sha(out/'BRANCHES_FROZEN.json'),
        limits=['Diagnostic follow-up after seeing graph outcomes; original8plans were frozen before outcomes and unchanged. Not a new independent test.',
            'Adjacency only is removed. Both arms retain exact identity/state summaries and same original sources. Additional planning vs old1/4 reference is confounded with representation changes.',
            'Earlier3vs0 arose while all flat plans were blocked by optional citation metadata and is NOT a valid semantic ablation.',
            'Four exposed development failures, one continuation each. No first-pass/SOTA/cross-task RSI claim. Action deletion fixes later choices; no unique-cause or adaptive-policy claim.'])
    save(out/'OFFLINE_AUDIT.json',result);save(ROOT/'reports/TAU2_ENTITY_GRAPH_METADATA4_AUDIT_20261117.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
