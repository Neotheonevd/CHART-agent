"""Exact request/response, shared observation, native branch and outcome audit."""
from collections import Counter
from contextlib import ExitStack
import socket
from study_graph import *
from audit_repair import replay_branch,verify_network
sys.path.insert(0,str(TASK.parent/'tau2_probe_repair_20261117'))
from audit_probe import action_check


def planning_wire(folder):
    ledger=load(folder/'api.json');parts=sorted((folder/'calls').glob('call_*'))
    assert len(parts)==ledger['calls']==len(ledger['receipts']) and not ledger['unknown_reserved_tokens']
    provider=PlanningProvider(HTTPConfig(response_mode='native_message',max_output_tokens=4096));ids=[];tokens=0
    for part,r in zip(parts,ledger['receipts'],strict=True):
        request=load(part/'REQUEST.json');body,reservation=provider.prepare(request)
        assert digest(body)==r['request_hash'] and reservation==r['reserved_tokens']
        assert r['status']=='COMPLETE' and not r.get('budget_overrun') and body['thinking']=={'type':'disabled'}
        wire=folder/r['wire_response_file'];assert sha(wire)==r['response_sha256']
        envelope=load(wire);raw=load(part/'RESULT.json')
        assert raw==envelope['choices'][0]['message'] and digest(raw)==r['parsed_response_hash']
        assert envelope['usage']==r['usage'] and envelope['id']==r['response_id'] and envelope['model']=='deepseek-flash'
        ids.append(r['response_id']);tokens+=r['usage']['total_tokens']
    assert tokens==ledger['used_tokens']
    return parts,ids,tokens


def audit(out):
    p,rows=verify(out);summary=load(out/'SUMMARY.json');sealed=load(out/'BRANCHES_FROZEN.json');plans=load(out/'PLANS_FROZEN.json')
    assert sealed['sha256']==digest(sealed['branches']) and sealed['branches']==summary['branches']
    assert plans['sha256']==digest(plans['plans']) and summary['scored']==summary['scheduled']==8 and summary['error'] is None
    parts,ids,tokens=planning_wire(out/'planning');assert len(parts)==8
    count=0;details=[];roles=Counter(planner=8);plan_cost=Counter();plan_calls=Counter();costs=load(out/'PREFIX_COSTS.json')
    original_rows={r['case']:r for r in load(SOURCE/'COHORT.json')}
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network during audit')))
        for row in rows:
            folder=out/row['case'];history,cut=observe_cut(original_rows[row['case']]);assert cut==row['prefix_messages']
            evidence,graph=build(history);packet=load(folder/'PACKET.json');assert packet['evidence']==evidence and packet['entity_graph']==graph
            full=plan_payload(packet,'entity_graph');del full['entity_graph'];assert full==plan_payload(packet,'flat_facts')
            assert prefix_cost(original_rows[row['case']],history)==costs[row['case']]
            task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'))
            expected=inference_task(task);expected.initial_state.message_history=history;assert safe==expected
            assert safe.evaluation_criteria is None and safe.description is None and safe.ticket is None
            order=ARMS if int(digest(row['case'])[:8],16)%2==0 else ARMS[::-1]
            for arm in order:
                part=parts[count];request=load(part/'REQUEST.json');raw=json.loads(load(part/'RESULT.json')['content'])
                expected_req=dict(messages=wire_messages([N.messages.SystemMessage(role='system',content=PROMPT),N.messages.UserMessage(role='user',content=canonical(plan_payload(packet,arm)))]),audit_role='planner')
                assert request==expected_req and task.id not in canonical(request['messages'])
                plan=validate_plan(raw,packet,arm);assert plan==load(folder/arm/'PLAN.json')==plans['plans'][row['case']+':'+arm]
                receipt=load(out/'planning/api.json')['receipts'][count];plan_cost[arm]+=receipt['usage']['total_tokens'];plan_calls[arm]+=1;count+=1
            for arm in ARMS:
                branch=folder/arm;network=verify_network(branch/'network');ids.extend(network['ids']);tokens+=network['tokens'];roles.update(network['roles'])
                for part in (branch/'network/calls').glob('call_*'):
                    request=load(part/'REQUEST.json');assert task.id not in canonical(request['messages'])
                frozen=load(branch/'TRAJECTORY_FROZEN.json');assert frozen['sha256']==digest(frozen['simulation'])
                sim=SimulationRun.model_validate(load(branch/'EVALUATED_SIMULATION.json'));before=sim.model_dump(mode='json');before['reward_info']=None;assert before==frozen['simulation']
                assert [comparable(m) for m in sim.messages[:cut]]==[comparable(m) for m in history]
                plan=plans['plans'][row['case']+':'+arm]
                replayed=replay_branch(branch,safe.model_copy(deep=True),task,plan,sim)
                actions=action_check(branch,task,history,sim)
                probe=plan.get('probe');matched=bool(probe and any(a['name']==probe['tool'] and a['requestor']==('assistant' if probe['actor']=='agent' else 'user') for a in actions['continuation_actions']))
                details.append(dict(case=row['case'],arm=arm,plan_fact_refs=plan['used_fact_ids'],plan_source_refs=plan['used_source_ids'],plan_link_refs=plan['used_link_ids'],
                    planned_step=probe,planned_named_step_executed=matched,**replayed,**actions))
                print(json.dumps(dict(case=row['case'],arm=arm,reward=replayed['reward'],exact_replay=True)),flush=True)
    assert len(ids)==len(set(ids))==summary['physical_calls'] and tokens==summary['known_tokens'] and not summary['unknown_reserved_tokens']
    plan_end=max(r['finished_unix'] for r in load(out/'planning/api.json')['receipts'])
    branch_start=min(r['started_unix'] for row in rows for arm in ARMS for r in load(out/row['case']/arm/'network/api.json')['receipts'])
    assert plan_end<=branch_start
    lookup={(x['case'],x['arm']):x for x in details};baseline={v['case']:v for v in load(SOURCE/'OFFLINE_AUDIT.json')['cases'] if v['arm']=='network_probe'}
    paired={}
    for compare,reference in [('graph_vs_flat',lambda case:lookup[(case,'flat_facts')]['reward']),('graph_vs_probe_only',lambda case:baseline[case]['reward'])]:
        wins=[r['case'] for r in rows if lookup[(r['case'],'entity_graph')]['reward']==1 and reference(r['case'])!=1]
        losses=[r['case'] for r in rows if lookup[(r['case'],'entity_graph')]['reward']!=1 and reference(r['case'])==1]
        paired[compare]=dict(wins=wins,losses=losses,ties=4-len(wins)-len(losses))
    inherited_calls=sum(c['calls'] for c in costs.values());inherited_tokens=sum(c['known_tokens'] for c in costs.values())
    per_arm={arm:dict(new_calls=plan_calls[arm]+sum(b['physical_calls'] for b in summary['branches'] if b['arm']==arm),
        new_tokens=plan_cost[arm]+sum(b['known_tokens'] for b in summary['branches'] if b['arm']==arm)) for arm in ARMS}
    for arm,value in per_arm.items():value.update(logical_calls=value['new_calls']+inherited_calls,logical_tokens=value['new_tokens']+inherited_tokens)
    # The first run stopped on a schema error, with a COMPLETE response and no
    # native branches. It is visible setup overhead, never hidden or resent.
    old=ROOT/p['prior_stopped_run'];old_parts,old_ids,old_tokens=planning_wire(old/'planning')
    assert len(old_ids)==1 and old_tokens==15044 and load(old/'SUMMARY.json')['attempted']==0
    old_request=load(old_parts[0]/'REQUEST.json')
    assert all(load(part/'REQUEST.json')!=old_request for part in parts)
    report=dict(passed=True,scope=p['scope'],scheduled=8,scored=8,arms=summary['arms'],paired=paired,
        current_calls=len(ids),current_tokens=tokens,prior_schema_stop_calls=1,prior_schema_stop_tokens=old_tokens,
        combined_new_calls=len(ids)+1,combined_new_tokens=tokens+old_tokens,unknown=0,actual_cost_cny=None,roles=dict(roles),costs_by_arm=per_arm,
        inherited_prefix_calls=inherited_calls,inherited_prefix_tokens=inherited_tokens,all_plans_before_branches=True,
        both_arms_same_common_facts=True,all_original_native_replays=True,cases=details,
        graph_additional_benefit_observed=bool(paired['graph_vs_flat']['wins']) and not paired['graph_vs_flat']['losses'],
        protocol_sha256=sha(out/'PROTOCOL.json'),branches_sha256=sha(out/'BRANCHES_FROZEN.json'),
        limitations=['4 exposed development failures, single continuation per arm. Additional planning versus old probe-only reference; no first-pass score, independent generalization, SOTA or learned RSI.',
            'Both arms include deterministic field/identity/temporal tables and joins. The ablation removes only adjacency, not the entire source/entity grounding component.',
            'Citing graph edges or executing the named step is data-flow evidence, not proof that the graph caused an improvement.',
            'Action deletion holds later choices fixed and reruns tools; not adaptive counterfactual or unique blame. Shared historical response costs are reported separately from new billing.'])
    save(out/'OFFLINE_AUDIT.json',report);save(ROOT/'reports/TAU2_ENTITY_GRAPH4_AUDIT_20261117.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
