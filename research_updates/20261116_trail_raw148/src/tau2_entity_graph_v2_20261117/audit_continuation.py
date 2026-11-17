"""Audit the completed-invalid-plan continuation without hiding failed arms."""
from collections import Counter
from contextlib import ExitStack
import socket
from continue_graph import *
from audit_graph import planning_wire,action_check,replay_branch,verify_network


def audit(out):
    p,rows=verify(out);s=load(out/'SUMMARY.json');seal=load(out/'BRANCHES_FROZEN.json');plans=load(out/'PLANS_FROZEN.json');ds=load(out/'PLANNING_DISPOSITIONS.json')
    for rel,pin in p['continuation_code'].items():assert sha(ROOT/rel)==pin
    assert s['processed']==s['scheduled']==8 and s['error'] is None and s['scored']+s['invalid_plan']==8
    assert seal['sha256']==digest(seal['branches']) and seal['branches']==s['branches'] and plans['sha256']==digest(plans['plans'])
    assert len(ds)==8 and sum(d['reused'] for d in ds)==2
    _,new_ids,new_tokens=planning_wire(out/'planning');_,old_ids,old_tokens=planning_wire(PRIOR/'planning')
    assert len(new_ids)==6 and len(old_ids)==2 and old_tokens==29639
    ids=list(new_ids);tokens=new_tokens;all_method_ids=[*new_ids,*old_ids];roles=Counter(planner=6);pcost=Counter();details=[]
    source_rows={r['case']:r for r in load(SOURCE/'COHORT.json')};prefixes=load(out/'PREFIX_COSTS.json')
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No model calls in audit')))
        for (row,arm),d in zip(order_rows(rows),ds,strict=True):
            assert row['case']==d['case'] and arm==d['arm']
            part=Path(d['origin']);record=inspect_complete(part,Path(d['network']),d['receipt_index'])
            assert all(record[k]==d[k] for k in record)
            packet=load(out/row['case']/'PACKET.json');assert load(part/'REQUEST.json')==expected_request(packet,arm)
            entry=plans['plans'][row['case']+':'+arm]
            try:plan=validate_plan(json.loads(load(part/'RESULT.json')['content']),packet,arm)
            except (ValueError,json.JSONDecodeError) as exc:
                assert entry['status']=='completed_invalid_plan' and entry['plan'] is None and str(exc)==entry['error_type']
            else:assert entry==dict(status='admitted',plan=plan) and plan==load(out/row['case']/arm/'PLAN.json')
            assert entry['status']==d['status'];pcost[arm]+=record['tokens']
        for row in rows:
            folder=out/row['case'];history,cut=observe_cut(source_rows[row['case']]);assert cut==row['prefix_messages']
            evidence,graph=build(history);packet=load(folder/'PACKET.json');assert packet['evidence']==evidence and packet['entity_graph']==graph
            payload=plan_payload(packet,'entity_graph');del payload['entity_graph'];assert payload==plan_payload(packet,'flat_facts')
            assert prefix_cost(source_rows[row['case']],history)==prefixes[row['case']]
            task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));expected=inference_task(task);expected.initial_state.message_history=history
            assert safe==expected and task.id not in canonical(packet)
            for arm in ARMS:
                branch=folder/arm;entry=plans['plans'][row['case']+':'+arm];summary=load(branch/'CASE_SUMMARY.json')
                if entry['status']=='completed_invalid_plan':
                    assert summary['status']=='completed_invalid_plan' and summary['reward'] is None and summary['physical_calls']==0
                    assert not (branch/'network').exists() and not (branch/'EVALUATED_SIMULATION.json').exists()
                    details.append(dict(case=row['case'],arm=arm,status='completed_invalid_plan',reward=None,solved=False,plan_error=entry['error_type'],native_not_executed=True));continue
                assert summary['status']=='scored'
                net=verify_network(branch/'network');ids.extend(net['ids']);all_method_ids.extend(net['ids']);tokens+=net['tokens'];roles.update(net['roles'])
                for part in (branch/'network/calls').glob('call_*'):assert task.id not in canonical(load(part/'REQUEST.json')['messages'])
                frozen=load(branch/'TRAJECTORY_FROZEN.json');assert frozen['sha256']==digest(frozen['simulation'])
                sim=SimulationRun.model_validate(load(branch/'EVALUATED_SIMULATION.json'));prior=sim.model_dump(mode='json');prior['reward_info']=None;assert prior==frozen['simulation']
                assert [comparable(m) for m in sim.messages[:cut]]==[comparable(m) for m in history]
                replayed=replay_branch(branch,safe.model_copy(deep=True),task,entry['plan'],sim);actions=action_check(branch,task,history,sim)
                step=entry['plan']['probe'];matched=bool(step and any(a['name']==step['tool'] and a['requestor']==('assistant' if step['actor']=='agent' else 'user') for a in actions['continuation_actions']))
                details.append(dict(case=row['case'],arm=arm,status='scored',solved=replayed['reward']==1,plan_fact_refs=entry['plan']['used_fact_ids'],
                    plan_source_refs=entry['plan']['used_source_ids'],plan_link_refs=entry['plan']['used_link_ids'],planned_step=step,planned_named_step_executed=matched,**replayed,**actions))
                print(json.dumps(dict(case=row['case'],arm=arm,reward=replayed['reward'],exact_native_replay=True)),flush=True)
    assert len(ids)==len(set(ids))==s['physical_calls'] and tokens==s['known_tokens'] and s['unknown_reserved_tokens']==0
    assert len(all_method_ids)==len(set(all_method_ids))
    assert sum(r['status']=='scored' for r in details)==s['scored']
    last_plan=max(load(Path(d['network'])/'api.json')['receipts'][d['receipt_index']]['finished_unix'] for d in ds)
    first_branch=min(r['started_unix'] for row in rows for arm in ARMS if (out/row['case']/arm/'network/api.json').exists() for r in load(out/row['case']/arm/'network/api.json')['receipts'])
    assert last_plan<=first_branch
    table={(d['case'],d['arm']):d for d in details};baseline={r['case']:r for r in load(SOURCE/'OFFLINE_AUDIT.json')['cases'] if r['arm']=='network_probe'}
    wins=[r['case'] for r in rows if table[(r['case'],'entity_graph')]['solved'] and not table[(r['case'],'flat_facts')]['solved']]
    losses=[r['case'] for r in rows if table[(r['case'],'flat_facts')]['solved'] and not table[(r['case'],'entity_graph')]['solved']]
    format_wins=[c for c in wins if table[(c,'flat_facts')]['status']=='completed_invalid_plan']
    format_losses=[c for c in losses if table[(c,'entity_graph')]['status']=='completed_invalid_plan']
    both_scored=[r['case'] for r in rows if all(table[(r['case'],a)]['status']=='scored' for a in ARMS)]
    inherited_calls=sum(c['calls'] for c in prefixes.values());inherited_tokens=sum(c['known_tokens'] for c in prefixes.values())
    arm_cost={arm:dict(planner_logical_calls=4,planner_logical_tokens=pcost[arm],native_calls=sum(v['physical_calls'] for v in s['branches'] if v['arm']==arm),
        native_tokens=sum(v['known_tokens'] for v in s['branches'] if v['arm']==arm)) for arm in ARMS}
    for a,v in arm_cost.items():v.update(logical_calls=inherited_calls+4+v['native_calls'],logical_tokens=inherited_tokens+v['planner_logical_tokens']+v['native_tokens'])
    _,setup_ids,setup_tokens=planning_wire(ROOT/p['prior_stopped_run']/'planning');assert len(setup_ids)==1 and setup_tokens==15044
    report=dict(passed=True,scope=p['scope'],scheduled=8,processed=8,scored=s['scored'],invalid_plan=s['invalid_plan'],arms=s['arms'],
        paired=dict(wins=wins,losses=losses,ties=4-len(wins)-len(losses),wins_with_invalid_control=format_wins,losses_with_invalid_graph=format_losses),
        scored_pair_sensitivity=dict(n=len(both_scored),cases=both_scored,graph_solved=sum(table[(c,'entity_graph')]['solved'] for c in both_scored),flat_solved=sum(table[(c,'flat_facts')]['solved'] for c in both_scored),not_replacement_for_full_denominator=True),
        current_calls=len(ids),current_tokens=tokens,reused_v2_planner_calls=2,reused_v2_planner_tokens=old_tokens,
        completed_method_calls=len(all_method_ids),completed_method_tokens=tokens+old_tokens,prior_v1_setup_calls=1,prior_v1_setup_tokens=setup_tokens,
        combined_new_calls=len(all_method_ids)+1,combined_new_tokens=tokens+old_tokens+setup_tokens,unknown=0,actual_cost_cny=None,roles_current=dict(roles),costs_by_arm=arm_cost,
        inherited_prefix_calls=inherited_calls,inherited_prefix_tokens=inherited_tokens,all_dispositions_before_native=True,all_same_facts=True,
        original_native_replay_count=s['scored'],cases=details,protocol_sha256=sha(out/'PROTOCOL.json'),branches_sha256=sha(out/'BRANCHES_FROZEN.json'),
        no_semantic_graph_claim_from_format_failures=True,
        limitations=['All4 exposed failures per arm retained; invalid plans never executed or fixed. Scored-only sensitivity is not the headline denominator.',
            'Both arms have the same source/entity/temporal tables and joins. Only optional adjacency removed; this is not removal of all entity grounding.',
            'A gap involving invalid graph-reference formatting is a reliability/interface effect, not evidence of better causal reasoning.',
            'More planning compute than old probe-only reference; one native continuation per condition. No first-pass accuracy, independent generalization, SOTA or accepted cross-task RSI.',
            'Historical248 model responses in the common prefix cost both arms logically; actual RMB fees unknown. Action deletions fix later choices and rerun tools.'])
    save(out/'OFFLINE_AUDIT.json',report);save(ROOT/'reports/TAU2_ENTITY_GRAPH4_AUDIT_20261117.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
