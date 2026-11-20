"""Check all small-task native replays in a separate process and derive a release without raw model content."""
from collections import Counter
import argparse
import json
import time

from verify_release import paired, totals, verify
from stock_replay import audit_exact
from protocol import ARMS, OUT, PARENTS, SHARED, load, original, save, sha, starting_state, verified
from compare import verify_wire


def tool_actions(folder):
    messages=load(folder/'LAST_TRAJECTORY.json')['messages']
    return [(tool['name'],tool['arguments']) for m in messages if m['role']=='assistant' for tool in m.get('tool_calls') or []]


def check_witnesses(folder,arm):
    state=starting_state(arm)
    evidence=[]
    for step in original.checkpoint(folder)['steps']:
        if 'witness_tasks' not in step:
            continue
        kind=step['decision']
        if kind=='apply_graph_gap': sources=state.carrier_witnesses
        elif kind=='apply_graph_commitment': sources=state.apn_witnesses
        elif kind=='apply_graph_switch': sources=state.active_switches[step['target']]
        else: raise ValueError('Unrecognized source-bound decision '+kind)
        assert sorted(sources)==sorted(step['witness_tasks']) and len(sources)>0
        evidence.append(dict(decision=kind,training_ordinals=[i+1 for i in sorted(sources)]))
    return evidence


def completed_case(row,p):
    base=OUT/row['case']; done=load(base/'DONE.json'); records={}; physical=[]; unknown=[]
    for arm in ARMS:
        folder=base/arm; status=done['statuses'][arm]
        if status=='missing_reference':
            assert not folder.exists() and done['statuses'][PARENTS[arm]]!='scored'
            records[arm]=dict(status=status); continue
        if status=='scored':
            checked=audit_exact(folder,row,arm,p)
            assert checked==load(folder/'VERIFIED.json')
            fresh=checked.pop('receipts'); checked['tool_actions_sha256']=original.digest(tool_actions(folder))
            checked['witness_events']=check_witnesses(folder,arm)
            records[arm]=checked
        else:
            stop=load(folder/'STOPPED.json')
            fresh=[]; network=folder/'network'; journal=network/'api.json'
            seq=load(folder/'RESPONSE_SEQUENCE.json') if (folder/'RESPONSE_SEQUENCE.json').exists() else []
            prefix=sum(x['cached'] for x in seq)
            for item in load(journal)['receipts'] if journal.exists() else []:
                if item['status']=='COMPLETE':
                    part=network/'calls'/f"call_{item['call_index']:04}_{item['audit_role']}"
                    receipt=verify_wire(part); fresh.append(dict(logical_ordinal=prefix+item['call_index'],**receipt))
                else:
                    unknown.append(dict(case=row['case'],arm=arm,role=item.get('audit_role'),status=item['status'],
                                        reservation=item.get('reserved_tokens'),request_sha256=item.get('request_hash')))
            records[arm]=dict(status=status,stop=stop,completed_receipt_ids=[v['response_id_sha256'] for v in fresh])
        physical.extend(dict(case=row['case'],ordinal=row['ordinal'],arm=arm,**v) for v in fresh)
    return dict(ordinal=row['ordinal'],case=row['case'],initial_state_sha256=row['initial_state_sha256'],arms=records),physical,unknown


def mechanism_details(cases,scores):
    contrasts=scores['paired']; static=[]; learned=[]
    for n in contrasts['empty']['wins']+contrasts['empty']['losses']:
        row=cases[n-1]; groups={}
        for arm in ('stock','empty'):
            folder=OUT/row['case']/arm; info=load(folder/'EVALUATED_SIMULATION.json')['reward_info']
            groups[arm]=dict(calls=row['arms'][arm]['calls'],reward=info['reward'],reward_basis=info['reward_basis'],
                final_checks=[dict(name=x['env_assertion']['func_name'],met=x['met']) for x in info['env_assertions']])
        static.append(dict(ordinal=n,arms=groups))
    for n in contrasts['transfer']['new_suffix']:
        row=cases[n-1]; folder=OUT/row['case']/'transfer'; groups={}
        for arm in ('empty','transfer','no_apn'):
            item=row['arms'][arm]; groups[arm]={k:item[k] for k in ('calls','tokens','roles','reward','tool_actions_sha256')}
        decisions=[{k:s[k] for k in ('decision','target','failed_retest','pending') if k in s}
                   for s in original.checkpoint(folder)['steps'] if s.get('planner_used')]
        learned.append(dict(ordinal=n,arms=groups,decisions=decisions,witness_events=row['arms']['transfer']['witness_events']))
    return dict(all_stock_empty_reward_flips=static,all_transfer_empty_divergent_suffixes=learned)


def main(follow):
    spec=verified(); p=spec['native']; cases=[]; physical=[]; unknown=[]
    for row in spec['cases']:
        while not (OUT/row['case']/'DONE.json').exists():
            if not follow:
                raise RuntimeError('Unaudited worker at ordinal '+str(row['ordinal']))
            time.sleep(3)
        case,items,stops=completed_case(row,p)
        cases.append(case); physical.extend(items); unknown.extend(stops)
        if row['ordinal']%5==0: print('Checked cases',row['ordinal'],flush=True)
    result=dict(arms=totals(cases,ARMS),paired={a:paired(cases,a,b) for a,b in PARENTS.items()},physical_complete_requests=len(physical),
                provider_tokens=sum(v['tokens'] for v in physical),prompt_tokens=sum(v['prompt_tokens'] for v in physical),
                completion_tokens=sum(v['completion_tokens'] for v in physical),physical_roles=dict(Counter(v['role'] for v in physical)),
                unknown_requests=len(unknown),unresolved_request_records=unknown,actual_cost_cny=None)
    assert len(physical)==len({v['response_id_sha256'] for v in physical})
    save(OUT/'CASES.json',cases); save(OUT/'SCORES.json',result); save(OUT/'RECEIPTS_HASHED.json',physical)
    save(OUT/'MECHANISMS.json',mechanism_details(cases,result))
    scored=[v for r in cases for v in r['arms'].values() if v['status']=='scored']
    names=('PROTOCOL.json','PROTOCOL_FROZEN.json','PREFLIGHT.json','CASES.json','SCORES.json','RECEIPTS_HASHED.json',
           'MECHANISMS.json','CLEAN_INSTALL_CHECK.json','RERUN_INPUTS.json','STOCK_REPLAY_RECOVERY.json')
    save(OUT/'AUDIT.json',dict(native_replays=len(scored),checked_transitions=sum(v['transitions'] for v in scored),
        checked_logical_calls=sum(v['calls'] for v in scored),distinct_initial_states=19,training_cases=114,sha256={n:sha(OUT/n) for n in names}))
    print(json.dumps(verify(OUT)),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('--follow',action='store_true'); main(cli.parse_args().follow)
