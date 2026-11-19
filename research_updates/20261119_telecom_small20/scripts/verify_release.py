"""Verify the published coordinates, treatment comparisons and per-request token ledger using stdlib only."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


def totals(cases,arms):
    result={}
    for arm in arms:
        values=[case['arms'][arm] for case in cases]; scored=[v for v in values if v['status']=='scored']
        events=Counter(); planner=Counter(); roles=Counter()
        for item in scored:
            events.update(item['quota_events']); planner.update(item['planner_actions']); roles.update(item['roles'])
        result[arm]=dict(scheduled=len(cases),attempted=sum(v['status']!='missing_reference' for v in values),
                         scored=len(scored),successes=sum(v['reward']==1 for v in scored),
                         unresolved=len(values)-len(scored),calls=sum(v['calls'] for v in scored),
                         tokens=sum(v['tokens'] for v in scored),tool_calls=sum(v['tools']['total'] for v in scored),
                         quota_reads=sum(v['tools']['quota_reads'] for v in scored),quota_events=dict(events),
                         role_calls=dict(roles),planner_actions=dict(planner),planner_tasks=sum(bool(v['planner_actions']) for v in scored),
                         source_tasks=sorted({n for v in scored for n in v['retrieved_source_tasks']}))
    return result


def paired(cases,arm,parent):
    rows=[(c['ordinal'],c['arms'][arm],c['arms'][parent]) for c in cases
          if c['arms'][arm]['status']==c['arms'][parent]['status']=='scored']
    result=dict(matched=len(rows),wins=[n for n,a,b in rows if a['reward']>b['reward']],
                losses=[n for n,a,b in rows if a['reward']<b['reward']],ties=sum(a['reward']==b['reward'] for _,a,b in rows),
                new_suffix=[n for n,a,b in rows if a['fresh_calls']],
                changed_customer_service_tools=[n for n,a,b in rows if a['tool_actions_sha256']!=b['tool_actions_sha256']])
    for key in ('calls','tokens'):
        delta=[a[key]-b[key] for _,a,b in rows]
        result[key]=dict(net=sum(delta),less=sum(d<0 for d in delta),more=sum(d>0 for d in delta),equal=delta.count(0))
    return result


def verify(base):
    read=lambda name:json.loads((base/name).read_bytes())
    audit=read('AUDIT.json'); protocol=read('PROTOCOL.json'); rows=read('CASES.json'); scores=read('SCORES.json')
    for name,pin in audit['sha256'].items():
        assert sha256((base/name).read_bytes()).hexdigest()==pin,name
    assert read('PREFLIGHT.json')['protocol_sha256']==read('PROTOCOL_FROZEN.json')['sha256']==audit['sha256']['PROTOCOL.json']
    assert [(r['ordinal'],r['case'],r['initial_state_sha256']) for r in rows]==[(r['ordinal'],r['case'],r['initial_state_sha256']) for r in protocol['cases']]
    assert len(rows)==len({r['case'] for r in rows})==20 and len({r['initial_state_sha256'] for r in rows})==19
    arms=protocol['arms']; assert scores['arms']==totals(rows,arms)
    for arm,parent in protocol['reference'].items():
        assert paired(rows,arm,parent)==scores['paired'][arm]
    physical=read('RECEIPTS_HASHED.json'); by_id={v['response_id_sha256']:v for v in physical}
    assert len(by_id)==len(physical)==scores['physical_complete_requests']
    assert scores['provider_tokens']==sum(v['tokens'] for v in physical)
    assert scores['prompt_tokens']==sum(v['prompt_tokens'] for v in physical) and scores['completion_tokens']==sum(v['completion_tokens'] for v in physical)
    used=set(); accounted=set(); replay_count=steps=calls=0
    for case in rows:
        for arm,entry in case['arms'].items():
            if entry['status']!='scored':
                accounted.update(entry.get('completed_receipt_ids',[]))
                continue
            replay_count+=1; steps+=entry['transitions']; calls+=entry['calls']
            ids=entry['receipt_ids']; count=len(ids); cached=entry['cached_calls']; caps=protocol['native']
            assert len(set(ids))==entry['calls']==count<=caps['max_native_calls'] and entry['reward'] in (0,1)
            assert all(by_id[i]['case']==case['case'] and by_id[i]['response_model']=='deepseek-flash' and by_id[i]['http_status']==200 for i in ids)
            assert sum(by_id[i]['tokens'] for i in ids)==entry['tokens']<=caps['max_native_tokens']
            assert Counter(by_id[i]['role'] for i in ids)==entry['roles']
            assert all(sum(by_id[i]['tokens'] for i in ids if by_id[i]['role']==r)<=caps['role_token_caps'][r] and n<=caps['role_call_caps'][r] for r,n in entry['roles'].items())
            if arm in protocol['reference']:
                parent=case['arms'][protocol['reference'][arm]]['receipt_ids']
                assert ids[:cached]==parent[:cached] and not set(parent)&set(ids[cached:])
            else:
                assert cached==0
            for index,i in enumerate(ids[cached:],cached+1):
                assert by_id[i]['arm']==arm and by_id[i]['logical_ordinal']==index and i not in accounted
                accounted.add(i)
            assert len(ids[cached:])==entry['fresh_calls'] and sum(by_id[i]['tokens'] for i in ids[cached:])==entry['fresh_tokens']
            assert all(0<=x<114 for x in entry['retrieved_source_tasks'])
            used.update(ids)
    assert accounted==set(by_id) and used<=accounted
    assert (replay_count,steps,calls)==(audit['native_replays'],audit['checked_transitions'],audit['checked_logical_calls'])
    detail=read('MECHANISMS.json')
    assert [v['ordinal'] for v in detail['all_stock_empty_reward_flips']]==scores['paired']['empty']['wins']+scores['paired']['empty']['losses']
    assert [v['ordinal'] for v in detail['all_transfer_empty_divergent_suffixes']]==scores['paired']['transfer']['new_suffix']
    clean=read('CLEAN_INSTALL_CHECK.json')
    assert clean['external_task_inputs_rebuilt']==20 and clean['native_replays']==7 and clean['new_provider_calls']==0
    assert clean['code_bundle_sha256']==audit['sha256']['RERUN_INPUTS.json'] and clean['policy_state_sha256']==protocol['training']['state_sha256']
    return dict(verified=True,arms={a:v['successes'] for a,v in scores['arms'].items()},native_replays=replay_count,
                complete_responses=len(physical),provider_tokens=scores['provider_tokens'],unknown=scores['unknown_requests'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('folder',nargs='?',type=Path,default=Path(__file__).resolve().parent.parent)
    print(json.dumps(verify(cli.parse_args().folder)),flush=True)
