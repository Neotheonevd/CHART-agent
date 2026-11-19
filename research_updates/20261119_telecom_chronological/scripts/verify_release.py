"""Verify a downloaded Telecom score release without network access or additional dependencies."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
import json
from pathlib import Path


def read(base,name):
    return json.loads((base/name).read_bytes())


def verify(base):
    evidence=read(base,'EVIDENCE.json')
    for name,expected in evidence['sha256'].items():
        assert sha256((base/name).read_bytes()).hexdigest()==expected,name
    protocol=read(base,'PROTOCOL.json')
    pre=read(base,'PREFLIGHT.json')
    assert pre['passed'] and pre['native_prefix_calls']==22
    assert pre['recalculated']['request_sha256']==protocol['first_missing']['request_sha256']
    assert read(base,'PROTOCOL_FROZEN.json')['sha256']==pre['protocol_sha256']==evidence['sha256']['PROTOCOL.json']
    scores=read(base,'SCORES.json')
    pairs=read(base,'PAIRS.json')
    receipts=read(base,'RECEIPTS_HASHED.json')
    history=read(base,'HISTORICAL_WIRE_AUDIT.json')
    lineage=read(base,'LINEAGE.json')
    peer=read(base,'PEER_BASELINE.json')
    assert len(pairs)==len({r['case'] for r in pairs})==len({r['official_task_id_sha256'] for r in pairs})==protocol['n']==114
    assert [r['case'] for r in pairs]==protocol['cases'] and [r['index'] for r in pairs]==list(range(114))
    assert len(history['per_sequence'])==len({(r['index'],r['arm']) for r in history['per_sequence']})==evidence['native_replays']==228
    assert history['distinct_used_responses']==scores['unique_historical_wires']
    keys={r['response_id_sha256'] for r in receipts}
    assert len(keys)==len(receipts)==scores['continuation']['new_calls']
    assert all(r['http_status']==200 and r['response_model']==protocol['native']['model'] for r in receipts)
    assert all(r['tokens']==r['completion_tokens']+r['prompt_tokens'] for r in receipts)
    by_case=defaultdict(list)
    for r in receipts:
        assert pairs[r['index']]['case']==r['case'] and r['index']>=protocol['chronological_prefix']
        by_case[r['index']].append(r)
    first=min(by_case[min(by_case)],key=lambda r:r['logical_ordinal'])
    assert first['index']==97 and first['logical_ordinal']==23 and first['request_sha256']==pre['recalculated']['request_sha256']
    for k in ('tokens','prompt_tokens','completion_tokens'):
        assert sum(r[k] for r in receipts)==scores['continuation'][k]
    full,frozen='full_learning','frozen_learning'
    history_lookup={(r['index'],r['arm']):r for r in history['per_sequence']}
    total_steps=total_calls=0
    for arm in (full,frozen):
        data=[r[arm] for r in pairs]
        g=scores['arms'][arm]
        total_steps+=sum(r['steps'] for r in data)
        total_calls+=sum(r['calls'] for r in data)
        assert len(data)==g['scored'] and sum(r['reward']==1 for r in data)==g['successes']
        assert sum(r['calls'] for r in data)==g['logical_calls'] and sum(r['tokens'] for r in data)==g['logical_tokens']
        assert sum(r['steps'] for r in data)==g['native_steps'] and sum(r['observed'] for r in data)==g['observed_feedback_tasks']
        assert [i+1 for i,r in enumerate(data) if r['policy_changed']]==g['policy_change_cases']
        assert sum(bool(r['planner_decisions']) for r in data)==g['planner_triggered_cases']
        decisions=Counter()
        for i,r in enumerate(data):
            assert sum(r['roles'].values())==r['calls']<=protocol['native']['max_native_calls']
            assert r['tokens']<=protocol['native']['max_native_tokens']
            assert all(n<=protocol['native']['role_call_caps'][role] for role,n in r['roles'].items())
            assert r['policy_changed']==(r['policy_before']!=r['policy_after'])
            if i:
                assert r['before_hash']==data[i-1]['after_hash'] and r['policy_before']==data[i-1]['policy_after']
            decisions.update(r['decisions'])
            settled=by_case[i] if arm==frozen and i>=97 else []
            if arm==frozen and i>=97:
                assert r['physical_calls_at_branch_creation']==len(settled) and r['physical_tokens_at_branch_creation']==sum(x['tokens'] for x in settled)
                assert sorted(x['logical_ordinal'] for x in settled)==list(range(r['cached_calls']+1,r['calls']+1))
            h=history_lookup[i,arm]
            assert h['logical_calls']==r['calls'] and h['historical']+len(settled)==r['calls']
        assert dict(decisions)==g['decisions']
    assert pairs[0][full]['before_hash']==pairs[0][frozen]['before_hash']
    assert evidence['checked_transitions']==total_steps and evidence['checked_receipt_occurrences']==total_calls
    paired=scores['paired']
    assert [r['index']+1 for r in pairs if r[full]['reward']>r[frozen]['reward']]==paired['wins']
    assert [r['index']+1 for r in pairs if r[full]['reward']<r[frozen]['reward']]==paired['losses']
    assert paired['ties']==114-len(paired['wins'])-len(paired['losses'])
    for key in ('calls','tokens','steps'):
        ds=[r[full][key]-r[frozen][key] for r in pairs]
        assert paired[key+'_full_minus_frozen']==dict(fewer=sum(i<0 for i in ds),equal=ds.count(0),more=sum(i>0 for i in ds),net=sum(ds))
    assert peer['successes']==peer['scored_by_arm']['ceri_graph_abc']==95 and peer['scheduled']==114
    assert set(peer['common_case_numbers']).issubset(peer['observed_feedback_case_numbers']) and len(peer['common_case_numbers'])==82
    assert len(lineage['actual_tool_counts'])==114 and lineage['cases_with_witnessed_graph_decisions']==sorted({e['target_case'] for e in lineage['events']})
    assert lineage['verified_witness_links']==sum(len(e['witnesses']) for e in lineage['events'])
    assert all(0<w['source_case']<e['target_case'] for e in lineage['events'] for w in e['witnesses'])
    for arm in (full,frozen):
        assert lineage['agent_tool_totals'][arm]=={k:sum(r[arm][k] for r in lineage['actual_tool_counts']) for k in ('total','quota_reads')}
    return dict(passed=True,scored=[scores['arms'][a]['successes'] for a in (full,frozen)],
                n=114,new_calls=len(keys),wire_tokens=scores['continuation']['tokens'],native_replays_recorded=evidence['native_replays'])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',nargs='?',type=Path,default=Path(__file__).resolve().parent.parent)
    print(json.dumps(verify(parser.parse_args().directory)),flush=True)
