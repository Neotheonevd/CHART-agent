"""Independently recalculate the official-order release from its published case rows."""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path


def verify(base):
    def read(name):
        return json.loads((base/name).read_bytes())
    checks=read('CHECKS.json')
    for name,expected in checks['sha256'].items():
        assert sha256((base/name).read_bytes()).hexdigest()==expected,name
    protocol=read('PROTOCOL.json')
    assert read('PROTOCOL_FROZEN.json')['sha256']==read('PREFLIGHT.json')['protocol_sha256']==checks['sha256']['PROTOCOL.json']
    rows=read('CASES.json')
    scores=read('SCORES.json')
    physical=read('RECEIPTS_HASHED.json')
    small=read('SMALL_FRAME.json')
    small_rows=small['cases']
    assert len({r['id_sha256'] for r in small_rows})==len(small_rows)==small['small_n']==20
    assert sum(r['in_base_by_id'] for r in small_rows)==small['shared_ids']==0
    assert sum(r['in_base_by_initial_state'] for r in small_rows)==small['small_tasks_with_base_initial_state']==0
    assert len({r['initial_state_sha256'] for r in small_rows})==small['distinct_small_initial_states']==19
    assert len(rows)==scores['matched'] and (len(rows)==114 or scores['stopped'])
    assert len({r['case'] for r in protocol['order']})==len({r['original_index'] for r in protocol['order']})==114
    assert sum(r['index']==r['original_index'] for r in protocol['order'])==17
    assert all({k:r[k] for k in ('index','case','original_index')}==protocol['order'][i] for i,r in enumerate(rows))
    assert len({r['response_id_sha256'] for r in physical})==len(physical)==scores['new_complete_calls']
    assert sum(r['tokens'] for r in physical)==scores['new_usage_tokens']
    by_arm=defaultdict(list)
    for r in physical:
        assert r['http_status']==200 and r['response_model']==protocol['native']['model'] and r['tokens']==r['prompt_tokens']+r['completion_tokens']
        assert protocol['order'][r['index']]['case']==r['case']
        by_arm[r['index'],r['arm']].append(r)
    arms=('frozen_learning','full_learning')
    for arm in arms:
        data=[r[arm] for r in rows]
        score=scores['arms'][arm]
        assert sum(r['reward']==1 for r in data)==score['paired_successes'] and len(data)==score['paired_scored']
        assert sum(r['calls'] for r in data)==score['logical_calls_on_pairs'] and sum(r['tokens'] for r in data)==score['logical_tokens_on_pairs']
        assert sum(r['tool_usage']['total'] for r in data)==score['issued_tools'] and sum(r['tool_usage']['quota_reads'] for r in data)==score['quota_reads']
        assert [i+1 for i,r in enumerate(data) if r['policy_changed']]==score['policy_updates']
        assert sum(bool(r['planner_decisions']) for r in data)==score['planner_triggered_tasks']
        for i,r in enumerate(data):
            assert not i or r['before_hash']==data[i-1]['after_hash']
            assert r['policy_changed']==(r['policy_before']!=r['policy_after'])
            calls=by_arm[i,arm]
            assert len(calls)==r['new_calls'] and sum(v['tokens'] for v in calls)==r['new_tokens']
            assert sorted(v['logical_ordinal'] for v in calls)==list(range(r['cached_calls']+1,r['calls']+1))
            assert sum(r['roles'].values())==r['calls']<=protocol['native']['max_native_calls'] and r['tokens']<=protocol['native']['max_native_tokens']
    if rows:
        assert rows[0][arms[0]]['before_hash']==rows[0][arms[1]]['before_hash']
    for key in ('calls','tokens'):
        diff=[r[arms[1]][key]-r[arms[0]][key] for r in rows]
        assert scores['full_minus_frozen'][key]==dict(net=sum(diff),less=sum(n<0 for n in diff),more=sum(n>0 for n in diff),equal=diff.count(0))
    assert scores['wins']==[i+1 for i,r in enumerate(rows) if r[arms[1]]['reward']>r[arms[0]]['reward']]
    assert scores['losses']==[i+1 for i,r in enumerate(rows) if r[arms[1]]['reward']<r[arms[0]]['reward']]
    assert checks['transitions_on_pairs']==sum(r[a]['transitions'] for r in rows for a in arms)
    assert checks['logical_calls_on_pairs']==sum(r[a]['calls'] for r in rows for a in arms)
    assert checks['native_replays']==2*len(rows)+sum(r['status']=='scored' for r in scores['incomplete'])
    return dict(passed=True,matched=len(rows),successes={a:scores['arms'][a]['successes'] for a in arms},
                new_calls=len(physical),new_tokens=scores['new_usage_tokens'],complete=len(rows)==114)


if __name__=='__main__':
    cli=ArgumentParser()
    cli.add_argument('directory',nargs='?',type=Path,default=Path(__file__).resolve().parent.parent/'order')
    print(json.dumps(verify(cli.parse_args().directory)),flush=True)
