"""Rebuild reordered paired runs and separate physical November 19 replies from logical calls."""
from collections import Counter
from functools import lru_cache
import argparse
import json
import time

from compare import verify_wire
from continue_study import FROZEN,FULL,HIST,ROOT,SHARED,original,load,save,sha,verify_case
from lineage import agent_tool_counts
from order_trial import ARMS,OUT,PRIOR,prior_frozen,transitions,verified


@lru_cache(maxsize=16)
def sequence(folder):
    base=SHARED if folder.is_relative_to(ROOT) else HIST
    seq=[]
    for row in load(folder/'RESPONSE_SEQUENCE.json'):
        part=(base/row['origin']).resolve()
        assert part.is_relative_to(ROOT/'runs') or part.is_relative_to(HIST/'runs')
        receipt=verify_wire(part)
        assert receipt['tokens']==row['tokens'] and receipt['role']==row['role']
        assert receipt['request_file_sha256']==row['request_sha256'] and receipt['native_message_sha256']==row['native_message_sha256']
        seq.append((part,row['cached'],receipt))
    return seq


def task_audit(folder,reference,row,arm,stream,p,stored):
    with transitions(folder) as trail:
        proof=verify_case(folder,row,p,stream,arm==FULL,True)
    assert all(stored[k]==v for k,v in proof.items()) and len(trail)==stored['transitions']
    data=sequence(folder)
    prefix=stored['cached_calls']
    assert len(data)==stored['calls'] and sum(r['tokens'] for _,_,r in data)==stored['tokens']
    assert [cache for _,cache,_ in data]==[True]*prefix+[False]*(len(data)-prefix)
    ids=[r['response_id_sha256'] for _,_,r in data]
    bank=[r['response_id_sha256'] for _,_,r in sequence(reference)]
    assert len(set(ids))==len(ids) and ids[:prefix]==bank[:prefix] and not set(ids[prefix:])&set(bank)
    fresh=[]
    for i,(path,cached,r) in enumerate(data,1):
        assert (not cached)==path.is_relative_to(folder/'network/calls')
        if not cached:
            fresh.append(dict(arm=arm,index=row['index'],case=row['case'],logical_ordinal=i,**r))
    assert len(fresh)==stored['new_calls'] and sum(r['tokens'] for r in fresh)==stored['new_tokens']
    cp=original.checkpoint(folder)
    decisions=Counter(s['decision'] for s in cp['steps'] if s.get('planner_used'))
    assert all(0<=w<row['index'] for s in cp['steps'] for w in s.get('witness_tasks',[]))
    return dict(**stored,tool_usage=agent_tool_counts(folder),planner_decisions=dict(decisions),
                ordered_ids_hash=original.digest(ids)),fresh,{ident for ident in ids}


def committed_pairs(follow):
    consumed=[]
    while True:
        terminal=(OUT/'LIVE_DONE.json').exists() or (OUT/'STOPPED.json').exists()
        if not (follow or terminal):
            raise RuntimeError('The trial is running; use --follow to check each committed pair as it completes.')
        current=load(OUT/'PAIRS.json') if (OUT/'PAIRS.json').exists() else []
        assert current[:len(consumed)]==consumed
        for entry in current[len(consumed):]:
            consumed.append(entry)
            yield entry
        if terminal:
            return
        time.sleep(4)


def run(follow=False):
    p,rows=verified()
    controls=load(PRIOR/'PAIRS.json')
    streams={arm:original.fresh_stream() for arm in ARMS}
    fresh=[]
    cases=[]
    consumed=set()
    for position,record in enumerate(committed_pairs(follow)):
        row=rows[position]
        assert record['index']==position and record['case']==row['case']==controls[row['original_index']]['case']
        case=dict(**row)
        for arm in ARMS:
            folder=OUT/row['case']/arm
            ref=prior_frozen(row) if arm==FROZEN else folder.parent/FROZEN
            result,receipts,ids=task_audit(folder,ref,row,arm,streams[arm],p,record[arm])
            case[arm]=result
            fresh.extend(receipts)
            consumed.update(ids)
        cases.append(case)
        if (position+1)%24==0:
            print(json.dumps(dict(audited_pairs=position+1)),flush=True)
    stopped=load(OUT/'STOPPED.json') if (OUT/'STOPPED.json').exists() else None
    if stopped:
        assert not (OUT/'LIVE_DONE.json').exists() and len(cases)==stopped['index']
    else:
        assert load(OUT/'LIVE_DONE.json')['pairs_sha256']==sha(OUT/'PAIRS.json') and len(cases)==114
    assert len(fresh)==len({r['response_id_sha256'] for r in fresh})
    incomplete=[]
    if stopped:
        row=rows[len(cases)]
        for arm in ARMS:
            folder=OUT/row['case']/arm
            if not (folder/'CASE_SUMMARY.json').exists():
                continue
            v=load(folder/'CASE_SUMMARY.json')
            details={k:v[k] for k in ('status','reward','error_type','new_calls','new_tokens','unknown_reserved_tokens')}
            if details['status']=='scored':
                assert arm==FROZEN
                result,receipts,ids=task_audit(folder,prior_frozen(row),row,arm,streams[arm],p,load(folder/'NATIVE_CHECK.json'))
                fresh.extend(receipts)
                consumed.update(ids)
            else:
                raw=folder/'network/api.json'
                ledger=load(raw)['receipts'] if raw.exists() else []
                for item in ledger:
                    if item['status']=='COMPLETE':
                        part=folder/'network/calls'/f"call_{item['call_index']:04}_{item['audit_role']}"
                        receipt=verify_wire(part)
                        fresh.append(dict(arm=arm,index=row['index'],case=row['case'],logical_ordinal=v['cached_calls']+item['call_index'],**receipt))
                details['requests_by_status']=dict(Counter(i['status'] for i in ledger))
            incomplete.append(dict(arm=arm,index=row['index'],case=row['case'],**details))
    aggregate={}
    for arm in ARMS:
        data=[d[arm] for d in cases]
        aggregate[arm]=dict(paired_scored=len(data),paired_successes=sum(d['reward']==1 for d in data),
                scored=len(data)+sum(v['arm']==arm and v['status']=='scored' for v in incomplete),
                successes=sum(d['reward']==1 for d in data)+sum(v['arm']==arm and v['reward']==1 for v in incomplete),
                logical_calls_on_pairs=sum(d['calls'] for d in data),logical_tokens_on_pairs=sum(d['tokens'] for d in data),
                issued_tools=sum(d['tool_usage']['total'] for d in data),quota_reads=sum(d['tool_usage']['quota_reads'] for d in data),
                policy_updates=[d['index']+1 for d in cases if d[arm]['policy_changed']],planner_triggered_tasks=sum(bool(d['planner_decisions']) for d in data),
                diverged_from_fixed_reference=sum(d['prefix_end'] is not None for d in data))
    differences={}
    for metric in ('calls','tokens'):
        deltas=[r[FULL][metric]-r[FROZEN][metric] for r in cases]
        differences[metric]=dict(net=sum(deltas),less=sum(n<0 for n in deltas),more=sum(n>0 for n in deltas),equal=deltas.count(0))
    original_comparison={arm:dict(changed_rewards=[r['index']+1 for r in cases if r[arm]['reward']!=controls[r['original_index']][arm]['reward']],
                model_calls_delta=sum(r[arm]['calls']-controls[r['original_index']][arm]['calls'] for r in cases),
                model_tokens_delta=sum(r[arm]['tokens']-controls[r['original_index']][arm]['tokens'] for r in cases)) for arm in ARMS}
    assert len(fresh)==len({r['response_id_sha256'] for r in fresh})
    scores=dict(scheduled=114,matched=len(cases),stopped=stopped,incomplete=incomplete,arms=aggregate,
                wins=[r['index']+1 for r in cases if r[FULL]['reward']>r[FROZEN]['reward']],losses=[r['index']+1 for r in cases if r[FULL]['reward']<r[FROZEN]['reward']],
                full_minus_frozen=differences,old_order_comparison_on_same_cases=original_comparison,
                new_complete_calls=len(fresh),new_usage_tokens=sum(r['tokens'] for r in fresh),
                unknown_reserved_tokens=sum(r['unknown_reserved_tokens'] for r in incomplete),
                unique_consumed_responses_on_scored_paths=len(consumed),actual_cost_cny=None,independent_pair_sampling=False)
    save(OUT/'CASES.json',cases)
    save(OUT/'RECEIPTS_HASHED.json',fresh)
    save(OUT/'SCORES.json',scores)
    names=('SCORES.json','CASES.json','RECEIPTS_HASHED.json','PROTOCOL.json','PROTOCOL_FROZEN.json','PREFLIGHT.json')
    save(OUT/'CHECKS.json',dict(native_replays=2*len(cases)+sum(r['status']=='scored' for r in incomplete),
             transitions_on_pairs=sum(r[arm]['transitions'] for r in cases for arm in ARMS),
             logical_calls_on_pairs=sum(r[arm]['calls'] for r in cases for arm in ARMS),sha256={name:sha(OUT/name) for name in names}))
    print(json.dumps(scores),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--follow',action='store_true')
    run(cli.parse_args().follow)
