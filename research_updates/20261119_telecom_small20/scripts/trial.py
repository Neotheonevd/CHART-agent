"""Run separately seeded official small tasks with frozen memory and native paired rollouts."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import argparse
import json
import os
import socket
import subprocess
import sys
from unittest.mock import patch

from protocol import ARMS, HERE, INPUTS, OUT, PARENTS, SHARED, load, original, plan, save, sha, starting_state, stock, verified
from compare import verify_wire
from continue_study import create_start
from lineage import agent_tool_counts
from order_trial import transitions
from v28_rsi import tau2_persistent_repair as quota


@contextmanager
def variant(arm):
    counts=Counter()
    native_credit=quota.reuse_credit
    def credit(history,stream):
        candidate=native_credit(history,stream)
        if candidate:
            counts['eligible_turns']+=1
            if arm != 'no_quota_reuse':
                counts['enabled_turns']+=1
        return None if arm=='no_quota_reuse' else candidate
    with ExitStack() as stack:
        stack.enter_context(patch.object(quota,'reuse_credit',credit))
        stack.enter_context(patch.object(original.C,'ROOT',SHARED))
        stack.enter_context(patch.object(original.C,'BASE',INPUTS))
        stack.enter_context(patch.object(original,'BASE',INPUTS))
        if arm=='stock':
            stack.enter_context(patch.object(original.A,'participants',stock.participants))
        yield counts


def inputs(row):
    folder=INPUTS/row['case']
    for name,key in [('INFERENCE_TASK','inference_sha256'),('EVALUATOR_PRIVATE_TASK','evaluator_sha256')]:
        assert sha(folder/(name+'.json'))==row[key]
    return tuple(original.N.Task.model_validate(load(folder/(stem+'.json')))
                 for stem in ('INFERENCE_TASK','EVALUATOR_PRIVATE_TASK'))


def branch(folder,row,arm,p):
    safe,task=inputs(row)
    stream=starting_state(arm)
    with variant(arm) as events:
        if arm=='stock':
            value=original.A.run_branch(folder,safe,task,stream,row['index'],False,p)
            if value['status']=='scored':
                sequence=[]
                for part in sorted((folder/'network/calls').glob('call_*')):
                    receipt=verify_wire(part)
                    sequence.append(dict(origin=str(part.relative_to(SHARED)),cached=False,role=receipt['role'],
                                         request_sha256=receipt['request_file_sha256'],native_message_sha256=receipt['native_message_sha256'],tokens=receipt['tokens']))
                assert len(sequence)==value['calls'] and sum(s['tokens'] for s in sequence)==value['tokens']
                save(folder/'RESPONSE_SEQUENCE.json',sequence)
        else:
            reference=folder.parent/PARENTS[arm]
            value=original.execute(folder,row,p,stream,False,reference)
    save(folder/'QUOTA_EVENTS.json',dict(events))
    return value


def audit_arm(folder,row,arm,p):
    stream=starting_state(arm)
    before=original.snapshot(stream,execution=False)
    with variant(arm) as events, transitions(folder) as steps:
        proof=original.replay(folder,row,stream,False)
        budget=original.logical_budget(folder,p)
    cp=proof['experience']
    assert not cp['observed'] and not cp['learning'] and not cp['policy_changed']
    assert original.snapshot(stream,execution=False)==before and dict(events)==load(folder/'QUOTA_EVENTS.json')
    assert len(stream.seen)==(0 if arm in ('stock','empty') else 114)
    witnesses=sorted({i for step in cp['steps'] for i in step.get('witness_tasks',[])})
    assert all(0<=i<114 for i in witnesses)
    decisions=Counter(s['decision'] for s in cp['steps'] if s.get('planner_used'))
    summary=load(folder/'CASE_SUMMARY.json')
    seq=load(folder/'RESPONSE_SEQUENCE.json')
    source_ids=[]; fresh=[]
    for ordinal,item in enumerate(seq,1):
        part=(SHARED/item['origin']).resolve()
        assert part.is_relative_to(folder.parent) and (not item['cached'])==part.is_relative_to(folder/'network/calls')
        receipt=verify_wire(part)
        assert item['role']==receipt['role'] and item['tokens']==receipt['tokens']
        assert item['request_sha256']==receipt['request_file_sha256'] and item['native_message_sha256']==receipt['native_message_sha256']
        source_ids.append(receipt['response_id_sha256'])
        if not item['cached']:
            fresh.append(dict(logical_ordinal=ordinal,**receipt))
    prefix=summary.get('cached_calls',0)
    assert [x['cached'] for x in seq]==[True]*prefix+[False]*(len(seq)-prefix)
    assert len(seq)==budget['calls']==len(set(source_ids))
    assert len(fresh)==summary['new_calls'] and sum(v['tokens'] for v in fresh)==summary['new_tokens']
    if arm!='stock':
        parent=load(folder.parent/PARENTS[arm]/'VERIFIED.json')['receipt_ids']
        assert source_ids[:prefix]==parent[:prefix] and not set(parent)&set(source_ids[prefix:])
    return dict(status=summary['status'],termination=summary['termination'],reward=proof['reward'],**budget,
                fresh_calls=len(fresh),fresh_tokens=summary['new_tokens'],cached_calls=prefix,prefix_end=summary.get('prefix_end'),
                transitions=len(steps),tools=agent_tool_counts(folder),policy_hash=cp['before']['policy_hash'],
                retrieved_source_tasks=witnesses,planner_actions=dict(decisions),quota_events=dict(events),
                receipt_ids=source_ids,receipts=fresh)


def preflight():
    spec=verified(); row=spec['cases'][0]; safe,task=inputs(row)
    target=OUT/'preflight'; target.mkdir(exist_ok=False)
    observations=[]
    def stop(bridge,model,messages,tools=None,tool_choice=None,**kwargs):
        req=original.C.request(model,messages,tools,tool_choice,**kwargs)
        body,_=bridge.provider.prepare(req)
        observations.append(dict(role=req['audit_role'],body_sha256=original.digest(body)))
        raise original.StopNativeCase('preflight_before_dispatch')
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):
            guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('offline preflight')))
        guards.enter_context(patch.object(original.A.PrefixBudgetBridge,'generate',stop))
        for arm in ARMS:
            with variant(arm),original.V.active('full'):
                value=original.A.run_branch(target/arm,safe,task,starting_state(arm),row['index'],False,spec['native'])
            assert value['error_type']=='preflight_before_dispatch' and value['new_calls']==0
    assert len(observations)==len(ARMS) and all(v==observations[0] for v in observations)
    save(OUT/'PREFLIGHT.json',dict(arms=list(ARMS),matched_request=observations[0],native_cases_checked=len(spec['cases']),
                                   protocol_sha256=sha(OUT/'PROTOCOL.json'),new_calls=0))
    print('Preflight passed for seven arms with zero dispatched requests.',flush=True)


def run_case(number):
    spec=verified(); row=spec['cases'][number-1]
    assert 1<=number<=len(spec['cases']) and row['ordinal']==number
    assert load(OUT/'PREFLIGHT.json')['protocol_sha256']==sha(OUT/'PROTOCOL.json')
    assert (OUT/'GITHUB_protocol.json').is_file()
    folder=OUT/row['case']; folder.mkdir(exist_ok=False)
    create_start(folder/'STARTED.json',dict(ordinal=number,pid=os.getpid(),protocol=sha(OUT/'PROTOCOL.json')))
    original.configure_key()
    statuses={}
    for arm in ARMS:
        if arm in PARENTS and statuses[PARENTS[arm]]!='scored':
            statuses[arm]='missing_reference'
            continue
        target=folder/arm
        value=branch(target,row,arm,spec['native'])
        statuses[arm]=value['status']
        if value['status']!='scored' or value['unknown_reserved_tokens']:
            statuses[arm]='unresolved'
            save(target/'STOPPED.json',{k:value.get(k) for k in ('status','error_type','unknown_reserved_tokens','new_calls','new_tokens')})
            continue
        proof=audit_arm(target,row,arm,spec['native'])
        save(target/'VERIFIED.json',proof)
    save(folder/'DONE.json',dict(ordinal=number,statuses=statuses))
    print(json.dumps(dict(ordinal=number,statuses=statuses)),flush=True)


def live(workers):
    spec=verified()
    assert 1<=workers<=spec['native']['max_pairs_per_batch']
    assert load(OUT/'PREFLIGHT.json')['protocol_sha256']==sha(OUT/'PROTOCOL.json') and (OUT/'GITHUB_protocol.json').exists()
    create_start(OUT/'STARTED.json',dict(workers=workers,pid=os.getpid(),protocol_sha256=sha(OUT/'PROTOCOL.json')))
    # Each process owns one environment, model router, policy dispatch context, and case ledger.
    def run(row):
        cmd=[sys.executable,'-X','utf8','-B',str(HERE/'trial.py'),'case','--number',str(row['ordinal'])]
        return subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8')
    errors={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs={pool.submit(run,row):row for row in spec['cases']}
        for job in as_completed(jobs):
            row=jobs[job]; completed=job.result()
            if completed.returncode:
                errors[row['case']]=completed.stderr[-1800:]
                save(OUT/'WORKER_ERRORS.json',errors)
            print(json.dumps(dict(finished=row['ordinal'],exit=completed.returncode)),flush=True)
    save(OUT/'RUN_ENDED.json',dict(tasks=len(spec['cases']),worker_errors=list(errors)))
    return int(bool(errors))


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('phase',choices=('plan','preflight','live','case'))
    parser.add_argument('--number',type=int); parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    if args.phase=='plan': plan()
    elif args.phase=='preflight': preflight()
    elif args.phase=='case': run_case(args.number)
    else: sys.exit(live(args.workers))
