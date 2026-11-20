"""Isolate task order in chronological Telecom RSI using the fixed later official base loader order."""
import argparse
from contextlib import contextmanager,ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

from audit import case_directory
from continue_study import FULL,FROZEN,HIST,ROOT,OUT as PRIOR,SHARED,original,load,save,sha,create_start,verified_inputs,verify_case


OUT=ROOT/'runs/tau2_telecom_official_order114_20261119_01'
ARMS=(FROZEN,FULL)


def order():
    _,p,original_rows,_=verified_inputs()
    split=load(PRIOR/'official_split/split_tasks.json')
    raw=load(PRIOR/'official_split/tasks.json')
    modern=raw['tasks'] if isinstance(raw,dict) else raw
    original_tasks=load(HIST/'src/tau2_v012_40f46d35/data/tau2/domains/telecom/tasks.json')
    assert len(original_rows)==len(original_tasks)==114
    by_id={t['id']:(r,t) for r,t in zip(original_rows,original_tasks,strict=True)}
    rows=[]
    membership=set(split['base'])
    for t in modern:
        if t['id'] in membership:
            prior,task=by_id[t['id']]
            assert task==t
            rows.append(dict(index=len(rows),case=prior['case'],original_index=prior['index']))
    assert len(rows)==len(membership)==114 and len({r['case'] for r in rows})==114
    assert sum(r['index']==r['original_index'] for r in rows)==17
    return p,rows


def pins():
    return {p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('continue_study.py'),
             PRIOR/'PROTOCOL.json',PRIOR/'EVIDENCE.json',PRIOR/'PAIRS.json',PRIOR/'PUBLIC_SPLIT.json',
             PRIOR/'official_split/split_tasks.json',PRIOR/'official_split/tasks.json',PRIOR/'official_split/environment.py')}


def plan():
    p,rows=order()
    OUT.mkdir(parents=True,exist_ok=False)
    audit=load(PRIOR/'EVIDENCE.json')
    assert audit['native_replays']==228 and all(sha(PRIOR/n)==h for n,h in audit['sha256'].items())
    proposal=dict(n=114,order=rows,code_and_inputs=pins(),native_source=original.code_pins(),
        native={k:p[k] for k in ('model','thinking','temperature','output_tokens','seed','max_steps','max_errors','role_call_caps','role_token_caps','max_native_calls','max_native_tokens','max_pairs_per_batch')},
        schedule='Keep the exact 114 original v0.1.2 tasks and executor; change only the traversal order to that returned by the later pinned official base loader (937fe68). Both arms begin as separate empty streams.',
        replay='Run frozen first against the one predeclared original frozen trajectory for its own task. Full uses the new same-task frozen trajectory. Verify messages, tools, model requests and database state before reusing any prefix. After first divergence, use only new live replies for that branch. Every response counts toward native logical caps. No alternate bank or outcome-based lookup.',
        updates='Only full learns after each finished task from its agent-visible dialogue. Each arm keeps its own execution and completed feedback. Original task indices are used only to find the reference, never to update memory.',
        primary='Native ALL successes on all114; paired score wins/losses/ties and full-minus-frozen differences in calls, tokens, actual quota reads and total tool actions. Compare direction to prior 114/114 and -44 calls/-493236 tokens. An order change also subjects divergent suffixes to fresh model draws; differences between trials cannot isolate order from sampling.',
        stopping='No retry on any interrupted or unknown request. Stop the paired run on a non-scored or budget-stopped branch, report the completed denominator and last known/unknown charges. No fabricated feedback.',
        first_trial='Same previously exposed public development tasks, original lower-level runtime. This test does not claim a fresh independent sample of dialogues or the collaborator exact protocol.',
        actual_cost_cny=None)
    save(OUT/'PROTOCOL.json',proposal)
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))
    print(json.dumps(dict(tasks=114,positions_unchanged=17,registered=True)),flush=True)


def verified():
    p,rows=order()
    plan=load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    assert plan['code_and_inputs']==pins() and rows==plan['order'] and plan['native_source']==original.code_pins()
    assert all(v==p[k] for k,v in plan['native'].items())
    return p,rows


def prior_frozen(row):
    return case_directory(dict(index=row['original_index'],case=row['case']),FROZEN)


class OrderBridge(original.OStudy.ReferenceBridge):
    def __init__(self,folder,parent,p):
        # Older receipts are relative to the old repository. Both November 19 runs use sibling-relative locations.
        owner=SHARED if parent.is_relative_to(ROOT) else HIST
        with patch.object(original.C,'ROOT',owner):
            super().__init__(folder,parent,p)

    def generate(self,*args,**kwargs):
        with patch.object(original.C,'ROOT',SHARED):
            return super().generate(*args,**kwargs)


@contextmanager
def transitions(folder):
    data=[json.loads(line) for line in (folder/'STATE_TRANSITIONS.jsonl').read_text(encoding='utf8').splitlines()]
    cursor=0
    native=original.API.Orchestrator.step
    def step(orch):
        nonlocal cursor
        result=native(orch)
        assert data[cursor]==dict(step=orch.step_count,from_role=orch.from_role.value,to_role=orch.to_role.value,
              agent_db_hash=orch.environment.get_db_hash(),user_db_hash=orch.environment.get_user_db_hash(),messages=len(orch.trajectory))
        cursor+=1
        return result
    with patch.object(original.API.Orchestrator,'step',step):
        yield data
    assert cursor==len(data)


def run_pair(base,row,p,streams):
    record=dict(index=row['index'],case=row['case'],original_index=row['original_index'])
    for arm in ARMS:
        folder=base/row['case']/arm
        reference=prior_frozen(row) if arm==FROZEN else base/row['case']/FROZEN
        before=deepcopy(streams[arm])
        v=original.execute(folder,row,p,streams[arm],arm==FULL,reference,OrderBridge)
        if v['status']!='scored' or v['unknown_reserved_tokens']:
            stop={k:v[k] for k in ('case','index','status','reward','error_type','new_calls','new_tokens','unknown_reserved_tokens')}
            save(base/'STOPPED.json',dict(arm=arm,**stop))
            raise original.StopNativeCase(str(stop))
        with transitions(folder) as checked:
            proof=verify_case(folder,row,p,before,arm==FULL,True)
        assert original.snapshot(before)==original.snapshot(streams[arm])
        record[arm]=dict(**proof,new_calls=v['new_calls'],new_tokens=v['new_tokens'],
                         cached_calls=v['cached_calls'],prefix_end=v['prefix_end'],transitions=len(checked))
        save(folder/'NATIVE_CHECK.json',record[arm])
    return record


def preflight():
    p,rows=verified()
    base=OUT/'preflight'
    assert not base.exists()
    with ExitStack() as guards:
        for method in ('connect','connect_ex'):
            guards.enter_context(patch.object(socket.socket,method,side_effect=AssertionError('Offline preflight')))
        # Both actors are empty on the first new task; a divergent initial control is detected before payment.
        guards.enter_context(patch.object(original.C.RoleBudgetBridge,'generate',side_effect=original.StopNativeCase('offline_preflight_divergence')))
        data=run_pair(base,rows[0],p,{a:original.fresh_stream() for a in ARMS})
    assert all(data[a]['new_calls']==0 for a in ARMS) and data[FULL]['before_hash']==data[FROZEN]['before_hash']
    save(OUT/'PREFLIGHT.json',dict(first=data,passed=True,protocol_sha256=sha(OUT/'PROTOCOL.json')))
    print(json.dumps(dict(passed=True,first_old_position=rows[0]['original_index']+1,new_calls=0)),flush=True)


def live():
    p,rows=verified()
    assert load(OUT/'PREFLIGHT.json')['protocol_sha256']==sha(OUT/'PROTOCOL.json')
    create_start(OUT/'STARTED.json',dict(protocol_sha256=sha(OUT/'PROTOCOL.json'),pid=os.getpid()))
    original.configure_key()
    streams={a:original.fresh_stream() for a in ARMS}
    records=[]
    size=p['max_pairs_per_batch']
    for start in range(0,len(rows),size):
        batch=rows[start:start+size]
        create_start(OUT/f'BATCH_{start:03d}_STARTED.json',dict(indices=[r['index'] for r in batch]))
        for row in batch:
            data=run_pair(OUT,row,p,streams)
            records.append(data)
            save(OUT/'PAIRS.json',records)
            print(json.dumps(dict(position=row['index']+1,rewards=[data[a]['reward'] for a in ARMS],
                         new_calls=sum(data[a]['new_calls'] for a in ARMS))),flush=True)
        save(OUT/f'BATCH_{start:03d}_DONE.json',dict(completed=len(records)))
    save(OUT/'LIVE_DONE.json',dict(n=len(records),pairs_sha256=sha(OUT/'PAIRS.json')))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('phase',choices=('plan','preflight','live'))
    try:
        {'plan':plan,'preflight':preflight,'live':live}[p.parse_args().phase]()
    except original.StopNativeCase as exc:
        print(exc.kind,flush=True)
        sys.exit(2)
