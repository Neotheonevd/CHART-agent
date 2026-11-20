"""Continue the recorded chronological Telecom experiment at its first undispatched request."""
import argparse
from contextlib import ExitStack
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get('COREX_RESEARCH_ROOT', HERE.parents[1])).resolve()
HIST = Path(os.environ.get('CERI_HISTORY_ROOT', ROOT.parent / 'ceri-research')).resolve()
SHARED = ROOT.parent
if HIST.parent != SHARED:
    raise ValueError('Stage the historical inputs and output repository as siblings.')
extension_file = HIST / 'src/tau2_chronological_offline_extension_20261118/study.py'
# A different legacy module is also named study. Give this entry point its own name.
spec = importlib.util.spec_from_file_location('telecom_chronological_extension', extension_file)
extension = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extension)
original = extension.original
PREFIX, EXT = extension.PREFIX, extension.OUT
OUT = ROOT / 'runs/tau2_telecom_learning114_20261119_01'
FULL, FROZEN = original.ARMS
load, save, sha = original.load, original.save, original.sha


def historical_result():
    assert sha(EXT / 'RESULT.json') == load(EXT / 'DONE.json')['result_sha256']
    result = load(EXT / 'RESULT.json')
    assert result['passed'] and result['summary'][FULL]['scored'] == 114
    assert result['matched_pairs'] == result['summary'][FROZEN]['scored'] == 97
    assert result['new_calls'] == result['unknown_api_requests'] == 0
    return result


def ancestry():
    return {str(p.relative_to(HIST)).replace('\\','/'): sha(p) for p in (
        extension_file, EXT / 'PROTOCOL.json', EXT / 'RESULT.json', extension.RECOVERY,
        PREFIX / 'PROTOCOL.json', PREFIX / 'PAIRS.json', PREFIX / 'AUDIT_097.json',
        PREFIX / 'SUMMARY.json', original.BASE / 'COHORT.json')}


def plan():
    p, rows, pairs = extension.inputs()
    result = historical_result()
    first = result['stopped'][FROZEN]
    assert first['index'] == len(pairs) == 97 and first['case'] == rows[97]['case']
    assert first['dispatched'] is False and first['received_historical_calls'] == 22
    assert len(rows) == len({r['case'] for r in rows}) == 114
    OUT.mkdir(exist_ok=False, parents=True)
    policy = {k:p[k] for k in ('model','thinking','temperature','output_tokens','seed','max_steps',
                                'max_errors','role_call_caps','role_token_caps','max_native_calls','max_native_tokens','max_pairs_per_batch')}
    protocol = dict(chronological_prefix=len(pairs), n=114, cases=[r['case'] for r in rows],
        new_arm=FROZEN, first_missing=first, historical_files=ancestry(), source_sha256=sha(Path(__file__)),
        native_source=original.code_pins(), native=policy, actual_cost_cny=None,
        references='Frozen uses the previously scored same-task full arm. Both streams start empty, carry their own feedback and execution forward, and never adopt state from a reference.',
        new_dispatch='Continue only at the exact previously undispatched request. Within each task reuse identical requests, native messages, actions and states until first divergence, then generate every later response. All reused calls count against the same native budgets.',
        stopping='No automatic retries. Stop the sequence on any unresolved, non-scored or budget-stopped task. An incomplete arm does not supply feedback.',
        primary='Official Telecom v0.1.2 ALL reward on each of the same 114 tasks. Record paired wins/losses/ties, both denominators, logical agent/user/judge calls, tokens and physical new receipts separately.',
        secondary='Record learning updates, realized decisions, shared prefix lengths and per-pair resource changes. No outcome-conditioned policy changes or case selection.',
        design='Public development cohort, common-response chronological ablation. Does not independently sample each arm. Collaborator scored95 of114 entries with a different protocol.')
    save(OUT/'PROTOCOL.json',protocol)
    save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=sha(OUT/'PROTOCOL.json')))
    print(json.dumps(dict(registered=True,cohort=len(rows),remaining=len(rows)-len(pairs))),flush=True)


def verified_inputs():
    protocol = load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json') == load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    assert sha(Path(__file__)) == protocol['source_sha256'] and ancestry() == protocol['historical_files']
    assert original.code_pins() == protocol['native_source']
    assert historical_result()['stopped'][FROZEN] == protocol['first_missing']
    p = load(PREFIX/'PROTOCOL.json')
    assert all(p[k] == v for k,v in protocol['native'].items())
    rows, pairs = load(original.BASE/'COHORT.json'), load(PREFIX/'PAIRS.json')
    assert [r['case'] for r in rows] == protocol['cases'] and len(pairs) == protocol['chronological_prefix']
    return protocol,p,rows,pairs


def preflight():
    protocol,p,rows,pairs = verified_inputs()
    target=OUT/'preflight'
    row=rows[len(pairs)]
    familiar=original.restore(PREFIX,rows,pairs,FROZEN)
    reference=EXT/row['case']/FULL
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):
            guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('Offline preflight')))
        result=original.execute(target,row,p,familiar,False,reference,extension.ArchiveBridge)
    assert result['error_type']=='offline_absent_response' and result['status']=='transport_stopped'
    assert result['new_calls']==result['unknown_reserved_tokens']==0
    found=load(target/'FIRST_MISSING.json')
    assert all(protocol['first_missing'][k]==v for k,v in found.items())
    assert result['cached_calls']==found['received_historical_calls']
    save(OUT/'PREFLIGHT.json',dict(passed=True, recalculated=found, native_prefix_calls=result['cached_calls'],
             frozen_own_state=original.digest(original.checkpoint(PREFIX/rows[96]['case']/FROZEN)['after']),
             protocol_sha256=sha(OUT/'PROTOCOL.json')))
    print(json.dumps(dict(preflight=True,**found)),flush=True)


def observed_first(live,model,messages,tools,tool_choice,kwargs):
    req=original.C.request(model,messages,tools,tool_choice,**kwargs)
    body,reservation=live.provider.prepare(req)
    return dict(request_sha256=original.digest(body),role=req['audit_role'],reservation=reservation)


class ReceiptBridge(original.OStudy.ReferenceBridge):
    def __init__(self,folder,parent,p):
        protocol=load(OUT/'PROTOCOL.json')
        expected=protocol['first_missing'] if folder.parent.name==protocol['first_missing']['case'] else None
        class Live(original.C.RoleBudgetBridge):
            def generate(live,model,messages,tools=None,tool_choice=None,**kwargs):
                if expected and live.provider.calls==0:
                    observed=observed_first(live,model,messages,tools,tool_choice,kwargs)
                    assert all(expected[k]==v for k,v in observed.items())
                    assert len(self.sequence)==expected['received_historical_calls']
                    save(folder/'FIRST_DISPATCH_CHECK.json',observed)
                return super().generate(model,messages,tools,tool_choice,**kwargs)
        super().__init__(folder,parent,p,live_factory=Live)

    def generate(self,*args,**kwargs):
        # A new sequence may mix two roots. Keep originals in place and record sibling-relative receipt paths.
        with patch.object(original.C,'ROOT',SHARED):
            return super().generate(*args,**kwargs)


def verify_case(folder,row,p,stream,learning,shared_paths):
    before=deepcopy(stream)
    with ExitStack() as guards:
        if shared_paths:
            guards.enter_context(patch.object(original.C,'ROOT',SHARED))
        proof=original.replay(folder,row,stream,learning)
        budget=original.logical_budget(folder,p)
    cp=proof['experience']
    original.advance(before,cp,row['index'],learning)
    assert original.snapshot(before)==original.snapshot(stream)
    return dict(reward=proof['reward'],policy_changed=cp['policy_changed'],observed=cp['observed'],
                before_hash=original.digest(cp['before']),after_hash=original.digest(cp['after']),
                policy_before=cp['before']['policy_hash'],policy_after=cp['after']['policy_hash'],**budget)


def create_start(path,data):
    with path.open('x',encoding='utf-8') as handle:
        json.dump(data,handle)


def live():
    protocol,p,rows,pairs=verified_inputs()
    pre=load(OUT/'PREFLIGHT.json')
    assert pre['passed'] and pre['protocol_sha256']==sha(OUT/'PROTOCOL.json')
    create_start(OUT/'LIVE_STARTED.json',dict(protocol_sha256=pre['protocol_sha256'],pid=os.getpid()))
    stream=original.restore(PREFIX,rows,pairs,FROZEN)
    assert original.digest(original.snapshot(stream))==pre['frozen_own_state']
    original.configure_key()
    complete=[]
    batch_size=protocol['native']['max_pairs_per_batch']
    for start in range(len(pairs),len(rows),batch_size):
        batch=rows[start:start+batch_size]
        create_start(OUT/f'BATCH_{start:03d}_STARTED.json',dict(indices=[r['index'] for r in batch]))
        for row in batch:
            folder=OUT/row['case']/FROZEN
            before=deepcopy(stream)
            value=original.execute(folder,row,p,stream,False,EXT/row['case']/FULL,ReceiptBridge)
            if value['status']!='scored' or value['unknown_reserved_tokens']:
                stop={k:value[k] for k in ('index','case','status','error_type','reward','new_calls','new_tokens','unknown_reserved_tokens')}
                save(OUT/'STOPPED.json',dict(**stop, completed=len(complete), no_retry=True))
                print(json.dumps(stop),flush=True)
                return 2
            checked=verify_case(folder,row,p,before,False,True)
            assert original.snapshot(before)==original.snapshot(stream)
            assert checked['calls']==value['calls'] and checked['tokens']==value['tokens']
            checked.update(index=row['index'],case=row['case'],new_calls=value['new_calls'],new_tokens=value['new_tokens'])
            save(folder/'NATIVE_REPLAY_CHECK.json',checked)
            complete.append(checked)
            save(OUT/'CONTINUATION.json',complete)
            print(json.dumps({k:checked[k] for k in ('index','reward','calls','new_calls','new_tokens')}),flush=True)
        save(OUT/f'BATCH_{start:03d}_DONE.json',dict(completed=len(complete)))
    assert len(complete)==17
    save(OUT/'LIVE_DONE.json',dict(complete=len(complete),sha256=sha(OUT/'CONTINUATION.json')))
    return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('plan','preflight','live'))
    phase=parser.parse_args().phase
    sys.exit({'plan':plan,'preflight':preflight,'live':live}[phase]())
