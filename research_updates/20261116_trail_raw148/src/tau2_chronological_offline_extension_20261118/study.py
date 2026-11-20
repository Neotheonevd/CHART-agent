"""Continue own-state streams only while every required model reply already exists."""
from collections import Counter
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
import argparse
import json
import socket
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'tau2_chronological_20261117'))
import online_study as original

ROOT=original.ROOT
PREFIX=ROOT/'runs/tau2_chronological114_live_20261117_01'
OUT=ROOT/'runs/tau2_chronological_offline_extension_20261118_01'
RECOVERY=ROOT/'runs/tau2_chronological_checkpoint_recovery97_20261118_01/RESULT.json'
sha,save,load=original.sha,original.save,original.load


class ArchiveBridge(original.OStudy.ReferenceBridge):
    def __init__(self,folder,parent,p):
        def unavailable(*args,**kwargs):
            raise original.StopNativeCase('offline_absent_response')
        super().__init__(folder,parent,p,live_factory=unavailable)

    def generate(self,model,messages,tools=None,tool_choice=None,**kwargs):
        try:
            return super().generate(model,messages,tools,tool_choice,**kwargs)
        except original.StopNativeCase as exc:
            if exc.kind=='offline_absent_response':
                request=original.C.request(model,messages,tools,tool_choice,**kwargs)
                body,reserve=self.dry.prepare(request)
                save(self.folder/'FIRST_MISSING.json',dict(request_sha256=original.digest(body),role=request['audit_role'],
                     reservation=reserve,received_historical_calls=len(self.sequence),dispatched=False))
            raise


def inputs():
    p,rows=original.verify(PREFIX)
    audit=load(PREFIX/'AUDIT_097.json')
    assert audit['passed'] and audit['own_chronological_chains'] and audit['paths']==194
    assert not audit['complete'] and audit['pairs_sha256']==sha(PREFIX/'PAIRS.json')
    assert audit['summary_sha256']==sha(PREFIX/'SUMMARY.json')
    assert load(RECOVERY)['passed'] and load(PREFIX/'BATCH_013_DONE.json')['proof_sha256']==sha(RECOVERY)
    pairs=load(PREFIX/'PAIRS.json')
    assert len(pairs)==97
    return p,rows,pairs


def prepare(out):
    _,rows,pairs=inputs()
    assert out.is_relative_to(ROOT/'runs')
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(prefix_pairs=len(pairs),cohort=114,cases=[r['case'] for r in rows[97:]],
        parent_protocol=sha(PREFIX/'PROTOCOL.json'),prefix_audit=sha(PREFIX/'AUDIT_097.json'),
        prefix_pairs_sha256=sha(PREFIX/'PAIRS.json'),code_sha256=sha(Path(__file__)),
        source_code=original.code_pins(),new_calls_allowed=0,
        order='Carry each corrected arm forward in official order from its own verified97-task prefix. Full references the predeclared original full-candidate path. Control references the new same-task full path. Both use the exact native chronological runner.',
        stopping='Each arm stops at its first unavailable request. Never substitute an answer, change references or treat the unperformed remainder as scored. Full may continue after its control stops because it never receives control state or output.',
        report='Report each scored denominator, matched pairs and all unscored cases. A full-only114 result, if executable, proves a chronological outcome for that arm only under shared archived responses. Original live paired run remains97.')
    save(out/'PROTOCOL.json',protocol)
    save(out/'PROTOCOL_FROZEN.json',dict(sha256=sha(out/'PROTOCOL.json')))
    print(json.dumps(dict(prepared=True,remaining=17)))


def run(out):
    p,rows,pairs=inputs()
    protocol=load(out/'PROTOCOL.json')
    assert sha(out/'PROTOCOL.json')==load(out/'PROTOCOL_FROZEN.json')['sha256']
    assert protocol['code_sha256']==sha(Path(__file__)) and protocol['source_code']==original.code_pins()
    assert protocol['cases']==[r['case'] for r in rows[97:]] and protocol['prefix_audit']==sha(PREFIX/'AUDIT_097.json')
    assert not (out/'STARTED.json').exists()
    save(out/'STARTED.json',dict(new_calls=0))
    streams={a:original.restore(PREFIX,rows,pairs,a) for a in original.ARMS}
    records={a:[] for a in original.ARMS}
    stopped={}
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):
            guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('Archive-only run')))
        for row in rows[97:]:
            for arm in original.ARMS:
                if arm in stopped:
                    continue
                if arm=='frozen_learning' and 'full_learning' in stopped:
                    stopped[arm]=dict(index=row['index'],reason='same_task_full_reference_unavailable')
                    continue
                reference=original.source_reference(row) if arm=='full_learning' else out/row['case']/'full_learning'
                folder=out/row['case']/arm
                before=deepcopy(streams[arm])
                result=original.execute(folder,row,p,streams[arm],arm=='full_learning',reference,ArchiveBridge)
                assert result['new_calls']==result['new_tokens']==result['unknown_reserved_tokens']==0
                if result['error_type']=='offline_absent_response':
                    assert result['status']=='transport_stopped' and result['reward'] is None
                    stopped[arm]=dict(index=row['index'],case=row['case'],reason=result['error_type'],
                                      **load(folder/'FIRST_MISSING.json'))
                    continue
                assert result['status']=='scored',result
                proof=original.replay(folder,row,deepcopy(before),arm=='full_learning')
                cp=proof['experience']
                assert original.snapshot(original.advance(before,cp,row['index'],arm=='full_learning'))==original.snapshot(streams[arm])
                budget=original.logical_budget(folder,p)
                assert budget['calls']==result['calls'] and budget['tokens']==result['tokens']
                records[arm].append(dict(index=row['index'],case=row['case'],reward=proof['reward'],
                    after_hash=original.digest(cp['after']),before_hash=original.digest(cp['before']),
                    policy_changed=cp['policy_changed'],**budget))
    prefix=load(PREFIX/'SUMMARY.json')
    summary={}
    for arm,suffix in records.items():
        group=prefix['arms'][arm]
        summary[arm]=dict(scored=group['scored']+len(suffix),successes=group['successes']+sum(r['reward']==1 for r in suffix),
                          logical_calls=group['logical_calls']+sum(r['calls'] for r in suffix),
                          logical_tokens=group['logical_tokens']+sum(r['tokens'] for r in suffix),
                          policy_updates=group['policy_updates']+sum(r['policy_changed'] for r in suffix),
                          remaining=114-group['scored']-len(suffix))
    wins=list(prefix['original_pair']['wins']);losses=list(prefix['original_pair']['losses'])
    for row in records['full_learning']:
        reward=load(original.BASE/row['case']/'full_learning/CASE_SUMMARY.json')['reward']
        if row['reward']>reward:
            wins.append(row['case'])
        if row['reward']<reward:
            losses.append(row['case'])
    result=dict(passed=True,new_calls=0,unknown_api_requests=0,summary=summary,stopped=stopped,
                matched_pairs=min(g['scored'] for g in summary.values()),additional=records,
                full_vs_original=dict(wins=wins,losses=losses,ties=summary['full_learning']['scored']-len(wins)-len(losses)),
                protocol_sha256=sha(out/'PROTOCOL.json'),prefix_audit_sha256=sha(PREFIX/'AUDIT_097.json'),
                actual_cost_cny=None,shared_responses=True,independent_sampling=False)
    save(out/'RESULT.json',result)
    save(out/'DONE.json',dict(result_sha256=sha(out/'RESULT.json'),passed=True))
    print(json.dumps({k:v for k,v in result.items() if k!='additional'}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=('prepare','run'))
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    {'prepare':prepare,'run':run}[args.phase](args.out.resolve())
