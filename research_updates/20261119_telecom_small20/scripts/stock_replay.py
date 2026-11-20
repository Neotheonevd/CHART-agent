"""Match offline replay of the unmodified stock agent to its unmodified feedback extractor."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
import argparse
import json
import os
import subprocess
import sys
import time
from unittest.mock import patch

from protocol import ARMS, HERE, OUT, PARENTS, load, original, save, sha, verified
from trial import audit_arm, branch, create_start


def audit_exact(folder,row,arm,p):
    if arm!='stock':
        return audit_arm(folder,row,arm,p)
    # Legacy replay unconditionally enables CERI's four feedback corrections, but stock live never does.
    # Preserve replay's message, state, detailed reward, wire/usage and entire checkpoint equality checks.
    with patch.object(original.V,'active',side_effect=lambda version:nullcontext()):
        return audit_arm(folder,row,arm,p)


def check_finished_worker(row,error,p):
    base=OUT/row['case']; folder=base/'stock'
    assert 'assert cp==checkpoint(folder)' in error
    stopped=load(folder/'CASE_SUMMARY.json')
    assert stopped['status']=='scored' and stopped['unknown_reserved_tokens']==0
    assert (folder/'EXPERIENCE.json').is_file() and not (folder/'VERIFIED.json').exists()
    assert all(not (base/a).exists() for a in ARMS[1:])
    proof=audit_exact(folder,row,'stock',p)
    assert proof['calls']==stopped['new_calls']
    create_start(base/'RECOVERY_AUTHORIZED.json',dict(ordinal=row['ordinal'],stock_summary=sha(folder/'CASE_SUMMARY.json'),
                 stock_checkpoint=sha(folder/'EXPERIENCE.json'),stock_ledger=sha(folder/'network/api.json')))


def one(ordinal):
    spec=verified(); row=spec['cases'][ordinal-1]; base=OUT/row['case']
    assert load(base/'RECOVERY_AUTHORIZED.json')['ordinal']==ordinal
    create_start(base/'RECOVERY_STARTED.json',dict(pid=os.getpid(),protocol=sha(OUT/'PROTOCOL.json')))
    checked=audit_exact(base/'stock',row,'stock',spec['native'])
    assert not (base/'stock/VERIFIED.json').exists()
    save(base/'stock/VERIFIED.json',checked)
    original.configure_key(); statuses={'stock':'scored'}
    for arm in ARMS[1:]:
        if statuses[PARENTS[arm]]!='scored':
            statuses[arm]='missing_reference';continue
        folder=base/arm; assert not folder.exists()
        result=branch(folder,row,arm,spec['native'])
        if result['status']=='scored' and not result['unknown_reserved_tokens']:
            save(folder/'VERIFIED.json',audit_exact(folder,row,arm,spec['native'])); statuses[arm]='scored'
        else:
            statuses[arm]='unresolved'
            save(folder/'STOPPED.json',{k:result.get(k) for k in ('status','error_type','unknown_reserved_tokens','new_calls','new_tokens')})
    save(base/'DONE.json',dict(ordinal=ordinal,statuses=statuses))
    print(json.dumps(dict(ordinal=ordinal,status=statuses)),flush=True)


def recover():
    spec=verified(); jobs={}
    records=dict(source_sha256=sha(HERE/'stock_replay.py'),
                 protocol_sha256=sha(OUT/'PROTOCOL.json'),raw_stock_requests_resent=0,
                 reason='Original stock agent and scorer had finished. The offline feedback checker mistakenly activated the CERI extractor only during stock replay. Replaying with the original unmodified extractor exactly reproduces the recorded checkpoint, messages, database states, model calls and full official reward. Only previously unstarted children may dispatch fresh replies.')
    create_start(OUT/'STOCK_REPLAY_RECOVERY_STARTED.json',records)
    def worker(row):
        subprocess.run([sys.executable,'-X','utf8','-B',str(HERE/'stock_replay.py'),'--ordinal',str(row['ordinal'])],check=True)
    with ThreadPoolExecutor(max_workers=5) as pool:
        while True:
            ended=(OUT/'RUN_ENDED.json').exists(); errors=load(OUT/'WORKER_ERRORS.json')
            for row in spec['cases']:
                if row['case'] in errors and row['ordinal'] not in jobs:
                    check_finished_worker(row,errors[row['case']],spec['native'])
                    jobs[row['ordinal']]=pool.submit(worker,row)
            if ended:
                assert set(errors)==set(load(OUT/'RUN_ENDED.json')['worker_errors']); break
            time.sleep(3)
        for job in jobs.values(): job.result()
    save(OUT/'STOCK_REPLAY_RECOVERY.json',dict(ordinals=sorted(jobs),**records))


if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('--ordinal',type=int); args=cli.parse_args()
    if args.ordinal: one(args.ordinal)
    else: recover()
