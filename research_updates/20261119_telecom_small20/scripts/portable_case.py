"""Operate a separately staged deployment using the same frozen treatments and original native participants."""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
from unittest.mock import patch

from protocol import ARMS,HERE,INPUTS,OUT,PARENTS,get_tasks_small,load,original,save,sha,stock
from stock_replay import audit_exact
from trial import branch,create_start


def reproduce_bytes(path,data,pin):
    raw=json.dumps(data,ensure_ascii=False,indent=2).encode()
    for encoded in (raw,raw.replace(b'\n',b'\r\n')):
        if sha256(encoded).hexdigest()==pin:
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as f: f.write(encoded)
            return
    raise ValueError('The public input does not match the sealed bytes at '+path.name)


def specification():
    p=load(OUT/'PROTOCOL.json')
    assert sha(OUT/'PROTOCOL.json')==load(OUT/'PROTOCOL_FROZEN.json')['sha256']
    assert sha(OUT/'DEPLOYMENT_STATE.json')==p['training']['state_sha256']
    assert {n:sha(HERE/n) for n in p['code']}==p['code']
    norm=lambda pins:{k.replace('\\','/'):v for k,v in pins.items()}
    assert norm(original.code_pins())==norm(p['native_source'])
    return p


def prepare():
    p=specification(); env=original.N.get_environment()
    for row,t in zip(p['cases'],get_tasks_small(),strict=True):
        case='task_'+sha256(t.id.encode()).hexdigest()[:16]
        safe=stock.inference_task(t).model_copy(update={'id':case})
        assert row['case']==case
        a,u=stock.participants(safe,env); c,v=original.A.participants(safe,env)
        assert a.system_prompt==c.system_prompt and u.system_prompt==v.system_prompt
        assert original.digest([a.system_prompt,u.system_prompt])==row['opening_prompts_sha256']
        reproduce_bytes(INPUTS/case/'INFERENCE_TASK.json',safe.model_dump(mode='json'),row['inference_sha256'])
        reproduce_bytes(INPUTS/case/'EVALUATOR_PRIVATE_TASK.json',t.model_dump(mode='json'),row['evaluator_sha256'])
    print('Rebuilt all 20 public inputs and opening prompts. Paid requests: 0.',flush=True)


def run_one(ordinal):
    p=specification(); row=p['cases'][ordinal-1]; base=OUT/row['case']; base.mkdir(exist_ok=False)
    assert 1<=ordinal<=20; assert os.path.isfile(os.environ['COREX_ENV_FILE'])
    create_start(base/'STARTED.json',dict(ordinal=ordinal,pid=os.getpid(),protocol=sha(OUT/'PROTOCOL.json')))
    original.configure_key(); results={}
    for arm in ARMS:
        if arm in PARENTS and results[PARENTS[arm]]['status']!='scored':
            results[arm]=dict(status='missing_reference'); continue
        target=base/arm; live=branch(target,row,arm,p['native'])
        if live['status']=='scored' and not live['unknown_reserved_tokens']:
            proof=audit_exact(target,row,arm,p['native']); save(target/'VERIFIED.json',proof)
            results[arm]=dict(status='scored',reward=proof['reward'],calls=proof['calls'],new_calls=proof['fresh_calls'])
        else:
            results[arm]={k:live.get(k) for k in ('status','error_type','unknown_reserved_tokens','new_calls','new_tokens')}
    save(base/'INDEPENDENT_RESULT.json',results); print(ordinal,json.dumps(results),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(); cli.add_argument('phase',choices=('prepare','run','local-replay'))
    cli.add_argument('--ordinal',type=int,choices=range(1,21)); args=cli.parse_args()
    if args.phase=='run':
        for n in [args.ordinal] if args.ordinal else range(1,21): run_one(n)
    else:
        with ExitStack() as guard:
            for op in ('connect','connect_ex'): guard.enter_context(patch.object(socket.socket,op,side_effect=AssertionError('Offline deployment check')))
            if args.phase=='prepare': prepare()
            else:
                p=specification(); row=p['cases'][args.ordinal-1]
                for arm in ARMS:
                    folder=OUT/row['case']/arm
                    assert audit_exact(folder,row,arm,p['native'])==load(folder/'VERIFIED.json')
                print(json.dumps(dict(ordinal=args.ordinal,native_replays=len(ARMS),paid_calls=0)),flush=True)
