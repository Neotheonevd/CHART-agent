"""Freeze and score the first eligible Airline write, including a reduced three-rule version."""
import argparse
from collections import Counter
from contextlib import ExitStack
from datetime import datetime
import os
from pathlib import Path
import re
import socket
import sys
from unittest.mock import patch
import airline_prefix_guard as module

study,p = module.study,module.study.parent
BASE = study.OUT
OUT = p.ROOT/'runs/tau2_airline_prefix800_20261118_01'


def prepare():
    study.verify()
    audit = p.read(BASE/'AUDIT.json')
    assert audit['passed'] and audit['all_original_trajectories_reconstructed']==800
    OUT.mkdir(exist_ok=False)
    code = {f.relative_to(p.ROOT).as_posix():p.sha(f) for f in (Path(__file__).resolve(),Path(module.__file__).resolve())}
    protocol = dict(code=code, base_audit_sha256=p.sha(BASE/'AUDIT.json'), base_predictions_sha256=p.sha(BASE/'PREDICTIONS.json'),
        design='Developmental follow-up after seeing retrospective leave-one-out results. At each proposed write before dispatch, use only earlier observed messages and the current call. Veto the first registered violation and allow all later writes. Verify restoration and idempotence on every intervention. Two frozen arms use all five rules or retain just itinerary, departure and eligibility. The earlier method selected the last flagged action after the complete trace.',
        grading='Reuse a native outcome only on an exactly matching action coordinate, tool name and argument digest in that same trajectory; otherwise regenerate the intervention in the original native simulator. The independently audited fixed-text communication score carries across tool-only edits. Count distinct tasks, all gains and harms and changes to later tool feedback. No new dialogue.')
    p.save(OUT/'PROTOCOL.json',protocol)
    p.save(OUT/'PROTOCOL_FROZEN.json',dict(sha256=p.sha(OUT/'PROTOCOL.json')))


def verify():
    doc=p.read(OUT/'PROTOCOL.json')
    assert p.sha(OUT/'PROTOCOL.json')==p.read(OUT/'PROTOCOL_FROZEN.json')['sha256']
    assert p.sha(BASE/'AUDIT.json')==doc['base_audit_sha256'] and p.sha(BASE/'PREDICTIONS.json')==doc['base_predictions_sha256']
    assert all(p.sha(p.ROOT/f)==h for f,h in doc['code'].items())
    return p.read(BASE/'AUDIT.json')


def predict():
    verify()
    clock=datetime.fromisoformat(re.search(r'The current time is ([\d-]+ [\d:]+) EST\.',study.POLICY.read_text(encoding='utf-8'))[1])
    plans=p.read(BASE/'PREDICTIONS.json')
    rows=[]
    for archive in study.verify()['sources']:
        cohort=[r for r in plans if r['archive']==archive]
        for sim,r in zip(p.read(p.RESULTS/archive)['simulations'],cohort,strict=True):
            public=study.projection(sim['messages'])
            assert p.candidates.digest(public)==r['public_sha256']
            guards={name:module.Guard(clock,reduced) for name,reduced in [('first_all',False),('first_three',True)]}
            for i,message in enumerate(public):
                if message['role']!='assistant':
                    continue
                for j,call in enumerate(message['tool_calls']):
                    for name,guard in guards.items():
                        receipt=guard.before_call(public[:i],call,j)
                        if receipt:
                            restarted=module.Guard(clock,name=='first_three',saved_receipt=receipt)
                            assert restarted.before_call(public[:i],call,j)==receipt
                            guards[name]=restarted
            chosen={k:g.receipt for k,g in guards.items()}
            for name,guard in guards.items():
                expected=next((v for v in r['evidence'] if guard.families.intersection(v['evidence'])),None)
                assert (expected['ref'] if expected else None)==(guard.receipt['ref'] if guard.receipt else None)
            rows.append(dict(archive=archive,task=r['task'],trial=r['trial'],chosen=chosen))
    p.save(OUT/'PREDICTIONS.json',rows)
    p.save(OUT/'PREDICTIONS_FROZEN.json',{k:p.sha(OUT/k) for k in ('PROTOCOL.json','PREDICTIONS.json')})


def grade():
    audit=verify()
    assert all(p.sha(OUT/k)==h for k,h in p.read(OUT/'PREDICTIONS_FROZEN.json').items())
    assert p.sha(BASE/'REWARD_PAIRS.json')==audit['reward_pairs_sha256']
    frozen,prior,rewards=(p.read(f) for f in (OUT/'PREDICTIONS.json',BASE/'PREDICTIONS.json',BASE/'REWARD_PAIRS.json'))
    sys.path[:0]=[str(p.NATIVE/'src'),str(p.NATIVE.parent/'tau2_protocol_20261116/deps')]
    output=[]
    with ExitStack() as guards:
        for method in ('connect','connect_ex'):
            guards.enter_context(patch.object(socket.socket,method,side_effect=AssertionError('Offline test')))
        guards.enter_context(patch.dict(os.environ,{'TAU2_DATA_DIR':str(p.NATIVE/'data')}))
        guards.enter_context(patch('dotenv.load_dotenv',return_value=False))
        guards.enter_context(patch.dict(sys.modules,{'polars':None}))
        from loguru import logger
        logger.remove()
        from tau2.domains.airline.environment import get_environment,get_tasks
        from tau2.data_model.message import AssistantMessage,UserMessage
        from tau2.data_model.simulation import SimulationRun
        from tau2.evaluator.evaluator_env import EnvironmentEvaluator
        tasks={t.id:t for t in get_tasks()}
        for archive in audit['archives']:
            cohorts=([r for r in data if r['archive']==archive] for data in (frozen,prior,rewards))
            for sim,r,prev,original in zip(p.read(p.RESULTS/archive)['simulations'],*cohorts,strict=True):
                ids={(v['archive'],v['task'],v['trial']) for v in (r,prev,original)}
                assert ids=={(archive,str(sim['task_id']),sim['trial'])}
                original_db=sim['reward_info']['db_check']['db_match']
                findings={}
                for arm,choice in r['chosen'].items():
                    target=choice['ref'] if choice else None
                    if target is None:
                        db,later,source=original_db,0,'original'
                    else:
                        match=next((k for k,v in prev['choices'].items() if v==target),None)
                        if match is not None:
                            db,later,source=original['db'][match],original['later_changed'][match],'exact_previously_verified_action'
                        else:
                            before,after,past=p.native_score(tasks[r['task']],sim,{arm:target},get_environment,
                                EnvironmentEvaluator,(SimulationRun,AssistantMessage,UserMessage))
                            assert before==original_db
                            db,later,source=after[arm],past[arm],'new_native_counterfactual'
                    findings[arm]=dict(reward=int(db*original['comm']),db=db,later=later,source=source)
                output.append(dict(archive=archive,task=r['task'],trial=r['trial'],base=original['base'],base_db=original_db,arms=findings))
    p.save(OUT/'PAIRED.json',output)
    def summary(rows):
        arms={}
        for arm in ('first_all','first_three'):
            gains=[v for v in rows if v['arms'][arm]['reward']>v['base']]
            arms[arm]=dict(successes=sum(v['arms'][arm]['reward'] for v in rows),db=sum(v['arms'][arm]['db'] for v in rows),
                wins=len(gains),losses=sum(v['arms'][arm]['reward']<v['base'] for v in rows),
                winning_tasks=dict(Counter(v['task'] for v in gains)), triggered=sum(v['arms'][arm]['source']!='original' for v in rows),
                sources=dict(Counter(v['arms'][arm]['source'] for v in rows)), wins_intact_feedback=sum(not v['arms'][arm]['later'] for v in gains))
        return dict(n=len(rows),baseline=sum(r['base'] for r in rows),baseline_db=sum(r['base_db'] for r in rows),arms=arms)
    total=summary(output)
    p.save(OUT/'SCORES.json',dict(passed=True,total=total,archives={k:summary([r for r in output if r['archive']==k]) for k in audit['archives']},
        predictions_sha256=p.sha(OUT/'PREDICTIONS.json'),protocol_sha256=p.sha(OUT/'PROTOCOL.json'),paired_sha256=p.sha(OUT/'PAIRED.json'),
        new_remote_calls=0,new_agent_dialogues=0))
    print(total,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('prepare','predict','grade'))
    {'prepare':prepare,'predict':predict,'grade':grade}[cli.parse_args().stage]()
