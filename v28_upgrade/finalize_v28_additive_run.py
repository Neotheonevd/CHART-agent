"""Finite local result collection. Never dispatches models or restarts workers."""
import argparse
import json
from pathlib import Path
import time

from audit_v28_additive_run import audit


def finish(name):
    root=Path(__file__).resolve().parent;out=(root/'studies'/name).resolve()
    if out.parent!=root/'studies':raise ValueError('Study must remain inside project')
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    limit=time.monotonic()+8*3600
    while time.monotonic()<limit:
        stage=read(out/'STATUS.json').get('stage')
        if stage in ('complete','worker_failed'):break
        time.sleep(20)
    state=read(out/'STATUS.json');report=audit(name)
    p=out/'PREDICTIONS.json'
    rows=read(p) if p.exists() else read(out/'PREDICTIONS_PARTIAL.json') if (out/'PREDICTIONS_PARTIAL.json').exists() else []
    held=[r for r in rows if r['split']=='test'];paired={}
    for arm in ('v28_experience','v28_rsi'):
        paired[arm]={
            'gains_over_base':[r['ordinal'] for r in held if r[arm].get('success') and not r['v28_base'].get('success')],
            'losses_to_base':[r['ordinal'] for r in held if r['v28_base'].get('success') and not r[arm].get('success')]}
    paired['rsi_vs_experience']={
        'gains':[r['ordinal'] for r in held if r['v28_rsi'].get('success') and not r['v28_experience'].get('success')],
        'losses':[r['ordinal'] for r in held if r['v28_experience'].get('success') and not r['v28_rsi'].get('success')]}
    ledger=report['ledger'] or {};prior=ledger.get('recovery_prefix_cost',{})
    result={'run':name,'status':state,'scores':report['scores'],'paired_frozen':paired,
        'physical_calls_including_reused_series':ledger.get('physical_calls',0)+prior.get('physical_calls',0),
        'known_tokens_including_reused_series':ledger.get('known_tokens',0)+prior.get('known_tokens',0),
        'reserved_tokens_including_reused_series':ledger.get('reserved_or_inflight_tokens',0)+prior.get('reserved_tokens',0),
        'active_successors':report['active_successor_hashes'],
        'later_executions':report['inherited_successor_execution'],
        'native_skill_updates':[u for u in report['updates'] if u.get('decision')],
        'scope':'Repeated controlled tau2 development recovery. Neither Who&When nor official full dialogue/SOTA. Shadow checks add0benchmark successes.',
        'caution':'Full frozen coverage and paired gains/losses must be inspected. Promotion or added calls alone is not a gain.'}
    if (out/'RESULTS.json').exists():result['coverage']=read(out/'RESULTS.json').get('coverage')
    (out/'FINAL_READOUT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text=['CoREx controlled repair: '+name,'Status: '+str(state),'Frozen scores: '+str(report['scores'].get('test')),
          'Paired frozen gains/losses: '+str(paired),'Active successors: '+str(len(result['active_successors'])),
          'Recorded later successor executions: '+str(len(result['later_executions'])),result['scope'],result['caution']]
    (out/'FINAL_READOUT.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
    session=root/'RESEARCH_SESSION_2026-11-05.json';s=read(session)
    if s.get('active_paid_run')==name and state.get('stage') in ('complete','worker_failed'):
        s.update(active_paid_run=None,no_active_paid_queue=True,latest_repair_entrypoint='studies/'+name+'/FINAL_READOUT.json')
        if state['stage']=='complete' and name not in s['completed_batches']:s['completed_batches'].append(name)
        session.write_text(json.dumps(s,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('\n'.join(text))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    finish(parser.parse_args().run)
