"""Development-gated joint Reader and Relation evolution."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path

import run_three_capability_trial as shared
import run_who184_action_rsi as prior
import run_who184_dispute_rsi as previous
from draft_rsi.relation_experiment import LEARN, compare, run_case
from draft_rsi.relation_revision import SEED, edit_skill
from draft_rsi.lineage import DraftLedger
from run_attribution import HERE, load_config
from run_capability_pilot import read, sha, study
from v28_rsi.additive_io import durable_save as save, install_io_safety
from v28_rsi.core import digest
from v28_rsi.pooled_http import install

RUN='who184_relation_rsi_104'
def prepare():
    src=study(previous.RUN)
    out=study(RUN)
    protocol=read(src/'PROTOCOL.json')
    assert read(src/'STATUS.json')['stage']=='complete'
    assert all(sha(src/f)==v for f,v in protocol['inputs'].items())
    assert sha(prior.legacy.history.BASELINE)==protocol['champion_sha256']
    old=read(src/'LINEAGE.json')
    ledger=DraftLedger.restore(old)
    latest=ledger.parent('attribution')
    valid=next(n for n in reversed(ledger.nodes) if isinstance(n.get('skill'),dict) and set(n['skill'])=={'origin','precondition','independent'})
    seed={'reader':read(src/'ACTIVE_SKILL_FROZEN.json')['skill'],'relation':SEED}
    out.mkdir()
    for name in ('COHORT.json','SPLIT.json'):
        (out/name).write_bytes((src/name).read_bytes())
    save(out/'MIGRATION.json',{'seed':seed,'ancestor':{'reader':valid['skill'],'relation':SEED},
        'ancestor_node_id':valid['id'],'last_draft_node_id':latest['id'],
        'source_lineage_sha256':sha(src/'LINEAGE.json'),'lineage':old})
    code={Path(__file__),HERE/'draft_rsi/relation_revision.py',HERE/'draft_rsi/relation_experiment.py',*(HERE.parent/p for p in protocol['code'])}
    for path in sorted(code):
        dest=out/'code_snapshot'/path.relative_to(HERE.parent)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(path.read_bytes())
    save(out/'PROTOCOL.json',{'inputs':{p.name:sha(p) for p in out.glob('*.json')},
        'code':{str(p.relative_to(HERE.parent)):sha(p) for p in sorted(code)},
        'champion_sha256':protocol['champion_sha256'],
        'pilot_calls':114,'pilot_tokens':2000000,'full_calls':552,'full_tokens':8500000,
        'comparison':'Both arms start with identical deployed skills, 2 model calls and 3 read slots per case. Two learning slots charged as common preparation. Reader and Relation edits use the same per-case budgets. Only the evolving arm deploys a child.',
        'admission':'At least one extra correct candidate and no lost candidates on the admission set, plus changed read routes or relation hypotheses; repeat the criterion on separate confirmation before full184.',
        'scope':'Historical development32 and evaluation152; only host scores sealed predictions. Original v28 comparison used for final predictions with new evidence.'})
    save(out/'STATUS.json',{'stage':'prepared','pilot_n':32,'full_n':184})


def collect(folder,gate,rows,skill,judge=False):
    results=[]
    with ThreadPoolExecutor(max_workers=2) as workers:
        for i in range(0,len(rows),8):
            results.extend(workers.map(lambda r:run_case(folder/digest(r['case'])[:16],gate,r,skill,judge),rows[i:i+8]))
            print('RELATION_RSI_PHASE',folder.name,len(results),len(rows),flush=True)
    save(folder/'PREDICTIONS.json',results)
    save(folder/'PREDICTIONS_FROZEN.json',{'sha256':sha(folder/'PREDICTIONS.json')})
    return results


def pilot(out,gate,rows,split,migration):
    by_id={r['case']:r for r in rows}
    select=lambda keys:[by_id[k] for k in keys]
    admission=select(split['admission'])
    confirm=select(split['confirmation'])
    seed=migration['seed']
    ancestor=migration['ancestor']
    edit_base_id=migration['ancestor_node_id']
    lineage=DraftLedger.restore(migration['lineage'])
    active=seed
    active_id=None
    reports=[]
    base=collect(out/'admission_fixed',gate,admission,seed)
    for i in range(2):
        group=select(split['discovery'][i*8:i*8+8])
        discover=collect(out/f'discovery_{i}',gate,group,active)
        receipts=[{'dispute':r['dispute'],'before':r['before'],'after':r['after'],'verdict':r['verdict'],'errors':r['errors'],
            'reads':[{**s,'text':s['text'][:180]} if 'text' in s else s for s in r['reads']]} for r in discover]
        parent=lineage.parent('attribution')
        report={'round':i,'promoted':False}
        child=raw=None
        try:
            raw=prior.legacy.ask(gate,out/f'learner_{i}',LEARN,{'ancestor':ancestor,
                'base_hash':digest(ancestor),'last_draft':parent,'actual_receipts':receipts,
                'previous_aggregate_validation':reports[-1:]})
            child=edit_skill(ancestor,raw)
        except Exception as exc:
            report['error']=f'{type(exc).__name__}: {exc}'[:400]
        node=lineage.record(family='attribution',proposal={'raw':raw,'edit_base_id':edit_base_id},
            skill=child,feedback={},parent_id=parent['id'],split='train',
            round_index=len(lineage.nodes),error=report.get('error'))
        report.update(node_id=node['id'],parent_id=node['parent_id'])
        if child is not None:
            ancestor,edit_base_id=child,node['id']
            trial=collect(out/f'admission_candidate_{i}',gate,admission,child)
            report.update(compare(admission,base,trial),
                verdicts=dict(Counter(r['verdict'] for r in trial)))
            if (report['changed_actual_read_routes'] or report['changed_relation_hypotheses']) and report['gained']>0 and report['lost']==0 and not gate.stop:
                active,active_id,base=child,node['id'],trial
                report['promoted']=True
        lineage.nodes[-1]['feedback']=report
        reports.append(report)
        save(out/'LINEAGE.json',lineage.snapshot())
        print('RELATION_RSI_ROUND',report,flush=True)
    fixed=collect(out/'confirmation_fixed',gate,confirm,seed)
    evolved=collect(out/'confirmation_evolving',gate,confirm,active)
    result=compare(confirm,fixed,evolved)
    result.update(rounds=reports,active_node=active_id,confirmation_verdicts={
        'fixed':dict(Counter(r['verdict'] for r in fixed)),
        'evolving':dict(Counter(r['verdict'] for r in evolved))},
        used_new_skill_on_confirmation=sum(r['dispute'] is not None and r['skill_hash']!=digest(seed) for r in evolved))
    result['full_unlocked']=bool(active_id and result['used_new_skill_on_confirmation']
        and (result['changed_actual_read_routes'] or result['changed_relation_hypotheses']) and result['gained']>0 and result['lost']==0 and not gate.stop)
    save(out/'PILOT_RESULTS.json',result)
    save(out/'ACTIVE_SKILL_FROZEN.json',{'node_id':active_id,'skill':active})
    return result,active


def full(out,gate,rows,skill):
    predictions=collect(out/'full184',gate,rows,skill,True)
    counts={s:{a:dict.fromkeys(('agent','step','joint'),0) for a in ('champion','historical_v28','relation_rsi')}
        for s in ('full184','evaluation152')}
    for row,result in zip(rows,predictions,strict=True):
        gold=read(row['source_path'])
        for scope in ('full184','evaluation152') if row['scope']=='evaluation' else ('full184',):
            for arm,choice in (('champion',row['incumbent']),('historical_v28',row['historical_original']),('relation_rsi',result['decision'])):
                a=choice['agent']==gold['mistake_agent']
                s=str(choice['step'])==str(gold['mistake_step'])
                for metric,hit in (('agent',a),('step',s),('joint',a and s)):
                    counts[scope][arm][metric]+=hit
    save(out/'FULL_RESULTS.json',{'counts':counts,'batch_stop':gate.stop})


def execute():
    out=study(RUN)
    protocol=read(out/'PROTOCOL.json')
    assert all(sha(out/p)==v for p,v in protocol['inputs'].items())
    assert all(sha(HERE.parent/p)==v for p,v in protocol['code'].items())
    assert sha(prior.legacy.history.BASELINE)==protocol['champion_sha256']
    rows=read(out/'COHORT.json')
    assert all(sha(r['source_path'])==r['source_sha256'] for r in rows)
    session=HERE/'RESEARCH_SESSION_2026-11-05.json'
    assert read(session).get('active_paid_run') is None
    load_config()
    assert os.environ.get('DEEPSEEK_MODEL','deepseek-flash')=='deepseek-flash'
    assert os.environ.get('DEEPSEEK_API_BASE','https://api.deepseek.com').rstrip('/')=='https://api.deepseek.com'
    with (out/'STARTED.json').open('x',encoding='utf8') as handle:
        json.dump({'pid':os.getpid(),'no_auto_restart':True},handle)
    save(session,dict(read(session),active_paid_run=RUN,no_active_paid_queue=False))
    try:
        install()
        transport=shared.transport.transport
        transport.MAX_CALLS=protocol['pilot_calls']
        transport.MAX_TOKENS=protocol['pilot_tokens']
        gate=install_io_safety()(out)
        save(out/'STATUS.json',{'stage':'pilot_running','pilot_n':32})
        result,skill=pilot(out,gate,rows,read(out/'SPLIT.json'),read(out/'MIGRATION.json'))
        if result['full_unlocked']:
            transport.MAX_CALLS=gate.calls+protocol['full_calls']
            transport.MAX_TOKENS=gate.tokens+gate.reserved+protocol['full_tokens']
            save(out/'STATUS.json',{'stage':'full_running','n':184})
            full(out,gate,rows,skill)
        save(out/'STATUS.json',{'stage':'complete','pilot_n':32,'full_executed':result['full_unlocked'],
            'batch_stop':gate.stop})
    except BaseException as exc:
        save(out/'STATUS.json',{'stage':'worker_failed','error':str(exc)})
        raise
    finally:
        save(session,dict(read(session),active_paid_run=None,no_active_paid_queue=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=('prepare','execute'))
    if parser.parse_args().stage=='prepare':
        prepare()
    else:
        execute()
