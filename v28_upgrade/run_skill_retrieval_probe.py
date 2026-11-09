"""Pre-specified zero-model native transfer test of retained-skill retrieval.

The ongoing paid queue is untouched. Only its immutable learning-final memory
and the original frozen cohort are read; no held-out predictions are used.
"""
import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from types import SimpleNamespace

from run_attribution import HERE,save
from run_capability_pilot import study,read,sha
from run_repair import environment
from v28_rsi.core import digest
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.executable_repair_skills import SkillRuntime

ARMS=('fixed_only','latest_two','latest_with_anchor')


class NoModel:
    config=SimpleNamespace(max_total_tokens=0)
    blocked_unknown=False
    calls=used_tokens=unknown_reserved_tokens=0
    def generate(self,*args):raise AssertionError('This experiment permits NO model/API calls')


def applies(skill,goal):return not skill['goal_terms'] or any(t.casefold() in goal.casefold() for t in skill['goal_terms'])


def select(arm,seed,learned,goal):
    anchors=[s for s in seed['skills'] if applies(s,goal)]
    later=[s for s in reversed(learned['skills']) if applies(s,goal)]
    if arm=='fixed_only':return copy.deepcopy(anchors[:2])
    if arm=='latest_two':return copy.deepcopy(later[:2])
    base={digest(s) for s in anchors};novel=[s for s in later if digest(s) not in base]
    if anchors:return copy.deepcopy(novel[:1]+anchors[:1])
    return copy.deepcopy(later[:2])


def prepare(name,source):
    out=study(name);origin=study(source);memory=origin/'FROZEN_TRANSFER_MEMORY.json'
    if not memory.exists():raise ValueError('Learning-final immutable memory not published yet; no model calls or source changes')
    out.mkdir(exist_ok=False);frozen=read(memory)
    rows=[r for r in read(origin/'COHORT.json') if r['stream_split']=='test'];assert len(rows)==90
    save(out/'COHORT.json',rows);save(out/'SEED.json',frozen['books']['fixed_skills']);save(out/'LEARNED.json',frozen['books']['evolving_skills'])
    files=[Path(__file__),*list((HERE/'v28_rsi').rglob('*.py')),HERE.parent/'implementation/corex_rsi/tau2_adapter.py',HERE/'run_repair.py']
    code={}
    for p in files:
        rel=p.relative_to(HERE.parent).as_posix();dest=out/'code_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes());code[rel]=sha(p)
    save(out/'PROTOCOL.json',{'source':source,'source_memory_sha256':sha(memory),'source_cohort_sha256':sha(origin/'COHORT.json'),
        'n':90,'arms':ARMS,'max_model_calls':0,'max_queries_per_arm_task':16,'max_replays_per_arm_task':16,'max_actions_per_plan':10,
        'code':code,'selection':'Exact primary90frozen transfer tasks. Same source memory frozen before primary task90, no held-out predictions/scores loaded.',
        'question':'Does archival retention fail because newest-two retrieval excludes an effective original skill? Compare fixed seed, current newest-two, and one latest novel skill followed by original matched anchor.',
        'inference':'No learning, no policy edits, no API, no hidden task IDs as inference. Native replay/evaluator untouched. All failures in denominator.',
        'scope':'Secondary zero-model controlled-recovery mechanism probe on same90tasks, NOT the full paid repair pipeline, not independent replication or official/SOTA results.'})
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    print('RETRIEVAL_PROBE_FROZEN',name,flush=True)


def case(out,row,arm,seed,learned):
    e=ProgramAgent(NoModel(),phase='repair',env=environment(row['task_id']),max_calls=0,max_queries=16,max_replays=16,
        evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True)
    initial=bool(e.incumbent['outcome'].get('success'));skills=select(arm,seed,learned,e.env.public_instructions.get('reason_for_call',''))
    reports=[]
    for s in skills:
        if e.incumbent['outcome'].get('success'):break
        reports.append(SkillRuntime(e).run(s))
    result={'success':bool(e.incumbent['outcome'].get('success')),'initial_satisfied':initial,
        'model_calls':e.calls,'queries':e.diagnostic_queries,'replays':e.replays,'selected':[digest(s) for s in skills],
        'reports':reports,'best':e.incumbent,'records':e.records}
    assert e.calls==0 and e.diagnostic_queries<=16 and e.replays<=16
    save(out/'cases'/str(row['ordinal'])/arm/'RESULT.json',result)
    return result


def execute(name):
    out=study(name)
    for rel,pin in read(out/'INPUTS_FROZEN.json').items():assert sha(out/rel)==pin
    p=read(out/'PROTOCOL.json')
    for rel,pin in p['code'].items():assert sha(HERE.parent/rel)==pin
    assert sha(study(p['source'])/'FROZEN_TRANSFER_MEMORY.json')==p['source_memory_sha256']
    with (out/'EXECUTE_STARTED.json').open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'no_auto_restart':True},f)
    seed=read(out/'SEED.json');learned=read(out/'LEARNED.json');predictions=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for row in read(out/'COHORT.json'):
            futures={a:pool.submit(case,out,row,a,seed,learned) for a in ARMS};item={'ordinal':row['ordinal'],'family':row['family']}
            for arm in ARMS:
                try:item[arm]=futures[arm].result()
                except Exception as exc:item[arm]={'success':False,'error_type':type(exc).__name__,'error':str(exc)[:1000]}
            predictions.append(item)
            save(out/'STATUS.json',{'completed':len(predictions),'n':90,'model_calls':0})
            print('RETRIEVAL_TASK_DONE',len(predictions),{a:item[a]['success'] for a in ARMS},flush=True)
    save(out/'PREDICTIONS.json',predictions);save(out/'PREDICTIONS_FROZEN.json',{'sha256':sha(out/'PREDICTIONS.json')})
    scores={a:{'n':len(predictions),'success':sum(r[a]['success'] for r in predictions),
        'initial_satisfied':sum(bool(r[a].get('initial_satisfied')) for r in predictions)} for a in ARMS}
    pairs={a:{'wins_over_fixed':sum(r[a]['success'] and not r['fixed_only']['success'] for r in predictions),
        'losses_to_fixed':sum(r['fixed_only']['success'] and not r[a]['success'] for r in predictions)} for a in ARMS[1:]}
    save(out/'RESULTS.json',{'scores':scores,'pairs':pairs,'model_calls':0,'scope':p['scope'],
        'anchor_preservation_holds':pairs['latest_with_anchor']['losses_to_fixed']==0})
    print('RETRIEVAL_PROBE_COMPLETE',scores,pairs,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--stage',choices=['prepare','execute'],required=True);p.add_argument('--source',default='skill_stream_81');a=p.parse_args()
    prepare(a.run,a.source) if a.stage=='prepare' else execute(a.run)
