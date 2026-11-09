"""Zero-model execution check for inherited skills on already-solved later tasks.

This is a shadow mechanism check, never a replacement benchmark prediction.
No learning, model dispatch, label inspection or selection by hidden fault.
"""
import argparse
import copy

from run_capability_pilot import study,read,sha
from run_repair import environment
from v28_rsi.additive_io import durable_save as save
from v28_rsi.additive_memory import SkillLedger
from v28_rsi.additive_repair import NativeBudget,NoSkillModel,compact_skill_feedback
from v28_rsi.core import digest
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.executable_repair_skills import SkillRuntime


def execute(name):
    out=study(name)
    assert read(out/'STATUS.json')['stage']=='complete'
    seal=sha(out/'PREDICTIONS.json');state=read(out/'FROZEN_MEMORY.json')['skills']
    active=[r['skill'] for r in state['active']]
    rows=read(out/'COHORT.json');predictions={r['ordinal']:r for r in read(out/'PREDICTIONS.json')}
    selected=[(row,skill) for row in rows if row['stream_split']=='test'
              and predictions[row['ordinal']]['v28_rsi'].get('shared_prefix_success')
              for skill in active if SkillLedger.matches(skill,row['public_requirements']['reason_for_call'])]
    assert selected,'No inherited successor needs a shadow check on a shared-prefix success'
    folder=out/'INHERITANCE_PROBE';folder.mkdir(exist_ok=False)
    save(folder/'PROTOCOL.json',{'model_calls':0,'predictions_sha256':seal,
        'script_sha256':sha(__file__),'skill_source_sha256':sha(out/'FROZEN_MEMORY.json'),
        'rows':[{'ordinal':r['ordinal'],'skill_hash':digest(s)} for r,s in selected],
        'scope':'SHADOW ONLY: common fixed prefix already solved these tasks. Check frozen successor executable in later native worlds; do not change main predictions or claim additional successes.',
        'selection':'All later shared-prefix successes matching the frozen new skill by public goal text. No gold/fault-based filtering. Native costs remain inside each original task allowance.'})
    reports=[]
    for row,skill in selected:
        context=read(out/'cases'/str(row['ordinal'])/'SHARED_V28_CONTEXT.json')
        pool=NativeBudget(environment(row['task_id']),queries=32,replays=32)
        pool.queries=context['native_queries'];pool.replays=context['native_replays']
        pool.events=copy.deepcopy(context['native_observations'])
        before={'queries':pool.queries,'replays':pool.replays}
        engine=ProgramAgent(NoSkillModel(),phase='repair',env=pool,max_calls=0,
            max_queries=32-pool.queries,max_replays=32-pool.replays,
            evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True)
        engine.records.extend(copy.deepcopy(pool.events))
        report=SkillRuntime(engine).run(skill)
        item={'ordinal':row['ordinal'],'skill_hash':digest(skill),'report':report,
            'feedback':compact_skill_feedback(skill,report),'success':bool(engine.incumbent['outcome']['success']),
            'actual_model_calls':engine.calls,'native_before':before,
            'native_after':{'queries':pool.queries,'replays':pool.replays},'records':engine.records}
        assert pool.queries<=32 and pool.replays<=32 and engine.calls==0
        reports.append(item);save(folder/(str(row['ordinal'])+'.json'),item)
    assert sha(out/'PREDICTIONS.json')==seal
    summary={'shadow_only':True,'model_calls':0,'n':len(reports),
        'completed':sum(r['report'].get('status')=='complete' for r in reports),
        'native_successes':sum(r['success'] for r in reports),
        'actual_successor_evaluations':sum(len(r['feedback']['actual_evaluations']) for r in reports),
        'predictions_unchanged':True,'adds_benchmark_successes':0}
    save(folder/'RESULTS.json',summary);print(summary)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    execute(parser.parse_args().run)
