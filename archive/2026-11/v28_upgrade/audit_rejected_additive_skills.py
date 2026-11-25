"""Training-only, zero-model audit of archived skill candidates.

Out-of-band diagnostic tool calls are never added to main scores, remaining
budgets, admission or frozen inference. No held-out task is executed here.
"""
from collections import Counter
import argparse
import copy

from run_capability_pilot import read,sha,study
from run_repair import environment
from v28_rsi.additive_io import durable_save as save
from v28_rsi.additive_memory import SkillLedger
from v28_rsi.additive_repair import NativeBudget,NoSkillModel,compact_skill_feedback
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.executable_repair_skills import SkillRuntime
from v28_rsi.core import digest


def execute(name):
    source=study(name);out=source/'REJECTED_SKILL_TRAIN_AUDIT';out.mkdir(exist_ok=False)
    frozen=read(source/'FROZEN_MEMORY.json');archive=frozen['skills']['archive']
    rows=[r for r in read(source/'COHORT.json') if r['stream_split']=='train']
    assert len(rows)==90 and all(r['ordinal']<90 for r in rows)
    p=source/'PREDICTIONS_PARTIAL.json'
    if (source/'PREDICTIONS.json').exists():p=source/'PREDICTIONS.json'
    logged={r['ordinal']:r for r in read(p) if r['split']=='train'}
    assert len(logged)==90
    save(out/'TRAINING_ROWS.json',rows)
    save(out/'PROTOCOL.json',{'source':name,'frozen_state_sha256':sha(source/'FROZEN_MEMORY.json'),
        'script_sha256':sha(__file__),'training_only':True,'model_calls':0,'n_candidates':len(archive),
        'selection':'All original90training inputs; execute each candidate only when its public goal_terms match. No test states or hidden faults read for selection.',
        'allowance_per_diagnostic_execution':{'queries':16,'replays':4,'actions':10},
        'scope':'OUT-OF-BAND fresh-state diagnostic, not the remaining main-task allowance. Never activate candidates, change predictions, add successes or claim a matched-budget benchmark gain.'})
    summaries=[]
    for i,entry in enumerate(archive):
        skill=entry['skill'];reports=[];unknown=Counter()
        for row in rows:
            if not SkillLedger.matches(skill,row['public_requirements']['reason_for_call']):continue
            env=NativeBudget(environment(row['task_id']),queries=16,replays=4)
            initial=env.execute()
            engine=ProgramAgent(NoSkillModel(),phase='repair',env=env,max_calls=0,max_queries=16,max_replays=4,
                evidence_feedback=True,contrastive_repair=True,host_paired_revisions=True)
            report=SkillRuntime(engine).run(skill);feedback=compact_skill_feedback(skill,report)
            for step in feedback['skipped_actions_with_actual_conditions']:
                if step.get('condition_result') is None:unknown[step['tool']]+=1
            success=bool(engine.incumbent['outcome']['success'])
            item={'ordinal':row['ordinal'],'initial_already_satisfied':bool(initial['success']),
                'success':success,'native_completed':report.get('status')=='complete','report':report,
                'actual_queries':env.queries,'actual_replays':env.replays,'model_calls':engine.calls,
                'logged_base_success':logged[row['ordinal']]['v28_base']['success'],
                'logged_rsi_success':logged[row['ordinal']]['v28_rsi']['success']}
            assert engine.calls==0 and env.queries<=16 and env.replays<=4
            reports.append(item);save(out/str(i)/('case_'+str(row['ordinal'])+'.json'),item)
        summary={'candidate':i+1,'name':skill['name'],'skill_hash':digest(skill),'original_decision':entry['decision'],
            'original_validation_n':len(entry['pairs']),'training_applicable_n':len(reports),
            'training_native_successes':sum(x['success'] for x in reports),
            'training_new_recoveries_vs_logged_rsi':[x['ordinal'] for x in reports if x['success'] and not x['logged_rsi_success']],
            'training_losses_vs_logged_rsi':[x['ordinal'] for x in reports if x['logged_rsi_success'] and not x['success']],
            'initially_satisfied':sum(x['initial_already_satisfied'] for x in reports),
            'execution_errors':sum(not x['native_completed'] for x in reports),'unknown_action_guards':dict(unknown)}
        summaries.append(summary);save(out/str(i)/'SUMMARY.json',summary)
        save(out/'PROGRESS.json',{'completed_candidates':i+1,'n_candidates':len(archive),'model_calls':0})
        print('REJECTED_CANDIDATE_AUDIT',summary,flush=True)
    save(out/'RESULTS.json',{'model_calls':0,'training_only':True,'changes_main_scores':False,
        'diagnostic_only_not_a_new_admission':True,'candidates':summaries})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);execute(p.parse_args().run)
