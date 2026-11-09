"""Budget-only continuation of a SEALED frozen test, never a method change.

Wait for the existing queue and collector. Keep finished predictions, restore
the identical frozen memory/skills, reuse COMPLETE partial calls, and execute
only unfinished test cases. No training, UNKNOWN resend or concurrent queue.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import time

import run_v28_additive_upgrade as runner
from run_capability_pilot import read,sha,study
from v28_rsi.additive_io import durable_save as save
from v28_rsi.core import digest


def complete_test_rows(source,rows):
    completed=[]
    for row in rows:
        if row['split']!='test':continue
        bad=False
        for a in runner.ARMS:
            error=str(row[a].get('error','')).lower()
            if 'frozen global budget' in error or 'batch stop requested' in error:bad=True
        for p in (source/'cases'/str(row['ordinal'])).rglob('REQUEST.json'):
            if (p.parent/'CACHE.json').exists():
                if read(p.parent/'CACHE.json').get('unknown_reserved_tokens',0):bad=True
                continue
            journal=p.parent/'api.json'
            receipts=read(journal).get('receipts',[]) if journal.exists() else []
            if not receipts or any(r.get('status')!='COMPLETE' for r in receipts):bad=True
        if not bad:completed.append(row)
    return completed


def combine_predictions(source_rows,finished_test,new_test):
    combined=[copy.deepcopy(r) for r in source_rows if r['split']=='train']
    combined+=copy.deepcopy(finished_test)+copy.deepcopy(new_test)
    combined.sort(key=lambda r:r['ordinal'])
    assert len(combined)==len(source_rows)
    assert len({r['ordinal'] for r in combined})==len(combined)
    assert {r['ordinal'] for r in combined}=={r['ordinal'] for r in source_rows}
    return combined


def execute(source_name,target_name,cap,resume_reviewed=False):
    source=study(source_name);target=study(target_name)
    plan=runner.HERE/'V28_ADDITIVE_BUDGET_CONTINUATION.json'
    if resume_reviewed:
        assert read(plan)['stage']=='requires_failure_review'
    marker='V28_ADDITIVE_BUDGET_CONTINUATION_REVIEWED_STARTED.json' if resume_reviewed else 'V28_ADDITIVE_BUDGET_CONTINUATION_STARTED.json'
    with plan.with_name(marker).open('x',encoding='utf-8') as f:
        json.dump({'pid':os.getpid(),'source':source_name,'target':target_name,'no_restart':True},f)
    save(plan,{'stage':'waiting_for_source','source':source_name,'target':target_name,'controller_pid':os.getpid(),
        'cumulative_token_ceiling':cap,'authorization':'用户明确授权增加预算，先完成180条；方法与单任务分支预算保持原冻结值。',
        'no_concurrent_paid_queue':True,'no_training_or_policy_updates':True})
    deadline=time.monotonic()+8*3600
    while time.monotonic()<deadline:
        if (source/'STOP_REQUESTED.json').exists() or (runner.HERE/'CANCEL_V28_BUDGET_CONTINUATION.json').exists():
            save(plan,{'stage':'cancelled','no_new_api_calls':True});return
        status=read(source/'STATUS.json')
        if status.get('stage')=='worker_failed':
            save(plan,{'stage':'source_worker_failed','no_new_api_calls':True,'status':status});return
        if status.get('stage')=='complete' and (source/'FINAL_READOUT.json').exists():break
        time.sleep(20)
    else:raise RuntimeError('Source not sealed before wait deadline; no new queue')
    runner.verify(source)
    rows=read(source/'PREDICTIONS.json');finished=complete_test_rows(source,rows)
    ledger=read(source/'GLOBAL_LEDGER.json')
    if len(finished)==90:
        save(plan,{'stage':'not_needed','source':source_name,'complete_frozen_cases':90,'no_new_api_calls':True});return
    explicit_budget_error=any('Frozen global budget exhausted' in str(r[a].get('error','')) for r in rows for a in runner.ARMS)
    if not (ledger['stopped'] or explicit_budget_error) or ledger['new_unknowns']:
        save(plan,{'stage':'requires_failure_review','source':source_name,'ledger':ledger,'no_new_api_calls':True});return
    assert read(source/'STATUS.json')['stage']=='complete'
    assert len([r for r in rows if r['split']=='train'])==90
    frozen=read(source/'FROZEN_MEMORY.json');cohort=read(source/'COHORT.json')
    done={r['ordinal'] for r in finished}
    remaining=[r for r in cohort if r['stream_split']=='test' and r['ordinal'] not in done]
    assert remaining and len(remaining)+len(finished)==90
    runner.prepare(target_name,n=180,max_tokens=cap,reuse_complete=source_name)
    save(target/'COHORT.json',remaining)
    save(target/'INITIAL_EXPERIENCE.json',frozen['experience'])
    save(target/'ANCHORS.json',frozen['skills']['anchors'])
    continuation={'source':source_name,'frozen_memory_sha256':sha(source/'FROZEN_MEMORY.json'),
        'source_prediction_sha256':sha(source/'PREDICTIONS.json'),'finished_frozen_ordinals':sorted(done),
        'remaining_frozen_ordinals':[r['ordinal'] for r in remaining],
        'frozen_skill_state':frozen['skills'],'no_learning':True,
        'contract':'Keep90training and all complete frozen predictions. Re-execute only incomplete frozen rows, with identical memory/skills and exact COMPLETE call reuse. All prior physical costs retained.'}
    save(target/'CONTINUATION_STATE.json',continuation)
    protocol=read(target/'PROTOCOL.json');protocol.update(n=len(remaining),
        continuation_of=source_name,complete_target_n=180,training_updates_disabled=True,
        scope='Budget-only completion of the original frozen90test. Merge retained90train and completed frozen predictions after inference; no new learning or method change.')
    rel=Path(__file__).resolve().relative_to(runner.HERE.parent).as_posix()
    snap=target/'code_snapshot'/rel;snap.parent.mkdir(parents=True,exist_ok=True);snap.write_bytes(Path(__file__).read_bytes())
    protocol['code'][rel]=sha(__file__);save(target/'PROTOCOL.json',protocol)
    pins=read(target/'INPUTS_FROZEN.json')
    pins.update({name:sha(target/name) for name in ('COHORT.json','INITIAL_EXPERIENCE.json','ANCHORS.json','PROTOCOL.json','CONTINUATION_STATE.json')})
    save(target/'INPUTS_FROZEN.json',pins)
    save(target/'STATUS.json',{'stage':'prepared','n':len(remaining),'target_total':180,'paid_queue_running':False})
    runner.verify(target)
    # Restore only the sealed training state; no test prediction informs inference.
    original_skill_class=runner.SkillLedger
    class FrozenSkills(original_skill_class):
        def __init__(self,anchors=()):
            super().__init__(anchors)
            assert self.anchors==frozen['skills']['anchors']
            self.active=copy.deepcopy(frozen['skills']['active'])
            self.archive=copy.deepcopy(frozen['skills']['archive']);self.frozen=True
    runner.SkillLedger=FrozenSkills
    original_prefix=runner.shared_prefix
    def checked_prefix(*args,**kwargs):
        assert digest(read(target/'FROZEN_MEMORY.json'))==digest(frozen),'Frozen inference state differs from source'
        return original_prefix(*args,**kwargs)
    runner.shared_prefix=checked_prefix
    session=runner.HERE/'RESEARCH_SESSION_2026-11-05.json';s=read(session)
    s.update(active_paid_run=target_name,no_active_paid_queue=False)
    save(session,s);save(plan,{'stage':'running_continuation','source':source_name,'target':target_name,
        'kept_complete_frozen':len(finished),'remaining':len(remaining),'controller_pid':os.getpid(),
        'cumulative_token_ceiling':cap,'frozen_memory_identical':True})
    runner.execute(target_name)
    new_rows=read(target/'PREDICTIONS.json')
    assert len(complete_test_rows(target,new_rows))==len(remaining),'Continuation did not finish all remaining cases; no full coverage claim'
    combined=combine_predictions(rows,finished,new_rows)
    save(target/'COMPLETE_180_PREDICTIONS.json',combined)
    save(target/'COMPLETE_180_PREDICTIONS_FROZEN.json',{'sha256':sha(target/'COMPLETE_180_PREDICTIONS.json'),
        'source_sha256':sha(source/'PREDICTIONS.json'),'continuation_sha256':sha(target/'PREDICTIONS.json')})
    # Scores are computed only after the combined predictions are sealed.
    scores={split:{a:{'n':0,'success':0} for a in runner.ARMS} for split in ('train','test')}
    for row in combined:
        for a in runner.ARMS:
            scores[row['split']][a]['n']+=1;scores[row['split']][a]['success']+=bool(row[a].get('success'))
    import finalize_v28_additive_run as collector
    collector.finish(target_name)
    final=read(target/'FINAL_READOUT.json');final.update(scores=scores,
        coverage={a:{'processed':len(combined),'v28_diagnosis_available':sum(not r[a].get('v28_baseline_unavailable') for r in combined)} for a in runner.ARMS},
        combined_predictions='COMPLETE_180_PREDICTIONS.json',status={'stage':'complete','n':180,'assembled_continuation':True})
    held=[r for r in combined if r['split']=='test']
    final['paired_frozen']={a:{'gains_over_base':[r['ordinal'] for r in held if r[a]['success'] and not r['v28_base']['success']],
        'losses_to_base':[r['ordinal'] for r in held if r['v28_base']['success'] and not r[a]['success']]} for a in runner.ARMS[1:]}
    final['paired_frozen']['rsi_vs_experience']={'gains':[r['ordinal'] for r in held if r['v28_rsi']['success'] and not r['v28_experience']['success']],
        'losses':[r['ordinal'] for r in held if r['v28_experience']['success'] and not r['v28_rsi']['success']]}
    save(target/'FINAL_READOUT.json',final)
    (target/'FINAL_READOUT.txt').write_text('完整180条（保留原90条学习与已完成验证，续完冻结验证）\n'+
        json.dumps(scores,ensure_ascii=False,indent=2)+'\n'+json.dumps(final['paired_frozen'],ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save(target/'CHECKPOINTS/180/STATE.json',read(source/'CHECKPOINTS/90/STATE.json'))
    import analyze_v28_additive_transfer as analyzer
    analyzer.analyze(target_name)
    save(target/'COMPLETE_180_RESULTS.json',final)
    save(plan,{'stage':'complete','source':source_name,'target':target_name,'n':180,'result':str(target/'COMPLETE_180_RESULTS.json')})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--target',required=True)
    p.add_argument('--max-tokens',type=int,default=120000000);p.add_argument('--resume-reviewed',action='store_true');args=p.parse_args()
    try:execute(args.source,args.target,args.max_tokens,args.resume_reviewed)
    except BaseException as exc:
        save(runner.HERE/'V28_ADDITIVE_BUDGET_CONTINUATION_ERROR.json',{'type':type(exc).__name__,'error':str(exc),'no_auto_restart':True})
        raise
