"""Three-arm within-case program experiment on preserved v28 checkpoints.

No old queue is restarted. Common preparation/model observations are reused
explicitly and charged by source reference. Gold is loaded after ALL outputs
are frozen. Every code generation, self-diagnosis and continuation probe counts.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import shutil
import traceback

from run_attribution import HERE,save,load_config,provider
from run_repair import environment,TAU
from v28_rsi.benchmarks import load_public,score_frozen
from v28_rsi.core import V28Checkpoint,digest
from v28_rsi.program_agent import ProgramAgent

ARMS=('fixed_u','fixed_meta','recursive')


def run_case(row,out,calls,replays,rounds,warm_history=False):
    folder=out/row['dataset']/row['case_id'];folder.mkdir(parents=True)
    source=Path(row['source_folder']);phase='repair' if row['dataset']=='repair' else 'diagnosis'
    kwargs={'phase':phase,'max_calls':calls,'max_replays':replays,'max_rounds':rounds}
    if phase=='diagnosis':
        public,meta=load_public(row);save(folder/'metadata.json',meta)
        legacy=json.loads((source/'legacy.json').read_text(encoding='utf-8'))
        save(folder/'legacy.json',legacy)
        if not (source/'checkpoint.json').exists() or not legacy.get('decision'):
            for arm in ARMS:save(folder/(arm+'.json'),{'decision':None,'error':'Original preparation failed; retained in denominator'})
            print('SKIPPED_FAILED_COMMON_PREPARATION',row['case_id'],flush=True);return
        state=V28Checkpoint(row['case_id'],json.loads((source/'checkpoint.json').read_text(encoding='utf-8')))
        state.register_history(public['history'])
        kwargs.update(checkpoint=state,decision=legacy['decision'],history=public['history'])
    else:
        initial=json.loads((source/'initial.json').read_text(encoding='utf-8'))
        if warm_history:
            prior=json.loads((source/'fixed_u.json').read_text(encoding='utf-8'))
            initial={'best':prior['best'],'feedback':prior['feedback']}
            save(folder/'COMMON_CHECKPOINT.json',{'kind':'Failed-run recovery / same public history for all arms',
                'source':str(source/'fixed_u.json'),'sha256':hashlib.sha256((source/'fixed_u.json').read_bytes()).hexdigest(),
                'shared_prior_model_calls':prior['calls'],'source_cost_not_free':True})
        save(folder/'initial.json',initial)
        diagnosis=None
        if (source/'v28_diagnosis.json').exists():
            d=json.loads((source/'v28_diagnosis.json').read_text(encoding='utf-8'));diagnosis=d.get('decision')
        kwargs.update(initial=initial['best'],initial_feedback=initial['feedback'],diagnosis=diagnosis)
    print('START_PROGRAM_CASE',row['dataset'],row['case_id'],flush=True)
    for arm in ARMS:
        ap=provider(folder/arm,calls,500000,timeout_seconds=120)
        if phase=='repair':kwargs['env']=environment(row['task_id'])
        session=ProgramAgent(ap,arm=arm,**kwargs)
        session.checkpoint_callback=lambda state,folder=folder,arm=arm:save(folder/(arm+'_progress.json'),state)
        try:result=session.run()
        except Exception as exc:
            result=session.result();result['execution_error']={'type':type(exc).__name__,'traceback':traceback.format_exc()}
        save(folder/(arm+'.json'),result)
        print('PROGRAM_ARM_DONE',row['dataset'],row['case_id'],arm,ap.calls,
              bool(result['best']['outcome'].get('success')) if phase=='repair' else result['decision'].get('step'),
              len(result['adopted']),result['adopted_meta_used_for_later_self_revision'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--datasets',default='who,repair')
    p.add_argument('--n',type=int,default=2);p.add_argument('--calls',type=int,default=16);p.add_argument('--replays',type=int,default=24)
    p.add_argument('--rounds',type=int,default=6);p.add_argument('--workers',type=int,default=2);p.add_argument('--prepare-only',action='store_true')
    p.add_argument('--warm-history',action='store_true',help='All arms start from identical recorded fixed-U attempt history; cost referenced.')
    args=p.parse_args();out=HERE/'studies'/args.run;out.mkdir(exist_ok=False)
    datasets=args.datasets.split(',')
    a=HERE/'studies/v28_dev_02';r=HERE/'studies/v28_repair_dev_02';rows=[]
    if 'repair' in datasets:
        expected=json.loads((r/'protocol.json').read_text())['task_file_sha256']
        if hashlib.sha256((TAU/'data/tau2/domains/telecom/tasks.json').read_bytes()).hexdigest()!=expected:
            raise ValueError('Cached repair history no longer matches the current task file')
    for dataset in datasets:
        if dataset=='repair':
            candidates=json.loads((r/'cohort.json').read_text())['rows']
            for row in candidates[:args.n]:rows.append({**row,'dataset':'repair','source_folder':str(r/row['case_id'])})
        elif dataset in {'who','pro','trail'}:
            candidates=[row for row in json.loads((a/'cohort.json').read_text())['rows'] if row['dataset']==dataset]
            for row in candidates[:args.n]:rows.append({**row,'source_folder':str(a/dataset/row['case_id'])})
        else:raise ValueError('Unknown dataset')
    save(out/'cohort.json',{'rows':rows,'selection':'Public-hash ordered prefix of prior frozen development cohort; no performance selection.',
                         'not_unseen_test':True,'all_common_preparation_failures_retained':True})
    files=list((HERE/'v28_rsi').rglob('*.py'))+[Path(__file__)]
    code={str(f.relative_to(HERE)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    save(out/'protocol.json',{'args':vars(args),'arms':list(ARMS),'code':code,'max_new_model_calls':len(rows)*len(ARMS)*args.calls,
         'max_tokens_per_arm':500000,'equal_model_call_ceilings':True,'equal_replay_ceilings':True,
         'source_control_runs':[str(a),str(r)],'common_cost':'Cached original v28 preparation, baseline prediction and seed repair charged by reference, not free end-to-end.',
         'recovery_from_recorded_failed_run':args.warm_history,'timeout_seconds':120,
         'self_reference':'Program owns improve AND revise; revise diagnoses own attempts via unchanged v28; adopted meta function is used in paired improvement@1 continuation when budget permits.',
         'quality_limits':'Attribution admission is label-free proxy; task correctness scored separately. Tau2 is controlled state recovery, not official dialogue score.'})
    for f in files:
        q=out/'code_snapshot'/f.relative_to(HERE);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,q)
    if args.prepare_only:print('PROGRAM_PREFLIGHT_FROZEN',len(rows));return
    load_config()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run_case,row,out,args.calls,args.replays,args.rounds,args.warm_history) for row in rows]):f.result()
    hashes={str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in out.rglob('*.json') if f.stem in ARMS or f.stem=='legacy'}
    save(out/'PREDICTIONS_FROZEN.json',hashes)
    scores=[]
    for row in rows:
        folder=out/row['dataset']/row['case_id']
        for arm in ARMS:
            d=json.loads((folder/(arm+'.json')).read_text(encoding='utf-8'))
            if row['dataset']=='repair':s={'success':d['best']['outcome']['success'],'absolute_error':d['best']['outcome']['absolute_error']}
            else:s=score_frozen(row,d,json.loads((folder/'metadata.json').read_text(encoding='utf-8')))
            scores.append({'dataset':row['dataset'],'case_id':row['case_id'],'arm':arm,'score':s,'calls':d.get('calls',0),
                'adopted':len(d.get('adopted',[])),'adopted_meta_used':d.get('adopted_meta_used_for_later_self_revision',False),
                'meta_probe_gains':sum(t['new_meta_measured_gain'] for t in d.get('meta_continuation_probes',[])),
                'errors':d.get('errors'),'execution_error':d.get('execution_error')})
    save(out/'scores.json',scores);print('PROGRAM_STUDY_COMPLETE',out,flush=True)


if __name__=='__main__':main()
