"""Paired recovery from an EXACT saved pre-self-edit context.

Reuse the already observed prefix, including its cost. Both arms receive the
same public experience and TOTAL call ceiling (prefix + new calls). No source
program or case is chosen using its eventual score. The recursive arm contains
a matched old/new meta-program continuation test when resources permit.
"""
import argparse
import concurrent.futures
import copy
import hashlib
import json
from pathlib import Path
import shutil
import traceback

from run_attribution import HERE,save,load_config,provider
from run_repair import environment
from v28_rsi.benchmarks import load_public,score_frozen
from v28_rsi.core import V28Checkpoint,digest,original
from v28_rsi.program_agent import ProgramAgent,ResourceLimit
from v28_rsi.program_runtime import ImprovementProgram


class GuardedProvider:
    def __init__(self,inner,unknown_hashes):self.inner=inner;self.unknown_hashes=unknown_hashes

    def __getattr__(self,name):return getattr(self.inner,name)
    def __getattr__(self,name):return getattr(self.inner,name)
    def generate(self,request):
        from runtime.corex_runtime import digest as request_digest
        body,_=self.inner.prepare(request)
        if request_digest(body) in self.unknown_hashes:raise ResourceLimit('A prior UNKNOWN request with identical body is not resent')
        try:return self.inner.generate(request)
        finally:
            if self.inner.receipts and self.inner.receipts[-1]['status'] in {'UNKNOWN','IN_FLIGHT'}:
                self.unknown_hashes.add(self.inner.receipts[-1]['request_hash'])


def run_one(row,source,out,total_calls,max_replays,unknown_hashes):
    src=source/row['dataset']/row['case_id'];folder=out/row['dataset']/row['case_id'];folder.mkdir(parents=True)
    saved=json.loads((src/'recursive.json').read_text(encoding='utf-8'))
    entries=[r for r in saved.get('records',[]) if r.get('stage')=='program_execution' and r.get('mode')=='live_self_revision' and 'context' in r]
    phase='repair' if row['dataset']=='repair' else 'diagnosis'
    if not entries:
        # Already-solved common cases stay in the cohort. They cost zero new
        # calls; an absent context is never silently replaced with a new case.
        for arm in ('fixed_u','recursive'):
            retained=copy.deepcopy(saved);retained['arm']=arm;retained['new_calls']=0
            retained['retained_without_new_evaluation']=True;save(folder/(arm+'.json'),retained)
        print('RETAINED_COMMON_RESULT',row['case_id'],flush=True);return
    context=copy.deepcopy(entries[0]['context'])
    original_cap=json.loads((source/'protocol.json').read_text())['args']['calls']
    prefix_calls=original_cap-context['remaining_model_calls']
    remaining=max(0,total_calls-prefix_calls)
    source_api=json.loads((src/'recursive/api.json').read_text())
    prefix_tokens=sum(r.get('usage',{}).get('total_tokens',0) for r in source_api['receipts'][:prefix_calls])
    parent=ImprovementProgram(context['source'])
    save(folder/'COMMON_CONTEXT.json',{'context':context,'source':str(src/'recursive.json'),
        'source_sha256':hashlib.sha256((src/'recursive.json').read_bytes()).hexdigest(),
        'prefix_calls':prefix_calls,'prefix_tokens':prefix_tokens,'parent_source_sha256':parent.hash,
        'selection':'First recorded live_self_revision context, independent of later outcomes.'})
    public,metadata=(None,None) if phase=='repair' else load_public(row)
    if metadata is not None:save(folder/'metadata.json',metadata)
    print('RECOVERY_CASE',row['dataset'],row['case_id'],'prefix',prefix_calls,'new ceiling',remaining,flush=True)
    for arm in ('fixed_u','recursive'):
        inner=provider(folder/arm,max(1,remaining),500000,timeout_seconds=120)
        ap=GuardedProvider(inner,unknown_hashes)
        kwargs={'phase':phase,'arm':arm,'max_calls':remaining,'max_replays':max_replays,'max_rounds':max(1,remaining),
                'revision_on_entry':True,'base_trajectory':context.get('trajectory',[])}
        if phase=='repair':
            incumbent=context['incumbent']
            kwargs.update(env=environment(row['task_id']),initial={'changes':incumbent['proposal'].get('changes') or [],
                          'outcome':incumbent['outcome']},diagnosis=context['task_input'].get('v28_diagnosis'))
        else:
            captured=context['task_input']['v28_checkpoint']
            payload={k:copy.deepcopy(v) for k,v in captured.items() if k not in {'candidates','available_original_events'}}
            state=V28Checkpoint(row['case_id'],original.make_request(row['case_id'],payload))
            state.register_history(public['history'])
            if state.evolution_view()!=captured:raise ValueError('Captured v28 continuation checkpoint did not reconstruct exactly')
            kwargs.update(checkpoint=state,decision=context['task_input']['current_decision'],history=public['history'])
        agent=ProgramAgent(ap,**kwargs);agent.seed=parent;agent.u=parent;agent.programs={parent.hash:parent.source}
        agent.trials=copy.deepcopy(context['trials']);agent.incumbent=copy.deepcopy(context['incumbent'])
        agent.records=copy.deepcopy(context.get('observations',[]))
        agent.checkpoint_callback=lambda d,folder=folder,arm=arm:save(folder/(arm+'_progress.json'),d)
        try:result=agent.run()
        except Exception as exc:
            result=agent.result();result['execution_error']={'type':type(exc).__name__,'traceback':traceback.format_exc()}
        result.update(new_calls=inner.calls,prefix_calls=prefix_calls,total_stage_calls=prefix_calls+inner.calls,
                      prefix_tokens=prefix_tokens,new_tokens=inner.used_tokens,total_stage_tokens=prefix_tokens+inner.used_tokens)
        save(folder/(arm+'.json'),result)
        print('RECOVERY_ARM_DONE',row['case_id'],arm,'calls',result['total_stage_calls'],
              'success',result['best']['outcome'].get('success'),'positive',len(result['adopted']),
              'meta gains',sum(t['new_meta_measured_gain'] for t in result['meta_continuation_probes']),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--run',required=True)
    p.add_argument('--calls',type=int,default=16);p.add_argument('--replays',type=int,default=24)
    p.add_argument('--workers',type=int,default=2);p.add_argument('--prepare-only',action='store_true');args=p.parse_args()
    source=HERE/'studies'/args.source
    if not (source/'PREDICTIONS_FROZEN.json').exists():raise ValueError('Source predictions must be frozen')
    if (source/'INVALID_RUN.json').exists():raise ValueError('Cannot continue an invalid experiment')
    out=HERE/'studies'/args.run;out.mkdir(exist_ok=False)
    cohort=json.loads((source/'cohort.json').read_text(encoding='utf-8'));rows=cohort['rows']
    unknown=set()
    for f in (HERE/'studies').rglob('api.json'):
        ledger=json.loads(f.read_text())
        unknown.update(r['request_hash'] for r in ledger.get('receipts',[]) if r['status'] in {'UNKNOWN','IN_FLIGHT'})
    save(out/'cohort.json',cohort)
    files=list((HERE/'v28_rsi').rglob('*.py'))+[Path(__file__)]
    save(out/'protocol.json',{'args':vars(args),'all_source_cases_retained':True,'source':str(source),
        'max_new_calls':len(rows)*2*args.calls,'prefix_included_in_same_total_call_limit':True,
        'arms':['fixed_u','recursive'],'unknown_request_bodies_blocked':len(unknown),
        'component_ablation':'Internal matched old/new meta-program improvement@1 test; not a complete third-arm training run.',
        'scope':'Exact-context development recovery; common v28 preparation and earlier failure-history costs remain source references.',
        'code':{str(f.relative_to(HERE)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}})
    for f in files:
        q=out/'code_snapshot'/f.relative_to(HERE);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,q)
    if args.prepare_only:print('FROZEN_RECOVERY_PREFLIGHT',len(rows));return
    load_config()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run_one,row,source,out,args.calls,args.replays,unknown) for row in rows]):f.result()
    save(out/'PREDICTIONS_FROZEN.json',{str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in out.rglob('*.json') if f.stem in {'fixed_u','recursive'}})
    scores=[]
    for row in rows:
        folder=out/row['dataset']/row['case_id']
        for arm in ('fixed_u','recursive'):
            d=json.loads((folder/(arm+'.json')).read_text(encoding='utf-8'))
            s={'success':d['best']['outcome']['success'],'absolute_error':d['best']['outcome']['absolute_error']} if row['dataset']=='repair' else score_frozen(row,d,json.loads((folder/'metadata.json').read_text(encoding='utf-8')))
            scores.append({'dataset':row['dataset'],'case_id':row['case_id'],'arm':arm,'score':s,
                'total_stage_calls':d.get('total_stage_calls',0),'total_stage_tokens':d.get('total_stage_tokens',0),
                'adopted':len(d.get('adopted',[])),'activated_meta_used':d.get('activated_meta_used_for_later_self_revision',False),
                'meta_gains':sum(t['new_meta_measured_gain'] for t in d.get('meta_continuation_probes',[]))})
    save(out/'scores.json',scores);print('FROZEN_RECOVERY_COMPLETE',out,flush=True)


if __name__=='__main__':main()
