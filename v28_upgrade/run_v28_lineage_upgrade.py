"""Prospective four-arm study. Never starts while another paid run is active.

Old additive86/87 code, inputs, checkpoints and policies remain unchanged.
"""
import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import run_v28_additive_upgrade as old
from run_capability_pilot import read,sha,study
from run_attribution import HERE,load_config
from v28_rsi.additive_io import durable_save as save,install_io_safety
from v28_rsi.additive_memory import SkillLedger
from v28_rsi.additive_repair import AdditiveRepairSession,NativeBudget,family
from v28_rsi.additive_learning import training_packet
from v28_rsi.repair import RepairSession
from v28_rsi.core import digest,EXPECTED_CORE_SHA256
from draft_rsi.lineage import DraftLedger
from draft_rsi.learning import DiverseMemory,update_memory,learn_draft
from draft_rsi.validation import ValidationBank

ARMS=('v28_base','experience','fixed_skills','evolving_skills')
ENHANCED=ARMS[1:]


def prepare(name,n=12,new_tokens=12000000,source='v28_additive_86',reuse=True,repair_evidence=None):
    out=study(name);out.mkdir(exist_ok=False)
    historical=study(source);frozen=read(historical/'FROZEN_MEMORY.json')
    rows=old.cohort_subset(read(study('skill_stream_81')/'COHORT.json'),n)
    save(out/'COHORT.json',rows);save(out/'INITIAL_STATE.json',frozen)
    if repair_evidence:
        from draft_rsi.repair_witnesses import collect_repair_witnesses
        save(out/'DEVELOPMENT_WITNESSES.json',collect_repair_witnesses(repair_evidence))
    costs=read(historical/'GLOBAL_LEDGER.json');prefix=costs.get('recovery_prefix_cost',{})
    prior_tokens=costs['known_tokens']+costs['reserved_or_inflight_tokens']+prefix.get('known_tokens',0)+prefix.get('reserved_tokens',0)
    prior_calls=costs['physical_calls']+prefix.get('physical_calls',0)
    if reuse:
        assert read(historical/'STATUS.json')['stage']=='complete'
        save(out/'REUSE_COMPLETE.json',{'source':source,'prediction_seal':sha(historical/'PREDICTIONS_FROZEN.json'),
            'ledger':costs,'files':{p.relative_to(historical).as_posix():sha(p) for p in historical.rglob('*.json')
                if p.name in {'api.json','CACHE.json','REQUEST.json','RESULT.json'} and 'code_snapshot' not in p.parts}})
    files=[Path(__file__),HERE/'after_180_lineage_pilot.py',HERE/'run_v28_additive_upgrade.py',HERE/'run_attribution.py',HERE/'run_repair.py',
        HERE/'run_capability_pilot.py',HERE/'run_executable_skill_trial.py',
        HERE/'run_three_capability_trial.py',HERE/'run_skill_stream.py',HERE/'run_who184_guarded.py',HERE/'run_who184_accumulation.py',
        *list((HERE/'v28_rsi').rglob('*.py')),*list((HERE/'draft_rsi').rglob('*.py'))]
    pins={}
    for p in files:
        rel=p.relative_to(HERE).as_posix();dest=out/'code_snapshot'/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes());pins[rel]=sha(p)
    external=[HERE.parent/'implementation/corex_rsi/tau2_adapter.py',
        HERE.parent/'upgrade_v2/runtime/http_provider.py',HERE.parent/'upgrade_v2/runtime/corex_runtime.py']
    external_pins={}
    for p in external:
        dest=out/'code_snapshot/external'/p.parent.name/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(p.read_bytes());external_pins[str(p)]=sha(p)
    save(out/'PROTOCOL.json',{'arms':ARMS,'n':n,'code':pins,'core_sha256':EXPECTED_CORE_SHA256,
        'external_code':external_pins,
        'learning_block':3 if n<=12 else 6,
        'per_case_per_arm':{'calls':49,'known_plus_reserved_tokens':2000000,'queries':32,'replays':32,'actions':10},
        'global_calls':n*(25+4*49)+(prior_calls if reuse else 0),
        'global_tokens':new_tokens+(prior_tokens if reuse else 0),'new_token_allowance':new_tokens,
        'initial_knowledge_source':source,'source_frozen_state_sha256':sha(historical/'FROZEN_MEMORY.json'),
        'development_witness_source':repair_evidence,
        'direct_control':'fixed_skills and evolving_skills share exactly the same experience, immutable old anchors and inference class. Only evolving_skills can inherit qualified successors. Frozen inference has identical budgets; learning costs belong to training.',
        'drafts':'Import historical rejected candidates as independent roots. Prefer an evidenced useful training root. Every subsequent attempt names its latest draft parent, even after failure; never replace it with a fresh bootstrap.',
        'evidence':'Reject missing initial diagnostic keys before execution. New aliases require preceding readonly queries. Preserve old verification and closed native interfaces.',
        'validation':'Accumulate train episodes across blocks, balance old/new and success/failure, retain original episode query/replay pools. Parent and child receive equal remaining native allowances. Cached immutable native receipts carry provenance. Budget-unavailable cases block qualification, not disappear.',
        'admission':'At least2distinct episode successes, at least1new native recovery over deployed closed skill library, no native regressions. This is executor qualification, not proof of full-pipeline superiority.',
        'learning':'Every learning_block training episodes (3for12case pilot,6for larger runs): shared aliased-ID experience update, same complete response logically charged to all3enhanced arms; one inherited draft correction. Pilot has2real successor opportunities. Provider and original task pool ceilings include learning and validation.',
        'metrics':'Seal online outcomes before learning. Preserve charged development search successes separately. Primary effect is frozen evolving_skills vs fixed_skills; compare both with base and experience. No test-time promotion.',
        'scope':'Repeated controlled tau2 recovery development inputs, not Who&When, official full-dialogue ranking or independent SOTA.'})
    save(out/'SOURCE_PINS.json',{str(historical/'FROZEN_MEMORY.json'):sha(historical/'FROZEN_MEMORY.json'),
        **read(historical/'SOURCE_PINS.json')})
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    save(out/'STATUS.json',{'stage':'prepared','n':n,'paid_queue_running':False})
    print('LINEAGE_PREPARED',name,n,'NO_API_CALLS')


def verify(out):
    for name,pin in read(out/'INPUTS_FROZEN.json').items():assert sha(out/name)==pin
    for rel,pin in read(out/'PROTOCOL.json')['code'].items():assert sha(HERE/rel)==pin
    for path,pin in read(out/'PROTOCOL.json').get('external_code',{}).items():assert sha(path)==pin
    for path,pin in read(out/'SOURCE_PINS.json').items():assert sha(path)==pin
    assert sha(HERE/'v28_rsi/_vendor/candidate_v28.py')==EXPECTED_CORE_SHA256


class SharedNotes:
    def __init__(self,providers):self.providers=providers
    def generate(self,request):
        first=self.providers[0].generate(request)
        for p in self.providers[1:]:
            if p.generate(request)!=first:raise AssertionError('Shared experience update diverged')
        return first


def solve(arm,model,pool,context,memory,fixed,evolving,split):
    if context['solved_in_shared_prefix']:
        session=SimpleNamespace(env=pool,provider=model,best=copy.deepcopy(context['initial']),
            feedback=copy.deepcopy(context['initial_feedback']),diagnosis=None,skill_feedback=[])
        return session,{'success':True,'common_prefix_success':True,'best':copy.deepcopy(session.best),
            'experience_hash':memory.snapshot()['hash'] if arm in ENHANCED else None}
    reserve_calls=4 if split=='train' and arm=='evolving_skills' else 2 if split=='train' and arm in ENHANCED else 0
    env=old._SolveNative(pool,8 if split=='train' and arm=='evolving_skills' else 0,
                         4 if split=='train' and arm=='evolving_skills' else 0)
    kwargs={'max_calls':max(0,model.max_calls-reserve_calls),'rounds':8,
        'initial':context['initial'],'initial_feedback':context['initial_feedback']}
    if arm=='v28_base':session=RepairSession(model,env,mode='fixed_u',diagnosis=context['diagnosis'].decision,**kwargs)
    else:session=AdditiveRepairSession(model,env,attachment=context['diagnosis'],experience=memory,
        skills=None if arm=='experience' else fixed if arm=='fixed_skills' else evolving,**kwargs)
    try:result=session.run()
    except Exception as exc:result=session.result();result['error']={'type':type(exc).__name__,'message':str(exc)}
    session.env=pool
    return session,dict(result,success=bool(session.best['outcome']['success']),common_prefix_success=False)


def refresh_costs(out,records):
    for row,arm,session,model,prefix in records:
        cost={'calls':prefix.calls+model.calls,'tokens':prefix.used_tokens+model.used_tokens,
            'reserved_tokens':prefix.unknown_reserved_tokens+model.unknown_reserved_tokens,
            'queries':session.env.queries,'replays':session.env.replays}
        assert cost['calls']<=49 and cost['tokens']+cost['reserved_tokens']<=2000000
        assert cost['queries']<=32 and cost['replays']<=32
        result=row[arm];result['cost']=cost
        result['development_search_success']=result['success'] or bool(getattr(session,'validation_success',None))
        if getattr(session,'validation_success',None):result['development_search_receipt']=copy.deepcopy(session.validation_success)
        save(out/'cases'/str(row['ordinal'])/arm/'ACCOUNTING.json',{'cost':cost,
            'online_success':result['success'],'development_search_success':result['development_search_success']})


def execute(name):
    out=study(name);verify(out);protocol=read(out/'PROTOCOL.json')
    state_file=HERE/'RESEARCH_SESSION_2026-11-05.json'
    if state_file.exists() and read(state_file).get('active_paid_run'):
        raise RuntimeError('Existing paid queue still active; no parallel lineage dispatch')
    budget_plan=HERE/'V28_ADDITIVE_BUDGET_CONTINUATION.json'
    if budget_plan.exists() and read(budget_plan).get('stage') in ('waiting_for_source','running_continuation'):
        raise RuntimeError('Original180budget continuation still pending; no new experiment')
    if os.environ.get('PYTHONHASHSEED')!='0':raise RuntimeError('Set PYTHONHASHSEED=0 before launching this reproducible study')
    with (out/'STARTED.json').open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'no_restart':True},f)
    load_config()
    if os.environ.get('DEEPSEEK_API_BASE','https://api.deepseek.com').rstrip('/')!='https://api.deepseek.com':raise ValueError('Authorized official endpoint required')
    from v28_rsi.pooled_http import install
    import run_three_capability_trial as base
    install();Guard=install_io_safety()
    base.transport.transport.MAX_CALLS=protocol['global_calls'];base.transport.transport.MAX_TOKENS=protocol['global_tokens']
    gate=Guard(out);old.register_prior(out,gate,base)
    initial=read(out/'INITIAL_STATE.json');memory=DiverseMemory()
    for n in initial['experience']['notes']:memory.append({k:v for k,v in n.items() if k!='id'},split='train')
    fixed=SkillLedger(initial['skills']['anchors']);evolving=DraftLedger(initial['skills']['anchors']);bank=ValidationBank()
    predictions=[];records=[];updates=[];cohort=read(out/'COHORT.json')
    witnesses=(read(out/'DEVELOPMENT_WITNESSES.json')['by_family']
        if protocol.get('development_witness_source') else {})
    template=old.environment(cohort[0]['task_id'])
    evolving.import_rejected(initial['skills']['archive'],source=protocol['initial_knowledge_source'],
        initial_keys=set(cohort[0]['initial_diagnostics']),spec=template.replay_specification())
    if state_file.exists():
        state=read(state_file);state.update(active_paid_run=name,no_active_paid_queue=False);save(state_file,state)
    all_sessions={arm:[] for arm in ARMS};all_models={arm:[] for arm in ARMS}
    def save_state(stage,completed):
        save(out/'PREDICTIONS_PARTIAL.json',predictions)
        save(out/'CHECKPOINTS'/str(completed)/'STATE.json',{'experience':memory.snapshot(),'fixed_skills':fixed.snapshot(),
            'drafts':evolving.snapshot(),'validation_bank':bank.snapshot(),'updates':updates})
        save(out/'STATUS.json',{'stage':stage,'completed':completed,'n':len(cohort),'paid_queue_running':stage=='running'})
    for split in ('train','test'):
        if split=='test':
            save(out/'FROZEN_STATE.json',{'experience':memory.freeze(),'fixed_skills':fixed.freeze(),
                'evolving_skills':evolving.freeze(),'validation_bank':bank.freeze()})
        phase=[r for r in cohort if r['stream_split']==split]
        block_size=protocol.get('learning_block',6)
        for start in range(0,len(phase),block_size):
            group=phase[start:start+block_size]
            for row in group:
                item={'ordinal':row['ordinal'],'split':split,'family':row['family']};predictions.append(item)
                prefix=base.Model(gate,out/'cases'/str(row['ordinal'])/'shared',calls=25,token_cap=2000000)
                try:
                    if gate.stop:raise RuntimeError('Global budget/transport boundary reached')
                    shared=NativeBudget(old.environment(row['task_id']),queries=32,replays=32)
                    context=old.shared_prefix(row,prefix,shared)
                    save(out/'cases'/str(row['ordinal'])/'SHARED_V28_CONTEXT.json',
                        {**{k:v for k,v in context.items() if k!='diagnosis'},
                         'diagnosis_receipt':vars(context['diagnosis']) if context['diagnosis'] else None})
                    current={}
                    for arm in ARMS:
                        model=base.Model(gate,out/'cases'/str(row['ordinal'])/arm/'model',calls=max(0,49-prefix.calls),
                            token_cap=max(0,2000000-prefix.used_tokens-prefix.unknown_reserved_tokens))
                        pool=NativeBudget(old.environment(row['task_id']),queries=32,replays=32)
                        pool.queries=context['native_queries'];pool.replays=context['native_replays'];pool.events=copy.deepcopy(context['native_observations'])
                        session,result=solve(arm,model,pool,context,memory,fixed,evolving,split)
                        item[arm]=copy.deepcopy(result);current[arm]=session
                        records.append((item,arm,session,model,prefix));all_sessions[arm].append(session);all_models[arm].append(model)
                        save(out/'cases'/str(row['ordinal'])/arm/'ONLINE_PREDICTION.json',copy.deepcopy(result))
                    if split=='train':bank.add('episode_'+digest({'public':row['public_signature'],'case':row['case_id']})[:20],
                        current['evolving_skills'],current['fixed_skills'],split='train',round_index=start//block_size)
                except Exception as exc:
                    for arm in ARMS:
                        if arm not in item:item[arm]={'success':False,'error':{'type':type(exc).__name__,'message':str(exc)},'unavailable':True}
                print('LINEAGE_CASE',row['ordinal'],{a:item[a]['success'] for a in ARMS},flush=True)
            if split=='train' and not gate.stop:
                owners=[next((m for m in reversed(all_models[a]) if m.max_calls-m.calls>=2 and not m.blocked_unknown),None) for a in ENHANCED]
                if all(owners):
                    try:updates.append({'stage':'shared_experience','report':update_memory(SharedNotes(owners),bank.examples(),memory)})
                    except Exception as exc:updates.append({'stage':'shared_experience','error':str(exc)})
                owner=next((m for m in reversed(all_models['evolving_skills']) if m.calls<m.max_calls and not m.blocked_unknown),None)
                if owner and bank.entries:
                    # Give persistent failed heads priority; rotate their last-attempt round.
                    families={family(e['public']) for e in bank.entries.values()}
                    def rank(f):
                        parent=evolving.parent(f)
                        return (0 if parent else 1,parent['round'] if parent else -1,f)
                    focus=min(families,key=rank)
                    reference=next(e['session'] for e in bank.entries.values() if family(e['public'])==focus)
                    prefix_nodes=[]
                    for n in evolving.anchors[0]['steps'] if evolving.anchors else []:
                        if n['op'] not in ('query','resolve'):break
                        prefix_nodes.append(copy.deepcopy(n))
                    try:updates.append({'stage':'draft_successor','report':learn_draft(owner,evolving,bank,family=focus,
                        spec=reference.env.replay_specification(),prefix=prefix_nodes,
                        experience=memory.selected(phase='repair',family=focus),round_index=start//block_size,
                        witnesses=[r['example'] for r in witnesses.get(focus,[])])})
                    except Exception as exc:updates.append({'stage':'draft_successor','error':str(exc)})
            refresh_costs(out,records);save_state('running',len(predictions))
    save(out/'PREDICTIONS.json',predictions);save(out/'PREDICTIONS_FROZEN.json',{'sha256':sha(out/'PREDICTIONS.json')})
    scores={split:{a:{'n':0,'online_success':0,'with_development_search_success':0} for a in ARMS} for split in ('train','test')}
    for row in predictions:
        for a in ARMS:
            value=scores[row['split']][a];value['n']+=1;value['online_success']+=bool(row[a]['success'])
            value['with_development_search_success']+=bool(row[a].get('development_search_success',row[a]['success']))
    test=[r for r in predictions if r['split']=='test'];new={digest(n['skill']) for n in evolving.active}
    inherited=[{'ordinal':r['ordinal'],'feedback':f} for r in test for f in r['evolving_skills'].get('actual_skill_feedback',[])
               if f['skill_hash'] in new and f.get('actual_evaluations')]
    save(out/'RESULTS.json',{'scores':scores,'paired_frozen':{
        'gains':[r['ordinal'] for r in test if r['evolving_skills']['success'] and not r['fixed_skills']['success']],
        'losses':[r['ordinal'] for r in test if r['fixed_skills']['success'] and not r['evolving_skills']['success']]},
        'frozen_successor_executions':inherited,'updates':updates,'ledger':read(out/'GLOBAL_LEDGER.json'),
        'coverage':{'all_rows_attempted_before_global_stop':not gate.stop,
            'diagnosis_unavailable':{a:sum(bool(r[a].get('unavailable')) for r in predictions) for a in ARMS}},
        'scope':protocol['scope']})
    save_state('complete',len(predictions))
    if state_file.exists():
        state=read(state_file)
        if state.get('active_paid_run')==name:
            state.update(active_paid_run=None,no_active_paid_queue=True,latest_repair_entrypoint='studies/'+name+'/RESULTS.json')
            save(state_file,state)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--stage',choices=['prepare','audit','execute'],required=True)
    p.add_argument('--n',type=int,default=12);p.add_argument('--repair-evidence')
    args=p.parse_args()
    if args.stage=='prepare':prepare(args.run,args.n,repair_evidence=args.repair_evidence)
    elif args.stage=='audit':verify(study(args.run));print('LINEAGE_FROZEN_OK')
    else:
        try:execute(args.run)
        except BaseException as exc:
            out=study(args.run)
            if (out/'STARTED.json').exists() and read(out/'STARTED.json')['pid']==os.getpid():
                save(out/'STATUS.json',{'stage':'worker_failed','paid_queue_running':False,'error':str(exc)})
                session=HERE/'RESEARCH_SESSION_2026-11-05.json'
                if session.exists():
                    state=read(session)
                    if state.get('active_paid_run')==args.run:
                        state.update(active_paid_run=None,no_active_paid_queue=True);save(session,state)
            raise
