"""Localized method update from actual failed history, then fresh-task transfer.

The localized-edit initializer is a shared engineering fix, not learned RSI.
Old43 costs remain referenced; new continuation budgets are explicit.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

from run_capability_pilot import Factory,episode,load_context,read,run_rounds,sha,study
from run_attribution import HERE,load_config,save
from run_repair import environment
from v28_rsi.capability_agent import CapabilityBundle,CapabilityEpisode,compare_reports,fork_episode,observed_quality
from v28_rsi.delta_capability_modifier import delta_capability_modifier
from v28_rsi.procedural_memory import ProceduralMemory
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.paired_oracle import ResponseBank


def recover(source,row,seed,folder,limits,factory,prior):
    ctx=load_context(source,row)
    counters=prior['cost'] if 'state' not in prior else prior['state']['cost']
    model=factory.model(folder,limits,prefix_tokens=counters['tokens'])
    engine=ProgramAgent(model,phase='repair',env=environment(row['task_id']),initial={
        'changes':ctx['incumbent']['proposal']['changes'],'outcome':ctx['incumbent']['outcome']},
        max_calls=counters['model_calls']+limits['model_calls'],max_replays=counters['replays']+limits['replays'],
        max_queries=counters['queries']+limits['queries'])
    engine.records=copy.deepcopy(prior['records'])
    engine.preserve_tested_results(0)
    if 'state' in prior:
        engine.trials=copy.deepcopy(prior['state']['trials'])
        engine.incumbent=copy.deepcopy(prior['state']['incumbent'])
    engine.calls=counters['model_calls'];engine.logical_tokens=counters['tokens']
    engine.replays=counters['replays'];engine.diagnostic_queries=counters['queries']
    result=CapabilityEpisode(engine,seed,task_key=row['case_id'],split='train',namespace='telecom_pilot')
    engine.checkpoint_callback=lambda *_:save(folder/'progress.json',result.report())
    return result


def state(session):
    return {'records':copy.deepcopy(session.engine.records),'state':{'cost':session.cost(),
        'trials':copy.deepcopy(session.engine.trials),'incumbent':copy.deepcopy(session.engine.incumbent)}}


def setup(args):
    out,source,support=study(args.run),study(args.source),study(args.support)
    old=CapabilityBundle(**read(support/'SEED_BUNDLE.json'))
    seed=CapabilityBundle(**dict(old.sources(),modifier=delta_capability_modifier()))
    rows=read(source/'cohort.json')['rows']
    predictions={k.replace('\\','/'):v for k,v in read(support/'PREDICTIONS_FROZEN.json').items()}
    prior_path=support/'training/learner/result.json'
    if sha(prior_path)!=predictions['training/learner/result.json']:raise ValueError('Support prediction changed')
    out.mkdir(exist_ok=False)
    save(out/'SPLITS.json',{'train':rows[:1],'validation':rows[1:3],'future':rows[3:]})
    save(out/'SEED_BUNDLE.json',seed.sources())
    save(out/'SOURCE_PINS.json',{'source':source.name,'cohort':sha(source/'cohort.json'),
        'snapshots':sha(source/'SNAPSHOTS_FROZEN.json')})
    save(out/'PRIOR_REPORT.json',read(prior_path))
    files=list((HERE/'v28_rsi').rglob('*.py'))+[Path(__file__),HERE/'run_capability_pilot.py',HERE/'run_attribution.py',
        HERE/'run_repair.py',HERE/'run_role_study.py',HERE/'run_frozen_recovery.py',
        HERE.parent/'implementation/corex_rsi/tau2_adapter.py',HERE.parent/'upgrade_v2/runtime/http_provider.py',
        HERE.parent/'upgrade_v2/runtime/corex_runtime.py']
    code={}
    for path in files:
        relative=str(path.relative_to(HERE.parent)).replace('\\','/')
        target=out/'code_snapshot'/relative;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(path.read_bytes());code[relative]=sha(path)
    protocol={'args':dict(vars(args),deadline=args.deadline.isoformat()),'code':code,
        'generation_budget':{'model_calls':3,'tokens':400000,'replays':0,'queries':0},
        'probe_budget':{'model_calls':8,'tokens':400000,'replays':12,'queries':8},
        'maximum_new_logical_calls':83,'maximum_new_tokens':4400000,
        'support_cost_reference':'capability_pilot_43/RESULTS.json',
        'scope':'Conditional task-method update/transfer after shared localized-edit interface fix. No recursive modifier improvement or full-stream superiority claim.',
        'freeze':'A real candidate is frozen before local probes and fresh validation/future bodies are decoded.',
        'old_history':'All old actual observations remain shared and costed by reference. New8call suffixes are additional, not a reset pretending to remain within the original32call ceiling.'}
    save(out/'protocol.json',protocol)
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    return out,source,protocol


def verify(out):
    protocol=read(out/'protocol.json')
    for name,value in read(out/'INPUTS_FROZEN.json').items():
        if sha(out/name)!=value:raise ValueError('Frozen input changed')
    for name,value in protocol['code'].items():
        if sha(HERE.parent/name)!=value:raise ValueError('Code changed before evaluation')
    return protocol


def generate(args):
    out,source,protocol=setup(args)
    if args.prepare_only:print('DELTA_RECOVERY_PREFLIGHT',args.run,flush=True);return
    load_config();factory=Factory(out,args)
    seed=CapabilityBundle(**read(out/'SEED_BUNDLE.json'));row=read(out/'SPLITS.json')['train'][0]
    gen=recover(source,row,seed,out/'generation',protocol['generation_budget'],factory,read(out/'PRIOR_REPORT.json'))
    feedback=gen.process_feedback(maximum=12,include_prior=True)
    # Include old actual process events, not an assumed task cause.
    old=read(out/'PRIOR_REPORT.json')
    feedback['prior_actual_events']=[copy.deepcopy(r) for r in old['records']
        if r.get('stage')=='capability_candidate_rejected']
    candidate,raw=gen.propose(feedback,between_tasks=True)
    save(out/'GENERATION.json',gen.report());save(out/'RECOVERY_STATE.json',state(gen))
    save(out/'CANDIDATE.json',{'candidate':candidate.sources() if candidate else None,'raw':raw,
        'origin':gen.proposal_origin(candidate) if candidate else None})
    save(out/'CANDIDATES_FROZEN.json',{name:sha(out/name) for name in ('GENERATION.json','RECOVERY_STATE.json','CANDIDATE.json')})
    print('DELTA_RECOVERY_GENERATED',args.run,'candidate',candidate is not None,flush=True)


def evaluate(args):
    out=study(args.run);protocol=verify(out)
    if (out/'RESULTS.json').exists():raise ValueError('Completed run is not repeated')
    for name,value in read(out/'CANDIDATES_FROZEN.json').items():
        if sha(out/name)!=value:raise ValueError('Frozen candidate changed')
    frozen=read(out/'CANDIDATE.json')
    if frozen['candidate'] is None:
        save(out/'RESULTS.json',{'candidate_generated':False,'validation_measured':0,'future_measured':0});return
    load_config();factory=Factory(out,args);source=study(args.source)
    seed=CapabilityBundle(**read(out/'SEED_BUNDLE.json'));candidate=CapabilityBundle(**frozen['candidate'])
    split=read(out/'SPLITS.json');limits=protocol['probe_budget'];row=split['train'][0]
    # Local recovery is an explicit independently charged suffix, not free trials.
    base=recover(source,row,seed,out/'local_source',limits,factory,read(out/'RECOVERY_STATE.json'))
    bank=ResponseBank();local=[]
    for label,bundle in (('old',seed),('new',candidate)):
        folder=out/'local'/label
        model=factory.model(folder,limits,prefix_tokens=base.engine.logical_tokens,bank=bank,label=label)
        branch=fork_episode(base,bundle,model,limits=limits,env=environment(row['task_id']))
        branch.engine.checkpoint_callback=lambda *_,b=branch,f=folder:save(f/'progress.json',b.report())
        run_rounds(branch,folder);save(folder/'REPORT.json',branch.report());local.append(branch.report())
    trial=compare_reports(local[0],local[1],seed,candidate);save(out/'LOCAL_TRIAL.json',trial)
    store=ProceduralMemory(out/'memory','telecom_pilot');store.initialize(seed)
    plan=store.declare_validation(candidate,parent_hash=seed.hash,support_tasks=[row['case_id']],
        validation_tasks=[r['case_id'] for r in split['validation']],budget=limits,origin=frozen['origin'])
    results={};promotion=False;rejection=None
    for phase in ('validation','future'):
        if phase=='future' and not promotion:break
        pairs=[]
        for item in split[phase]:
            bank=ResponseBank();reports=[]
            for label,bundle in (('old',seed),('new',candidate)):
                folder=out/phase/item['case_id']/label
                branch=episode(source,item,bundle,folder,limits,factory,split='test' if phase=='future' else 'development_validation',
                               bank=bank,label=label,within=False)
                run_rounds(branch,folder);save(folder/'REPORT.json',branch.report());reports.append(branch.report())
            pair=compare_reports(reports[0],reports[1],seed,candidate)
            pairs.append(pair);save(out/phase/item['case_id']/'TRIAL.json',pair)
        results[phase]=pairs
        if phase=='validation':
            try:store.promote(plan,pairs);promotion=True
            except ValueError as exc:rejection=str(exc)
            save(out/'MEMORY_FROZEN.json',store.freeze())
    paths=[p for p in out.rglob('*.json') if 'code_snapshot' not in p.parts]
    save(out/'PREDICTIONS_FROZEN.json',{str(p.relative_to(out)):sha(p) for p in paths})
    accounting={'physical_calls':0,'known_tokens':0,'unknown_reserved_tokens':0,'unknown':0,'in_flight':0}
    for path in out.rglob('api.json'):
        d=read(path);accounting['physical_calls']+=d['calls'];accounting['known_tokens']+=d['used_tokens']
        accounting['unknown_reserved_tokens']+=d.get('unknown_reserved_tokens',0)
        for key,status in (('unknown','UNKNOWN'),('in_flight','IN_FLIGHT')):
            accounting[key]+=sum(r['status']==status for r in d['receipts'])
    save(out/'RESULTS.json',{'local':trial,**results,'promoted':promotion,'rejection':rejection,
        'accounting':accounting,'generation_cost':read(out/'GENERATION.json')['cost'],
        'scope':protocol['scope'],'prior_cost_reference':protocol['support_cost_reference'],
        'recursive_modifier_gain':False})
    print('DELTA_RECOVERY_COMPLETE',args.run,json.dumps(accounting),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True)
    p.add_argument('--source',default='capability_stream_dev_42');p.add_argument('--support',default='capability_pilot_43')
    p.add_argument('--stage',choices=['generate','evaluate'],default='generate')
    p.add_argument('--deadline',type=datetime.fromisoformat,required=True);p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args()
    if args.deadline.tzinfo is None:raise ValueError('Timezone-aware deadline required')
    generate(args) if args.stage=='generate' else evaluate(args)


if __name__=='__main__':
    main();os._exit(0)
