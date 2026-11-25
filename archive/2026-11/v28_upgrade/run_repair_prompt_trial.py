"""Two exploratory prompt-RSI rounds on one real frozen native repair failure.

The three arms share all historical facts/costs, not a hand-written repair.
Candidates are trialled even without prior promotion; trial lineage and verified
improvement are distinct. Total new allowance24calls/800k tokens per arm.
"""
import argparse
import copy
from datetime import datetime
import json
from pathlib import Path

import run_who184_guarded as base
from run_attribution import HERE,save,load_config,HTTPDiagnosisProvider,HTTPConfig
from v28_rsi.core import digest
from v28_rsi.rule_admission import extend_selection
from v28_rsi.repair_prompt_trial import RepairPromptPolicy,TaskPromptProvider,feedback,public


read,sha,study=base.read,base.sha,base.study
ARMS=('strong','fixed','recursive')
PREFIX_SOURCE='complete_feedback_recovery_54_agent_preflight'
base.transport.MAX_CALLS=90;base.transport.MAX_TOKENS=2500000


def prepare(name):
    source=study(PREFIX_SOURCE);data=read(source/'COMMON_PREFIX.json')
    pins=read(source/'INPUTS_FROZEN.json')
    assert sha(source/'COMMON_PREFIX.json')==pins['COMMON_PREFIX.json']
    for boundary in data['boundaries']:
        start,end=boundary['begin'],boundary['begin']+boundary['length']
        assert digest(data['merged_records'][start:end])==boundary['records_hash']
    out=study(name);out.mkdir(exist_ok=False)
    save(out/'COMMON_PREFIX.json',data)
    original=study('strong_accumulation_source_51')/'repair'/data['host_row']['case_id']/'INITIAL_CONTEXT.json'
    assert sha(original)==data['native_context_sha256']
    from v28_rsi.ledger_prompt_overlay import ledger_template_manifest
    save(out/'PROTOCOL.json',{'n_tasks':1,'arms':list(ARMS),'rounds':2,
        'new_calls_per_arm':24,'new_tokens_per_arm':800000,'new_replays_per_arm':64,'new_queries_per_arm':32,
        'batch_physical_calls':90,'batch_known_plus_reserved_tokens':2500000,
        'task_calls_by_round':{'strong':[8,16],'fixed':[8,8],'recursive':[8,8]},
        'learning_calls_by_round':{'strong':[0,0],'fixed':[4,4],'recursive':[4,4]},
        'task_budget_by_round':{'replays':32,'queries':16},
        'learning':'Fixed U0 generates/refines task prompt rules twice each round. Recursive uses current trial Ut to propose Ut+1, and actually uses Ut+1 to generate a task descendant. At most2calls per retrieval/proposal stage. Legal declines retain current branch.',
        'execution':'All trial methods execute actual native interventions. Active trial candidates can continue even without gain, inside isolated development branches; no promotion claimed from legality or prompt hashes.',
        'historical_prefix_cost':data['prefix_cost'],'historical_prefix_physical_cost':data['prefix_physical_cost'],
        'scope':'One already observed same-task development failure, not fresh generalization, official tau2 dialogue score, or SOTA. Two rounds are not two independent tasks. Strong arm receives all24modelcall slots for repair; learning overhead consumes8of24slots in the learned arms.',
        'feedback':'All real records indexed, full ordered action/receipt witnesses retrieved by hash. Host identity/fault strings removed; assertions stay inside the native evaluator. No fabricated successful plan.',
        'lineage':'Track proposed/actual-used/task-rule-change/functional-gain/persistent-promotion separately. Exploration is not verified evolution.',
        'strong_executor':ledger_template_manifest(),'source_prefix_sha256':sha(source/'COMMON_PREFIX.json'),
        'code':{}})
    files=[Path(__file__),HERE/'run_who184_guarded.py',HERE/'run_who184_accumulation.py',HERE/'run_attribution.py',
        HERE/'run_repair.py',*list((HERE/'v28_rsi').rglob('*.py')),
        HERE.parent/'upgrade_v2/runtime/http_provider.py',HERE.parent/'upgrade_v2/runtime/corex_runtime.py',
        HERE.parent/'implementation/corex_rsi/tau2_adapter.py']
    code={}
    for file in files:
        rel=file.relative_to(HERE.parent).as_posix();dest=out/'code_snapshot'/rel
        dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(file.read_bytes());code[rel]=sha(file)
    protocol=read(out/'PROTOCOL.json');protocol['code']=code;save(out/'PROTOCOL.json',protocol)
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    print('REPAIR_TRIAL_FROZEN',name,flush=True)


class Gate(base.GuardedGate):
    def __init__(self,out):
        super().__init__(out)
        prior={'physical_calls':0,'known_tokens':0,'reserved_tokens':0}
        dry=HTTPDiagnosisProvider(HTTPConfig())
        for p in out.rglob('api.json'):
            j=read(p);prior['physical_calls']+=j['calls'];prior['known_tokens']+=j['used_tokens']
            prior['reserved_tokens']+=j['unknown_reserved_tokens']
            for r in j['receipts']:
                if r['status']=='COMPLETE' and (p.parent/'RESULT.json').exists():
                    raw=read(p.parent/'RESULT.json')
                    if digest(raw)==r.get('parsed_response_hash'):
                        self.bank[r['request_hash']]=(raw,r['usage']['total_tokens'],str(p.parent.relative_to(out)))
                elif r['status']=='COMPLETE' and r.get('output_valid') is False:
                    self.invalid_bank[r['request_hash']]=(r['usage']['total_tokens'],str(p.parent.relative_to(out)))
        self.prefix=prior

    def generate(self,folder,request,output=4096):
        save(folder/'REQUEST.json',request)
        result=super().generate(folder,request,output)
        save(folder/'RESULT.json',result)
        return result


class ArmGate:
    def __init__(self,root,out,arm):
        self.root,self.out,self.arm=root,out,arm
        path=out/'ARM_SPEND.json';self.cost=read(path).get(arm,{'calls':0,'tokens':0,'reserved':0}) if path.exists() else {'calls':0,'tokens':0,'reserved':0}
        self.unresolved=self.cost['reserved']>0

    @property
    def stop(self):return self.root.stop or self.unresolved
    def accounting(self,folder):return self.root.accounting(folder)

    def generate(self,folder,request,output=4096):
        import os
        dry=HTTPDiagnosisProvider(HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=output))
        body,reservation=dry.prepare(request);key=digest(body)
        needed=self.root.bank[key][1] if key in self.root.bank else reservation
        if self.stop or self.cost['calls']>=24 or self.cost['tokens']+self.cost['reserved']+needed>800000:
            raise ValueError('Arm new-only total budget or unresolved-request boundary; no dispatch')
        self.cost['calls']+=1
        try:return self.root.generate(folder,request,output)
        finally:
            if (folder/'api.json').exists():
                account=self.root.accounting(folder)
                self.cost['tokens']+=account['logical_tokens']
                j=read(folder/'api.json');self.cost['reserved']+=j['unknown_reserved_tokens']
                self.unresolved=self.cost['reserved']>0
            path=self.out/'ARM_SPEND.json';all_costs=read(path) if path.exists() else {}
            all_costs[self.arm]=copy.deepcopy(self.cost);save(path,all_costs)


def verify(name,stage):
    out=study(name)
    for rel,value in read(out/'INPUTS_FROZEN.json').items():assert sha(out/rel)==value
    for rel,value in read(out/'PROTOCOL.json')['code'].items():assert sha(HERE.parent/rel)==value
    marker=out/(stage+'_STARTED.json')
    if marker.exists():raise ValueError('A started stage cannot be automatically repeated')
    save(marker,{'at':datetime.now().astimezone().isoformat()})
    load_config()
    from v28_rsi.pooled_http import install
    install()
    return out,Gate(out),read(out/'COMMON_PREFIX.json')


def state_from_prefix(data):
    from types import SimpleNamespace
    from v28_rsi.program_agent import ProgramAgent
    initial=data['native_context']['incumbent']
    view=SimpleNamespace(phase='repair',initial_error=initial['outcome']['absolute_error'])
    candidates=[initial]+[r['receipt'] for r in data['merged_records'] if r.get('stage')=='actual_evaluation']
    best=min(candidates,key=lambda receipt:ProgramAgent.quality(view,receipt))
    return {'incumbent':copy.deepcopy(best),'trials':data['native_context'].get('trials',[]),
        'records':data['merged_records'],'calls':data['prefix_cost']['model_calls'],
        'logical_tokens':data['prefix_cost']['tokens'],'replays':data['prefix_cost']['replays'],
        'queries':data['prefix_cost']['queries']}


def learn(name,turn):
    out,root,data=verify(name,'learn'+str(turn));identities=tuple(data['host_row'][k] for k in ('task_id','case_id'))
    declarations={};statuses=[]
    for arm in ('fixed','recursive'):
        if turn==0:
            policy=RepairPromptPolicy();active={'reader':[],'repairer':[]};updaters=[]
            state=state_from_prefix(data)
            source=study('strong_accumulation_52');history=[]
            for label in ('common_A','fixed_one','fixed_two','recursive_meta','recursive_child'):
                p=source/'learning'/label/'PROPOSAL.json'
                if p.exists():history.append({'stage':'actual_historical_method_attempt','raw':public(read(p)['raw'],identities),
                    'status':'Untrusted prior proposal from an older learner; not an active rule or a repair answer'})
        else:
            previous=read(out/'round0/POLICIES.json')[arm]
            policy=RepairPromptPolicy(previous['archive']);active=previous['active'];updaters=previous['updaters']
            state=read(out/'round0'/arm/'STATE.json')
            history=previous['history']+[{'actual_round0_quality':read(out/'round0'/arm/'REPORT.json')['quality']}]
        if state['incumbent']['outcome'].get('success'):
            declarations[arm]={'archive':policy.export(),'active':active,'updaters':updaters,'history':history}
            statuses.append({'arm':arm,'turn':turn,'skipped':'already verified successful','successor_used':False})
            continue
        packet,store=feedback(state['records'],data['native_context']['task_input']['public_requirements'],
            state['incumbent'],active,identities=identities)
        model=ArmGate(root,out,arm);folder=out/('round'+str(turn))/arm/'learning'
        phase='meta' if arm=='recursive' else 'task'
        first,a=base.stage(policy,phase,packet,store,history,updaters,folder/'first',model)
        next_updaters=extend_selection(policy,first,{'updater':updaters},['updater'])['updater'] if phase=='meta' else updaters
        child,b=base.stage(first,'task',packet,store,[*history,a],next_updaters,folder/'second',model)
        next_active=extend_selection(policy,child,active,['reader','repairer'])
        for role,ids in next_active.items():child.render(role,ids)
        child.render('updater',next_updaters)
        old_method=policy.render('updater',updaters)['render_hash'];new_method=child.render('updater',next_updaters)['render_hash']
        actual=b['updater_prompt_hash']
        statuses.append({'arm':arm,'turn':turn,'old_method':old_method,'trial_method':new_method,
            'actual_child_method':actual,'successor_used':arm=='recursive' and actual!=old_method,
            'task_selection_changed':next_active!=active,'trial_only':True,'verified_gain':False})
        declarations[arm]={'archive':child.export(),'active':next_active,'updaters':next_updaters,'history':[a,b]}
        save(folder/'EXPERIENCE_INDEX.json',packet);save(folder/'WITNESSES.json',store.export())
    seed=RepairPromptPolicy();declarations['strong']={'archive':seed.export(),'active':{'reader':[],'repairer':[]},'updaters':[],'history':[]}
    folder=out/('round'+str(turn));save(folder/'POLICIES.json',declarations);save(folder/'LINEAGE.json',statuses)
    save(folder/'CANDIDATES_FROZEN.json',{'policies_sha256':sha(folder/'POLICIES.json'),'lineage_sha256':sha(folder/'LINEAGE.json')})
    print('REPAIR_LEARNING_DONE',turn,json.dumps(statuses),flush=True)


def trial(name,turn):
    out,root,data=verify(name,'trial'+str(turn));folder=out/('round'+str(turn))
    seal=read(folder/'CANDIDATES_FROZEN.json');assert sha(folder/'POLICIES.json')==seal['policies_sha256']
    policies=read(folder/'POLICIES.json')
    from run_repair import environment
    from v28_rsi.program_agent import ProgramAgent
    from v28_rsi.strong_ledger_agent import StrongLedgerEpisode
    from v28_rsi.strong_ledger_policy import StrongLedgerPolicy
    qualities={}
    for arm in ARMS:
        state=state_from_prefix(data) if turn==0 else read(out/'round0'/arm/'STATE.json')
        declarations=policies[arm];policy=RepairPromptPolicy(declarations['archive']);model=ArmGate(root,out,arm)
        task_calls=16 if arm=='strong' and turn==1 else 8
        remaining=800000-model.cost['tokens']-model.cost['reserved']
        token_slice=min(350000,remaining) if turn==0 else remaining
        provider=TaskPromptProvider(model,folder/arm/'task',policy,declarations['active'],
            token_cap=state['logical_tokens']+token_slice)
        env=environment(data['host_row']['task_id'])
        engine=ProgramAgent(provider,phase='repair',arm='fixed_u',env=env,
            initial={'changes':data['native_context']['incumbent']['proposal']['changes'],
                     'outcome':data['native_context']['incumbent']['outcome']},
            max_calls=state['calls']+task_calls,max_replays=state['replays']+32,
            max_queries=state['queries']+16,max_rounds=20,frontier_repair=True,
            host_paired_revisions=True,contrastive_repair=False,assay_after_success=False)
        assert engine.initial_public_diagnostics==data['native_context']['task_input']['initial_diagnostics']
        engine.incumbent=copy.deepcopy(state['incumbent']);engine.trials=copy.deepcopy(state['trials'])
        engine.records=copy.deepcopy(state['records']);engine.calls=state['calls'];engine.logical_tokens=state['logical_tokens']
        engine.replays=state['replays'];engine.diagnostic_queries=state['queries'];engine.preserve_tested_results(0)
        native_facts=digest({'incumbent':engine.incumbent,'trials':engine.trials,'records':engine.records,
            'calls':engine.calls,'tokens':engine.logical_tokens,'replays':engine.replays,'queries':engine.diagnostic_queries})
        provider.engine=engine
        episode=StrongLedgerEpisode(engine,StrongLedgerPolicy.seed(),task_key=data['host_row']['case_id'],
            split='train',namespace='repair_prompt_trial',within=False,recursive=False)
        engine.checkpoint_callback=lambda *_,e=episode,p=folder/arm:save(p/'PROGRESS.json',e.report())
        try:report=episode.run(maximum=20)
        except Exception as exc:
            report=episode.report();report['execution_error']={'type':type(exc).__name__,'message':str(exc)[:600]}
        report['shared_start_facts_hash']=native_facts;report['trial_policy_hash']=policy.policy_hash
        report['scope']=read(out/'PROTOCOL.json')['scope']
        save(folder/arm/'REPORT.json',report)
        save(folder/arm/'STATE.json',{'incumbent':engine.incumbent,'trials':engine.trials,'records':engine.records,
            'calls':engine.calls,'logical_tokens':engine.logical_tokens,'replays':engine.replays,'queries':engine.diagnostic_queries})
        qualities[arm]=report['quality'];print('REPAIR_TRIAL_ARM',turn,arm,json.dumps(report['quality']),flush=True)
    save(folder/'RESULTS.json',{'task_cases':1,'quality':qualities,'research_branches':True})
    if turn==0:
        reports=[read(folder/a/'REPORT.json') for a in ARMS]
        assert len({r['shared_start_facts_hash'] for r in reports})==1
    if turn==1:
        final={'task_cases':1,'quality':qualities,'round0':read(out/'round0/RESULTS.json'),
            'lineage':[read(out/('round'+str(i))/'LINEAGE.json') for i in range(2)],
            'new_logical_cost':read(out/'ARM_SPEND.json'),'scope':read(out/'PROTOCOL.json')['scope'],
            'persistent_promotion_claim':False}
        save(out/'RESULTS.json',final)
        save(out/'PREDICTIONS_FROZEN.json',{p.relative_to(out).as_posix():sha(p)
            for p in out.rglob('*.json') if p.name in ('REPORT.json','STATE.json','POLICIES.json','LINEAGE.json','RESULTS.json')})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True)
    parser.add_argument('--stage',choices=['prepare','learn0','trial0','learn1','trial1'],required=True)
    args=parser.parse_args()
    if args.stage=='prepare':prepare(args.run)
    elif args.stage.startswith('learn'):learn(args.run,int(args.stage[-1]))
    else:trial(args.run,int(args.stage[-1]))
