"""Host-controlled matched evaluation; score only after all arms freeze."""
import argparse
import json
import os
from pathlib import Path

import run_who184_relation_rsi as trial
from argus_token_budget import TokenBudget
from run_attribution import HTTPConfig,HTTPDiagnosisProvider
from v28_rsi.additive_io import durable_save as save
from v28_rsi.core import digest

ROOT=trial.study(os.environ.get('COREX_PAIR_RUN','argus_reader_handoff_122'))
ALLOWED=('draft_rsi/reader_relation.py','draft_rsi/source_actions.py','draft_rsi/relation_experiment.py','draft_rsi/relation_revision.py')


def request_exposes_policy(request,state):
    active_hash=state.get('active_hash')
    def visit(value):
        if isinstance(value,dict):
            if value.get('active_skill_hash')==active_hash and value.get('active_policy')==state.get('active_policy'):return True
            return any(visit(v) for v in value.values())
        if isinstance(value,list):return any(visit(v) for v in value)
        if isinstance(value,str):
            try:return visit(json.loads(value))
            except (ValueError,TypeError):return False
        return False
    return bool(active_hash) and visit(request)


def prepare():
    source=trial.study(trial.RUN)
    cohort={r['case']:r for r in trial.read(source/'COHORT.json')}
    split=trial.read(source/'SPLIT.json')
    keys=split['discovery']+split['admission']+split['confirmation']
    size=int(os.environ.get('COREX_PAIR_SIZE','32'))
    probe_ablation=os.environ.get('COREX_PROBE_ABLATION')=='1'
    arms=['fixed','masked','candidate','evolving'] if probe_ablation else ['fixed','candidate','evolving']
    assert size in (32,184) and len(keys)==len(set(keys))==32
    if size==184:
        keys+=split['evaluation']
        assert set(keys)==set(cohort)
    assert len(keys)==len(set(keys))==size
    cases=[cohort[k] for k in keys]
    ROOT.mkdir(exist_ok=True)
    fixed={str(q.relative_to(Path(__file__).parent)):trial.sha(q) for q in sorted(Path(__file__).parent.glob('*.py'))}
    fixed.update({str(q.relative_to(Path(__file__).parent)):trial.sha(q) for folder in ('draft_rsi','v28_rsi') for q in sorted((Path(__file__).parent/folder).rglob('*.py'))})
    save(ROOT/'CANARY_CODE_FROZEN.json',fixed)
    snap=ROOT/'canary_source_snapshot';snap.mkdir()
    for relative in fixed:
        dest=snap/relative;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((Path(__file__).parent/relative).read_bytes())
    baseline=Path(__file__).parent/'studies/argus_reader_handoff_120/canary_source_snapshot'
    old=ROOT/'fixed_source_snapshot'
    old.mkdir()
    for name in ('reader_relation.py','source_actions.py','relation_revision.py','relation_experiment.py'):
        dest=old/'draft_rsi'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((baseline/'draft_rsi'/name).read_bytes())
    save(ROOT/'FIXED_RUNTIME_CODE.json',{str(q.relative_to(old)):trial.sha(q) for q in old.rglob('*.py')})
    modules=set(ALLOWED)
    if probe_ablation: modules.add('draft_rsi/probe_skill.py')
    save(ROOT/'CANDIDATE_RUNTIME_CODE.json',{str(Path(name)):trial.sha(snap/name) for name in sorted(modules)})
    learner_cap=size//8
    per_arm_cap=3*size+learner_cap
    protocol={'n':size,'cases':cases,'skill':trial.read(source/'MIGRATION.json')['seed'],
              'input_hashes':{r['case']:r['source_sha256'] for r in cases},
              'fixed_code':fixed,'max_calls_per_case':3,'max_reads_per_case':3,
              'total_physical_call_cap':len(arms)*per_arm_cap,'total_token_cap':len(arms)*1500000*size//32,'per_arm_logical_call_cap':per_arm_cap,'learner_call_cap':learner_cap,
              'per_arm_logical_token_cap':1500000*size//32,
              'update_after':list(range(8,size,8)),
              'final_review':'All arms use judge=always and validate the original attribution output schema. The frozen reference uses a separate v28 comparison. Independent-evidence candidates combine post-read revision and final comparison in the third call when reads are available.',
              'arms':arms,'probe_ablation':probe_ablation,'sample_scope':('Historical development 32 followed by the remaining 152 Who&When cases, with no label feedback during inference' if size==184 else 'Historical development 32 in frozen discovery/admission/confirmation order'),
              'learning_cost':'Charge learning to each arm allowance. Candidate logs without activation; evolving can use successors. Both start identically.',
              'scoring':'Freeze all three prediction files before host opens attribution gold. All cases remain in the denominator; report errors and fallbacks.'}
    with (ROOT/'PAIRED_PROTOCOL.json').open('x',encoding='utf-8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
    print(f"Frozen {size} cases; {per_arm_cap} calls per arm including learning, {protocol['total_token_cap']} tokens total.")


def trial_initial_state(protocol, arm='candidate'):
    state={'skill':protocol['skill'],'experience':[],'active_rules':[],'drafts':[],
           'update_after':protocol.get('update_after',[8,16,24])}
    if protocol.get('probe_ablation'):
        state['probe_evidence']=arm!='masked'
    return state


def execute(arm):
    if TokenBudget(Path(__file__).parent,ROOT).policy().get('paid_requests_paused'):
        raise RuntimeError('Paid evaluation paused by user; no model requests sent')
    p=trial.read(ROOT/'PAIRED_PROTOCOL.json')
    expected=p['fixed_code']
    # Bind the entire four-module capability runtime to immutable arm snapshots.
    # Live Engineer edits cannot silently change an in-flight evaluation.
    import importlib.util,sys
    frozen=ROOT/('fixed_source_snapshot' if arm=='fixed' else 'canary_source_snapshot')
    module_hashes=trial.read(ROOT/('FIXED_RUNTIME_CODE.json' if arm=='fixed' else 'CANDIDATE_RUNTIME_CODE.json'))
    assert all(trial.sha(frozen/k)==v for k,v in module_hashes.items())
    expected=dict(expected);expected.update(module_hashes)
    capability_names={'reader_relation.py','source_actions.py','relation_revision.py','relation_experiment.py'}
    assert all(trial.sha(Path(__file__).parent/k)==v for k,v in expected.items() if Path(k).name not in capability_names)
    names=['reader_relation','source_actions','relation_revision','relation_experiment']
    if p.get('probe_ablation') and arm!='fixed': names.insert(3,'probe_skill')
    for name in names:
        qualified='draft_rsi.'+name
        spec=importlib.util.spec_from_file_location(qualified,frozen/'draft_rsi'/(name+'.py'))
        module=importlib.util.module_from_spec(spec);sys.modules[qualified]=module;spec.loader.exec_module(module)
        import draft_rsi
        setattr(draft_rsi,name,module)
    trial.run_case=sys.modules['draft_rsi.relation_experiment'].run_case
    runtime=sys.modules['draft_rsi.relation_experiment']
    if arm!='fixed':
        assert callable(getattr(runtime,'configure_trial',None)) and callable(getattr(runtime,'trial_state',None)), 'Candidate requires configure_trial(mode,initial_state) and trial_state()'
        import copy
        runtime.configure_trial('evolving' if arm=='evolving' else 'fixed',copy.deepcopy(trial_initial_state(p,arm)))
        initial=runtime.trial_state()
        assert isinstance(initial,dict) and isinstance(initial.get('active_policy'),dict) and initial.get('active_hash')==digest(initial.get('active_policy')), 'Invalid initial active policy provenance'
    else:initial={}
    save(ROOT/(arm.upper()+'_RUNTIME_BOUND.json'),{'runtime_root':str(frozen.resolve()),'modules':module_hashes,'no_live_code_swap':True,'initial_state':initial})
    assert all(trial.sha(r['source_path'])==p['input_hashes'][r['case']] for r in p['cases'])
    out=ROOT/'experiments';out.mkdir(exist_ok=True)
    with (ROOT/(arm.upper()+'_STARTED.json')).open('x',encoding='utf-8') as f:
        json.dump({'pid':os.getpid(),'no_auto_retry':True,'code':expected},f)
    trial.load_config();trial.install()
    transport=trial.previous.shared.transport.transport
    transport.MAX_CALLS=p['total_physical_call_cap'];transport.MAX_TOKENS=p['total_token_cap']
    inner=trial.install_io_safety()(out)
    policy=TokenBudget(Path(__file__).parent,ROOT)
    logical={};learner_calls=0;logical_tokens=0;request_trace=[]
    save(ROOT/(arm.upper()+'_REQUEST_TRACE.json'),request_trace)
    class MatchedGate:
        def __getattr__(self,name):return getattr(inner,name)
        def generate(self,folder,request,output=4096):
            nonlocal learner_calls,logical_tokens
            relative=Path(folder).resolve().relative_to((out/arm).resolve())
            case=relative.parts[0]
            if case=='learning':
                learner_calls+=1
                if learner_calls>p['learner_call_cap']:raise RuntimeError('Frozen learner call cap exceeded; no dispatch')
            else:
                logical[case]=logical.get(case,0)+1
                if logical[case]>p['max_calls_per_case']:raise RuntimeError('Matched per-case model call cap exceeded; no dispatch')
            if sum(logical.values())+learner_calls>p['per_arm_logical_call_cap']:raise RuntimeError('Per-arm total cap including learning exceeded; no dispatch')
            state=runtime.trial_state() if arm!='fixed' else {}
            active_hash=state.get('active_hash')
            if state:
                assert active_hash==digest(state.get('active_policy')), 'Active policy hash does not match actual state'
                if arm in ('candidate','masked'):assert active_hash==initial['active_hash'], 'Fixed skill arm activated a policy update'
                if case!='learning' and Path(folder).name in ('before','after'):
                    assert request_exposes_policy(request,state), 'Actual role request must expose its executed active_policy and active_skill_hash'
            request_trace.append({'case':case,'stage':Path(folder).name,'active_hash':active_hash,'request_hash':digest(request),'learner':case=='learning'})
            save(ROOT/(arm.upper()+'_REQUEST_TRACE.json'),request_trace)
            dry=HTTPDiagnosisProvider(HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=output))
            _,reservation=dry.prepare(request)
            if logical_tokens+reservation>p.get('per_arm_logical_token_cap',p['total_token_cap']//len(p['arms'])):
                raise RuntimeError('Matched per-arm token allowance cannot fit request; no dispatch')
            # Evaluation prompts never receive budget text: same protected
            # prompts/ceilings, with host-only hard admission before dispatch.
            state=policy.status()
            if state.get('mode')=='timebox':
                import datetime
                if datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(state['deadline_utc']):
                    inner.stop=True
                    raise RuntimeError('4-hour deadline reached; evaluation request not sent')
            if state['remaining_tokens'] is not None and reservation>state['remaining_tokens']:
                inner.stop=True
                raise RuntimeError('Cumulative hard token envelope cannot fit evaluation request')
            try:
                return inner.generate(folder,request,output)
            finally:
                if (folder/'CACHE.json').exists() or (folder/'api.json').exists():
                    spent=inner.accounting(folder)
                    logical_tokens+=spent['logical_tokens']+spent.get('unknown_reserved_tokens',0)
    gate=MatchedGate();results=[]
    for index,row in enumerate(p['cases']):
        try:
            if inner.stop:raise RuntimeError('Frozen batch transport stopped; no request sent')
            result=trial.run_case(out/arm/digest(row['case'])[:16],gate,row,p['skill'],judge='always')
        except Exception as exc:
            result={'case':row['case'],'skill_hash':digest(p['skill']),'dispute':None,'before':None,'reads':[],'verdict':'runtime_error','after':None,'errors':['Runtime failure: '+str(exc)[:400]],'decision':row['incumbent'],'native_candidates':[dict(row['incumbent'],origin='incumbent_fallback')],'appended':0,'used_read_in_explanation':0}
        result['logical_model_calls']=logical.get(digest(row['case'])[:16],0)
        try:result['policy_state_after']=runtime.trial_state() if arm!='fixed' else {}
        except Exception as exc:
            result['policy_state_after']={'error':str(exc)[:300]};result['errors'].append('Policy state unavailable: '+str(exc)[:300])
        save(ROOT/(arm.upper()+'_STATE_PROGRESS.json'),[r.get('policy_state_after',{}) for r in results]+[result['policy_state_after']])
        result['formal_module_files']={k:str(((frozen/k) if k in module_hashes else (Path(__file__).parent/k)).resolve()) for k in expected}
        results.append(result)
        print('PAIRED_PROGRESS',arm,index+1,len(p['cases']),len(result['errors']),flush=True)
    save(ROOT/(arm.upper()+'_PREDICTIONS.json'),results)
    save(ROOT/(arm.upper()+'_FROZEN.json'),{'sha256':trial.sha(ROOT/(arm.upper()+'_PREDICTIONS.json')),'code':expected})
    save(ROOT/(arm.upper()+'_USAGE.json'),{'physical_calls_cumulative':inner.calls,'known_tokens_cumulative':inner.tokens,
        'reserved_cumulative':inner.reserved,'stop':inner.stop,'logical_calls':sum(logical.values())+learner_calls,'logical_tokens_with_reservations':logical_tokens,'learning_calls':learner_calls,'initial_active_hash':initial.get('active_hash'),'final_policy_state':runtime.trial_state() if arm!='fixed' else {}})


def preflight():
    import copy,importlib.util,sys,socket
    p=trial.read(ROOT/'PAIRED_PROTOCOL.json');frozen=ROOT/'canary_source_snapshot'
    expected=trial.read(ROOT/'CANDIDATE_RUNTIME_CODE.json')
    assert all(trial.sha(frozen/k)==v for k,v in expected.items())
    names=['reader_relation','source_actions','relation_revision','relation_experiment']
    if p.get('probe_ablation'): names.insert(3,'probe_skill')
    for name in names:
        q='draft_rsi.'+name;spec=importlib.util.spec_from_file_location(q,frozen/'draft_rsi'/(name+'.py'))
        m=importlib.util.module_from_spec(spec);sys.modules[q]=m;spec.loader.exec_module(m)
        import draft_rsi
        setattr(draft_rsi,name,m)
    runtime=sys.modules['draft_rsi.relation_experiment']
    assert callable(getattr(runtime,'configure_trial',None)) and callable(getattr(runtime,'trial_state',None))
    import inspect
    inspect.signature(runtime.run_case).bind(None,None,None,None,judge='always')
    original=socket.socket.connect
    def offline(*a,**k):raise RuntimeError('Preflight has no network/model permission')
    socket.socket.connect=offline
    states=[]
    try:
        for arm in p['arms']:
            if arm=='fixed': continue
            runtime.configure_trial('evolving' if arm=='evolving' else 'fixed',copy.deepcopy(trial_initial_state(p,arm)))
            state=runtime.trial_state();assert isinstance(state,dict) and isinstance(state.get('active_policy'),dict)
            assert state.get('active_hash')==digest(state.get('active_policy'))
            if p['n']==184:
                assert state.get('update_after')==p['update_after'], 'Full-cohort runtime must expose the frozen learning schedule'
            if p.get('probe_ablation'):
                assert state['probe_evidence']==(arm!='masked') and set(state['active_policy']['probes'])=={'origin','precondition','independent'}
            json.dumps(state,ensure_ascii=False)
            states.append(state)
        assert all(s['active_policy']==states[0]['active_policy'] for s in states), 'Initial policies differ between capability controls'
    finally:socket.socket.connect=original
    save(ROOT/'PREFLIGHT_PASSED.json',{'network_calls':0,'same_initial_policy':True,'active_hash':states[0]['active_hash'],'code':expected})
    print('OFFLINE_PREFLIGHT_PASS fixed/evolving same initial policy; no network')


def score():
    p=trial.read(ROOT/'PAIRED_PROTOCOL.json');pred={}
    a=trial.read(ROOT/'CANDIDATE_RUNTIME_BOUND.json')['initial_state'];b=trial.read(ROOT/'EVOLVING_RUNTIME_BOUND.json')['initial_state']
    assert a['active_policy']==b['active_policy'] and a['active_hash']==b['active_hash'], 'Initial candidate/evolving state mismatch'
    for arm in p['arms']:
        path=ROOT/(arm.upper()+'_PREDICTIONS.json')
        assert trial.sha(path)==trial.read(ROOT/(arm.upper()+'_FROZEN.json'))['sha256']
        pred[arm]=trial.read(path)
    report={'n':p['n'],'scope':p['sample_scope'],'arms':{},'paired_joint':{},'per_case':[]}
    split_scores={'development32':{},'remaining152':{}} if p['n']==184 else None
    for arm,values in pred.items():
        totals=dict(agent=0,step=0,joint=0,error_cases=0,strict_joint_without_errors=0,candidate_pool_joint=0)
        by_split={name:dict.fromkeys(totals,0) for name in split_scores or {}}
        for row,result in zip(p['cases'],values,strict=True):
            gold=trial.read(row['source_path'])
            def hit(d):
                a=bool(d and d.get('agent')==gold['mistake_agent'])
                s=bool(d and str(d.get('step'))==str(gold['mistake_step']))
                return a,s,a and s
            a,s,j=hit(result['decision'])
            counts=dict(agent=a,step=s,joint=j,error_cases=bool(result['errors']),
                        strict_joint_without_errors=j and not result['errors'],
                        candidate_pool_joint=any(hit(c)[2] for c in result['native_candidates']))
            for metric,value in counts.items():
                totals[metric]+=value
                if split_scores is not None:
                    name='remaining152' if row['scope']=='evaluation' else 'development32'
                    by_split[name][metric]+=value
        report['arms'][arm]=totals
        for name,counts in by_split.items():
            split_scores[name][arm]=counts
    if split_scores is not None:
        report['split_scores']=split_scores
    wins=[];losses=[]
    for row,a,b in zip(p['cases'],pred['fixed'],pred['candidate'],strict=True):
        g=trial.read(row['source_path'])
        hit=lambda r:r['decision'].get('agent')==g['mistake_agent'] and str(r['decision'].get('step'))==str(g['mistake_step'])
        x,y=hit(a),hit(b)
        if y and not x:wins.append(row['case'])
        if x and not y:losses.append(row['case'])
        report['per_case'].append({'case':row['case'],'fixed_joint':x,'candidate_joint':y,
                                  'fixed_errors':a['errors'],'candidate_errors':b['errors']})
    report['paired_joint']={'wins':wins,'losses':losses,'net':len(wins)-len(losses)}
    report['architecture_vs_reference']=dict(report['paired_joint'])
    wins=[];losses=[]
    for row,a,b in zip(p['cases'],pred['candidate'],pred['evolving'],strict=True):
        g=trial.read(row['source_path']);hit=lambda r:r['decision'].get('agent')==g['mistake_agent'] and str(r['decision'].get('step'))==str(g['mistake_step'])
        if hit(b) and not hit(a):wins.append(row['case'])
        if hit(a) and not hit(b):losses.append(row['case'])
    report['evolution_vs_fixed_architecture']={'wins':wins,'losses':losses,'net':len(wins)-len(losses)}
    if p.get('probe_ablation'):
        win=loss=0
        for row, masked, visible in zip(p['cases'],pred['masked'],pred['candidate'],strict=True):
            g=trial.read(row['source_path'])
            hit=lambda r:r['decision'].get('agent')==g['mistake_agent'] and str(r['decision'].get('step'))==str(g['mistake_step'])
            win+=hit(visible) and not hit(masked)
            loss+=hit(masked) and not hit(visible)
        report['evidence_vs_masked']={'wins':win,'losses':loss,'net':win-loss}
        def before_adjudication(arm):
            trace=trial.read(ROOT/(arm.upper()+'_REQUEST_TRACE.json'))
            return [(x['case'],x['stage'],x['request_hash']) for x in trace if x['stage'] not in ('after','v28')]
        report['evidence_control']={'before_judge_learner_identical':before_adjudication('masked')==before_adjudication('candidate'),
            'masked_cases_with_report':sum('probe_judgment' in r for r in pred['masked']),
            'masked_cases_exposing_report':sum(r.get('evidence_exposed') is True for r in pred['masked'])}
    report['policy_use_audit']={}
    ftrace=trial.read(ROOT/'CANDIDATE_REQUEST_TRACE.json');etrace=trial.read(ROOT/'EVOLVING_REQUEST_TRACE.json')
    prefix={digest(row['case'])[:16] for row in p['cases'][:8]}
    select=lambda t:[(x['case'],x['stage'],x['request_hash']) for x in t if x['case'] in prefix]
    report['preupdate_prefix_requests_identical']=select(ftrace)==select(etrace)
    for arm in (a for a in p['arms'] if a!='fixed'):
        u=trial.read(ROOT/(arm.upper()+'_USAGE.json'));trace=trial.read(ROOT/(arm.upper()+'_REQUEST_TRACE.json'));seed=u['initial_active_hash']
        exposures=[x for x in trace if not x['learner'] and x.get('active_hash') and x['active_hash']!=seed]
        report['policy_use_audit'][arm]={'learning_calls':u['learning_calls'],'distinct_nonseed_policy_hashes_exposed':len({x['active_hash'] for x in exposures}),'later_case_exposures':len({x['case'] for x in exposures}),'final_state':u['final_policy_state']}
        if p.get('probe_ablation'):
            pairs=[r['probe_pair'] for r in pred[arm] if r.get('probe_pair')]
            seed_probes=trial.read(ROOT/(arm.upper()+'_RUNTIME_BOUND.json'))['initial_state']['active_policy']['probes']
            executions=[r['probe_execution'] for r in pred[arm] if r.get('probe_execution')]
            report['policy_use_audit'][arm].update(shadow_pairs=len(pairs),
                shadow_wins=sum(x['child_separates'] and not x['parent_separates'] for x in pairs),
                shadow_losses=sum(x['parent_separates'] and not x['child_separates'] for x in pairs),
                actual_nonseed_probe_cases=sum(x['action']!=seed_probes[x['kind']] for x in executions))
    report['ledger']=trial.read(ROOT/'experiments/GLOBAL_LEDGER.json')
    report['preparation']='See run120 research ledger; separate from matched inference budget'
    report['interpretation']=f"{len(p['arms'])} matched arms over {p['n']} cases. Each arm allowance is {p['per_arm_logical_call_cap']} calls including learning. Interpret evolution separately from architecture."
    if p.get('fixed_reused_from'):
        report['fixed_reused_from']=p['fixed_reused_from']
        report['interpretation']='Development follow-up after observing an output-contract omission. Same frozen8cases and fixed predictions reused; equal per-case inference ceilings. No claim of an independent test or fresh repeated control.'
    save(ROOT/'PAIRED_RESULTS.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='per_case'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','preflight','fixed','masked','candidate','evolving','score'))
    stage=parser.parse_args().stage
    if stage=='prepare':prepare()
    elif stage=='preflight':preflight()
    elif stage=='score':score()
    else:execute(stage)
