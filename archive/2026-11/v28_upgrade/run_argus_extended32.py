"""One host-controlled real matched pilot; score only after both arms freeze."""
import argparse
import json
import os
from pathlib import Path

import run_who184_relation_rsi as trial
from argus_token_budget import TokenBudget
from run_attribution import HTTPConfig,HTTPDiagnosisProvider
from v28_rsi.additive_io import durable_save as save
from v28_rsi.core import digest

ROOT=trial.study(os.environ.get('COREX_PAIR_RUN','argus_reader_handoff_121'))
ALLOWED=('draft_rsi/reader_relation.py','draft_rsi/source_actions.py','draft_rsi/relation_experiment.py','draft_rsi/relation_revision.py')


def prepare():
    source=trial.study(trial.RUN)
    cohort={r['case']:r for r in trial.read(source/'COHORT.json')}
    split=trial.read(source/'SPLIT.json')
    keys=split['discovery']+split['admission']+split['confirmation']
    assert len(keys)==len(set(keys))==32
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
    save(ROOT/'CANDIDATE_RUNTIME_CODE.json',{str(q.relative_to(snap)):trial.sha(q) for q in (snap/'draft_rsi').glob('*.py') if q.name in ('reader_relation.py','source_actions.py','relation_revision.py','relation_experiment.py')})
    protocol={'n':32,'cases':cases,'skill':trial.read(source/'MIGRATION.json')['seed'],
              'input_hashes':{r['case']:r['source_sha256'] for r in cases},
              'fixed_code':fixed,'max_calls_per_case':3,'max_reads_per_case':3,
              'total_physical_call_cap':192,'total_token_cap':3000000,
              'final_review':'Both arms call real v28 comparison with judge=always, including when no revision is appended',
              'arms':['fixed','candidate'],'sample_scope':'All existing32historical development cases in frozen discovery/admission/confirmation order; no unseen-test or SOTA claim',
              'learning_cost':'Argus learning/preparation reported separately; both inference arms start with identical frozen skills and experience. Source capability change alone does not prove continual RSI.',
              'scoring':'Freeze both prediction files before host opens attribution gold. All8cases remain in each denominator; report errors/fallbacks.'}
    with (ROOT/'PAIRED_PROTOCOL.json').open('x',encoding='utf-8') as f:json.dump(protocol,f,ensure_ascii=False,indent=2)
    print('Frozen32development cases; both arms at most3calls/3reads; total192calls/3M tokens.')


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
    for name in ('reader_relation','source_actions','relation_revision','relation_experiment'):
        qualified='draft_rsi.'+name
        spec=importlib.util.spec_from_file_location(qualified,frozen/'draft_rsi'/(name+'.py'))
        module=importlib.util.module_from_spec(spec);sys.modules[qualified]=module;spec.loader.exec_module(module)
        import draft_rsi
        setattr(draft_rsi,name,module)
    trial.run_case=sys.modules['draft_rsi.relation_experiment'].run_case
    save(ROOT/(arm.upper()+'_RUNTIME_BOUND.json'),{'runtime_root':str(frozen.resolve()),'modules':module_hashes,'no_live_code_swap':True})
    assert all(trial.sha(r['source_path'])==p['input_hashes'][r['case']] for r in p['cases'])
    out=ROOT/'experiments';out.mkdir(exist_ok=True)
    with (ROOT/(arm.upper()+'_STARTED.json')).open('x',encoding='utf-8') as f:
        json.dump({'pid':os.getpid(),'no_auto_retry':True,'code':expected},f)
    trial.load_config();trial.install()
    transport=trial.previous.shared.transport.transport
    transport.MAX_CALLS=p['total_physical_call_cap'];transport.MAX_TOKENS=p['total_token_cap']
    inner=trial.install_io_safety()(out)
    policy=TokenBudget(Path(__file__).parent,ROOT)
    logical={}
    class MatchedGate:
        def __getattr__(self,name):return getattr(inner,name)
        def generate(self,folder,request,output=4096):
            case=Path(folder).parent.name
            logical[case]=logical.get(case,0)+1
            if logical[case]>p['max_calls_per_case']:
                raise RuntimeError('Matched per-case model call cap exceeded; no dispatch')
            dry=HTTPDiagnosisProvider(HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL','deepseek-flash'),max_output_tokens=output))
            _,reservation=dry.prepare(request)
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
            return inner.generate(folder,request,output)
    gate=MatchedGate();results=[]
    for index,row in enumerate(p['cases']):
        result=trial.run_case(out/arm/digest(row['case'])[:16],gate,row,p['skill'],judge='always')
        result['logical_model_calls']=logical.get(digest(row['case'])[:16],0)
        result['formal_module_files']={k:str(((frozen/k) if k in module_hashes else (Path(__file__).parent/k)).resolve()) for k in expected}
        results.append(result)
        print('PAIRED_PROGRESS',arm,index+1,len(p['cases']),len(result['errors']),flush=True)
    save(ROOT/(arm.upper()+'_PREDICTIONS.json'),results)
    save(ROOT/(arm.upper()+'_FROZEN.json'),{'sha256':trial.sha(ROOT/(arm.upper()+'_PREDICTIONS.json')),'code':expected})
    save(ROOT/(arm.upper()+'_USAGE.json'),{'physical_calls_cumulative':inner.calls,'known_tokens_cumulative':inner.tokens,
        'reserved_cumulative':inner.reserved,'stop':inner.stop,'logical_calls':sum(logical.values())})


def score():
    p=trial.read(ROOT/'PAIRED_PROTOCOL.json');pred={}
    for arm in p['arms']:
        path=ROOT/(arm.upper()+'_PREDICTIONS.json')
        assert trial.sha(path)==trial.read(ROOT/(arm.upper()+'_FROZEN.json'))['sha256']
        pred[arm]=trial.read(path)
    report={'n':32,'scope':p['sample_scope'],'arms':{},'paired_joint':{},'per_case':[]}
    for arm,values in pred.items():
        totals=dict(agent=0,step=0,joint=0,error_cases=0,strict_joint_without_errors=0,candidate_pool_joint=0)
        for row,result in zip(p['cases'],values,strict=True):
            gold=trial.read(row['source_path'])
            def hit(d):
                a=bool(d and d.get('agent')==gold['mistake_agent'])
                s=bool(d and str(d.get('step'))==str(gold['mistake_step']))
                return a,s,a and s
            a,s,j=hit(result['decision'])
            totals['agent']+=a;totals['step']+=s;totals['joint']+=j
            totals['error_cases']+=bool(result['errors']);totals['strict_joint_without_errors']+=j and not result['errors']
            totals['candidate_pool_joint']+=any(hit(c)[2] for c in result['native_candidates'])
        report['arms'][arm]=totals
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
    report['ledger']=trial.read(ROOT/'experiments/GLOBAL_LEDGER.json')
    report['preparation']='See run120 research ledger; separate from matched inference budget'
    report['interpretation']='Argus-authored reviewed four-module source candidate versus accepted fixed source snapshot, same seed and per-case inference ceilings, all32development cases. Report skill successor activation separately; source-only gains are not proof of continual RSI or SOTA.'
    if p.get('fixed_reused_from'):
        report['fixed_reused_from']=p['fixed_reused_from']
        report['interpretation']='Development follow-up after observing an output-contract omission. Same frozen8cases and fixed predictions reused; equal per-case inference ceilings. No claim of an independent test or fresh repeated control.'
    save(ROOT/'PAIRED_RESULTS.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='per_case'},ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','fixed','candidate','score'))
    stage=parser.parse_args().stage
    if stage=='prepare':prepare()
    elif stage=='score':score()
    else:execute(stage)
