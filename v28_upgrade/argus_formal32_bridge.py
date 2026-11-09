"""Frozen development and full-cohort evaluation through the Argus API."""
import ast
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading

BASE=Path(__file__).resolve().parent
NATIVE=BASE/'studies/argus_reader_handoff_120'
NAMES=('reader_relation.py','source_actions.py','relation_revision.py','relation_experiment.py')
LOCK=threading.Lock()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def root(study):
    if not re.fullmatch(r'formal(?:32|184)_[0-9a-f]{16}',study):raise ValueError('Invalid formal study')
    return BASE/'studies'/('argus_reader_handoff_'+study)

def feedback_path(study,suffix):
    return NATIVE/'workspace'/f"{study.split('_',1)[0].upper()}_{study}_{suffix}.json"

def check_no_running_batch():
    for folder in (BASE/'studies').glob('argus_reader_handoff_formal*_*'):
        if (folder/'BATCH_STARTED.json').exists() and not any((folder/name).exists() for name in ('PAIRED_RESULTS.json','BATCH_FAILED.json','INTERRUPTED.json')):
            raise ValueError('Another formal batch is already running; do not duplicate it')


def require_evaluation_window(policy):
    if (policy.get('paid_requests_paused') or policy.get('formal_paid_batches_paused')
            or datetime.datetime.now(datetime.timezone.utc)>=datetime.datetime.fromisoformat(policy['soft_deadline_utc'])):
        raise ValueError('New paid evaluations are paused; use offline evidence and tests')
def status(study):
    r=root(study)
    if not r.is_dir():raise ValueError('Unknown formal study')
    if (r/'INTERRUPTED.json').exists():
        return {'study':study,'status':'interrupted','failure':read(r/'INTERRUPTED.json'),'no_auto_retry':True}
    if (r/'PAIRED_RESULTS.json').exists():
        d=read(r/'PAIRED_RESULTS.json')
        for arm in d.get('arms') or ('fixed','candidate','evolving'):
            assert sha(r/(arm.upper()+'_PREDICTIONS.json'))==read(r/(arm.upper()+'_FROZEN.json'))['sha256']
        public={'study':study,'status':'complete',**{k:d[k] for k in ('n','scope','arms','split_scores','architecture_vs_reference','evolution_vs_fixed_architecture','evidence_vs_masked','evidence_control','policy_use_audit','ledger','interpretation') if k in d}}
        for key in ('architecture_vs_reference','evolution_vs_fixed_architecture'):
            if key in public:public[key]={k:(len(v) if isinstance(v,list) else v) for k,v in public[key].items()}
        return public
    for name in ('BATCH_FAILED.json','PREFLIGHT_FAILED.json'):
        if (r/name).exists():return {'study':study,'status':'failed','failure':read(r/name),'no_auto_retry':True}
    d={'study':study,'status':'running' if (r/'BATCH_STARTED.json').exists() else 'prepared'}
    p=r/'batch.stdout.log'
    if p.exists():d['progress']=p.read_text(encoding='utf-8',errors='replace').splitlines()[-3:]
    p=r/'experiments/GLOBAL_LEDGER.json'
    if p.exists():d['usage']=read(p)
    return d

def register(bundle):
    size=bundle.get('n',32)
    fields={'hypothesis','formal_source'}
    probe_ablation=bundle.get('probe_ablation',False)
    if probe_ablation is True: fields.add('probe_ablation')
    if size==184:
        fields|={'n','pilot_study'}
    if set(bundle)!=fields or type(size) is not int or size not in (32,184):
        raise ValueError('Submit hypothesis and formal_source. Full 184 also requires n=184 and pilot_study')
    if not isinstance(bundle['hypothesis'],str) or not 1<=len(bundle['hypothesis'])<=2000:raise ValueError('Need a bounded mechanism hypothesis')
    names=(*NAMES,'probe_skill.py') if probe_ablation else NAMES
    arms=['fixed','masked','candidate','evolving'] if probe_ablation else ['fixed','candidate','evolving']
    sources=bundle['formal_source']
    if not isinstance(sources,dict) or set(sources)!=set(names):
        raise ValueError('formal_source must hash the five exact probe modules' if probe_ablation else 'formal_source must hash the four exact live module basenames')
    actual={n:sha(BASE/'draft_rsi'/n) for n in names}
    if sources!=actual:raise ValueError('Formal source changed since submitted hashes; freeze again before dispatch')
    if size==184:
        pilot=bundle['pilot_study']
        if not isinstance(pilot,str) or not pilot.startswith('formal32_'):
            raise ValueError('A completed formal32 study is required before full184')
        pilot_result=status(pilot)
        if pilot_result['status']!='complete':
            raise ValueError('A completed formal32 study is required before full184')
        pilot_data=read(root(pilot)/'FORMAL_REGISTRATION.json')
        if pilot_data['code']!=actual or pilot_data.get('probe_ablation',False)!=probe_ablation:
            raise ValueError('Full184 must use the same protocol and live module hashes as the completed formal32 study')
        control=pilot_result.get('evidence_control',{})
        if probe_ablation and (not control.get('before_judge_learner_identical')
                or not control.get('masked_cases_with_report') or control.get('masked_cases_exposing_report')):
            raise ValueError('The pilot evidence control did not exercise and preserve the intended isolation')
        if any(a['error_cases']==32 for a in pilot_result['arms'].values()):
            raise ValueError('A pilot arm with 32 runtime errors cannot qualify full184')
    study=f'formal{size}_'+hashlib.sha256(json.dumps({'sources':actual,'protocol':f'{size}-{len(arms)}-arms-v3','host_runner_sha256':sha(BASE/'run_argus_prediction_rsi32.py'),'host_bridge_sha256':sha(Path(__file__)),'authorization_sha256':sha(BASE/'ARGUS_TOKEN_POLICY.json')},sort_keys=True).encode()).hexdigest()[:16]
    r=root(study)
    with LOCK:
        if r.exists():return status(study)
        check_no_running_batch()
        policy=read(BASE/'ARGUS_TOKEN_POLICY.json')
        require_evaluation_window(policy)
        protected=read(NATIVE/'CHAMPION_PRESERVATION_MANIFEST.json')['preserve_sha256']
        assert all(sha(BASE/k)==v for k,v in protected.items()),'Historical champion evidence changed'
        events=[json.loads(s) for s in (NATIVE/'state/projects/3d14e6910839/events.jsonl').read_text(encoding='utf-8').splitlines()]
        reviews=[d for d in events if d.get('type')=='round.review.completed' and d.get('review_source')=='reviewer' and d.get('status')=='done']
        assert reviews,'Need independent Reviewer acceptance'
        review=reviews[-1]
        assert float(review['ts'])>=max((BASE/'draft_rsi'/n).stat().st_mtime for n in names),'Latest source has not passed independent review'
        assert (NATIVE/'workspace/ARCHITECTURE_DECISION.json').is_file(),'Architecture decision is required before formal source experiment'
        baseline=NATIVE/'canary_source_snapshot/draft_rsi/relation_experiment.py'
        def protected_functions(p):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(p.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name in ('diagnostics','compare')}
        assert protected_functions(baseline)==protected_functions(BASE/'draft_rsi/relation_experiment.py'),'Do not change protected scoring functions'
        env=dict(os.environ,COREX_PAIR_RUN=r.name,COREX_PAIR_SIZE=str(size),COREX_PROBE_ABLATION='1' if probe_ablation else '0',PYTHONUTF8='1')
        r.mkdir()
        arm_cap=3*size+size//8
        save(r/'FORMAL_REGISTRATION.json',{'hypothesis':bundle['hypothesis'],'code':actual,'review':review,'deadline_utc':policy['deadline_utc'],'n':size,'pilot_study':bundle.get('pilot_study'),'probe_ablation':probe_ablation,'arms':arms,'per_arm_total_calls_including_learning':arm_cap,'paired_total_calls':len(arms)*arm_cap,'paired_total_tokens':len(arms)*1500000*size//32})
        # prepare() accepts an existing target directory; all frozen outputs use x/mkdir.
        for stage in ('prepare','preflight'):
            result=subprocess.run([sys.executable,'-X','utf8','-B','run_argus_prediction_rsi32.py',stage],cwd=BASE,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
            save(r/('HOST_'+stage.upper()+'.json'),{'exit':result.returncode,'stdout':result.stdout[-4000:],'stderr':result.stderr[-4000:]})
            if result.returncode!=0:
                save(r/'PREFLIGHT_FAILED.json',{'stage':stage,'exit':result.returncode,'stderr':result.stderr[-3000:],'paid_requests':0});return status(study)
        if read(r/'CANDIDATE_RUNTIME_CODE.json')!={str(Path('draft_rsi')/n):v for n,v in actual.items()}:
            save(r/'PREFLIGHT_FAILED.json',{'stage':'freeze','error':'Source changed during freeze','paid_requests':0});return status(study)
        protocol=read(r/'PAIRED_PROTOCOL.json')
        return {'study':study,'status':'prepared','offline_preflight':'passed','n':size,'total_calls':protocol['total_physical_call_cap'],'total_tokens':protocol['total_token_cap']}

def launch(study):
    r=root(study)
    with LOCK:
        s=status(study)
        if s['status']!='prepared':return s
        policy=read(BASE/'ARGUS_TOKEN_POLICY.json')
        require_evaluation_window(policy)
        if read(r/'FORMAL_REGISTRATION.json')['deadline_utc']!=policy['deadline_utc']:
            raise ValueError('Register a new frozen study for the current authorization window')
        check_no_running_batch()
        assert (r/'PREFLIGHT_PASSED.json').exists()
        with (r/'BATCH_STARTED.json').open('x',encoding='utf-8') as f:json.dump({'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'no_auto_retry':True},f)
        env=dict(os.environ,COREX_PAIR_RUN=r.name,PYTHONUTF8='1')
        with (r/'batch.stdout.log').open('w',encoding='utf-8') as out,(r/'batch.stderr.log').open('w',encoding='utf-8') as err:
            p=subprocess.Popen([sys.executable,'-X','utf8','-B','-u',str(Path(__file__).resolve()),'--batch',study],cwd=BASE,env=env,stdout=out,stderr=err,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        save(r/'BATCH_PROCESS.json',{'pid':p.pid,'study':study});return status(study)

def batch(study):
    r=root(study);env=dict(os.environ,COREX_PAIR_RUN=r.name,PYTHONUTF8='1')
    try:
        protocol=read(r/'PAIRED_PROTOCOL.json')
        for stage in (*protocol['arms'],'score'):
            p=subprocess.run([sys.executable,'-X','utf8','-B','-u','run_argus_prediction_rsi32.py',stage],cwd=BASE,env=env)
            if p.returncode:raise RuntimeError('Frozen stage failed: '+stage+'; no retry')
            if stage!='score':
                ledger=read(r/'experiments/GLOBAL_LEDGER.json')
                if ledger.get('stopped') or ledger.get('new_unknowns') or ledger.get('reserved_or_inflight_tokens'):raise RuntimeError('Unresolved/stopped batch; preserve reservation and do not retry')
                errors=[str(error) for row in read(r/(stage.upper()+'_PREDICTIONS.json')) for error in row.get('errors',[])]
                if any('deadline reached' in error or 'Frozen batch transport stopped' in error for error in errors):
                    save(r/'INTERRUPTED.json',{'reason':'Execution interrupted; fallback predictions are not a completed efficacy comparison','stage':stage,'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'no_auto_retry':True})
                    raise RuntimeError('Interrupted stage; preserve predictions without scoring as completed comparison')
        public=status(study)
        # No per-case attribution labels/win identities are sent to the agent.
        for key in ('architecture_vs_reference','evolution_vs_fixed_architecture'):
            if key in public:public[key]={k:(len(v) if isinstance(v,list) else v) for k,v in public[key].items()}
        save(feedback_path(study,'FEEDBACK'),public)
    except BaseException as exc:
        save(r/'BATCH_FAILED.json',{'error':str(exc),'no_auto_retry':True,'at':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        save(feedback_path(study,'FAILED'),read(r/'BATCH_FAILED.json'))
        raise

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--batch':batch(sys.argv[2])
    else:raise SystemExit('Host batch entrypoint only')
