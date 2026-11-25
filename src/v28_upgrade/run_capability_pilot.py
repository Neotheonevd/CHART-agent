"""Real-model task-method pilot with frozen learning/validation/future splits.

This first pilot tests capability-method learning and transfer, not yet a claim
of recursive learner improvement or official benchmark superiority.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path

from run_attribution import HERE, load_config, provider, save
from run_frozen_recovery import GuardedProvider
from run_role_study import DeadlineProvider
from run_repair import environment
from v28_rsi.capability_agent import CapabilityBundle, CapabilityEpisode, TwoScaleEvolution, compare_reports, fork_episode
from v28_rsi.core import digest
from v28_rsi.paired_oracle import ResponseBank, BankProvider
from v28_rsi.procedural_memory import ProceduralMemory
from v28_rsi.program_agent import ProgramAgent, ResourceLimit


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def study(name):
    root = (HERE / 'studies').resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError('Study must stay inside the project')
    return path


def unknowns():
    return {r['request_hash'] for p in (HERE/'studies').rglob('api.json')
            for r in read(p).get('receipts',[]) if r.get('status') in {'UNKNOWN','IN_FLIGHT'}}


class StopUnknown:
    def __init__(self, inner, state):
        self.inner, self.state = inner, state

    def __getattr__(self, name):
        return getattr(self.inner,name)

    @property
    def blocked_unknown(self):
        return self.state['stop']

    def generate(self, request):
        if self.state['stop']:
            raise ResourceLimit('Batch stopped after an unresolved request; no retry')
        try:
            return self.inner.generate(request)
        finally:
            if self.inner.receipts and self.inner.receipts[-1]['status'] in {'UNKNOWN','IN_FLIGHT'}:
                self.state['stop'] = True


class Factory:
    def __init__(self,out,args):
        self.out,self.args = out,args
        self.state = {'stop':False}
        self.unknown = unknowns()

    def assert_source(self,source):
        pins = read(self.out/'SOURCE_PINS.json')
        if sha(source/'cohort.json') != pins['cohort'] or sha(source/'SNAPSHOTS_FROZEN.json') != pins['snapshots']:
            raise ValueError('Frozen cohort or snapshot manifest changed')

    def model(self,folder,limits,*,prefix_tokens=0,bank=None,label=None):
        actual = provider(folder,max(1,limits['model_calls']),max(1,prefix_tokens+limits['tokens']),
                          timeout_seconds=120,max_output_tokens=6000)
        guarded = StopUnknown(DeadlineProvider(GuardedProvider(actual,self.unknown),self.args.deadline),self.state)
        return BankProvider(guarded,bank,label) if bank is not None else guarded


def load_context(source,row):
    relative = 'repair/'+row['case_id']+'/INITIAL_CONTEXT.json'
    manifest = {k.replace('\\','/'):v for k,v in read(source/'SNAPSHOTS_FROZEN.json').items()}
    path = source/relative
    if sha(path) != manifest[relative]:
        raise ValueError('Frozen native snapshot changed')
    return read(path)


def episode(source,row,bundle,folder,limits,factory,*,split='train',bank=None,label=None,within=True):
    factory.assert_source(source)
    ctx = load_context(source,row)
    env = environment(row['task_id'])
    model = factory.model(folder,limits,bank=bank,label=label)
    engine = ProgramAgent(model,phase='repair',env=env,initial={
        'changes':ctx['incumbent']['proposal']['changes'],'outcome':ctx['incumbent']['outcome']},
        diagnosis=ctx['task_input'].get('v28_diagnosis'),max_calls=limits['model_calls'],
        max_replays=limits['replays'],max_queries=limits['queries'],max_rounds=8)
    if engine.initial_public_diagnostics != ctx['task_input']['initial_diagnostics']:
        raise ValueError('Actual public initial state differs from frozen snapshot')
    result = CapabilityEpisode(engine,bundle,task_key=row['case_id'],split=split,namespace='telecom_pilot',within=within)
    engine.checkpoint_callback = lambda *_: save(folder/'progress.json',result.report())
    return result


def run_rounds(session,folder,maximum=8):
    error = None
    for _ in range(maximum):
        if session.engine.incumbent['outcome'].get('success') or session.remaining()['model_calls'] < 4:
            break
        try:
            result = session.run_round()
            if result.get('error'):
                error = result['error']
                break
        except Exception as exc:
            error = {'type':type(exc).__name__,'message':str(exc)[:600]}
            break
    report = session.report()
    if error:
        report['execution_error'] = error
    save(folder/'result.json',report)
    return report


def safe_pair(old,new,parent,candidate,factory):
    left,right = old.report(),new.report()
    trial = compare_reports(left,right,parent,candidate)
    trial['availability'] = 'unknown_request' if factory.state['stop'] else 'complete'
    if factory.state['stop']:
        trial['accepted'] = False
    return trial


def prepare(args):
    source,out = study(args.source),study(args.run)
    cohort = read(source/'cohort.json')
    rows = cohort['rows']
    if len(rows) != 5 or len({r['case_id'] for r in rows}) != 5:
        raise ValueError('Pilot requires exactly five prospectively selected tasks')
    out.mkdir(exist_ok=False)
    split = {'train':rows[:1],'validation':rows[1:3],'future':rows[3:]}
    save(out/'SPLITS.json',split)
    save(out/'SOURCE_PINS.json',{'source':source.name,'cohort':sha(source/'cohort.json'),
        'snapshots':sha(source/'SNAPSHOTS_FROZEN.json')})
    code = list((HERE/'v28_rsi').rglob('*.py')) + [Path(__file__),HERE/'run_attribution.py',
        HERE/'run_repair.py',HERE/'run_role_study.py',HERE/'run_frozen_recovery.py',
        HERE.parent/'implementation/corex_rsi/tau2_adapter.py',
        HERE.parent/'upgrade_v2/runtime/http_provider.py',HERE.parent/'upgrade_v2/runtime/corex_runtime.py']
    hashes = {}
    for path in code:
        relative = str(path.relative_to(HERE.parent)).replace('\\','/')
        target = out/'code_snapshot'/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(path.read_bytes())
        hashes[relative] = sha(path)
    save(out/'SEED_BUNDLE.json',CapabilityBundle.seed().sources())
    protocol = {'args':dict(vars(args),deadline=args.deadline.isoformat()),'code':hashes,
        'training_budget':{'model_calls':32,'tokens':800000,'replays':32,'queries':24},
        'evaluation_budget':{'model_calls':8,'tokens':400000,'replays':12,'queries':8},
        'maximum_logical_calls':128,
        'split_contract':'First task is training; next2 are fresh validation; last2 are a development holdout, not official benchmark test. All source selections precede model calls. Future bodies are not decoded until candidate and memory snapshot are frozen.',
        'candidate_contract':'One real role-method proposal from actual training feedback; no forced edit or known successful repair. Candidate may be tested across tasks even if no local gain. Inspect learned source before any claim of general reusable improvement.',
        'control':'Training fixed roles and within-task learner each32calls; exact request-occurrence coupling. Local old/new probe costs debited within learner allowance. Validation/future parent and candidate each8calls. Training and validation overhead separate from conditional suffix metrics.',
        'cost_contract':'64training ceiling +32validation +32future =128logical calls. Maximum token ceiling4.8million (including two training arms). Physical API journals, logical charges and UNKNOWN reservations saved separately. Cache reuse is not algorithmic efficiency.',
        'scope':'Controlled repair capability-learning diagnostic. Fresh snapshots lack a shared v28 diagnosis. Original v28 core is untouched; this is not a demonstrated v28 benchmark gain, full interactive tau score, or recursive modifier benefit.',
        'recursive_utility_demonstrated':False,'inference_gold_access':False,'automatic_network_retry':False}
    save(out/'protocol.json',protocol)
    save(out/'INPUTS_FROZEN.json',{p.name:sha(p) for p in out.glob('*.json')})
    return source,out,split,protocol


def execute(args,source,out,split,protocol):
    for name,expected in read(out/'INPUTS_FROZEN.json').items():
        if sha(out/name) != expected:
            raise ValueError('Frozen batch input changed')
    for relative,expected in protocol['code'].items():
        if sha(HERE.parent/relative) != expected:
            raise ValueError('Code changed after batch freeze')
    if datetime.now(args.deadline.tzinfo) >= args.deadline:
        raise ValueError('Deadline passed before config loading')
    load_config()
    factory = Factory(out,args)
    seed = CapabilityBundle(**read(out/'SEED_BUNDLE.json'))
    store = ProceduralMemory(out/'memory','telecom_pilot')
    store.initialize(seed)
    stream = TwoScaleEvolution(seed,store)
    row = split['train'][0]
    common = ResponseBank()
    fixed = episode(source,row,seed,out/'training'/'fixed',protocol['training_budget'],factory,
                    bank=common,label='fixed',within=False)
    run_rounds(fixed,out/'training'/'fixed')
    train = episode(source,row,seed,out/'training'/'learner',protocol['training_budget'],factory,
                    bank=common,label='learner')
    run_rounds(train,out/'training'/'learner',maximum=1)
    candidate = None
    raw = {}
    try:
        candidate,raw = stream.propose_between_tasks(train,train.process_feedback())
    except Exception as exc:
        raw = {'error':{'type':type(exc).__name__,'message':str(exc)[:600]}}
    save(out/'CANDIDATE.json',{'candidate':candidate.sources() if candidate else None,
        'hash':candidate.hash if candidate else None,'raw':raw,'origin':train.proposal_origin(candidate) if candidate else None})
    save(out/'CANDIDATE_FROZEN.json',{'CANDIDATE.json':sha(out/'CANDIDATE.json')})
    local_trial = None
    if candidate is not None and not train.engine.incumbent['outcome'].get('success') and not factory.state['stop']:
        bank = ResponseBank()
        def fork(parent,bundle,limits,label):
            folder = out/'training'/'local_probe'/label
            model = factory.model(folder,limits,prefix_tokens=parent.engine.logical_tokens,bank=bank,label=label)
            result = fork_episode(parent,bundle,model,limits=limits,env=environment(row['task_id']))
            result.engine.checkpoint_callback = lambda *_:save(folder/'progress.json',result.report())
            return result
        try:
            local_trial = train.test_candidate(candidate,fork)
        except Exception as exc:
            local_trial = {'error':{'type':type(exc).__name__,'message':str(exc)[:600]},'accepted':False}
        save(out/'LOCAL_TRIAL.json',local_trial)
    run_rounds(train,out/'training'/'learner')
    stream.finish_training(train)
    trials = []
    promoted = False
    rejection = None
    if candidate is not None and not factory.state['stop']:
        plan = stream.declare_transfer(train,candidate,[r['case_id'] for r in split['validation']],protocol['evaluation_budget'])
        save(out/'VALIDATION_PLAN.json',{'hash':plan,'candidate_file_hash':sha(out/'CANDIDATE.json')})
        for item in split['validation']:
            bank = ResponseBank()
            old = episode(source,item,seed,out/'validation'/item['case_id']/'old',protocol['evaluation_budget'],factory,
                          split='development_validation',bank=bank,label='old',within=False)
            new = episode(source,item,candidate,out/'validation'/item['case_id']/'new',protocol['evaluation_budget'],factory,
                          split='development_validation',bank=bank,label='new',within=False)
            run_rounds(old,out/'validation'/item['case_id']/'old')
            run_rounds(new,out/'validation'/item['case_id']/'new')
            trial = safe_pair(old,new,seed,candidate,factory)
            trials.append(trial)
            save(out/'validation'/item['case_id']/'trial.json',trial)
        try:
            store.promote(plan,trials)
            promoted = True
        except ValueError as exc:
            rejection = str(exc)
    else:
        rejection = 'No valid method candidate or unresolved request; validation and future skipped'
    frozen_memory = store.freeze()
    save(out/'MEMORY_FROZEN.json',frozen_memory)
    future = []
    if promoted and not factory.state['stop']:
        inherited = store.checkout_frozen(frozen_memory)
        for item in split['future']:
            bank = ResponseBank()
            old = episode(source,item,seed,out/'future'/item['case_id']/'old',protocol['evaluation_budget'],factory,
                          split='test',bank=bank,label='old',within=False)
            new = episode(source,item,inherited,out/'future'/item['case_id']/'new',protocol['evaluation_budget'],factory,
                          split='test',bank=bank,label='new',within=False)
            run_rounds(old,out/'future'/item['case_id']/'old')
            run_rounds(new,out/'future'/item['case_id']/'new')
            trial = safe_pair(old,new,seed,inherited,factory)
            future.append(trial)
            save(out/'future'/item['case_id']/'trial.json',trial)
    files = [p for p in out.rglob('*.json') if 'code_snapshot' not in p.parts and p.name not in {'PREDICTIONS_FROZEN.json'}]
    save(out/'PREDICTIONS_FROZEN.json',{str(p.relative_to(out)):sha(p) for p in files})
    accounting = {'physical_calls':0,'known_tokens':0,'unknown_reserved_tokens':0,'unknown':0,'in_flight':0}
    for path in out.rglob('api.json'):
        data = read(path)
        accounting['physical_calls'] += data['calls']
        accounting['known_tokens'] += data['used_tokens']
        accounting['unknown_reserved_tokens'] += data.get('unknown_reserved_tokens',0)
        for key,status in (('unknown','UNKNOWN'),('in_flight','IN_FLIGHT')):
            accounting[key] += sum(r['status']==status for r in data['receipts'])
    save(out/'RESULTS.json',{'candidate_generated':candidate is not None,'local_trial':local_trial,
        'validation_cases_declared':2,'validation_cases_measured':len(trials),'validation':trials,
        'promoted':promoted,'promotion_rejection':rejection,'future_cases_declared':2,
        'future_cases_measured':len(future),'future':future,'memory_learning_cost':store.cost_ledger(),
        'accounting':accounting,'recursive_modifier_gain':False,
        'scope':protocol['scope'],'full_stream_same_total_budget_superiority_established':False})
    print('CAPABILITY_PILOT_COMPLETE',args.run,json.dumps(accounting),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',default='capability_stream_dev_42')
    parser.add_argument('--run',required=True)
    parser.add_argument('--deadline',type=datetime.fromisoformat,required=True)
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    if args.deadline.tzinfo is None:
        raise ValueError('Timezone-aware batch deadline required')
    source,out,split,protocol = prepare(args)
    if args.prepare_only:
        print('CAPABILITY_PILOT_PREFLIGHT',args.run,'5cases','128logical-call-ceiling',flush=True)
        return
    execute(args,source,out,split,protocol)


if __name__ == '__main__':
    main()
    os._exit(0)
