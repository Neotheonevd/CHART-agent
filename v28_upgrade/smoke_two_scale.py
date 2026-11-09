"""Offline interface check on frozen real public contexts. NEVER calls an API.

Scripted abstentions check the new capability ABI and existing protected engine.
This does not test model reasoning, learning quality, benchmark scores or RSI gain.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

from v28_rsi.capability_agent import CapabilityBundle, TwoScaleEvolution
from v28_rsi.core import V28Checkpoint
from v28_rsi.procedural_memory import ProceduralMemory, atomic, read
from v28_rsi.program_agent import ProgramAgent


HERE = Path(__file__).resolve().parent


class ScriptedAbstention:
    def __init__(self):
        self.calls = self.used_tokens = 0
        self.config = SimpleNamespace(max_total_tokens=10000)

    def generate(self, request):
        self.calls += 1
        system = request['messages'][0]['content']
        if system.startswith('Choose evidence needed'):
            return {'read_ids': [], 'reason': 'Offline interface abstention'}
        if system.startswith('Select up to two'):
            return {'queries': [], 'reason': 'Offline interface abstention'}
        if system.startswith('Analyze causal dependencies'):
            return {'hypotheses': [], 'relations': []}
        if system.startswith('Build a source-grounded'):
            return {'patch': None, 'reason': 'Offline interface abstention'}
        if system.startswith('Compare the causal explanations'):
            return {'priorities': [], 'unsupported_claims': []}
        if system.startswith('Propose one ordered'):
            return {'abstain': True, 'reason': 'Offline interface abstention'}
        raise AssertionError('Unexpected request; no network/provider fallback is available')


def member(root, relative):
    path = (root / relative.replace('\\', '/')).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Frozen path escapes its source')
    return path


def checked(root, manifest, relative):
    path = member(root, relative)
    normalized = {key.replace('\\', '/'): value for key, value in manifest.items()}
    if hashlib.sha256(path.read_bytes()).hexdigest() != normalized[relative]:
        raise ValueError('Frozen input changed: ' + relative)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', default='two_scale_interface_40')
    args = parser.parse_args()
    root = (HERE / 'studies').resolve()
    out = (root / args.run).resolve()
    if out.parent != root:
        raise ValueError('Study path must remain inside this project')
    out.mkdir(exist_ok=False)
    source = root / 'source_anchored_34'
    manifest = read(source / 'PREDICTIONS_FROZEN.json')
    inputs = read(source / 'INPUTS_FROZEN.json')
    code = [Path(__file__), *[HERE / 'v28_rsi' / name for name in
            ('capability_agent.py','capability_seeds.py','procedural_memory.py','program_agent.py','program_runtime.py')]]
    for path in code:
        target = out / 'code_snapshot' / path.relative_to(HERE)
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(path.read_bytes())
    protocol = {'network_calls': 0, 'scripted_abstentions_only': True,
        'scope': __doc__, 'source': source.name, 'code': {str(p.relative_to(HERE)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
        'labels_read': False, 'predictions_scored': False}
    atomic(out / 'protocol.json', protocol)
    repair_source = root / 'selective_fresh_dev_36c'
    repair_manifest = read(repair_source / 'SNAPSHOTS_FROZEN.json')
    frozen_inputs = {'attribution_inputs_manifest':hashlib.sha256((source/'INPUTS_FROZEN.json').read_bytes()).hexdigest(),
        'attribution_predictions_manifest':hashlib.sha256((source/'PREDICTIONS_FROZEN.json').read_bytes()).hexdigest(),
        'attribution_cohort':hashlib.sha256((source/'cohort.json').read_bytes()).hexdigest(),
        'repair_cohort':hashlib.sha256((repair_source/'cohort.json').read_bytes()).hexdigest(),
        'repair_snapshots_manifest':hashlib.sha256((repair_source/'SNAPSHOTS_FROZEN.json').read_bytes()).hexdigest()}
    atomic(out / 'INPUTS_FROZEN.json',frozen_inputs)
    rows = []
    for row in read(source / 'cohort.json')['rows']:
        dataset, case = row['dataset'], row['case_id']
        prefix = dataset + '/' + case + '/'
        public = read(checked(source, inputs, prefix + 'public.json'))
        request = read(checked(source, inputs, prefix + 'checkpoint.json'))
        legacy = read(checked(source, manifest, prefix + 'legacy.json'))
        state = V28Checkpoint(case, request)
        state.register_history(public['history'])
        model = ScriptedAbstention()
        engine = ProgramAgent(model, phase='diagnosis', checkpoint=state, decision=legacy['decision'],
            history=public['history'], evidence_feedback=True, action_source_acquisition=True,
            host_paired_revisions=True, max_calls=8, max_replays=4, max_queries=4)
        store = ProceduralMemory(out / 'memory' / dataset, dataset)
        if not (store.root / 'index.json').exists():
            store.initialize(CapabilityBundle.seed())
        frozen = store.freeze()
        session = TwoScaleEvolution(CapabilityBundle.seed(), store).begin(engine,
            task_key=case, split='development_validation', namespace=dataset, frozen_memory=frozen)
        receipt = session.run_round()
        report = session.report()
        roles = [r['role'] for r in report['records'] if r.get('stage') == 'capability_execution']
        if roles != ['reader','relations','judger'] or receipt.get('error'):
            raise ValueError('Attribution capability interface failed')
        if engine.decision != legacy['decision']:
            raise ValueError('An offline abstention unexpectedly changed attribution')
        atomic(out / dataset / (case + '.json'), report)
        rows.append({'dataset':dataset,'case_id':case,'roles':roles,'scripted_responses':model.calls,
                     'network_calls':0,'no_gold_read':True,'baseline_preserved':True})
    # One actual immutable repair snapshot; do not read encoded task identities
    # into model payloads, choose a successful plan, or fabricate a real repair.
    from run_repair import environment
    case = read(repair_source / 'cohort.json')['rows'][0]
    context = read(checked(repair_source,repair_manifest,'repair/'+case['case_id']+'/INITIAL_CONTEXT.json'))
    model = ScriptedAbstention()
    engine = ProgramAgent(model, phase='repair', env=environment(case['task_id']),
        initial={'changes':context['incumbent']['proposal']['changes'],'outcome':context['incumbent']['outcome']},
        diagnosis=context['task_input'].get('v28_diagnosis'), max_calls=8, max_replays=4, max_queries=4)
    session = TwoScaleEvolution(CapabilityBundle.seed(), cross_task=False).begin(engine,
        task_key=case['case_id'], split='train', namespace='repair')
    session.run_round()
    report = session.report()
    roles = [r['role'] for r in report['records'] if r.get('stage') == 'capability_execution']
    if roles != ['reader','relations','judger','repairer']:
        raise ValueError('Repair capability interface failed')
    atomic(out / 'repair.json', report)
    rows.append({'dataset':'repair','case_id':case['case_id'],'roles':roles,
                 'scripted_responses':model.calls,'network_calls':0,'abstention_retained':True})
    atomic(out / 'RESULTS.json', {'rows':rows,'network_calls':0,
        'interpretation':'Interface checks passed only. All model replies were scripted abstentions; no model capability, empirical learning or RSI gain was evaluated.'})
    atomic(out / 'FROZEN.json', {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in out.rglob('*.json') if p.name != 'FROZEN.json'})
    print(json.dumps({'interface_cases':len(rows),'datasets':sorted({r['dataset'] for r in rows}),
                      'scripted_responses':sum(r['scripted_responses'] for r in rows),
                      'network_calls':0,'output':str(out)},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
    os._exit(0)
