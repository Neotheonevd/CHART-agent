"""Small real-API three-arm assay; development stream then frozen transfer.

No automatic network retry or restart. Every candidate test is charged inside
the evolving arm. Baseline repair is the historical fixed repair workflow, not
an invented native repair capability of the attribution-only v28.
"""
import argparse
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
import traceback

import run_who184_guarded as transport
from run_attribution import HERE, save, load_config, HTTPConfig, HTTPDiagnosisProvider
from run_capability_pilot import study, sha, read, load_context
from run_repair import environment
from v28_rsi.benchmarks import who_public, score_frozen
from v28_rsi.core import V28Checkpoint, digest
from v28_rsi.declarative_agent import event_packet, fork_declarative
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.repair import RepairSession
from v28_rsi.repair_prompt_trial import public
from v28_rsi.three_capabilities import ThreeCapabilityPolicy, ThreeCapabilityEpisode

ARMS = ('v28', 'fixed_three', 'evolving_three')
LIMITS = {'model_calls': 24, 'tokens': 600000, 'replays': 24, 'queries': 8}
SOURCE = 'capability_stream_dev_42'


def prepare(name, who_offset=0, reuse_complete=None, phase='both', repair_n=3):
    out = study(name)
    out.mkdir(exist_ok=False)
    who = read(study('who184_accumulation_57') / 'COHORT.json')
    who.sort(key=lambda r: digest({'case': r['case'], 'seed': 'three-capability-pilot-v1'}))
    attribution = [{k: r[k] for k in ('case', 'public_path', 'input_sha256', 'request')}
                   for r in who[who_offset:who_offset + 3]]
    for row in attribution:
        row['source_file_sha256'] = sha(Path(row['public_path']))
    repairs = read(study(SOURCE) / 'cohort.json')['rows']
    repairs.sort(key=lambda r: digest({'case': r['case_id'], 'seed': 'three-capability-pilot-v1'}))
    repairs = repairs[:repair_n]
    if phase == 'repair': attribution = []
    if phase == 'attribution': repairs = []
    for dataset_phase, rows in (('attribution', attribution), ('repair', repairs)):
        for i, row in enumerate(rows):
            row['stream_split'] = 'train' if i < 2 else 'test'
            row['ordinal'] = i
            if dataset_phase == 'repair':
                ctx = load_context(study(SOURCE), row)
                save(out / 'native_contexts' / (str(i) + '.json'), ctx)
    save(out / 'COHORT.json', {'attribution': attribution, 'repair': repairs})
    if reuse_complete:
        prior = study(reuse_complete)
        old_cohort, current = read(prior / 'COHORT.json'), read(out / 'COHORT.json')
        assert all(not rows or old_cohort[key][:len(rows)] == rows for key, rows in current.items())
        save(out / 'REUSE_COMPLETE.json', {'source': reuse_complete,
            'prediction_seal': sha(prior / 'PREDICTIONS_FROZEN.json'),
            'ledger': read(prior / 'GLOBAL_LEDGER.json'),
            'files': {p.relative_to(prior).as_posix(): sha(p) for p in prior.rglob('*.json')
                      if p.name in {'api.json', 'CACHE.json', 'REQUEST.json', 'RESULT.json'} and 'code_snapshot' not in p.parts}})
        history = []
        for dataset_phase, rows in current.items():
            for row in rows:
                if row['stream_split'] != 'train': continue
                folder = prior / dataset_phase / str(row['ordinal']) / 'evolving_three'
                for trial_path in folder.glob('TRIAL_*.json'):
                    raw_path = folder / trial_path.name.replace('TRIAL_', 'PROPOSAL_')
                    if not raw_path.exists(): continue
                    trial = read(trial_path)
                    history.append(public({'phase': 'diagnosis' if dataset_phase == 'attribution' else 'repair',
                        'scope': 'Prior development experiment, not new success evidence',
                        'proposal': read(raw_path), 'actual_pair': {k: trial.get(k) for k in
                            ('accepted', 'changed_executed_roles', 'old_quality', 'new_quality', 'cost')}},
                        (row.get('task_id'), row.get('case_id'), row.get('case'))))
        save(out / 'PRIOR_TRAINING_ATTEMPTS.json', history)
    files = [Path(__file__), HERE / 'run_attribution.py', HERE / 'run_repair.py',
             HERE / 'run_capability_pilot.py', HERE / 'run_who184_guarded.py',
             HERE / 'run_who184_accumulation.py', *list((HERE / 'v28_rsi').rglob('*.py')),
             HERE.parent / 'upgrade_v2/runtime/http_provider.py',
             HERE.parent / 'implementation/corex_rsi/tau2_adapter.py']
    pins = {}
    for path in files:
        rel = path.relative_to(HERE.parent).as_posix()
        target = out / 'code_snapshot' / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        pins[rel] = sha(path)
    save(out / 'PROTOCOL.json', {
        'arms': ARMS, 'limits_per_arm_per_task': LIMITS, 'code': pins,
        'max_new_physical_calls': (len(attribution) + len(repairs)) * 3 * LIMITS['model_calls'],
        'max_new_known_plus_reserved_tokens': min(6000000, (len(attribution) + len(repairs)) * 3 * LIMITS['tokens']),
        'n_by_phase': {'attribution': len(attribution), 'repair': len(repairs)},
        'selection': 'Fixed hash order without attribution labels or repair outcomes; 3 tasks per selected phase',
        'selected_phase': phase,
        'repair_n': repair_n,
        'who_offset': who_offset,
        'split': 'First two per phase: development learning; third: frozen policy transfer, no learning. All are historically used development sources, not genuinely unseen benchmark data.',
        'baseline': 'Attribution: fresh original v28 comparison. Repair: shared historical v28 diagnosis + original RepairSession fixed_u, unchanged U. No native v28 repair claim.',
        'budget': 'Equal hard ceilings, not forced equal expenditure. Learning, paired parent/child tests and all live execution consume the evolving arm ceilings. Shared original attribution call charged to all arms.',
        'learning': 'After each executed round, propose one witnessed structured delta; trial parent and child at identical checkpoint and suffix allowance. Only strict observed utility gain admits successor. Admitted policy is retained for the next task. Updater itself is fixed.',
        'evidence': 'Full actual process events excluding request bodies/context duplicates, no list prefix slicing. No attribution correctness enters inference. Real repair success is development execution feedback.',
        'coupling': 'Exact complete request bodies share responses across arms with full logical charges. UNKNOWN never resent. No automatic retry.',
        'scoring': 'Seal all predictions before loading attribution gold; report agent/step/joint and actual repair success separately. All failures remain in denominator.',
        'scope': 'Single previously observed development mechanism probe; no transfer evaluation' if repair_n == 1 and phase == 'repair' else 'Mechanism pilot, not SOTA or statistical evidence of generalization'})
    save(out / 'SEED_POLICY.json', ThreeCapabilityPolicy.seed().export())
    save(out / 'INPUTS_FROZEN.json', {p.relative_to(out).as_posix(): sha(p)
        for p in out.rglob('*.json') if 'code_snapshot' not in p.parts})
    print('PREPARED', name, flush=True)


class Model:
    def __init__(self, gate, folder, calls=24, token_cap=600000):
        self.gate, self.folder, self.max_calls = gate, folder, calls
        self.calls = self.used_tokens = self.unknown_reserved_tokens = 0
        self.last_reuse = None
        self.config = HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash'),
            max_total_tokens=token_cap, max_output_tokens=4096)
        self.dry = HTTPDiagnosisProvider(self.config)

    @property
    def blocked_unknown(self):
        return self.gate.stop or self.unknown_reserved_tokens > 0

    def prepare(self, request):
        return self.dry.prepare(request)

    def generate(self, request):
        if (self.gate.out / 'STOP_REQUESTED.json').exists():
            raise RuntimeError('Batch stop requested; no new model dispatch')
        body, reserve = self.prepare(request)
        if self.blocked_unknown or self.calls >= self.max_calls or self.used_tokens + reserve > self.config.max_total_tokens:
            raise RuntimeError('Provider budget or unresolved request boundary; no dispatch')
        folder = self.folder / ('call_%02d' % self.calls)
        self.calls += 1
        self.last_reuse = None
        save(folder / 'REQUEST.json', request)
        try:
            raw = self.gate.generate(folder, request)
            save(folder / 'RESULT.json', raw)
            return raw
        finally:
            if (folder / 'api.json').exists() or (folder / 'CACHE.json').exists():
                account = self.gate.accounting(folder)
                self.used_tokens += account.get('logical_tokens', 0)
                self.unknown_reserved_tokens += account.get('unknown_reserved_tokens', 0)
                if (folder / 'CACHE.json').exists(): self.last_reuse = read(folder / 'CACHE.json')
            save(self.folder / 'MODEL_COST.json', {'calls': self.calls, 'tokens': self.used_tokens,
                'reserved': self.unknown_reserved_tokens})


class BoundedEnvironment:
    def __init__(self, inner, replay_cap=24, query_cap=8):
        self.inner, self.replay_cap, self.query_cap = inner, replay_cap, query_cap
        self.replays = self.queries = 0
    def __getattr__(self, name): return getattr(self.inner, name)
    def execute(self, changes=None):
        if changes is not None:
            if self.replays >= self.replay_cap: raise RuntimeError('Actual replay ceiling')
            self.replays += 1
        return self.inner.execute(changes or ())
    def diagnose(self, *args, **kwargs):
        if self.queries >= self.query_cap: raise RuntimeError('Actual diagnostic ceiling')
        self.queries += 1
        return self.inner.diagnose(*args, **kwargs)
    def diagnose_after(self, *args, **kwargs):
        if self.queries >= self.query_cap or self.replays >= self.replay_cap:
            raise RuntimeError('Actual post-intervention probe ceiling')
        self.queries += 1
        self.replays += 1
        return self.inner.diagnose_after(*args, **kwargs)


def make_env(row):
    return BoundedEnvironment(environment(row['task_id']))


def learning_packet(task, identities):
    events = []
    for row in task.engine.records[task.start:]:
        item = public({k: v for k, v in row.items() if k not in {'request', 'context'}}, identities)
        if 'request' in row: item['request_hash'] = digest(row['request'])
        events.append(item)
    packet = event_packet(events, quality=task.report()['quality'])
    packet['execution_phase'] = task.engine.phase
    packet['public_goal'] = public(task.engine.env.public_instructions if task.engine.phase == 'repair'
                                 else task.engine.checkpoint.view()['task'], identities)
    packet['scope_contract'] = 'Propose a method relevant to this execution_phase and public_goal; repair feedback does not justify a diagnosis-only rule.'
    if task.engine.phase == 'repair':
        packet['public_tool_inventory'] = public(task.engine.env.replay_specification(), identities)
        packet['observation_scope_contract'] = 'Initial diagnostics observe the fresh original snapshot, not the latest repaired state. Compare public post-replay effects and remaining goal failure before choosing new evidence; no hidden assertions are supplied.'
    return packet


def run_capabilities(out, gate, phase, row, arm, policy, shared):
    folder = out / phase / str(row['ordinal']) / arm
    model = Model(gate, folder / 'model')
    kwargs = dict(phase='diagnosis' if phase == 'attribution' else 'repair',
        max_calls=LIMITS['model_calls'], max_replays=24, max_queries=8, host_paired_revisions=True,
        evidence_feedback=True, contrastive_repair=True)
    if phase == 'attribution':
        kwargs.update(checkpoint=shared['checkpoint'], decision=shared['decision'], history=shared['history'])
    else:
        kwargs.update(env=make_env(row), diagnosis=shared['diagnosis'])
    engine = ProgramAgent(model, **kwargs)
    if phase == 'attribution':
        engine.calls, engine.logical_tokens = 1, shared['tokens']
    task = ThreeCapabilityEpisode(engine, policy, task_key=row.get('case', row.get('case_id')),
        split=row['stream_split'], namespace='three_' + phase, within=True, recursive=False)
    engine.checkpoint_callback = lambda *_: save(folder / 'PROGRESS.json', task.report())
    errors, updates = [], []
    identities = (row.get('case'), row.get('case_id'), row.get('task_id'))
    for turn in range(6):
        if engine.max_calls - engine.calls < 4 or model.blocked_unknown: break
        before = engine.calls
        try:
            task.run_round()
            save(folder / ('ROUND_%d.json' % turn), task.report())
            if phase == 'repair' and engine.incumbent['outcome'].get('success'): break
            minimum = 5 if phase == 'attribution' else 4
            if arm == 'evolving_three' and row['stream_split'] == 'train' and engine.max_calls - engine.calls >= minimum * 2 + 1:
                packet = learning_packet(task, identities)
                save(folder / ('FEEDBACK_%d.json' % turn), packet)
                prior = read(out / 'PRIOR_TRAINING_ATTEMPTS.json') if (out / 'PRIOR_TRAINING_ATTEMPTS.json').exists() else []
                candidate, raw = task.propose(packet, experience=[p for p in prior if p['phase'] == engine.phase])
                save(folder / ('PROPOSAL_%d.json' % turn), raw)
                if candidate is not None:
                    config = task.policy_for(candidate).export()['capabilities']
                    required = (5 if phase == 'attribution' else 3 + config['repairer']['candidate_limit']) + 2 * config['judger']['review_passes']
                    if task.remaining()['model_calls'] // 2 < required:
                        save(folder / ('DEFERRED_%d.json' % turn), {'reason': 'Insufficient calls for a complete matched pair', 'required_per_branch': required, 'remaining': task.remaining()})
                        continue
                    def factory(source, bundle, limits, label):
                        selected = source.policy_for(bundle)
                        branch_model = Model(gate, folder / ('test_%d_%s' % (turn, label)),
                            calls=max(1, limits['model_calls']),
                            token_cap=source.engine.logical_tokens + limits['tokens'])
                        branch = fork_declarative(source, selected, branch_model, limits=limits,
                            env=make_env(row) if phase == 'repair' else None)
                        original = branch.run_round
                        def recorded_round():
                            try: return original()
                            finally: save(folder / ('test_%d_%s' % (turn, label)) / 'BRANCH_REPORT.json', branch.report())
                        branch.run_round = recorded_round
                        return branch
                    trial = task.test_candidate(candidate, factory)
                    save(folder / ('TRIAL_%d.json' % turn), trial)
                    updates.append(trial)
            save(folder / 'PROGRESS.json', task.report())
        except Exception as exc:
            errors.append({'type': type(exc).__name__, 'message': str(exc), 'traceback': traceback.format_exc()})
            save(folder / 'ERRORS.json', errors)
            if model.blocked_unknown: break
        if engine.calls == before: break
    result = task.report()
    result.update(errors=errors, updates=updates, total_logical_calls=engine.calls,
        total_logical_tokens=engine.logical_tokens, final_policy=task.policy.export(),
        decision=engine.decision if phase == 'attribution' else None,
        success=engine.incumbent['outcome'].get('success') if phase == 'repair' else None)
    save(folder / 'RESULT.json', result)
    return result, task.policy


def register_cached_completions(prior, pinned_files, gate):
    """Carry transitive exact COMPLETE cache hits, not just physical receipts.

    Both input/output files and the cache receipt must be in the immutable source
    manifest. A body hash mismatch is a fault; never turn UNKNOWN into a hit.
    """
    dry = HTTPDiagnosisProvider(HTTPConfig(model=os.environ.get('DEEPSEEK_MODEL', 'deepseek-flash'), max_output_tokens=4096))
    for path in prior.rglob('CACHE.json'):
        request_path, raw_path = path.parent / 'REQUEST.json', path.parent / 'RESULT.json'
        if not all(p.relative_to(prior).as_posix() in pinned_files for p in (path, request_path)):
            continue
        cache = read(path)
        key = digest(dry.prepare(read(request_path))[0])
        if cache.get('request_hash') != key or cache.get('unknown_reserved_tokens', 0):
            raise ValueError('Cache receipt does not verify a complete identical request')
        origin = prior.name + '/' + str(path.parent.relative_to(prior))
        if cache.get('known_invalid_complete_output'):
            gate.invalid_bank.setdefault(key, (cache['logical_tokens'], origin))
        elif raw_path.relative_to(prior).as_posix() in pinned_files and raw_path.exists():
            gate.bank.setdefault(key, (read(raw_path), cache['logical_tokens'], origin))


def execute(name):
    out = study(name)
    for rel, pin in read(out / 'INPUTS_FROZEN.json').items():
        if sha(out / rel) != pin: raise ValueError('Frozen input changed: ' + rel)
    for rel, pin in read(out / 'PROTOCOL.json')['code'].items():
        if sha(HERE.parent / rel) != pin: raise ValueError('Frozen code changed: ' + rel)
    # Exclusive stage marker prevents silent restart after an interrupted API call.
    with (out / 'STARTED.json').open('x', encoding='utf-8') as f:
        json.dump({'pid': os.getpid(), 'no_auto_restart': True}, f)
    load_config()
    from v28_rsi.pooled_http import install
    install()
    protocol = read(out / 'PROTOCOL.json')
    transport.transport.MAX_CALLS = protocol['max_new_physical_calls']
    transport.transport.MAX_TOKENS = protocol['max_new_known_plus_reserved_tokens']
    gate = transport.GuardedGate(out)
    if (out / 'REUSE_COMPLETE.json').exists():
        cfg = read(out / 'REUSE_COMPLETE.json')
        prior = study(cfg['source'])
        assert sha(prior / 'PREDICTIONS_FROZEN.json') == cfg['prediction_seal']
        for rel, pin in cfg['files'].items():
            assert sha(prior / rel) == pin
        for path in prior.rglob('api.json'):
            if path.relative_to(prior).as_posix() not in cfg['files']: continue
            journal = read(path)
            for receipt in journal['receipts']:
                if receipt['status'] != 'COMPLETE': continue
                key, tokens = receipt['request_hash'], receipt['usage']['total_tokens']
                raw_path = path.parent / 'RESULT.json'
                if raw_path.exists() and digest(read(raw_path)) == receipt.get('parsed_response_hash'):
                    gate.bank[key] = (read(raw_path), tokens, cfg['source'] + '/' + str(path.parent.relative_to(prior)))
                elif receipt.get('output_valid') is False:
                    gate.invalid_bank[key] = (tokens, cfg['source'] + '/' + str(path.parent.relative_to(prior)))
        register_cached_completions(prior, cfg['files'], gate)
    cohort, results = read(out / 'COHORT.json'), []
    seed = ThreeCapabilityPolicy.seed()
    for phase in ('attribution', 'repair'):
        inherited = seed
        for row in cohort[phase]:
            index = row['ordinal']
            print('TASK_START', phase, index, row['stream_split'], flush=True)
            if phase == 'attribution':
                if sha(Path(row['public_path'])) != row['source_file_sha256']:
                    raise ValueError('Frozen original trajectory changed')
                history = who_public(row['public_path'])['history']
                checkpoint = V28Checkpoint(row['case'], row['request'])
                checkpoint.register_history(history)
                baseline_model = Model(gate, out / phase / str(index) / 'v28/model')
                decision, error = None, None
                try:
                    raw = baseline_model.generate(checkpoint.comparison_request())
                    decision = checkpoint.validate_decision(raw, require_quote=False)
                except Exception as exc: error = {'type': type(exc).__name__, 'message': str(exc)}
                baseline = {'decision': decision, 'error': error, 'total_logical_calls': baseline_model.calls,
                    'total_logical_tokens': baseline_model.used_tokens}
                shared = {'checkpoint': checkpoint, 'decision': decision, 'history': history, 'tokens': baseline_model.used_tokens}
            else:
                ctx = read(out / 'native_contexts' / (str(index) + '.json'))
                diagnosis = public(ctx['task_input'].get('v28_diagnosis'), (row['case_id'], row['task_id']))
                shared = {'diagnosis': diagnosis}
                p = Model(gate, out / phase / str(index) / 'v28/model')
                session = RepairSession(p, make_env(row), mode='fixed_u', max_calls=LIMITS['model_calls'], rounds=12, diagnosis=diagnosis)
                try: baseline = session.run()
                except Exception as exc: baseline = dict(session.result(), execution_error={'type': type(exc).__name__, 'message': str(exc)})
                baseline.update(success=baseline['best']['outcome'].get('success'),
                    total_logical_calls=p.calls, total_logical_tokens=p.used_tokens)
            save(out / phase / str(index) / 'v28/RESULT.json', baseline)
            item = {'phase': phase, 'ordinal': index, 'split': row['stream_split'], 'v28': baseline}
            for arm in ('fixed_three', 'evolving_three'):
                if gate.stop or (phase == 'attribution' and shared['decision'] is None):
                    result = {'decision': None, 'success': False, 'error': 'shared_preparation_or_batch_unavailable'}
                else:
                    result, policy = run_capabilities(out, gate, phase, row, arm,
                        seed if arm == 'fixed_three' else inherited, shared)
                    if arm == 'evolving_three' and row['stream_split'] == 'train': inherited = policy
                item[arm] = result
                print('ARM_DONE', phase, index, arm, result.get('total_logical_calls'),
                    result.get('success'), len(result.get('updates', [])), flush=True)
            results.append(item)
            save(out / 'PREDICTIONS_PARTIAL.json', results)
        save(out / (phase.upper() + '_FINAL_POLICY.json'), inherited.export())
    save(out / 'PREDICTIONS.json', results)
    save(out / 'PREDICTIONS_FROZEN.json', {'predictions_sha256': sha(out / 'PREDICTIONS.json'),
        'all_outputs_frozen_before_gold': True})
    scores = {phase: {arm: {'n': 0, 'success': 0, 'agent': 0, 'step': 0, 'joint': 0,
                           'calls': 0, 'tokens': 0} for arm in ARMS} for phase in cohort}
    per_case = []
    for item in results:
        row = cohort[item['phase']][item['ordinal']]
        for arm in ARMS:
            result = item[arm]
            aggregate = scores[item['phase']][arm]
            aggregate['n'] += 1
            aggregate['calls'] += result.get('total_logical_calls', 0)
            aggregate['tokens'] += result.get('total_logical_tokens', 0)
            if item['phase'] == 'attribution':
                value = score_frozen({'dataset': 'who', 'path': row['public_path']}, result, {})
                for k, v in value.items(): aggregate[k] += int(v)
            else:
                value = {'success': bool(result.get('success'))}
                aggregate['success'] += int(value['success'])
            per_case.append({'phase': item['phase'], 'ordinal': item['ordinal'],
                'split': item['split'], 'arm': arm, 'metrics': value})
    save(out / 'RESULTS.json', {'scores': scores, 'per_case': per_case,
        'scope': read(out / 'PROTOCOL.json')['scope'], 'physical_ledger': read(out / 'GLOBAL_LEDGER.json')})
    print('COMPLETE', json.dumps(scores), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--stage', choices=['prepare', 'execute'], required=True)
    parser.add_argument('--who-offset', type=int, default=0)
    parser.add_argument('--reuse-complete')
    parser.add_argument('--phase', choices=['both', 'attribution', 'repair'], default='both')
    parser.add_argument('--repair-n', type=int, choices=[1, 2, 3], default=3)
    args = parser.parse_args()
    if args.stage == 'prepare': prepare(args.run, args.who_offset, args.reuse_complete, args.phase, args.repair_n)
    else: execute(args.run)
