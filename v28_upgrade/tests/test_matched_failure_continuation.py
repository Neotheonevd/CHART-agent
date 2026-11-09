"""CPU-only continuation mechanics; synthetic outcomes are not RSI evidence."""
import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

import run_matched_failure_continuation as runner
from run_strong_accumulation import read, save, sha, digest


def arguments():
    return SimpleNamespace(run='continuation', source='source52', stage='prepare',
        deadline=datetime.now(timezone.utc) + timedelta(hours=1), prepare_only=True)


def fixture_source(root):
    from test_strong_accumulation_runner import scripted_runtime
    from test_strong_ledger_episode import Environment, COMPOSE_RULE, UPDATER_RULE, update, BASELINE
    rt = scripted_runtime()
    class Unsolved(Environment):
        def __init__(self):
            super().__init__()
            self.stats = {}

        def execute(self, changes=()):
            outcome = super().execute(changes)
            if outcome['success']:
                outcome.update(success=False, absolute_error=1, public_diagnostics={'state': 'partial'})
            return outcome
    rt.environment = lambda task: Unsolved()
    native, source = root / 'native', root / 'source52'
    rows = [{'dataset': 'repair', 'case_id': 'fixture-' + str(index), 'task_id': 'HOST_FAULT_' + str(index)}
            for index in range(4)]
    context = {'incumbent': {'proposal': {'changes': [BASELINE]}, 'outcome': Unsolved().execute([BASELINE]), 'proposal_id': 'initial'},
        'task_input': {'initial_diagnostics': Unsolved().execute([])['public_diagnostics'],
                      'public_requirements': Unsolved.public_instructions, 'tools': Unsolved().replay_specification()},
        'trials': [], 'observations': []}
    # The source contract uses the original unmodified snapshot, not BASELINE.
    context['incumbent']['proposal']['changes'] = []
    context['incumbent']['outcome'] = Unsolved().execute([])
    snapshots = {}
    for row in rows:
        path = native / 'repair' / row['case_id'] / 'INITIAL_CONTEXT.json'
        save(path, context)
        snapshots[path.relative_to(native).as_posix()] = sha(path)
    save(native / 'cohort.json', {'rows': rows})
    save(native / 'protocol.json', {'scope': 'CPU-only source fixture'})
    save(native / 'SNAPSHOTS_FROZEN.json', snapshots)
    seed = rt.Policy.seed()
    common = seed.apply(update(content=COMPOSE_RULE))
    fixed = common.apply(update(content='Retain an additional scoped procedural check.'))
    modifier = common.apply(update('updater', UPDATER_RULE), meta=True)
    reference = common.export()['policy']['lessons']['repairer'][0]['id']
    correction = update()
    correction['updates'] = {'append_correction': {'corrects': reference,
        'content': 'Apply the documented exception only under contrary observations.',
        'applicability': 'When an actual paired observation supports the exception',
        'limitations': 'Keep the earlier instruction outside its exception'}}
    recursive = modifier.apply(correction)
    policies = {'seed': seed, 'fixed_two': fixed, 'recursive': recursive}
    for label, policy in (('train1_seed', seed), ('train1_common_A', common)):
        folder = source / 'training' / label
        model = rt.provider(folder, 4, 150000)
        env = Unsolved()
        engine = rt.Agent(model, phase='repair', arm='fixed_u', env=env,
            initial={'changes': [], 'outcome': context['incumbent']['outcome']},
            max_calls=4, max_replays=24, max_queries=8)
        session = rt.Episode(engine, policy, task_key=rows[1]['case_id'], split='train',
                            namespace='source_fixture', within=False, recursive=False)
        report = session.run(maximum=2)
        assert report['quality']['loss'] == 1 and not report['quality']['success']
        save(folder / 'REPORT.json', report)
    save(source / 'ARMS.json', {label: {'policy': policy.export(), 'policy_hash': policy.policy_hash,
        'compiled_bundle_hash': policy.compile().hash} for label, policy in policies.items()})
    save(source / 'COMMON_TASK_POLICY.json', {'policy': common.export()})
    save(source / 'RECURSIVE_LINEAGE.json', {'successor_actually_generated_descendant': True,
                                          'updater_function_changed': True, 'historical_fixture_only': True})
    save(source / 'SPLITS.json', {'train': rows[:2], 'validation': rows[2:]})
    save(source / 'SOURCE_PINS.json', {'source': 'native', 'cohort_sha256': sha(native / 'cohort.json'),
        'source_protocol_sha256': sha(native / 'protocol.json'),
        'snapshot_manifest_sha256': sha(native / 'SNAPSHOTS_FROZEN.json'), 'snapshots': snapshots})
    save(source / 'protocol.json', {'code': {}})
    save(source / 'RESULTS.json', {'scope': 'CPU-only completed source'})
    members = [path for path in source.rglob('*.json') if path.name != 'CANDIDATES_FROZEN.json']
    runner.common.freeze_files(source, 'CANDIDATES_FROZEN.json', members)
    save(source / 'CANDIDATE_REVIEW.json', {'approved': True,
        'candidate_manifest_sha256': sha(source / 'CANDIDATES_FROZEN.json')})
    runner.common.freeze_files(source, 'PREDICTIONS_FROZEN.json', list(source.rglob('*.json')))
    rt.created.clear()
    return rt, source, native


def test_finished_source_is_required_before_prepare(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='matched_cont_') as temporary:
        root = Path(temporary)
        monkeypatch.setattr(runner.common, 'study', lambda name: root / name)
        with pytest.raises(ValueError, match='finish and freeze'):
            runner.prepare(arguments())
        assert not (root / 'continuation').exists()


def test_prepare_and_real_cpu_continuations_share_history_and_keep_prefix_cost(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='matched_cont_') as temporary:
        root = Path(temporary)
        rt, source, _ = fixture_source(root)
        monkeypatch.setattr(runner.common, 'study', lambda name: root / name)
        monkeypatch.setattr(runner.common, 'historical_unknowns', lambda: set())
        monkeypatch.setattr(runner.common, 'runtime', lambda: rt)
        settings = arguments()
        out = runner.prepare(settings)
        assert not rt.created
        data, protocol = read(out / 'COMMON_PREFIX.json'), read(out / 'protocol.json')
        original = [read(source / path) for path in runner.REPORTS]
        assert data['merged_records'] == original[0]['records'] + original[1]['records']
        assert data['prefix_cost'] == runner.common.sum_costs(report['cost'] for report in original)
        assert data['prefix_cost']['model_calls'] > 0 and data['prefix_cost']['replays'] > 0
        assert data['known_quality']['loss'] == 1
        runner.run(settings)
        result = read(out / 'RESULTS.json')
        assert result['denominator'] == 3 and result['task_cases'] == 1
        assert not result['new_rsi_generation'] and not result['cross_task_generalization_demonstrated']
        assert result['new_logical_cost']['model_calls'] <= 36
        assert result['new_logical_cost']['tokens'] <= 1200000
        assert len(rt.created) == 3
        states = []
        for label in runner.ARMS:
            report = read(out / 'continuation' / label / 'REPORT.json')
            assert report['limits'] == runner.SUFFIX
            assert report['historical_prefix_cost'] == data['prefix_cost']
            assert report['lifetime_logical_cost']['model_calls'] == data['prefix_cost']['model_calls'] + report['cost']['model_calls']
            assert report['lifetime_logical_cost']['tokens'] == data['prefix_cost']['tokens'] + report['cost']['tokens']
            assert not any(row.get('role') == 'modifier' for row in report['records'])
            states.append(report['start_state_hash'])
        assert states == [protocol['prefix_checkpoint_hash']] * 3
        assert all(provider.config.max_total_tokens == data['prefix_cost']['tokens'] + 400000 for provider in rt.created)
        assert result['physical_accounting']['physical_calls'] < result['new_logical_cost']['model_calls']
        for relative, expected in read(out / 'PREDICTIONS_FROZEN.json').items():
            runner.common.verify_file(out / relative, expected)
        with pytest.raises(ValueError, match='never automatically repeated'):
            runner.run(settings)


def test_policy_tampering_and_incomplete_source_are_rejected(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='matched_cont_') as temporary:
        root = Path(temporary)
        _, source, _ = fixture_source(root)
        monkeypatch.setattr(runner.common, 'study', lambda name: root / name)
        save(source / 'ARMS.json', {'tampered': True})
        with pytest.raises(ValueError, match='Frozen file changed'):
            runner.prepare(arguments())
        assert not (root / 'continuation').exists()


def test_unknown_suffix_stops_all_later_arms_with_typed_unmeasured_results(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='matched_cont_') as temporary:
        root = Path(temporary)
        rt, _, _ = fixture_source(root)
        monkeypatch.setattr(runner.common, 'study', lambda name: root / name)
        monkeypatch.setattr(runner.common, 'historical_unknowns', lambda: set())
        original_provider = rt.provider
        def provider(folder, calls, tokens, **kwargs):
            result = original_provider(folder, calls, tokens, **kwargs)
            def unknown(request):
                result.calls += 1
                result.unknown_reserved_tokens = 100
                result.receipts.append({'status': 'UNKNOWN', 'request_hash': digest(result.prepare(request)[0])})
                save(folder / 'api.json', {'calls': result.calls, 'used_tokens': 0,
                    'unknown_reserved_tokens': 100, 'receipts': result.receipts})
                raise ValueError('Unknown dispatched response; offline transport fixture')
            result.generate = unknown
            return result
        rt.provider = provider
        monkeypatch.setattr(runner.common, 'runtime', lambda: rt)
        settings = arguments()
        out = runner.prepare(settings)
        runner.run(settings)
        result = read(out / 'RESULTS.json')
        assert result['denominator'] == 3
        assert result['quality']['fixed_two'] is None and result['quality']['recursive'] is None
        assert result['physical_accounting']['physical_calls'] == 1
        assert result['physical_accounting']['unknown'] == 1
        assert read(out / 'QUEUE_STOPPED.json')['stop']
        assert len(rt.created) == 1
        assert not result['recursive_unique_conditional_task_success']


def test_native_prefix_mismatch_stops_before_any_model_and_keeps_all_arms(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='matched_cont_') as temporary:
        root = Path(temporary)
        rt, _, _ = fixture_source(root)
        monkeypatch.setattr(runner.common, 'study', lambda name: root / name)
        monkeypatch.setattr(runner.common, 'historical_unknowns', lambda: set())
        settings = arguments()
        out = runner.prepare(settings)
        actual_environment = rt.environment
        def mismatched(task):
            env = actual_environment(task)
            original = env.execute
            def execute(changes=None):
                result = original(changes)
                result['public_diagnostics'] = {'changed': True}
                return result
            env.execute = execute
            return env
        rt.environment = mismatched
        monkeypatch.setattr(runner.common, 'runtime', lambda: rt)
        runner.run(settings)
        result = read(out / 'RESULTS.json')
        assert result['denominator'] == 3 and all(value is None for value in result['quality'].values())
        assert result['new_logical_cost']['model_calls'] == 0
        assert all(provider.calls == 0 for provider in rt.created)
        assert read(out / 'continuation/seed/REPORT.json')['setup_error']['type'] == 'ValueError'
