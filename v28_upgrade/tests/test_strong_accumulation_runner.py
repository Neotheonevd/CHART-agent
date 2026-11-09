"""Offline runner contracts only; scripted fixtures are not RSI results."""
import copy
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

import run_strong_accumulation as runner


def args(run='fixture', source='fresh'):
    return SimpleNamespace(run=run, source=source, stage='prepare', train_count=2,
        deadline=datetime.now(timezone.utc) + timedelta(hours=1), prepare_only=False)


def test_sum_costs_consumes_iterators_once():
    result = runner.sum_costs({'model_calls': 1, 'tokens': 10, 'replays': 2, 'queries': 3} for _ in range(2))
    assert result == {'model_calls': 2, 'tokens': 20, 'replays': 4, 'queries': 6}


def test_bounded_feedback_is_global_deterministic_and_does_not_mutate_history():
    events = [{'training_label': label, 'source_record_hash': str(index),
        'observed_event': {'stage': 'actual_model_proposal', 'response': {'reason': '真实观察' * 10000}}}
        for label in ('train0', 'train1_seed', 'train1_A') for index in range(18)]
    before = copy.deepcopy(events)
    packet = runner.bounded_feedback(events)
    assert packet == runner.bounded_feedback(events)
    assert len(json.dumps(packet, ensure_ascii=False).encode('utf-8')) <= 100000
    assert packet['feedback_bound']['truncated']
    assert {event['observed_event']['training_label'] for event in packet['events']} == {'train0', 'train1_seed', 'train1_A'}
    assert events == before


def test_host_selectors_do_not_enter_learning_feedback():
    raw = {'task_id': 'secret_fault', 'case_id': 'case', 'source_row': {'task_id': 'secret_fault'},
           'observation': 'Known case and secret_fault are host selectors', 'nested': [{'task_key': 'case', 'fact': 1}]}
    public = runner.public_feedback(raw, ('secret_fault', 'case'))
    assert 'secret_fault' not in json.dumps(public)
    assert set(public) == {'observation', 'nested'}
    assert public['nested'] == [{'fact': 1}]


class Actual:
    def __init__(self, status='COMPLETE'):
        self.status, self.receipts, self.calls = status, [], 0

    def prepare(self, request):
        return {'model': 'cpu-fixture', 'messages': request['messages']}, 100

    def generate(self, request):
        self.calls += 1
        self.receipts.append({'status': self.status, 'request_hash': runner.digest(self.prepare(request)[0])})
        if self.status == 'UNKNOWN':
            raise ValueError('A dispatched request has an unknown response')
        return {'updates': {}}


def test_unknown_stops_the_outer_bank_and_historical_body_is_not_dispatched():
    request = {'messages': [{'role': 'user', 'content': 'json'}]}
    actual, state = Actual('UNKNOWN'), {'stop': False}
    gate = runner.QueueProvider(actual, actual, state, set(), args().deadline)
    with pytest.raises(ValueError):
        gate.generate(request)
    assert state['stop'] and actual.calls == 1
    class Cached:
        def generate(self, request):
            raise AssertionError('The cache must not bypass a stopped whole queue')
    stopped = runner.QueueProvider(Cached(), Actual(), state, set(), args().deadline)
    with pytest.raises(runner.QueueStopped):
        stopped.generate(request)
    prior = Actual()
    unknown = {runner.digest(prior.prepare(request)[0])}
    historical = runner.QueueProvider(prior, prior, {'stop': False}, unknown, args().deadline)
    with pytest.raises(runner.QueueStopped):
        historical.generate(request)
    assert prior.calls == 0


def test_unknown_queue_stop_is_durable_across_separate_cli_stages(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='strong_runner_') as temporary:
        root = Path(temporary)
        monkeypatch.setattr(runner, 'historical_unknowns', lambda: set())
        factory = runner.Factory(root, args(), SimpleNamespace())
        runner.stop_queue(factory.state, 'historical_unknown_body_blocked')
        later = runner.Factory(root, args(), SimpleNamespace())
        assert later.state['stop']
        with pytest.raises(runner.QueueStopped):
            later.model(root / 'must_not_dispatch', runner.LEARNING_BUDGET)


def fixture_source(root, *, valid_validation=False):
    from test_strong_ledger_episode import Environment
    old, source = root / 'old', root / 'fresh'
    runner.save(old / 'cohort.json', {'rows': [{'dataset': 'repair', 'case_id': 'old', 'task_id': 'old_task'}]})
    rows, snapshots = [], {}
    for index in range(4):
        row = {'dataset': 'repair', 'case_id': 'fixture-' + str(index), 'task_id': 'HOST_FAULT_' + str(index)}
        rows.append(row)
        env = Environment()
        outcome = env.execute([])
        context = {'incumbent': {'proposal': {'changes': []}, 'outcome': outcome, 'proposal_id': 'initial'},
            'task_input': {'initial_diagnostics': outcome['public_diagnostics']}, 'trials': [], 'observations': []}
        path = source / 'repair' / row['case_id'] / 'INITIAL_CONTEXT.json'
        # Validation is deliberately invalid JSON: prepare, train and learn
        # must not try to decode it, only hash its bytes.
        if index >= 2 and not valid_validation:
            path.parent.mkdir(parents=True)
            path.write_text('VALIDATION_BODY_MUST_NOT_BE_READ', encoding='utf-8')
        else:
            runner.save(path, context)
        snapshots[path.relative_to(source).as_posix()] = runner.sha(path)
    runner.save(source / 'cohort.json', {'rows': rows})
    runner.save(source / 'protocol.json', {'args': {'exclude_cohort': ['old']}, 'scope': 'CPU fixture'})
    runner.save(source / 'SNAPSHOTS_FROZEN.json', snapshots)
    return source


def scripted_runtime():
    from test_strong_ledger_episode import Environment, Provider, COMPOSE_RULE, UPDATER_RULE, update
    from v28_rsi.program_agent import ProgramAgent
    from v28_rsi.program_runtime import ImprovementProgram
    from v28_rsi.strong_ledger_agent import StrongLedgerEpisode
    from v28_rsi.strong_ledger_policy import StrongLedgerPolicy
    from v28_rsi.paired_oracle import ResponseBank, BankProvider
    from v28_rsi.capability_agent import compare_reports
    created = []
    class JournalProvider(Provider):
        def __init__(self, folder, tokens):
            super().__init__(tokens=tokens)
            self.folder = folder
            self.config.journal_path = str(folder / 'api.json')
            self.receipts, self.unknown_reserved_tokens = [], 0

        def prepare(self, request):
            return {'model': 'CPU_ONLY', 'messages': request['messages']}, len(json.dumps(request['messages'], ensure_ascii=False).encode('utf-8')) + 6256

        def generate(self, request):
            _, reservation = self.prepare(request)
            if self.used_tokens + reservation > self.config.max_total_tokens:
                raise ValueError('Explicit un-dispatched fixture reservation overflow')
            system = request['messages'][0]['content']
            payload = json.loads(request['messages'][1]['content'])
            if system.startswith('Improve one task capability'):
                self.calls += 1
                self.used_tokens += 100
                self.requests.append(copy.deepcopy(request))
                if self.folder.name == 'recursive_child':
                    reference = payload['policy']['policy']['lessons']['repairer'][0]['id']
                    result = update(packet=payload['observed_process'])
                    result['updates'] = {'append_correction': {'corrects': reference,
                        'content': 'Use the documented exception only when contrary observations support it.',
                        'applicability': 'When actual paired evidence contradicts the prior assumption',
                        'limitations': 'Keep the original instruction outside this condition'}}
                else:
                    content = COMPOSE_RULE if self.folder.name == 'common_A' else 'Scoped ' + self.folder.name + ' procedural lesson'
                    result = update(content=content, packet=payload['observed_process'])
            elif system.startswith('Improve this updater policy'):
                self.calls += 1
                self.used_tokens += 100
                self.requests.append(copy.deepcopy(request))
                result = update('updater', UPDATER_RULE, payload['observed_process'])
            else:
                result = super().generate(request)
            self.receipts.append({'status': 'COMPLETE', 'request_hash': runner.digest(self.prepare(request)[0]),
                                  'usage': {'total_tokens': 100}, 'automatic_retry': False})
            runner.save(self.folder / 'api.json', {'calls': self.calls, 'used_tokens': self.used_tokens,
                'unknown_reserved_tokens': 0, 'receipts': self.receipts})
            return result
    def provider(folder, calls, tokens, **kwargs):
        result = JournalProvider(folder, tokens)
        created.append(result)
        return result
    def environment(task):
        result = Environment()
        result.stats = {}
        return result
    return SimpleNamespace(Policy=StrongLedgerPolicy, Episode=StrongLedgerEpisode, Agent=ProgramAgent,
        Program=ImprovementProgram, Bank=ResponseBank, BankProvider=BankProvider,
        environment=environment, provider=provider, load_config=lambda: None,
        compare=compare_reports, created=created)


def test_staged_real_executor_smoke_preserves_common_A_and_uses_real_U1(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='strong_runner_') as temporary:
        root = Path(temporary)
        source = fixture_source(root)
        monkeypatch.setattr(runner, 'study', lambda name: root / name)
        monkeypatch.setattr(runner, 'historical_unknowns', lambda: set())
        rt = scripted_runtime()
        monkeypatch.setattr(runner, 'runtime', lambda: rt)
        settings = args()
        out = runner.prepare(settings)
        protocol = runner.read(out / 'protocol.json')
        assert protocol['maximum_new_logical_calls'] == 239
        assert protocol['maximum_new_tokens'] == 9750000
        assert not rt.created
        runner.train(settings)
        training = runner.read(out / 'TRAINING_SUMMARY.json')
        assert training['denominator'] == training['measured'] == 3
        assert training['common_A_cost']['model_calls'] == 1
        common = runner.read(out / 'COMMON_TASK_POLICY.json')['policy']
        assert common['policy']['lessons']['repairer'], runner.read(out / 'COMMON_TASK_POLICY.json')['common_proposal']['raw']
        runner.learn(settings)
        lineage = runner.read(out / 'RECURSIVE_LINEAGE.json')
        assert lineage['updater_function_changed']
        assert lineage['actual_successor_modifier_invoked']
        assert lineage['successor_actually_generated_descendant']
        assert lineage['same_initial_task_methods']
        arms = runner.read(out / 'ARMS.json')
        assert arms['recursive']['policy']['policy']['lessons']['repairer'] == common['policy']['lessons']['repairer']
        assert arms['recursive']['policy']['policy']['corrections']['repairer']
        assert arms['fixed_two']['function_identity']['modifier'] == runner.function_identity(rt.Policy.from_dict(common), rt)['modifier']
        assert runner.read(out / 'LEARNING_SUMMARY.json')['fixed_two_cost']['model_calls'] == 2
        assert runner.read(out / 'LEARNING_SUMMARY.json')['recursive_cost']['model_calls'] == 2
        # No validation body was parsed during prepare/train/learn. The invalid
        # frozen bodies remain untouched; evaluation first requires review.
        splits = runner.read(out / 'SPLITS.json')
        for row in splits['validation']:
            path = source / 'repair' / row['case_id'] / 'INITIAL_CONTEXT.json'
            with pytest.raises(json.JSONDecodeError):
                runner.read(path)
        before = len(rt.created)
        with pytest.raises(FileNotFoundError):
            runner.evaluate(settings)
        assert len(rt.created) == before
        assert not (out / 'EVALUATION_STARTED.json').exists()


def test_full_staged_cpu_evaluation_keeps_frozen_candidates_and_all_costs(monkeypatch):
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='strong_runner_') as temporary:
        root = Path(temporary)
        fixture_source(root, valid_validation=True)
        monkeypatch.setattr(runner, 'study', lambda name: root / name)
        monkeypatch.setattr(runner, 'historical_unknowns', lambda: set())
        rt = scripted_runtime()
        monkeypatch.setattr(runner, 'runtime', lambda: rt)
        settings = args()
        out = runner.prepare(settings)
        runner.train(settings)
        runner.learn(settings)
        frozen_path = out / 'CANDIDATES_FROZEN.json'
        runner.save(out / 'CANDIDATE_REVIEW.json', {'approved': True, 'candidate_manifest_sha256': 'wrong'})
        before = len(rt.created)
        with pytest.raises(ValueError, match='exact frozen candidate manifest'):
            runner.evaluate(settings)
        assert len(rt.created) == before
        runner.save(out / 'CANDIDATE_REVIEW.json', {'approved': True, 'candidate_manifest_sha256': runner.sha(frozen_path)})
        runner.evaluate(settings)
        result = runner.read(out / 'RESULTS.json')
        assert result['denominator'] == result['measured_cases'] == 2
        assert len(result['cases']) == 2
        assert all(case['measured_arms'] == 3 for case in result['cases'])
        assert result['logical_cost']['model_calls'] <= 239
        assert result['logical_cost']['tokens'] > 0
        assert result['logical_cost']['tokens'] <= 9750000
        assert result['physical_accounting']['physical_calls'] < result['logical_cost']['model_calls']
        for relative, expected in runner.read(frozen_path).items():
            runner.verify_file(out / relative, expected)
        for relative, expected in runner.read(out / 'PREDICTIONS_FROZEN.json').items():
            runner.verify_file(out / relative, expected)
        assert runner.read(out / 'NEXT_ROUND_DEVELOPMENT_FEEDBACK.json')['source_prediction_manifest_sha256'] == runner.sha(out / 'PREDICTIONS_FROZEN.json')


def test_not_measured_results_retain_denominator_without_fake_quality():
    result = runner.skipped('recursive', runner.TASK_BUDGET, 'unknown_queue_stop')
    assert result['quality'] is None
    assert result['availability'] == 'not_measured'
    assert result['cost'] == dict.fromkeys(runner.COST_FIELDS, 0)


def test_started_stages_are_not_automatically_repeated():
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='strong_runner_') as temporary:
        root = Path(temporary)
        runner.begin(root, 'training', args())
        with pytest.raises(ValueError, match='never automatically repeated'):
            runner.begin(root, 'training', args())
