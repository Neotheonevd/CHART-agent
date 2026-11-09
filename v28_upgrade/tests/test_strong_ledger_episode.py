"""Offline strong-executor wiring checks; not evidence of empirical RSI gains."""
import copy
import json
from types import SimpleNamespace

import pytest

from v28_rsi.accumulating_policy import AccumulatingPolicy
from v28_rsi.capability_agent import compare_reports
from v28_rsi.core import V28Checkpoint, digest, original
from v28_rsi.declarative_agent import event_packet
from v28_rsi.ledger_prompt_overlay import TEMPLATE_IMPROVE_HASH
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram
from v28_rsi.strong_ledger_agent import StrongLedgerEpisode, fork_strong
from v28_rsi.strong_ledger_policy import StrongLedgerPolicy


COMPOSE_RULE = 'Retain complementary supported candidates when testing a joint repair.'
UPDATER_RULE = 'Check the actual distinguishing prediction before appending a method lesson.'


def action(name):
    return {'requestor': 'user', 'name': name, 'arguments': {}}


BASELINE, FIRST, SECOND, FRONTIER = [action(name) for name in (
    'known_baseline', 'partial_first', 'partial_second', 'recover_frontier')]


def seed():
    return StrongLedgerPolicy.seed(base=AccumulatingPolicy.seed())


def feedback():
    return event_packet([{'stage': 'actual_offline_discrepancy',
                          'observed_decision': 'An available complementary experiment was omitted'}])


def update(target='repairer', content=COMPOSE_RULE, packet=None):
    packet = feedback() if packet is None else packet
    return {'target': target, 'updates': {'append_guidance': {
        'content': content, 'applicability': 'When actual alternatives remain unresolved',
        'limitations': 'A proposal must still be tested under the ordinary resource ceilings'}},
        'defect': 'An actual process decision omitted a distinguishing experiment',
        'evidence_refs': [packet['events'][0]['record_hash']],
        'expected_effect': 'Execute a distinct supported experiment under the same budget',
        'experience': {'failure_pattern': 'Omitted supported experiment',
                       'method_change': 'Preserve an explicitly scoped method lesson',
                       'applicability': 'Offline synthetic mechanics only',
                       'limitations': 'No empirical improvement claim'}}


class Environment:
    """Public synthetic tools with no external task registry or hidden labels."""
    public_instructions = {'goal': 'Complete the synthetic documented recovery'}

    def __init__(self, mode='composition'):
        self.mode, self.executions, self.queries = mode, [], []

    def replay_specification(self):
        names = ('known_baseline', 'recover_frontier') if self.mode == 'frontier' else (
            'known_baseline', 'partial_first', 'partial_second')
        return {'max_changes': 10,
                'tools': [{'requestor': 'user', 'name': name,
                           'parameters': {'type': 'object', 'properties': {}}} for name in names],
                'read_only_tools': [{'requestor': 'user', 'name': 'inspect',
                                     'parameters': {'type': 'object', 'properties': {'index': {'type': 'integer'}}}}]}

    def execute(self, changes=()):
        changes = copy.deepcopy(list(changes or []))
        self.executions.append(changes)
        success = (FRONTIER in changes and BASELINE in changes) if self.mode == 'frontier' else (
            FIRST in changes and SECOND in changes)
        error = 0 if success else (1 if self.mode == 'frontier' or FIRST in changes or SECOND in changes else 2)
        return {'success': bool(success), 'absolute_error': error, 'errors': [],
                'interventions_executed': changes,
                'tool_results': [{'name': a['name'], 'requestor': a['requestor'],
                                  'mutating': True, 'result': 'A documented fixture action completed'} for a in changes],
                'public_diagnostics': {'state': 'recovered' if success else 'initial'}}

    def diagnose(self, name, arguments, requestor):
        assert name == 'inspect' and requestor == 'user'
        self.queries.append((name, copy.deepcopy(arguments), requestor))
        return {'text': 'A public fixture observation', 'index': arguments.get('index')}


class Provider:
    def __init__(self, *, mode='composition', tokens=20000, query_count=0):
        self.mode, self.query_count = mode, query_count
        self.calls = self.used_tokens = 0
        self.requests = []
        self.config = SimpleNamespace(max_total_tokens=tokens)

    def generate(self, request):
        self.calls += 1
        self.used_tokens += 100
        self.requests.append(copy.deepcopy(request))
        system = request['messages'][0]['content']
        payload = json.loads(request['messages'][1]['content'])
        if system.startswith('Improve one task capability'):
            return update(packet=payload['observed_process'])
        if system.startswith('Improve this updater policy'):
            return update('updater', UPDATER_RULE, payload['observed_process'])
        if 'Act as the repair Reader.' in system:
            return {'queries': [{'requestor': 'user', 'name': 'inspect', 'arguments': {'index': i}}
                                for i in range(self.query_count)], 'questions': []}
        if 'Act as the Repairer.' in system:
            if self.mode == 'frontier':
                plans = [[BASELINE]]
            else:
                plans = [[FIRST], [SECOND]] if COMPOSE_RULE in system else [[FIRST]]
            return {'candidates': [{'changes': copy.deepcopy(plan), 'reason': 'A public fixture hypothesis'}
                                   for plan in plans]}
        raise AssertionError('Unexpected model request in an offline-only fixture: ' + system[:100])


def engine(*, mode='composition', calls=16, replays=24, queries=16, provider=None):
    env = Environment(mode)
    initial = {'changes': [copy.deepcopy(BASELINE)], 'outcome': env.execute([BASELINE])}
    result = ProgramAgent(provider or Provider(mode=mode), phase='repair', env=env, initial=initial,
                          max_calls=calls, max_replays=replays, max_queries=queries)
    # This is a real fixture prefix receipt; cached incumbent reads must not spend new replays.
    result.trials = [copy.deepcopy(result.incumbent)]
    return result


def episode(policy=None, *, mode='composition', key='offline-training', split='train',
            within=True, recursive=True, provider=None, calls=16, replays=24, queries=16):
    return StrongLedgerEpisode(engine(mode=mode, calls=calls, replays=replays, queries=queries, provider=provider),
        seed() if policy is None else policy, task_key=key, split=split, namespace='offline-strong',
        within=within, recursive=recursive)


def executions(report):
    return [r for r in report['records'] if r.get('stage') == 'capability_execution']


def test_empty_overlay_and_envelope_are_bound_to_the_original_task_function():
    policy = seed()
    assert policy.export()['version'] == 4
    bundle = policy.compile()
    assert bundle.judger == bundle.repairer
    task = ImprovementProgram(bundle.repairer)
    assert task.function_hash('improve') == TEMPLATE_IMPROVE_HASH
    assert not any('replace(' in line for line in task.source.splitlines())
    current = episode(policy)
    assert current.initial_bundle_hash == current.bundle.hash == bundle.hash
    assert current.engine.seed.source == current.engine.u.source == task.source
    assert current.engine.frontier_repair and current.engine.host_paired_revisions
    report = current.report()
    assert report['policy_hash'] == policy.policy_hash
    assert report['policy_compiled_bundle_hash'] == report['initial_bundle'] == report['executed_bundle'] == bundle.hash


def test_two_real_plateau_checkpoints_trigger_frontier_and_zero_call_early_success():
    current = episode(mode='frontier')
    current.run(maximum=20)
    report = current.report()
    checkpoints = [r for r in report['records'] if r.get('stage') == 'method_checkpoint']
    frontiers = [r for r in report['records'] if r.get('stage') == 'public_action_frontier']
    assert len(checkpoints) == 3 and len(frontiers) == 1
    assert all(r['best_error_before'] == r['best_error_after'] == 1 for r in checkpoints[:2])
    assert checkpoints[-1]['actual_success'] and checkpoints[-1]['model_calls'] == 0
    assert report['cost']['model_calls'] == 4 and report['cost']['replays'] == 1
    assert len(current.engine.provider.requests) == 4 and current.engine.incumbent['outcome']['success']
    assert any(FRONTIER in plan for plan in current.engine.env.executions)
    markers = executions(report)
    assert len(markers) == 3 and [r['cost']['model_calls'] for r in markers] == [2, 2, 0]
    assert all(r['role'] == 'repairer' for r in markers)
    actual = current.process_feedback(maximum=24)
    assert any(e['observed_event'].get('stage') == 'public_action_frontier' for e in actual['events'])
    assert any(e['observed_event'].get('stage') == 'method_checkpoint' for e in actual['events'])
    calls = current.engine.calls
    current.run_round()
    assert current.engine.calls == calls and len(executions(current.report())) == 3


def test_original_composition_executes_a_successful_joint_plan_under_two_model_calls():
    policy = seed().apply(update())
    current = episode(policy)
    execution_count = len(current.engine.env.executions)
    receipt = current.run_round()
    report = current.report()
    actual = [r['receipt'] for r in report['records'] if r.get('stage') == 'actual_evaluation']
    assert receipt['outcome']['success'] and report['quality']['success']
    assert len(current.engine.provider.requests) == report['cost']['model_calls'] == 2
    assert 3 <= report['cost']['replays'] <= 6
    assert report['cost']['replays'] == len(actual) == len(current.engine.env.executions) - execution_count
    assert any(FIRST in r['proposal']['changes'] and SECOND in r['proposal']['changes'] for r in actual)
    assert sum(r['outcome']['success'] for r in actual) == 1
    assert not any(r.get('stage') == 'public_action_frontier' for r in report['records'])
    assert COMPOSE_RULE in current.engine.provider.requests[-1]['messages'][0]['content']
    task = ImprovementProgram(policy.compile().repairer)
    marker = executions(report)[0]
    assert marker['program_hash'] == task.hash and marker['function_hash'] == task.function_hash('improve')
    assert marker['bundle_hash'] == policy.compile().hash
    assert marker['cost'] == report['cost']
    invocation = next(r for r in report['records'] if r.get('stage') == 'program_execution')
    assert invocation['program_hash'] == marker['program_hash'] and invocation['function_hash'] == marker['function_hash']
    assert current.engine.programs[task.hash] == task.source
    assert [r['role'] for r in executions(report)] == ['repairer']


def test_fixed_query_cap_is_four_and_reader_decision_reaches_real_feedback():
    current = episode(provider=Provider(query_count=6))
    current.run_round()
    assert current.report()['cost']['model_calls'] == 2
    assert len(current.engine.env.queries) == current.report()['cost']['queries'] == 4
    decisions = [e['observed_event'] for e in current.process_feedback(maximum=24)['events']
                 if e['observed_event'].get('stage') == 'actual_model_proposal']
    assert len(decisions) == 2
    assert any('queries' in row['response'] for row in decisions)
    assert any('candidates' in row['response'] for row in decisions)


def test_matched_states_compare_actual_task_execution_and_not_unused_role_markers():
    parent = seed()
    child = parent.apply(update())
    old = episode(parent, key='same-checkpoint', split='development_validation', within=False)
    new = episode(child, key='same-checkpoint', split='development_validation', within=False)
    assert old.start_state_hash == new.start_state_hash
    old.run_round()
    new.run_round()
    result = compare_reports(old.report(), new.report(), parent.compile(), child.compile())
    assert result['accepted'] and result['changed_executed_roles'] == ['repairer']
    assert result['identical_request_responses_coupled']
    assert result['cost']['old']['model_calls'] == result['cost']['new']['model_calls'] == 2
    assert new.report()['quality']['success'] and not old.report()['quality']['success']
    assert not any(r['role'] in {'reader', 'relations', 'judger'} for r in executions(new.report()))


def test_external_data_update_uses_strong_candidate_hash_origin_and_fork_install():
    current = episode()
    candidate, raw = current.propose(feedback(), between_tasks=True)
    child_policy = current.policy_for(candidate)
    assert candidate.hash == child_policy.compile().hash
    assert candidate.repairer != current.bundle.repairer and raw['updates']['append_guidance']['content'] == COMPOSE_RULE
    origin = current.proposal_origin(candidate)
    assert origin['initial_bundle'] == current.initial_bundle_hash
    assert origin['candidate_bundle'] == candidate.hash and origin['candidate_policy'] == child_policy.policy_hash
    assert origin['raw_output_hash'] == digest(raw) and origin['learning_cost']['model_calls'] == 1

    def factory(source, bundle, limits, label):
        provider = Provider(tokens=source.engine.logical_tokens + limits['tokens'])
        return fork_strong(source, source.policy_for(bundle), provider, limits=limits, env=Environment())

    trial = current.test_candidate(candidate, factory)
    assert trial['accepted'] and current.bundle.hash == candidate.hash
    assert current.policy.policy_hash == child_policy.policy_hash
    assert current.report()['policy_compiled_bundle_hash'] == current.policy.compile().hash
    assert current.report()['cost']['model_calls'] == 5  # proposal plus two two-call branches
    assert current.report()['quality']['success']


def test_policy_schema_rejects_finite_fields_the_strong_template_does_not_consume():
    policy = seed()
    for role in ('reader', 'relations', 'judger', 'repairer'):
        assert set(policy.editable_schema()[role]) <= {'append_guidance', 'append_correction'}
    for fields in ({'query_limit': 1}, {'read_limit': 1}, {'recipe': 'evidence_contrast'},
                   {'search_mode': 'single_contrast'}):
        raw = update('reader')
        raw['updates'] = fields
        with pytest.raises(ValueError, match='Only actual strong-task'):
            policy.apply(raw)


def test_unknown_request_records_its_cost_and_blocks_utility_credit():
    class UnknownProvider(Provider):
        blocked_unknown = False

        def generate(self, request):
            self.calls += 1
            self.used_tokens += 100
            self.blocked_unknown = True
            raise RuntimeError('Synthetic UNKNOWN; no retry')

    current = episode(provider=UnknownProvider())
    with pytest.raises(RuntimeError, match='UNKNOWN'):
        current.run_round()
    report = current.report()
    assert report['availability'] == 'unknown_request'
    assert report['cost']['model_calls'] == 1 and report['cost']['tokens'] == 100
    assert executions(report)[0]['error_type'] == 'RuntimeError'
    assert executions(report)[0]['cost'] == report['cost']
    assert not report['quality']['success']


def test_frozen_test_episode_cannot_learn_from_its_own_outcomes():
    current = episode(split='test', within=False)
    with pytest.raises(ValueError, match='test policies cannot learn'):
        current.propose(feedback(), between_tasks=True)
    assert current.engine.calls == 0


def test_diagnosis_marks_the_actual_judger_and_preserves_original_v28_sources():
    history = [{'name': 'Agent', 'content': 'The visible synthetic action was recorded.'}]
    cards = [{'id': 'visible-card', 'agent': 'Agent', 'recorded_speaker': 'Agent',
              'speaker_conflict': False, 'step': 0, 'source_total_chars': len(history[0]['content']),
              'source_windows': [{'offset': 0, 'content': history[0]['content']}], 'explanations': []}]
    checkpoint = V28Checkpoint('offline-source', original.make_request('offline-source', {
        'task': 'Inspect a visible synthetic commitment', 'event_cards': cards, 'evidence': [],
        'source_observations': [], 'reference_task_answer': None}))
    checkpoint.register_history(history)

    class DiagnosisProvider(Provider):
        def generate(self, request):
            self.calls += 1
            self.used_tokens += 100
            self.requests.append(copy.deepcopy(request))
            system = request['messages'][0]['content']
            if 'Act as the Reader for original CoREx v28.' in system:
                return {'read_steps': [0], 'questions': ['What does the actual visible action support?']}
            if 'Act as the Judger for original CoREx v28.' in system:
                return {'patch': None, 'reason': 'No grounded alternative is established'}
            raise AssertionError('An unchanged source proposal requires no extra model request')

    before = checkpoint.legacy_request()
    model = DiagnosisProvider()
    diagnosis = ProgramAgent(model, phase='diagnosis', checkpoint=checkpoint, history=history,
        decision={'agent': 'Agent', 'step': 0, 'selected_candidate_id': 'visible-card',
                  'reason': 'Visible commitment'}, max_calls=8, max_replays=0, max_queries=0)
    current = StrongLedgerEpisode(diagnosis, seed(), task_key='offline-source', split='train',
                                  namespace='offline-strong')
    current.run_round()
    report = current.report()
    assert not executions(report)[0].get('error')
    assert [r['role'] for r in executions(report)] == ['judger']
    assert report['cost']['model_calls'] == 2 and report['cost']['replays'] == 0
    task = ImprovementProgram(current.policy.compile().judger)
    assert executions(report)[0]['function_hash'] == task.function_hash('improve')
    assert current.engine.checkpoint.legacy_request() == before
    assert current.engine.checkpoint.legacy_request()['messages'][0]['content'] == original.SYSTEM
    assert not current.engine.frontier_repair
    assert not current.engine.context()['process_summary']['attribution_gold_observed']
