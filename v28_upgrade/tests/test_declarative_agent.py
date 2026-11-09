"""Offline execution/inheritance checks, not evidence of empirical RSI utility."""
import ast
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import pytest

from v28_rsi.capability_agent import compare_reports, compare_update_procedures
from v28_rsi.core import digest
from v28_rsi.declarative_agent import (
    DeclarativeEpisode, DeclarativeEvolution, DeclarativeMemory, event_packet,
    fork_declarative,
)
from v28_rsi.declarative_policy import DeclarativePolicy, editable_schema
from v28_rsi.procedural_memory import read
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.program_runtime import ImprovementProgram


U1 = 'Require a recorded contrast before proposing a method.'
U2 = 'Require the next updater to preserve an observed prediction contrast.'
READER = 'Acquire the documented distinguishing observation.'
SUMMARY = {
    'failure_pattern': 'An observed evidence discrimination was omitted',
    'method_change': 'Acquire a documented distinguishing observation',
    'applicability': 'Offline synthetic mechanics only',
    'limitations': 'No benchmark or generalization claim',
}
ACTION = {'requestor': 'user', 'name': 'fixture_action', 'arguments': {}}
QUERY = {'requestor': 'user', 'name': 'inspect', 'arguments': {}}


@pytest.fixture
def tmp_path():
    # Match the existing suite's workspace-local temporary storage in restricted Windows runs.
    root = Path(__file__).resolve().parents[1] / 'studies'
    with tempfile.TemporaryDirectory(prefix='unit_declarative_', dir=root) as folder:
        path = Path(folder).resolve()
        assert path.is_relative_to(root.resolve())
        yield path


def feedback():
    return event_packet([{
        'stage': 'fixture_observed_discrepancy',
        'prediction': 'The available evidence was sufficient',
        'observation': 'A distinguishing observation was not acquired',
    }], quality={'success': False, 'loss': 1, 'metric': 'fixture'})


def update(target, updates, packet=None):
    packet = feedback() if packet is None else packet
    return {
        'target': target, 'updates': updates,
        'defect': 'A concrete observed evidence-use discrepancy',
        'evidence_refs': [packet['events'][0]['record_hash']],
        'expected_effect': 'Acquire an actual distinguishing observation',
        'experience': copy.deepcopy(SUMMARY),
    }


class Environment:
    public_instructions = {'goal': 'Synthetic offline integration fixture'}

    def __init__(self):
        self.executions, self.queries = [], []

    def replay_specification(self):
        return {'max_changes': 1,
                'tools': [{'name': 'fixture_action', 'requestor': 'user', 'parameters': {}}],
                'read_only_tools': [{'name': 'inspect', 'requestor': 'user', 'parameters': {}}]}

    def execute(self, changes=()):
        changes = copy.deepcopy(list(changes or []))
        self.executions.append(changes)
        success = changes == [ACTION]
        return {'success': success, 'absolute_error': int(not success), 'errors': [],
                'interventions_executed': changes,
                'tool_results': [{'mutating': True} for _ in changes],
                'public_diagnostics': {'state': 'done' if success else 'initial'}}

    def diagnose(self, name, arguments, requestor):
        self.queries.append((name, copy.deepcopy(arguments), requestor))
        assert name == 'inspect'
        return {'fixture_observation': 'A real documented observation occurred'}


class Provider:
    """Metered deterministic responses; no network client exists in this fixture."""
    def __init__(self, tokens=20000, learning_reply=None):
        self.calls = self.used_tokens = 0
        self.requests = []
        self.config = SimpleNamespace(max_total_tokens=tokens)
        self.learning_reply = learning_reply

    def generate(self, request):
        self.calls += 1
        self.used_tokens += 100
        self.requests.append(copy.deepcopy(request))
        system = request['messages'][0]['content']
        payload = json.loads(request['messages'][1]['content'])
        if system.startswith(('Improve one task capability', 'Improve this updater policy')):
            if self.learning_reply is not None:
                return self.learning_reply(system, payload)
            if system.startswith('Improve this updater policy'):
                guidance = U2 if U1 in system else U1
                return update('updater', {'guidance': guidance}, payload['observed_process'])
            if U1 in system:
                return update('reader', {'guidance': READER, 'query_limit': 1},
                              payload['observed_process'])
            return {'updates': {}, 'reason': 'The fixed updater declines in this mechanics fixture'}
        if 'Select up to ' in system:
            return {'queries': [copy.deepcopy(QUERY)] if READER in system else [],
                    'reason': 'A deterministic evidence route'}
        if 'Analyze causal dependencies' in system:
            return {'hypotheses': [], 'relations': []}
        if 'Compare the causal explanations' in system:
            return {'priorities': [], 'unsupported_claims': []}
        if 'Propose one ordered executable repair experiment' in system:
            return {'changes': [copy.deepcopy(ACTION)] if payload['reader'].get('readings') else [],
                    'reason': 'Use the actually acquired fixture observation'}
        raise AssertionError('Unexpected request in an offline-only integration test: ' + system[:100])


def episode(policy=None, *, key='training-source', split='train', within=True,
            recursive=True, provider=None, calls=32, namespace='unit-declarative'):
    policy = DeclarativePolicy.seed() if policy is None else policy
    engine = ProgramAgent(provider or Provider(), phase='repair', env=Environment(),
                          max_calls=calls, max_replays=16, max_queries=8)
    return DeclarativeEpisode(engine, policy, task_key=key, split=split,
                              namespace=namespace, within=within, recursive=recursive)


def policy_registry_factory(source):
    """Retain generation-branch manifests when its descendant reaches task_factory."""
    branches = [source]

    def factory(current, bundle, limits, label):
        policy = None
        for branch in reversed(branches):
            try:
                policy = branch.policy_for(bundle)
                break
            except KeyError:
                continue
        assert policy is not None, 'Every executed bundle must have an actual policy manifest'
        provider = Provider(tokens=current.engine.logical_tokens + limits['tokens'])
        result = fork_declarative(current, policy, provider, limits=limits, env=Environment())
        branches.append(result)
        return result

    return factory, branches


def role_pair(parent, child, key='validation-a', split='development_validation'):
    old = episode(parent, key=key, split=split, within=False, calls=8)
    new = episode(child, key=key, split=split, within=False, calls=8)
    old.run_round()
    new.run_round()
    return compare_reports(old.report(), new.report(), parent.compile(), child.compile()), old, new


def updater_pair(parent, child, key):
    registry = []

    def generation(bundle):
        selected = parent if bundle.hash == parent.compile().hash else child
        branch = episode(selected, calls=8)
        registry.append(branch)
        return branch

    def task(bundle):
        for branch in reversed(registry):
            try:
                selected = branch.policy_for(bundle)
                break
            except KeyError:
                continue
        else:
            raise AssertionError('A generated descendant lost its declarative manifest')
        return episode(selected, key=key, split='development_validation', within=False, calls=8)

    return compare_update_procedures(parent.compile(), child.compile(), generation, task, feedback())


def test_real_successor_updater_survives_task_update_and_next_meta_update():
    current = episode()
    successor, raw = current.propose(feedback(), meta=True)
    assert successor is not None and 'source' not in raw
    assert current.policy_for(successor).export()['updater']['guidance'] == U1
    before = ImprovementProgram(current.bundle.modifier)
    after = ImprovementProgram(successor.modifier)
    assert all(before.function_hash(f) != after.function_hash(f) for f in ('improve', 'revise'))

    factory, branches = policy_registry_factory(current)
    trial = current.test_modifier(successor, factory, observed_process=feedback())
    assert trial['accepted'] and trial['recursive_utility_demonstrated']
    assert trial['successor_modifier_executed'] and trial['generated_new_method']
    assert trial['descendant_trial']['changed_executed_roles'] == ['reader']
    assert current.policy.export()['updater']['guidance'] == U1
    assert current.policy.compile().hash == current.bundle.hash == successor.hash
    assert current.report()['cost'] == {'model_calls': 11, 'tokens': 1100, 'replays': 2, 'queries': 1}
    assert any(b.policy.export()['roles']['reader']['guidance'] == READER for b in branches)

    # A successful descendant does not stop independently budgeted between-task learning.
    start = len(current.engine.provider.requests)
    task_child, _ = current.propose(feedback(), between_tasks=True)
    next_updater, _ = current.propose(feedback(), meta=True, between_tasks=True)
    assert task_child is not None and next_updater is not None
    assert current.policy_for(task_child).export()['roles']['reader']['guidance'] == READER
    assert current.policy_for(next_updater).export()['updater']['guidance'] == U2
    requests = current.engine.provider.requests[start:]
    assert len(requests) == 2 and all(U1 in r['messages'][0]['content'] for r in requests)
    for request in requests:
        payload = json.loads(request['messages'][1]['content'])
        assert payload['policy'] == current.policy.export()
        assert payload['editable_schema'] == editable_schema()
    origin = current.proposal_origin(task_child)
    assert origin['learning_procedure_hash'] == ImprovementProgram(successor.modifier).hash
    assert origin['learning_function'] == 'improve'
    assert origin['learning_cost'] == {'model_calls': 1, 'tokens': 100, 'replays': 0, 'queries': 0}
    assert current.report()['cost']['model_calls'] == 13


def test_role_prompt_and_typed_limit_are_visible_to_existing_execution_audit():
    parent = DeclarativePolicy.seed()
    child = parent.apply(update('reader', {'guidance': READER, 'query_limit': 1}))
    trial, old, new = role_pair(parent, child)
    assert trial['accepted'] and trial['changed_executed_roles'] == ['reader']
    assert trial['cost']['old']['model_calls'] == trial['cost']['new']['model_calls'] == 4
    assert old.engine.diagnostic_queries == 0 and new.engine.diagnostic_queries == 1
    assert not old.report()['quality']['success'] and new.report()['quality']['success']
    execution = next(r for r in new.report()['records']
                     if r.get('stage') == 'capability_execution' and r.get('role') == 'reader')
    assert execution['program_hash'] == ImprovementProgram(child.compile().reader).hash
    assert execution['function_hash'] == ImprovementProgram(child.compile().reader).function_hash('improve')
    assert READER in new.engine.provider.requests[0]['messages'][0]['content']


def test_unknown_evidence_reference_is_rejected_after_one_accounted_call():
    def reply(system, payload):
        raw = update('reader', {'guidance': READER}, payload['observed_process'])
        raw['evidence_refs'] = ['not-an-observed-event']
        return raw

    current = episode(provider=Provider(learning_reply=reply))
    candidate, raw = current.propose(feedback())
    assert candidate is None and 'absent from its actual feedback' in raw['rejection']
    assert current.candidate_policies == {}
    assert current.report()['cost'] == {'model_calls': 1, 'tokens': 100, 'replays': 0, 'queries': 0}
    assert any(r.get('stage') == 'capability_candidate_rejected' for r in current.report()['records'])


@pytest.mark.parametrize('meta', [False, True])
@pytest.mark.parametrize('within', [False, True])
def test_frozen_test_cannot_propose_updates_even_with_between_task_override(meta, within):
    current = episode(split='test', within=within)
    with pytest.raises(ValueError, match='test policies cannot learn'):
        current.propose(feedback(), meta=meta, between_tasks=True)
    if within:
        with pytest.raises(ValueError, match='test policies cannot learn'):
            current.propose(feedback(), meta=meta)
    assert current.engine.calls == 0 and current.engine.provider.requests == []
    assert current.candidate_policies == {}


def test_model_supplied_source_is_rejected_and_never_executed():
    dangerous_source = 'def improve(ctx, api):\n    return api.diagnose({"name":"injected"})\n'
    provider = Provider(learning_reply=lambda system, payload: {
        'updates': {}, 'source': dangerous_source, 'reason': 'This must not become an executable candidate'})
    current = episode(provider=provider)
    candidate, raw = current.propose(feedback())
    assert candidate is None and 'only declarative data' in raw['rejection']
    assert not current.engine.env.queries and current.engine.replays == 0
    assert dangerous_source not in current.engine.programs.values()
    assert not any(r.get('stage') == 'capability_candidate_generated' for r in current.report()['records'])


def test_python_like_guidance_remains_literal_through_program_agent():
    malicious = "'); api.diagnose({'name':'injected'}); import os; #"
    child = DeclarativePolicy.seed().apply(update('reader', {'guidance': malicious}))
    current = episode(child)
    current.run_round()
    assert malicious in current.engine.provider.requests[0]['messages'][0]['content']
    assert current.engine.env.queries == [] and current.engine.diagnostic_queries == 0
    assert all(changes == [] for changes in current.engine.env.executions)
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom))
                   for source in current.bundle.sources().values() for n in ast.walk(ast.parse(source)))


def test_learning_origin_binds_actual_policy_feedback_and_paid_request():
    current = episode()
    candidate, raw = current.propose(feedback(), meta=True, between_tasks=True)
    origin = current.proposal_origin(candidate)
    execution = next(r for r in current.report()['records'] if r.get('stage') == 'capability_execution')
    assert origin['execution_record_hash'] == digest(execution)
    assert origin['initial_bundle'] == current.initial_bundle_hash
    assert origin['candidate_bundle'] == candidate.hash
    assert origin['parent_policy'] == current.policy.policy_hash
    assert origin['candidate_policy'] == current.policy_for(candidate).policy_hash
    assert origin['raw_output_hash'] == digest(raw)
    assert origin['evolution_representation'] == 'validated_declarative_data'
    assert origin['split'] == 'train' and origin['task_key'] == current.task_key
    assert origin['learning_function'] == 'revise' and origin['between_tasks']
    assert origin['learning_cost'] == current.report()['cost']
    request = current.engine.provider.requests[0]
    payload = json.loads(request['messages'][1]['content'])
    assert current.task_key not in json.dumps(payload)
    assert payload['observed_process'] == feedback()


def test_recursive_policy_manifest_is_promoted_reopened_and_keeps_updating(tmp_path):
    seed = DeclarativePolicy.seed()
    memory = DeclarativeMemory(tmp_path / 'memory', 'unit-declarative')
    memory.initialize(seed)
    evolution = DeclarativeEvolution(seed, memory, within=False)
    training = evolution.begin(episode().engine, task_key='training-source', split='train',
                               namespace='unit-declarative')
    successor, _ = evolution.propose_between_tasks(training, feedback(), meta=True)
    successor_policy = training.policy_for(successor)
    trials = [updater_pair(seed, successor_policy, key) for key in ('meta-a', 'meta-b')]
    assert all(t['accepted'] and t['recursive_utility_demonstrated'] for t in trials)
    plan = evolution.declare_transfer(training, successor, ['meta-a', 'meta-b'], trials[0]['limits'])
    memory.store.promote_modifier(plan, trials)
    evolution.finish_training(training)
    evolution.finish_training(training)
    frozen = memory.store.freeze()

    reopened = DeclarativeMemory(tmp_path / 'memory', 'unit-declarative')
    inherited = reopened.checkout(frozen)
    assert inherited.export() == successor_policy.export()
    assert inherited.compile().hash == frozen['bundle_hash']
    manifest = read(reopened.store.root / 'policy_objects' / (frozen['bundle_hash'] + '.json'))
    assert manifest['policy'] == inherited.export()
    assert manifest['policy_hash'] == inherited.policy_hash
    assert manifest['compiled_bundle_hash'] == inherited.compile().hash
    later = episode(inherited, key='next-training-source')
    task_child, _ = later.propose(feedback())
    next_modifier, _ = later.propose(feedback(), meta=True)
    assert later.policy_for(task_child).export()['roles']['reader']['guidance'] == READER
    assert later.policy_for(next_modifier).export()['updater']['guidance'] == U2
    assert all(U1 in r['messages'][0]['content'] for r in later.engine.provider.requests)
    costs = reopened.store.cost_ledger()
    assert costs['training_episodes']['model_calls'] == 1
    assert costs['cross_task_validation']['model_calls'] == 20
    assert costs['total_learning']['model_calls'] == 21
    assert costs['total_learning']['tokens'] == 2100


def test_frozen_memory_ignores_future_policy_promotions_and_experience(tmp_path):
    seed = DeclarativePolicy.seed()
    child = seed.apply(update('reader', {'guidance': READER, 'query_limit': 1}))
    memory = DeclarativeMemory(tmp_path / 'memory', 'unit-declarative')
    memory.initialize(seed)
    negative, _, _ = role_pair(seed, seed, key='past-training', split='train')
    past = memory.store.record_trial(negative, producer_split='train', method_summary=SUMMARY)
    frozen = memory.store.freeze()
    frozen_view = memory.store.learning_view(frozen=frozen)
    memory.retain_policy(child)
    trials = [role_pair(seed, child, key)[0] for key in ('role-a', 'role-b')]
    plan = memory.store.declare_validation(child.compile(), parent_hash=seed.compile().hash,
        support_tasks=['new-training'], validation_tasks=['role-a', 'role-b'], budget=trials[0]['limits'])
    memory.store.promote(plan, trials)
    future_summary = dict(SUMMARY, method_change='A later experience unavailable to the frozen test')
    future_trial = dict(negative, task_key='future-training')
    memory.store.record_trial(future_trial, producer_split='train', method_summary=future_summary)
    assert memory.checkout().policy_hash == child.policy_hash
    assert memory.checkout(frozen).policy_hash == seed.policy_hash
    assert memory.store.learning_view(frozen=frozen) == frozen_view
    assert frozen['experience_hashes'] == [past]
    assert len(memory.store.learning_view()) == 2

    stream = DeclarativeEvolution(seed, memory)
    test = stream.begin(episode().engine, task_key='held-out-test', split='test',
                        namespace='unit-declarative', frozen_memory=frozen)
    assert test.policy.policy_hash == seed.policy_hash
    with pytest.raises(ValueError, match='test policies cannot learn'):
        stream.propose_between_tasks(test, feedback(), meta=True)
    with pytest.raises(ValueError, match='Test outcomes cannot update'):
        stream.retain_experience(test, dict(negative, split='test'), SUMMARY)
    assert test.engine.calls == 0


@pytest.mark.parametrize('field', ['policy_hash', 'compiled_bundle_hash'])
def test_persisted_policy_compiler_manifest_tampering_is_rejected(tmp_path, field):
    memory = DeclarativeMemory(tmp_path / 'memory', 'unit-declarative')
    memory.initialize(DeclarativePolicy.seed())
    frozen = memory.store.freeze()
    path = memory.store.root / 'policy_objects' / (frozen['bundle_hash'] + '.json')
    manifest = read(path)
    manifest[field] = '0' * 64
    path.write_text(json.dumps(manifest), encoding='utf-8')
    with pytest.raises(ValueError, match='policy/compiler identity mismatch'):
        memory.checkout(frozen)


def test_controller_freeze_namespace_and_disabled_cross_task_boundaries(tmp_path):
    seed = DeclarativePolicy.seed()
    memory = DeclarativeMemory(tmp_path / 'memory', 'unit-declarative')
    memory.initialize(seed)
    with pytest.raises(ValueError, match='requires a policy memory'):
        DeclarativeEvolution(seed)
    stream = DeclarativeEvolution(seed, memory)
    with pytest.raises(ValueError, match='Freeze memory'):
        stream.begin(episode().engine, task_key='test', split='test', namespace='unit-declarative')
    with pytest.raises(ValueError, match='Separate memory namespaces'):
        stream.begin(episode().engine, task_key='train', split='train', namespace='another-domain')
    wrong = episode(namespace='another-domain')
    with pytest.raises(ValueError, match='Wrong learning memory namespace'):
        stream.propose_between_tasks(wrong, feedback())
    assert wrong.engine.calls == 0

    local = DeclarativeEvolution(seed, within=False, cross_task=False)
    current = local.begin(episode().engine, task_key='local', split='train', namespace='unit-declarative')
    assert current.policy.policy_hash == seed.policy_hash
    candidate, result = local.propose_between_tasks(current, feedback(), meta=True)
    assert candidate is None and result['deferred'] and current.engine.calls == 0
    assert local.finish_training(current) is None
    assert local.retain_experience(current, {}, SUMMARY) is None
    with pytest.raises(ValueError, match='Transfer must originate from training'):
        local.declare_transfer(current, seed.compile(), ['a', 'b'], current.limits)


def test_controller_rejects_transfer_from_a_different_initial_policy(tmp_path):
    seed = DeclarativePolicy.seed()
    memory = DeclarativeMemory(tmp_path / 'memory', 'unit-declarative')
    memory.initialize(seed)
    inherited = seed.apply(update('updater', {'guidance': U1}), meta=True)
    training = episode(inherited)
    candidate, _ = training.propose(feedback(), between_tasks=True)
    stream = DeclarativeEvolution(seed, memory)
    with pytest.raises(ValueError, match='current inherited policy'):
        stream.declare_transfer(training, candidate, ['a', 'b'], training.limits)
