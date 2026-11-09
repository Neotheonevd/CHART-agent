"""Offline mechanics only: actual dispatch and inheritance, no empirical gains."""
import copy
import json
from types import SimpleNamespace

import pytest

from v28_rsi.three_capabilities import ThreeCapabilityPolicy, ThreeCapabilityEpisode
from v28_rsi.program_runtime import ImprovementProgram
from v28_rsi.program_agent import ProgramAgent
from v28_rsi.declarative_agent import DeclarativeMemory, DeclarativeEvolution, event_packet


def change(policy, role, updates):
    return policy.apply({'target': role, 'updates': updates, 'defect': 'Observed missing comparison',
        'evidence_refs': ['fixture-ref'], 'expected_effect': 'Execute the missing step'})


class API:
    public_methods = {'ask', 'read', 'diagnose', 'diagnose_after', 'evaluate', 'budget'}

    def __init__(self, replies):
        self.replies, self.calls, self.reads, self.queries, self.plans = list(replies), [], [], [], []

    def ask(self, system, payload):
        self.calls.append((system, copy.deepcopy(payload)))
        return self.replies.pop(0)

    def budget(self):
        return {'model_calls': 20 - len(self.calls), 'replays': 8 - len(self.plans), 'diagnostic_queries': 8}

    def read(self, ids):
        self.reads.append(ids)
        return [{'id': x, 'original_text': 'fixture'} for x in ids]

    def diagnose(self, query):
        self.queries.append(query)
        return {'observed': True}

    def diagnose_after(self, query, proposal_id):
        self.queries.append({'query': query, 'proposal_id': proposal_id})
        return {'observed': True, 'scope': 'after_recorded_trial'}

    def evaluate(self, proposal):
        self.plans.append(proposal['changes'])
        return {'proposal_id': str(len(self.plans)), 'proposal': proposal,
                'outcome': {'success': len(self.plans) == 2, 'absolute_error': 2 - len(self.plans)}}


def run(policy, role, api, phase='repair'):
    return ImprovementProgram(getattr(policy.compile(), role)).run('improve',
        {'phase': phase, 'task_input': {}, 'role_results': {}, 'trials': [], 'incumbent': {}}, api)


def test_acquisition_successor_changes_actual_reads_and_preserves_other_roles():
    parent = ThreeCapabilityPolicy.seed()
    child = change(parent, 'reader', {'read_limit': 1, 'append_rules': ['If sources conflict, inspect the original.']})
    old, new = API([{'read_ids': ['a', 'a', 'b']}]), API([{'read_ids': ['a', 'a', 'b']}])
    run(parent, 'reader', old, 'diagnosis')
    run(child, 'reader', new, 'diagnosis')
    assert old.reads == [['a', 'b']] and new.reads == [['a']]
    assert child.compile().repairer == parent.compile().repairer
    grandchild = change(child, 'reader', {'query_limit': 1})
    assert grandchild.export()['capabilities']['reader']['rules'] == child.export()['capabilities']['reader']['rules']
    assert parent.export()['capabilities']['reader']['rules'] == []


def test_comparison_successor_executes_review_and_revision_with_real_draft():
    policy = change(ThreeCapabilityPolicy.seed(), 'judger', {'review_passes': 1})
    api = API([{'draft': 'a'}, {'counterexample': 'b'}, {'priorities': ['revised']}])
    result = run(policy, 'judger', api)
    assert len(api.calls) == 3
    assert api.calls[1][1]['draft'] == {'draft': 'a'}
    assert api.calls[2][1]['fallible_comparison'] == {'counterexample': 'b'}
    assert result == {'priorities': ['revised']}


def test_repair_successor_really_executes_two_candidates_and_passes_first_outcome():
    policy = change(ThreeCapabilityPolicy.seed(), 'repairer', {'candidate_limit': 2})
    api = API([{'changes': [{'name': 'a'}]}, {'changes': [{'name': 'b'}]}])
    result = run(policy, 'repairer', api)
    assert api.plans == [[{'name': 'a'}], [{'name': 'b'}]]
    assert api.calls[1][1]['current_search_receipts'][0]['outcome']['absolute_error'] == 1
    assert result['proposal_id'] == '2' and result['outcome']['success']


def test_duplicate_plans_not_replayed_and_order_is_preserved():
    policy = change(ThreeCapabilityPolicy.seed(), 'repairer', {'candidate_limit': 3})
    api = API([{'changes': [1, 2]}, {'changes': [1, 2]}, {'changes': [2, 1]}])
    run(policy, 'repairer', api)
    assert api.plans == [[1, 2], [2, 1]]


@pytest.mark.parametrize('role,updates', [('reader', {'read_limit': True}),
    ('repairer', {'candidate_limit': 99}), ('judger', {'source': 'exec(...)'}),
    ('reader', {'rules': []}), ('relations', {'review_passes': 1})])
def test_invalid_or_destructive_changes_rejected(role, updates):
    with pytest.raises(ValueError):
        change(ThreeCapabilityPolicy.seed(), role, updates)


class Environment:
    public_instructions = {'goal': 'Offline dispatch fixture'}
    def __init__(self): self.executions = []
    def replay_specification(self): return {'max_changes': 1, 'tools': [], 'read_only_tools': []}
    def execute(self, changes=()):
        self.executions.append(copy.deepcopy(changes))
        success = changes == [{'name': 'second'}]
        return {'success': success, 'absolute_error': int(not success), 'errors': [], 'public_diagnostics': {}}


class Provider:
    def __init__(self, learning=None):
        self.used_tokens = 0
        self.config = SimpleNamespace(max_total_tokens=100000)
        self.proposals = 0
        self.learning = learning
    def generate(self, request):
        self.used_tokens += 100
        system = request['messages'][0]['content']
        if system.startswith('Improve exactly one'):
            return copy.deepcopy(self.learning)
        if system.startswith('Select up to'): return {'queries': []}
        if system.startswith('Analyze causal'): return {'hypotheses': [], 'relations': []}
        if system.startswith('Compare the causal'): return {'priorities': []}
        if system.startswith('Propose one'):
            self.proposals += 1
            return {'changes': [{'name': 'first' if self.proposals == 1 else 'second'}]}
        raise AssertionError(system[:80])


def episode(policy, provider=None, split='train', calls=8):
    engine = ProgramAgent(provider or Provider(), phase='repair', env=Environment(),
        max_calls=calls, max_replays=4, max_queries=2)
    return ThreeCapabilityEpisode(engine, policy, task_key='offline-fixture', split=split, namespace='three-unit')


def test_actual_episode_uses_successor_and_does_not_execute_tested_child_twice():
    child = change(ThreeCapabilityPolicy.seed(), 'repairer', {'candidate_limit': 2})
    task = episode(child)
    result = task.run_round()
    evaluations = [r for r in task.engine.records if r.get('stage') == 'actual_evaluation']
    assert result['outcome']['success'] and len(evaluations) == 2
    assert task.engine.calls == 5 and task.engine.replays == 2
    assert task.report()['policy_hash'] == child.policy_hash


def test_actual_engine_budget_stops_search_without_expanding_limits():
    child = change(ThreeCapabilityPolicy.seed(), 'repairer', {'candidate_limit': 3})
    task = episode(child, calls=4)
    task.run_round()
    assert task.engine.calls == 4 and task.engine.replays == 1
    assert task.engine.max_calls == 4


def test_witnessed_proposal_is_candidate_only_and_test_learning_is_blocked():
    parent = ThreeCapabilityPolicy.seed()
    packet = event_packet([{'stage': 'observed', 'observation': 'missing comparison'}])
    reply = {'target': 'judger', 'updates': {'review_passes': 1}, 'defect': 'Missing comparison',
             'expected_effect': 'Perform a review', 'evidence_refs': [packet['events'][0]['record_hash']]}
    task = episode(parent, Provider(reply))
    candidate, raw = task.propose(packet)
    assert candidate is not None and task.policy.policy_hash == parent.policy_hash
    assert task.policy_for(candidate).export()['capabilities']['judger']['review_passes'] == 1
    with pytest.raises(ValueError): episode(parent, split='test').propose(packet)
    reply['evidence_refs'] = ['not-retrieved']
    candidate, raw = episode(parent, Provider(reply)).propose(packet)
    assert candidate is None and 'rejection' in raw


def test_cross_task_checkout_reconstructs_executable_successor(tmp_path):
    child = change(ThreeCapabilityPolicy.seed(), 'reader', {'query_limit': 1})
    memory = DeclarativeMemory(tmp_path, 'three-unit')
    memory.initialize(child)
    inherited = memory.checkout()
    assert isinstance(inherited, ThreeCapabilityPolicy)
    assert inherited.policy_hash == child.policy_hash
    assert inherited.compile().hash == child.compile().hash
    stream = DeclarativeEvolution(child, memory, recursive=False)
    task = stream.begin(episode(child).engine, task_key='next-fixture', split='train', namespace='three-unit')
    assert isinstance(task, ThreeCapabilityEpisode)
    task.run_round()
    assert task.report()['policy_hash'] == inherited.policy_hash


def test_accumulated_rules_still_fit_the_bounded_runtime():
    policy = ThreeCapabilityPolicy.seed()
    for i in range(8):
        policy = change(policy, 'judger', {'append_rules': [str(i) + 'x' * 499]})
    policy.compile()
    with pytest.raises(ValueError):
        change(policy, 'judger', {'append_rules': ['overflow']})


def test_task_payload_keeps_complete_evidence_once_and_omits_harness_duplicates():
    packet = {'original_sources': ['complete original source ' * 1000]}
    api = API([{'read_ids': []}])
    source = ThreeCapabilityPolicy.seed().compile().reader
    ctx = {'phase': 'diagnosis', 'task_input': packet, 'source_discovery': packet,
           'source': source, 'edit_contract': 'legacy editing instruction',
           'role_results': {}, 'trials': [], 'observations': [], 'incumbent': {}}
    ImprovementProgram(source).run('improve', ctx, api)
    payload = api.calls[0][1]
    assert payload['task_input'] == packet
    assert not {'source_discovery', 'source', 'edit_contract'} & set(payload)
    assert len(json.dumps(payload)) < len(json.dumps(ctx)) * .6


def test_reader_cannot_silently_treat_returned_code_as_no_evidence_needed():
    api = API([{'source': 'def improve(ctx, api): ...'}])
    result = run(ThreeCapabilityPolicy.seed(), 'reader', api)
    assert result['error']['type'] == 'ReaderOutputContract'
    assert api.queries == []


def test_evolved_query_scope_dispatches_after_actual_trial_not_original_snapshot():
    child = change(ThreeCapabilityPolicy.seed(), 'reader', {'query_scope': 'after_recorded_trial'})
    query = {'name': 'fixture_goal_probe', 'arguments': {}}
    api = API([{'queries': [query], 'proposal_id': 'actual-fixture-receipt'}])
    ctx = {'phase': 'repair', 'task_input': {}, 'role_results': {},
           'trials': [{'proposal_id': 'actual-fixture-receipt', 'proposal': {'changes': [1]}}]}
    result = ImprovementProgram(child.compile().reader).run('improve', ctx, api)
    assert api.queries == [{'query': query, 'proposal_id': 'actual-fixture-receipt'}]
    assert result['readings'][0]['observation']['scope'] == 'after_recorded_trial'
    api = API([{'queries': [query], 'proposal_id': 'invented'}])
    result = ImprovementProgram(child.compile().reader).run('improve', ctx, api)
    assert result['error']['type'] == 'ProbeScopeError' and not api.queries


def test_learner_receives_real_adapter_semantics_not_an_implicit_tool_promise():
    class CaptureProvider(Provider):
        def generate(self, request):
            self.last = copy.deepcopy(request)
            return super().generate(request)
    model = CaptureProvider({'updates': {}, 'reason': 'No supported change'})
    task = episode(ThreeCapabilityPolicy.seed(), model)
    task.propose(event_packet([{'stage': 'observed', 'observation': 'Goal still unmet'}]))
    payload = json.loads(model.last['messages'][1]['content'])
    contract = payload['observed_process']['capability_execution_contract']
    assert 'query_scope=initial' in contract['reader'] and 'diagnose_after' in contract['reader']
    assert 'candidate_limit' in contract['repairer']
    assert payload['observed_process']['previous_actual_candidate_tests'] == []


def test_sequential_reader_binds_second_query_to_first_real_observation():
    class DiscoveryAPI(API):
        def ask(self, system, payload):
            self.calls.append((system, copy.deepcopy(payload)))
            if len(self.calls) == 1:
                return {'queries': [{'name': 'discover', 'arguments': {'known_anchor': 'public-fixture'}}]}
            observed = payload['current_readings'][0]['observation']['discovered_id']
            return {'queries': [{'name': 'dependent_lookup', 'arguments': {'entity_id': observed}}]}
        def diagnose(self, query):
            self.queries.append(query)
            if query['name'] == 'discover': return {'discovered_id': 'actual-returned-fixture-id'}
            assert query['arguments']['entity_id'] == 'actual-returned-fixture-id'
            return {'verified': True}
    policy = change(ThreeCapabilityPolicy.seed(), 'reader', {'query_rounds': 2})
    api = DiscoveryAPI([])
    result = run(policy, 'reader', api)
    assert len(api.calls) == len(result['readings']) == 2
    assert api.queries[1]['arguments']['entity_id'] == 'actual-returned-fixture-id'


def test_previous_judger_next_test_reaches_next_reader_as_fallible_analysis():
    class CapturingProvider(Provider):
        def generate(self, request):
            self.last = copy.deepcopy(request)
            return super().generate(request)
    provider = CapturingProvider()
    task = episode(ThreeCapabilityPolicy.seed(), provider)
    result = {'priorities': [{'next_test': 'Inspect the remaining fixture dependency'}]}
    task.engine.records.append({'stage': 'capability_execution', 'role': 'judger', 'result': result})
    context = task.context()
    context['role_results'] = {}
    task.execute('reader', context)
    payload = json.loads(provider.last['messages'][1]['content'])
    assert payload['previous_analysis']['judger'] == result
    assert payload['observations'] == []
