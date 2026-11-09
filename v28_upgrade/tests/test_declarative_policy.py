"""CPU interface checks; these are not evidence of task or recursive utility."""
import ast
import copy

import pytest

from v28_rsi.capability_seeds import seed_methods
from v28_rsi.declarative_policy import DeclarativePolicy, editable_schema
from v28_rsi.program_runtime import ImprovementProgram


def update(target='reader', **updates):
    return {'target': target, 'updates': updates, 'defect': 'An observed method discrepancy',
            'evidence_refs': ['actual-process-hash'], 'expected_effect': 'A falsifiable method effect',
            'experience': {'failure_pattern': 'Abstract process pattern', 'method_change': 'Abstract method',
                           'applicability': 'When relevant observations exist', 'limitations': 'Unvalidated'}}


class API:
    public_methods = {'ask', 'budget', 'read', 'diagnose'}

    def __init__(self, response=None):
        self.response = response if response is not None else {'queries': [], 'read_ids': []}
        self.requests, self.reads, self.queries = [], [], []

    def ask(self, system, payload):
        self.requests.append((system, copy.deepcopy(payload)))
        return copy.deepcopy(self.response)

    def budget(self):
        return {'model_calls': 2, 'replays': 1, 'diagnostic_queries': 2}

    def read(self, ids):
        self.reads.append(ids)
        return list(ids)

    def diagnose(self, query):
        self.queries.append(query)
        return {'observation': 'Fixture reading'}


def context(phase='repair', policy=None):
    return {'phase': phase, 'task_input': {}, 'role_results': {}, 'incumbent': {},
            'policy': (policy or DeclarativePolicy.seed()).export(), 'observed_process': [],
            'editable_schema': editable_schema()}


def run(policy, role, function='improve', api=None, phase='repair'):
    api = api or API()
    result = ImprovementProgram(getattr(policy.compile(), role)).run(
        function, context(phase, policy), api, steps=60000)
    return result, api


def test_data_is_immutable_and_round_trips_stably():
    data = DeclarativePolicy.seed().export()
    policy = DeclarativePolicy.from_dict(data)
    original = policy.policy_hash
    data['roles']['reader']['guidance'] = 'External mutation'
    exposed = policy.export()
    exposed['updater']['guidance'] = 'Another external mutation'
    assert policy.policy_hash == original
    assert policy.compile().hash == DeclarativePolicy.from_dict(policy.export()).compile().hash


def test_python_like_guidance_is_only_a_prompt_string():
    malicious = "'); api.diagnose({'name':'arbitrary'}); import os; #"
    child = DeclarativePolicy.seed().apply(update(guidance=malicious))
    _, api = run(child, 'reader')
    assert malicious in api.requests[0][0]
    assert api.queries == []
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(ast.parse(child.compile().reader)))


def test_fixed_contract_and_non_target_roles_are_preserved():
    parent = DeclarativePolicy.seed()
    child = parent.apply(update('repairer', guidance='Try a distinct method', search_mode='compose_supported'))
    before, after = parent.compile(), child.compile()
    for role in ('reader', 'relations', 'judger', 'modifier'):
        assert getattr(before, role) == getattr(after, role)
    _, api = run(child, 'repairer')
    system = api.requests[0][0]
    assert system.index('Try a distinct method') < system.index('Fixed execution and output contract:')
    assert 'Return {changes:[{requestor,name,arguments}]' in system
    assert 'Only use documented tools and actual known identifiers' in system
    assert 'compatible composition' in system


@pytest.mark.parametrize('phase', ['diagnosis', 'repair'])
def test_reader_guidance_reaches_both_requests(phase):
    child = DeclarativePolicy.seed().apply(update(guidance='Seek missing contrasts', recipe='evidence_contrast'))
    _, api = run(child, 'reader', phase=phase)
    assert 'Seek missing contrasts' in api.requests[0][0]
    assert 'possible results distinguish them' in api.requests[0][0]
    assert api.requests[0][0].endswith('at most 3 source IDs and 2 diagnostic queries.')


@pytest.mark.parametrize('limit', [0, 1, 2])
def test_query_limit_is_executed_not_only_described(limit):
    child = DeclarativePolicy.seed().apply(update(query_limit=limit)) if limit != 2 else DeclarativePolicy.seed()
    queries = [{'requestor': 'user', 'name': 'inspect', 'arguments': {'index': i}} for i in range(4)]
    api = API({'queries': queries})
    run(child, 'reader', api=api)
    assert api.queries == queries[:limit]


@pytest.mark.parametrize('limit', [0, 1, 2, 3])
def test_read_limit_is_executed_not_only_described(limit):
    child = DeclarativePolicy.seed().apply(update(read_limit=limit)) if limit != 3 else DeclarativePolicy.seed()
    api = API({'read_ids': ['a', 'b', 'c', 'd']})
    run(child, 'reader', api=api, phase='diagnosis')
    assert api.reads == [['a', 'b', 'c', 'd'][:limit]]


def test_successor_guidance_changes_next_method_and_next_self_update_requests():
    parent = DeclarativePolicy.seed()
    child = parent.apply(update('updater', guidance='Require an observed contradicted prediction',
                                focus='repair_effect'), meta=True)
    for function in ('improve', 'revise'):
        _, old_api = run(parent, 'modifier', function)
        _, new_api = run(child, 'modifier', function)
        assert old_api.requests[0][0] != new_api.requests[0][0]
        assert 'Require an observed contradicted prediction' in new_api.requests[0][0]
        assert 'measured intervention effects' in new_api.requests[0][0]
        assert new_api.requests[0][1]['policy'] == child.export()
        assert new_api.requests[0][1]['editable_schema'] == editable_schema()
    assert child.compile().reader == parent.compile().reader


def test_recipe_and_search_mode_reach_task_request():
    child = DeclarativePolicy.seed().apply(update('repairer', recipe='baseline_contrast',
                                                  search_mode='single_contrast'))
    _, api = run(child, 'repairer')
    assert 'actually observed ordered baseline plan' in api.requests[0][0]
    assert 'one discriminating change relative' in api.requests[0][0]


@pytest.mark.parametrize('bad', [
    {'source': 'def improve(ctx,api): pass'}, {'code': 'print(1)'}, {'edits': []},
    {'query_limit': True}, {'query_limit': 3}, {'read_limit': -1},
    {'recipe': 'invent-new-tool'}, {'guidance': 'x' * 2501}, {'unknown': 'field'},
])
def test_unknown_code_fields_and_invalid_typed_values_are_rejected(bad):
    with pytest.raises((TypeError, ValueError)):
        DeclarativePolicy.seed().apply(update(**bad))


@pytest.mark.parametrize('extra', [{'source': None}, {'code': ''}, {'edits': []}])
def test_extra_outer_source_fields_are_rejected_even_for_decline(extra):
    with pytest.raises(ValueError):
        DeclarativePolicy.seed().apply({'updates': {}, **extra})


def test_target_boundaries_and_unchanged_decline():
    seed = DeclarativePolicy.seed()
    assert seed.apply({'updates': {}, 'reason': 'No supported defect'}) is None
    assert seed.apply(update(guidance='')) is None
    with pytest.raises(ValueError):
        seed.apply(update('updater', guidance='Change updater'))
    with pytest.raises(ValueError):
        seed.apply(update('reader', guidance='Change reader'), meta=True)


def test_seed_control_flow_remains_the_fixed_template():
    compiled = DeclarativePolicy.seed().compile()
    for role, source in seed_methods().items():
        # Strip prompt/bound literals: no new tool operations or learned statements.
        assert ImprovementProgram(source).logic_hash('improve') == ImprovementProgram(
            getattr(compiled, role)).logic_hash('improve')
