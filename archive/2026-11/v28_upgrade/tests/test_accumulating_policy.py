"""CPU accumulation contracts; not evidence that accumulated rules improve scores."""
import ast
import copy
import json
from pathlib import Path
import tempfile

import pytest

from v28_rsi.accumulating_policy import AccumulatingPolicy, PolicyDeferError, MAX_RENDER_CHARS
from v28_rsi.capability_seeds import seed_methods
from v28_rsi.core import digest
from v28_rsi.declarative_policy import DeclarativePolicy
from v28_rsi.program_runtime import ImprovementProgram


@pytest.fixture
def tmp_path():
    root = Path(__file__).resolve().parents[1] / 'studies'
    with tempfile.TemporaryDirectory(prefix='unit_accumulating_', dir=root) as folder:
        path = Path(folder).resolve()
        assert path.is_relative_to(root.resolve())
        yield path


def update(target='reader', **fields):
    return {'target': target, 'updates': fields, 'defect': 'Observed method discrepancy',
        'evidence_refs': ['actual-event-hash'], 'expected_effect': 'A falsifiable behavior difference',
        'experience': {'failure_pattern': 'Abstract observed process pattern', 'method_change': 'Abstract addition',
                       'applicability': 'When relevant observations exist', 'limitations': 'Not empirically validated'}}


def lesson(content, applicability='When two explanations disagree', limitations='Not a substitute for observation'):
    return {'content': content, 'applicability': applicability, 'limitations': limitations}


def append(policy, content, target='reader', **kwargs):
    return policy.apply(update(target, append_guidance=lesson(content, **kwargs)), meta=target == 'updater')


class API:
    public_methods = {'ask', 'budget', 'read', 'diagnose'}

    def __init__(self):
        self.requests, self.queries = [], []

    def ask(self, system, payload):
        self.requests.append((system, copy.deepcopy(payload)))
        return {'queries': [], 'updates': {}}

    def budget(self):
        return {'model_calls': 1, 'replays': 1, 'diagnostic_queries': 2}

    def read(self, ids):
        return []

    def diagnose(self, query):
        self.queries.append(query)
        return {}


def ask(policy, target, function='improve'):
    api = API()
    ctx = {'phase': 'repair', 'task_input': {}, 'observations': [], 'trials': [],
        'role_results': {}, 'incumbent': {}, 'policy': policy.export(),
        'observed_process': {'events': []}, 'editable_schema': policy.editable_schema()}
    ImprovementProgram(getattr(policy.compile(), 'modifier' if target == 'updater' else target)).run(
        function, ctx, api, steps=60000)
    return api


def test_v1_migration_retains_existing_learned_guidance_as_immutable_base():
    old = DeclarativePolicy.seed().apply(update(guidance='Old learned A'))
    migrated = AccumulatingPolicy.from_v1(old)
    child = append(migrated, 'New learned B')
    assert isinstance(child, DeclarativePolicy)
    assert child.export()['version'] == 2
    assert child.export()['base'] == old.export()
    assert child.export()['base']['roles']['reader']['guidance'] == 'Old learned A'
    assert child.effective_guidance('reader').index('Old learned A') < child.effective_guidance('reader').index('New learned B')
    assert 'Old learned A' in ask(child, 'reader').requests[0][0]


def test_continuous_a_then_b_preserves_base_and_append_order():
    data = DeclarativePolicy.seed().export()
    data['roles']['reader']['guidance'] = 'Fixed base'
    start = AccumulatingPolicy.seed(data)
    first = append(start, 'Learned A')
    second = append(first, 'Learned B')
    rendered = second.effective_guidance('reader')
    assert rendered.index('Fixed base') < rendered.index('Learned A') < rendered.index('Learned B')
    assert [item['content'] for item in second.export()['lessons']['reader']] == ['Learned A', 'Learned B']
    assert first.export()['lessons']['reader'][0] == second.export()['lessons']['reader'][0]
    assert start.export()['lessons']['reader'] == []


def test_canonical_storage_and_export_are_stable_and_independent():
    policy = append(AccumulatingPolicy.seed(), 'Retain observed counterevidence')
    data = policy.export()
    restored = AccumulatingPolicy.from_dict(json.loads(json.dumps(data)))
    assert restored.policy_hash == policy.policy_hash
    assert restored.compile().hash == policy.compile().hash
    data['lessons']['reader'][0]['content'] = 'External replacement'
    assert restored.policy_hash == policy.policy_hash
    assert restored.export()['lessons']['reader'][0]['content'] == 'Retain observed counterevidence'


def test_same_content_and_applicability_is_noop_even_with_different_limits_or_refs():
    first = append(AccumulatingPolicy.seed(), 'Observe the missing contrast')
    raw = update(append_guidance=lesson('Observe the missing contrast', limitations='A new unmerged limitation'))
    raw['evidence_refs'] = ['another-actual-event']
    assert first.apply(raw) is None
    assert len(first.export()['lessons']['reader']) == 1


def test_different_applicability_adds_a_distinct_stable_lesson():
    first = append(AccumulatingPolicy.seed(), 'Seek a contrast', applicability='Under condition A')
    second = append(first, 'Seek a contrast', applicability='Under condition B')
    stored = second.export()['lessons']['reader']
    assert len(stored) == 2 and stored[0]['id'] != stored[1]['id']
    assert first.export()['lessons']['reader'][0] == stored[0]


def test_updater_m0_m1_m2_are_all_used_by_both_later_functions():
    base = DeclarativePolicy.seed().export()
    base['updater']['guidance'] = 'Original M0 evidence rule'
    m0 = AccumulatingPolicy.seed(base)
    m1 = append(m0, 'M1 predict a discriminating observation', 'updater')
    m2 = append(m1, 'M2 check the measured intervention effect', 'updater')
    for function in ('improve', 'revise'):
        api = ask(m2, 'updater', function)
        system, payload = api.requests[0]
        assert system.index('Original M0 evidence rule') < system.index('M1 predict') < system.index('M2 check')
        assert 'Fixed accumulation contract:' in system
        assert payload['policy'] == m2.export()
        assert 'append_guidance' in payload['editable_schema']['updater']
    assert m2.compile().reader == m0.compile().reader


@pytest.mark.parametrize('fields', [
    {'guidance': 'Replace everything'}, {'source': 'def improve(ctx,api): pass'},
    {'delete': 'old-rule'}, {'lessons': []}, {'base': {}}, {'replace_guidance': 'New prompt'},
])
def test_replacement_deletion_and_source_updates_are_rejected(fields):
    with pytest.raises(ValueError):
        AccumulatingPolicy.seed().apply(update(**fields))


@pytest.mark.parametrize('bad', [
    'Just a replacement string', {'content': 'No conditions or limitations'},
    {'content': 'X', 'applicability': '', 'limitations': 'Y'},
    {'content': 'X', 'applicability': 'Y', 'limitations': 'Z', 'replace': True},
])
def test_new_rules_require_explicit_conditions_and_limitations(bad):
    with pytest.raises(ValueError):
        AccumulatingPolicy.seed().apply(update(append_guidance=bad))


def test_lesson_evidence_is_retained_and_cannot_invent_outer_references():
    proposed = lesson('Use observed counterevidence')
    proposed['evidence_refs'] = ['actual-event-hash']
    child = AccumulatingPolicy.seed().apply(update(append_guidance=proposed))
    assert child.export()['lessons']['reader'][0]['evidence_refs'] == ['actual-event-hash']
    proposed['evidence_refs'] = ['invented-ref']
    with pytest.raises(ValueError):
        child.apply(update(append_guidance=proposed))


def test_finite_settings_are_separately_logged_not_presented_as_prompt_lessons():
    start = AccumulatingPolicy.seed()
    changed = start.apply(update(query_limit=1, recipe='evidence_contrast'))
    restored = changed.apply(update(query_limit=2))
    data = restored.export()
    assert data['lessons']['reader'] == []
    assert len(data['setting_changes']) == 2
    assert data['setting_changes'][0]['before'] == {'query_limit': 2, 'recipe': 'none'}
    assert data['setting_changes'][0]['after'] == {'query_limit': 1, 'recipe': 'evidence_contrast'}
    assert data['setting_changes'][1]['before'] == {'query_limit': 1}
    assert data['base'] == start.export()['base']
    assert AccumulatingPolicy.from_dict(data).policy_hash == restored.policy_hash


def test_unlogged_setting_override_or_changed_lesson_id_is_rejected_on_load():
    value = AccumulatingPolicy.seed().export()
    value['settings']['reader']['query_limit'] = 0
    with pytest.raises(ValueError):
        AccumulatingPolicy.from_dict(value)
    value = append(AccumulatingPolicy.seed(), 'A retained rule').export()
    value['lessons']['reader'][0]['content'] = 'Replacement under old ID'
    with pytest.raises(ValueError):
        AccumulatingPolicy.from_dict(value)


def test_equal_looking_boolean_does_not_bypass_finite_setting_types():
    policy = AccumulatingPolicy.seed().apply(update(query_limit=1))
    with pytest.raises(ValueError):
        policy.apply(update(query_limit=True))


def test_128_short_lessons_are_retained_and_129th_defers_without_dropping_any():
    data = AccumulatingPolicy.seed().export()
    for number in range(128):
        content, applicability = str(number), 'A'
        data['lessons']['reader'].append({'id': digest({'content': content, 'applicability': applicability}),
            'content': content, 'applicability': applicability, 'limitations': 'L',
            'evidence_refs': ['actual-event-hash']})
    policy = AccumulatingPolicy.from_dict(data)
    policy.compile()
    with pytest.raises(PolicyDeferError) as caught:
        append(policy, '129th', applicability='A', limitations='L')
    assert caught.value.deferred
    assert policy.export() == data and len(policy.export()['lessons']['reader']) == 128


def test_long_accumulation_defers_instead_of_truncating_or_resetting():
    policy = AccumulatingPolicy.seed()
    for number in range(128):
        before = policy.export()
        try:
            child = append(policy, ('Rule%s:' % number) + 'x' * 1450,
                           applicability='Known condition', limitations='Known limitation')
        except PolicyDeferError as exc:
            assert exc.deferred and 'defer:' in str(exc)
            assert policy.export() == before
            assert len(policy.export()['lessons']['reader']) >= 2
            assert len(policy.effective_guidance('reader')) <= MAX_RENDER_CHARS
            break
        assert child is not None
        policy = child
    else:
        pytest.fail('Expected the unchanged executor capacity to cause explicit defer')


def test_python_like_lesson_is_only_literal_and_fixed_control_flow_is_retained():
    text = "'); api.diagnose({'name':'unregistered'}); import os; #"
    child = append(AccumulatingPolicy.seed(), text)
    api = ask(child, 'reader')
    assert text in api.requests[0][0] and api.queries == []
    compiled = child.compile()
    for role, source in seed_methods().items():
        assert ImprovementProgram(source).logic_hash('improve') == ImprovementProgram(
            getattr(compiled, role)).logic_hash('improve')
        assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(ast.parse(getattr(compiled, role))))


def test_schema_has_only_append_guidance_and_finite_fields():
    policy = AccumulatingPolicy.seed()
    schema = policy.editable_schema()
    assert 'guidance' not in schema['reader'] and 'append_guidance' in schema['reader']
    assert 'guidance' not in schema['updater'] and 'append_guidance' in schema['updater']
    assert schema['reader']['query_limit'] == [0, 1, 2]
    schema['reader']['append_guidance'] = 'External mutation'
    assert isinstance(policy.editable_schema()['reader']['append_guidance'], dict)


def test_frozen_memory_checkout_restores_v2_and_all_accumulated_rules(tmp_path):
    from v28_rsi.declarative_agent import DeclarativeMemory
    base = DeclarativePolicy.seed().export()
    base['updater']['guidance'] = 'Original M0'
    policy = append(append(AccumulatingPolicy.seed(base), 'Reader A'), 'Reader B')
    policy = append(policy, 'Updater M1', 'updater')
    memory = DeclarativeMemory(tmp_path / 'memory', 'cpu-only')
    memory.initialize(policy)
    restored = memory.checkout(memory.store.freeze())
    assert isinstance(restored, AccumulatingPolicy)
    assert restored.policy_hash == policy.policy_hash
    assert restored.compile().hash == policy.compile().hash
    assert 'Reader A' in restored.effective_guidance('reader')
    assert 'Reader B' in restored.effective_guidance('reader')
    assert 'Original M0' in restored.effective_guidance('updater')
    assert 'Updater M1' in restored.effective_guidance('updater')


def test_setting_cycle_history_has_distinct_bundle_identity_without_function_or_request_changes():
    initial = AccumulatingPolicy.seed()
    intermediate = initial.apply(update(query_limit=1))
    cycled = intermediate.apply(update(query_limit=2))
    left, right = initial.compile(), cycled.compile()
    assert initial.policy_hash != cycled.policy_hash and left.hash != right.hash
    for role in ('reader', 'relations', 'judger', 'repairer', 'modifier'):
        old, new = ImprovementProgram(getattr(left, role)), ImprovementProgram(getattr(right, role))
        for function in ('improve', 'revise'):
            assert old.function_hash(function) == new.function_hash(function)
    # Actual role requests are unchanged. The provenance marker does not enter a
    # function or task request. Updater requests also match under the same supplied
    # declaration/history context; a caller supplying different histories is a
    # separate information difference, not an executable modifier change.
    for role in ('reader', 'relations', 'judger', 'repairer'):
        assert ask(initial, role).requests == ask(cycled, role).requests
    common = {'policy': initial.export(), 'observed_process': {'events': []},
              'editable_schema': initial.editable_schema()}
    for function in ('improve', 'revise'):
        before, after = API(), API()
        ImprovementProgram(left.modifier).run(function, common, before, steps=60000)
        ImprovementProgram(right.modifier).run(function, common, after, steps=60000)
        assert before.requests == after.requests
        assert cycled.policy_hash not in json.dumps(after.requests)
    assert isinstance(ast.parse(right.modifier).body[0], ast.Expr)
    assert 'Host declaration provenance only' in ast.parse(right.modifier).body[0].value.value


def test_memory_retains_same_effective_policy_with_distinct_histories_and_frozen_checkout(tmp_path):
    from v28_rsi.declarative_agent import DeclarativeMemory
    initial = append(AccumulatingPolicy.seed(), 'Existing retained lesson')
    intermediate = initial.apply(update(query_limit=1))
    cycled = intermediate.apply(update(query_limit=2))
    memory = DeclarativeMemory(tmp_path / 'memory', 'cpu-history')
    memory.initialize(initial)
    frozen = memory.store.freeze()
    memory.retain_policy(intermediate)
    memory.retain_policy(cycled)
    # Three declarations coexist despite equal initial/cycled effective methods.
    objects = list((tmp_path / 'memory/policy_objects').glob('*.json'))
    assert len(objects) == 3
    restored = memory.checkout(frozen)
    assert restored.policy_hash == initial.policy_hash
    assert restored.export()['setting_changes'] == []
    cycled_path = tmp_path / 'memory/policy_objects' / (cycled.compile().hash + '.json')
    retained = AccumulatingPolicy.from_dict(json.loads(cycled_path.read_text(encoding='utf-8'))['policy'])
    assert retained.export() == cycled.export()
    assert len(retained.export()['setting_changes']) == 2
    assert retained.export()['lessons'] == initial.export()['lessons']
