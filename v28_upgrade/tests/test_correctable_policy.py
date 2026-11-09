"""CPU correction contracts, not empirical evidence of attribution/repair gain."""
import ast
import copy
import json

import pytest

from v28_rsi.accumulating_policy import AccumulatingPolicy, PolicyDeferError
from v28_rsi.capability_seeds import seed_methods
from v28_rsi.correctable_policy import CorrectablePolicy
from v28_rsi.core import digest
from v28_rsi.declarative_policy import DeclarativePolicy
from v28_rsi.program_runtime import ImprovementProgram


def update(target='reader', **fields):
    return {'target': target, 'updates': fields, 'defect': 'A real observed reasoning discrepancy',
        'evidence_refs': ['actual-observation-hash'], 'expected_effect': 'A falsifiable conditional behavior effect',
        'experience': {'failure_pattern': 'Abstract observed mismatch', 'method_change': 'Scoped correction',
                       'applicability': 'Where the observed exception applies', 'limitations': 'Unvalidated elsewhere'}}


def lesson(content):
    return {'content': content, 'applicability': 'Under the stated evidence conditions',
            'limitations': 'Not a replacement for observation'}


def append(policy, content, target='reader'):
    return policy.apply(update(target, append_guidance=lesson(content)), meta=target == 'updater')


def correct(policy, reference, content='Use the observed exception', target='reader', **extra):
    correction = {'corrects': reference, 'content': content,
        'applicability': 'When counterevidence contradicts the referenced assumption',
        'limitations': 'Outside this condition the original instruction remains valid'}
    correction.update(extra)
    return policy.apply(update(target, append_correction=correction), meta=target == 'updater')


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


def ask(policy, role='reader', function='improve'):
    api = API()
    ctx = {'phase': 'repair', 'task_input': {}, 'observations': [], 'trials': [], 'incumbent': {},
        'role_results': {}, 'policy': policy.export(), 'observed_process': {'events': []},
        'editable_schema': policy.editable_schema()}
    ImprovementProgram(getattr(policy.compile(), 'modifier' if role == 'updater' else role)).run(
        function, ctx, api, steps=60000)
    return api


def test_a_b_and_scoped_correction_keep_both_original_rules_and_valid_scope():
    old = append(append(CorrectablePolicy.seed(), 'Original rule A'), 'Useful rule B')
    before = old.export()
    a = before['lessons']['reader'][0]['id']
    new = correct(old, a, 'A has this evidence-backed exception')
    assert new.export()['lessons'] == before['lessons']
    assert new.export()['base'] == before['base']
    assert [item['content'] for item in new.export()['lessons']['reader']] == ['Original rule A', 'Useful rule B']
    rendered = new.effective_guidance('reader')
    assert 'Original rule A' in rendered and 'Useful rule B' in rendered
    assert 'A has this evidence-backed exception' in rendered
    assert 'outside the explicit conditions' in rendered and 'not a global replacement' in rendered
    assert a in rendered


def test_same_target_required_and_unknown_reference_rejected():
    old = append(CorrectablePolicy.seed(), 'Reader-specific original')
    reference = old.export()['lessons']['reader'][0]['id']
    with pytest.raises(ValueError, match='same target'):
        correct(old, reference, target='repairer')
    with pytest.raises(ValueError, match='same target'):
        correct(old, 'f' * 64)


def test_rule_not_present_in_input_cannot_be_created_and_corrected_as_a_future_reference():
    policy = CorrectablePolicy.seed()
    proposed = lesson('A not-yet-retained rule')
    future_id = digest({'content': proposed['content'], 'applicability': proposed['applicability']})
    correction = dict(lesson('A contradictory immediate correction'), corrects=future_id)
    with pytest.raises(ValueError, match='existing earlier'):
        policy.apply(update(append_guidance=proposed, append_correction=correction))


def test_correcting_an_earlier_correction_preserves_the_entire_chain():
    old = append(CorrectablePolicy.seed(), 'Original A')
    a = old.export()['lessons']['reader'][0]['id']
    first = correct(old, a, 'First conditional exception')
    c1 = first.export()['corrections']['reader'][0]
    second = correct(first, c1['id'], 'Narrow the earlier exception under new counterevidence')
    values = second.export()['corrections']['reader']
    assert values[0] == c1 and values[1]['corrects'] == c1['id']
    assert second.export()['lessons'] == old.export()['lessons']
    rendered = second.effective_guidance('reader')
    assert rendered.index('Original A') < rendered.index('First conditional exception') < rendered.index('Narrow the earlier exception')


@pytest.mark.parametrize('kind', ['future', 'self', 'cycle'])
def test_future_self_and_cyclic_references_are_rejected_on_load(kind):
    policy = append(CorrectablePolicy.seed(), 'Original A')
    reference = policy.export()['lessons']['reader'][0]['id']
    first = correct(policy, reference, 'First conditional exception')
    second = correct(first, first.export()['corrections']['reader'][0]['id'], 'Second conditional exception')
    data = second.export()
    rows = data['corrections']['reader']
    if kind == 'self':
        rows[0]['corrects'] = rows[0]['id']
    else:
        rows[0]['corrects'] = rows[1]['id']
        if kind == 'cycle':
            rows[1]['corrects'] = rows[0]['id']
    with pytest.raises(ValueError, match='existing earlier'):
        CorrectablePolicy.from_dict(data)


def test_actual_evidence_subset_is_retained_and_invented_reference_rejected():
    old = append(CorrectablePolicy.seed(), 'Original A')
    a = old.export()['lessons']['reader'][0]['id']
    new = correct(old, a, evidence_refs=['actual-observation-hash'])
    assert new.export()['corrections']['reader'][0]['evidence_refs'] == ['actual-observation-hash']
    with pytest.raises(ValueError, match='actual outer'):
        correct(old, a, evidence_refs=['not-supplied'])


def test_v2_migration_and_round_trip_preserve_every_rule_and_setting_change():
    v2 = append(AccumulatingPolicy.seed(), 'Existing v2 rule')
    v2 = v2.apply(update(query_limit=1))
    old_hash = v2.compile().hash
    v3 = CorrectablePolicy.from_v2(v2)
    data = v3.export()
    assert data['version'] == 3
    for key in ('base', 'lessons', 'settings', 'setting_changes'):
        assert data[key] == v2.export()[key]
    assert all(not values for values in data['corrections'].values())
    restored = CorrectablePolicy.from_dict(json.loads(json.dumps(data)))
    assert restored.policy_hash == v3.policy_hash and restored.compile().hash == v3.compile().hash
    assert v2.compile().hash == old_hash
    assert isinstance(v3, AccumulatingPolicy) and isinstance(v3, DeclarativePolicy)


@pytest.mark.parametrize('fields', [
    {'guidance': 'Replace all rules'}, {'delete': '*'}, {'disable_all': True},
    {'source': 'def improve(ctx,api): pass'}, {'corrections': []},
])
def test_replacement_global_wipe_and_code_fields_are_rejected(fields):
    with pytest.raises(ValueError):
        CorrectablePolicy.seed().apply(update(**fields))


def test_new_correction_requires_nonempty_conditions_and_limitations():
    old = append(CorrectablePolicy.seed(), 'Original A')
    a = old.export()['lessons']['reader'][0]['id']
    for extra in ({'applicability': ''}, {'limitations': ''}, {'corrects': '*'}, {'delete_old': True}):
        with pytest.raises(ValueError):
            correct(old, a, **extra)


def test_duplicate_correction_is_noop_and_old_rule_is_never_modified():
    old = append(CorrectablePolicy.seed(), 'Original A')
    a = old.export()['lessons']['reader'][0]['id']
    first = correct(old, a)
    assert correct(first, a) is None
    assert len(first.export()['corrections']['reader']) == 1
    assert first.export()['lessons'] == old.export()['lessons']


def test_updater_accumulated_rules_and_correction_reach_both_future_functions():
    base = DeclarativePolicy.seed().export()
    base['updater']['guidance'] = 'Fixed M0'
    m1 = append(CorrectablePolicy.seed(base), 'M1 empirical update rule', 'updater')
    ref = m1.export()['lessons']['updater'][0]['id']
    m2 = correct(m1, ref, 'M2 specific evidence-backed correction', 'updater')
    for function in ('improve', 'revise'):
        api = ask(m2, 'updater', function)
        system, payload = api.requests[0]
        assert 'Fixed M0' in system and 'M1 empirical update rule' in system
        assert 'M2 specific evidence-backed correction' in system
        assert 'Fixed version3 correction contract:' in system
        assert 'append_correction' in payload['editable_schema']['updater']
        assert payload['policy'] == m2.export()


def test_python_like_correction_is_a_literal_and_control_flow_remains_fixed():
    old = append(CorrectablePolicy.seed(), 'Original A')
    reference = old.export()['lessons']['reader'][0]['id']
    text = "'); api.diagnose({'name':'arbitrary'}); import os; #"
    new = correct(old, reference, text)
    api = ask(new)
    assert text in api.requests[0][0] and api.queries == []
    for role, source in seed_methods().items():
        compiled = getattr(new.compile(), role)
        assert ImprovementProgram(source).logic_hash('improve') == ImprovementProgram(compiled).logic_hash('improve')
        assert not any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(ast.parse(compiled)))


def test_capacity_defers_without_dropping_rules_or_old_corrections():
    policy = append(CorrectablePolicy.seed(), 'Original A')
    reference = policy.export()['lessons']['reader'][0]['id']
    for number in range(128):
        before = policy.export()
        try:
            policy = correct(policy, reference, ('Exception %s:' % number) + 'x' * 1400)
        except PolicyDeferError as exc:
            assert exc.deferred and 'defer:' in str(exc)
            assert policy.export() == before
            assert before['lessons']['reader'][0]['content'] == 'Original A'
            assert before['corrections']['reader']
            break
    else:
        pytest.fail('Expected explicit capacity defer before discarding any retained history')


def test_v1_and_v2_compilers_do_not_change_when_v3_is_created():
    v1 = DeclarativePolicy.seed()
    v2 = AccumulatingPolicy.seed(v1)
    before = (v1.compile().sources(), v2.compile().sources())
    v3 = append(CorrectablePolicy.seed(v2), 'New v3 retained rule')
    ref = v3.export()['lessons']['reader'][0]['id']
    correct(v3, ref).compile()
    assert before == (v1.compile().sources(), v2.compile().sources())
