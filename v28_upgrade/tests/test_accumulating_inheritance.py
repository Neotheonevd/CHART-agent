"""Offline cumulative state wiring; no benchmark or model utility claim."""
import ast
import copy

from test_declarative_agent import (Provider, episode, feedback, update, tmp_path, role_pair, READER)
from v28_rsi.accumulating_policy import AccumulatingPolicy
from v28_rsi.declarative_agent import DeclarativeMemory
from v28_rsi.declarative_policy import DeclarativePolicy
from v28_rsi.ledger_prompt_overlay import ledger_overlay_for_policy, TEMPLATE_IMPROVE_HASH
from v28_rsi.program_runtime import ImprovementProgram


def addition(content):
    return {'content': content, 'applicability': 'When actual observations disagree',
            'limitations': 'A synthetic wiring check, not a result'}


def append(policy, target, text):
    return policy.apply(update(target, {'append_guidance': addition(text)}), meta=target == 'updater')


def test_actual_episode_uses_append_schema_and_keeps_prior_base_and_lessons():
    legacy = DeclarativePolicy.seed().apply(update('reader', {'guidance': 'Retained base A'}))
    parent = append(AccumulatingPolicy.from_v1(legacy), 'reader', 'Retained rule B')
    def reply(system, payload):
        assert 'append_guidance' in payload['editable_schema']['reader']
        assert 'guidance' not in payload['editable_schema']['reader']
        return update('reader', {'append_guidance': addition('New rule C')}, payload['observed_process'])
    current = episode(parent, provider=Provider(learning_reply=reply))
    candidate, raw = current.propose(feedback())
    child = current.policy_for(candidate)
    assert all(text in child.effective_guidance('reader') for text in ('Retained base A', 'Retained rule B', 'New rule C'))
    assert 'New rule C' not in parent.effective_guidance('reader')
    assert child.export()['base'] == parent.export()['base']
    assert current.proposal_origin(candidate)['candidate_policy'] == child.policy_hash
    assert current.report()['cost']['model_calls'] == 1


def test_frozen_memory_reloads_complete_v2_task_and_updater_history(tmp_path):
    policy = append(append(append(AccumulatingPolicy.seed(), 'reader', 'A'), 'reader', 'B'), 'updater', 'M1')
    memory = DeclarativeMemory(tmp_path / 'memory', 'unit-declarative')
    memory.initialize(policy)
    frozen = memory.store.freeze()
    archive_child = append(policy, 'reader', 'C')
    memory.retain_policy(archive_child)
    reopened = DeclarativeMemory(tmp_path / 'memory', 'unit-declarative', writable=False)
    inherited = reopened.checkout(frozen)
    assert isinstance(inherited, AccumulatingPolicy)
    assert inherited.export() == policy.export() and inherited.policy_hash == policy.policy_hash
    assert len(inherited.export()['lessons']['reader']) == 2
    assert 'M1' in inherited.effective_guidance('updater')
    # Archive retention is not an unsupported promotion of a new rule.
    assert len(memory.checkout().export()['lessons']['reader']) == 2


def test_capacity_defer_is_accounted_without_erasing_prior_rules_or_claiming_a_defect():
    parent = append(AccumulatingPolicy.seed(), 'reader', 'Already retained')
    def reply(system, payload):
        lessons = [addition(str(index) + 'x' * 1480) for index in range(8)]
        return update('reader', {'append_guidance': lessons}, payload['observed_process'])
    current = episode(parent, provider=Provider(learning_reply=reply))
    before = copy.deepcopy(parent.export())
    candidate, raw = current.propose(feedback())
    assert candidate is None and raw['deferred']
    assert current.policy.export() == before and current.candidate_policies == {}
    assert current.report()['cost']['model_calls'] == 1
    assert any(r.get('stage') == 'capability_candidate_deferred' for r in current.report()['records'])
    assert not any(r.get('stage') == 'capability_candidate_rejected' for r in current.report()['records'])


def test_strong_task_overlay_receives_all_accumulated_rules_and_original_task():
    seed = AccumulatingPolicy.seed()
    empty = ledger_overlay_for_policy(seed)
    assert empty.function_hash('improve') == TEMPLATE_IMPROVE_HASH
    both = append(append(seed, 'reader', 'Reader rule A'), 'reader', 'Reader rule B')
    source = ledger_overlay_for_policy(both)
    strings = [n.value for n in ast.walk(source.tree)
               if isinstance(n, ast.Constant) and isinstance(n.value, str)]
    reader_prompt = next(s for s in strings if 'Act as the repair Reader.' in s)
    assert 'Reader rule A' in reader_prompt and 'Reader rule B' in reader_prompt
    assert 'Prefer observations not already acquired' in reader_prompt
    assert source.logic_hash('improve') == empty.logic_hash('improve')
    assert ImprovementProgram(source.source).function_hash('improve') == source.function_hash('improve')


def test_task_promotion_does_not_misclassify_an_inert_declaration_marker_as_meta(tmp_path):
    parent = AccumulatingPolicy.seed()
    child = append(parent, 'reader', READER)
    assert parent.compile().modifier != child.compile().modifier
    for function in ('improve', 'revise'):
        assert ImprovementProgram(parent.compile().modifier).function_hash(function) == \
               ImprovementProgram(child.compile().modifier).function_hash(function)
    memory = DeclarativeMemory(tmp_path / 'marker_memory', 'unit-declarative')
    memory.initialize(parent)
    memory.retain_policy(child)
    trials = [role_pair(parent, child, key)[0] for key in ('validation-a', 'validation-b')]
    assert all(trial['accepted'] for trial in trials)
    plan = memory.store.declare_validation(child.compile(), parent_hash=parent.compile().hash,
        support_tasks=['training-source'], validation_tasks=['validation-a', 'validation-b'],
        budget=trials[0]['limits'])
    memory.store.promote(plan, trials)
    assert memory.checkout().export() == child.export()
