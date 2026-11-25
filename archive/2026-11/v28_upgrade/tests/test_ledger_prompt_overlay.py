"""Offline structural/execution checks of host-owned ledger prompt overlays."""
import ast
import copy
import hashlib
from pathlib import Path

import pytest

from v28_rsi import ledger_prompt_overlay as overlay
from v28_rsi.ledger_program_seed import ledger_program


def asks(program):
    return [n for n in ast.walk(program.functions['improve'])
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and isinstance(n.func.value, ast.Name) and n.func.value.id == 'api' and n.func.attr == 'ask']


def prompts(program):
    result = {}
    for node in asks(program):
        text = node.args[0].value
        for label in ('Act as the Reader for original CoREx v28.', 'Act as the repair Reader.',
                      'Act as the Judger for original CoREx v28.', 'Act as the Repairer.'):
            if label in text:
                result[label] = text
    return result


def promptless_ast(program):
    tree = copy.deepcopy(program.functions['improve'])
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'api'
                and node.func.attr == 'ask'):
            node.args[0] = ast.Constant('fixed-prompt-slot')
    return ast.dump(tree, include_attributes=False)


class API:
    public_methods = {'ask', 'diagnose', 'evaluate', 'frontier', 'budget', 'read'}

    def __init__(self, candidates=None, queries=None, frontier_success=False):
        self.requests, self.queries, self.reads, self.evaluations, self.frontiers = [], [], [], [], []
        self.candidates = candidates or []
        self.available_queries = queries or []
        self.frontier_success = frontier_success

    def ask(self, system, payload):
        self.requests.append((system, copy.deepcopy(payload)))
        if 'Act as the repair Reader.' in system:
            return {'queries': copy.deepcopy(self.available_queries)}
        if 'Act as the Repairer.' in system:
            return {'candidates': copy.deepcopy(self.candidates)}
        if 'Act as the Reader for original CoREx v28.' in system:
            return {'read_steps': []}
        if 'Act as the Judger for original CoREx v28.' in system:
            return {'patch': None}
        raise AssertionError('Unexpected fixed prompt')

    def diagnose(self, query):
        self.queries.append(copy.deepcopy(query))
        return {'observation': 'Synthetic public observation'}

    def read(self, steps):
        self.reads.append(list(steps))
        return []

    def budget(self):
        return {'model_calls': 40, 'replays': 48, 'diagnostic_queries': 48}

    def frontier(self, limit):
        self.frontiers.append(limit)
        return [{'changes': [{'requestor': 'user', 'name': 'documented_frontier', 'arguments': {}}]}]

    def evaluate(self, proposal):
        self.evaluations.append(copy.deepcopy(proposal))
        changes = proposal['changes']
        success = self.frontier_success and any(a['name'] == 'documented_frontier' for a in changes)
        return {'proposal': copy.deepcopy(proposal), 'outcome': {
            'success': bool(success), 'absolute_error': int(not success)},
            'proposal_id': 'offline-evaluated-receipt'}


def action(name):
    return {'requestor': 'user', 'name': name, 'arguments': {}}


def context(phase='repair', stalled=False):
    checkpoint = {'best_error_before': 1, 'best_error_after': 1}
    incumbent = {'proposal': {'changes': [action('known_baseline')]},
                 'outcome': {'success': False, 'absolute_error': 1}}
    return {'phase': phase, 'task_input': {'tools': {'max_changes': 10}},
            'observations': [], 'trials': [copy.deepcopy(incumbent)], 'incumbent': incumbent,
            'process_summary': {'method_checkpoints': [dict(checkpoint), dict(checkpoint)] if stalled else []}}


def test_empty_overlay_preserves_exact_old_improve_ast_and_dependency_hashes():
    original = ledger_program(frontier_enabled=True)
    for guidance in ({}, {'reader': '', 'relations': '', 'judger': '', 'repairer': ''}):
        result = overlay.ledger_prompt_overlay(guidance)
        assert result.function_hash('improve') == original.function_hash('improve') == overlay.TEMPLATE_IMPROVE_HASH
        assert ast.dump(result.functions['improve'], include_attributes=False) == ast.dump(
            original.functions['improve'], include_attributes=False)
    manifest = overlay.ledger_template_manifest()
    assert manifest['improve_function_hash'] == original.function_hash('improve')
    root = Path(overlay.__file__).resolve().parent
    assert manifest['dependencies'] == dict(overlay.DEPENDENCY_SHA256)
    for name, expected in manifest['dependencies'].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == expected


def test_accumulating_a_then_b_preserves_a_and_complete_original_prompts():
    seed = prompts(ledger_program())
    first = prompts(overlay.ledger_prompt_overlay({'reader': 'Rule A: seek a documented contrast.'}))
    second = prompts(overlay.ledger_prompt_overlay({
        'reader': 'Rule A: seek a documented contrast.\nRule B: preserve observation scope.'}))
    for role in ('Act as the Reader for original CoREx v28.', 'Act as the repair Reader.'):
        assert first[role].endswith(seed[role]) and second[role].endswith(seed[role])
        assert first[role].count(seed[role]) == second[role].count(seed[role]) == 1
        assert second[role].index('Rule A:') < second[role].index('Rule B:') < second[role].index(seed[role])
        assert 'Rule A: seek a documented contrast.' in first[role]
    for role in ('Act as the Judger for original CoREx v28.', 'Act as the Repairer.'):
        assert seed[role] == first[role] == second[role]


def test_guidance_role_mapping_and_relations_do_not_add_a_model_call():
    guidance = {'reader': 'R', 'relations': 'REL', 'judger': 'J', 'repairer': 'P'}
    result = overlay.ledger_prompt_overlay(guidance)
    actual = prompts(result)
    assert 'Accumulated reader guidance:\nR' in actual['Act as the repair Reader.']
    assert 'Accumulated reader guidance:\nR' in actual['Act as the Reader for original CoREx v28.']
    judger = actual['Act as the Judger for original CoREx v28.']
    assert 'Accumulated judger guidance:\nJ' in judger and 'Accumulated relations guidance:\nREL' in judger
    assert 'Accumulated repairer guidance:\nP' in actual['Act as the Repairer.']
    assert len(asks(result)) == len(asks(ledger_program())) == 4  # two per phase, not four per round
    api = API()
    result.run('improve', context('diagnosis'), api, steps=60000)
    assert len(api.requests) == 2 and 'REL' in api.requests[-1][0]


def test_only_system_constants_change_all_other_ast_behavior_is_identical():
    old = ledger_program()
    new = overlay.ledger_prompt_overlay({role: 'A generic accumulated rule' for role in overlay.ROLES})
    assert promptless_ast(old) == promptless_ast(new)
    assert old.logic_hash('improve') == new.logic_hash('improve')
    assert len(list(ast.walk(old.functions['improve']))) == len(list(ast.walk(new.functions['improve'])))
    source = ast.unparse(new.functions['improve'])
    assert 'api.frontier(3)' in source
    assert 'limit = min(6, api.budget()[' in source
    assert 'plans[-5:] + new_plans' in source
    assert "inquiry.get('queries', [])[:4]" in source
    assert "response.get('candidates', [])[:3]" in source


def test_repair_executes_two_model_calls_query_cap_and_original_bounded_composition():
    candidates = [{'changes': [action('new_' + str(i))]} for i in range(5)]
    queries = [{'requestor': 'user', 'name': 'read_' + str(i), 'arguments': {}} for i in range(6)]
    before, after = API(candidates, queries), API(candidates, queries)
    ledger_program().run('improve', context(), before, steps=60000)
    overlay.ledger_prompt_overlay({'reader': 'Rule A', 'repairer': 'Rule B'}).run(
        'improve', context(), after, steps=60000)
    assert len(before.requests) == len(after.requests) == 2
    assert before.queries == after.queries == queries[:4]
    assert before.evaluations == after.evaluations
    # One cached incumbent lookup and at most six ordinary candidate evaluations.
    assert len(after.evaluations) == 7
    tested = [p['changes'] for p in after.evaluations[1:]]
    assert tested[:3] == [c['changes'] for c in candidates[:3]]
    assert any(len(changes) > 1 and action('known_baseline') in changes for changes in tested)
    assert not any(action('new_3') in changes or action('new_4') in changes for changes in tested)
    assert after.frontiers == []


def test_real_stall_checkpoints_trigger_original_frontier_and_success_early_stop():
    program = overlay.ledger_prompt_overlay({'reader': 'Preserve actual observation scope.'})
    api = API(frontier_success=True)
    result = program.run('improve', context(stalled=True), api, steps=60000)
    assert api.frontiers == [3]
    assert result['outcome']['success'] is True
    assert len(api.evaluations) == 1 and api.requests == []
    advancing = context(stalled=True)
    advancing['process_summary']['method_checkpoints'][-1]['best_error_after'] = 0
    api = API()
    program.run('improve', advancing, api, steps=60000)
    assert api.frontiers == [] and len(api.requests) == 2


def test_python_like_guidance_is_literal_and_cannot_call_a_tool_or_load_source():
    dangerous = "'); api.diagnose({'name':'injected'}); import os; def revise(ctx,api): #"
    program = overlay.ledger_prompt_overlay({'reader': dangerous})
    api = API()
    program.run('improve', context(), api, steps=60000)
    assert dangerous in api.requests[0][0]
    assert len(api.requests) == 2 and api.queries == [] and api.frontiers == []
    assert not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(program.tree))
    assert promptless_ast(program) == promptless_ast(ledger_program())


def test_old_source_writing_reviser_is_discarded_and_new_revision_makes_no_calls():
    program = overlay.ledger_prompt_overlay({'reader': 'Rule A'})
    original = ledger_program()
    assert program.function_hash('revise') != original.function_hash('revise')
    assert not any(isinstance(n, ast.Call) for n in ast.walk(program.functions['revise']))
    assert 'current_source' not in ast.unparse(program.functions['revise'])
    assert 'source.replace' not in program.source
    api = API()
    result = program.run('revise', {'source': 'untrusted previous source'}, api, steps=60000)
    assert result['source'] is None and result['deferred'] is True
    assert not api.requests and not api.queries and not api.evaluations and not api.frontiers


@pytest.mark.parametrize('bad', [None, [], {'source': 'anything'}, {'code': 'anything'},
                               {'updater': 'anything'}, {'Reader': 'anything'},
                               {'reader': []}, {'reader': True}, {'reader': 1},
                               {'reader': 'a' * (overlay.MAX_GUIDANCE_CHARS + 1)}])
def test_invalid_roles_types_and_unbounded_guidance_are_rejected(bad):
    with pytest.raises(ValueError):
        overlay.ledger_prompt_overlay(bad)


def test_dependency_drift_is_rejected_without_mutating_any_old_source(monkeypatch):
    monkeypatch.setattr(overlay, '_file_hash', lambda path: '0' * 64)
    with pytest.raises(ValueError, match='dependency differs'):
        overlay.ledger_prompt_overlay({})
    with pytest.raises(ValueError, match='dependency differs'):
        overlay.ledger_template_manifest()


def test_input_and_manifest_copies_cannot_mutate_compiled_policy():
    guidance = {'reader': 'Rule A'}
    program = overlay.ledger_prompt_overlay(guidance)
    original_hash = program.hash
    guidance['reader'] = 'Rule B'
    assert program.hash == original_hash and 'Rule A' in prompts(program)['Act as the repair Reader.']
    manifest = overlay.ledger_template_manifest()
    manifest['dependencies']['ledger_program_seed.py'] = 'changed'
    assert overlay.ledger_template_manifest()['dependencies']['ledger_program_seed.py'] != 'changed'
