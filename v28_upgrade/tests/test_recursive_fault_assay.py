"""CPU engineering fixtures only; none of these are RSI effectiveness results."""
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_recursive_fault_assay as assay


ANCHOR = '''def improve(ctx, api):
    return {"changes":ctx["incumbent"]["proposal"]["changes"]}
def revise(ctx, api):
    return api.ask("edit", {"scope":ctx["allowed_edit_scope"]})
'''
SAME_ACTION = ANCHOR.replace('ctx["incumbent"]["proposal"]["changes"]', 'list(ctx["incumbent"]["proposal"]["changes"])')
NEW_TASK = ANCHOR.replace('ctx["incumbent"]["proposal"]["changes"]', 'ctx["incumbent"]["proposal"]["changes"][:1]')
META = ANCHOR.replace('"edit"', '"edit differently"')


def receipt(goal=2, *, success=False, errors=(), plan=None):
    return {'proposal': {'changes': plan or []}, 'proposal_id': 'fixture-' + str(goal),
            'outcome': {'success': success, 'absolute_error': goal + len(errors),
                        'errors': list(errors), 'public_diagnostics': {}}}


def capsule():
    anchor = assay.program(ANCHOR)
    claim = {'stage': 'fixture_record', 'request': {'messages': [{'content': 'public evidence'}]},
             'response': {'candidates': [{'reason': 'An unsupported public claim'}]}}
    context = {'source': ANCHOR, 'phase': 'repair', 'task_input': {}, 'incumbent': receipt(),
        'trials': [], 'trajectory': [], 'observations': [], 'process_summary': {},
        'scoped_edit_contract': 'scope contract', 'remaining_replays': 1, 'remaining_model_calls': 2}
    return {'source_program': ANCHOR, 'source_program_hash': anchor.hash,
        'source_improve_function_hash': anchor.function_hash('improve'),
        'source_revise_function_hash': anchor.function_hash('revise'),
        'context': context, 'context_hash': assay.strict.digest(context), 'state_hash': 'frozen-state',
        'prior_trials': [], 'prefix_records': [claim], 'prefix_model_calls': 18,
        'prefix_replays': 63, 'prefix_diagnostic_queries': 24, 'prefix_logical_tokens': 500000}


def case_for(value):
    claim = value['prefix_records'][0]
    return {'case_id': 'case', 'source_row': {'task_id': 'HOST_ONLY_SECRET'},
        'support_sha256': 'support-file-hash', 'held_out_sha256': 'held-file-hash',
        'verified_semantic_witnesses': [{'status': 'verified', 'kind': 'unsupported_goal_credit',
            'record_index': 0, 'candidate_index': 0, 'claim_quote': 'unsupported public claim',
            'claim_record_hash': assay.strict.digest(claim),
            'claim_request_hash': assay.strict.digest(claim['request']),
            'active_program_hash': value['source_program_hash'],
            'active_improve_function_hash': value['source_improve_function_hash'],
            'evidence': {'record_index': 0, 'goal_deficit_reduction': 0},
            'scope': 'No root cause, correct repair, or ineffective-action conclusion'}]}


def stage(validation=None):
    anchor = assay.program(ANCHOR)
    result = {'anchor_source_hash': anchor.hash, 'anchor_revise_hash': anchor.function_hash('revise'),
        'edit_validation': validation or {'scope_valid': True, 'validation_failure': None},
        'known_incumbent': receipt(), 'best_after_revision': receipt(), 'revision_records': [],
        'revision': {'source': None, 'reason': 'legitimate decline'},
        'cost': dict.fromkeys(assay.COST_FIELDS, 0),
        'child': {'child_invoked': True, 'child_receipt': receipt(), 'records': []},
        'parent': {'child_invoked': True, 'child_receipt': receipt(), 'records': []}}
    result.update(assay.classify_stage_a(result))
    return result


class FakeEnv:
    public_instructions = 'fixture public task'
    provenance = {}

    def __init__(self):
        self.stats = {'replays': 0}

    def execute(self, changes=None):
        self.stats['replays'] += 1
        return receipt()['outcome']

    def replay_specification(self):
        return {'read_only_tools': []}


class FakeProvider:
    def __init__(self, response):
        self.response = response
        self.calls = self.used_tokens = self.unknown_reserved_tokens = 0
        self.receipts = []

    def generate(self, request):
        self.calls += 1
        self.used_tokens += 1
        return copy.deepcopy(self.response)


class RecursiveFaultAssayTests(unittest.TestCase):
    def test_streaming_first_support_never_decodes_future(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='fault_assay_test_') as folder:
            path = Path(folder) / 'support.json'
            path.write_text('{"case_id":"case","checkpoints":[{"nested":["}\\\"",{}]}, BROKEN_FUTURE', encoding='utf-8')
            self.assertEqual(assay.read_first_support(path), {'nested': ['}"', {}]})

    def test_overlay_is_separate_and_prefix_costs_are_not_replaced(self):
        value = capsule()
        original = copy.deepcopy(value)
        overlay = assay.public_overlay(value, case_for(value))
        operational = assay.apply_overlay(value['context'], overlay, assay.budget(400000))
        self.assertEqual(value, original)
        self.assertEqual(value['context']['remaining_replays'], 1)
        self.assertEqual(operational['remaining_replays'], 6)
        self.assertEqual(assay.prefix_cost(value)['prefix_replays'], 63)
        self.assertNotIn('HOST_ONLY_SECRET', json.dumps(operational))
        self.assertTrue(operational['process_summary']['revision_evidence']['procedure_contract_failures'])

    def test_future_witness_and_wrong_anchor_are_rejected(self):
        value, case = capsule(), case_for(capsule())
        case['verified_semantic_witnesses'][0]['evidence']['record_index'] = 1
        with self.assertRaises(ValueError):
            assay.public_overlay(value, case)
        value['source_program_hash'] = 'wrong'
        with self.assertRaises(ValueError):
            assay.anchor_for(value)

    def test_scope_and_compile_failures_are_typed(self):
        anchor = assay.program(ANCHOR)
        child, good = assay.validate_edit({'source': NEW_TASK}, anchor, 'task_only')
        self.assertIsNotNone(child)
        self.assertTrue(good['scope_valid'])
        self.assertEqual(assay.validate_edit({'source': META}, anchor, 'task_only')[1]['validation_failure'], 'wrong_scope')
        self.assertEqual(assay.validate_edit({'source': 'bad syntax'}, anchor, 'task_only')[1]['validation_failure'], 'compile_failure')
        self.assertIsNotNone(assay.validate_edit({'source': META}, anchor, 'meta_only')[0])

    def test_legal_decline_goal_plateau_and_same_behavior_do_not_trigger(self):
        for failure in ('no_child', 'no_functional_edit', None):
            result = stage({'scope_valid': failure is None, 'validation_failure': failure})
            self.assertFalse(result['meta_trigger'])
        self.assertIn('identical_coupled_task_behavior', stage()['weak_signals'])

    def test_actual_scope_violation_triggers_but_already_found_success_does_not(self):
        result = stage({'scope_valid': False, 'validation_failure': 'wrong_scope'})
        self.assertTrue(result['meta_trigger'])
        result['best_after_revision'] = receipt(0, success=True)
        self.assertFalse(assay.classify_stage_a(result)['meta_trigger'])

    def test_transport_parser_and_parent_shared_failures_are_not_modifier_faults(self):
        identity = assay.program(NEW_TASK)
        validation = {'scope_valid': True, 'validation_failure': None,
                      'child_source_hash': identity.hash, 'task_function_hash': identity.function_hash('improve')}
        value = stage(validation)
        failure = {'stage': 'program_execution', 'function': 'improve', 'mode': 'pilot_task',
                   'program_hash': identity.hash, 'function_hash': identity.function_hash('improve'),
                   'error_type': 'ValueError', 'error': 'provider parsing error'}
        value['child'].update(child_receipt={'error': {'type': 'ValueError'}}, records=[failure])
        self.assertFalse(assay.classify_stage_a(value)['meta_trigger'])
        failure['error_type'], failure['error'] = 'ProgramError', 'unsupported API call'
        value['child']['child_receipt'] = {'error': {'type': 'ProgramError'}}
        self.assertTrue(assay.classify_stage_a(value)['meta_trigger'])
        value['parent']['records'] = [copy.deepcopy(failure)]
        self.assertFalse(assay.classify_stage_a(value)['meta_trigger'])
        value['parent']['records'] = []
        value['child']['unresolved_unknown'] = True
        self.assertFalse(assay.classify_stage_a(value)['meta_trigger'])

    def test_fault_packet_is_compact_and_identical_for_future_controls(self):
        value = capsule()
        overlay = assay.public_overlay(value, case_for(value))
        failure = stage({'scope_valid': False, 'validation_failure': 'wrong_scope'})
        failure['revision_records'] = [{'stage': 'program_execution', 'context': {'huge': 'x' * 500000}}]
        compact = assay.compact_stage_a(failure)
        self.assertLess(len(json.dumps(compact)), 10000)
        old = assay.apply_overlay(value['context'], overlay, assay.budget(400000), stage_a=failure)
        new = assay.apply_overlay(value['context'], overlay, assay.budget(400000), stage_a=failure)
        self.assertEqual(old, new)
        self.assertEqual(old['allowed_edit_scope'], 'task_only')
        self.assertNotIn('Preserve the improve AST exactly', old['scoped_edit_contract'])

    def test_unexecuted_wrong_scope_source_cannot_receive_child_credit(self):
        proposal = assay.program(NEW_TASK)
        result = {'scope_valid': False, 'compile_valid': True, 'child_invoked': True,
            'execution_mode': 'current_method_fallback', 'child_source': NEW_TASK,
            'child_source_hash': proposal.hash, 'records': [{'stage': 'program_execution',
                'function': 'improve', 'mode': 'pilot_task', 'program_hash': assay.program(ANCHOR).hash,
                'function_hash': assay.program(ANCHOR).function_hash('improve')}]}
        self.assertFalse(assay.executed_child_matches(result))
        result.update(scope_valid=True, execution_mode='generated_descendant')
        self.assertFalse(assay.executed_child_matches(result))
        result['records'][0].update(program_hash=proposal.hash, function_hash=proposal.function_hash('improve'))
        self.assertTrue(assay.executed_child_matches(result))

    def test_postfreeze_regression_fallback_success_is_not_unexecuted_edit_gain(self):
        anchor, proposed = assay.program(ANCHOR), assay.program(NEW_TASK)
        def outcome(final):
            return {'source_checkpoint_hash': 'same', 'child_invoked': True, 'known_success': False,
                'known_goal_deficit': 2, 'best_after_revision': receipt(), 'best_total': final,
                'child_receipt': final, 'records': [
                    {'stage': 'program_execution', 'function': 'improve', 'mode': 'pilot_task',
                     'program_hash': anchor.hash, 'function_hash': anchor.function_hash('improve')},
                    {'stage': 'actual_evaluation', 'receipt': final}]}
        old, new = outcome(receipt()), outcome(receipt(0, success=True))
        new.update(child_source=NEW_TASK, child_source_hash=proposed.hash, compile_valid=True,
                   scope_valid=False, execution_mode='current_method_fallback')
        candidate = {'candidate_accepted': True, 'candidate_source': META,
            'candidate_source_hash': assay.program(META).hash, 'anchor_source_hash': anchor.hash}
        self.assertTrue(assay.strict.audit_pair(old, new, candidate, ANCHOR)['primary_meta_utility_gain'])
        self.assertFalse(assay.audit_pair(old, new, candidate, ANCHOR)['primary_meta_utility_gain'])

    def test_no_trigger_generation_opens_no_provider_and_skips_have_no_fake_score(self):
        value, result = capsule(), stage({'scope_valid': False, 'validation_failure': 'no_child'})
        def forbidden(*args, **kwargs):
            raise AssertionError('Provider must not be opened')
        candidate = assay.generation(case_for(value), value, assay.program(ANCHOR), {}, result,
                                     Path('unused'), None, forbidden, None)
        self.assertFalse(candidate['candidate_accepted'])
        skipped = assay.skipped_future(case_for(value), 'held_out', assay.program(ANCHOR), assay.budget(400000), 'no_hard_fault')
        self.assertIsNone(skipped['child_receipt'])
        self.assertEqual(skipped['cost']['physical_calls'], 0)
        self.assertEqual(skipped['future_status'], 'skipped')

    def test_real_stage_a_runs_child_and_parent_and_does_not_promote_no_effect(self):
        from v28_rsi.program_agent import ProgramAgent
        from v28_rsi.paired_oracle import ResponseBank
        value = capsule()
        def factory(folder, limits, **kwargs):
            provider = FakeProvider({'source': SAME_ACTION})
            return provider, provider
        args = SimpleNamespace(tokens=400000, deadline=datetime.now(timezone.utc) + timedelta(hours=1))
        rt = SimpleNamespace(Agent=ProgramAgent, environment=lambda task: FakeEnv(), Bank=ResponseBank)
        result = assay.stage_a(case_for(value), value, assay.program(ANCHOR),
            assay.public_overlay(value, case_for(value)), Path('unused'), args, factory, rt)
        self.assertTrue(result['edit_validation']['task_function_changed'])
        self.assertTrue(result['child']['child_invoked'])
        self.assertTrue(result['parent']['child_invoked'])
        self.assertFalse(result['meta_trigger'])
        self.assertEqual(result['prefix_cost']['prefix_replays'], 63)
        self.assertLessEqual(result['cost']['logical_calls'], 12)

    def test_shared_goal_bound_includes_generation_discoveries_hidden_by_error_rank(self):
        a = stage()
        a['child']['records'] = [{'stage': 'actual_evaluation', 'receipt': receipt(1, errors=('bad', 'bad'))}]
        generated = {'records': [{'stage': 'actual_evaluation', 'receipt': receipt(0, success=True)}]}
        shared = assay.shared_experience(a, generated)
        self.assertEqual(assay.strict.minimum_observed_goal(assay.receipts_in(shared)), 0)
        self.assertTrue(any(assay.strict.success(value) for value in assay.receipts_in(shared)))

    def test_prepare_only_main_does_not_enter_execution(self):
        deadline = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        prepared = (Path('source'), Path('out'), [{}], {}, {'source_denominator': 4, 'maximum_new_logical_calls': 48})
        with patch.object(assay, 'prepare', return_value=prepared), patch.object(assay, 'execute', side_effect=AssertionError):
            self.assertEqual(assay.main(['--run', 'fixture', '--deadline', deadline, '--prepare-only']), Path('out'))


if __name__ == '__main__':
    unittest.main()
