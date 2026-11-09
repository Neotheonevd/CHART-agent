import copy
import json
from pathlib import Path
import tempfile
import unittest

from audit_meta_utility import audit, audit_pair, member, sha
import hashlib


ANCHOR = '''def improve(ctx, api):
    return {"changes":ctx["changes"]}
def revise(ctx, api):
    return {"source":None}
'''
META = ANCHOR.replace('return {"source":None}', 'return {"source":ctx.get("source")}')
TASK = ANCHOR.replace('ctx["changes"]', 'ctx["changes"][:1]')


def source_hash(source):
    return hashlib.sha256(source.encode('utf-8')).hexdigest()


def receipt(deficit, *, success=False, errors=(), name='plan'):
    return {'proposal': {'changes': [name]},
            'outcome': {'absolute_error': deficit + len(errors), 'errors': list(errors), 'success': success}}


def candidate():
    return {'candidate_accepted': True, 'candidate_source': META,
            'candidate_source_hash': source_hash(META), 'anchor_source_hash': source_hash(ANCHOR),
            'cost': {'logical_calls': 1, 'logical_tokens': 10, 'physical_calls': 1,
                     'physical_tokens': 10, 'new_replays': 0, 'new_queries': 0, 'unknown_reserved_tokens': 0}}


def branch(final, *, changed=False, revision=(), task=()):
    baseline = receipt(4)
    records = [{'stage': 'program_execution', 'function': 'revise', 'mode': 'pilot_revision'}]
    records += [{'stage': 'actual_evaluation', 'receipt': value} for value in revision]
    records += [{'stage': 'program_execution', 'function': 'improve', 'mode': 'pilot_task'}]
    records += [{'stage': 'actual_evaluation', 'receipt': value} for value in task]
    return {'source_checkpoint_hash': 'same-frozen-state', 'child_invoked': True,
            'child_source': TASK if changed else None, 'child_source_hash': source_hash(TASK) if changed else None,
            'child_receipt': final, 'best_after_revision': revision[-1] if revision else baseline,
            'best_total': final, 'records': records, 'known_success': False, 'known_goal_deficit': 4,
            'cost': {'logical_calls': 2, 'logical_tokens': 20, 'physical_calls': 2,
                     'physical_tokens': 20, 'new_replays': len(revision) + len(task),
                     'new_queries': 0, 'unknown_reserved_tokens': 0}}


class MetaUtilityAuditTests(unittest.TestCase):
    def test_old_internal_success_blocks_false_child_return_gain(self):
        old = branch(receipt(1), task=[receipt(0, success=True), receipt(1)])
        # Even an erroneously weak saved best_total cannot hide an actual success.
        new = branch(receipt(0, success=True, name='new'), changed=True,
                     task=[receipt(0, success=True, name='new')])
        result = audit_pair(old, new, candidate(), ANCHOR)
        self.assertTrue(result['old']['actual_best_total']['success'])
        self.assertFalse(result['primary_meta_utility_gain'])

    def test_revision_immediate_success_is_separate_from_next_child_utility(self):
        good = receipt(0, success=True)
        old = branch(receipt(2), task=[receipt(2)])
        new = branch(good, changed=True, revision=[good], task=[copy.deepcopy(good)])
        result = audit_pair(old, new, candidate(), ANCHOR)
        self.assertTrue(result['new']['revision_terminal_discovery_beyond_known'])
        self.assertFalse(result['new']['task_terminal_discovery_beyond_revision'])
        self.assertFalse(result['primary_meta_utility_gain'])

    def test_real_changed_child_success_beyond_both_controls_counts(self):
        old = branch(receipt(2), task=[receipt(2)])
        good = receipt(0, success=True, name='new')
        new = branch(good, changed=True, task=[good])
        result = audit_pair(old, new, candidate(), ANCHOR)
        self.assertTrue(result['primary_terminal_gain'])
        self.assertTrue(result['primary_meta_utility_gain'])
        new['child_source'] = None
        self.assertFalse(audit_pair(old, new, candidate(), ANCHOR)['primary_meta_utility_gain'])

    def test_fewer_tool_errors_without_goal_progress_do_not_count(self):
        old = branch(receipt(1, errors=['bad']), task=[receipt(1, errors=['bad'])])
        new = branch(receipt(1, name='clean'), changed=True, task=[receipt(1, name='clean')])
        result = audit_pair(old, new, candidate(), ANCHOR)
        self.assertFalse(result['primary_goal_deficit_gain'])
        self.assertFalse(result['primary_meta_utility_gain'])

    def test_partial_goal_progress_beyond_old_and_prechild_counts(self):
        old = branch(receipt(2), task=[receipt(2)])
        new = branch(receipt(1, name='improved'), changed=True, task=[receipt(1, name='improved')])
        result = audit_pair(old, new, candidate(), ANCHOR)
        self.assertTrue(result['primary_goal_deficit_gain'])
        self.assertFalse(result['primary_terminal_gain'])

    def test_absolute_error_ranking_cannot_hide_a_better_observed_goal(self):
        noisy_better_goal = receipt(1, errors=['bad one','bad two'])
        clean_worse_goal = receipt(2)
        new_task = receipt(1, name='cleaned')
        for hidden_in in ('old_task', 'new_revision'):
            with self.subTest(hidden_in=hidden_in):
                old = branch(clean_worse_goal, task=[clean_worse_goal])
                new = branch(new_task, changed=True, task=[new_task])
                if hidden_in == 'old_task':
                    old = branch(clean_worse_goal, task=[noisy_better_goal, clean_worse_goal])
                else:
                    new = branch(new_task, changed=True, revision=[noisy_better_goal, clean_worse_goal], task=[new_task])
                result = audit_pair(old, new, candidate(), ANCHOR)
                self.assertFalse(result['primary_goal_deficit_gain'])
                self.assertFalse(result['primary_meta_utility_gain'])

    def test_unknown_failure_stays_a_nonwinning_pair(self):
        old = branch(receipt(2), task=[receipt(2)])
        failed = {'error': {'type': 'UnknownResult'}, 'outcome': {'success': False}}
        new = branch(failed, changed=True)
        result = audit_pair(old, new, candidate(), ANCHOR)
        self.assertFalse(result['new']['task_phase_best']['usable'])
        self.assertFalse(result['primary_meta_utility_gain'])

    def test_hash_failure_preserves_denominator_and_generation_cost_once(self):
        def write(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding='utf-8')

        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='meta_audit_test_') as temporary:
            root = Path(temporary)
            source, study = root / 'source', root / 'pilot'
            selected = [{'case_id': 'case'}]
            write(source / 'META_CHECKPOINTS.json', {'cases': selected})
            source_manifest = {'META_CHECKPOINTS.json': sha(source / 'META_CHECKPOINTS.json')}
            write(source / 'CHECKPOINTS_FROZEN.json', source_manifest)
            protocol = {'args': {'source': 'source'}, 'code': {}, 'selected_cases': 1,
                        'selected_case_ids': ['case'], 'anchor_source': ANCHOR,
                        'anchor_source_hash': source_hash(ANCHOR),
                        'source_index_sha256': sha(source / 'META_CHECKPOINTS.json'),
                        'source_manifest_sha256': sha(source / 'CHECKPOINTS_FROZEN.json'),
                        'branch_budget': {'calls': 3, 'tokens': 1000, 'replays': 4, 'queries': 4}}
            write(study / 'protocol.json', protocol)
            write(study / 'FROZEN_CASE_SELECTION.json', selected)
            write(study / 'case/candidate.json', candidate())
            predictions = {'case/candidate.json': sha(study / 'case/candidate.json')}
            for checkpoint in ('support_2', 'held_out'):
                for label in ('old', 'new'):
                    value = branch(receipt(2), task=[receipt(2)]) if label == 'old' else branch(
                        receipt(0, success=True), changed=True, task=[receipt(0, success=True)])
                    path = study / 'case' / checkpoint / (label + '.json')
                    write(path, value)
                    predictions[str(path.relative_to(study))] = sha(path)
            write(study / 'PREDICTIONS_FROZEN.json', predictions)
            write(study / 'CANDIDATES_FROZEN.json', {'case/candidate.json': predictions['case/candidate.json']})
            initial = audit(study)
            self.assertEqual(initial['selected_assay_denominator'], 2)
            self.assertEqual(initial['summary']['primary_terminal_gains'], 2)
            self.assertEqual(initial['total_generation_cost_once']['logical_calls'], 1)
            self.assertEqual(initial['total_cost_including_generation_once']['logical_calls'], 9)
            write(study / 'case/held_out/new.json', {'tampered': True})
            later = audit(study)
            self.assertEqual(later['selected_assay_denominator'], 2)
            self.assertEqual(len(later['rows']), 2)
            self.assertFalse(later['rows'][1]['integrity_valid'])
            self.assertFalse(later['rows'][1]['primary_meta_utility_gain'])
            self.assertEqual(later['summary']['primary_terminal_gains'], 1)
            self.assertFalse(later['cost_totals_complete'])

    def test_frozen_member_cannot_escape_study(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='meta_audit_test_') as temporary:
            with self.assertRaises(ValueError):
                member(Path(temporary), '../outside.json')
            with self.assertRaises(ValueError):
                member(Path(temporary), 'C:\\outside.json')


if __name__ == '__main__':
    unittest.main()
