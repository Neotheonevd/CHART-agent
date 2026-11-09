import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import freeze_semantic_checkpoints as builder


class SemanticCheckpointTests(unittest.TestCase):
    def capsule(self, number, prefix, success=False):
        return {'context': {'phase': 'repair', 'incumbent': {'outcome': {'success': success}},
                            'observations': [], 'sequence': number},
                'prior_trials': [{'proposal': {'changes': []}, 'actual_round': number}],
                'prefix_records': copy.deepcopy(prefix), 'source_program': 'frozen source',
                'source_program_hash': 'one method', 'prefix_model_calls': number}

    def test_tape_stops_before_unseen_request_and_charges_only_actual_tape(self):
        tape = builder.RecordedProvider([{'request': {'x': 1}, 'response': {'y': 2}, 'tokens': 7}])
        with self.assertRaises(builder.StopReplay):
            tape.generate({'x': 2})
        self.assertEqual((tape.calls, tape.used_tokens), (0, 0))
        result = tape.generate({'x': 1})
        result['y'] = 9
        self.assertEqual(tape.rows[0]['response']['y'], 2)
        self.assertEqual((tape.calls, tape.used_tokens), (1, 7))
        with self.assertRaises(builder.StopReplay):
            tape.generate({'x': 1})

    def test_full_paid_tape_rejects_reuse_and_changed_receipt(self):
        record = {'stage': 'live_improvement:ask', 'request': {'q': 1}, 'response': {'candidates': []}}
        saved = {'records': [record], 'calls': 1, 'new_calls': 1,
                 'logical_model_tokens': 9, 'new_tokens': 9}
        ledger = {'calls': 1, 'used_tokens': 9, 'receipts': [{'status': 'COMPLETE',
                  'usage': {'total_tokens': 9}, 'parsed_response_hash': builder.digest(record['response'])}]}
        self.assertEqual(builder.physical_tape(saved, ledger)[0]['tokens'], 9)
        changed = copy.deepcopy(saved)
        changed['records'][0]['response']['candidates'] = [1]
        with self.assertRaisesRegex(builder.UnreliableReplay, 'parsed-response hash'):
            builder.physical_tape(changed, ledger)
        reused = copy.deepcopy(saved)
        reused['records'][0]['response_reused_across_arms'] = {'origin_arm': 'other'}
        with self.assertRaisesRegex(builder.UnreliableReplay, 'actual independent paid'):
            builder.physical_tape(reused, ledger)

    def test_select_earliest_witness_then_next_two_actual_contexts(self):
        claim = {'stage': 'live_improvement:ask', 'response': {'candidates': []}}
        witness = {'record_index': 1, 'claim_record_hash': builder.digest(claim)}
        captures = [self.capsule(0, []), self.capsule(1, [{'a': 1}, claim]),
                    self.capsule(2, [{'a': 1}, claim, {'later': 2}]),
                    self.capsule(3, [{'a': 1}, claim, {'later': 3}]),
                    self.capsule(4, [{'a': 1}, claim, {'later': 4}], success=True)]
        original = copy.deepcopy(captures)
        selected, accepted, count, distinct = builder.select_checkpoints(captures, [witness], 'hidden_task_id')
        self.assertEqual([x['context']['sequence'] for x in selected], [1, 2, 3])
        self.assertEqual((count, distinct), (5, 5))
        self.assertEqual(accepted, [witness])
        self.assertEqual(captures, original)
        self.assertNotIn('verified_semantic_witness', selected[0]['context'])
        self.assertNotIn('evidence', selected[0]['context'])

    def test_insufficient_real_future_excludes_instead_of_constructing(self):
        claim = {'claim': 'already occurred'}
        witness = {'record_index': 0, 'claim_record_hash': builder.digest(claim)}
        captures = [self.capsule(0, []), self.capsule(1, [claim]),
                    self.capsule(2, [claim, {'later': 2}])]
        with self.assertRaisesRegex(builder.UnreliableReplay, 'only 1 later genuine'):
            builder.select_checkpoints(captures, [witness], '')
        with self.assertRaisesRegex(builder.UnreliableReplay, 'Encoded task ID'):
            builder.select_checkpoints(captures, [witness], 'repair')

    def test_witness_pins_record_request_method_and_exact_reason(self):
        with tempfile.TemporaryDirectory(prefix='semantic_test_', dir=Path(__file__).parent) as temporary:
            source = Path(temporary)
            path = source / 'repair/case/strong_fixed.json'
            path.parent.mkdir(parents=True)
            invocation = {'stage': 'program_execution', 'function': 'improve', 'mode': 'live_improvement',
                          'program_hash': 'p', 'function_hash': 'f'}
            claim = {'program_hash': 'p', 'request': {'visible': 'evidence'},
                     'response': {'candidates': [{'reason': 'An exact "quoted" false premise.'}]}}
            saved = {'records': [invocation, claim]}
            path.write_text(json.dumps(saved), encoding='utf-8')
            witness = {'case_id': 'case', 'dataset': 'repair', 'arm': 'strong_fixed', 'status': 'verified',
                       'source_prediction_relative_path': 'repair/case/strong_fixed.json',
                       'source_prediction_sha256': builder.sha(path), 'record_index': 1, 'candidate_index': 0,
                       'claim_quote': '"quoted" false premise', 'claim_record_hash': builder.digest(claim),
                       'claim_request_hash': builder.digest(claim['request']), 'invocation_record_index': 0,
                       'active_program_hash': 'p', 'active_improve_function_hash': 'f'}
            document = {'run': source.name, 'source_freeze_manifest_sha256': 'frozen', 'witnesses': [witness]}
            result, statuses = builder.validated_witnesses(document, {'case_id': 'case'}, path, saved, source, 'frozen')
            self.assertEqual((result, statuses), ([witness], ['verified']))
            wrong = copy.deepcopy(document)
            wrong['witnesses'][0]['claim_record_hash'] = 'changed'
            with self.assertRaisesRegex(builder.UnreliableReplay, 'claim record/request changed'):
                builder.validated_witnesses(wrong, {'case_id': 'case'}, path, saved, source, 'frozen')


if __name__ == '__main__':
    unittest.main()
