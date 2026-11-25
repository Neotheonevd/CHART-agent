"""Real source-entry guard integration; synthetic files, no labels or API."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import run_role_study as runner
import test_source_provenance as source_fixtures
from audit_source_provenance import sha


class SourceEntryGuardTests(unittest.TestCase):
    ARMS = ('historical_fixed', 'strong_fixed', 'fixed_meta', 'recursive', 'sham_recursive', 'allocation_control')

    def fixture(self, *, anchor_bad):
        fixture = source_fixtures.SourceProvenanceTests.fixture(self, short_window=anchor_bad, flag=not anchor_bad)
        root, folder, row, public, metadata = fixture
        legacy_path = folder / 'legacy.json'
        legacy = json.loads(legacy_path.read_text(encoding='utf-8'))
        legacy['error_mode'] = 'Synthetic public taxonomy output'
        legacy['trail_full'] = {'errors': [{'category': 'Language-only', 'location': 'span-a',
                                          'evidence': 'visible action;', 'description': 'Synthetic earlier prediction.'}]}
        source_fixtures.write(legacy_path, legacy)
        source_fixtures.write(root / 'PREDICTIONS_FROZEN.json', {'trail/fixture-case/legacy.json': sha(legacy_path)})
        return fixture, legacy

    def invoke_guard(self, fixture, *, expected_chain):
        root, folder, row, public, metadata = fixture
        out = root.parent / 'guard-output'
        raw_before = Path(row['path']).read_bytes()
        source_before = {str(path.relative_to(root)): sha(path) for path in root.rglob('*.json')}
        args = SimpleNamespace(arms=self.ARMS, common_first=False, calls=22, tokens=100000,
                               deadline=None, shared_oracle=True, trail_native=True, seed='staged_evidence',
                               replays=0, queries=0, rounds=1, neutral_parents=0)
        with (mock.patch.object(runner, 'load_public', return_value=(copy.deepcopy(public), copy.deepcopy(metadata))) as loader,
              mock.patch.object(runner, 'provider') as factory,
              mock.patch.object(runner, 'NativeOutputProvider') as native_factory,
              mock.patch.object(runner, 'compile_native_output', side_effect=AssertionError('No native model dispatch')) as native,
              mock.patch.object(runner, 'classify_mode', side_effect=AssertionError('No category model dispatch')) as category,
              mock.patch.object(runner, 'score_frozen', side_effect=AssertionError('No label access')) as scorer):
            factory.return_value.generate.side_effect = AssertionError('No transport dispatch')
            runner.one_case(row, args, root, out, set())
            loader.assert_called_once_with(row)
            factory.assert_not_called()
            factory.return_value.generate.assert_not_called()
            native_factory.assert_not_called()
            native.assert_not_called()
            category.assert_not_called()
            scorer.assert_not_called()
        target = out / row['dataset'] / row['case_id']
        validation = json.loads((target / 'SOURCE_ENTRY_VALIDATION.json').read_text(encoding='utf-8'))
        self.assertFalse(validation['ready_for_inference'])
        self.assertEqual(validation['immutable_source_chain_valid'], expected_chain)
        self.assertFalse((target / 'COMMON_CONTEXT.json').exists())
        self.assertEqual(list(target.rglob('api.json')), [])
        outputs = {}
        for arm in self.ARMS:
            path = target / (arm + '.json')
            self.assertTrue(path.is_file(), 'Blocked arms must remain in the prediction denominator')
            result = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(result['arm'], arm)
            self.assertEqual(result['phase'], 'diagnosis')
            self.assertTrue(result['source_anchor_contract_failed'])
            self.assertEqual(result['immutable_source_chain_valid'], expected_chain)
            self.assertTrue(result['retained_without_new_evaluation'])
            self.assertEqual(result['error_type'], 'SOURCE_ANCHOR_CONTRACT_FAILURE')
            for name in ('calls', 'new_calls', 'new_tokens', 'logical_model_tokens', 'replays'):
                self.assertEqual(result[name], 0)
            for name in ('adopted', 'updates', 'records', 'meta_continuation_probes'):
                self.assertEqual(result[name], [])
            self.assertIn('not an RSI result', result['scope'])
            outputs[arm] = result
        self.assertEqual(len(outputs), len(self.ARMS))
        self.assertEqual(source_before, {str(path.relative_to(root)): sha(path) for path in root.rglob('*.json')})
        self.assertEqual(Path(row['path']).read_bytes(), raw_before)
        return outputs, validation

    def test_anchor_bad_source_preserves_original_point_and_native_outputs_for_every_arm_without_provider(self):
        fixture, legacy = self.fixture(anchor_bad=True)
        outputs, validation = self.invoke_guard(fixture, expected_chain=True)
        self.assertFalse(validation['source_anchor_valid'])
        for result in outputs.values():
            self.assertEqual(result['decision'], legacy['decision'])
            self.assertEqual(result['original_source_prediction'], legacy['decision'])
            self.assertEqual(result['error_mode'], legacy['error_mode'])
            self.assertEqual(result['trail_full'], legacy['trail_full'])

    def test_chain_bad_source_keeps_point_only_as_untrusted_original_and_blocks_all_arm_dispatch(self):
        fixture, legacy = self.fixture(anchor_bad=False)
        root, folder, row, public, metadata = fixture
        # A changed checkpoint is not rescued merely because its JSON meaning
        # and selected quote are still parseable. The frozen request is exact.
        checkpoint_path = folder / 'checkpoint.json'
        checkpoint = json.loads(checkpoint_path.read_text(encoding='utf-8'))
        checkpoint['messages'][1]['content'] += '\n'
        source_fixtures.write(checkpoint_path, checkpoint)
        outputs, validation = self.invoke_guard(fixture, expected_chain=False)
        self.assertTrue(validation['source_anchor_valid'])
        self.assertEqual(validation['checks']['checkpoint_frozen_request_identity']['status'], 'invalid')
        for result in outputs.values():
            self.assertIsNone(result['decision'])
            self.assertEqual(result['original_source_prediction'], legacy['decision'])
            self.assertNotIn('error_mode', result)
            self.assertNotIn('trail_full', result)


if __name__ == '__main__':
    unittest.main()
