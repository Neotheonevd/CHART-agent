"""Provenance/anchor contracts on synthetic immutable public sources only."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from audit_source_provenance import digest, sha, validate_source
from v28_rsi.core import original


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def card(agent, step, text, *, speaker=None, window=None):
    recorded = speaker or agent
    return {'id': 'H' + hashlib.sha256((agent.casefold() + '\0' + str(step)).encode()).hexdigest()[:10],
            'agent': agent, 'step': step, 'recorded_speaker': recorded,
            'speaker_conflict': recorded.casefold() != agent.casefold(),
            'source_total_chars': len(text),
            'source_windows': [{'offset': 0, 'content': text if window is None else window, 'partial': window is not None}],
            'explanations': []}


class SourceProvenanceTests(unittest.TestCase):
    def fixture(self, *, short_window=False, flag=True, mutate_payload=None):
        temporary = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent, prefix='source_provenance_test_')
        self.addCleanup(temporary.cleanup)
        work = Path(temporary.name)
        root, folder = work / 'source', work / 'source/trail/fixture-case'
        history = [{'name': 'Agent (analysis)', 'content': 'visible action; later terminal evidence.'},
                   {'name': 'Tool', 'content': 'Observed fixture tool response.'}]
        public = {'question': 'Synthetic source contract fixture.', 'history': history}
        metadata = {'span_ids': {0: 'span-a', 1: 'span-b'}, 'metric': 'fixture'}
        raw = work / 'raw_trace.json'
        write(raw, {'sanitized_fixture': public})
        row = {'dataset': 'trail', 'case_id': 'fixture-case', 'path': str(raw),
               'source_sha256': sha(raw), 'public_sha256': digest(public)}
        cards = [card('Agent', 0, history[0]['content'], window='visible action;' if short_window else None),
                 card('Tool', 1, history[1]['content'])]
        if short_window:
            # The quote is genuinely present in another card at the SAME step.
            # That cannot rescue the selected card's failed exact quote audit.
            cards.append(card('Alternative', 0, history[0]['content'], speaker='Agent'))
        payload = {'task': public['question'], 'reference_task_answer': None, 'indexing': 'original zero based',
                   'event_cards': cards,
                   'evidence': [{'id': 'E0', 'step': 0, 'offset': 0, 'content': history[0]['content']}],
                   'source_observations': [{'id': 'Q0', 'step': 0, 'offset': 0, 'content': 'visible action;',
                                            'public_speaker': history[0]['name']}]}
        if mutate_payload:
            mutate_payload(payload)
        request = original.make_request(row['case_id'], payload)
        decision = {'agent': 'Agent', 'step': 0, 'selected_candidate_id': cards[0]['id'],
                    'selected_event': {'source_step': 0, 'quote': 'terminal evidence'},
                    'reason': 'Source-audit engineering fixture.'}
        legacy = {'decision': decision, 'records': [{'stage': 'original_v28_comparison',
                                                    'request': request, 'response': copy.deepcopy(decision)}]}
        if flag != 'omit':
            legacy['source_anchor_valid'] = flag
        write(root / 'cohort.json', {'rows': [row]})
        write(folder / 'public.json', public)
        write(folder / 'metadata.json', metadata)
        write(folder / 'checkpoint.json', request)
        write(folder / 'legacy.json', legacy)
        write(root / 'PREDICTIONS_FROZEN.json', {'trail/fixture-case/legacy.json': sha(folder / 'legacy.json')})
        return root, folder, row, public, metadata

    def validate(self, fixture):
        root, folder, row, public, metadata = fixture
        return validate_source(row, folder, root, public, metadata)

    def test_valid_source_and_strict_quote_pass_without_changing_any_artifact(self):
        fixture = self.fixture()
        root, folder, row, public, metadata = fixture
        before = {str(path.relative_to(root)): sha(path) for path in root.rglob('*.json')}
        public_before, metadata_before = copy.deepcopy(public), copy.deepcopy(metadata)
        result = self.validate(fixture)
        self.assertTrue(result['immutable_source_chain_valid'])
        self.assertTrue(result['source_anchor_valid'])
        self.assertTrue(result['ready_for_inference'])
        self.assertEqual(result['checks']['cohort_file_frozen_hash']['status'], 'not_recorded')
        self.assertFalse(result['checks']['cohort_file_frozen_hash']['blocking'])
        self.assertEqual(before, {str(path.relative_to(root)): sha(path) for path in root.rglob('*.json')})
        self.assertEqual(public, public_before)
        self.assertEqual(metadata, metadata_before)

    def test_real_same_step_quote_in_other_card_does_not_reanchor_the_prediction(self):
        fixture = self.fixture(short_window=True, flag=False)
        root, folder, row, public, metadata = fixture
        original_checkpoint = (folder / 'checkpoint.json').read_bytes()
        legacy = json.loads((folder / 'legacy.json').read_text(encoding='utf-8'))
        result = self.validate(fixture)
        self.assertTrue(result['immutable_source_chain_valid'])
        self.assertFalse(result['source_anchor_valid'])
        self.assertFalse(result['ready_for_inference'])
        self.assertEqual(result['checks']['strict_retained_decision']['status'], 'invalid')
        self.assertEqual(result['checks']['legacy_source_anchor_flag']['status'], 'invalid')
        self.assertEqual(result['retained_decision'], legacy['decision'])
        self.assertEqual((folder / 'checkpoint.json').read_bytes(), original_checkpoint)

    def test_unrecorded_optional_flag_is_reported_and_does_not_invent_a_hash(self):
        fixture = self.fixture(flag='omit')
        result = self.validate(fixture)
        self.assertTrue(result['immutable_source_chain_valid'])
        self.assertTrue(result['source_anchor_valid'])
        self.assertEqual(result['checks']['legacy_source_anchor_flag']['status'], 'not_recorded')
        self.assertNotIn('expected', result['checks']['cohort_file_frozen_hash'])

    def test_missing_required_row_hashes_are_not_recorded_and_fail_closed(self):
        fixture = self.fixture()
        root, folder, row, public, metadata = fixture
        row.pop('source_sha256')
        row.pop('public_sha256')
        write(root / 'cohort.json', {'rows': [row]})
        result = self.validate(fixture)
        self.assertFalse(result['immutable_source_chain_valid'])
        self.assertFalse(result['ready_for_inference'])
        for name in ('raw_source_hash', 'current_public_hash', 'stored_public_hash'):
            self.assertEqual(result['checks'][name]['status'], 'not_recorded')
            self.assertNotIn('expected', result['checks'][name])

    def test_missing_frozen_legacy_or_changed_legacy_is_fatal(self):
        for kind in ('missing_manifest_entry', 'changed_file'):
            with self.subTest(kind=kind):
                fixture = self.fixture()
                root, folder, row, public, metadata = fixture
                if kind == 'missing_manifest_entry':
                    write(root / 'PREDICTIONS_FROZEN.json', {})
                else:
                    legacy = json.loads((folder / 'legacy.json').read_text(encoding='utf-8'))
                    legacy['decision']['reason'] = 'Changed after freezing'
                    write(folder / 'legacy.json', legacy)
                result = self.validate(fixture)
                self.assertFalse(result['immutable_source_chain_valid'])
                self.assertFalse(result['ready_for_inference'])
                self.assertTrue(any(issue['code'] == 'frozen_legacy_hash' and issue['severity'] == 'fatal'
                                    for issue in result['issues']))

    def test_checkpoint_must_equal_frozen_original_comparison_even_if_cards_are_unchanged(self):
        fixture = self.fixture()
        root, folder, row, public, metadata = fixture
        request = json.loads((folder / 'checkpoint.json').read_text(encoding='utf-8'))
        request['messages'][1]['content'] += '\n'
        write(folder / 'checkpoint.json', request)
        result = self.validate(fixture)
        self.assertFalse(result['immutable_source_chain_valid'])
        self.assertEqual(result['checks']['checkpoint_frozen_request_identity']['status'], 'invalid')

    def test_raw_public_and_native_span_map_changes_are_detected(self):
        for kind in ('raw_bytes', 'history_name', 'span_map'):
            with self.subTest(kind=kind):
                fixture = self.fixture()
                root, folder, row, public, metadata = fixture
                if kind == 'raw_bytes':
                    Path(row['path']).write_text('Changed raw source', encoding='utf-8')
                    code = 'raw_source_hash'
                elif kind == 'history_name':
                    public['history'][0]['name'] = 'Different agent'
                    code = 'current_public_hash'
                else:
                    metadata['span_ids'] = {0: 'span-b', 1: 'span-a'}
                    code = 'metadata_identity'
                result = self.validate(fixture)
                self.assertFalse(result['immutable_source_chain_valid'])
                self.assertFalse(result['ready_for_inference'])
                self.assertEqual(result['checks'][code]['status'], 'invalid')

    def test_frozen_card_and_evidence_must_still_match_exact_original_step_and_offset(self):
        mutations = {
            'card_speaker': lambda p: p['event_cards'][0].update(recorded_speaker='Wrong speaker'),
            'card_length': lambda p: p['event_cards'][0].update(source_total_chars=999),
            'card_window': lambda p: p['event_cards'][0]['source_windows'][0].update(offset=1),
            'evidence_offset': lambda p: p['evidence'][0].update(offset=1),
            'evidence_step': lambda p: p['evidence'][0].update(step=1),
            'source_observation': lambda p: p['source_observations'][0].update(step=1)}
        for name, mutation in mutations.items():
            with self.subTest(kind=name):
                result = self.validate(self.fixture(mutate_payload=mutation))
                self.assertFalse(result['immutable_source_chain_valid'])
                self.assertFalse(result['ready_for_inference'])

    def test_source_case_manifest_and_raw_paths_cannot_escape_the_declared_identity(self):
        fixture = self.fixture()
        root, folder, row, public, metadata = fixture
        result = validate_source(row, folder.parent, root, public, metadata)
        self.assertFalse(result['immutable_source_chain_valid'])
        self.assertEqual(result['checks']['case_path']['status'], 'invalid')
        manifest = json.loads((root / 'PREDICTIONS_FROZEN.json').read_text(encoding='utf-8'))
        manifest['../outside.json'] = 'a' * 64
        write(root / 'PREDICTIONS_FROZEN.json', manifest)
        result = self.validate(fixture)
        self.assertFalse(result['immutable_source_chain_valid'])
        self.assertEqual(result['checks']['frozen_manifest_paths']['status'], 'invalid')
        self.assertNotIn('raw_source_sha256', result['fingerprints'])


if __name__ == '__main__':
    unittest.main()
