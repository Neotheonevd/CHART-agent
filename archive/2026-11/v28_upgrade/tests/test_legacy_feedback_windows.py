"""Mechanical window disclosure, not a diagnosis or empirical utility test."""
import copy
import json

import pytest

from test_declarative_agent import tmp_path
from legacy_feedback_windows import LABELS, legacy_visibility_disclosures
from run_strong_accumulation import digest, save


def source_fixture(root):
    actions = [{'requestor': 'user', 'name': 'action_' + str(i), 'arguments': {}}
               for i in range(10)]
    full = {'stage': 'actual_evaluation', 'receipt': {'proposal': {'changes': actions},
        'outcome': {'tool_results': [dict(a, mutating=True) for a in actions],
                    'public_diagnostics': {'state': 'final observed state'}}}}
    visible = copy.deepcopy(full)
    visible['receipt']['proposal']['changes'] = actions[:8]
    visible['receipt']['outcome']['tool_results'] = visible['receipt']['outcome']['tool_results'][:8]
    wrapper = {'training_label': 'training/train1_seed', 'source_record_hash': digest(full),
               'source_record_index': 0, 'source_truncated': True, 'observed_event': visible}
    event = {'record_hash': digest(wrapper), 'observed_event': wrapper}
    save(root / 'training/train1_seed/REPORT.json', {'records': [full]})
    for label in LABELS:
        save(root / 'learning' / label / 'PROPOSAL.json', {'raw': {'evidence_refs': [event['record_hash']]}})
        save(root / 'learning' / label / 'REPORT.json', {'records': [{'request': {'messages': [
            {'role': 'system', 'content': 'offline fixture'},
            {'role': 'user', 'content': json.dumps({'observed_process': {'events': [event]}})}]},
            'response': {}}]})
    return full


def test_complete_tail_is_disclosed_and_shared_citations_are_not_duplicated(tmp_path):
    full = source_fixture(tmp_path)
    result = legacy_visibility_disclosures(tmp_path)
    assert len(result['disclosures']) == 1
    assert result['required_record_hashes'] == [digest(full)]
    row = result['disclosures'][0]
    assert len(row['old_cited_input_events']) == len(LABELS)
    changes = next(s for s in row['sequence_views'] if s['field_path'][-1] == 'changes')
    assert changes['full_count'] == 10 and changes['old_visible_count'] == 8
    assert changes['full_last_tool'] == 'action_9' and changes['old_last_visible_tool'] == 'action_7'
    assert result['new_api_requests'] == 0


def test_old_citation_cannot_be_rebound_to_a_different_complete_record(tmp_path):
    full = source_fixture(tmp_path)
    full['receipt']['proposal']['changes'].reverse()
    save(tmp_path / 'training/train1_seed/REPORT.json', {'records': [full]})
    with pytest.raises(ValueError, match='complete record'):
        legacy_visibility_disclosures(tmp_path)


def test_an_old_visible_event_hash_is_verified(tmp_path):
    source_fixture(tmp_path)
    path = tmp_path / 'learning/common_A/REPORT.json'
    value = json.loads(path.read_text(encoding='utf-8'))
    payload = json.loads(value['records'][0]['request']['messages'][1]['content'])
    payload['observed_process']['events'][0]['observed_event']['source_truncated'] = False
    value['records'][0]['request']['messages'][1]['content'] = json.dumps(payload)
    save(path, value)
    with pytest.raises(ValueError, match='actual input hash'):
        legacy_visibility_disclosures(tmp_path)
