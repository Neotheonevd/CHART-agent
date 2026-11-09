"""Mechanical old-window/full-record comparisons; no causal interpretation."""
import json
from pathlib import Path

from v28_rsi.core import digest


LABELS = ('common_A', 'fixed_one', 'fixed_two', 'recursive_meta', 'recursive_child')
SEQUENCE_FIELDS = {'changes', 'interventions_executed', 'tool_results'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sequences(value, path=()):
    found = {}
    if isinstance(value, dict):
        for key, child in value.items():
            child_path = (*path, key)
            if key in SEQUENCE_FIELDS and isinstance(child, list):
                found[child_path] = child
            else:
                found.update(sequences(child, child_path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            found.update(sequences(child, (*path, index)))
    return found


def _names(items):
    return [item.get('name') if isinstance(item, dict) else None for item in items]


def legacy_visibility_disclosures(source):
    """Resolve only actually cited inputs to their immutable full source event.

    The caller pins source prediction/code manifests before using this helper.
    Here record hashes and each old input event hash are independently checked.
    No actual task identifiers or entity argument values are exported.
    """
    source = Path(source)
    grouped = {}
    for label in LABELS:
        report_path = source / 'learning' / label / 'REPORT.json'
        proposal = read(source / 'learning' / label / 'PROPOSAL.json')
        cited = set(proposal['raw'].get('evidence_refs', []))
        for row in read(report_path)['records']:
            if 'request' not in row or row.get('response') is None:
                continue
            payload = json.loads(row['request']['messages'][1]['content'])
            for event in payload.get('observed_process', {}).get('events', []):
                if event.get('record_hash') not in cited:
                    continue
                wrapper = event['observed_event']
                if digest(wrapper) != event['record_hash']:
                    raise ValueError('An old cited input event differs from its actual input hash')
                training_label = wrapper.get('training_label')
                raw_hash = wrapper.get('source_record_hash')
                index = wrapper.get('source_record_index')
                if not training_label or not raw_hash:
                    continue  # A prior generated output is a claim, not a task observation.
                if training_label not in {'training/train0_seed', 'training/train1_seed', 'training/train1_common_A'}:
                    raise ValueError('Unexpected host source in old learning input')
                records = read(source / training_label / 'REPORT.json')['records']
                if type(index) is not int or not 0 <= index < len(records) or digest(records[index]) != raw_hash:
                    raise ValueError('Cited source event does not match its complete record')
                raw = records[index]
                visible = wrapper['observed_event']
                full_sequences, shown_sequences = sequences(raw), sequences(visible)
                key = (training_label, index, raw_hash)
                if key not in grouped:
                    rows = []
                    for path, full in full_sequences.items():
                        shown = shown_sequences.get(path)
                        if shown is None:
                            continue
                        rows.append({'field_path': list(path), 'full_count': len(full),
                            'old_visible_count': len(shown), 'full_ordered_tool_names': _names(full),
                            'old_visible_ordered_tool_names': _names(shown),
                            'same_complete_sequence': full == shown,
                            'full_last_tool': _names(full)[-1] if full else None,
                            'old_last_visible_tool': _names(shown)[-1] if shown else None})
                    grouped[key] = {'kind': 'legacy_visibility_comparison',
                        'source_label': training_label, 'source_record_index': index,
                        'source_record_hash': raw_hash, 'source_stage': raw.get('stage'),
                        'sequence_views': rows, 'old_cited_input_events': [],
                        'scope': 'These are mechanical visibility/count/order facts. An old prefix is not a complete plan. '
                                 'No causal effect, applicability, or task answer is asserted.'}
                grouped[key]['old_cited_input_events'].append({'learning_label': label,
                    'input_event_hash': event['record_hash'],
                    'source_truncated': bool(wrapper.get('source_truncated')),
                    'feedback_truncated': bool(wrapper.get('feedback_truncated'))})
    result = list(grouped.values())
    return {'disclosures': result,
            'required_record_hashes': sorted({item['source_record_hash'] for item in result}),
            'new_api_requests': 0,
            'scope': 'Source52 old updater attempts linked to complete original evidence, not a human-written diagnosis.'}
