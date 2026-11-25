"""Host-only aggregate audit of frozen attribution decisions and overrides."""

import argparse
from collections import Counter
import hashlib
import json

from argus_formal32_bridge import read, root, status


def frozen_predictions(folder, arm):
    prefix = arm.upper()
    data = (folder / f'{prefix}_PREDICTIONS.json').read_bytes()
    expected = read(folder / f'{prefix}_FROZEN.json')['sha256']
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'{arm} predictions differ from their freeze')
    return json.loads(data)


def audit(study):
    if status(study)['status'] != 'complete':
        raise ValueError('This audit requires a complete frozen study')
    folder = root(study)
    protocol = read(folder / 'PAIRED_PROTOCOL.json')
    predictions = {arm: frozen_predictions(folder, arm) for arm in protocol['arms']}
    # Open attribution labels only after every arm has passed its freeze check.
    gold = [read(row['source_path']) for row in protocol['cases']]
    aggregate = {}
    for arm, rows in predictions.items():
        counts = Counter()
        for row, result, label in zip(protocol['cases'], rows, gold, strict=True):
            if result['case'] != row['case']:
                raise ValueError(f'{arm} predictions are out of cohort order')

            def joint(choice):
                return bool(choice and choice.get('agent') == label['mistake_agent']
                            and str(choice.get('step')) == str(label['mistake_step']))

            selected = joint(result['decision'])
            support = result.get('prediction_support') or {}
            counts['observed_reads'] += any(item.get('status') == 'read' for item in result.get('reads', []))
            counts['separating_evidence'] += bool(support.get('separating'))
            counts['joint'] += selected
            counts['errors'] += bool(result['errors'])
            counts['correct_in_pool_not_selected'] += not selected and any(joint(choice) for choice in result['native_candidates'])
            if result.get('scored_reattribution'):
                counts['overrides'] += 1
                comparison = result.get('comparison_decision') or result.get('v28_decision')
                if comparison is None:
                    counts['override_without_comparator'] += 1
                    continue
                previous = joint(comparison)
                counts['override_corrected'] += selected and not previous
                counts['override_harmed'] += previous and not selected
        aggregate[arm] = dict(counts)
    return {'study': study, 'n': protocol['n'], 'arms': aggregate,
            'scope': 'Post-freeze aggregate diagnostic. Overrides are compared with the recorded comparison choice within the same case. This does not isolate the independent evidence call.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', nargs='+')
    options = parser.parse_args()
    print(json.dumps([audit(study) for study in options.study], ensure_ascii=False, indent=2))
