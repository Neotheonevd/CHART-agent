"""Locate citation contract failures in frozen attribution runs without gold."""
import argparse
from collections import Counter
import hashlib
import json

from run_attribution import HERE, load_public, save
from v28_rsi.core import digest


def classify(payload, response, history):
    if not isinstance(response, dict):
        return 'missing_response'
    step = response.get('step')
    selected = next((card for card in payload.get('event_cards', [])
                     if card['id'] == response.get('selected_candidate_id')), None)
    if selected is None or type(step) is not int or step != selected['step']:
        return 'invalid_card_or_step'
    event = response.get('selected_event')
    quote = event.get('quote') if isinstance(event, dict) else None
    if not isinstance(quote, str) or not 0 < len(quote) <= 1200 or event.get('source_step') != step:
        return 'invalid_quote_schema'
    if any(quote in window['content'] for window in selected['source_windows']):
        return 'exact_selected_window'
    if not 0 <= step < len(history) or quote not in history[step]['content']:
        return 'absent_from_selected_original_event'
    if any(excerpt.get('step') == step and quote in excerpt.get('content', '')
           for key in ('evidence', 'source_observations') for excerpt in payload.get(key, [])):
        return 'exact_other_request_excerpt_outside_selected_window'
    return 'exact_original_outside_selected_window'


def audit(run):
    root = HERE / 'studies' / run
    frozen = json.loads((root / 'PREDICTIONS_FROZEN.json').read_text(encoding='utf-8'))
    rows = {(row['dataset'], row['case_id']): row for row in
            json.loads((root / 'cohort.json').read_text(encoding='utf-8'))['rows']}
    results = []
    unique = {}
    for relative, expected in frozen.items():
        path = root / relative
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f'Frozen prediction changed: {relative}')
        dataset, case = path.parent.parent.name, path.parent.name
        if dataset == 'repair':
            continue
        public, _ = load_public(rows[(dataset, case)])
        data = json.loads(raw)
        counts = Counter()
        for record in data.get('records', []):
            if not record.get('stage', '').endswith((':original_v28_comparison', ':judger_lens_comparison')):
                continue
            request = record['request']
            response = record.get('response')
            label = classify(json.loads(request['messages'][1]['content']), response, public['history'])
            counts[label] += 1
            unique[(dataset, case, digest(request), digest(response))] = label
        results.append({'dataset': dataset, 'case_id': case, 'arm': path.stem,
                        'preparation_failed': bool(data.get('source_preparation_failed')),
                        'comparison_receipts': dict(counts)})
    by_dataset = {}
    for (dataset, _, _, _), label in unique.items():
        by_dataset.setdefault(dataset, Counter())[label] += 1
    report = {'run': run, 'model_API_calls': 0, 'gold_labels_used': False,
              'unique_request_response_pairs_by_dataset': by_dataset, 'arms': results,
              'interpretation': 'Quote availability is a citation contract check. Exact original text can still be outside the selected card window. These counts do not score agent or step correctness.'}
    save(root / 'ATTRIBUTION_ANCHOR_AUDIT.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.run)['unique_request_response_pairs_by_dataset'], ensure_ascii=False))
