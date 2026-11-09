"""Import public native process receipts from the development half only."""
from collections import defaultdict
import json

from run_capability_pilot import read, sha, study
from run_attribution import HERE
from v28_rsi.core import digest, reject_gold


def _attempt(changes, outcome):
    if not changes or not isinstance(outcome, dict) or 'interventions_executed' not in outcome:
        return None
    return {'changes': changes, 'observed_outcome': {k: outcome[k] for k in
        ('success', 'public_diagnostics', 'tool_results', 'errors') if k in outcome}}


def collect_repair_witnesses(name):
    source = study(name)
    prediction_path = source / 'PREDICTIONS.json'
    seal = sha(prediction_path)
    assert read(source / 'PREDICTIONS_FROZEN.json')['sha256'] == seal
    prediction_rows = read(prediction_path)
    protocol = read(source / 'PROTOCOL.json')
    assert protocol['full'] and len(prediction_rows) == 180
    assert sha(source / 'COHORT.json') == protocol['cohort_sha256']
    development = {row['ordinal']: row for row in read(source / 'COHORT.json') if row['stream_split'] == 'train'}
    candidates = defaultdict(list)
    for row in prediction_rows:
        ordinal = row['ordinal']
        if ordinal not in development:
            continue
        assert row['split'] == 'train'
        if not row['shared_prefix_available'] or row['v28_rsi']['success']:
            continue
        files = list(protocol['case_files'][str(ordinal)])
        context, archived = HERE / files[0], HERE / files[-1]
        for path in (context, archived):
            assert sha(path) == protocol['case_files'][str(ordinal)][str(path.relative_to(HERE))]
        ctx, old = read(context), read(archived)
        fallback_path = source / 'cases' / str(ordinal) / 'corex_evidence_fallback' / 'RESULT.json'
        if not fallback_path.exists():
            continue
        fallback = read(fallback_path)
        assert fallback['success'] == row['corex_evidence_fallback']['success']
        attempts = {}
        for record in old.get('feedback', []):
            trial = record.get('trial') or {}
            receipt = _attempt(trial.get('changes'), trial.get('outcome'))
            if receipt:
                attempts[digest(receipt['changes'])] = receipt
        for turn in fallback.get('history', []):
            receipt = _attempt(turn.get('response', {}).get('changes'), turn.get('outcome'))
            if receipt:
                attempts[digest(receipt['changes'])] = receipt
        if not attempts:
            continue
        failed = [r for r in attempts.values() if not r['observed_outcome']['success']]
        succeeded = [r for r in attempts.values() if r['observed_outcome']['success']]
        operator = next(r for r in ctx['initial_records'] if r['stage'] == 'repair_operator')
        initial_input = json.loads(operator['request']['messages'][1]['content'])
        facts = {'public_requirements': development[ordinal]['public_requirements'],
            'initial_diagnostics': initial_input['initial_diagnostics'],
            'actual_attempts': failed[-2:] + succeeded[-1:],
            'actual_readonly_observations': [obs for t in fallback.get('history', [])
                for obs in t.get('observations', [])][-6:]}
        reject_gold(facts)
        example = {'evidence_ref': 'episode_' + digest(facts)[:20], 'facts': facts}
        record = {'ordinal': ordinal, 'family': row['family'], 'example': example,
            'receipt_sha256': sha(fallback_path), 'recovered': bool(succeeded)}
        candidates[row['family']].append(record)
    selected = {}
    for family, rows in sorted(candidates.items()):
        recovered = [r for r in rows if r['recovered']]
        failed = [r for r in rows if not r['recovered']]
        selected[family] = recovered[:1] + failed[:1]
    return {'source': name, 'source_prediction_sha256': seal, 'split': 'train', 'by_family': selected}
