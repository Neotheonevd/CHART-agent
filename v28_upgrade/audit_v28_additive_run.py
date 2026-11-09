"""Read completed artifacts only; distinguish mechanism execution from score gain."""
import argparse
import json
from pathlib import Path

from v28_rsi.core import digest


def audit(name):
    root = Path(__file__).resolve().parent / 'studies'
    out = (root / name).resolve()
    if out.parent != root:
        raise ValueError('Study must remain inside project')
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    report = {'run': name, 'status': read(out / 'STATUS.json'),
              'benchmark_scope': 'Controlled tau2 recovery, not Who&When or official full dialogue'}
    predictions = out / 'PREDICTIONS.json'
    if not predictions.exists():
        predictions = out / 'PREDICTIONS_PARTIAL.json'
    rows = read(predictions) if predictions.exists() else []
    report['completed_artifact_rows'] = len(rows)
    arms = ('v28_base', 'v28_experience', 'v28_rsi')
    report['scores'] = {split: {a: {'n': sum(r['split'] == split for r in rows),
        'success': sum(bool(r[a].get('success')) for r in rows if r['split'] == split)}
        for a in arms} for split in ('train', 'test')}
    report['errors'] = [{'ordinal': r['ordinal'], 'arm': a, 'error': r[a]['error']}
                        for r in rows for a in arms if r[a].get('error')]
    report['paired_vs_base'] = {a: {
        'gains': [r['ordinal'] for r in rows if r[a].get('success') and not r['v28_base'].get('success')],
        'losses': [r['ordinal'] for r in rows if r['v28_base'].get('success') and not r[a].get('success')]}
        for a in arms[1:]}
    checkpoints = sorted((out / 'CHECKPOINTS').glob('*/STATE.json'), key=lambda p: int(p.parent.name))
    state = read(checkpoints[-1]) if checkpoints else {}
    skills = state.get('skills', {})
    active = {digest(r['skill']): r for r in skills.get('active', [])}
    report['updates'] = state.get('updates', [])
    report['skill_proposals_archived'] = len(skills.get('archive', []))
    report['active_successor_hashes'] = list(active)
    report['inherited_successor_execution'] = [
        {'ordinal': r['ordinal'], 'split': r['split'], 'skill_hash': f['skill_hash'],
         'status': f.get('status'), 'actual_evaluations': f.get('actual_evaluations')}
        for r in rows for f in r['v28_rsi'].get('actual_skill_feedback', []) if f['skill_hash'] in active]
    report['same_experience_at_inference'] = all(
        r['v28_experience'].get('experience_hash') == r['v28_rsi'].get('experience_hash') for r in rows)
    report['ledger'] = read(out / 'GLOBAL_LEDGER.json') if (out / 'GLOBAL_LEDGER.json').exists() else None
    unresolved = []
    for p in out.rglob('api.json'):
        for receipt in read(p).get('receipts', []):
            if receipt.get('status') in ('UNKNOWN', 'IN_FLIGHT'):
                unresolved.append({'path': p.relative_to(out).as_posix(),
                    'request_hash': receipt['request_hash'], 'status': receipt['status'],
                    'reserved_tokens': receipt.get('reserved_tokens')})
    report['unresolved_requests'] = unresolved
    report['unexpected_errors'] = [e for e in report['errors'] if not (
        isinstance(e['error'], dict) and e['error'].get('type') == 'RuntimeError'
        and 'budget exhausted' in e['error'].get('message', '').lower())]
    report['ready_to_scale_mechanism'] = bool(active and any(
        f.get('actual_evaluations') for f in report['inherited_successor_execution'])
        and report['same_experience_at_inference'] and not report['unexpected_errors']
        and report['status'].get('stage') == 'complete')
    report['interpretation'] = 'Mechanism readiness is not benchmark gain; compare paired frozen outcomes separately.'
    (out / 'MECHANISM_AUDIT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', required=True)
    result = audit(p.parse_args().run)
    print(json.dumps({k: result[k] for k in ('run', 'completed_artifact_rows', 'scores',
        'skill_proposals_archived', 'active_successor_hashes', 'inherited_successor_execution',
        'ready_to_scale_mechanism')}, ensure_ascii=False, indent=2))
