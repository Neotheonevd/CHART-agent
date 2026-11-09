"""Read-only experiment/ledger audit; writes a compact morning entry point."""
from datetime import datetime
import json
from pathlib import Path

from run_attribution import HERE, save
from analyze_program_runs import analyze


def audit():
    queue = json.loads((HERE / 'OVERNIGHT_QUEUE.json').read_text(encoding='utf-8'))
    jobs = []
    for job in queue['jobs']:
        root = HERE / 'studies' / job['run']
        ledgers = [json.loads(f.read_text(encoding='utf-8')) for f in root.rglob('api.json')] if root.exists() else []
        accounting = {'calls': sum(d['calls'] for d in ledgers),
             'known_tokens': sum(d['used_tokens'] for d in ledgers),
             'unknown_reserved_tokens': sum(d['unknown_reserved_tokens'] for d in ledgers),
             'unknown': sum(r['status'] == 'UNKNOWN' for d in ledgers for r in d['receipts']),
             'in_flight': sum(r['status'] == 'IN_FLIGHT' for d in ledgers for r in d['receipts'])}
        row = {'run': job['run'], 'status': job['status'], 'accounting': accounting}
        if (root / 'PREDICTIONS_FROZEN.json').exists() and (root / 'scores.json').exists():
            row['completed_analysis'] = analyze(job['run'])
        jobs.append(row)
    totals = {key: sum(j['accounting'][key] for j in jobs) for key in
              ('calls', 'known_tokens', 'unknown_reserved_tokens', 'unknown', 'in_flight')}
    result = {'updated': datetime.now().astimezone().isoformat(),
         'stop_new_experiments_at': queue['stop_new_experiments_at'],
         'nightly_total_limit': None, 'per_experiment_limits': True,
         'jobs': jobs, 'new_overnight_totals': totals,
         'interpretation': 'Handwritten stronger search gains are distinct from RSI gains. The primary recursion ablation is mutable versus fixed modifier acting on the same current task program and experience under matched total ceilings; the handwritten strong task method is an opportunity-cost reference, not a required per-case win. All cohorts currently development; no SOTA claim.'}
    save(HERE / 'OVERNIGHT_PROGRESS.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
