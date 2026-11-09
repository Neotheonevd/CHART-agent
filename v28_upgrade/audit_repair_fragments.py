"""Replay combinations of previously verified partial effects without model calls."""
import argparse
import hashlib
import json
import os

from run_attribution import HERE, save
from run_repair import TAU, Tau2Recovery
from v28_rsi.core import digest
from v28_rsi.repair_fragments import verified_fragment_tests


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit(runs, limit):
    results = []
    for run in runs:
        root = HERE / 'studies' / run
        frozen = read(root / 'PREDICTIONS_FROZEN.json')
        for row in read(root / 'cohort.json')['rows']:
            case = row['case_id']
            path = root / 'repair' / case / 'strong_fixed.json'
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != frozen[str(path.relative_to(root))]:
                raise ValueError('Frozen strong control changed')
            data = json.loads(raw)
            if data['best']['outcome'].get('success'):
                results.append({'run': run, 'case': case, 'source_already_solved': True})
                continue
            plans, witnesses = verified_fragment_tests(data['trials'], 10, limit)
            records = []
            if plans:
                env = Tau2Recovery(TAU, row['task_id'], max_replays=limit + 1,
                                   actors=('user', 'assistant'), max_changes=10)
                for plan in plans:
                    result = env.execute(plan['changes'])
                    records.append({'hypothesis_hash': digest(plan['changes']), 'anchor': plan['anchor'],
                                    'witness': plan['witness'], 'success': result['success'],
                                    'goal_deficit': result['absolute_error'] - len(result['errors']),
                                    'tool_errors': len(result['errors'])})
                    if result['success']:
                        break
            results.append({'run': run, 'case': case, 'source_already_solved': False,
                            'observed_marginal_effects': len(witnesses), 'planned_combinations': len(plans),
                            'real_replays': len(records), 'records': records})
    report = {'source_runs': runs, 'limit_per_failed_case': limit, 'model_API_calls': 0,
              'scope': 'Post-hoc development mechanism audit. Only original frozen strong-fixed action and outcome receipts are inputs. A marginal effect is local to the witnessed prefix/order; all compositions require their own real replay.',
              'results': results}
    save(HERE / 'REPAIR_FRAGMENT_AUDIT.json', report)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', required=True)
    parser.add_argument('--limit', type=int, default=24)
    args = parser.parse_args()
    if not 1 <= args.limit <= 32:
        parser.error('limit must be 1 to 32 local tests per failed case')
    rows = audit(args.runs, args.limit)
    failed = [r for r in rows if not r['source_already_solved']]
    print(json.dumps({'source_rows': len(rows), 'failed_source_rows': len(failed),
                      'with_witness': sum(r['observed_marginal_effects'] > 0 for r in failed),
                      'with_combination': sum(r['planned_combinations'] > 0 for r in failed),
                      'local_replays': sum(r['real_replays'] for r in failed),
                      'verified_recoveries': sum(any(x['success'] for x in r['records']) for r in failed)}), flush=True)
    os._exit(0)
