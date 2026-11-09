"""Test an uncovered public action family against frozen partial plans offline."""
import argparse
import hashlib
import json
import os

from run_attribution import HERE, save
from run_repair import TAU, Tau2Recovery
from v28_rsi.core import digest
from v28_rsi.repair_frontier import frontier_tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--arm', default='strong_fixed')
    parser.add_argument('--limit', type=int, default=32)
    args = parser.parse_args()
    root = HERE / 'studies' / args.run
    frozen = json.loads((root / 'PREDICTIONS_FROZEN.json').read_text(encoding='utf-8'))
    rows = json.loads((root / 'cohort.json').read_text(encoding='utf-8'))['rows']
    results = []
    for row in rows:
        path = root / 'repair' / row['case_id'] / (args.arm + '.json')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != frozen[str(path.relative_to(root))]:
            raise ValueError('Frozen prediction mismatch')
        data = json.loads(raw)
        incumbent = data['best']
        if incumbent['outcome']['success']:
            results.append({'case_id': row['case_id'], 'already_solved': True})
            continue
        env = Tau2Recovery(TAU, row['task_id'], max_replays=args.limit + 1,
                           actors=('user', 'assistant'), max_changes=10)
        proposals = frontier_tests(incumbent, data['trials'], env.replay_specification(), args.limit)
        tests = []
        for proposal in proposals:
            outcome = env.execute(proposal['changes'])
            tool_errors = len(outcome['errors'])
            tests.append({'proposal_hash': digest(proposal['changes']), 'new_tool': proposal['new_tool'],
                          'position': proposal['position'], 'goal_deficit': outcome['absolute_error'] - tool_errors,
                          'tool_errors': tool_errors, 'success': outcome['success']})
            if outcome['success']:
                break
        results.append({'case_id': row['case_id'], 'tested': len(tests),
                        'first_success': next((i for i, test in enumerate(tests, 1) if test['success']), None),
                        'tests': tests})
    save(root / 'GROUNDED_FRONTIER_AUDIT.json', {'source_run': args.run, 'source_arm': args.arm,
         'limit_per_failed_case': args.limit, 'model_API_calls': 0, 'results': results,
         'scope': 'Bounded post-hoc real tool mechanism audit. Only frozen source-arm receipts and published schemas contribute actions or arguments. No winning plan is stored or loaded into subsequent inference.'})
    print([(r['case_id'], r.get('tested'), r.get('first_success')) for r in results], flush=True)


if __name__ == '__main__':
    main()
    os._exit(0)
