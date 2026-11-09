"""Audit failed repair continuations using frozen receipts and local replays."""
import argparse
import hashlib
import json
import os

from run_attribution import HERE, save
from run_repair import TAU, Tau2Recovery
from v28_rsi.core import digest


def feedback(outcome):
    """Use the scalar receipt and public sensors, never assertion identities."""
    diagnostics = outcome.get('public_diagnostics')
    if not isinstance(diagnostics, dict) or not diagnostics or 'errors' not in outcome:
        return None
    errors = len(outcome['errors'])
    return outcome['absolute_error'] - errors, errors, digest(diagnostics)


def deletion_probe(env, anchor, max_tests):
    actions = anchor['proposal']['changes']
    expected = feedback(anchor['outcome'])
    if not actions or expected is None or expected[1]:
        return []
    trials = []
    for index in range(min(len(actions), max_tests)):
        proposal = actions[:index] + actions[index + 1:]
        outcome = env.execute(proposal)
        observed = feedback(outcome)
        trials.append({'removed_index': index, 'action_name': actions[index]['name'],
                       'proposal_hash': digest(proposal), 'goal_deficit': observed[0],
                       'tool_errors': observed[1], 'same_public_sensors': observed[2] == expected[2],
                       'same_development_receipt': observed == expected, 'success': outcome['success']})
    return trials


def audit(run, max_tests):
    root = HERE / 'studies' / run
    frozen = json.loads((root / 'PREDICTIONS_FROZEN.json').read_text(encoding='utf-8'))
    cohort = json.loads((root / 'cohort.json').read_text(encoding='utf-8'))['rows']
    cases = []
    for row in cohort:
        if row['dataset'] != 'repair':
            continue
        case = row['case_id']
        anchor_results = {}
        for arm in ('strong_fixed', 'fixed_meta', 'recursive'):
            path = root / 'repair' / case / (arm + '.json')
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != frozen[str(path.relative_to(root))]:
                raise ValueError(f'Frozen prediction changed for {case}/{arm}')
            data = json.loads(raw)
            anchor = data['best']
            plans = {}
            for trial in data.get('trials', []):
                signal = feedback(trial.get('outcome', {}))
                if signal is not None:
                    actions = trial['proposal']['changes']
                    plans[digest(actions)] = (len(actions), signal)
            signal = feedback(anchor['outcome'])
            actions = anchor['proposal']['changes']
            matching = [length for length, observed in plans.values() if observed == signal]
            deletions = []
            if not anchor['outcome']['success'] and actions and signal and not signal[1]:
                key = digest(actions)
                if key not in anchor_results:
                    env = Tau2Recovery(TAU, row['task_id'], max_replays=max_tests + 1,
                                       actors=('user', 'assistant'), max_changes=10)
                    anchor_results[key] = deletion_probe(env, anchor, max_tests)
                deletions = anchor_results[key]
            cases.append({'case': case, 'arm': arm, 'success': anchor['outcome']['success'],
                          'anchor_actions': len(actions), 'anchor_feedback': signal,
                          'distinct_plans_with_receipts': len(plans), 'same_feedback_plans': len(matching),
                          'shortest_recorded_same_feedback': min(matching, default=None),
                          'deletion_tests': deletions})
    result = {'source_run': run, 'model_API_calls': 0, 'max_local_deletions_per_distinct_failed_anchor': max_tests,
              'cases': cases, 'interpretation': 'Equal public diagnostics and aggregate residual at one checkpoint are a reason to explore a shorter plan. They do not certify equivalent state, component correctness, or repair success. Audit actions are excluded from later inference.'}
    save(root / 'REPAIR_PLATEAU_AUDIT.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--max-tests', type=int, default=10)
    args = parser.parse_args()
    if not 0 < args.max_tests <= 10:
        parser.error('--max-tests must be between 1 and 10')
    result = audit(args.run, args.max_tests)
    for row in result['cases']:
        if not row['success']:
            tests = row['deletion_tests']
            print(row['case'], row['arm'], row['anchor_actions'], row['same_feedback_plans'],
                  sum(t['same_development_receipt'] for t in tests), len(tests),
                  'deletion_successes', sum(t['success'] for t in tests), flush=True)
    os._exit(0)
