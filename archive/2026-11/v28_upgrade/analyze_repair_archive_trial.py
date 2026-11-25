"""Separate neutral ancestry/execution from genuine repair outcomes."""
import argparse
from collections import Counter

from run_attribution import save
from run_capability_pilot import read, study, sha
from run_repair_archive_trial import ARMS


def analyze(name):
    out = study(name)
    sealed = (out / 'PREDICTIONS_FROZEN.json').exists()
    arms = {}
    for arm in ARMS:
        errors = Counter()
        profiles = []
        post = evaluations = total_calls = tokens = 0
        for row in read(out / 'COHORT.json')['repair']:
            folder = out / 'repair' / str(row['ordinal']) / arm
            path = folder / 'RESULT.json'
            if not path.exists(): path = folder / 'PROGRESS.json'
            if not path.exists(): continue
            value = read(path)
            report = value.get('root', value)
            actual = value.get('total_cost', {})
            total_calls += value.get('total_logical_calls', actual.get('model_calls', 0))
            tokens += value.get('total_logical_tokens', actual.get('tokens', 0))
            post += sum(r.get('stage') == 'post_intervention_observation' for r in report.get('records', []))
            evaluations += sum(r.get('stage') == 'actual_evaluation' for r in report.get('records', []))
            for event in report.get('records', []):
                if event.get('error'): errors[event.get('error_type', str(event.get('error'))[:120])] += 1
            if value.get('error'): errors[str(value['error'])[:180]] += 1
            profiles.append({'ordinal': row['ordinal'], 'split': row['stream_split'],
                'complete': (folder / 'RESULT.json').exists(), 'success': value.get('success'),
                'generations': len(value.get('iterations', [])),
                'policy_hashes': [i['policy_hash'] for i in value.get('iterations', [])],
                'parents': [i['parent_policy'] for i in value.get('iterations', [])],
                'replays': value.get('total_replays'), 'queries': value.get('total_queries')})
        archive_path = out / ('ARCHIVE_' + arm + '.json')
        nodes = read(archive_path) if archive_path.exists() else []
        arms[arm] = {'profiles': profiles, 'calls': total_calls, 'tokens': tokens,
            'post_repair_observations': post, 'actual_evaluations': evaluations,
            'error_counts': dict(errors), 'archive_nodes': len(nodes),
            'viable_nodes': sum(n['viable_exploration'] for n in nodes),
            'max_executed_lineage_depth': max((len(n['policy']['lineage']) for n in nodes), default=0),
            'observed_success_nodes': sum(bool(n['quality']['success']) for n in nodes),
            'promoted_best_nodes': sum(n['promoted_best'] for n in nodes)}
    result = {'run': name, 'sealed': sealed, 'arms': arms,
        'ledger': read(out / 'GLOBAL_LEDGER.json') if (out / 'GLOBAL_LEDGER.json').exists() else {},
        'interpretation': 'Neutral descendants and post-repair observations are mechanism execution, not score improvements. Primary evidence is native success on fixed held-out tasks with learning cost included.'}
    if sealed:
        assert sha(out / 'PREDICTIONS.json') == read(out / 'PREDICTIONS_FROZEN.json')['sha256']
        result['scores'] = read(out / 'RESULTS.json')['scores']
    save(out / 'MECHANISM_AUDIT.json', result)
    print({'run': name, 'sealed': sealed, 'profiles': {a: {
        'completed': sum(p['complete'] for p in v['profiles']),
        'depth': v['max_executed_lineage_depth'], 'post_queries': v['post_repair_observations'],
        'errors': v['error_counts']} for a, v in arms.items()}, 'ledger': result['ledger'],
        'scores': result.get('scores')})
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    analyze(parser.parse_args().run)
