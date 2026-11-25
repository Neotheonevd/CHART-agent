"""Audit executed capabilities separately from final task scores and API spend."""
import argparse
from collections import Counter

from run_capability_pilot import study, read
from run_attribution import save


def analyze(name):
    out = study(name)
    summary = {'run': name, 'sealed': (out / 'PREDICTIONS_FROZEN.json').exists(),
               'ledger': read(out / 'GLOBAL_LEDGER.json') if (out / 'GLOBAL_LEDGER.json').exists() else {},
               'arms': {}, 'proposals': [], 'trials': []}
    for phase in ('attribution', 'repair'):
        for arm in ('v28', 'fixed_three', 'evolving_three'):
            errors, executions, schemas, decisions = Counter(), Counter(), Counter(), []
            calls = tokens = evaluations = distinct_plans = 0
            for ordinal in range(3):
                folder = out / phase / str(ordinal) / arm
                path = folder / 'RESULT.json'
                if not path.exists(): path = folder / 'PROGRESS.json'
                if not path.exists(): continue
                result = read(path)
                calls += result.get('total_logical_calls', result.get('cost', {}).get('model_calls', 0))
                tokens += result.get('total_logical_tokens', result.get('cost', {}).get('tokens', 0))
                plans = set()
                for event in result.get('records', []):
                    if event.get('stage') == 'capability_execution':
                        role, response = event['role'], event.get('result', {})
                        executions[role] += 1
                        if role == 'reader':
                            selection = response.get('selection', {})
                            expected = 'read_ids' if phase == 'attribution' else 'queries'
                            schemas['reader_valid' if isinstance(selection.get(expected), list) else 'reader_invalid'] += 1
                    if event.get('error'):
                        errors[str(event.get('error_type', event.get('error')))] += 1
                    if event.get('stage') == 'actual_evaluation':
                        evaluations += 1
                        proposal = event['receipt'].get('proposal') or {}
                        if 'changes' in proposal:
                            from v28_rsi.core import digest
                            plans.add(digest(proposal['changes']))
                distinct_plans += len(plans)
                decisions.append({'ordinal': ordinal, 'complete': (folder / 'RESULT.json').exists(),
                    'success': result.get('success'), 'has_decision': bool(result.get('decision'))})
            summary['arms'][phase + '/' + arm] = dict(calls=calls, tokens=tokens,
                execution_counts=dict(executions), output_schema_counts=dict(schemas),
                error_counts=dict(errors), actual_evaluations=evaluations,
                unique_ordered_plans_sum=distinct_plans, episodes=decisions)
    for path in out.glob('*/*/evolving_three/PROPOSAL_*.json'):
        raw = read(path)
        updates = raw.get('updates') or {}
        summary['proposals'].append({'phase': path.parents[2].name, 'ordinal': path.parents[1].name,
            'target': raw.get('target'), 'fields': list(updates),
            'changes_execution_parameters': bool(set(updates) - {'append_rules'}),
            'rejection': raw.get('rejection'), 'error': raw.get('error')})
    for path in out.glob('*/*/evolving_three/TRIAL_*.json'):
        raw = read(path)
        summary['trials'].append({'phase': path.parents[2].name, 'ordinal': path.parents[1].name,
            **{k: raw.get(k) for k in ('accepted', 'changed_executed_roles', 'old_quality', 'new_quality', 'cost')}})
    if summary['sealed'] and (out / 'RESULTS.json').exists():
        final = read(out / 'RESULTS.json')
        summary['scores'] = final['scores']
        summary['transfer_only'] = [v for v in final['per_case'] if v['split'] == 'test']
    summary['interpretation'] = 'Proposals, actual execution, adoption, transfer and outcome gains are different quantities. Small historical development pilot; no SOTA claim.'
    save(out / 'MECHANISM_AUDIT.json', summary)
    print({'run': name, 'sealed': summary['sealed'], 'ledger': summary['ledger'],
           'proposals': len(summary['proposals']), 'trials': len(summary['trials']),
           'admitted': sum(bool(t['accepted']) for t in summary['trials']),
           'scores': summary.get('scores')})
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    analyze(parser.parse_args().run)
