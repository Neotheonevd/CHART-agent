"""No-model audit of initial versus post-plan diagnostic observations.

Queries and ordered plans are copied only from completed frozen pilot records.
This host replay audit neither proposes a repair nor reads evaluation assertions.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

from run_attribution import HERE, save
from run_capability_pilot import read, sha, study
from run_repair import TAU, environment
from v28_rsi.core import digest


def frozen_file(run, path, predictions):
    name = path.relative_to(run).as_posix()
    if name not in predictions or sha(path) != predictions[name]:
        raise ValueError('Frozen source prediction changed: ' + name)
    return read(path)


def completed_plan(record):
    if record.get('stage') != 'actual_evaluation':
        return None
    receipt = record.get('receipt', {})
    actions = receipt.get('proposal', {}).get('changes')
    outcome = receipt.get('outcome', {})
    if (not isinstance(actions, list) or not actions or outcome.get('contract_error')
            or outcome.get('errors') != [] or outcome.get('interventions_executed') != actions
            or len(outcome.get('tool_results', [])) != len(actions)):
        return None
    return copy.deepcopy(actions)


def select(run, predictions, maximum):
    """Freeze order-based pairs before any new observation or environment exists."""
    selections = []
    for path in sorted(run.glob('validation/*/recursive/REPORT.json')):
        report = frozen_file(run, path, predictions)
        records = report['records']
        plans = [(i, row, completed_plan(row)) for i, row in enumerate(records)]
        plans = [(i, row, plan) for i, row, plan in plans if plan is not None]
        if not plans:
            continue
        plan_index, plan_record, actions = plans[0]
        queries = []
        for i, row in enumerate(records):
            if row.get('stage') != 'read_only_tool_observation' or 'reader' not in row.get('mode', ''):
                continue
            previous_readers = [(j, old) for j, old in enumerate(records[:i])
                                if old.get('stage') == 'capability_execution' and old.get('role') == 'reader']
            if not previous_readers:
                continue
            reader_index, reader_record = previous_readers[-1]
            proposed = reader_record.get('result', {}).get('selection', {}).get('queries', [])
            if row.get('query') not in proposed:
                raise ValueError('Diagnostic query is not bound to an actual Reader proposal')
            queries.append((i, row, reader_index, reader_record))
        # First two actual Reader query occurrences in each case, first completed
        # plan in that case. No observation outcome is used to select pairs.
        for query_index, query_record, reader_index, reader_record in queries[:2]:
            selections.append({'case_id': path.parent.parent.name,
                'report': path.relative_to(run).as_posix(), 'report_sha256': sha(path),
                'query_record_index': query_index, 'query_record_hash': digest(query_record),
                'reader_record_index': reader_index, 'reader_record_hash': digest(reader_record),
                'plan_record_index': plan_index, 'plan_record_hash': digest(plan_record),
                'proposal_id': plan_record['receipt']['proposal_id'],
                'query': copy.deepcopy(query_record['query']), 'ordered_plan': actions,
                'original_query_observation': copy.deepcopy(query_record.get('observation')),
                'original_plan_preceded_query': plan_index < query_index,
                'scope': 'Host audit pairing of already recorded query and completed plan. '
                         'This is not a contrast performed by the original agent.'})
            if len(selections) >= maximum:
                return selections
    return selections


def static_audit(source):
    protocol = read(source / 'protocol.json')
    files = {'program_agent': HERE / 'v28_rsi/program_agent.py',
             'capability_agent': HERE / 'v28_rsi/capability_agent.py',
             'pilot_factory': HERE / 'run_capability_pilot.py',
             'recovery_factory': HERE / 'run_capability_delta_recovery.py',
             'declarative_runner': HERE / 'run_declarative_pilot.py'}
    for path in files.values():
        relative = path.relative_to(HERE.parent).as_posix()
        if protocol['code'].get(relative) != sha(path):
            raise ValueError('Frozen pilot runtime changed: ' + relative)
    tree = ast.parse(files['program_agent'].read_text(encoding='utf-8'))
    agent = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'ProgramAgent')
    init = next(n for n in agent.body if isinstance(n, ast.FunctionDef) and n.name == '__init__')
    defaults = {argument.arg: default for argument, default in zip(init.args.kwonlyargs, init.args.kw_defaults)}
    default = ast.literal_eval(defaults['contrastive_repair'])
    if default is not False:
        raise ValueError('Expected the frozen pilot default contrastive_repair=False')
    factories = {}
    for label, path in (('pilot_factory', files['pilot_factory']), ('recovery_factory', files['recovery_factory'])):
        calls = [n for n in ast.walk(ast.parse(path.read_text(encoding='utf-8')))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == 'ProgramAgent']
        if not calls:
            raise ValueError('ProgramAgent factory binding missing')
        factories[label] = [[keyword.arg for keyword in call.keywords] for call in calls]
        if any(keyword.arg == 'contrastive_repair' for call in calls for keyword in call.keywords):
            raise ValueError('The source factory explicitly overrides contrastive_repair; re-audit required')
    api = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'InvocationAPI')
    post = next(n for n in api.body if isinstance(n, ast.FunctionDef) and n.name == 'diagnose_after')
    guard = ast.unparse(post.body[1] if isinstance(post.body[0], ast.Expr) else post.body[0])
    from v28_rsi.capability_agent import ALLOWED
    return {'runtime_sha256': {name: sha(path) for name, path in files.items()},
        'contrastive_repair_default': default, 'factory_keyword_arguments': factories,
        'post_query_guard': guard,
        'reader_api_has_diagnose_after': 'diagnose_after' in ALLOWED['reader'],
        'repairer_api_has_diagnose_after': 'diagnose_after' in ALLOWED['repairer'],
        'conclusion': 'Existing InvocationAPI.diagnose_after is blocked by the frozen pilot default. '
            'Reader also lacks that primitive in its role allowlist; its template only calls diagnose. '
            'Prompt guidance alone cannot select a post-plan snapshot in this pilot.'}


def delta(after, before):
    return {key: after[key] - before[key] for key in before}


def invoke(env, query, actions=None):
    before = copy.deepcopy(env.stats)
    try:
        args = (query['name'], copy.deepcopy(query.get('arguments', {})), query.get('requestor', 'user'))
        observation = env.diagnose(*args) if actions is None else env.diagnose_after(copy.deepcopy(actions), *args)
        result = {'observation': observation}
    except Exception as exc:
        result = {'error_type': type(exc).__name__, 'error': str(exc)[:500]}
    result['actual_native_stats_delta'] = delta(env.stats, before)
    return result


def public_summary(result):
    # Arguments and complete tool text remain in the evidence JSON, not stdout.
    return {'case_id': result['case_id'], 'query_name': result['query']['name'],
        'query_arguments_sha256': digest(result['query'].get('arguments', {})),
        'ordered_plan_sha256': digest(result['ordered_plan']),
        'plan_length': len(result['ordered_plan']), 'content_changed': result['content_changed'],
        'initial_query_error': result['initial'].get('error_type'),
        'after_plan_query_error': result['after_plan'].get('error_type'),
        'fresh_observation_matches_recorded': result['fresh_observation_matches_recorded'],
        'actual_native_stats_delta': result['actual_native_stats_delta']}


def run(args):
    source, out = study(args.source), study(args.run)
    predictions = {key.replace('\\', '/'): value for key, value in read(source / 'PREDICTIONS_FROZEN.json').items()}
    splits = frozen_file(source, source / 'SPLITS.json', predictions)
    selections = select(source, predictions, args.maximum)
    if not selections:
        raise ValueError('No existing Reader queries and completed plans available')
    runtime = static_audit(source)
    out.mkdir(exist_ok=False)
    native_files = sorted((TAU / 'src/tau2/domains/telecom').rglob('*.py'))
    code_files = [Path(__file__).resolve(), HERE.parent / 'implementation/corex_rsi/tau2_adapter.py']
    pins = {'source': source.name, 'predictions_manifest_sha256': sha(source / 'PREDICTIONS_FROZEN.json'),
        'split_sha256': sha(source / 'SPLITS.json'),
        'probe_code_sha256': {p.relative_to(HERE.parent).as_posix(): sha(p) for p in code_files},
        'native_telecom_sources_sha256': {p.relative_to(TAU).as_posix(): sha(p) for p in native_files},
        'runtime': runtime, 'selection': selections,
        'selection_rule': 'Case lexical order; first two recorded Reader diagnostic query occurrences per case; '
            'first same-case nonempty fully executed error-free plan. At most4 pairs. '
            'No new outcome or hidden task information is used in selection.',
        'scope': 'No-model public observation capability audit. The task identifier is an opaque host lookup only. '
            'No new repair, goal inspection, native assertion text or SOTA/RSI benefit claim.'}
    save(out / 'INPUTS_FROZEN.json', pins)
    for path in code_files:
        target = out / 'code_snapshot' / path.relative_to(HERE.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
    lookup = {row['case_id']: row['task_id'] for row in splits['validation']}
    environments, initialization, results = {}, {}, []
    for selection in selections:
        cid = selection['case_id']
        if cid not in lookup:
            raise ValueError('Selected case is outside frozen development validation')
        if cid not in environments:
            # The value is only passed to the native constructor as an opaque key.
            environments[cid] = environment(lookup[cid])
            initialization[cid] = copy.deepcopy(environments[cid].stats)
        env = environments[cid]
        initial = invoke(env, selection['query'])
        after = invoke(env, selection['query'], selection['ordered_plan'])
        initial_text = initial.get('observation', {}).get('text')
        after_text = after.get('observation', {}).get('text')
        both_observed = initial_text is not None and after_text is not None
        result = dict(selection, initial=initial, after_plan=after,
            content_changed=bool(both_observed and initial_text != after_text),
            content_comparison_available=both_observed,
            fresh_observation_matches_recorded=initial.get('observation') == selection['original_query_observation'],
            actual_native_stats_delta={key: initial['actual_native_stats_delta'][key] +
                after['actual_native_stats_delta'][key] for key in env.stats})
        results.append(result)
        save(out / ('PAIR_%02d.json' % len(results)), result)
        print('OBSERVATION_SCOPE_PAIR', json.dumps(public_summary(result), ensure_ascii=False), flush=True)
    total = {key: sum(env.stats[key] for env in environments.values()) for key in next(iter(environments.values())).stats}
    summary = {'selected_pairs': len(selections), 'observed_pairs': len(results),
        'pairs_with_public_text_difference': sum(r['content_changed'] for r in results),
        'pairs_with_available_content_comparison': sum(r['content_comparison_available'] for r in results),
        'fresh_observations_reproduce_frozen_records': all(r['fresh_observation_matches_recorded'] for r in results),
        'public_pairs': [public_summary(result) for result in results],
        'environment_initialization_stats': initialization, 'total_actual_native_stats': total,
        'paired_probe_stats_excluding_initialization': {key: sum(r['actual_native_stats_delta'][key] for r in results)
                                                     for key in total},
        'physical_api_calls': 0, 'model_tokens': 0, 'network_retries': 0,
        'static_runtime_audit': runtime,
        'interpretation': 'A text difference shows the two observation scopes can expose different public evidence. '
            'It does not prove the previous agent misread that evidence or that enabling the feature improves scores. '
            'Scope labels alone are excluded from the content-difference test.',
        'minimal_next_recipe': {'observation_scope': ['initial', 'after_known_completed_plan', 'paired'],
            'plan_binding': 'Use a real recorded proposal_id and exact ordered completed plan; no fabricated action.',
            'executor_change': 'Expose the existing protected diagnose_after to Reader and enable its guarded '
                'contrastive_repair capability in a new frozen batch. Fixed and recursive policies receive identical access.',
            'accounting': 'Each paired observation costs2 diagnostic queries and1 replay, plus actual replayed tool calls. '
                'Reuse an exact scope+proposal+query cache entry only under existing logical accounting.',
            'contract': 'Label every observation as initial or after proposal_id; initial observations never verify '
                'a post-plan hypothesis. A whole-plan failure does not invalidate a local state effect.'},
        'scope': pins['scope']}
    save(out / 'RESULTS.json', summary)
    paths = sorted(p for p in out.rglob('*.json') if 'code_snapshot' not in p.parts and p.name != 'EVIDENCE_FROZEN.json')
    save(out / 'EVIDENCE_FROZEN.json', {p.relative_to(out).as_posix(): sha(p) for p in paths})
    print('OBSERVATION_SCOPE_COMPLETE', len(results), 'pairs', summary['pairs_with_public_text_difference'],
          'text differences', '0 model calls', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='declarative_policy_49')
    parser.add_argument('--run', default='observation_scope_audit_49')
    parser.add_argument('--maximum', type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.maximum <= 4:
        raise ValueError('At most4 preselected observation pairs')
    run(args)


if __name__ == '__main__':
    main()
