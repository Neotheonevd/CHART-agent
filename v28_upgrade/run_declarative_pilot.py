"""Frozen data-only policy pilot: fixed updater versus recursive updater.

Validation INITIAL_CONTEXT and tool observations are excluded from learning.
The native adapter may parse its full task registry to select the training task;
no validation entry is instantiated for, or passed to, the policy updater.
This is a small conditional repair experiment, not an official benchmark result.
"""
import argparse
import copy
from datetime import datetime
import json
import os
from pathlib import Path
import traceback

from run_attribution import HERE, load_config, save
from run_capability_pilot import Factory, episode, read, run_rounds, sha, study
from run_capability_delta_recovery import recover, state
from run_repair import environment
from v28_rsi.capability_agent import compare_reports
from v28_rsi.core import digest
from v28_rsi.declarative_agent import DeclarativeEpisode, DeclarativeMemory, event_packet, fork_declarative
from v28_rsi.declarative_policy import DeclarativePolicy
from v28_rsi.accumulating_policy import AccumulatingPolicy
from v28_rsi.paired_oracle import ResponseBank, BankProvider
from v28_rsi.program_runtime import ImprovementProgram


NAMESPACE = 'telecom_pilot'
COST_FIELDS = ('model_calls', 'tokens', 'replays', 'queries')
HOST_FIELDS = {'task_id', 'case_id', 'task_key', 'namespace'}


def policy_from_dict(value):
    return (AccumulatingPolicy.from_dict(value) if value.get('version') == 2
            else DeclarativePolicy.from_dict(value))


def public_feedback(value):
    """Strip host identities from actual feedback without adding a proposed cause."""
    if isinstance(value, dict):
        return {key: public_feedback(child) for key, child in value.items() if key not in HOST_FIELDS}
    if isinstance(value, list):
        return [public_feedback(child) for child in value]
    return copy.deepcopy(value)


def setup(args):
    out, source, support = study(args.run), study(args.source), study(args.support)
    rows = read(source / 'cohort.json')['rows']
    if len(rows) != 5 or len({r['case_id'] for r in rows}) != 5:
        raise ValueError('Expected the original five-case frozen source cohort')
    predictions = {k.replace('\\', '/'): v for k, v in read(support / 'PREDICTIONS_FROZEN.json').items()}
    prior_path = support / 'training/learner/result.json'
    if sha(prior_path) != predictions['training/learner/result.json']:
        raise ValueError('Frozen support prediction changed')
    out.mkdir(exist_ok=False)
    seed = AccumulatingPolicy.seed()
    save(out / 'SPLITS.json', {'train': rows[:1], 'validation': rows[3:5],
        'previously_measured_excluded': rows[1:3], 'scope': 'All development, no final test set'})
    save(out / 'SOURCE_PINS.json', {'source': source.name, 'cohort': sha(source / 'cohort.json'),
        'snapshots': sha(source / 'SNAPSHOTS_FROZEN.json'), 'support': support.name,
        'support_prediction': sha(prior_path)})
    save(out / 'PRIOR_REPORT.json', read(prior_path))
    save(out / 'SEED_POLICY.json', seed.export())
    save(out / 'SEED_BUNDLE.json', seed.compile().sources())
    files = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__).resolve(),
        HERE / 'run_capability_pilot.py', HERE / 'run_capability_delta_recovery.py',
        HERE / 'run_attribution.py', HERE / 'run_repair.py', HERE / 'run_role_study.py',
        HERE / 'run_frozen_recovery.py', HERE.parent / 'implementation/corex_rsi/tau2_adapter.py',
        HERE.parent / 'upgrade_v2/runtime/http_provider.py', HERE.parent / 'upgrade_v2/runtime/corex_runtime.py']
    code = {}
    for path in files:
        relative = path.relative_to(HERE.parent).as_posix()
        target = out / 'code_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        code[relative] = sha(path)
    protocol = {'args': dict(vars(args), deadline=args.deadline.isoformat()), 'code': code,
        'generation_budget': {'model_calls': 1, 'tokens': 150000, 'replays': 0, 'queries': 0},
        'local_budget': {'model_calls': 4, 'tokens': 200000, 'replays': 6, 'queries': 4},
        'validation_budget': {'model_calls': 8, 'tokens': 400000, 'replays': 12, 'queries': 8},
        'maximum_new_logical_calls': 77, 'maximum_new_tokens': 4350000,
        'prior_cost_reference': 'capability_pilot_43/RESULTS.json',
        'prior_support_cost': read(prior_path)['cost'],
        'shared_training': 'One real policy proposal, then seed/candidate each one4call local round if valid. '
            'All actual results are common feedback. The active policy remains original seed; '
            'the unpromoted common candidate is not silently inherited by all arms.',
        'arms': {'seed': 'Original task policy without new updates',
            'fixed_one': 'Original U0 modifies original task policy once',
            'fixed_two': 'U0 refines its own untested fixed_one task-policy candidate once more',
            'recursive': 'U0 revises its own declarative policy, then the actual successor modifies '
                         'the same original task policy once; declines retain the previous policy'},
        'primary_comparison': 'fixed_two_vs_recursive: two learning calls each, same actual feedback and memory',
        'budgets': '5generation calls +8common local calls +4arms*2cases*8calls =77 maximum. '
            '5*150k +2*200k +8*400k =4.35million maximum new tokens. Historical43 cost remains referenced. '
            'Exact request occurrences share only completed responses but every arm pays logical cost.',
        'freeze': 'Validation metadata only is selected at setup. All arm policies, generation reports and memory '
            'are frozen before validation INITIAL_CONTEXT is loaded or its tools/observations enter any model request. '
            'The native adapter parses its full registry to select the training task; this host-only registry is not '
            'passed to inference. Explicit hash-bound candidate review precedes evaluation.',
        'scope': 'Small development-only conditional repair-policy utility. No official tau score, SOTA, '
            'original-v28 attribution gain, general RSI gain or autonomous policy promotion is claimed.',
        'prompt_update_semantics': 'Append-only lessons; original base and all earlier rules retained. '
            'Finite configuration changes are separately logged. No full-guidance replacement.',
        'executor_scope': 'Minimal capability pilot, not the historical7/8 ledger executor. '
            'Strong ledger prompt overlay has separate tests and still requires full runner integration.',
        'automatic_network_retry': False, 'inference_gold_access': False}
    save(out / 'protocol.json', protocol)
    save(out / 'INPUTS_FROZEN.json', {p.name: sha(p) for p in out.glob('*.json')})
    return out, source, protocol


def verify(out, args):
    protocol = read(out / 'protocol.json')
    for name, expected in read(out / 'INPUTS_FROZEN.json').items():
        if sha(out / name) != expected:
            raise ValueError('Frozen input changed: ' + name)
    for name, expected in protocol['code'].items():
        if sha(HERE.parent / name) != expected:
            raise ValueError('Startup code differs from frozen batch: ' + name)
    if args.deadline != datetime.fromisoformat(protocol['args']['deadline']):
        raise ValueError('Keep the frozen batch deadline')
    if args.source != protocol['args']['source'] or args.support != protocol['args']['support']:
        raise ValueError('Source/support differs from frozen batch')
    return protocol


def stop_if_unknown(factory):
    if factory.state['stop']:
        raise RuntimeError('Batch stopped after UNKNOWN/in-flight request; no automatic retry')


def record_report(out, label, folder, report):
    save(folder / 'REPORT.json', report)
    path = out / 'CALL_LEDGER.json'
    ledger = read(path) if path.exists() else {'episodes': {}}
    if label in ledger['episodes']:
        raise ValueError('Logical episode must not be charged or executed twice')
    ledger['episodes'][label] = {'report': (folder / 'REPORT.json').relative_to(out).as_posix(),
        'report_hash': digest(report), 'cost': report['cost']}
    ledger['total'] = {key: sum(item['cost'][key] for item in ledger['episodes'].values())
                       for key in COST_FIELDS}
    save(path, ledger)


def recover_declarative(source, row, policy, folder, limits, factory, prior, *, bank=None, label=None):
    base = recover(source, row, policy.compile(), folder, limits, factory, prior)
    if bank is not None:
        base.engine.provider = BankProvider(base.engine.provider, bank, label)
    result = DeclarativeEpisode(base.engine, policy, task_key=base.task_key, split=base.split,
        namespace=base.namespace, within=True, recursive=True)
    result.engine.checkpoint_callback = lambda *_: save(folder / 'progress.json', result.report())
    return result


def fresh_declarative(source, row, policy, folder, limits, factory, *, bank, label):
    base = episode(source, row, policy.compile(), folder, limits, factory,
        split='development_validation', bank=bank, label=label, within=False)
    result = DeclarativeEpisode(base.engine, policy, task_key=base.task_key, split=base.split,
        namespace=base.namespace, within=False, recursive=False)
    result.engine.checkpoint_callback = lambda *_: save(folder / 'progress.json', result.report())
    return result


def propose_once(out, source, row, policy, label, protocol, factory, prior, feedback, memory_view, *, meta=False, bank=None):
    folder = out / 'generation' / label
    session = recover_declarative(source, row, policy, folder, protocol['generation_budget'], factory, prior,
                                 bank=bank, label=label)
    candidate, raw = session.propose(feedback, memory_view, meta=meta, between_tasks=True)
    report = session.report()
    record_report(out, 'generation/' + label, folder, report)
    chosen = session.policy_for(candidate) if candidate is not None else policy
    result = {'policy': chosen.export(), 'policy_hash': chosen.policy_hash,
        'compiled_bundle_hash': chosen.compile().hash, 'generated': candidate is not None,
        'raw': raw, 'origin': session.proposal_origin(candidate) if candidate is not None else None}
    save(folder / 'PROPOSAL.json', result)
    print('DECLARATIVE_PROPOSAL', label, 'generated', result['generated'],
          'logical_calls', report['cost']['model_calls'], flush=True)
    stop_if_unknown(factory)
    return chosen, result, session


def accounting(out):
    result = {'physical_calls': 0, 'known_tokens': 0, 'unknown_reserved_tokens': 0, 'unknown': 0, 'in_flight': 0}
    for path in out.rglob('api.json'):
        receipt = read(path)
        result['physical_calls'] += receipt['calls']
        result['known_tokens'] += receipt['used_tokens']
        result['unknown_reserved_tokens'] += receipt.get('unknown_reserved_tokens', 0)
        result['unknown'] += sum(r['status'] == 'UNKNOWN' for r in receipt['receipts'])
        result['in_flight'] += sum(r['status'] == 'IN_FLIGHT' for r in receipt['receipts'])
    return result


def generate(args):
    out, source, protocol = setup(args)
    if args.prepare_only:
        print('DECLARATIVE_PREFLIGHT', args.run, '0 model calls; validation inputs excluded from learning', flush=True)
        return
    verify(out, args)
    load_config()
    factory = Factory(out, args)
    factory.assert_source(source)
    row = read(out / 'SPLITS.json')['train'][0]
    seed = policy_from_dict(read(out / 'SEED_POLICY.json'))
    memory = DeclarativeMemory(out / 'memory', NAMESPACE)
    memory.initialize(seed)
    prior = read(out / 'PRIOR_REPORT.json')
    common = recover_declarative(source, row, memory.checkout(), out / 'generation/common',
        protocol['generation_budget'], factory, prior)
    historical = common.process_feedback(maximum=12, include_prior=True)
    initial_feedback = event_packet([public_feedback(item) for item in historical['events']],
        quality=historical['observed_quality'])
    initial_feedback['scope'] = (
        'Historical43 supplies real task/process evidence. Its old Python-source update rejection '
        'concerns a previous representation; the current updater emits validated declarative data. '
        'Do not diagnose that historical source-format failure as a current schema failure. '
        'An unsolved task alone does not establish a method defect.')
    common_candidate, common_raw = common.propose(initial_feedback, (), between_tasks=True)
    common_policy = common.policy_for(common_candidate) if common_candidate is not None else seed
    common_report = common.report()
    record_report(out, 'generation/common', out / 'generation/common', common_report)
    save(out / 'generation/common/PROPOSAL.json', {'policy': common_policy.export(),
        'raw': common_raw, 'generated': common_candidate is not None,
        'origin': common.proposal_origin(common_candidate) if common_candidate is not None else None})
    save(out / 'COMMON_RECOVERY_STATE.json', state(common))
    print('DECLARATIVE_COMMON_GENERATED', 'candidate', common_candidate is not None, flush=True)
    stop_if_unknown(factory)
    observed_events = [public_feedback(item) for item in historical['events']]
    observed_events.extend(public_feedback(item) for item in common.process_feedback(maximum=4)['events'])
    local_reports = []
    if common_candidate is not None:
        bank = ResponseBank()
        for label, policy in (('seed', seed), ('candidate', common_policy)):
            folder = out / 'local' / label
            model = factory.model(folder, protocol['local_budget'], prefix_tokens=common.engine.logical_tokens,
                                  bank=bank, label=label)
            branch = fork_declarative(common, policy, model, limits=protocol['local_budget'],
                                      env=environment(row['task_id']))
            branch.engine.checkpoint_callback = lambda *_, b=branch, f=folder: save(f / 'progress.json', b.report())
            report = run_rounds(branch, folder, maximum=1)
            record_report(out, 'local/' + label, folder, report)
            local_reports.append(report)
            observed_events.extend(public_feedback(item) for item in branch.process_feedback(maximum=12)['events'])
            print('DECLARATIVE_LOCAL', label, json.dumps(report['quality']), flush=True)
            stop_if_unknown(factory)
        local_trial = compare_reports(local_reports[0], local_reports[1], seed.compile(), common_policy.compile())
    else:
        local_trial = {'task_key': row['case_id'], 'split': 'train', 'namespace': NAMESPACE,
            'accepted': False, 'changed_executed_roles': [], 'behavior_changed': False,
            'old_quality': historical['observed_quality'], 'new_quality': historical['observed_quality'],
            'objective_scope': historical['observed_quality']['metric'], 'local_execution': 'not_measured_no_candidate'}
    save(out / 'LOCAL_TRIAL.json', local_trial)
    observed_events.append(public_feedback({'stage': 'common_local_trial', 'trial': local_trial}))
    # Retain negative measured trials too; a model's abstract experience remains a fallible claim.
    summary = common_raw.get('experience')
    try:
        if not isinstance(summary, dict):
            raise ValueError('No abstract experience emitted')
        memory.store.record_trial(local_trial, producer_split='train', method_summary=summary)
        save(out / 'EXPERIENCE_RETENTION.json', {'retained': True, 'trial_hash': digest(local_trial)})
    except (ValueError, TypeError) as exc:
        save(out / 'EXPERIENCE_RETENTION.json', {'retained': False, 'reason': str(exc)})
    memory.retain_policy(common_policy)
    frozen_memory = memory.store.freeze()
    save(out / 'MEMORY_FROZEN.json', frozen_memory)
    feedback = event_packet(observed_events, quality=historical['observed_quality'])
    feedback['scope'] = (
        'All arms receive this identical frozen feedback and experience. Historical43 is task evidence; '
        'its old Python-source rejection is not a defect in the current data-only update interface. '
        'The actual current policy proposal and measured local trial are available for updater diagnosis. '
        'Ordinary task failure or a legal decline alone does not establish an updater defect. '
        'Any change must predict a falsifiable subsequent behavior/evidence-use effect; no retry is forced.')
    view = memory.store.learning_view(frozen=frozen_memory)
    save(out / 'LEARNING_INPUT_FROZEN.json', {'observed_process': feedback, 'experience': view,
        'parent_policy_hash': seed.policy_hash, 'active_policy': 'Original seed; common candidate remains unpromoted'})
    active = memory.checkout(frozen_memory)
    common_state = read(out / 'COMMON_RECOVERY_STATE.json')
    generation_bank = ResponseBank()
    fixed_one, first_result, _ = propose_once(out, source, row, active, 'fixed_one', protocol,
        factory, common_state, feedback, view, bank=generation_bank)
    second_feedback = copy.deepcopy(feedback)
    second_feedback['events'].extend(event_packet([public_feedback({
        'stage': 'unvalidated_previous_proposal', 'reply': first_result['raw'],
        'scope': 'Own previous proposal only; no task evaluation or success is implied'})])['events'])
    second_feedback['scope'] += ' The additional event is this fixed updater own untested previous proposal.'
    save(out / 'FIXED_TWO_INPUT.json', {'observed_process': second_feedback, 'experience': view})
    fixed_two, second_result, _ = propose_once(out, source, row, fixed_one, 'fixed_two', protocol,
        factory, common_state, second_feedback, view, bank=generation_bank)
    successor, meta_result, _ = propose_once(out, source, row, active, 'recursive_meta', protocol,
        factory, common_state, feedback, view, meta=True, bank=generation_bank)
    recursive, recursive_result, descendant_episode = propose_once(out, source, row, successor,
        'recursive_child', protocol, factory, common_state, feedback, view, bank=generation_bank)
    modifier = ImprovementProgram(successor.compile().modifier)
    successor_executed = meta_result['generated'] and any(
        r.get('stage') == 'capability_execution' and r.get('role') == 'modifier'
        and r.get('function') == 'improve' and r.get('program_hash') == modifier.hash
        and r.get('function_hash') == modifier.function_hash('improve') and not r.get('error')
        for r in descendant_episode.report()['records'])
    policies = {'seed': active, 'fixed_one': fixed_one, 'fixed_two': fixed_two, 'recursive': recursive}
    for policy in (*policies.values(), successor):
        memory.retain_policy(policy)
    save(out / 'ARMS.json', {label: {'policy': policy.export(), 'policy_hash': policy.policy_hash,
        'compiled_bundle_hash': policy.compile().hash} for label, policy in policies.items()})
    save(out / 'RECURSIVE_LINEAGE.json', {'successor_generated': meta_result['generated'],
        'successor_policy': successor.export(), 'successor_policy_hash': successor.policy_hash,
        'successor_actually_generated_descendant': bool(successor_executed),
        'descendant_generated': recursive_result['generated'],
        'fixed_one_generated': first_result['generated'], 'fixed_two_generated': second_result['generated'],
        'scope': 'Actual updater and descendant execution provenance; no task benefit follows from this alone'})
    ledger = read(out / 'CALL_LEDGER.json')
    aggregate = {'task_key': row['case_id'], 'split': 'train', 'namespace': NAMESPACE,
        'initial_bundle': seed.compile().hash, 'executed_bundle': active.compile().hash,
        'start_state_hash': digest(prior), 'cost': ledger['total'],
        'scope': 'Aggregate actual new training cost; references each generation and local branch once',
        'episode_reports': ledger['episodes']}
    save(out / 'TRAINING_ACCOUNTING.json', aggregate)
    memory.store.record_training_episode(aggregate)
    save(out / 'MEMORY_COST_LEDGER.json', memory.store.cost_ledger())
    save(out / 'GENERATION_ACCOUNTING.json', accounting(out))
    paths = sorted(p for p in out.rglob('*.json') if 'code_snapshot' not in p.parts
                   and p.name != 'CANDIDATES_FROZEN.json')
    save(out / 'CANDIDATES_FROZEN.json', {p.relative_to(out).as_posix(): sha(p) for p in paths})
    print('DECLARATIVE_CANDIDATES_FROZEN', args.run,
          'review_manifest_sha256', sha(out / 'CANDIDATES_FROZEN.json'), flush=True)


def evaluate(args):
    out = study(args.run)
    protocol = verify(out, args)
    if args.prepare_only:
        raise ValueError('prepare-only applies to a new generation batch')
    if (out / 'RESULTS.json').exists() or (out / 'EVALUATION_STARTED.json').exists():
        raise ValueError('Started/completed evaluation is not automatically repeated')
    for name, expected in read(out / 'CANDIDATES_FROZEN.json').items():
        if sha(out / name) != expected:
            raise ValueError('Frozen generation artifact changed: ' + name)
    review = read(out / 'CANDIDATE_REVIEW.json')
    if review.get('approved') is not True or review.get('candidate_manifest_sha256') != sha(out / 'CANDIDATES_FROZEN.json'):
        raise ValueError('A hash-bound approved candidate review is required')
    memory = DeclarativeMemory(out / 'memory', NAMESPACE, writable=False)
    active = memory.checkout(read(out / 'MEMORY_FROZEN.json'))
    arms = {name: policy_from_dict(value['policy']) for name, value in read(out / 'ARMS.json').items()}
    if active.policy_hash != arms['seed'].policy_hash:
        raise ValueError('Frozen inherited seed differs; never reset or silently replace the updater')
    for label, value in read(out / 'ARMS.json').items():
        if arms[label].policy_hash != value['policy_hash'] or arms[label].compile().hash != value['compiled_bundle_hash']:
            raise ValueError('Frozen arm policy/compiler identity differs')
    save(out / 'EVALUATION_STARTED.json', {'started': datetime.now().astimezone().isoformat(),
        'candidate_manifest_sha256': sha(out / 'CANDIDATES_FROZEN.json')})
    load_config()
    factory = Factory(out, args)
    if factory.unknown:
        # GuardedProvider blocks historical UNKNOWN bodies; current batch journals
        # additionally require a whole-queue stop rather than a fresh factory reset.
        pending = accounting(out)
        if pending['unknown'] or pending['in_flight']:
            raise ValueError('This batch has an unresolved request; evaluation cannot continue')
    source, rows = study(args.source), read(out / 'SPLITS.json')['validation']
    factory.assert_source(source)
    comparisons = [('seed', 'fixed_one'), ('seed', 'recursive'),
                   ('fixed_one', 'recursive'), ('fixed_two', 'recursive')]
    measured = []
    for row in rows:
        bank, reports = ResponseBank(), {}
        for label, policy in arms.items():
            stop_if_unknown(factory)
            folder = out / 'validation' / row['case_id'] / label
            branch = fresh_declarative(source, row, policy, folder, protocol['validation_budget'],
                factory, bank=bank, label=label)
            report = run_rounds(branch, folder)
            record_report(out, 'validation/' + row['case_id'] + '/' + label, folder, report)
            reports[label] = report
            print('DECLARATIVE_VALIDATION', row['case_id'], label, json.dumps(report['quality']), flush=True)
            stop_if_unknown(factory)
        pairs = {}
        for old, new in comparisons:
            pair = compare_reports(reports[old], reports[new], arms[old].compile(), arms[new].compile())
            pair['comparison'] = old + '_vs_' + new
            pairs[pair['comparison']] = pair
        result = {'case_id': row['case_id'], 'quality': {label: report['quality'] for label, report in reports.items()},
                  'comparisons': pairs}
        measured.append(result)
        save(out / 'validation' / row['case_id'] / 'COMPARISONS.json', result)
    ledger = read(out / 'CALL_LEDGER.json')
    if ledger['total']['model_calls'] > protocol['maximum_new_logical_calls'] or ledger['total']['tokens'] > protocol['maximum_new_tokens']:
        raise ValueError('Whole batch exceeded its prospectively frozen logical ceiling')
    lineage = read(out / 'RECURSIVE_LINEAGE.json')
    results = {'measured_cases': len(measured), 'denominator': len(rows), 'cases': measured,
        'arm_successes': {label: sum(case['quality'][label]['success'] for case in measured) for label in arms},
        'logical_cost': ledger['total'], 'accounting': accounting(out),
        'training_cost': read(out / 'TRAINING_ACCOUNTING.json')['cost'],
        'prior_cost_reference': protocol['prior_cost_reference'],
        'recursive_lineage': lineage,
        'conditional_recursive_gain_cases_vs_fixed_two': sum(
            bool(lineage['successor_actually_generated_descendant'] and lineage['descendant_generated']
                 and case['comparisons']['fixed_two_vs_recursive']['accepted']) for case in measured),
        'promoted': False, 'general_rsi_gain_demonstrated': False, 'scope': protocol['scope']}
    save(out / 'RESULTS.json', results)
    paths = sorted(p for p in out.rglob('*.json') if 'code_snapshot' not in p.parts
                   and p.name != 'PREDICTIONS_FROZEN.json')
    save(out / 'PREDICTIONS_FROZEN.json', {p.relative_to(out).as_posix(): sha(p) for p in paths})
    print('DECLARATIVE_COMPLETE', args.run, json.dumps(results['accounting']), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--source', default='capability_stream_dev_42')
    parser.add_argument('--support', default='capability_pilot_43')
    parser.add_argument('--stage', choices=['generate', 'evaluate'], default='generate')
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.deadline.tzinfo is None:
        raise ValueError('Timezone-aware deadline required')
    try:
        generate(args) if args.stage == 'generate' else evaluate(args)
    except Exception as exc:
        out = study(args.run)
        if out.exists():
            save(out / ('ABORTED_' + args.stage + '.json'), {'error_type': type(exc).__name__,
                'error': str(exc)[:1200], 'traceback': traceback.format_exc(), 'accounting': accounting(out),
                'network_retry': False, 'scope': 'Incomplete run; failures remain in the frozen denominator'})
        raise


if __name__ == '__main__':
    main()
    os._exit(0)
