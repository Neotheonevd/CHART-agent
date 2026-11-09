"""Matched within-task continuation of two frozen, genuine failed traces.

Policies come unchanged from the completed strong accumulation study. All arms
receive the same merged facts and historical costs before an equal new suffix.
There is no learning, updater invocation, new RSI generation or fresh test here.
"""
import argparse
import copy
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import run_strong_accumulation as common


HERE = Path(__file__).resolve().parent
ARMS = common.ARMS
SUFFIX = {'model_calls': 12, 'tokens': 400000, 'replays': 48, 'queries': 24}
REPORTS = ('training/train1_seed/REPORT.json', 'training/train1_common_A/REPORT.json')
NAMESPACE = 'matched_failure_within_task'
SCOPE = ('One targeted within-task continuation on the already observed train1 failure. '
         'Both old traces and their costs are shared by every arm; policies are unchanged from study52. '
         'This is not fresh validation, cross-task generalization, or new RSI generation. '
         'Source52 lineage is historical provenance only. Success by the seed can show that extra '
         'budget suffices; it cannot be relabeled an RSI gain. A recursive advantage is single-task conditional evidence.')


def cpu_runtime():
    from v28_rsi.program_agent import ProgramAgent
    from v28_rsi.strong_ledger_agent import StrongLedgerEpisode
    from v28_rsi.strong_ledger_policy import StrongLedgerPolicy
    from v28_rsi.program_runtime import ImprovementProgram
    from v28_rsi.capability_agent import observed_quality
    return SimpleNamespace(Agent=ProgramAgent, Episode=StrongLedgerEpisode,
        Policy=StrongLedgerPolicy, Program=ImprovementProgram, quality=observed_quality)


class SnapshotInspection:
    """Read existing frozen initial facts during CPU preparation; run no tool."""
    def __init__(self, context):
        self.context = copy.deepcopy(context)
        self.public_instructions = copy.deepcopy(context['task_input']['public_requirements'])
        self.stats = {}

    def execute(self, changes=None):
        if changes:
            raise AssertionError('Preparation cannot execute an intervention')
        return copy.deepcopy(self.context['incumbent']['outcome'])

    def replay_specification(self):
        return copy.deepcopy(self.context['task_input']['tools'])


class NoModel:
    def __init__(self, token_cap):
        self.config = SimpleNamespace(max_total_tokens=token_cap)
        self.calls = self.used_tokens = self.unknown_reserved_tokens = 0

    def generate(self, request):
        raise AssertionError('CPU preparation cannot dispatch a model')


def verify_manifest(folder, name):
    path = folder / name
    manifest = common.read(path)
    for relative, expected in manifest.items():
        common.verify_file(common.member(folder, relative), expected)
    return manifest


def frozen_source(name):
    source = common.study(name)
    # Do not prepare against a partially completed or still-changing study52.
    for required in ('RESULTS.json', 'PREDICTIONS_FROZEN.json', 'CANDIDATES_FROZEN.json'):
        if not (source / required).is_file():
            raise ValueError('Source study must finish and freeze predictions before continuation preparation')
    predictions = verify_manifest(source, 'PREDICTIONS_FROZEN.json')
    candidates = verify_manifest(source, 'CANDIDATES_FROZEN.json')
    for name in ('RESULTS.json', 'ARMS.json', 'RECURSIVE_LINEAGE.json', 'SOURCE_PINS.json',
                 'SPLITS.json', 'CANDIDATES_FROZEN.json', *REPORTS):
        if name not in predictions:
            raise ValueError('Required source artifact is not prediction-frozen: ' + name)
    for name in ('ARMS.json', 'RECURSIVE_LINEAGE.json', 'COMMON_TASK_POLICY.json', *REPORTS):
        if predictions.get(name) != candidates.get(name):
            raise ValueError('Policy/training source is not pinned by both source manifests')
    review = common.read(source / 'CANDIDATE_REVIEW.json')
    if review.get('approved') is not True or review.get('candidate_manifest_sha256') != common.sha(source / 'CANDIDATES_FROZEN.json'):
        raise ValueError('Source candidates lack the exact hash-bound review')
    protocol = common.read(source / 'protocol.json')
    for relative, expected in protocol['code'].items():
        common.verify_file(source / 'code_snapshot' / relative, expected)
        common.verify_file(HERE.parent / relative, expected)
    pins = common.read(source / 'SOURCE_PINS.json')
    native = common.study(pins['source'])
    for filename, field in (('cohort.json', 'cohort_sha256'), ('protocol.json', 'source_protocol_sha256'),
                            ('SNAPSHOTS_FROZEN.json', 'snapshot_manifest_sha256')):
        common.verify_file(native / filename, pins[field])
    for relative, expected in pins['snapshots'].items():
        common.verify_file(common.member(native, relative), expected)
    return source, native, predictions, candidates, pins


def physical_cost(ledger):
    rows = ledger.get('receipts', [])
    if (ledger.get('calls') != len(rows) or ledger.get('unknown_reserved_tokens', 0)
            or any(row.get('status') != 'COMPLETE' or row.get('automatic_retry') for row in rows)):
        raise ValueError('The historical failure prefix contains incomplete or retried requests')
    return {'physical_calls': ledger['calls'], 'known_tokens': ledger['used_tokens'],
            'unknown_reserved_tokens': ledger.get('unknown_reserved_tokens', 0)}


def source_input(source, native, predictions, pins):
    split = common.read(source / 'SPLITS.json')
    if len(split['train']) != 2:
        raise ValueError('Source must have the two prospectively ordered training tasks')
    row = copy.deepcopy(split['train'][1])
    relative = 'repair/' + row['case_id'] + '/INITIAL_CONTEXT.json'
    common.verify_file(native / relative, pins['snapshots'][relative])
    context = common.read(native / relative)
    if context['incumbent']['proposal'].get('changes'):
        raise ValueError('The continuation requires the original unmodified native snapshot')
    reports, ledgers, boundaries, records = [], [], [], []
    for relative_report in REPORTS:
        report = common.read(source / relative_report)
        if (report.get('task_key') != row['case_id'] or report.get('split') != 'train'
                or report.get('availability') != 'complete'
                or report.get('quality', {}).get('success') is not False
                or report.get('quality', {}).get('loss') != 1):
            raise ValueError('Both declared train1 branches must be real complete goal1 failures')
        common.check_cost(report['cost'], report['limits'])
        actual_calls = sum('request' in record and not record.get('not_dispatched') for record in report['records'])
        if actual_calls != report['cost']['model_calls']:
            raise ValueError('Historical logical calls disagree with complete source records')
        api_relative = str(Path(relative_report).parent / 'api.json').replace('\\', '/')
        if api_relative not in predictions:
            raise ValueError('Historical API ledger is not source-prediction frozen')
        ledger = common.read(source / api_relative)
        paid = physical_cost(ledger)
        if paid['physical_calls'] > report['cost']['model_calls'] or paid['known_tokens'] > report['cost']['tokens']:
            raise ValueError('Historical physical usage exceeds its logical charges')
        boundaries.append({'source_report': relative_report, 'source_report_sha256': predictions[relative_report],
            'source_api': api_relative, 'source_api_sha256': predictions[api_relative],
            'begin': len(records), 'length': len(report['records']),
            'records_hash': common.digest(report['records']), 'logical_cost': report['cost'], 'physical_cost': paid})
        records.extend(copy.deepcopy(report['records']))
        reports.append(report)
        ledgers.append(paid)
    # Repeated observations from the same original snapshot must not contradict.
    seen = {}
    for record in records:
        if record.get('stage') == 'actual_evaluation':
            receipt = record['receipt']
            key = common.digest(receipt.get('proposal'))
            outcome = common.digest(receipt.get('outcome'))
            if key in seen and seen[key] != outcome:
                raise ValueError('Merged histories disagree about the same ordered intervention')
            seen[key] = outcome
    declarations = common.read(source / 'ARMS.json')
    if set(declarations) != set(ARMS):
        raise ValueError('Keep exactly the three frozen source policies')
    source_result = common.read(source / 'RESULTS.json')
    return {'host_row': row, 'native_context': context, 'native_context_sha256': pins['snapshots'][relative],
        'merged_records': records, 'boundaries': boundaries,
        'prefix_cost': common.sum_costs(report['cost'] for report in reports),
        'prefix_physical_cost': {key: sum(paid[key] for paid in ledgers) for key in ledgers[0]},
        'policies': declarations, 'source_reports': reports,
        'source_study_cost_reference': {'source_result_sha256': predictions['RESULTS.json'],
            **{key: copy.deepcopy(source_result[key]) for key in
               ('logical_cost', 'physical_accounting', 'training_cost', 'learning_cost') if key in source_result},
            'scope': 'Original source52 policy-production and full-study costs remain historical references. '
                     'Only the two same-task traces enter engine prefix counters; unrelated training/validation worlds are not spliced into this task.'},
        'historical_lineage': common.read(source / 'RECURSIVE_LINEAGE.json'),
        'source_common_policy': common.read(source / 'COMMON_TASK_POLICY.json')['policy']}


def prefix_fact_hash(engine):
    return common.digest({'records': engine.records, 'trials': engine.trials, 'incumbent': engine.incumbent,
        'calls': engine.calls, 'logical_tokens': engine.logical_tokens, 'replays': engine.replays,
        'queries': engine.diagnostic_queries, 'initial_public_diagnostics': engine.initial_public_diagnostics})


def restore(data, policy, provider, env, rt):
    context, prefix = data['native_context'], data['prefix_cost']
    engine = rt.Agent(provider, phase='repair', arm='fixed_u', env=env,
        initial={'changes': context['incumbent']['proposal']['changes'], 'outcome': context['incumbent']['outcome']},
        diagnosis=context['task_input'].get('v28_diagnosis'), max_calls=prefix['model_calls'] + SUFFIX['model_calls'],
        max_replays=prefix['replays'] + SUFFIX['replays'], max_queries=prefix['queries'] + SUFFIX['queries'],
        max_rounds=20, frontier_repair=True, host_paired_revisions=True, contrastive_repair=False,
        assay_after_success=False)
    if engine.initial_public_diagnostics != context['task_input']['initial_diagnostics']:
        raise ValueError('Reconstructed original public diagnostics differ from source51')
    engine.incumbent = copy.deepcopy(context['incumbent'])
    engine.trials = copy.deepcopy(context.get('trials', []))
    engine.records = copy.deepcopy(data['merged_records'])
    engine.calls, engine.logical_tokens = prefix['model_calls'], prefix['tokens']
    engine.replays, engine.diagnostic_queries = prefix['replays'], prefix['queries']
    # Preserve every already executed finding before installing any arm policy.
    engine.preserve_tested_results(0)
    declarations = [value['policy'] for value in data['policies'].values()] + [data['source_common_policy']]
    for declaration in declarations:
        for source in rt.Policy.from_dict(declaration).compile().sources().values():
            method = rt.Program(source)
            engine.programs[method.hash] = method.source
    facts_hash = prefix_fact_hash(engine)
    session = rt.Episode(engine, policy, task_key=data['host_row']['case_id'],
        split='train', namespace=NAMESPACE, within=False, recursive=False)
    if session.limits != SUFFIX:
        raise ValueError('Provider/external caps do not describe exactly the new suffix')
    return session, facts_hash


def prepare(args):
    source, native, predictions, candidates, pins = frozen_source(args.source)
    data = source_input(source, native, predictions, pins)
    rt = cpu_runtime()
    expected_state, expected_facts, qualities = None, None, {}
    for label in ARMS:
        value = data['policies'][label]
        policy = rt.Policy.from_dict(value['policy'])
        if policy.policy_hash != value['policy_hash'] or policy.compile().hash != value['compiled_bundle_hash']:
            raise ValueError('Frozen source policy/compiler identity differs')
        session, fact_hash = restore(data, policy, NoModel(data['prefix_cost']['tokens'] + SUFFIX['tokens']),
                                    SnapshotInspection(data['native_context']), rt)
        if expected_state is None:
            expected_state, expected_facts = session.start_state_hash, fact_hash
        if expected_state != session.start_state_hash or expected_facts != fact_hash:
            raise ValueError('The three policies do not start with exactly the same prefix facts/checkpoint')
        qualities[label] = rt.quality(session.engine)
    if any(value['success'] or value['loss'] != 1 for value in qualities.values()):
        raise ValueError('The merged known history is not the declared unresolved goal1 failure')
    data.update(prefix_fact_hash=expected_facts, prefix_checkpoint_hash=expected_state, known_quality=qualities['seed'])
    out = common.study(args.run)
    out.mkdir(exist_ok=False)
    common.save(out / 'COMMON_PREFIX.json', data)
    common.save(out / 'POLICIES_FROZEN.json', data['policies'])
    source_pins = {'source_study': source.name, 'native_source': native.name,
        'source_prediction_manifest_sha256': common.sha(source / 'PREDICTIONS_FROZEN.json'),
        'source_candidate_manifest_sha256': common.sha(source / 'CANDIDATES_FROZEN.json'),
        'source_protocol_sha256': common.sha(source / 'protocol.json'),
        'source_pins_sha256': common.sha(source / 'SOURCE_PINS.json'),
        'native_snapshot_manifest_sha256': common.sha(native / 'SNAPSHOTS_FROZEN.json'),
        'source_result_sha256': common.sha(source / 'RESULTS.json')}
    common.save(out / 'SOURCE_PINS.json', source_pins)
    files = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__), HERE / 'run_strong_accumulation.py',
        HERE / 'run_attribution.py', HERE / 'run_repair.py',
        HERE.parent / 'implementation/corex_rsi/tau2_adapter.py',
        HERE.parent / 'upgrade_v2/runtime/http_provider.py', HERE.parent / 'upgrade_v2/runtime/corex_runtime.py']
    code = {}
    for path in files:
        relative = path.relative_to(HERE.parent).as_posix()
        target = out / 'code_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        code[relative] = common.sha(path)
    common.save(out / 'protocol.json', {'args': dict(vars(args), deadline=args.deadline.isoformat()), 'code': code,
        'suffix_budget_per_arm': SUFFIX, 'maximum_new_logical_calls': 36, 'maximum_new_tokens': 1200000,
        'arms': list(ARMS), 'denominator': 3, 'known_prefix_quality': data['known_quality'],
        'historical_prefix_logical_cost': data['prefix_cost'], 'historical_prefix_physical_cost': data['prefix_physical_cost'],
        'source_study_cost_reference': data['source_study_cost_reference'],
        'prefix_fact_hash': expected_facts, 'prefix_checkpoint_hash': expected_state,
        'merge_contract': 'Complete train1_seed and train1_common_A records are concatenated without rewriting old facts. preserve_tested_results(0) reconstructs all cached trials and the protected incumbent. Every arm receives both histories, observations and checkpoints. Original source costs are summed and referenced, never reset to zero.',
        'budget_contract': 'Engine counters start at both historical cost sums; external caps are prefix+suffix. Each actual provider has at most12 new calls and token ceiling prefix_logical_tokens+400k. StrongLedgerEpisode.start_cost subtracts the historical counters so the reported suffix is exactly12/400k/48/24. Logical response reuse charges every arm; physical savings are not RSI efficiency.',
        'isolation_contract': 'Preparation inspects only existing frozen snapshot facts using a read-only CPU snapshot facade, not a new tool observation or provider. Execution reconstructs the original native environment by host-only task selector. Encoded task_id and gold do not enter task prompts. There is no updater invocation or rule change.',
        'interpretation': SCOPE})
    common.freeze_files(out, 'INPUTS_FROZEN.json', sorted(out.glob('*.json')))
    return out


def verify(out, args):
    protocol = common.read(out / 'protocol.json')
    if protocol['args']['deadline'] != args.deadline.isoformat():
        raise ValueError('Keep the frozen continuation deadline')
    if args.source is not None and args.source != protocol['args']['source']:
        raise ValueError('Keep the frozen source study')
    for relative, expected in common.read(out / 'INPUTS_FROZEN.json').items():
        common.verify_file(common.member(out, relative), expected)
    for relative, expected in protocol['code'].items():
        common.verify_file(HERE.parent / relative, expected)
    source, native, predictions, candidates, pins = frozen_source(protocol['args']['source'])
    saved = common.read(out / 'SOURCE_PINS.json')
    for filename, field in (('PREDICTIONS_FROZEN.json', 'source_prediction_manifest_sha256'),
                            ('CANDIDATES_FROZEN.json', 'source_candidate_manifest_sha256'),
                            ('protocol.json', 'source_protocol_sha256'), ('SOURCE_PINS.json', 'source_pins_sha256'),
                            ('RESULTS.json', 'source_result_sha256')):
        common.verify_file(source / filename, saved[field])
    common.verify_file(native / 'SNAPSHOTS_FROZEN.json', saved['native_snapshot_manifest_sha256'])
    return protocol


def run(args):
    out = common.study(args.run)
    protocol = verify(out, args)
    if (out / 'CONTINUATION_STARTED.json').exists():
        raise ValueError('A started continuation is never automatically repeated')
    common.save(out / 'CONTINUATION_STARTED.json', {'started': datetime.now().astimezone().isoformat(), 'automatic_retry': False})
    data = common.read(out / 'COMMON_PREFIX.json')
    rt = common.runtime()
    rt.load_config()
    factory, bank, reports = common.Factory(out, args, rt), rt.Bank(), {}
    policies = {label: rt.Policy.from_dict(data['policies'][label]['policy']) for label in ARMS}
    for label, policy in policies.items():
        folder = out / 'continuation' / label
        if factory.state['stop'] or datetime.now(args.deadline.tzinfo) >= args.deadline:
            report = common.skipped(label, SUFFIX, factory.state.get('reason', 'Frozen deadline'))
        else:
            try:
                provider_limits = dict(SUFFIX, tokens=data['prefix_cost']['tokens'] + SUFFIX['tokens'])
                model = factory.model(folder, provider_limits, bank=bank, label=label)
                session, facts = restore(data, policy, model, rt.environment(data['host_row']['task_id']), rt)
                if facts != protocol['prefix_fact_hash'] or session.start_state_hash != protocol['prefix_checkpoint_hash']:
                    raise ValueError('Native continuation prefix differs from the CPU-frozen common state')
            except Exception as exc:
                common.stop_queue(factory.state, 'continuation_setup_contract_failure')
                report = common.skipped(label, SUFFIX, 'continuation_setup_contract_failure')
                report['setup_error'] = {'type': type(exc).__name__, 'message': str(exc)[:800]}
            else:
                session.engine.checkpoint_callback = lambda *_, s=session, f=folder: common.save(f / 'progress.json', s.report())
                report = common.safe_run(session)
        report.update(prefix_fact_hash=protocol['prefix_fact_hash'], prefix_checkpoint_hash=protocol['prefix_checkpoint_hash'],
            historical_prefix_cost=data['prefix_cost'], historical_prefix_physical_cost=data['prefix_physical_cost'],
            lifetime_logical_cost=common.sum_costs([data['prefix_cost'], report['cost']]), scope=SCOPE)
        common.record_report(out, 'continuation/' + label, folder, report)
        reports[label] = report
        print('MATCHED_CONTINUATION', data['host_row']['case_id'], label, report.get('availability'), flush=True)
    comparisons = {}
    for old, new in (('seed', 'fixed_two'), ('seed', 'recursive'), ('fixed_two', 'recursive')):
        if reports[old]['quality'] is None or reports[new]['quality'] is None:
            comparison = {'accepted': False, 'availability': 'not_measured'}
        else:
            comparison = rt.compare(reports[old], reports[new], policies[old].compile(), policies[new].compile())
        comparisons[old + '_vs_' + new] = comparison
    ledger = common.read(out / 'CALL_LEDGER.json')
    if ledger['total']['model_calls'] > 36 or ledger['total']['tokens'] > 1200000:
        raise ValueError('Matched continuation exceeded its new-only batch allowance')
    quality = {label: report['quality'] for label, report in reports.items()}
    recursive_unique = bool((quality['recursive'] or {}).get('success')
        and not (quality['seed'] or {}).get('success') and not (quality['fixed_two'] or {}).get('success')
        and comparisons['seed_vs_recursive'].get('accepted') and comparisons['fixed_two_vs_recursive'].get('accepted'))
    result = {'denominator': 3, 'task_cases': 1, 'quality': quality, 'comparisons': comparisons,
        'new_logical_cost': ledger['total'], 'historical_prefix_cost_reference': data['prefix_cost'],
        'source_study_cost_reference': data['source_study_cost_reference'],
        'physical_accounting': common.accounting(out), 'queue_state': factory.state,
        'seed_also_succeeded_with_extra_budget': bool((quality['seed'] or {}).get('success')),
        'recursive_unique_conditional_task_success': recursive_unique,
        'source52_recursive_lineage': data['historical_lineage'], 'new_rsi_generation': False,
        'cross_task_generalization_demonstrated': False, 'scope': SCOPE}
    common.save(out / 'RESULTS.json', result)
    paths = [path for path in out.rglob('*.json') if 'code_snapshot' not in path.parts
             and path.name != 'PREDICTIONS_FROZEN.json']
    common.freeze_files(out, 'PREDICTIONS_FROZEN.json', sorted(paths))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--source')
    parser.add_argument('--stage', choices=('prepare', 'run'), default='prepare')
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    if args.deadline.tzinfo is None:
        raise ValueError('Timezone-aware deadline required')
    if args.prepare_only:
        args.stage = 'prepare'
    if args.stage == 'prepare':
        if args.source is None:
            args.source = 'strong_accumulation_52'
        out = prepare(args)
        print('MATCHED_FAILURE_PREFLIGHT', args.run, '0 API calls; 3 arms; 36 new logical calls ceiling', flush=True)
        return out
    run(args)
    return common.study(args.run)


if __name__ == '__main__':
    main()
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
