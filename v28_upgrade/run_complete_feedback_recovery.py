"""Recover learner feedback completeness without changing old experiments.

Four bounded research proposals consume complete frozen training evidence.
After exact-manifest review, unchanged proposed policies run on one common
merged failure prefix. No training rerun, new validation claim or hand repair.
"""
import argparse
import copy
from datetime import datetime
import importlib
import json
from pathlib import Path

import run_strong_accumulation as common
import run_matched_failure_continuation as continuation


HERE = Path(__file__).resolve().parent
ARMS = common.ARMS
GENERATION = {'model_calls': 1, 'tokens': 150000, 'replays': 0, 'queries': 0}
LEARNED_ARM = {'model_calls': 2, 'tokens': 300000, 'replays': 0, 'queries': 0}
SUFFIX = continuation.SUFFIX
SEMANTIC_STATUSES = {'supported', 'unknown', 'contradicted'}
SCOPE = ('Complete-feedback recovery on already observed study52 training data and one same-task '
         'merged goal1 failure. This is not fresh validation, cross-task generalization or SOTA. '
         'Four new research proposals and all failures are retained; task policy candidates are '
         'never chosen by observed continuation scores. A model explanation can remain unsupported '
         'or contradicted even if a resulting method has conditional task utility.')


def feedback_packet(document):
    if not isinstance(document, dict):
        raise ValueError('A complete-feedback JSON object is required')
    for key in ('observed_process', 'feedback'):
        if isinstance(document.get(key), dict) and 'events' in document[key]:
            return document[key]
    if isinstance(document.get('events'), list):
        return document
    raise ValueError('Complete feedback must contain an observed_process/feedback event packet')


def build_feedback(source, args):
    helper = importlib.import_module('v28_rsi.complete_process_feedback')
    labels = ('training/train0_seed', 'training/train1_seed', 'training/train1_common_A')
    source_records = {label: common.read(source / label / 'REPORT.json')['records'] for label in labels}
    legacy = importlib.import_module('legacy_feedback_windows').legacy_visibility_disclosures(source)
    required = list(dict.fromkeys([*legacy['required_record_hashes'], *args.required_evidence_hash]))
    prior = []
    if not args.exclude_prior_attempts:
        for label in ('fixed_one', 'fixed_two', 'recursive_meta', 'recursive_child'):
            raw = common.read(source / 'learning' / label / 'PROPOSAL.json')['raw']
            prior.append({'label': label, 'raw_output': raw})
        prior.append({'stage': 'legacy_visibility_comparison', 'mechanical_data_facts': True,
            'not_execution_evidence': True, 'disclosures': legacy['disclosures']})
    if args.feedback_file:
        document = common.read(args.feedback_file)
    else:
        document = helper.build_complete_process_feedback(source_records, maximum_bytes=95000,
            max_actions=16, observed_quality=None, prior_outputs=prior, required_record_hashes=required,
            source_report_hashes={label: common.sha(source / label / 'REPORT.json') for label in labels},
            result_text_limit=100000, diagnostic_text_limit=100000)
    # Add only the original public goal, not a diagnosis, tools or repair guide.
    pins = common.read(source / 'SOURCE_PINS.json')
    native = common.study(pins['source'])
    training = common.read(source / 'SPLITS.json')['train']
    goals = {}
    for label, index in (('training/train0_seed', 0), ('training/train1_seed', 1), ('training/train1_common_A', 1)):
        relative = 'repair/' + training[index]['case_id'] + '/INITIAL_CONTEXT.json'
        common.verify_file(native / relative, pins['snapshots'][relative])
        public = common.read(native / relative)['task_input']['public_requirements']
        goal = public.get('reason_for_call', public) if isinstance(public, dict) else public
        goals[label] = {'reason_for_call': copy.deepcopy(goal), 'source_snapshot_sha256': pins['snapshots'][relative]}
    packet = feedback_packet(document)
    if 'public_requirements_by_source' in packet and packet['public_requirements_by_source'] != goals:
        raise ValueError('Supplied public goals differ from their frozen native snapshots')
    packet['public_requirements_by_source'] = goals
    integrity = packet['feedback_integrity']
    integrity['evidence_selection_maximum_bytes'] = integrity['maximum_bytes']
    integrity['maximum_bytes'] = 100000
    integrity['public_requirements_hash'] = common.digest(goals)
    for _ in range(4):
        integrity['serialized_utf8_bytes'] = len(json.dumps(packet, ensure_ascii=False,
            separators=(',', ':'), allow_nan=False).encode('utf-8'))
    # The helper owns lossless ordered structure and its provenance checks.
    helper.validate_complete_feedback(packet, source_records=source_records, prior_outputs=prior)
    packet = feedback_packet(document)
    if not isinstance(packet.get('events'), list) or not packet['events']:
        raise ValueError('Complete feedback must expose actual evidence events')
    if not set(required) <= {event['record_hash'] for event in packet['events']}:
        raise ValueError('Complete feedback omits a required mechanically identified source event')
    if len(json.dumps(packet, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')) > 100000:
        raise ValueError('Complete feedback exceeds its frozen 100k-byte allowance; never truncate plans')
    from v28_rsi.capability_agent import clean_learning_input
    clean_learning_input(packet)
    for row in common.read(source / 'SPLITS.json')['train']:
        if row['task_id'] in json.dumps(packet, ensure_ascii=False):
            raise ValueError('Encoded host fault identity entered learner feedback')
    return document


def facts_without_policies(data):
    return common.digest({key: value for key, value in data.items() if key != 'policies'})


def verify_prefix_policies(data, rt):
    states, facts = [], []
    for label in ARMS:
        value = data['policies'][label]
        policy = rt.Policy.from_dict(value['policy'])
        if policy.policy_hash != value['policy_hash'] or policy.compile().hash != value['compiled_bundle_hash']:
            raise ValueError('Policy/compiler identity differs from frozen declaration')
        session, fact = continuation.restore(data, policy,
            continuation.NoModel(data['prefix_cost']['tokens'] + SUFFIX['tokens']),
            continuation.SnapshotInspection(data['native_context']), rt)
        states.append(session.start_state_hash)
        facts.append(fact)
    if len(set(states)) != 1 or len(set(facts)) != 1:
        raise ValueError('Three policies do not receive exactly the same restored facts/checkpoint')
    return states[0], facts[0]


def inspect_generation_sizes(data, parent, packet):
    """Serialize the real updater requests through a CPU-only capture facade."""
    rt = continuation.cpu_runtime()
    sizes = []
    class Capture:
        def __init__(self):
            self.config = type('Limits', (), {'max_total_tokens': 150000})()
            self.calls = self.used_tokens = 0
            self.requests = []

        def prepare(self, request):
            canonical = json.dumps(request['messages'], ensure_ascii=False, sort_keys=True,
                                   separators=(',', ':'), allow_nan=False).encode('utf-8')
            return request, len(canonical) + 256 + 6000

        def generate(self, request):
            self.requests.append(copy.deepcopy(request))
            raise ValueError('CPU sizing only; no model was dispatched')
    for meta in (False, True):
        provider = Capture()
        context = data['native_context']
        engine = rt.Agent(provider, phase='repair', env=continuation.SnapshotInspection(context),
            initial={'changes': context['incumbent']['proposal']['changes'], 'outcome': context['incumbent']['outcome']},
            max_calls=1, max_replays=0, max_queries=0, max_rounds=1)
        session = rt.Episode(engine, parent, task_key=data['host_row']['case_id'], split='train',
                            namespace='complete_feedback_request_inspection', within=True, recursive=True)
        session.propose(packet, (), meta=meta, between_tasks=True)
        request_rows = [row for row in engine.records if 'request' in row]
        if len(request_rows) != 1:
            raise ValueError('The actual updater did not construct exactly one bounded request')
        request = request_rows[0]['request']
        _, reservation = provider.prepare(request)
        sizes.append({'function': 'revise' if meta else 'improve', 'request_hash': common.digest(request),
                      'conservative_input_output_reservation': reservation, 'model_dispatches': 0})
        if reservation > GENERATION['tokens']:
            raise ValueError('Complete input cannot fit the150k generation allowance; defer without truncation or retry')
    return sizes


def prepare(args):
    source, native, predictions, candidates, pins = continuation.frozen_source(args.source)
    data = continuation.source_input(source, native, predictions, pins)
    document = build_feedback(source, args)
    rt = continuation.cpu_runtime()
    state, facts = verify_prefix_policies(data, rt)
    parent = rt.Policy.from_dict(data['source_common_policy'])
    seed = rt.Policy.from_dict(data['policies']['seed']['policy'])
    if common.function_identity(parent, rt)['modifier'] != common.function_identity(seed, rt)['modifier']:
        raise ValueError('The common P_A must retain original U0 updater functions')
    sizes = inspect_generation_sizes(data, parent, feedback_packet(document))
    out = common.study(args.run)
    out.mkdir(exist_ok=False)
    common.save(out / 'COMMON_PREFIX.json', data)
    common.save(out / 'COMMON_PARENT_POLICY.json', {'policy': parent.export(),
        'policy_hash': parent.policy_hash, 'compiled_bundle_hash': parent.compile().hash})
    common.save(out / 'SEED_POLICY.json', seed.export())
    common.save(out / 'FEEDBACK_FROZEN.json', document)
    common.save(out / 'GENERATION_REQUEST_SIZE_PREFLIGHT.json', {'requests': sizes, 'new_api_requests': 0})
    common.save(out / 'SOURCE_PINS.json', {'source': source.name, 'native': native.name,
        'predictions_sha256': common.sha(source / 'PREDICTIONS_FROZEN.json'),
        'candidates_sha256': common.sha(source / 'CANDIDATES_FROZEN.json'),
        'source_result_sha256': common.sha(source / 'RESULTS.json'),
        'native_snapshots_sha256': common.sha(native / 'SNAPSHOTS_FROZEN.json'),
        'feedback_source_file_sha256': common.sha(args.feedback_file) if args.feedback_file else None})
    helper_file = HERE / 'v28_rsi/complete_process_feedback.py'
    files = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__), helper_file,
        HERE / 'legacy_feedback_windows.py',
        HERE / 'run_strong_accumulation.py', HERE / 'run_matched_failure_continuation.py',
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
    argument_values = dict(vars(args), deadline=args.deadline.isoformat(),
                           feedback_file=str(args.feedback_file) if args.feedback_file else None)
    common.save(out / 'protocol.json', {'args': argument_values, 'code': code,
        'learning_call_budget': GENERATION, 'learning_arm_budget': LEARNED_ARM,
        'suffix_budget': SUFFIX, 'maximum_new_logical_calls': 40, 'maximum_new_tokens': 1800000,
        'maximum_new_replays': 144, 'maximum_new_queries': 72,
        'arms': list(ARMS), 'denominator': 3, 'feedback_sha256': common.sha(out / 'FEEDBACK_FROZEN.json'),
        'historical_prefix_cost': data['prefix_cost'], 'historical_prefix_physical_cost': data['prefix_physical_cost'],
        'source_study_cost_reference': data['source_study_cost_reference'],
        'prefix_state_hash': state, 'prefix_fact_hash': facts,
        'facts_without_policies_hash': facts_without_policies(data),
        'parent_policy_hash': parent.policy_hash,
        'generation_contract': 'Fixed U0(P_A) then the same U0 updates its retained first research candidate. Separately U0.revise(P_A) proposes U1, then actual U1.improve(P_A) proposes a task descendant. Each group has2calls/300k, zero modifier tools. All four raw proposals and complete failed costs remain; no intermediate semantic approval or score selection. Unknown refs, wrong phase role, invalid schema/code/leakage and scope changes are mechanical rejection, retaining the preceding policy.',
        'feedback_contract': 'FEEDBACK_FROZEN is built from full raw study52 training records. Ordered plans, per-action results, final public diagnostics and producer identity are not sliced to8. Builder result_text_limit and diagnostic_text_limit are explicitly100000, preserving full required source text in this batch; choose fewer whole optional events rather than clip evidence. Select evidence within95k compact UTF-8 bytes, then add only the original train public reason_for_call and frozen snapshot hash; whole model packet stays within100k. Actual VM input+6000output conservative reservations are separately checked against150k. Complete helper structures are passed directly; common.bounded_feedback is never applied. Optional old outputs are explicitly untrusted prior learner outputs, with mechanical old-visible/full-count/last differences only; no supplied diagnosis or repair recipe.',
        'review_contract': 'Exact candidate-manifest approval checks experiment boundaries/input integrity/references/no case-specific gold or hand-written answers. Semantic supported/unknown/contradicted labels are a separate audit and never select prompts by likely score or silently edit model output. Mechanically valid but semantically wrong research candidates may still be measured; their explanation is not called valid.',
        'continuation_contract': 'Only data.policies changes between COMMON_PREFIX and CANDIDATE_PREFIX. All original world facts/trials/observations, cost counters and source cost references are byte-content equivalent. CPU checkpoint/fact hashes for all3 candidates must match the original common prefix before evaluation. Actual native restoration must match again. Provider has12new calls and prefix logicaltokens+400k cap; external counters/caps preserve prefix+suffix.',
        'scope': SCOPE, 'automatic_network_retry': False, 'inference_gold_access': False})
    common.freeze_files(out, 'INPUTS_FROZEN.json', sorted(out.glob('*.json')))
    return out


def verify(out, args):
    protocol = common.read(out / 'protocol.json')
    if protocol['args']['deadline'] != args.deadline.isoformat():
        raise ValueError('Keep the frozen recovery deadline')
    if args.source is not None and args.source != protocol['args']['source']:
        raise ValueError('Keep the frozen source study')
    for relative, expected in common.read(out / 'INPUTS_FROZEN.json').items():
        common.verify_file(common.member(out, relative), expected)
    for relative, expected in protocol['code'].items():
        common.verify_file(HERE.parent / relative, expected)
    source, native, predictions, candidates, pins = continuation.frozen_source(protocol['args']['source'])
    saved = common.read(out / 'SOURCE_PINS.json')
    common.verify_file(source / 'PREDICTIONS_FROZEN.json', saved['predictions_sha256'])
    common.verify_file(source / 'CANDIDATES_FROZEN.json', saved['candidates_sha256'])
    common.verify_file(source / 'RESULTS.json', saved['source_result_sha256'])
    common.verify_file(native / 'SNAPSHOTS_FROZEN.json', saved['native_snapshots_sha256'])
    common.verify_file(out / 'FEEDBACK_FROZEN.json', protocol['feedback_sha256'])
    return source, native, protocol


def propose(out, native, row, parent, label, packet, protocol, factory, rt, *, meta=False, bank=None):
    chosen, result, report = common.proposal(out, native, row, parent, label, packet,
        protocol, factory, rt, meta=meta, bank=bank)
    # The declared repair schema has only these actually executed phase roles.
    raw = result.get('raw', {})
    allowed = {'updater'} if meta else {'reader', 'repairer'}
    if result['generated'] and raw.get('updates') and raw.get('target') not in allowed:
        common.save(out / 'learning' / label / 'PHASE_SCOPE_REJECTION.json', {
            'raw_output_hash': common.digest(raw), 'proposed_policy_hash': chosen.policy_hash,
            'reason': 'Wrong target for the declared repair phase', 'allowed_targets': sorted(allowed),
            'retained_parent_policy_hash': parent.policy_hash})
        chosen = parent
        result = dict(result, generated=False, phase_scope_rejected=True,
            retained_policy_hash=parent.policy_hash, policy=parent.export(), policy_hash=parent.policy_hash,
            compiled_bundle_hash=parent.compile().hash)
    return chosen, result, report


def generate(args):
    out = common.study(args.run)
    source, native, protocol = verify(out, args)
    common.begin(out, 'generation', args)
    rt = common.runtime()
    rt.load_config()
    factory, bank = common.Factory(out, args, rt), rt.Bank()
    data = common.read(out / 'COMMON_PREFIX.json')
    parent = rt.Policy.from_dict(common.read(out / 'COMMON_PARENT_POLICY.json')['policy'])
    seed = rt.Policy.from_dict(common.read(out / 'SEED_POLICY.json'))
    packet = feedback_packet(common.read(out / 'FEEDBACK_FROZEN.json'))
    row = data['host_row']
    first, first_result, first_report = propose(out, native, row, parent, 'fixed_one', packet,
        protocol, factory, rt, bank=bank)
    successor, meta_result, meta_report = propose(out, native, row, parent, 'recursive_meta', packet,
        protocol, factory, rt, meta=True, bank=bank)
    second_packet = copy.deepcopy(packet)
    own = {'stage': 'untrusted_own_previous_learner_output', 'raw_output': copy.deepcopy(first_result['raw']),
           'scope': 'Own unmeasured prior proposal; its claim is not a task observation or established explanation.'}
    second_packet['events'].append({'record_hash': common.digest(own), 'observed_event': own})
    # Never compress the complete packet to make room for an own proposal.
    # The ordinary conservative150k provider reservation may explicitly defer.
    fixed, second_result, second_report = propose(out, native, row, first, 'fixed_two', second_packet,
        protocol, factory, rt, bank=bank)
    recursive, child_result, child_report = propose(out, native, row, successor, 'recursive_child', packet,
        protocol, factory, rt, bank=bank)
    fixed_cost = common.sum_costs([first_report['cost'], second_report['cost']])
    recursive_cost = common.sum_costs([meta_report['cost'], child_report['cost']])
    common.check_cost(fixed_cost, LEARNED_ARM)
    common.check_cost(recursive_cost, LEARNED_ARM)
    modifier = rt.Program(successor.compile().modifier)
    actual_use = any(record.get('stage') == 'capability_execution' and record.get('role') == 'modifier'
        and record.get('function') == 'improve' and record.get('program_hash') == modifier.hash
        and record.get('function_hash') == modifier.function_hash('improve') and not record.get('error')
        for record in child_report['records'])
    old_identity, new_identity = common.function_identity(parent, rt), common.function_identity(successor, rt)
    lineage = {'common_parent_policy_hash': parent.policy_hash, 'meta_generated': meta_result['generated'],
        'updater_function_changed': old_identity['modifier'] != new_identity['modifier'],
        'same_parent_task_functions': all(old_identity[role] == new_identity[role] for role in old_identity if role != 'modifier'),
        'actual_successor_modifier_invoked': actual_use,
        'successor_actually_generated_descendant': bool(meta_result['generated'] and child_result['generated'] and actual_use),
        'successor_policy_hash': successor.policy_hash, 'modifier_program_hash': modifier.hash,
        'modifier_improve_function_hash': modifier.function_hash('improve')}
    common.save(out / 'RECURSIVE_LINEAGE.json', lineage)
    policies = {'seed': seed, 'fixed_two': fixed, 'recursive': recursive}
    declarations = {label: {'policy': policy.export(), 'policy_hash': policy.policy_hash,
        'compiled_bundle_hash': policy.compile().hash} for label, policy in policies.items()}
    candidate_data = copy.deepcopy(data)
    candidate_data['policies'] = declarations
    if facts_without_policies(candidate_data) != protocol['facts_without_policies_hash']:
        raise ValueError('Candidate construction changed historical facts rather than only policies')
    checkpoint, facts = verify_prefix_policies(candidate_data, continuation.cpu_runtime())
    if checkpoint != protocol['prefix_state_hash'] or facts != protocol['prefix_fact_hash']:
        raise ValueError('New policies do not share the original matched failure prefix')
    common.save(out / 'CANDIDATE_PREFIX.json', candidate_data)
    common.save(out / 'ARMS.json', declarations)
    for label, policy in (*policies.items(), ('fixed_one_reference', first), ('successor_updater', successor)):
        common.save(out / 'resolved' / (label + '.json'), {'policy': policy.export(), 'sources': policy.compile().sources()})
    common.save(out / 'GENERATION_SUMMARY.json', {'fixed_two_cost': fixed_cost, 'recursive_cost': recursive_cost,
        'total_cost': common.sum_costs([fixed_cost, recursive_cost]), 'queue_state': factory.state,
        'scope': SCOPE, 'semantic_status': 'Unassessed; model explanations are not promoted to observed facts'})
    common.save(out / 'GENERATION_CALL_LEDGER_FROZEN.json', common.read(out / 'CALL_LEDGER.json'))
    files = [path for path in out.rglob('*.json') if 'code_snapshot' not in path.parts
             and path.name not in {'CALL_LEDGER.json', 'CANDIDATES_FROZEN.json'}]
    common.freeze_files(out, 'CANDIDATES_FROZEN.json', sorted(files))
    print('COMPLETE_FEEDBACK_CANDIDATES_FROZEN', args.run, common.sha(out / 'CANDIDATES_FROZEN.json'), flush=True)


def review_status(review):
    statuses = review.get('semantic_status', {})
    if not isinstance(statuses, dict) or any(value not in SEMANTIC_STATUSES for value in statuses.values()):
        raise ValueError('Semantic audit labels must be supported, unknown or contradicted')
    return {label: statuses.get(label, 'unknown') for label in ('fixed_one', 'fixed_two', 'recursive_meta', 'recursive_child')}


def evaluate(args):
    out = common.study(args.run)
    source, native, protocol = verify(out, args)
    for relative, expected in common.read(out / 'CANDIDATES_FROZEN.json').items():
        common.verify_file(common.member(out, relative), expected)
    review = common.read(out / 'CANDIDATE_REVIEW.json')
    if review.get('approved') is not True or review.get('candidate_manifest_sha256') != common.sha(out / 'CANDIDATES_FROZEN.json'):
        raise ValueError('Approve the exact candidate manifest before any continuation')
    semantic_status = review_status(review)
    common.begin(out, 'evaluation', args)
    data = common.read(out / 'CANDIDATE_PREFIX.json')
    if facts_without_policies(data) != protocol['facts_without_policies_hash']:
        raise ValueError('Candidate prefix changed original failure facts')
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
                limits = dict(SUFFIX, tokens=data['prefix_cost']['tokens'] + SUFFIX['tokens'])
                model = factory.model(folder, limits, bank=bank, label=label)
                session, facts = continuation.restore(data, policy, model, rt.environment(data['host_row']['task_id']), rt)
                if facts != protocol['prefix_fact_hash'] or session.start_state_hash != protocol['prefix_state_hash']:
                    raise ValueError('Native restored prefix differs from frozen same-history state')
            except Exception as exc:
                common.stop_queue(factory.state, 'complete_feedback_continuation_setup_failure')
                report = common.skipped(label, SUFFIX, 'complete_feedback_continuation_setup_failure')
                report['setup_error'] = {'type': type(exc).__name__, 'message': str(exc)[:800]}
            else:
                session.engine.checkpoint_callback = lambda *_, s=session, f=folder: common.save(f / 'progress.json', s.report())
                report = common.safe_run(session)
        report.update(historical_prefix_cost=data['prefix_cost'], prefix_fact_hash=protocol['prefix_fact_hash'],
            prefix_checkpoint_hash=protocol['prefix_state_hash'],
            lifetime_task_logical_cost=common.sum_costs([data['prefix_cost'], report['cost']]), scope=SCOPE)
        common.record_report(out, 'continuation/' + label, folder, report)
        reports[label] = report
        print('COMPLETE_FEEDBACK_CONTINUATION', data['host_row']['case_id'], label, report.get('availability'), flush=True)
    pairs = {}
    for old, new in (('seed', 'fixed_two'), ('seed', 'recursive'), ('fixed_two', 'recursive')):
        pairs[old + '_vs_' + new] = ({'accepted': False, 'availability': 'not_measured'}
            if reports[old]['quality'] is None or reports[new]['quality'] is None else
            rt.compare(reports[old], reports[new], policies[old].compile(), policies[new].compile()))
    ledger = common.read(out / 'CALL_LEDGER.json')
    if ledger['total']['model_calls'] > 40 or ledger['total']['tokens'] > 1800000:
        raise ValueError('Recovery batch exceeded its four-generation-plus-three-suffix allowance')
    lineage = common.read(out / 'RECURSIVE_LINEAGE.json')
    quality = {label: report['quality'] for label, report in reports.items()}
    common.save(out / 'RESULTS.json', {'denominator': 3, 'task_cases': 1, 'quality': quality, 'comparisons': pairs,
        'new_logical_cost_including_generation': ledger['total'], 'physical_accounting': common.accounting(out),
        'generation_cost': common.read(out / 'GENERATION_SUMMARY.json'),
        'historical_prefix_cost_reference': data['prefix_cost'], 'source_study_cost_reference': data['source_study_cost_reference'],
        'recursive_lineage': lineage, 'semantic_explanation_status': semantic_status,
        'conditional_recursive_utility_vs_fixed': bool(lineage['successor_actually_generated_descendant']
            and lineage['updater_function_changed'] and pairs['fixed_two_vs_recursive'].get('accepted')),
        'seed_also_succeeded_with_extra_budget': bool((quality['seed'] or {}).get('success')),
        'model_explanations_are_observed_facts': False, 'cross_task_generalization_demonstrated': False,
        'queue_state': factory.state, 'scope': SCOPE})
    files = [path for path in out.rglob('*.json') if 'code_snapshot' not in path.parts
             and path.name != 'PREDICTIONS_FROZEN.json']
    common.freeze_files(out, 'PREDICTIONS_FROZEN.json', sorted(files))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--source')
    parser.add_argument('--stage', choices=('prepare', 'generate', 'evaluate'), default='prepare')
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--feedback-file', type=Path)
    parser.add_argument('--required-evidence-hash', action='append', default=[])
    parser.add_argument('--exclude-prior-attempts', action='store_true')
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
        print('COMPLETE_FEEDBACK_PREFLIGHT', args.run, '0 API calls; max40new calls/1.8m tokens', flush=True)
        return out
    {'generate': generate, 'evaluate': evaluate}[args.stage](args)
    return common.study(args.run)


if __name__ == '__main__':
    main()
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
