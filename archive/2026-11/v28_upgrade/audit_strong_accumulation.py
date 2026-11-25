"""Independent offline audit of a completed strong-ledger accumulation batch.

Only frozen declarations, public receipts and accounting artifacts are read.
The actual snapshot compiler/comparator is imported; no provider/environment,
task registry, hidden assertion or model API is invoked. Output is exclusive.
"""
import argparse
import ast
import hashlib
import importlib
import itertools
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
OUTPUT = 'POSTFREEZE_STRONG_AUDIT.json'
COST_FIELDS = ('model_calls', 'tokens', 'replays', 'queries')
ARMS = ('seed', 'fixed_two', 'recursive')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def member(root, name):
    path = (root / str(name).replace('\\', '/')).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Artifact escapes the declared study: ' + str(name))
    return path


def costs(values):
    values = list(values)
    return {key: sum(value.get(key, 0) for value in values) for key in COST_FIELDS}


def promptless(function):
    function = ast.parse(ast.unparse(function)).body[0]
    for node in ast.walk(function):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id == 'api'
                and node.func.attr == 'ask'):
            node.args[0] = ast.Constant('fixed-system-slot')
    return ast.dump(function, include_attributes=False)


def audit(out):
    out = Path(out).resolve()
    errors, warnings, checks = [], [], {}

    def require(condition, message):
        if not condition:
            errors.append(message)
        return bool(condition)

    protocol, result = read(out / 'protocol.json'), read(out / 'RESULTS.json')
    for filename in ('INPUTS_FROZEN.json', 'TRAINING_FROZEN.json',
                     'CANDIDATES_FROZEN.json', 'PREDICTIONS_FROZEN.json'):
        manifest = read(out / filename)
        checks[filename + '_members'] = len(manifest)
        for relative, expected in manifest.items():
            path = member(out, relative)
            require(path.is_file() and sha(path) == expected, filename + ': changed member ' + relative)
    candidate_manifest = read(out / 'CANDIDATES_FROZEN.json')
    require('CALL_LEDGER.json' not in candidate_manifest and
            'LEARNING_CALL_LEDGER_FROZEN.json' in candidate_manifest,
            'Candidate seal must bind the immutable learning ledger, not the mutable whole-run ledger')
    checks['candidate_manifest_sha256'] = sha(out / 'CANDIDATES_FROZEN.json')
    for phase in ('TRAINING', 'LEARNING', 'EVALUATION'):
        marker = read(out / (phase + '_STARTED.json'))
        require(marker.get('automatic_retry') is False, 'Stage restart/retry contract differs: ' + phase)
    review = read(out / 'CANDIDATE_REVIEW.json')
    require(review.get('approved') is True and review.get('candidate_manifest_sha256') ==
            checks['candidate_manifest_sha256'], 'Review did not approve the exact frozen candidates')

    pins = read(out / 'SOURCE_PINS.json')
    source = member(out.parent, pins['source'])
    for name, field in (('cohort.json', 'cohort_sha256'), ('SNAPSHOTS_FROZEN.json', 'snapshot_manifest_sha256'),
                        ('protocol.json', 'source_protocol_sha256')):
        require(sha(source / name) == pins[field], 'Source metadata hash differs: ' + name)
    for relative, expected in pins['snapshots'].items():
        require(sha(member(source, relative)) == expected, 'Source snapshot bytes differ: ' + relative)
    for name, expected in pins.get('excluded_cohort_hashes', {}).items():
        require(sha(member(out.parent, name) / 'cohort.json') == expected,
                'Prospective exclusion cohort changed: ' + name)
    for name, expected in pins.items():
        if name.endswith('.json'):
            require(sha(source / name) == expected, 'Source audit/exclusion artifact changed: ' + name)
    splits = read(out / 'SPLITS.json')
    require(len(splits['train']) == len(splits['validation']) == 2 and splits['source_denominator'] == 4,
            'Frozen training/validation/source denominators differ')
    require(not ({r['case_id'] for r in splits['train']} & {r['case_id'] for r in splits['validation']}) and
            not ({r['task_id'] for r in splits['train']} & {r['task_id'] for r in splits['validation']}),
            'Training/validation host selectors overlap')
    checks['source_snapshots_hashed_without_decoding'] = len(pins['snapshots'])
    checks['excluded_cohorts_verified'] = len(pins.get('excluded_cohort_hashes', {}))

    snapshot = out / 'code_snapshot'
    current_differences = []
    for relative, expected in protocol['code'].items():
        require(sha(member(snapshot, relative)) == expected, 'Frozen startup code changed: ' + relative)
        live = (HERE.parent / relative).resolve()
        if not live.is_file() or sha(live) != expected:
            current_differences.append(relative)
    runtime = snapshot / 'v28_upgrade'
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(runtime))
    policy_module = importlib.import_module('v28_rsi.strong_ledger_policy')
    agent_module = importlib.import_module('v28_rsi.capability_agent')
    program_module = importlib.import_module('v28_rsi.program_runtime')
    core_module = importlib.import_module('v28_rsi.core')
    utility_module = importlib.import_module('v28_rsi.meta_utility')
    frozen_runner = importlib.import_module('run_strong_accumulation')
    for module in (policy_module, agent_module, program_module, core_module, utility_module, frozen_runner):
        if not Path(module.__file__).resolve().is_relative_to(runtime.resolve()):
            raise ValueError('Run this audit in a fresh process: frozen module was shadowed by ' + module.__name__)
    Policy, Program = policy_module.StrongLedgerPolicy, program_module.ImprovementProgram
    digest, compare, coupled = core_module.digest, agent_module.compare_reports, agent_module.responses_coupled
    goal_deficit = utility_module.goal_deficit
    checks['snapshot_code_files'] = len(protocol['code'])
    checks['snapshot_compiler'] = str(Path(policy_module.__file__).relative_to(out))
    checks['live_code_differences_not_used_for_replay'] = current_differences

    def identity(policy):
        bundle = policy.compile()
        return {role: {name: Program(getattr(bundle, role)).function_hash(name) for name in ('improve', 'revise')}
                for role in ('reader', 'relations', 'judger', 'repairer', 'modifier')}

    def retained(parent, child, label):
        old, new = parent.inner().export(), child.inner().export()
        require(old['base'] == new['base'], 'Immutable base guidance was replaced: ' + label)
        for target in ('reader', 'relations', 'judger', 'repairer', 'updater'):
            for field in ('lessons', 'corrections'):
                previous = old.get(field, {}).get(target, [])
                latest = new.get(field, {}).get(target, [])
                require(latest[:len(previous)] == previous, 'An earlier retained instruction was rewritten: ' + label)
            available = {item['id'] for item in new['lessons'][target]}
            for correction in new.get('corrections', {}).get(target, []):
                require(correction['corrects'] in available and correction['id'] not in available,
                        'Conditional correction has an invalid earlier same-target reference: ' + label)
                available.add(correction['id'])
        require(new['setting_changes'][:len(old['setting_changes'])] == old['setting_changes'],
                'An earlier setting-history receipt was rewritten: ' + label)

    seed = Policy.from_dict(read(out / 'SEED_POLICY.json'))
    require(seed.compile().sources() == read(out / 'SEED_BUNDLE.json'), 'Seed task/compiler identity differs')
    common_object = read(out / 'COMMON_TASK_POLICY.json')
    common = Policy.from_dict(common_object['policy'])
    require(common.policy_hash == common_object['policy_hash'] and common.compile().hash ==
            common_object['compiled_bundle_hash'] and common_object['production_active_policy_hash'] == seed.policy_hash,
            'Shared research parent P_A or production-active P0 differs')
    proposal_names = ('common_A', 'fixed_one', 'fixed_two', 'recursive_meta', 'recursive_child')
    proposals = {name: read(out / 'learning' / name / 'PROPOSAL.json') for name in proposal_names}
    policies = {name: Policy.from_dict(value['policy']) for name, value in proposals.items()}
    require(common_object['common_proposal'] == proposals['common_A'] and
            common.policy_hash == policies['common_A'].policy_hash, 'Common-A declarations disagree')
    parents = {'common_A': seed, 'fixed_one': common, 'fixed_two': policies['fixed_one'],
               'recursive_meta': common, 'recursive_child': policies['recursive_meta']}
    declarations = read(out / 'ARMS.json')
    require(set(declarations) == set(ARMS), 'Frozen arm set differs')
    arms = {name: Policy.from_dict(declarations[name]['policy']) for name in ARMS}
    for name, policy in arms.items():
        require(policy.policy_hash == declarations[name]['policy_hash'] and
                policy.compile().hash == declarations[name]['compiled_bundle_hash'] and
                identity(policy) == declarations[name]['function_identity'], 'Arm/source/function identity differs: ' + name)
    require(arms['seed'].policy_hash == seed.policy_hash and
            arms['fixed_two'].policy_hash == policies['fixed_two'].policy_hash and
            arms['recursive'].policy_hash == policies['recursive_child'].policy_hash,
            'Validation arms are not the frozen learned descendants')
    for name in proposal_names:
        retained(parents[name], policies[name], name)
    retained(common, arms['fixed_two'], 'P_A to fixed_two')
    retained(common, arms['recursive'], 'P_A to recursive')
    resolved = dict(arms, fixed_one_reference=policies['fixed_one'], successor_updater=policies['recursive_meta'])
    task_shape = promptless(Program(seed.compile().repairer).functions['improve'])
    for name, policy in resolved.items():
        value = read(out / 'resolved' / (name + '.json'))
        bundle = policy.compile()
        require(value['policy'] == policy.export() and value['sources'] == bundle.sources(),
                'Resolved policy/task sources differ: ' + name)
        require(promptless(Program(bundle.repairer).functions['improve']) == task_shape,
                'A learned declaration altered the fixed task AST outside prompt slots: ' + name)
    checks['resolved_policies'] = len(resolved)
    checks['common_A_retained_by_both_learning_arms'] = True
    checks['retained_rules_and_corrections'] = {
        name: {'lessons': sum(map(len, policy.inner().export()['lessons'].values())),
               'corrections': sum(map(len, policy.inner().export().get('corrections', {}).values()))}
        for name, policy in resolved.items()}

    ledger, frozen_ledger = read(out / 'CALL_LEDGER.json'), read(out / 'LEARNING_CALL_LEDGER_FROZEN.json')
    frozen_entries = {k: v for k, v in ledger['episodes'].items() if not k.startswith('validation/')}
    require(frozen_entries == frozen_ledger['episodes'] and
            frozen_ledger['total'] == costs(e['cost'] for e in frozen_entries.values()),
            'Whole-run ledger modified or omitted frozen training/learning charges')
    reports, paths, expected_policies = {}, {}, {}
    expected_labels = {'training/train0_seed', 'training/train1_seed', 'training/train1_common_A'} | {
        'learning/' + name for name in proposal_names} | {
        'validation/' + row['case_id'] + '/' + arm for row in splits['validation'] for arm in ARMS}
    require(set(ledger['episodes']) == expected_labels, 'A frozen-denominator episode is missing or charged twice')
    quality_rows, execution_summary = [], {'ordinary_task_invocations': 0, 'checkpoints': 0, 'frontier_events': 0}
    for label, item in ledger['episodes'].items():
        path = member(out, item['report'])
        require(path not in paths.values(), 'One report was charged under multiple labels: ' + label)
        paths[label], report = path, read(path)
        reports[label] = report
        require(item['report_hash'] == digest(report) and item['cost'] == report['cost'],
                'Ledger report/cost hash differs: ' + label)
        if label.startswith('learning/'):
            policy, budget = parents[label.split('/')[1]], protocol['learning_call_budget']
        elif label.startswith('training/'):
            policy = common if label.endswith('train1_common_A') else seed
            budget = protocol['training_budget']
        else:
            policy, budget = arms[label.rsplit('/', 1)[1]], protocol['validation_budget']
        expected_policies[label] = policy
        require(report['limits'] == budget and all(type(report['cost'].get(k)) is int and
                0 <= report['cost'][k] <= budget[k] for k in COST_FIELDS), 'Episode suffix resource limits differ: ' + label)
        if report.get('quality') is None:
            require(report.get('availability') == 'not_measured' and report['records'] == [] and
                    report['cost'] == dict.fromkeys(COST_FIELDS, 0), 'A skipped branch claims observations or cost: ' + label)
            continue
        bundle, records = policy.compile(), report['records']
        require(report.get('policy_hash') == policy.policy_hash and report.get('policy_compiled_bundle_hash') == bundle.hash and
                report['initial_bundle'] == report['executed_bundle'] == bundle.hash, 'Report policy/source identity differs: ' + label)
        require(report['behavior_hash'] == digest(agent_module.behavior(records)), 'Behavior hash differs: ' + label)
        executions = [row for row in records if row.get('stage') == 'capability_execution']
        for row in executions:
            program = Program(getattr(bundle, row['role']))
            require(row['bundle_hash'] == bundle.hash and row['program_hash'] == program.hash and
                    row['function_hash'] == program.function_hash(row['function']), 'Actual executable capability differs: ' + label)
            if not label.startswith('learning/'):
                require(row['role'] == 'repairer' and row['function'] == 'improve' and
                        row.get('executor') == 'strong_ledger_task', 'Task ran the weak or a fictitious role pipeline: ' + label)
                require(0 <= row['cost']['model_calls'] <= 2, 'Strong task round added extra model agents: ' + label)
                execution_summary['ordinary_task_invocations'] += 1
        model_rows = [row for row in records if 'request' in row and not row.get('not_dispatched')]
        require(len(model_rows) == report['cost']['model_calls'], 'Actual model-call delta differs: ' + label)
        require([row['call'] for row in model_rows] == list(range(1, len(model_rows) + 1)),
                'A historical prefix was reset/recharged or a new call was omitted: ' + label)
        require(sum(row['cost']['tokens'] for row in executions) == report['cost']['tokens'],
                'Invocation token deltas do not reproduce the report: ' + label)
        require(sum(row.get('stage') == 'actual_evaluation' for row in records) == report['cost']['replays'],
                'Actual replay receipt count differs: ' + label)
        require(sum(row.get('stage') in {'read_only_tool_observation', 'post_intervention_observation'} for row in records)
                == report['cost']['queries'], 'Actual uncached query count differs: ' + label)
        execution_summary['checkpoints'] += sum(row.get('stage') == 'method_checkpoint' for row in records)
        execution_summary['frontier_events'] += sum(row.get('stage') == 'public_action_frontier' for row in records)
        receipts = [row['receipt'] for row in records if row.get('stage') == 'actual_evaluation' and
                    not row['receipt'].get('error')]
        losses = [goal_deficit(receipt) for receipt in receipts]
        losses = [value for value in losses if value is not None]
        initial = report['initial_quality']
        if initial['loss'] is not None:
            losses.append(initial['loss'])
        quality = {'success': bool(initial['success'] or any(r.get('outcome', {}).get('success') is True for r in receipts)),
                   'loss': min(losses, default=None), 'metric': 'observed_development_goal_deficit'}
        require(report['quality'] == quality and initial['metric'] == quality['metric'],
                'Native-goal quality lacks actual receipts plus the declared initial-quality anchor: ' + label)
        quality_rows.append({'episode': label, 'quality': quality, 'availability': report.get('availability')})
        registered = {Program(value).hash: value for value in bundle.sources().values()}
        for row in model_rows:
            source_text = registered.get(row['program_hash'])
            require(source_text is not None, 'A model request used an unregistered source: ' + label)
            if source_text is None:
                continue
            systems = [node.args[0].value for node in ast.walk(ast.parse(source_text)) if isinstance(node, ast.Call)
                       and isinstance(node.func, ast.Attribute) and node.func.attr == 'ask' and node.args
                       and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)]
            suffix = '\nOUTPUT PROTOCOL: Return exactly one valid JSON object matching the requested schema, without Markdown. Keep all required fields.'
            require(row['request']['messages'][0]['content'] in [system + suffix for system in systems],
                    'Actual system prompt differs from the frozen rendered policy: ' + label)
    actual_report_paths = {path.resolve() for area in ('training', 'learning', 'validation')
                           for path in (out / area).rglob('REPORT.json')}
    require(actual_report_paths == set(paths.values()), 'A paid/observed report is absent from the whole-run ledger')
    logical = costs(report['cost'] for report in reports.values())
    require(logical == ledger['total'] == result['logical_cost'], 'Whole-run logical sums do not reproduce RESULTS')
    for key, field in (('model_calls', 'maximum_new_logical_calls'), ('tokens', 'maximum_new_tokens'),
                       ('replays', 'maximum_new_replays'), ('queries', 'maximum_new_queries')):
        require(logical[key] <= protocol[field], 'Whole-run resource ceiling exceeded: ' + key)
    require(protocol['maximum_new_logical_calls'] == 239 and protocol['maximum_new_tokens'] == 9750000,
            'The declared 239-call/9.75m-token assay ceiling differs')
    checks.update(logical_cost=logical, reports=len(reports), strong_execution=execution_summary)

    references, proposal_rows = 0, []
    feedback = read(out / 'TRAINING_FEEDBACK.json')
    require(len(json.dumps(feedback, ensure_ascii=False).encode('utf-8')) <= 100000,
            'Global training feedback exceeds its declared representation bound')
    for entry in feedback['events']:
        require(digest(entry['observed_event']) == entry['record_hash'], 'Compressed training event hash differs')
        observed = entry['observed_event']
        if observed.get('stage') == 'actual_strong_training_event':
            label = observed.get('training_label')
            require(label in reports and label.startswith('training/'), 'Learning event came from outside actual training reports')
            if label in reports:
                require(observed['training_report_hash'] == digest(reports[label]) and
                        observed['source_record_hash'] in {digest(row) for row in reports[label]['records']},
                        'Learning event has no bound raw training record: ' + label)
    for name in proposal_names:
        saved, report = proposals[name], reports['learning/' + name]
        parent, chosen = parents[name], policies[name]
        require(saved['parent_policy_hash'] == parent.policy_hash and saved['policy_hash'] == chosen.policy_hash and
                saved['compiled_bundle_hash'] == chosen.compile().hash and saved['report_hash'] == digest(report) and
                saved['cost'] == report['cost'], 'Proposal parent/result/report identity differs: ' + name)
        model_rows = [row for row in report['records'] if 'request' in row and not row.get('not_dispatched')]
        if report.get('quality') is None or not model_rows:
            require(not saved['generated'], 'An unexecuted learning branch generated a candidate: ' + name)
            require(chosen.policy_hash == parent.policy_hash, 'An unexecuted learning branch changed policy: ' + name)
            continue
        require(len(model_rows) == 1, 'A bounded learning proposal used multiple samples: ' + name)
        row = model_rows[-1]
        payload, raw = json.loads(row['request']['messages'][1]['content']), row.get('response')
        require(payload['policy'] == parent.export(), 'Updater did not actually receive its inherited P_A/U1: ' + name)
        repair_schema = {key: value for key, value in parent.editable_schema().items()
                         if key in {'reader', 'repairer', 'updater'}}
        require(payload['editable_schema'] == repair_schema, 'Updater received unconsumed editable affordances: ' + name)
        if name in {'fixed_one', 'recursive_meta', 'recursive_child'}:
            require(payload['observed_process'] == feedback, 'Learning chains received different common training evidence: ' + name)
        if name == 'fixed_two':
            expected = frozen_runner.bounded_feedback([*(e['observed_event'] for e in feedback['events']), {
                'stage': 'own_previous_unvalidated_proposal',
                'reply': frozen_runner.public_feedback(proposals['fixed_one']['raw']),
                'scope': 'Actual own proposal; not a measured task effect or supported failure cause.'}])
            require(payload['observed_process'] == expected, 'Fixed-two used unsupported extra evidence or lost its own first proposal')
        supplied = {e['record_hash']: e['observed_event'] for e in payload['observed_process']['events']}
        for ref in (raw or {}).get('evidence_refs', []):
            require(ref in supplied and digest(supplied[ref]) == ref, 'Update references absent actual input feedback: ' + name)
            references += 1
        try:
            candidate = parent.apply(raw, meta=name == 'recursive_meta')
        except (ValueError, TypeError, KeyError, AttributeError):
            candidate = None
            require(not saved['generated'], 'An invalid data/correction output produced an executable candidate: ' + name)
        if saved['generated']:
            require(candidate is not None and candidate.policy_hash == chosen.policy_hash,
                    'Frozen policy is not the actual appended/corrected output: ' + name)
            origin, function = saved['origin'], 'revise' if name == 'recursive_meta' else 'improve'
            method = Program(parent.compile().modifier)
            execution = next(r for r in report['records'] if r.get('stage') == 'capability_execution' and
                             r.get('role') == 'modifier' and r.get('function') == function)
            require(origin['kind'] == 'executed_learning_procedure' and origin['split'] == 'train' and
                    origin['initial_bundle'] == parent.compile().hash and origin['candidate_bundle'] == chosen.compile().hash and
                    origin['candidate_policy'] == chosen.policy_hash and origin['learning_procedure_hash'] == method.hash and
                    origin['execution_record_hash'] == digest(execution) and origin['learning_function'] == function and
                    origin['raw_output_hash'] == digest(raw) and origin['learning_cost'] == execution['cost'] and
                    not execution.get('error'), 'Candidate lacks a genuine paid updater origin: ' + name)
        else:
            require(chosen.policy_hash == parent.policy_hash and saved.get('origin') is None,
                    'A decline/rejection failed to retain its preceding policy: ' + name)
        before, after = identity(parent), identity(chosen)
        if name == 'recursive_meta':
            require(all(before[role] == after[role] for role in before if role != 'modifier'),
                    'Meta update secretly changed initial task methods')
        else:
            require(before['modifier'] == after['modifier'], 'A fixed task update changed the actual updater functions: ' + name)
        proposal_rows.append({'label': name, 'generated': saved['generated'], 'references': len((raw or {}).get('evidence_refs', [])),
                              'policy_hash': chosen.policy_hash})
    checks['actual_proposals'] = proposal_rows
    checks['verified_actual_input_references'] = references
    lineage = read(out / 'RECURSIVE_LINEAGE.json')
    successor = policies['recursive_meta']
    modifier = Program(successor.compile().modifier)
    invoked = any(row.get('stage') == 'capability_execution' and row.get('role') == 'modifier' and
                  row.get('function') == 'improve' and row.get('program_hash') == modifier.hash and
                  row.get('function_hash') == modifier.function_hash('improve') and not row.get('error')
                  for row in reports['learning/recursive_child']['records'])
    function_changed = identity(common)['modifier'] != identity(successor)['modifier']
    genuine_descendant = bool(proposals['recursive_meta']['generated'] and proposals['recursive_child']['generated'] and invoked)
    require(lineage['meta_generated'] == proposals['recursive_meta']['generated'] and
            lineage['updater_function_changed'] == function_changed and
            lineage['actual_successor_modifier_invoked'] == invoked and
            lineage['successor_actually_generated_descendant'] == genuine_descendant and
            lineage['same_initial_task_methods'] == all(identity(common)[role] == identity(successor)[role]
                for role in identity(common) if role != 'modifier') and
            lineage['common_initial_task_policy_hash'] == common.policy_hash and
            lineage['successor_policy_hash'] == successor.policy_hash and
            lineage['successor_modifier_program_hash'] == modifier.hash and
            lineage['successor_modifier_function_hash'] == modifier.function_hash('improve') and
            result['recursive_lineage'] == lineage, 'M0/M1 actual execution/function lineage differs')
    for name in ('fixed_one', 'fixed_two'):
        require(identity(policies[name])['modifier'] == identity(common)['modifier'],
                'Fixed learning chain did not preserve M0 function AST: ' + name)
    checks['actual_M1_invoked'] = invoked
    checks['M1_function_AST_changed_not_just_provenance'] = function_changed

    training = read(out / 'TRAINING_SUMMARY.json')
    task_training = costs(reports[label]['cost'] for label in reports if label.startswith('training/'))
    train_total = costs([task_training, reports['learning/common_A']['cost']])
    require(training['training_tasks'] == 2 and training['denominator'] == 3 and
            training['measured'] == sum(reports[label].get('quality') is not None for label in reports if label.startswith('training/')) and
            training['task_execution_cost'] == task_training and training['common_A_cost'] == reports['learning/common_A']['cost'] and
            training['cost'] == train_total == result['training_cost'], 'Common training/A accounting differs')
    learning = read(out / 'LEARNING_SUMMARY.json')
    for arm, names in (('fixed_two', ('fixed_one', 'fixed_two')), ('recursive', ('recursive_meta', 'recursive_child'))):
        value = costs(reports['learning/' + name]['cost'] for name in names)
        require(learning[arm + '_cost'] == value and all(value[k] <= protocol['learning_arm_budget'][k] for k in COST_FIELDS),
                'Equal two-call learned-arm allowance/accounting differs: ' + arm)
    require(learning['seed_learning_cost'] == dict.fromkeys(COST_FIELDS, 0) and result['learning_cost'] == learning,
            'Seed opportunity-cost or learning summary differs')

    groups = [['training/train1_seed', 'training/train1_common_A'],
              ['learning/' + name for name in ('fixed_one', 'recursive_meta', 'fixed_two', 'recursive_child')]]
    groups += [['validation/' + row['case_id'] + '/' + arm for arm in ARMS] for row in splits['validation']]
    coupling_count = 0
    for group in groups:
        for left, right in itertools.combinations(group, 2):
            require(coupled(reports[left]['records'], reports[right]['records']),
                    'Identical request occurrences received different samples: ' + left + ' vs ' + right)
            coupling_count += 1
    checks['exact_request_coupling_pairs_checked'] = coupling_count
    train_left, train_right = reports['training/train1_seed'], reports['training/train1_common_A']
    if train_left.get('quality') is not None and train_right.get('quality') is not None:
        common_comparison = compare(train_left, train_right, seed.compile(), common.compile())
        require(common_comparison == read(out / 'COMMON_A_TRAIN1_TRIAL.json'), 'Common-A training comparison does not reproduce')
    cases, comparisons = [], []
    for item in splits['validation']:
        case, values = item['case_id'], {}
        for old, new in (('seed', 'fixed_two'), ('seed', 'recursive'), ('fixed_two', 'recursive')):
            left, right = reports['validation/' + case + '/' + old], reports['validation/' + case + '/' + new]
            if left.get('quality') is None or right.get('quality') is None:
                value = {'accepted': False, 'availability': 'not_measured', 'reason': 'Queue stopped; denominator retained'}
            else:
                value = compare(left, right, arms[old].compile(), arms[new].compile())
            require(not value.get('accepted') or value.get('availability') == 'complete',
                    'An UNKNOWN/unmeasured comparison received utility credit')
            values[old + '_vs_' + new] = value
            comparisons.append({'comparison': old + '_vs_' + new, 'accepted': value.get('accepted'),
                                'availability': value.get('availability')})
        expected = {'case_id': case, 'quality': {arm: reports['validation/' + case + '/' + arm].get('quality') for arm in ARMS},
                    'comparisons': values, 'measured_arms': sum(reports['validation/' + case + '/' + arm].get('quality') is not None for arm in ARMS)}
        require(read(out / 'validation' / case / 'COMPARISONS.json') == expected,
                'A validation comparison/summary does not independently reproduce')
        cases.append(expected)
    gains = sum(bool(genuine_descendant and function_changed and case['comparisons']['fixed_two_vs_recursive'].get('accepted'))
                for case in cases)
    require(result['cases'] == cases and result['denominator'] == len(splits['validation']) and
            result['measured_cases'] == sum(c['measured_arms'] == len(ARMS) for c in cases) and
            result['arm_successes'] == {arm: sum(bool((c['quality'][arm] or {}).get('success')) for c in cases) for arm in ARMS} and
            result['conditional_recursive_gain_cases_vs_fixed_two'] == gains,
            'RESULTS denominator, case summaries or utility totals differ')
    require(result['same_total_budget_superiority_vs_zero_learning_seed_established'] is False and
            result['general_recursive_improvement_established'] is False,
            'This conditional assay overclaims total-stream or general RSI benefit')
    checks['recomputed_comparisons'] = comparisons
    checks['conditional_recursive_gain_cases_vs_fixed_two'] = gains

    physical = {'physical_calls': 0, 'known_tokens': 0, 'unknown_reserved_tokens': 0, 'unknown': 0, 'in_flight': 0}
    journals, reduced_receipts = {}, False
    for path in sorted(out.rglob('api.json')):
        if 'code_snapshot' in path.parts:
            continue
        value, receipts = read(path), read(path)['receipts']
        journals[path.resolve()] = value
        require(value['calls'] == len(receipts), 'Physical request/receipt counts differ: ' + str(path.relative_to(out)))
        require(value['used_tokens'] == sum(r.get('usage', {}).get('total_tokens', 0) for r in receipts if r['status'] == 'COMPLETE') and
                value.get('unknown_reserved_tokens', 0) == sum(r['reserved_tokens'] for r in receipts if r['status'] in {'UNKNOWN', 'IN_FLIGHT'}),
                'Physical token/reservation sums differ: ' + str(path.relative_to(out)))
        require(all(r.get('automatic_retry') is False for r in receipts), 'A journal permits automatic network retry')
        # A genuinely dispatched but malformed JSON response legitimately has no
        # parsed_response_hash; the provider model and raw response digest remain.
        reduced_receipts |= any('model' not in r or 'response_sha256' not in r
                                for r in receipts if r['status'] == 'COMPLETE')
        physical['physical_calls'] += value['calls']
        physical['known_tokens'] += value['used_tokens']
        physical['unknown_reserved_tokens'] += value.get('unknown_reserved_tokens', 0)
        physical['unknown'] += sum(r['status'] == 'UNKNOWN' for r in receipts)
        physical['in_flight'] += sum(r['status'] == 'IN_FLIGHT' for r in receipts)
    require(physical == result['physical_accounting'], 'Actual journal sums do not reproduce RESULTS physical accounting')
    require(physical['physical_calls'] <= logical['model_calls'] and physical['known_tokens'] <= logical['tokens'],
            'Physical requests/tokens exceed fully charged logical work')
    origins, reused = {}, []
    for label, report in reports.items():
        journal = (paths[label].parent / 'api.json').resolve()
        receipts = journals.get(journal, {}).get('receipts', [])
        position, dispatched, token_charge = {}, 0, 0
        for row in report['records']:
            if 'request' not in row or row.get('not_dispatched'):
                continue
            key = digest(row['request'])
            occurrence = position.get(key, 0)
            position[key] = occurrence + 1
            reuse = row.get('response_reused_across_arms')
            if reuse:
                require(reuse['occurrence'] == occurrence, 'Cached request occurrence differs: ' + label)
                reused.append((label, row, key, occurrence, reuse))
                token_charge += reuse['logical_token_charge']
                continue
            require(dispatched < len(receipts), 'A noncached dispatched request has no physical receipt: ' + label)
            if dispatched >= len(receipts):
                continue
            receipt = receipts[dispatched]
            dispatched += 1
            token_charge += receipt.get('usage', {}).get('total_tokens', 0)
            if 'parsed_response_hash' in receipt:
                require(receipt['parsed_response_hash'] == digest(row.get('response')), 'HTTP response/model record differs: ' + label)
            if 'model' in receipt:
                body = {'model': receipt['model'], 'messages': row['request']['messages'], 'max_tokens': 6000,
                        'temperature': 0, 'stream': False, 'response_format': {'type': 'json_object'},
                        'thinking': {'type': 'disabled'}}
                require(receipt['request_hash'] == digest(body), 'HTTP body/model request digest differs: ' + label)
            origins[(journal, key, occurrence)] = (receipt, row)
        require(dispatched == len(receipts), 'A paid receipt is absent from its episode: ' + label)
        require(token_charge == report['cost']['tokens'], 'Actual plus reused token charges differ: ' + label)
    for label, row, key, occurrence, reuse in reused:
        origin_path = Path(reuse['origin_journal']).resolve()
        require(origin_path.is_relative_to(out), 'Cached response came from outside this batch: ' + label)
        original = origins.get((origin_path, key, occurrence))
        require(original is not None, 'Cached response lacks an actual source occurrence: ' + label)
        if original is not None:
            receipt, old = original
            require(receipt['status'] == 'COMPLETE' and receipt['request_hash'] == reuse['request_hash'] and
                    receipt.get('usage', {}).get('total_tokens') == reuse['logical_token_charge'] and
                    old.get('response') == row.get('response') and old.get('error_type') == row.get('error_type'),
                    'Cached response/cost is not supported by its exact completed origin: ' + label)
    if physical['unknown'] or physical['in_flight']:
        require(result['queue_state'].get('stop') is True and (out / 'QUEUE_STOPPED.json').is_file(),
                'An unresolved request failed to durably stop the whole queue')
    if reduced_receipts:
        warnings.append('Some completed receipts omit provider model/raw-response digests; '
                        'their stored costs/coupling are checked, but these reduced scripted receipts do not establish real API usage.')
    checks.update(physical_accounting=physical, physical_journals=len(journals), cached_occurrences=len(reused))
    next_round = read(out / 'NEXT_ROUND_DEVELOPMENT_FEEDBACK.json')
    require(next_round['source_prediction_manifest_sha256'] == sha(out / 'PREDICTIONS_FROZEN.json') and
            next_round['consumed_validation_case_ids'] == [r['case_id'] for r in splits['validation']] and
            'NEXT_ROUND_DEVELOPMENT_FEEDBACK.json' not in read(out / 'PREDICTIONS_FROZEN.json'),
            'Postfreeze next-round feedback is not correctly separated/bound')
    return {'integrity_valid': not errors, 'errors': errors, 'warnings': warnings, 'checks': checks,
            'new_api_requests': 0, 'gold_access': False, 'results_sha256': sha(out / 'RESULTS.json'),
            'scope': protocol['scope'], 'limits': 'Verifies frozen execution, retention, public scalar feedback and accounting; '
            'not hidden assertion correctness, semantic truth of a rule/correction, general RSI or total-stream superiority over the zero-learning seed.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    root = (HERE / 'studies').resolve()
    out = (root / args.run).resolve()
    if out.parent != root:
        raise ValueError('Study must be directly inside studies')
    target = out / OUTPUT
    if target.exists():
        raise ValueError('Do not overwrite an independent frozen strong audit')
    if not (out / 'RESULTS.json').is_file():
        print('STRONG_AUDIT_PENDING: RESULTS.json is not available; no audit artifact written')
        return
    value = audit(out)
    with target.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'integrity_valid': value['integrity_valid'], 'errors': value['errors'],
                      'warnings': value['warnings'], 'output': str(target), 'new_api_requests': 0}, ensure_ascii=True))
    if not value['integrity_valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
