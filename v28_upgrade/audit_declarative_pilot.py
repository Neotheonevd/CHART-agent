"""Independent offline audit of a completed, frozen declarative-policy pilot.

Uses the batch's own compiler and comparison code. No provider, task environment,
hidden assertions, or model API is invoked. The audit artifact is written once.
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
COST_FIELDS = ('model_calls', 'tokens', 'replays', 'queries')
OUTPUT = 'POSTFREEZE_DECLARATIVE_AUDIT.json'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inside(root, name):
    target = (root / str(name).replace('\\', '/')).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('Artifact path escapes the study: ' + str(name))
    return target


def total(costs):
    costs = list(costs)
    return {key: sum(row[key] for row in costs) for key in COST_FIELDS}


def audit(out):
    errors, warnings, checks = [], [], {}

    def require(condition, message):
        if not condition:
            errors.append(message)
        return bool(condition)

    protocol, results = read(out / 'protocol.json'), read(out / 'RESULTS.json')
    manifest_counts = {}
    for filename in ('INPUTS_FROZEN.json', 'CANDIDATES_FROZEN.json', 'PREDICTIONS_FROZEN.json'):
        manifest = read(out / filename)
        manifest_counts[filename] = len(manifest)
        for name, expected in manifest.items():
            target = inside(out, name)
            if filename == 'CANDIDATES_FROZEN.json' and name == 'CALL_LEDGER.json':
                # Evaluation deliberately appends validation episodes to this one ledger.
                # Reconstruct its frozen generation version instead of exempting its content.
                training_path = out / 'TRAINING_ACCOUNTING.json'
                training_account = read(training_path)
                original = {'episodes': training_account['episode_reports'], 'total': training_account['cost']}
                raw = json.dumps(original, ensure_ascii=False, indent=2)
                newline = '\r\n' if b'\r\n' in training_path.read_bytes() else '\n'
                original_hash = hashlib.sha256(raw.replace('\n', newline).encode('utf-8')).hexdigest()
                require(original_hash == expected, 'Generation ledger cannot be reconstructed to its frozen hash')
                checks['generation_ledger_frozen_hash_reproduced'] = original_hash == expected
            else:
                require(target.is_file() and sha(target) == expected, filename + ': changed file ' + name)
    snapshot = out / 'code_snapshot'
    current_differences = []
    for name, expected in protocol['code'].items():
        target = inside(snapshot, name)
        require(target.is_file() and sha(target) == expected, 'Frozen startup code differs: ' + name)
        current = (HERE.parent / name).resolve()
        if not current.is_file() or sha(current) != expected:
            current_differences.append(name)
    checks['frozen_manifests'] = manifest_counts
    checks['startup_code_files'] = len(protocol['code'])
    checks['current_code_differences_from_snapshot'] = current_differences

    # Separate CLI invocation guarantees these names have not been imported from current code.
    runtime = snapshot / 'v28_upgrade'
    if not (runtime / 'v28_rsi/declarative_policy.py').is_file():
        raise ValueError('A frozen policy/compiler snapshot is required')
    sys.path.insert(0, str(runtime))
    policy_module = importlib.import_module('v28_rsi.declarative_policy')
    agent_module = importlib.import_module('v28_rsi.capability_agent')
    core_module = importlib.import_module('v28_rsi.core')
    program_module = importlib.import_module('v28_rsi.program_runtime')
    utility_module = importlib.import_module('v28_rsi.meta_utility')
    for module in (policy_module, agent_module, core_module, program_module, utility_module):
        require(Path(module.__file__).resolve().is_relative_to(runtime.resolve()),
                'Audit imported current rather than frozen module: ' + module.__name__)
    Policy, Program = policy_module.DeclarativePolicy, program_module.ImprovementProgram
    digest, compare = core_module.digest, agent_module.compare_reports
    coupled, goal_deficit = agent_module.responses_coupled, utility_module.goal_deficit
    checks['compiler_module'] = str(Path(policy_module.__file__).relative_to(out))

    seed = Policy.from_dict(read(out / 'SEED_POLICY.json'))
    require(seed.compile().sources() == read(out / 'SEED_BUNDLE.json'), 'Seed policy/compiler mismatch')
    arm_objects = read(out / 'ARMS.json')
    require(set(arm_objects) == {'seed', 'fixed_one', 'fixed_two', 'recursive'}, 'Unexpected arm set')
    arms = {name: Policy.from_dict(value['policy']) for name, value in arm_objects.items()}
    for name, policy in arms.items():
        value = arm_objects[name]
        require(policy.policy_hash == value['policy_hash'] and
                policy.compile().hash == value['compiled_bundle_hash'], 'Arm identity mismatch: ' + name)
    require(seed.policy_hash == arms['seed'].policy_hash, 'Inherited seed was silently replaced')
    policy_manifests = 0
    for path in sorted((out / 'memory/policy_objects').glob('*.json')):
        value = read(path)
        policy = Policy.from_dict(value['policy'])
        require(policy.policy_hash == value['policy_hash'] and
                policy.compile().hash == value['compiled_bundle_hash'] == path.stem,
                'Persistent policy/compiler mismatch: ' + path.name)
        policy_manifests += 1
    frozen_memory = read(out / 'MEMORY_FROZEN.json')
    require(frozen_memory['bundle_hash'] == seed.compile().hash, 'Frozen active memory differs from seed')
    checks['persistent_policy_manifests'] = policy_manifests
    review = read(out / 'CANDIDATE_REVIEW.json')
    manifest_hash = sha(out / 'CANDIDATES_FROZEN.json')
    require(review.get('approved') is True and review.get('candidate_manifest_sha256') == manifest_hash,
            'Candidate review is not bound to the frozen manifest')
    require(read(out / 'EVALUATION_STARTED.json')['candidate_manifest_sha256'] == manifest_hash,
            'Evaluation startup did not bind the reviewed candidate manifest')

    proposals = {p.parent.name: read(p) for p in sorted((out / 'generation').glob('*/PROPOSAL.json'))}
    require(set(proposals) == {'common', 'fixed_one', 'fixed_two', 'recursive_meta', 'recursive_child'},
            'Generation proposal set is incomplete')
    policies = {name: Policy.from_dict(value['policy']) for name, value in proposals.items()}
    expected_generation = {'common': seed, 'fixed_one': seed, 'fixed_two': policies['fixed_one'],
                           'recursive_meta': seed, 'recursive_child': policies['recursive_meta']}
    for arm, generated in (('fixed_one', 'fixed_one'), ('fixed_two', 'fixed_two'),
                           ('recursive', 'recursive_child')):
        require(arms[arm].policy_hash == policies[generated].policy_hash, 'Arm/proposal differs: ' + arm)

    ledger = read(out / 'CALL_LEDGER.json')
    reports, report_paths, expectations = {}, {}, {}
    for label, entry in ledger['episodes'].items():
        path = inside(out, entry['report'])
        require(path not in report_paths.values(), 'Report charged twice: ' + entry['report'])
        report_paths[label] = path
        report = read(path)
        reports[label] = report
        require(digest(report) == entry['report_hash'], 'Ledger report hash mismatch: ' + label)
        require(report['cost'] == entry['cost'], 'Ledger/report cost differs: ' + label)
        if label.startswith('generation/'):
            expected = expected_generation[label.split('/')[1]]
            limits = protocol['generation_budget']
        elif label.startswith('local/'):
            expected = seed if label.endswith('/seed') else policies['common']
            limits = protocol['local_budget']
        elif label.startswith('validation/'):
            expected = arms[label.split('/')[-1]]
            limits = protocol['validation_budget']
        else:
            raise ValueError('Unexpected ledger episode: ' + label)
        expectations[label] = expected
        bundle = expected.compile()
        require(report.get('policy_hash') == expected.policy_hash and
                report.get('policy_compiled_bundle_hash') == bundle.hash and
                report['initial_bundle'] == report['executed_bundle'] == bundle.hash,
                'Report policy/compiler identity mismatch: ' + label)
        require(report['limits'] == limits, 'Report uses different resource ceilings: ' + label)
        require(all(type(report['cost'][k]) is int and 0 <= report['cost'][k] <= limits[k]
                    for k in COST_FIELDS), 'Report exceeds its suffix budget: ' + label)
        records = report['records']
        require(report['behavior_hash'] == digest(agent_module.behavior(records)),
                'Behavior hash mismatch: ' + label)
        executions = [r for r in records if r.get('stage') == 'capability_execution']
        for entry in executions:
            program = Program(getattr(bundle, entry['role']))
            require(entry['bundle_hash'] == bundle.hash and entry['program_hash'] == program.hash and
                    entry['function_hash'] == program.function_hash(entry['function']),
                    'Actual role/function does not match compiled policy: ' + label)
        requests = [r for r in records if 'request' in r and not r.get('not_dispatched')]
        require(len(requests) == report['cost']['model_calls'], 'Model-call delta mismatch: ' + label)
        require(sum(e['cost']['tokens'] for e in executions) == report['cost']['tokens'],
                'Invocation-token deltas do not sum to report cost: ' + label)
        require(sum(r.get('stage') == 'actual_evaluation' for r in records) == report['cost']['replays'],
                'Actual replay receipts differ from replay delta: ' + label)
        require(sum(r.get('stage') in {'read_only_tool_observation', 'post_intervention_observation'}
                    for r in records) == report['cost']['queries'], 'Diagnostic delta mismatch: ' + label)
        initial = report['initial_quality']
        receipts = [r['receipt'] for r in records if r.get('stage') == 'actual_evaluation'
                    and not r['receipt'].get('error')]
        losses = [goal_deficit(r) for r in receipts]
        losses = [v for v in losses if v is not None]
        if initial['loss'] is not None:
            losses.append(initial['loss'])
        success = bool(initial['success'] or any(r.get('outcome', {}).get('success') is True for r in receipts))
        quality = {'success': success, 'loss': min(losses, default=None),
                   'metric': 'observed_development_goal_deficit'}
        require(report['quality'] == quality and initial['metric'] == quality['metric'],
                'Native-goal quality is not supported by actual receipts plus initial quality: ' + label)
        programs = {Program(source).hash: source for source in bundle.sources().values()}
        for row in requests:
            source = programs.get(row['program_hash'])
            require(source is not None, 'Model call used an unregistered role source: ' + label)
            if source is None:
                continue
            prompts = [n.args[0].value for n in ast.walk(ast.parse(source))
                       if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                       and n.func.attr == 'ask' and n.args and isinstance(n.args[0], ast.Constant)]
            system = row['request']['messages'][0]['content']
            suffix = '\nOUTPUT PROTOCOL: Return exactly one valid JSON object matching the requested schema, without Markdown. Keep all required fields.'
            require(system in [p + suffix for p in prompts], 'Effective model prompt differs from compiler: ' + label)
    actual_reports = {p.resolve() for area in ('generation', 'local', 'validation')
                      for p in (out / area).rglob('REPORT.json')}
    require(actual_reports == set(report_paths.values()), 'An actual episode report is absent from the cost ledger')
    logical = total(r['cost'] for r in reports.values())
    require(logical == ledger['total'] == results['logical_cost'], 'Logical cost sums do not reproduce RESULTS')
    require(logical['model_calls'] <= protocol['maximum_new_logical_calls'] and
            logical['tokens'] <= protocol['maximum_new_tokens'], 'Whole-batch logical ceiling exceeded')
    training = total(r['cost'] for name, r in reports.items() if not name.startswith('validation/'))
    aggregate = read(out / 'TRAINING_ACCOUNTING.json')
    require(training == aggregate['cost'] == results['training_cost'], 'Training suffix cost sum differs')
    require(aggregate['episode_reports'] == {k: v for k, v in ledger['episodes'].items()
                                            if not k.startswith('validation/')}, 'Training episodes counted twice or omitted')
    prior = read(out / 'PRIOR_REPORT.json')
    common_state = read(out / 'COMMON_RECOVERY_STATE.json')['state']['cost']
    for label, report in reports.items():
        prefix = 0 if label.startswith('validation/') else (
            prior['cost']['model_calls'] if label == 'generation/common' else common_state['model_calls'])
        call_numbers = [r['call'] for r in report['records'] if 'request' in r and not r.get('not_dispatched')]
        require(call_numbers == list(range(prefix + 1, prefix + 1 + len(call_numbers))),
                'Prefix/new-suffix call accounting differs: ' + label)
    checks['logical_cost'] = logical
    checks['training_cost'] = training
    checks['reports'] = len(reports)

    references, origin_rows = 0, []
    for name, proposal in proposals.items():
        report = reports['generation/' + name]
        requests = [r for r in report['records'] if 'request' in r]
        require(len(requests) == 1, 'Generation must make exactly one bounded request: ' + name)
        row = requests[-1]
        raw = proposal['raw']
        model_raw = row.get('response')
        require(raw == model_raw or {k: v for k, v in raw.items() if k != 'rejection'} == model_raw,
                'Saved proposal differs from actual model response: ' + name)
        payload = json.loads(row['request']['messages'][1]['content'])
        parent, chosen = expected_generation[name], policies[name]
        require(payload['policy'] == parent.export(), 'Updater did not actually receive its inherited policy: ' + name)
        events = {e['record_hash']: e for e in payload['observed_process']['events']}
        for ref in raw.get('evidence_refs', []):
            require(ref in events and digest(events[ref]['observed_event']) == ref,
                    'Proposal cites missing or corrupt actual feedback: ' + name)
            references += 1
        try:
            changed = parent.apply(model_raw, meta=name == 'recursive_meta')
        except (ValueError, TypeError, KeyError):
            changed = None
            require(not proposal['generated'] and 'rejection' in raw,
                    'Invalid data-only proposal produced an executable candidate: ' + name)
        require(proposal['generated'] == (changed is not None), 'Generation/no-op flag differs: ' + name)
        require(chosen.policy_hash == (changed or parent).policy_hash, 'Applied policy update differs: ' + name)
        if proposal['generated']:
            origin = proposal['origin']
            function = 'revise' if name == 'recursive_meta' else 'improve'
            method = Program(parent.compile().modifier)
            execution = next(e for e in report['records'] if e.get('stage') == 'capability_execution'
                             and e.get('role') == 'modifier' and e.get('function') == function)
            generated = next(e for e in report['records'] if e.get('stage') == 'capability_candidate_generated')
            require(all(origin.get(k) == v for k, v in generated.items()), 'Origin/generated event differs: ' + name)
            require(origin['kind'] == 'executed_learning_procedure' and origin['split'] == 'train' and
                    origin['initial_bundle'] == parent.compile().hash and
                    origin['candidate_bundle'] == chosen.compile().hash and
                    origin['candidate_policy'] == chosen.policy_hash and
                    origin['learning_procedure_hash'] == method.hash and
                    origin['learning_function'] == function and origin['raw_output_hash'] == digest(raw) and
                    origin['execution_record_hash'] == digest(execution) and
                    origin['learning_cost'] == execution['cost'] and not execution.get('error'),
                    'Generated candidate lacks an actual paid updater origin: ' + name)
        else:
            require(proposal.get('origin') is None, 'Unchanged/declined proposal claims a learning origin: ' + name)
        origin_rows.append({'stage': name, 'generated': proposal['generated'],
                            'policy_hash': chosen.policy_hash, 'evidence_refs': len(raw.get('evidence_refs', []))})
    checks['proposals'] = origin_rows
    checks['verified_evidence_references'] = references
    lineage = read(out / 'RECURSIVE_LINEAGE.json')
    successor = policies['recursive_meta']
    modifier = Program(successor.compile().modifier)
    executed = proposals['recursive_meta']['generated'] and any(
        r.get('stage') == 'capability_execution' and r.get('role') == 'modifier'
        and r.get('function') == 'improve' and r.get('program_hash') == modifier.hash
        and r.get('function_hash') == modifier.function_hash('improve') and not r.get('error')
        for r in reports['generation/recursive_child']['records'])
    require(lineage['successor_generated'] == proposals['recursive_meta']['generated'] and
            lineage['successor_actually_generated_descendant'] == bool(executed) and
            lineage['descendant_generated'] == proposals['recursive_child']['generated'] and
            lineage['successor_policy_hash'] == successor.policy_hash and
            lineage['successor_policy'] == successor.export() and results['recursive_lineage'] == lineage,
            'Actual successor-updater execution lineage differs')
    checks['successor_updater_executed'] = bool(executed)

    groups = [[name for name in reports if name.startswith('local/')],
              ['generation/' + n for n in ('fixed_one', 'fixed_two', 'recursive_meta', 'recursive_child')]]
    splits = read(out / 'SPLITS.json')
    for case in splits['validation']:
        groups.append(['validation/' + case['case_id'] + '/' + arm for arm in arms])
    coupling_pairs = 0
    for group in groups:
        for left, right in itertools.combinations(group, 2):
            require(coupled(reports[left]['records'], reports[right]['records']),
                    'Identical request occurrences received uncoupled samples: ' + left + ' vs ' + right)
            coupling_pairs += 1
    checks['request_coupling_pairs_checked'] = coupling_pairs

    comparisons = []
    if 'local/seed' in reports:
        actual = compare(reports['local/seed'], reports['local/candidate'], seed.compile(), policies['common'].compile())
        require(actual == read(out / 'LOCAL_TRIAL.json'), 'Local comparison does not reproduce')
    recomputed_cases = []
    expected_comparisons = [('seed', 'fixed_one'), ('seed', 'recursive'),
                            ('fixed_one', 'recursive'), ('fixed_two', 'recursive')]
    for item in splits['validation']:
        case = item['case_id']
        saved = read(out / 'validation' / case / 'COMPARISONS.json')
        pairs = {}
        for old, new in expected_comparisons:
            pair = compare(reports['validation/' + case + '/' + old], reports['validation/' + case + '/' + new],
                           arms[old].compile(), arms[new].compile())
            key = old + '_vs_' + new
            pair['comparison'] = key
            require(pair == saved['comparisons'].get(key), 'Validation comparison does not reproduce: ' + case + '/' + key)
            pairs[key] = pair
            if pair['availability'] != 'complete':
                require(not pair['accepted'], 'UNKNOWN branch received utility credit: ' + case + '/' + key)
            comparisons.append({'case_id': case, 'comparison': key, 'accepted': pair['accepted'],
                                'changed_executed_roles': pair['changed_executed_roles'],
                                'old_quality': pair['old_quality'], 'new_quality': pair['new_quality']})
        case_value = {'case_id': case, 'quality': {arm: reports['validation/' + case + '/' + arm]['quality']
                                                  for arm in arms}, 'comparisons': pairs}
        require(case_value == saved, 'Case summary differs from actual reports: ' + case)
        recomputed_cases.append(case_value)
    require(results['cases'] == recomputed_cases and
            results['measured_cases'] == results['denominator'] == len(splits['validation']),
            'RESULTS cases/denominator differ from the frozen cohort')
    successes = {arm: sum(c['quality'][arm]['success'] for c in recomputed_cases) for arm in arms}
    gains = sum(bool(executed and proposals['recursive_child']['generated'] and
                     case['comparisons']['fixed_two_vs_recursive']['accepted']) for case in recomputed_cases)
    require(results['arm_successes'] == successes and
            results['conditional_recursive_gain_cases_vs_fixed_two'] == gains,
            'RESULTS success/conditional-recursive-gain totals differ')
    require(results['promoted'] is False and results['general_rsi_gain_demonstrated'] is False,
            'This conditional development batch improperly claims promotion or general RSI gain')
    checks['comparisons'] = comparisons

    # HTTP journals are evidence of physical costs; reports also debit every cached response logically.
    physical = {'physical_calls': 0, 'known_tokens': 0, 'unknown_reserved_tokens': 0, 'unknown': 0, 'in_flight': 0}
    journals = {}
    for path in sorted(out.rglob('api.json')):
        if 'code_snapshot' in path.parts:
            continue
        value = read(path)
        journals[path.resolve()] = value
        receipts = value['receipts']
        require(value['calls'] == len(receipts), 'Physical call/receipt count differs: ' + str(path.relative_to(out)))
        used = sum(r.get('usage', {}).get('total_tokens', 0) for r in receipts if r['status'] == 'COMPLETE')
        reserved = sum(r['reserved_tokens'] for r in receipts if r['status'] in {'UNKNOWN', 'IN_FLIGHT'})
        require(value['used_tokens'] == used and value.get('unknown_reserved_tokens', 0) == reserved,
                'Physical token/reservation ledger differs: ' + str(path.relative_to(out)))
        require(all(r.get('automatic_retry') is False for r in receipts), 'A request allowed automatic retry')
        physical['physical_calls'] += value['calls']
        physical['known_tokens'] += value['used_tokens']
        physical['unknown_reserved_tokens'] += value.get('unknown_reserved_tokens', 0)
        physical['unknown'] += sum(r['status'] == 'UNKNOWN' for r in receipts)
        physical['in_flight'] += sum(r['status'] == 'IN_FLIGHT' for r in receipts)
    require(physical == results['accounting'], 'Actual HTTP ledger does not reproduce RESULTS accounting')
    require(not (physical['unknown'] or physical['in_flight']) or gains == 0,
            'An unresolved physical request received recursive gain credit')
    journal_mode = bool(journals)
    physical_origins, reused_rows = {}, []
    for label, report in reports.items():
        journal = (report_paths[label].parent / 'api.json').resolve()
        receipts = journals.get(journal, {}).get('receipts', [])
        dispatched, positions, logical_tokens = 0, {}, 0
        for row in report['records']:
            if 'request' not in row or row.get('not_dispatched'):
                continue
            request_key = digest(row['request'])
            occurrence = positions.get(request_key, 0)
            positions[request_key] = occurrence + 1
            reuse = row.get('response_reused_across_arms')
            if reuse:
                logical_tokens += reuse['logical_token_charge']
                require(reuse['occurrence'] == occurrence, 'Cached request occurrence differs: ' + label)
                reused_rows.append((label, row, request_key, occurrence, reuse))
                continue
            if not journal_mode:
                # A scripted provider can exercise ResponseBank without dispatching HTTP.
                physical_origins[(journal.parent, request_key, occurrence)] = (None, row)
                continue
            require(dispatched < len(receipts), 'A non-cached model call lacks a physical receipt: ' + label)
            if dispatched >= len(receipts):
                continue
            receipt = receipts[dispatched]
            dispatched += 1
            tokens = receipt.get('usage', {}).get('total_tokens', 0)
            logical_tokens += tokens
            if receipt.get('parsed_response_hash') is not None:
                require(receipt['parsed_response_hash'] == digest(row.get('response')),
                        'Actual HTTP response differs from model record: ' + label)
            physical_origins[(journal, request_key, occurrence)] = (receipt, row)
        if journal_mode:
            require(dispatched == len(receipts), 'A paid physical receipt is absent from the report: ' + label)
            require(logical_tokens == report['cost']['tokens'], 'Physical plus cached token deltas differ: ' + label)
    for label, row, request_key, occurrence, reuse in reused_rows:
        origin = Path(reuse['origin_journal']).resolve()
        require(origin.is_relative_to(out.resolve()), 'Cached response originated outside this frozen batch: ' + label)
        value = physical_origins.get((origin if journal_mode else origin.parent, request_key, occurrence))
        require(value is not None, 'Cached response has no actual completed origin receipt: ' + label)
        if value is not None:
            receipt, original = value
            require(original.get('response') == row.get('response') and
                    original.get('error_type') == row.get('error_type'),
                    'Cached response/cost is not supported by its completed origin: ' + label)
            if receipt is not None:
                require(receipt['status'] == 'COMPLETE' and receipt['request_hash'] == reuse['request_hash'] and
                        receipt.get('usage', {}).get('total_tokens') == reuse['logical_token_charge'],
                        'Cached logical token charge lacks its completed HTTP receipt: ' + label)
    if not journal_mode:
        warnings.append('No HTTP journals exist: scripted mechanics only; physical accounting is zero and '
                        'logical tokens are checked against execution deltas, not a real provider receipt.')
    checks['physical_accounting'] = physical
    checks['physical_journals'] = len(journals)
    checks['cached_request_occurrences'] = len(reused_rows)
    return {'integrity_valid': not errors, 'errors': errors, 'warnings': warnings, 'checks': checks,
            'candidate_manifest_sha256': manifest_hash, 'results_sha256': sha(out / 'RESULTS.json'),
            'new_api_requests': 0, 'gold_access': False,
            'scope': protocol['scope'],
            'interpretation': 'Frozen execution/accounting audit. A generated updater and changed behavior '
                              'do not establish task utility; only reproduced matched comparisons support it.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    args = parser.parse_args()
    root = (HERE / 'studies').resolve()
    out = (root / args.run).resolve()
    if out.parent != root:
        raise ValueError('Study must be a direct child of studies')
    target = out / OUTPUT
    if target.exists():
        raise ValueError('Do not overwrite an independent frozen audit')
    if not (out / 'RESULTS.json').is_file():
        print('DECLARATIVE_AUDIT_PENDING: RESULTS.json is not yet available; no artifact written')
        return
    result = audit(out)
    with target.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'integrity_valid': result['integrity_valid'], 'errors': result['errors'],
                      'warnings': result['warnings'], 'output': str(target), 'new_api_requests': 0},
                     ensure_ascii=True))
    if not result['integrity_valid']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
