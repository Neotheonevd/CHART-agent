"""Staged strong-ledger accumulation development assay.

Only the fixed ledger's prompt lessons/corrections and its declarative updater
can evolve. The protected task loop, tools, evaluator and budgets remain fixed.
Preparation reads metadata and hashes only; validation bodies are first decoded
after all candidate declarations are frozen and their exact manifest reviewed.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
NAMESPACE = 'strong_accumulation_development'
ARMS = ('seed', 'fixed_two', 'recursive')
COST_FIELDS = ('model_calls', 'tokens', 'replays', 'queries')
TASK_BUDGET = {'model_calls': 26, 'tokens': 1000000, 'replays': 48, 'queries': 48}
LEARNING_BUDGET = {'model_calls': 1, 'tokens': 150000, 'replays': 0, 'queries': 0}
HOST_FIELDS = {'task_id', 'case_id', 'task_key', 'namespace', 'source_row'}
SCOPE = ('Small conditional development assay on fresh declared repair snapshots; '
         'not an official benchmark score, SOTA, general RSI, or proof of end-to-end advantage. '
         'The primary comparison is a fixed versus genuinely inherited updater with two learning calls each. '
         'Seed has zero learning overhead and is an opportunity-cost reference.')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(raw.encode('utf-8')).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def study(name):
    root = (HERE / 'studies').resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise ValueError('Study names must stay directly inside this project studies directory')
    return path


def member(root, relative):
    if not isinstance(relative, str) or PureWindowsPath(relative).is_absolute():
        raise ValueError('Frozen member must be a relative path')
    path = (root / relative.replace('\\', '/')).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Frozen member escapes its study')
    return path


def verify_file(path, expected):
    if not Path(path).is_file() or sha(path) != expected:
        raise ValueError('Frozen file changed: ' + str(path))


def public_feedback(value, identities=()):
    """Remove host selectors from feedback, without supplying a failure cause."""
    if isinstance(value, dict):
        return {key: public_feedback(child, identities) for key, child in value.items() if key not in HOST_FIELDS}
    if isinstance(value, list):
        return [public_feedback(child, identities) for child in value]
    if isinstance(value, str):
        for identity in identities:
            if identity:
                value = value.replace(identity, '[host identity omitted]')
    return copy.deepcopy(value)


def event_packet(events):
    return {'events': [{'record_hash': digest(item), 'observed_event': copy.deepcopy(item)} for item in events],
        'observed_quality': None,
        'scope': 'Real training evidence only. Failure, legal decline and a successful whole plan alone do not prove a procedure defect. '
                 'A lesson or correction must cite the supplied event hash, state its scope and limits, and predict a falsifiable method effect.'}


def bounded_feedback(events, maximum_bytes=100000):
    """Bound evidence globally; retained policy rules are never passed here."""
    def compact(value, width, depth=0):
        if depth > 10:
            return {'truncated_value_hash': digest(value)}
        if isinstance(value, str):
            return value if len(value) <= width else value[:width] + ' [feedback text truncated]'
        if isinstance(value, list):
            return [compact(item, width, depth + 1) for item in value[:8]]
        if isinstance(value, dict):
            return {key: compact(item, width, depth + 1) for key, item in list(value.items())[:20]}
        return copy.deepcopy(value)

    def priority(item):
        observed = item.get('observed_event', item)
        kind = observed.get('stage', '') if isinstance(observed, dict) else ''
        if kind in {'actual_model_proposal', 'real_common_A_proposal', 'actual_common_A_train1_trial'}:
            return 0
        if kind in {'method_checkpoint', 'actual_evaluation'}:
            return 1
        return 2

    groups = {}
    for index, item in enumerate(events):
        groups.setdefault(item.get('training_label', 'shared'), []).append((index, item))
    for values in groups.values():
        values.sort(key=lambda pair: (priority(pair[1]), -pair[0]))
    ordered = []
    while any(groups.values()):
        for label in groups:
            if groups[label]:
                ordered.append(groups[label].pop(0))
    selected, omitted, remaining = [], [], max(0, maximum_bytes - 16000)
    for _, item in ordered:
        original_hash = digest(item)
        chosen = None
        for width in (1800, 900, 400, 160):
            value = compact(item, width)
            changed = value != item
            if changed:
                value = dict(value, feedback_truncated=True, full_event_hash=original_hash)
            size = len(json.dumps(value, ensure_ascii=False).encode('utf-8')) + 180
            if size <= remaining:
                chosen, remaining = value, remaining - size
                break
        if chosen is None:
            omitted.append(original_hash)
        else:
            selected.append(chosen)
    packet = event_packet(selected)
    packet['feedback_bound'] = {'maximum_bytes': maximum_bytes,
        'source_events': len(events), 'visible_events': len(selected), 'omitted_event_hashes': omitted,
        'truncated': bool(omitted or any(event.get('feedback_truncated') for event in selected)),
        'selection': 'Deterministic round-robin across training reports; actual model responses first, then newest checkpoints/evaluations, then observations. Full raw reports remain frozen on disk. Only evidence is compressed; policy history is intact.'}
    while len(json.dumps(packet, ensure_ascii=False).encode('utf-8')) > maximum_bytes and packet['events']:
        removed = packet['events'].pop()
        packet['feedback_bound']['omitted_event_hashes'].append(removed['record_hash'])
        packet['feedback_bound']['truncated'] = True
    packet['feedback_bound']['visible_events'] = len(packet['events'])
    return packet


def sum_costs(values):
    values = list(values)
    return {key: sum(value.get(key, 0) for value in values) for key in COST_FIELDS}


def check_cost(cost, limits):
    if any(type(cost.get(key)) is not int or cost[key] < 0 or cost[key] > limits[key] for key in COST_FIELDS):
        raise ValueError('Episode exceeded its declared finite logical allowance')


def runtime():
    from run_attribution import provider, load_config
    from run_repair import environment
    from v28_rsi.program_agent import ProgramAgent
    from v28_rsi.program_runtime import ImprovementProgram
    from v28_rsi.strong_ledger_policy import StrongLedgerPolicy
    from v28_rsi.strong_ledger_agent import StrongLedgerEpisode
    from v28_rsi.paired_oracle import ResponseBank, BankProvider
    from v28_rsi.capability_agent import compare_reports
    return SimpleNamespace(Policy=StrongLedgerPolicy, Episode=StrongLedgerEpisode, Agent=ProgramAgent,
        Program=ImprovementProgram, Bank=ResponseBank, BankProvider=BankProvider,
        environment=environment, provider=provider, load_config=load_config, compare=compare_reports)


def policy_type():
    # CPU-only preparation does not import provider/configuration modules.
    from v28_rsi.strong_ledger_policy import StrongLedgerPolicy
    return StrongLedgerPolicy


def historical_unknowns():
    return {row['request_hash'] for path in (HERE / 'studies').rglob('api.json')
            for row in read(path).get('receipts', []) if row.get('status') in {'UNKNOWN', 'IN_FLIGHT'}}


class QueueStopped(RuntimeError):
    pass


def stop_queue(state, reason):
    state.update(stop=True, reason=reason)
    if state.get('stop_journal'):
        save(Path(state['stop_journal']), {'stop': True, 'reason': reason, 'automatic_retry': False})


class QueueProvider:
    """The stop gate wraps the bank too, so cached responses cannot bypass it."""
    def __init__(self, inner, actual, state, unknown, deadline):
        self.inner, self.actual, self.state, self.unknown, self.deadline = inner, actual, state, unknown, deadline

    def __getattr__(self, name):
        return getattr(self.inner, name)

    @property
    def blocked_unknown(self):
        return self.state.get('stop', False)

    def generate(self, request):
        if self.state.get('stop'):
            raise QueueStopped('Whole queue stopped; no retry or cached continuation')
        if datetime.now(self.deadline.tzinfo) >= self.deadline:
            raise QueueStopped('Frozen batch deadline reached before dispatch')
        body, _ = self.actual.prepare(request)
        if digest(body) in self.unknown:
            stop_queue(self.state, 'historical_unknown_body_blocked')
            raise QueueStopped('Historical UNKNOWN request body is not resent')
        try:
            return self.inner.generate(request)
        finally:
            for receipt in getattr(self.actual, 'receipts', []):
                if receipt.get('status') in {'UNKNOWN', 'IN_FLIGHT'}:
                    self.unknown.add(receipt['request_hash'])
                    stop_queue(self.state, 'unknown_or_in_flight_request')


class Factory:
    def __init__(self, out, args, rt):
        self.out, self.args, self.rt = out, args, rt
        self.unknown = historical_unknowns()
        self.state = {'stop': False, 'stop_journal': str(out / 'QUEUE_STOPPED.json')}
        if (out / 'QUEUE_STOPPED.json').is_file():
            self.state.update(read(out / 'QUEUE_STOPPED.json'))
        prior = accounting(out)
        if prior['unknown'] or prior['in_flight']:
            stop_queue(self.state, 'this_batch_has_unresolved_request')

    def model(self, folder, limits, *, bank=None, label=None):
        if self.state['stop']:
            raise QueueStopped('Whole queue stopped before provider creation')
        actual = self.rt.provider(folder, limits['model_calls'], limits['tokens'],
                                  timeout_seconds=120, max_output_tokens=6000)
        inner = self.rt.BankProvider(actual, bank, label) if bank is not None else actual
        return QueueProvider(inner, actual, self.state, self.unknown, self.args.deadline)


def source_metadata(source):
    cohort, protocol = read(source / 'cohort.json'), read(source / 'protocol.json')
    rows = cohort['rows']
    if len(rows) != 4 or any(row.get('dataset') != 'repair' for row in rows):
        raise ValueError('This small assay requires exactly four preselected repair cases')
    if len({row['case_id'] for row in rows}) != 4 or len({row['task_id'] for row in rows}) != 4:
        raise ValueError('Source task and case identities must be distinct')
    manifest = {name.replace('\\', '/'): expected for name, expected in read(source / 'SNAPSHOTS_FROZEN.json').items()}
    for relative, expected in manifest.items():
        # Hash bytes only; never decode a validation INITIAL_CONTEXT here.
        verify_file(member(source, relative), expected)
    for row in rows:
        if 'repair/' + row['case_id'] + '/INITIAL_CONTEXT.json' not in manifest:
            raise ValueError('Source lacks a pinned native initial snapshot')
    exclusions = {}
    for name in protocol.get('args', {}).get('exclude_cohort', []):
        path = study(name) / 'cohort.json'
        old = read(path)['rows']
        if ({row['case_id'] for row in old} & {row['case_id'] for row in rows}
                or {row.get('task_id') for row in old} & {row['task_id'] for row in rows}):
            raise ValueError('Fresh source overlaps a prospectively excluded cohort')
        exclusions[name] = sha(path)
    if not exclusions:
        raise ValueError('Source must declare its old-cohort exclusions before inference')
    protocol = dict(protocol, runner_verified_excluded_cohort_hashes=exclusions)
    return rows, manifest, protocol


def freeze_files(out, destination, files):
    save(out / destination, {path.relative_to(out).as_posix(): sha(path) for path in files})


def prepare(args):
    source, out = study(args.source), study(args.run)
    rows, snapshots, source_protocol = source_metadata(source)
    if args.train_count != 2:
        raise ValueError('The frozen accumulation/correction protocol uses two ordered training tasks')
    selected_train = rows[:2]
    validation = rows[2:4]
    unused = rows[args.train_count:2]
    if {row['task_id'] for row in selected_train} & {row['task_id'] for row in validation}:
        raise ValueError('Training and validation task identities overlap')
    out.mkdir(exist_ok=False)
    seed = policy_type().seed()
    save(out / 'SPLITS.json', {'train': selected_train, 'validation': validation,
                              'unused_development': unused, 'source_denominator': len(rows)})
    save(out / 'SEED_POLICY.json', seed.export())
    save(out / 'SEED_BUNDLE.json', seed.compile().sources())
    source_pins = {'source': source.name, 'cohort_sha256': sha(source / 'cohort.json'),
        'snapshot_manifest_sha256': sha(source / 'SNAPSHOTS_FROZEN.json'),
        'source_protocol_sha256': sha(source / 'protocol.json'), 'snapshots': snapshots,
        'excluded_cohort_hashes': source_protocol['runner_verified_excluded_cohort_hashes'],
        'source_freshness_contract': source_protocol.get('selection', source_protocol.get('scope'))}
    for path in source.glob('*.json'):
        if 'AUDIT' in path.name.upper() or 'EXCLUSION' in path.name.upper():
            source_pins[path.name] = sha(path)
    save(out / 'SOURCE_PINS.json', source_pins)
    code_paths = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__).resolve(),
        HERE / 'run_attribution.py', HERE / 'run_repair.py',
        HERE.parent / 'implementation/corex_rsi/tau2_adapter.py',
        HERE.parent / 'upgrade_v2/runtime/http_provider.py', HERE.parent / 'upgrade_v2/runtime/corex_runtime.py']
    code = {}
    for path in code_paths:
        relative = path.relative_to(HERE.parent).as_posix()
        target = out / 'code_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        code[relative] = sha(path)
    train_episodes, val_n = 3, len(validation)
    protocol = {'args': dict(vars(args), deadline=args.deadline.isoformat()), 'code': code,
        'training_budget': TASK_BUDGET, 'validation_budget': TASK_BUDGET,
        'learning_call_budget': LEARNING_BUDGET,
        'learning_arm_budget': {'model_calls': 2, 'tokens': 300000, 'replays': 0, 'queries': 0},
        'maximum_new_logical_calls': train_episodes * 26 + 5 + len(ARMS) * val_n * 26,
        'maximum_new_tokens': train_episodes * 1000000 + 750000 + len(ARMS) * val_n * 1000000,
        'maximum_new_replays': (train_episodes + len(ARMS) * val_n) * 48,
        'maximum_new_queries': (train_episodes + len(ARMS) * val_n) * 48,
        'arms': {'seed': 'Unchanged strong policy; zero learning calls',
            'fixed_two': 'U0 task update, then the same U0 task update on the retained first candidate',
            'recursive': 'U0 updates the common P_A updater, then the actual U1 updates the same common P_A task policy'},
        'executor': 'StrongLedgerEpisode.run(maximum=20), original two-call ledger round, checkpoints and action frontier. Never the weak four-role run_round loop.',
        'training_contract': 'Run train0 P0 once; U0 proposes common lesson A with one150k learning call and no modifier tools. Run train1 P0 and P_A under equal strong budgets and exact-body response coupling. P_A is the common research parent whether useful or not; production active remains P0. An illegal/null A retains P0 without retry. All three actual training reports, genuine model decisions and common-A proposal provenance are shared feedback.',
        'learning_contract': 'Both learning chains start at the same research P_A and actual common training feedback. Fixed second call retains fixed_one task lessons while its two updater function hashes remain U0. Recursive meta changes only P_A updater; actual inherited U1 generates a task descendant from P_A. Legal decline/rejection retains the previous policy, with no forced retry. Training success is still real process experience, not automatically an updater defect.',
        'validation_isolation': 'Preparation reads cohort metadata and hashes snapshot bytes only. Train/learn may decode training INITIAL_CONTEXT snapshots only. The native adapter may parse its full task registry for host-side selection; no validation registry entries, encoded host task_id or validation INITIAL_CONTEXT enter updater inputs. All candidate policies, resolved source and lineage are frozen before a hash-bound review; only then may validation INITIAL_CONTEXT be decoded for evaluation.',
        'cost_contract': 'Each learned arm has two learning calls/300k ceiling. Three common strong training executions plus one common-A150k call are counted once and referenced identically by all arms. Full assay ceiling:239logical calls and9.75million tokens. Every validation arm pays26logical calls/1m tokens/48replays/48queries ceiling; exact-body occurrence response reuse is variance control, not algorithmic efficiency. Seed has zero learning overhead; task-budget matching alone is not total-stream budget matching against seed.',
        'unknown_contract': 'One shared queue stop wraps ResponseBank. UNKNOWN/IN_FLIGHT or a historically unresolved identical body stops all remaining dispatches, including cached continuations. No HTTP retry, restarted phase, or silent replacement sample.',
        'feedback_contract': 'Validation outcomes are frozen before a separate next-round development feedback artifact. They are never consumed by learning in this batch. Reusing them requires declaring them training/development in the next round and prospectively selecting fresh validation.',
        'learning_feedback_bound': 'At most100k UTF-8 JSON bytes of deterministically compressed actual feedback across all training reports. Prioritize actual Reader/Repairer responses, then latest checkpoints/evaluations and observations. Preserve event hashes and explicit truncation. Full reports and raw model outputs remain on disk; existing policy rules are never trimmed. The conservative provider reservation still enforces each150k input+output allowance; overlimit is an explicit un-dispatched failure, never a retry.',
        'review_contract': 'Before evaluate, CANDIDATE_REVIEW.json must approve the exact CANDIDATES_FROZEN.json SHA256. Inspect every retained lesson/correction, resolved strong task prompt and updater to exclude case-specific answers or IDs; syntactic validation alone is not that proof.',
        'scope': SCOPE, 'inference_gold_access': False, 'automatic_network_retry': False}
    save(out / 'protocol.json', protocol)
    freeze_files(out, 'INPUTS_FROZEN.json', sorted(out.glob('*.json')))
    return out


def verify(out, args):
    protocol = read(out / 'protocol.json')
    if args.deadline.isoformat() != protocol['args']['deadline']:
        raise ValueError('Keep the frozen batch deadline')
    if args.source is not None and args.source != protocol['args']['source']:
        raise ValueError('Source differs from the frozen batch')
    for relative, expected in read(out / 'INPUTS_FROZEN.json').items():
        verify_file(member(out, relative), expected)
    for relative, expected in protocol['code'].items():
        verify_file(HERE.parent / relative, expected)
    source = study(protocol['args']['source'])
    pins = read(out / 'SOURCE_PINS.json')
    for name, key in (('cohort.json', 'cohort_sha256'), ('SNAPSHOTS_FROZEN.json', 'snapshot_manifest_sha256'), ('protocol.json', 'source_protocol_sha256')):
        verify_file(source / name, pins[key])
    for relative, expected in pins['snapshots'].items():
        verify_file(member(source, relative), expected)
    for name, expected in pins.get('excluded_cohort_hashes', {}).items():
        verify_file(study(name) / 'cohort.json', expected)
    for name, expected in pins.items():
        if name.endswith('.json'):
            verify_file(source / name, expected)
    return source, protocol


def begin(out, stage, args):
    path = out / (stage.upper() + '_STARTED.json')
    if path.exists():
        raise ValueError('A started stage is never automatically repeated: ' + stage)
    if datetime.now(args.deadline.tzinfo) >= args.deadline:
        raise ValueError('Frozen deadline passed before configuration loading')
    save(path, {'started': datetime.now().astimezone().isoformat(), 'automatic_retry': False})


def load_context(source, row):
    return read(source / 'repair' / row['case_id'] / 'INITIAL_CONTEXT.json')


def episode(source, row, policy, folder, limits, factory, rt, *, split, bank=None, label=None, learning=False):
    context = load_context(source, row)
    model = factory.model(folder, limits, bank=bank, label=label)
    engine = rt.Agent(model, phase='repair', arm='fixed_u', env=rt.environment(row['task_id']),
        initial={'changes': context['incumbent']['proposal']['changes'], 'outcome': context['incumbent']['outcome']},
        diagnosis=context['task_input'].get('v28_diagnosis'), max_calls=limits['model_calls'],
        max_replays=limits['replays'], max_queries=limits['queries'], max_rounds=20,
        frontier_repair=True, host_paired_revisions=True, contrastive_repair=False, assay_after_success=False)
    if engine.initial_public_diagnostics != context['task_input']['initial_diagnostics']:
        raise ValueError('Actual public initial state differs from its frozen snapshot')
    engine.incumbent = copy.deepcopy(context['incumbent'])
    engine.trials = copy.deepcopy(context.get('trials', []))
    engine.records = copy.deepcopy(context.get('observations', []))
    result = rt.Episode(engine, policy, task_key=row['case_id'], split=split,
                        namespace=NAMESPACE, within=learning, recursive=learning)
    engine.checkpoint_callback = lambda *_: save(folder / 'progress.json', result.report())
    return result


def skipped(label, limits, reason):
    return {'label': label, 'status': 'not_measured', 'reason': reason,
            'cost': dict.fromkeys(COST_FIELDS, 0), 'limits': copy.deepcopy(limits),
            'quality': None, 'records': [], 'availability': 'not_measured'}


def record_report(out, label, folder, report):
    check_cost(report['cost'], report['limits'])
    path = out / 'CALL_LEDGER.json'
    ledger = read(path) if path.is_file() else {'episodes': {}}
    if label in ledger['episodes']:
        raise ValueError('Logical work cannot be executed/charged twice: ' + label)
    save(folder / 'REPORT.json', report)
    ledger['episodes'][label] = {'report': (folder / 'REPORT.json').relative_to(out).as_posix(),
        'report_hash': digest(report), 'cost': report['cost']}
    ledger['total'] = sum_costs(item['cost'] for item in ledger['episodes'].values())
    save(path, ledger)


def safe_run(session):
    try:
        return session.run(maximum=20)
    except Exception as exc:
        report = session.report()
        report['execution_error'] = {'type': type(exc).__name__, 'message': str(exc)[:800]}
        return report


def train(args):
    out = study(args.run)
    source, protocol = verify(out, args)
    begin(out, 'training', args)
    rt = runtime()
    rt.load_config()
    factory, events, reports = Factory(out, args, rt), [], []
    seed = rt.Policy.from_dict(read(out / 'SEED_POLICY.json'))
    rows = read(out / 'SPLITS.json')['train']
    identities = [row[key] for row in rows for key in ('case_id', 'task_id')]
    def run_training(row, policy, label, bank=None):
        folder = out / label
        if factory.state['stop']:
            report = skipped(label, protocol['training_budget'], factory.state['reason'])
        else:
            session = episode(source, row, policy, folder, protocol['training_budget'], factory, rt,
                              split='train', bank=bank, label=label)
            report = safe_run(session)
            observed = public_feedback(session.process_feedback(maximum=18), identities)
            events.extend({'stage': 'actual_strong_training_event', 'training_label': label,
                'source_record_hash': item['record_hash'], 'source_record_index': item.get('record_index'),
                'source_truncated': item.get('truncated', False), 'observed_event': item['observed_event'],
                'training_report_hash': digest(report)} for item in observed['events'])
        record_report(out, label, folder, report)
        reports.append(report)
        print('STRONG_TRAIN', row['case_id'], report.get('availability'), flush=True)
        return report
    run_training(rows[0], seed, 'training/train0_seed')
    common, common_result, common_report = proposal(out, source, rows[0], seed, 'common_A',
        bounded_feedback(events), protocol, factory, rt)
    save(out / 'COMMON_TASK_POLICY.json', {'policy': common.export(), 'policy_hash': common.policy_hash,
        'compiled_bundle_hash': common.compile().hash, 'production_active_policy_hash': seed.policy_hash,
        'common_proposal': common_result, 'scope': 'Shared research branch P_A; not a utility promotion'})
    events.append({'stage': 'real_common_A_proposal', 'proposal': public_feedback(common_result['raw'], identities),
                   'common_policy_hash': common.policy_hash,
                   'scope': 'Actual unpromoted procedural proposal; not new task evidence or a proved defect'})
    bank = rt.Bank()
    old = run_training(rows[1], seed, 'training/train1_seed', bank)
    new = run_training(rows[1], common, 'training/train1_common_A', bank)
    comparison = ({'accepted': False, 'availability': 'not_measured'}
                  if old.get('quality') is None or new.get('quality') is None else
                  rt.compare(old, new, seed.compile(), common.compile()))
    save(out / 'COMMON_A_TRAIN1_TRIAL.json', comparison)
    events.append({'stage': 'actual_common_A_train1_trial', 'trial': public_feedback(comparison, identities),
                   'scope': 'Measured local use of A; neither task failure nor non-promotion alone is an updater defect'})
    save(out / 'TRAINING_FEEDBACK.json', bounded_feedback(events))
    save(out / 'TRAINING_SUMMARY.json', {'training_tasks': len(rows), 'denominator': 3,
        'measured': sum(r.get('quality') is not None for r in reports),
        'task_execution_cost': sum_costs(r['cost'] for r in reports), 'common_A_cost': common_report['cost'],
        'cost': sum_costs([*(r['cost'] for r in reports), common_report['cost']]),
        'queue_state': factory.state, 'scope': SCOPE})
    freeze_files(out, 'TRAINING_FROZEN.json', [*sorted((out / 'training').rglob('REPORT.json')),
        out / 'TRAINING_FEEDBACK.json', out / 'TRAINING_SUMMARY.json', out / 'COMMON_TASK_POLICY.json',
        out / 'COMMON_A_TRAIN1_TRIAL.json', out / 'learning/common_A/REPORT.json', out / 'learning/common_A/PROPOSAL.json'])


def function_identity(policy, rt):
    bundle = policy.compile()
    return {role: {function: rt.Program(getattr(bundle, role)).function_hash(function)
                   for function in ('improve', 'revise')}
            for role in ('reader', 'relations', 'judger', 'repairer', 'modifier')}


def proposal(out, source, row, policy, label, feedback, protocol, factory, rt, *, meta=False, bank=None):
    folder = out / 'learning' / label
    if factory.state['stop']:
        report = skipped(label, protocol['learning_call_budget'], factory.state['reason'])
        raw, candidate, origin = {'deferred': True, 'reason': factory.state['reason']}, None, None
    else:
        session = episode(source, row, policy, folder, protocol['learning_call_budget'], factory, rt,
                          split='train', bank=bank, label=label, learning=True)
        candidate, raw, origin = None, {}, None
        try:
            candidate, raw = session.propose(feedback, (), meta=meta, between_tasks=True)
            if candidate is not None:
                chosen = session.policy_for(candidate)
                before, after = function_identity(policy, rt), function_identity(chosen, rt)
                if (meta and any(before[role] != after[role] for role in before if role != 'modifier')):
                    raise ValueError('Meta update changed a task method')
                if not meta and before['modifier'] != after['modifier']:
                    raise ValueError('Fixed task update changed its updater')
                origin = session.proposal_origin(candidate)
        except Exception as exc:
            candidate = None
            raw = dict(raw, rejection={'type': type(exc).__name__, 'message': str(exc)[:800]})
        report = session.report()
    record_report(out, 'learning/' + label, folder, report)
    chosen = session.policy_for(candidate) if candidate is not None else policy
    result = {'generated': candidate is not None, 'raw': raw, 'origin': origin,
        'parent_policy_hash': policy.policy_hash, 'policy': chosen.export(), 'policy_hash': chosen.policy_hash,
        'compiled_bundle_hash': chosen.compile().hash, 'cost': report['cost'], 'report_hash': digest(report)}
    save(folder / 'PROPOSAL.json', result)
    return chosen, result, report


def learn(args):
    out = study(args.run)
    source, protocol = verify(out, args)
    for relative, expected in read(out / 'TRAINING_FROZEN.json').items():
        verify_file(member(out, relative), expected)
    begin(out, 'learning', args)
    rt = runtime()
    rt.load_config()
    factory = Factory(out, args, rt)
    seed = rt.Policy.from_dict(read(out / 'SEED_POLICY.json'))
    active = rt.Policy.from_dict(read(out / 'COMMON_TASK_POLICY.json')['policy'])
    row = read(out / 'SPLITS.json')['train'][-1]
    feedback, bank = read(out / 'TRAINING_FEEDBACK.json'), rt.Bank()
    fixed_one, first, first_report = proposal(out, source, row, active, 'fixed_one', feedback, protocol, factory, rt, bank=bank)
    successor, meta, meta_report = proposal(out, source, row, active, 'recursive_meta', feedback, protocol, factory, rt, meta=True, bank=bank)
    second_feedback = bounded_feedback([*(item['observed_event'] for item in feedback['events']),
        {'stage': 'own_previous_unvalidated_proposal', 'reply': public_feedback(first['raw']),
         'scope': 'Actual own proposal; not a measured task effect or supported failure cause.'}])
    fixed_two, second, second_report = proposal(out, source, row, fixed_one, 'fixed_two', second_feedback,
                                               protocol, factory, rt, bank=bank)
    recursive, child, child_report = proposal(out, source, row, successor, 'recursive_child', feedback,
                                              protocol, factory, rt, bank=bank)
    for name, costs in (('fixed_two', [first['cost'], second['cost']]), ('recursive', [meta['cost'], child['cost']])):
        check_cost(sum_costs(costs), protocol['learning_arm_budget'])
    expected = rt.Program(successor.compile().modifier)
    actual_use = any(record.get('stage') == 'capability_execution' and record.get('role') == 'modifier'
        and record.get('function') == 'improve' and record.get('program_hash') == expected.hash
        and record.get('function_hash') == expected.function_hash('improve') and not record.get('error')
        for record in child_report['records'])
    active_identity, successor_identity = function_identity(active, rt), function_identity(successor, rt)
    lineage = {'meta_generated': meta['generated'], 'updater_function_changed': active_identity['modifier'] != successor_identity['modifier'],
        'same_initial_task_methods': all(active_identity[role] == successor_identity[role] for role in active_identity if role != 'modifier'),
        'common_initial_task_policy_hash': active.policy_hash,
        'successor_actually_generated_descendant': bool(meta['generated'] and child['generated'] and actual_use),
        'actual_successor_modifier_invoked': actual_use, 'descendant_generated': child['generated'],
        'successor_policy_hash': successor.policy_hash, 'successor_modifier_program_hash': expected.hash,
        'successor_modifier_function_hash': expected.function_hash('improve')}
    save(out / 'RECURSIVE_LINEAGE.json', lineage)
    arms = {'seed': seed, 'fixed_two': fixed_two, 'recursive': recursive}
    save(out / 'ARMS.json', {label: {'policy': policy.export(), 'policy_hash': policy.policy_hash,
        'compiled_bundle_hash': policy.compile().hash, 'function_identity': function_identity(policy, rt)}
        for label, policy in arms.items()})
    for label, policy in (*arms.items(), ('fixed_one_reference', fixed_one), ('successor_updater', successor)):
        save(out / 'resolved' / (label + '.json'), {'policy': policy.export(), 'sources': policy.compile().sources()})
    save(out / 'LEARNING_SUMMARY.json', {'queue_state': factory.state,
        'fixed_two_cost': sum_costs([first['cost'], second['cost']]),
        'recursive_cost': sum_costs([meta['cost'], child['cost']]), 'seed_learning_cost': dict.fromkeys(COST_FIELDS, 0),
        'scope': SCOPE})
    # The live whole-run ledger will grow during validation. Freeze an immutable
    # generation copy rather than promising that mutable file never changes.
    save(out / 'LEARNING_CALL_LEDGER_FROZEN.json', read(out / 'CALL_LEDGER.json'))
    candidates = [path for path in out.rglob('*.json') if 'code_snapshot' not in path.parts
                  and path.name not in {'CANDIDATES_FROZEN.json', 'CALL_LEDGER.json'}]
    freeze_files(out, 'CANDIDATES_FROZEN.json', sorted(candidates))
    print('STRONG_CANDIDATES_FROZEN', args.run, sha(out / 'CANDIDATES_FROZEN.json'), flush=True)


def accounting(out):
    result = {'physical_calls': 0, 'known_tokens': 0, 'unknown_reserved_tokens': 0, 'unknown': 0, 'in_flight': 0}
    for path in out.rglob('api.json'):
        ledger = read(path)
        result['physical_calls'] += ledger['calls']
        result['known_tokens'] += ledger['used_tokens']
        result['unknown_reserved_tokens'] += ledger.get('unknown_reserved_tokens', 0)
        for key, status in (('unknown', 'UNKNOWN'), ('in_flight', 'IN_FLIGHT')):
            result[key] += sum(row.get('status') == status for row in ledger.get('receipts', []))
    return result


def evaluate(args):
    out = study(args.run)
    source, protocol = verify(out, args)
    manifest_path = out / 'CANDIDATES_FROZEN.json'
    for relative, expected in read(manifest_path).items():
        verify_file(member(out, relative), expected)
    review = read(out / 'CANDIDATE_REVIEW.json')
    if review.get('approved') is not True or review.get('candidate_manifest_sha256') != sha(manifest_path):
        raise ValueError('Review must approve this exact frozen candidate manifest')
    begin(out, 'evaluation', args)
    rt = runtime()
    rt.load_config()
    factory, cases, feedback_events = Factory(out, args, rt), [], []
    declarations = read(out / 'ARMS.json')
    arms = {label: rt.Policy.from_dict(declarations[label]['policy']) for label in ARMS}
    for label, policy in arms.items():
        if policy.policy_hash != declarations[label]['policy_hash'] or policy.compile().hash != declarations[label]['compiled_bundle_hash']:
            raise ValueError('Frozen policy/compiler identity differs')
    rows = read(out / 'SPLITS.json')['validation']
    for row in rows:
        bank, reports = rt.Bank(), {}
        for label, policy in arms.items():
            folder = out / 'validation' / row['case_id'] / label
            if factory.state['stop']:
                report = skipped(label, protocol['validation_budget'], factory.state['reason'])
            else:
                # The first validation body read occurs inside this episode,
                # strictly after candidate freeze and exact-manifest approval.
                session = episode(source, row, policy, folder, protocol['validation_budget'], factory, rt,
                    split='development_validation', bank=bank, label=label)
                report = safe_run(session)
                feedback_events.extend(public_feedback(session.process_feedback(maximum=18)['events'],
                    [row['case_id'], row['task_id']]))
            record_report(out, 'validation/' + row['case_id'] + '/' + label, folder, report)
            reports[label] = report
            print('STRONG_VALIDATION', row['case_id'], label, report.get('availability'), flush=True)
        pairs = {}
        for old, new in (('seed', 'fixed_two'), ('seed', 'recursive'), ('fixed_two', 'recursive')):
            if reports[old]['quality'] is None or reports[new]['quality'] is None:
                pairs[old + '_vs_' + new] = {'accepted': False, 'availability': 'not_measured', 'reason': 'Queue stopped; denominator retained'}
            else:
                pairs[old + '_vs_' + new] = rt.compare(reports[old], reports[new], arms[old].compile(), arms[new].compile())
        case = {'case_id': row['case_id'], 'quality': {label: reports[label]['quality'] for label in ARMS},
                'comparisons': pairs, 'measured_arms': sum(reports[label]['quality'] is not None for label in ARMS)}
        cases.append(case)
        save(out / 'validation' / row['case_id'] / 'COMPARISONS.json', case)
    ledger, lineage = read(out / 'CALL_LEDGER.json'), read(out / 'RECURSIVE_LINEAGE.json')
    if ledger['total']['model_calls'] > protocol['maximum_new_logical_calls'] or ledger['total']['tokens'] > protocol['maximum_new_tokens']:
        raise ValueError('Whole batch exceeded its frozen logical ceiling')
    results = {'denominator': len(rows), 'cases': cases,
        'measured_cases': sum(case['measured_arms'] == len(ARMS) for case in cases),
        'arm_successes': {label: sum(bool((case['quality'][label] or {}).get('success')) for case in cases) for label in ARMS},
        'conditional_recursive_gain_cases_vs_fixed_two': sum(bool(
            lineage['successor_actually_generated_descendant'] and lineage['updater_function_changed']
            and case['comparisons']['fixed_two_vs_recursive'].get('accepted')) for case in cases),
        'recursive_lineage': lineage, 'logical_cost': ledger['total'], 'physical_accounting': accounting(out),
        'training_cost': read(out / 'TRAINING_SUMMARY.json')['cost'],
        'learning_cost': read(out / 'LEARNING_SUMMARY.json'), 'scope': SCOPE,
        'same_total_budget_superiority_vs_zero_learning_seed_established': False,
        'general_recursive_improvement_established': False, 'queue_state': factory.state}
    save(out / 'RESULTS.json', results)
    prediction_paths = [path for path in out.rglob('*.json') if 'code_snapshot' not in path.parts
                        and path.name not in {'PREDICTIONS_FROZEN.json', 'NEXT_ROUND_DEVELOPMENT_FEEDBACK.json'}]
    freeze_files(out, 'PREDICTIONS_FROZEN.json', sorted(prediction_paths))
    save(out / 'NEXT_ROUND_DEVELOPMENT_FEEDBACK.json', {
        'source_prediction_manifest_sha256': sha(out / 'PREDICTIONS_FROZEN.json'),
        'consumed_validation_case_ids': [row['case_id'] for row in rows],
        'observed_process': event_packet(feedback_events),
        'reuse_contract': 'These are now observed development data, never a fresh test. '
                         'Future use requires a separately declared next learning round and new prospective validation. '
                         'This artifact was written after prediction freeze and was not used to change this batch candidates.'})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--source')
    parser.add_argument('--stage', choices=('prepare', 'train', 'learn', 'evaluate'), default='prepare')
    parser.add_argument('--train-count', type=int, choices=(2,), default=2)
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args(argv)
    if args.deadline.tzinfo is None:
        raise ValueError('Timezone-aware deadline required')
    if args.prepare_only:
        args.stage = 'prepare'
    if args.stage == 'prepare':
        if args.source is None:
            raise ValueError('A prospectively frozen fresh source is required')
        out = prepare(args)
        print('STRONG_ACCUMULATION_PREFLIGHT', args.run, '0 API calls; validation bodies not decoded', flush=True)
        return out
    {'train': train, 'learn': learn, 'evaluate': evaluate}[args.stage](args)
    return study(args.run)


if __name__ == '__main__':
    main()
    import os
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
