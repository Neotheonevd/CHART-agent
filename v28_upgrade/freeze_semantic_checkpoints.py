"""Freeze genuine, witness-bearing repair checkpoints by strict offline replay.

Only the startup snapshot and already-paid strong-fixed response tape are used.
No provider/configuration module is imported and an unseen request stops replay.
Witness metadata remains separate from the unmodified historical contexts.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
VERIFIED_FIELDS = (
    'records', 'trials', 'best', 'calls', 'replays',
    'explicit_diagnostic_queries', 'logical_model_tokens', 'environment_stats',
    'updates', 'neutral_explorations', 'programs', 'u_hash', 'adopted',
    'errors', 'meta_continuation_probes', 'activated_search_parents',
    'paired_model_response_reuses', 'cross_arm_response_reuses',
)


class UnreliableReplay(Exception):
    pass


class StopReplay(BaseException):
    """A mismatch must escape the agent, not become a fabricated observation."""


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    # Match v28_rsi.core.digest without importing any current runtime modules.
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True,
                     separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def relative_name(value):
    return str(value).replace('\\', '/')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + '.pending')
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    pending.replace(path)


def study_path(name):
    root = (HERE / 'studies').resolve()
    path = (root / name).resolve()
    if path.parent != root:
        raise UnreliableReplay('Study names must resolve directly inside this project studies directory')
    return path


def checked_file(root, relative, frozen):
    relative = relative_name(relative)
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or relative not in frozen:
        raise UnreliableReplay(f'Missing frozen member: {relative}')
    if not path.is_file() or sha(path) != frozen[relative]:
        raise UnreliableReplay(f'Frozen file changed: {relative}')
    return path


class RecordedProvider:
    def __init__(self, rows):
        self.rows = rows
        self.calls = self.used_tokens = 0
        self.request_hashes = []

    def generate(self, request):
        if self.calls >= len(self.rows):
            raise StopReplay('Program requested an unrecorded response; offline replay stopped')
        row = self.rows[self.calls]
        actual = digest(request)
        if actual != digest(row['request']):
            raise StopReplay(f'Request mismatch at paid call {self.calls + 1}; offline replay stopped')
        self.request_hashes.append(actual)
        self.calls += 1
        self.used_tokens += row['tokens']
        if 'error_type' in row:
            exception = type(row['error_type'], (ValueError,), {})
            raise exception(row['error_message'])
        return copy.deepcopy(row['response'])


def physical_tape(saved, ledger):
    records = saved['records']
    requests = [(i, record) for i, record in enumerate(records) if 'request' in record]
    if any(record.get('response_reused_within_pair') or record.get('response_reused_across_arms')
           or record.get('not_dispatched') for _, record in requests):
        raise UnreliableReplay('Strong-fixed tape must contain only actual independent paid requests')
    if saved.get('cross_arm_response_reuses', 0) or saved.get('paired_model_response_reuses', 0):
        raise UnreliableReplay('Strong-fixed source reports response reuse')
    receipts = ledger['receipts']
    if (len(requests) != len(receipts) or ledger['calls'] != len(receipts)
            or saved['calls'] != len(receipts) or saved.get('new_calls') != len(receipts)):
        raise UnreliableReplay('Strong-fixed calls disagree with its actual per-case API ledger')
    rows = []
    for (index, record), receipt in zip(requests, receipts, strict=True):
        if (receipt.get('status') != 'COMPLETE' or receipt.get('dry_run')
                or receipt.get('automatic_retry')):
            raise UnreliableReplay('Only complete, non-retried actual responses may be replayed')
        tokens = receipt['usage']['total_tokens']
        if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens < 0:
            raise UnreliableReplay('Durable receipt has invalid actual token usage')
        row = {'request': record['request'], 'tokens': tokens}
        if 'response' in record:
            row['response'] = record['response']
            if receipt.get('parsed_response_hash') != digest(record['response']):
                raise UnreliableReplay('Model response differs from its paid receipt parsed-response hash')
        else:
            end = next((i for i in range(index + 1, len(records)) if 'request' in records[i]), len(records))
            error = next((r.get('error') for r in records[index + 1:end]
                          if r.get('stage') == 'program_execution_failure'
                          and isinstance(r.get('error'), dict)
                          and r['error'].get('output_error') == record.get('error_type')), None)
            if not error or not isinstance(error.get('message'), str):
                raise UnreliableReplay('Exact paid parser-failure observation is unavailable')
            row.update(error_type=record['error_type'], error_message=error['message'])
        rows.append(row)
    total = sum(row['tokens'] for row in rows)
    if any(saved.get(field) != total for field in ('logical_model_tokens', 'new_tokens')):
        raise UnreliableReplay('Saved logical/actual tokens disagree with the complete paid tape')
    if ledger.get('used_tokens') != total or ledger.get('unknown_reserved_tokens', 0):
        raise UnreliableReplay('Ledger tokens disagree or contain unresolved reserved usage')
    return rows


def archived_runtime(source, protocol):
    snapshot = source / 'code_snapshot'
    code = {relative_name(name): expected for name, expected in protocol['code'].items()}
    for relative in code:
        checked_file(snapshot, relative, code)
    required = ('v28_upgrade/v28_rsi/program_agent.py',
                'v28_upgrade/v28_rsi/program_runtime.py',
                'v28_upgrade/v28_rsi/selective_evidence_program_seed.py',
                'v28_upgrade/v28_rsi/self_evidence_program_seed.py',
                'v28_upgrade/v28_rsi/evidence_program_seed.py',
                'implementation/corex_rsi/tau2_adapter.py')
    if any(relative not in code for relative in required):
        raise UnreliableReplay('The startup snapshot lacks required runtime or seed code')
    if any(name == 'v28_rsi' or name.startswith('v28_rsi.') for name in sys.modules):
        raise UnreliableReplay('Use a fresh process: a current/different v28 runtime is already imported')
    sys.path.insert(0, str(snapshot / 'v28_upgrade'))
    sys.path.insert(0, str(HERE.parent / 'implementation'))
    from v28_rsi.core import digest as runtime_digest
    from v28_rsi.program_agent import ProgramAgent
    from v28_rsi.selective_evidence_program_seed import selective_evidence_program
    for name, module in tuple(sys.modules.items()):
        if name == 'v28_rsi' or name.startswith('v28_rsi.'):
            filename = getattr(module, '__file__', None)
            if filename and not Path(filename).resolve().is_relative_to(snapshot.resolve()):
                raise UnreliableReplay(f'Runtime import escaped the startup snapshot: {name}')
    if runtime_digest({'schema': 'semantic_checkpoint', '中文': [1, True, None]}) != digest(
            {'schema': 'semantic_checkpoint', '中文': [1, True, None]}):
        raise UnreliableReplay('Archived canonical hash definition differs')
    adapter_name = 'corex_rsi._semantic_checkpoint_frozen_adapter'
    spec = importlib.util.spec_from_file_location(adapter_name, snapshot / required[-1])
    module = importlib.util.module_from_spec(spec)
    sys.modules[adapter_name] = module
    spec.loader.exec_module(module)
    return ProgramAgent, selective_evidence_program, module.Tau2Recovery


def validated_witnesses(document, row, prediction_path, saved, source, manifest_hash):
    if document.get('run') != source.name or document.get('source_freeze_manifest_sha256') != manifest_hash:
        raise UnreliableReplay('Witness document does not pin this source and prediction manifest')
    valid = []
    statuses = []
    for witness in document.get('witnesses', []):
        if witness.get('case_id') != row['case_id']:
            continue
        statuses.append(witness.get('status'))
        if witness.get('status') != 'verified':
            continue
        if witness.get('dataset') != 'repair' or witness.get('arm') != 'strong_fixed':
            raise UnreliableReplay('Verified witness refers to a different task/arm')
        if (relative_name(witness.get('source_prediction_relative_path', ''))
                != relative_name(prediction_path.relative_to(source))
                or witness.get('source_prediction_sha256') != sha(prediction_path)):
            raise UnreliableReplay('Verified witness source prediction hash/path differs')
        index = witness.get('record_index')
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(saved['records']):
            raise UnreliableReplay('Verified witness record index is invalid')
        record = saved['records'][index]
        if (digest(record) != witness.get('claim_record_hash') or 'request' not in record
                or digest(record['request']) != witness.get('claim_request_hash')):
            raise UnreliableReplay('Verified witness claim record/request changed')
        quote = witness.get('claim_quote')
        candidate_index = witness.get('candidate_index')
        candidates = (record.get('response') or {}).get('candidates', [])
        if (not isinstance(quote, str) or not quote or not isinstance(candidate_index, int)
                or isinstance(candidate_index, bool) or not 0 <= candidate_index < len(candidates)
                or not isinstance(candidates[candidate_index].get('reason'), str)
                or quote not in candidates[candidate_index]['reason']):
            raise UnreliableReplay('Verified witness quote is absent from its declared candidate')
        invocation_index = witness.get('invocation_record_index')
        if (not isinstance(invocation_index, int) or isinstance(invocation_index, bool)
                or not 0 <= invocation_index < index):
            raise UnreliableReplay('Verified witness invocation index is invalid')
        invocation = saved['records'][invocation_index]
        if (invocation.get('stage') != 'program_execution'
                or invocation.get('function') != 'improve'
                or invocation.get('mode') != 'live_improvement'
                or invocation.get('program_hash') != witness.get('active_program_hash')
                or invocation.get('function_hash') != witness.get('active_improve_function_hash')
                or record.get('program_hash') != witness.get('active_program_hash')):
            raise UnreliableReplay('Verified witness method identity differs from its actual invocation')
        valid.append(copy.deepcopy(witness))
    return sorted(valid, key=lambda item: item['record_index']), statuses


def select_checkpoints(captured, witnesses, task_id):
    distinct = []
    seen = set()
    for ordinal, original in enumerate(captured):
        capsule = copy.deepcopy(original)
        context = capsule['context']
        # Public past state, not the final outcome, defines distinct checkpoints.
        state = digest({'trials': capsule['prior_trials'], 'incumbent': context['incumbent'],
                        'observations': context.get('observations', []),
                        'prefix_records': capsule['prefix_records']})
        if state in seen:
            continue
        seen.add(state)
        if task_id and task_id in json.dumps(context, ensure_ascii=False):
            raise UnreliableReplay('Encoded task ID entered an inference context')
        capsule.update(source_invocation_ordinal=ordinal, context_hash=digest(context),
                       public_state_hash=state)
        capsule['state_hash'] = digest(capsule)
        distinct.append(capsule)
    start = None
    applicable = []
    for i, capsule in enumerate(distinct):
        if capsule['context']['incumbent']['outcome'].get('success'):
            continue
        matches = [w for w in witnesses if w['record_index'] < len(capsule['prefix_records'])
                   and digest(capsule['prefix_records'][w['record_index']]) == w['claim_record_hash']]
        if matches:
            start, applicable = i, matches
            break
    if start is None:
        raise UnreliableReplay('No unsuccessful genuine pre-live context contains a verified witness record')
    selected = distinct[start:start + 3]
    if len(selected) != 3:
        raise UnreliableReplay(f'Earliest witness-bearing context has only {len(selected) - 1} later genuine contexts; two required')
    if len({capsule['source_program_hash'] for capsule in selected}) != 1:
        raise UnreliableReplay('Task source changed across the selected genuine checkpoints')
    return selected, applicable, len(captured), len(distinct)


def reconstruct(row, source, protocol, frozen, runtime, witnesses, manifest_hash):
    Agent, make_seed, Environment = runtime
    case = row['case_id']
    folder = source / 'repair' / case
    prediction_path = checked_file(source, f'repair/{case}/strong_fixed.json', frozen)
    saved = read(prediction_path)
    ledger_path = folder / 'strong_fixed/api.json'
    ledger = read(ledger_path)
    tape = physical_tape(saved, ledger)
    verified, statuses = validated_witnesses(witnesses, row, prediction_path, saved, source, manifest_hash)
    initial_path = folder / 'COMMON_CONTEXT.json'
    initial_document = read(initial_path)
    initial = initial_document['context']
    origin = Path(initial_document['source'])
    if not origin.is_file() or sha(origin) != initial_document.get('source_sha256'):
        raise UnreliableReplay('Original COMMON_CONTEXT source is absent or its pinned hash changed')
    if digest(read(origin)) != digest(initial):
        raise UnreliableReplay('COMMON_CONTEXT differs from its pinned original context')
    args = protocol['args']
    if (args.get('seed') != 'selective_evidence' or args.get('common_first')
            or args.get('arms', [None])[0] != 'strong_fixed'):
        raise UnreliableReplay('Only the first-paid selective_evidence strong-fixed control is supported')

    class Capture(Agent):
        def __init__(self, *items, **kwargs):
            super().__init__(*items, **kwargs)
            self.captured = []

        def invoke(self, program, function, context, stage):
            if function == 'improve' and stage == 'live_improvement':
                self.captured.append({'context': copy.deepcopy(context),
                    'prior_trials': copy.deepcopy(self.trials),
                    'prefix_records': copy.deepcopy(self.records),
                    'source_program': program.source, 'source_program_hash': program.hash,
                    'source_improve_function_hash': program.function_hash('improve'),
                    'source_revise_function_hash': program.function_hash('revise'),
                    'prefix_model_calls': self.calls, 'prefix_replays': self.replays,
                    'prefix_diagnostic_queries': self.diagnostic_queries,
                    'prefix_logical_tokens': self.logical_tokens,
                    'prefix_environment_stats': copy.deepcopy(self.env.stats),
                    'physical_tape_prefix': self.provider.calls})
            return super().invoke(program, function, context, stage)

    provider = RecordedProvider(tape)
    env = Environment(HERE.parent.parent / '初步实验/tau2-bench', row['task_id'],
                      max_replays=80, actors=('user', 'assistant'), max_changes=10)
    incumbent = initial['incumbent']
    agent = Capture(provider, phase='repair', arm='fixed_u', env=env,
                    initial={'changes': incumbent['proposal'].get('changes') or [], 'outcome': incumbent['outcome']},
                    diagnosis=initial['task_input'].get('v28_diagnosis'), base_trajectory=initial.get('trajectory', []),
                    max_calls=args['calls'], max_replays=args['replays'], max_queries=args['queries'],
                    max_rounds=args['rounds'], max_neutral_parents=args['neutral_parents'],
                    revision_on_entry=True, assay_after_success=False,
                    contrastive_repair=True, frontier_repair=True, host_paired_revisions=True,
                    fragment_repair=False, evidence_feedback=True, self_process_feedback=True,
                    action_source_acquisition=False, verified_process_trigger=True, allocation_control=False)
    agent.seed = agent.u = make_seed()
    agent.programs = {agent.u.hash: agent.u.source}
    agent.trials = copy.deepcopy(initial['trials'])
    agent.incumbent = copy.deepcopy(incumbent)
    agent.records = copy.deepcopy(initial.get('observations', []))
    result = agent.run()
    differences = [field for field in VERIFIED_FIELDS if digest(result[field]) != digest(saved[field])]
    if differences or provider.calls != len(tape) or provider.used_tokens != ledger['used_tokens']:
        raise UnreliableReplay(f'Full archived execution differs: {differences or ["paid tape calls/tokens"]}')
    for capsule in agent.captured:
        prefix = capsule['prefix_records']
        if digest(prefix) != digest(saved['records'][:len(prefix)]):
            raise UnreliableReplay('Captured prefix differs from the complete frozen execution')
    common = {'case_id': case, 'dataset': 'repair', 'source_row': copy.deepcopy(row),
              'source_prediction_sha256': sha(prediction_path), 'source_ledger_sha256': sha(ledger_path),
              'source_context_sha256': sha(initial_path), 'source_origin_context_sha256': sha(origin),
              'replay_environment_provenance': copy.deepcopy(env.provenance),
              'full_replay_verified': True, 'verified_result_fields': list(VERIFIED_FIELDS),
              'physical_calls_replayed': provider.calls, 'actual_tokens_replayed': provider.used_tokens,
              'request_sequence_sha256': digest(provider.request_hashes),
              'full_replay_metrics': {field: copy.deepcopy(result[field]) for field in
                   ('calls', 'replays', 'explicit_diagnostic_queries', 'logical_model_tokens', 'environment_stats')},
              'witness_statuses': statuses, 'genuine_live_contexts': len(agent.captured)}
    if not verified:
        return dict(common, eligible=False, exclusion_reason='No verified semantic witness for this frozen strong-fixed case')
    try:
        selected, applicable, count, unique = select_checkpoints(agent.captured, verified, row['task_id'])
    except UnreliableReplay as exc:
        return dict(common, eligible=False, exclusion_reason=str(exc), verified_semantic_witnesses=verified)
    return dict(common, eligible=True, verified_semantic_witness=applicable[0],
                verified_semantic_witnesses=applicable,
                distinct_genuine_live_contexts=unique, support=selected[:2], held_out=selected[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='role_selective_repair_37')
    parser.add_argument('--run', default='semantic_checkpoints_38')
    parser.add_argument('--witness-file', type=Path, default=HERE / 'SEMANTIC_WITNESSES.json')
    parser.add_argument('--inspect-only', action='store_true', help='Strict replay and report only; write no artifact')
    parser.add_argument('--prepare-only', action='store_true', help='Explicit offline freeze; this builder never calls a model')
    args = parser.parse_args()
    source, out = study_path(args.source), study_path(args.run)
    if out.exists() and not args.inspect_only:
        raise SystemExit('Output already exists; a frozen study is never overwritten')
    protocol = read(source / 'protocol.json')
    frozen = {relative_name(name): expected for name, expected in read(source / 'PREDICTIONS_FROZEN.json').items()}
    cohort = read(source / 'cohort.json')
    witness_path = args.witness_file.resolve()
    witness_bytes = witness_path.read_bytes()
    witnesses = json.loads(witness_bytes)
    witness_hash = hashlib.sha256(witness_bytes).hexdigest()
    manifest_hash = sha(source / 'PREDICTIONS_FROZEN.json')
    if witnesses.get('run') != source.name or witnesses.get('source_freeze_manifest_sha256') != manifest_hash:
        raise SystemExit('Witness file does not pin the requested frozen source')
    runtime = archived_runtime(source, protocol)
    valid, excluded, all_rows = [], [], []
    for row in cohort['rows']:
        try:
            if row.get('dataset') != 'repair':
                raise UnreliableReplay('Not a repair trace')
            item = reconstruct(row, source, protocol, frozen, runtime, witnesses, manifest_hash)
        except (UnreliableReplay, StopReplay, ValueError, KeyError, TypeError, FileNotFoundError) as exc:
            item = {'case_id': row['case_id'], 'dataset': row.get('dataset'), 'source_row': copy.deepcopy(row),
                    'eligible': False, 'full_replay_verified': False, 'exclusion_reason': str(exc),
                    'error_type': type(exc).__name__}
        metadata = {key: value for key, value in item.items() if key not in ('support', 'held_out')}
        all_rows.append(metadata)
        if item.get('eligible'):
            valid.append(item)
        else:
            excluded.append(metadata)
    if sha(witness_path) != witness_hash or sha(source / 'PREDICTIONS_FROZEN.json') != manifest_hash:
        raise SystemExit('Witness/source freeze changed during offline replay; nothing will be frozen')
    summary = {'source': args.source, 'source_rows': len(cohort['rows']),
               'fully_replayed_cases': sum(bool(item.get('full_replay_verified')) for item in all_rows),
               'eligible_cases': len(valid), 'excluded_cases': len(excluded),
               'support_checkpoints': 2 * len(valid), 'held_out_checkpoints': len(valid),
               'new_model_API_calls': 0, 'excluded': excluded}
    if not args.inspect_only:
        out.mkdir(exist_ok=False)
        index = []
        for item in valid:
            case = item['case_id']
            support, held_out = out / 'repair' / case / 'support.json', out / 'repair' / case / 'held_out.json'
            save(support, {'case_id': case, 'checkpoints': item['support']})
            save(held_out, {'case_id': case, 'checkpoint': item['held_out']})
            metadata = {key: value for key, value in item.items() if key not in ('support', 'held_out')}
            index.append(dict(metadata, support_file=relative_name(support.relative_to(out)),
                              support_sha256=sha(support), held_out_file=relative_name(held_out.relative_to(out)),
                              held_out_sha256=sha(held_out)))
        save(out / 'cohort.json', copy.deepcopy(cohort))
        save(out / 'SEMANTIC_WITNESSES.json', witnesses)
        save(out / 'META_CHECKPOINTS.json', {'cases': index, 'excluded': excluded, 'source_rows': all_rows})
        save(out / 'protocol.json', {'created_local': datetime.now().astimezone().isoformat(),
            **summary, 'source_protocol_sha256': sha(source / 'protocol.json'),
            'source_cohort_sha256': sha(source / 'cohort.json'),
            'source_freeze_manifest_sha256': manifest_hash, 'witness_file': str(witness_path),
            'witness_file_sha256': witness_hash, 'builder_sha256': sha(Path(__file__)),
            'archived_code': protocol['code'],
            'selection': 'All source rows in original order; strict full strong-fixed replay for each. Select the earliest unsuccessful actual pre-live context whose prefix contains a verified semantic witness, followed by the next two genuinely different chronological contexts. No terminal-success selection and no constructed future context.',
            'replay_contract': 'Startup snapshot only. Every request must exactly match the paid per-case tape. Complete records/trials/incumbent, call/replay/query/token counts and environment tool counters must match the frozen result. Unseen/mismatched requests stop offline replay; no model provider or config is loaded.',
            'witness_contract': 'External verified claim metadata is pinned to the source manifest, prediction, full claim record/request and active task function. It is kept separate from historical context facts. No successful repair or new cause is derived by this builder.',
            'access_contract': 'All support and held_out splits are frozen before any candidate generation. Candidate generation may receive first support only; later support and held_out contents must remain unavailable until candidate source is frozen. Restore each capsule own prior_trials/prefix_records. source_row/task_id and environment provenance are host-only simulator selectors and must never be sent to a model. Any future ctx.evidence injection requires a separate explicit new-experiment protocol.',
            'scope': 'Within-case conditional development assay material from actual old paid responses and real local tool replay. Witness eligibility is not an unbiased benchmark cohort or an RSI effectiveness result. All source rows and exclusions remain in the source denominator; no model calls are made.'})
        files = [path for path in out.rglob('*.json') if path.name != 'CHECKPOINTS_FROZEN.json']
        save(out / 'CHECKPOINTS_FROZEN.json', {relative_name(path.relative_to(out)): sha(path) for path in files})
        summary['output'] = str(out)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
    # tau2 SDK may own background workers; all atomic files are committed first.
    os._exit(0)
