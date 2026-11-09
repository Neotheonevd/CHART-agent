"""Freeze genuine support and held-aside meta-assay contexts without model calls.

The archived strong-fixed method is replayed using its exact recorded physical
responses and original local tool environment. Every request and the complete
result are checked before any checkpoint is eligible. Selection is chronological
and independent of final success. This CLI does not create a model provider.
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


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


class UnreliableReplay(Exception):
    pass


class StopReplay(BaseException):
    """Do not let a mismatch become a fabricated model failure observation."""


class RecordedProvider:
    def __init__(self, rows, digest):
        self.rows = rows
        self.digest = digest
        self.calls = 0
        self.used_tokens = 0
        self.request_hashes = []

    def generate(self, request):
        if self.calls >= len(self.rows):
            raise StopReplay('The program requested an unrecorded response')
        row = self.rows[self.calls]
        requested = self.digest(request)
        if requested != self.digest(row['request']):
            raise StopReplay(f'Request mismatch at physical call {self.calls + 1}')
        self.request_hashes.append(requested)
        self.calls += 1
        self.used_tokens += row['tokens']
        if 'error_type' in row:
            # API.ask records the exception name and str(exception). Preserve
            # both from the actual observed parser failure without a new output.
            exception = type(row['error_type'], (ValueError,), {})
            raise exception(row['error_message'])
        return copy.deepcopy(row['response'])


def archived_runtime(source, protocol):
    snapshot = source / 'code_snapshot'
    required = ('v28_rsi/program_agent.py', 'v28_rsi/program_runtime.py',
                'v28_rsi/ledger_program_seed.py', 'v28_rsi/repair_frontier.py')
    code = protocol.get('code', {})
    expected_by_path = {Path(name).as_posix(): expected for name, expected in code.items()}
    for relative, expected in expected_by_path.items():
        path = snapshot / relative
        if not path.is_file() or sha(path) != expected:
            raise UnreliableReplay(f'Archived code changed: {relative}')
    for name in required:
        relative = f'v28_upgrade/{name}'
        if relative not in expected_by_path or sha(snapshot / relative) != expected_by_path[relative]:
            raise UnreliableReplay(f'Missing or changed archived runtime: {relative}')
    adapter_relative = 'implementation/corex_rsi/tau2_adapter.py'
    if adapter_relative not in expected_by_path or sha(snapshot / adapter_relative) != expected_by_path[adapter_relative]:
        raise UnreliableReplay('Missing archived tool adapter')
    if 'v28_rsi.program_agent' in sys.modules:
        raise UnreliableReplay('Run this builder in a fresh Python process to isolate the archived runtime')
    sys.path.insert(0, str(snapshot / 'v28_upgrade'))
    sys.path.insert(0, str(HERE.parent / 'implementation'))
    from v28_rsi.core import digest
    from v28_rsi.ledger_program_seed import ledger_program
    from v28_rsi.program_agent import ProgramAgent
    # Relative .data imports resolve within the existing project package, but the
    # task execution itself uses the exact adapter archived for this experiment.
    adapter_name = 'corex_rsi._meta_checkpoint_frozen_adapter'
    spec = importlib.util.spec_from_file_location(adapter_name, snapshot / adapter_relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[adapter_name] = module
    spec.loader.exec_module(module)
    return ProgramAgent, ledger_program, module.Tau2Recovery, digest


def physical_tape(saved, ledger):
    records = saved['records']
    request_rows = [(i, row) for i, row in enumerate(records)
                    if 'request' in row and not row.get('response_reused_within_pair')
                    and not row.get('not_dispatched')]
    receipts = ledger['receipts']
    if len(request_rows) != len(receipts) or ledger['calls'] != len(receipts):
        raise UnreliableReplay('Physical requests disagree with the durable ledger')
    rows = []
    for (position, record), receipt in zip(request_rows, receipts, strict=True):
        if receipt['status'] != 'COMPLETE' or receipt.get('automatic_retry') or receipt.get('dry_run'):
            raise UnreliableReplay('Only actual complete, non-retried responses can reconstruct a context')
        row = {'request': record['request'], 'tokens': receipt['usage']['total_tokens']}
        if 'response' in record:
            row['response'] = record['response']
        else:
            stop = next((i for i in range(position + 1, len(records)) if 'request' in records[i]), len(records))
            observation = next((r.get('error') for r in records[position + 1:stop]
                                if r.get('stage') == 'program_execution_failure'
                                and isinstance(r.get('error'), dict)
                                and r['error'].get('output_error') == record.get('error_type')), None)
            if not observation or not isinstance(observation.get('message'), str):
                raise UnreliableReplay('The exact model parser-failure observation is unavailable')
            row.update(error_type=record['error_type'], error_message=observation['message'])
        rows.append(row)
    return rows


def reconstruct(row, source, protocol, frozen, runtime, eligible_meta=False):
    Agent, make_seed, Environment, digest = runtime
    case = row['case_id']
    folder = source / 'repair' / case
    prediction_path = folder / 'strong_fixed.json'
    relative = str(prediction_path.relative_to(source))
    if relative not in frozen or sha(prediction_path) != frozen[relative]:
        raise UnreliableReplay('Strong-fixed prediction is missing or its frozen hash changed')
    saved = read(prediction_path)
    ledger_path = folder / 'strong_fixed/api.json'
    ledger = read(ledger_path)
    rows = physical_tape(saved, ledger)
    provider = RecordedProvider(rows, digest)
    initial = read(folder / 'COMMON_CONTEXT.json')['context']
    args = protocol['args']
    if args.get('seed') != 'ledger' or args.get('common_first') or args.get('shared_oracle'):
        raise UnreliableReplay('This reconstruction supports the archived independent-response ledger strong control')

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
                    'prefix_model_calls': self.calls, 'prefix_replays': self.replays,
                    'prefix_diagnostic_queries': self.diagnostic_queries,
                    'prefix_logical_tokens': self.logical_tokens,
                    'physical_tape_prefix': self.provider.calls})
            return super().invoke(program, function, context, stage)

    env = Environment(HERE.parent.parent / '初步实验/tau2-bench', row['task_id'],
                      max_replays=max(80, args['replays'] + 1),
                      actors=('user', 'assistant'), max_changes=10)
    incumbent = initial['incumbent']
    agent = Capture(provider, phase='repair', arm='fixed_u', env=env,
                    initial={'changes': incumbent['proposal']['changes'], 'outcome': incumbent['outcome']},
                    diagnosis=initial['task_input'].get('v28_diagnosis'), base_trajectory=initial.get('trajectory', []),
                    max_calls=args['calls'], max_replays=args['replays'], max_queries=args['queries'],
                    max_rounds=args['rounds'], max_neutral_parents=args['neutral_parents'],
                    revision_on_entry=True, assay_after_success=False,
                    frontier_repair=True, host_paired_revisions=True)
    agent.seed = agent.u = make_seed()
    agent.programs = {agent.u.hash: agent.u.source}
    agent.trials = copy.deepcopy(initial['trials'])
    agent.incumbent = copy.deepcopy(incumbent)
    agent.records = copy.deepcopy(initial.get('observations', []))
    result = agent.run()
    fields = ('records', 'trials', 'best', 'calls', 'replays', 'logical_model_tokens',
              'updates', 'neutral_explorations')
    different = [field for field in fields if digest(result[field]) != digest(saved[field])]
    if different or provider.calls != len(rows):
        raise UnreliableReplay(f'Full archived execution differs in {different or ["physical calls"]}')
    # Never use the terminal result for selection. These are the earliest three
    # actual invocation contexts after the episode has acquired real experience.
    seen = set()
    possible = []
    for ordinal, capsule in enumerate(agent.captured):
        context = capsule['context']
        if not capsule['prior_trials']:
            continue
        semantic = digest({'trials': capsule['prior_trials'], 'incumbent': context['incumbent'],
                           'observations': context.get('observations', [])})
        if semantic in seen:
            continue
        seen.add(semantic)
        if any(capsule['source_program_hash'] != item['source_program_hash'] for item in possible):
            raise UnreliableReplay('Task source changed between candidate checkpoints')
        capsule.update(source_invocation_ordinal=ordinal, context_hash=digest(context),
                       public_state_hash=semantic)
        capsule['state_hash'] = digest(capsule)
        if row['task_id'] in json.dumps(context, ensure_ascii=False):
            raise UnreliableReplay('Encoded task ID entered an inference context')
        possible.append(capsule)
    if eligible_meta:
        selected = []
        for i, capsule in enumerate(possible[:-2]):
            summary = capsule['context'].get('process_summary', {})
            evidence = summary.get('revision_evidence', {})
            if (len(summary.get('method_checkpoints', [])) >= 2
                    and (evidence.get('frontier_invocations', 0) > 0
                         or evidence.get('procedure_contract_failures'))):
                selected = possible[i:i + 3]
                break
        if not selected:
            raise UnreliableReplay('No observed meta-eligible checkpoint followed by two genuine later states')
    else:
        selected = possible[:3]
    if len(selected) != 3:
        raise UnreliableReplay(f'Only {len(selected)} distinct genuine checkpoints with prior experience exist')
    return {'case_id': case, 'dataset': 'repair', 'source_row': row,
            'source_prediction_sha256': sha(prediction_path), 'source_ledger_sha256': sha(ledger_path),
            'source_context_sha256': sha(folder / 'COMMON_CONTEXT.json'),
            'full_replay_verified': True, 'physical_calls_replayed': provider.calls,
            'support': selected[:2], 'held_out': selected[2]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='role_sealed_repair_24')
    parser.add_argument('--run', default='meta_checkpoints_27')
    parser.add_argument('--inspect-only', action='store_true')
    parser.add_argument('--eligible-meta', action='store_true',
                        help='First support needs two real method checkpoints and a prior frontier or procedure failure')
    args = parser.parse_args()
    source = (HERE / 'studies' / args.source).resolve()
    if source.parent != (HERE / 'studies').resolve():
        raise SystemExit('Source must name one existing study inside this project')
    protocol = read(source / 'protocol.json')
    frozen = read(source / 'PREDICTIONS_FROZEN.json')
    cohort = read(source / 'cohort.json')
    runtime = archived_runtime(source, protocol)
    valid = []
    excluded = []
    for row in cohort['rows']:
        if row.get('dataset') != 'repair':
            excluded.append({'case_id': row['case_id'], 'reason': 'Not a repair trace'})
            continue
        try:
            item = reconstruct(row, source, protocol, frozen, runtime, args.eligible_meta)
        except (UnreliableReplay, StopReplay, ValueError, KeyError, FileNotFoundError) as exc:
            excluded.append({'case_id': row['case_id'], 'reason': str(exc), 'type': type(exc).__name__})
        else:
            valid.append(item)
    summary = {'source': args.source, 'source_rows': len(cohort['rows']),
               'eligible_cases': len(valid), 'support_checkpoints': 2 * len(valid),
               'held_out_checkpoints': len(valid), 'excluded': excluded, 'new_model_API_calls': 0,
               'eligible_meta': args.eligible_meta}
    if not args.inspect_only:
        out = (HERE / 'studies' / args.run).resolve()
        if out.parent != (HERE / 'studies').resolve():
            raise SystemExit('Output must name one new study inside this project')
        out.mkdir(exist_ok=False)
        index = []
        for item in valid:
            case = item['case_id']
            support = out / 'repair' / case / 'support.json'
            held_out = out / 'repair' / case / 'held_out.json'
            metadata = {k: value for k, value in item.items() if k not in ('support', 'held_out')}
            save(support, {'case_id': case, 'checkpoints': item['support']})
            save(held_out, {'case_id': case, 'checkpoint': item['held_out']})
            index.append(dict(metadata, support_file=str(support.relative_to(out)),
                              support_sha256=sha(support), held_out_file=str(held_out.relative_to(out)),
                              held_out_sha256=sha(held_out)))
        save(out / 'META_CHECKPOINTS.json', {'cases': index, 'excluded': excluded})
        save(out / 'protocol.json', {'created_local': datetime.now().astimezone().isoformat(),
            **summary, 'source_protocol_sha256': sha(source / 'protocol.json'),
            'source_freeze_manifest_sha256': sha(source / 'PREDICTIONS_FROZEN.json'),
            'builder_sha256': sha(Path(__file__)), 'archived_code': protocol['code'],
            'selection': 'All source cases in original order. Earliest three genuine distinct pre-live invocation states after actual experience. No final-success or gold-based selection.',
            'meta_eligibility': 'When enabled, first support has >=2 actual method checkpoints and a recorded nonempty public-action frontier or procedure-contract failure. Two later distinct contexts must already exist. Other source cases are excluded with a reason.',
            'access_contract': 'Expose support.json for meta proposal selection. Open held_out.json only after candidate source and support selection are frozen. Every branch restores its own prior_trials and prefix_records.',
            'scope': 'Within-case development meta-utility probes reconstructed from archived responses and real local execution. No new independent model result, held-out benchmark, or official dialogue claim.'})
        files = [path for path in out.rglob('*.json') if path.name != 'CHECKPOINTS_FROZEN.json']
        save(out / 'CHECKPOINTS_FROZEN.json', {str(path.relative_to(out)): sha(path) for path in files})
        summary['output'] = str(out)
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
    # The offline tau2 SDK has background workers. All local handles are closed
    # and outputs are atomically committed before ending this standalone CLI.
    os._exit(0)
