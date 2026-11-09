"""Two TRAIL compiler recoveries and two paired citation contract probes."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil

from audit_attribution_anchors import classify
from run_attribution import HERE, load_config, load_public, provider, save, score_frozen
from run_frozen_recovery import GuardedProvider
from run_role_study import DeadlineProvider
from v28_rsi.core import V28Checkpoint, digest
from v28_rsi.judger_lenses import comparison_with_lens
from v28_rsi.terminal_sources import add_terminal_sources
from v28_rsi.trail_native import native_events, native_output_request, validate_native_output


ARMS = ('strong_fixed', 'fixed_meta', 'recursive')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def freeze(source, terminal_only=False):
    hashes = read(source / 'PREDICTIONS_FROZEN.json')
    args = read(source / 'protocol.json')['args']
    cases = []
    for row in read(source / 'cohort.json')['rows']:
        if row['dataset'] != 'trail':
            continue
        case = row['case_id']
        records = {}
        for arm in ARMS:
            path = source / 'trail' / case / (arm + '.json')
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != hashes[str(path.relative_to(source))]:
                raise ValueError(f'Frozen prediction changed: {case}/{arm}')
            records[arm] = json.loads(raw)
        decision = records['strong_fixed']['decision']
        if not decision or any(r['decision'] != decision or r.get('trail_native_error') != 'TypeError'
                               or r['logical_stage_calls'] != args['calls'] - 1 for r in records.values()):
            raise ValueError('Recovery requires identical decisions and the original unused compiler call')
        public, meta = load_public(row)
        if digest(public) != row['public_sha256']:
            raise ValueError('Frozen public input mismatch')
        events = native_events(public, meta)
        native_tokens = min(args['tokens'] - r['logical_stage_tokens'] for r in records.values())
        if native_tokens <= 0:
            raise ValueError('No original token headroom for native recovery')
        anchor = None
        for record in records['strong_fixed']['records']:
            if not record.get('stage', '').endswith(':original_v28_comparison'):
                continue
            request = record['request']
            payload = json.loads(request['messages'][1]['content'])
            raw = record.get('response')
            if classify(payload, raw, public['history']) == 'exact_other_request_excerpt_outside_selected_window':
                if terminal_only:
                    adapted, added = add_terminal_sources(request, public['history'])
                    if not added:
                        raise ValueError('Terminal probe must add an authentic omitted window')
                else:
                    adapted, added = comparison_with_lens(request, 'window_binding'), []
                anchor = {'original_request': request, 'original_response': raw,
                          'request': adapted, 'added_source_windows': added,
                          'old_contract_valid': False, 'token_limit': 250000}
                break
        if anchor is None:
            raise ValueError('Expected a recorded citation contract failure in every source case')
        cases.append({'row': row, 'meta': meta, 'events': events, 'decision': decision,
                      'original_arm_costs': {arm: {'calls': r['logical_stage_calls'], 'tokens': r['logical_stage_tokens']}
                                             for arm, r in records.items()},
                      'native': {'request': native_output_request(events, decision), 'token_limit': native_tokens},
                      'anchor': anchor})
    if len(cases) != 2:
        raise ValueError('Expected two frozen development traces')
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', required=True)
    parser.add_argument('--source', required=True)
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--terminal-only', action='store_true')
    args = parser.parse_args()
    source = HERE / 'studies' / args.source
    cases = freeze(source, args.terminal_only)
    out = HERE / 'studies' / args.run
    out.mkdir(exist_ok=False)
    files = [Path(__file__), HERE / 'audit_attribution_anchors.py', HERE / 'run_attribution.py',
             HERE / 'run_frozen_recovery.py', HERE / 'run_role_study.py',
             *[HERE / 'v28_rsi' / name for name in ('core.py', 'benchmarks.py', 'judger_lenses.py', 'trail_native.py', 'terminal_sources.py')],
             HERE.parent / 'upgrade_v2/runtime/http_provider.py']
    code = {}
    for f in files:
        relative = f.relative_to(HERE.parent)
        target = out / 'code_snapshot' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)
        code[str(relative)] = hashlib.sha256(f.read_bytes()).hexdigest()
    save(out / 'protocol.json', {'source': args.source, 'deadline': args.deadline.isoformat(), 'code': code,
        'physical_call_ceiling': 2 if args.terminal_only else 4, 'cohort': [c['row']['case_id'] for c in cases],
        'native': 'Skipped; previously recovered.' if args.terminal_only else 'One untouched reserved call per arm. Share exact compiler request per trace and charge each arm its complete logical cost.',
        'anchor': 'First chronological original v28 exact-outside-window response per frozen strong-fixed trace. Reuse its recorded response, no new original call. Test contract validity, not benchmark or RSI gains.',
        'changed_input': 'Append the exact 1800-character terminal source window where absent; keep all original content and system rules.' if args.terminal_only else 'Only the comparison instruction.'})
    save(out / 'FROZEN_INPUTS.json', cases)
    if args.prepare_only:
        print('TRAIL_PREFLIGHT', len(cases), 'cases', 'two' if args.terminal_only else 'four', 'calls at most', flush=True)
        return
    load_config()
    unknown = {r['request_hash'] for f in (HERE / 'studies').rglob('api.json')
               for r in read(f).get('receipts', []) if r['status'] in {'UNKNOWN', 'IN_FLIGHT'}}
    predictions = []
    for case in cases:
        row = case['row']
        result = {'case_id': row['case_id']}
        for name in (('anchor',) if args.terminal_only else ('native', 'anchor')):
            item = case[name]
            inner = provider(out / row['case_id'] / name, 1, item['token_limit'], timeout_seconds=120, max_output_tokens=6000)
            ap = DeadlineProvider(GuardedProvider(inner, unknown), args.deadline)
            trial = {'response': None}
            try:
                trial['response'] = ap.generate(item['request'])
            except Exception as exc:
                trial['error_type'] = type(exc).__name__
            trial.update(calls=inner.calls, tokens=inner.used_tokens, reserved_tokens=inner.unknown_reserved_tokens)
            result[name] = trial
        predictions.append(result)
        save(out / (row['case_id'] + '.json'), result)
    frozen = {r['case_id']: hashlib.sha256((out / (r['case_id'] + '.json')).read_bytes()).hexdigest() for r in predictions}
    save(out / 'PREDICTIONS_FROZEN.json', frozen)
    scores = []
    for case, result in zip(cases, predictions):
        trial = result['anchor']
        anchor = case['anchor']
        point_equal = None
        valid = False
        try:
            request = anchor['request'] if args.terminal_only else anchor['original_request']
            state = V28Checkpoint(case['row']['case_id'], request)
            new = state.validate_decision(trial['response'])
            valid = True
            point_equal = (new['agent'], new['step']) == (anchor['original_response']['agent'], anchor['original_response']['step'])
        except (ValueError, KeyError, TypeError):
            pass
        if args.terminal_only:
            scores.append({'case_id': result['case_id'], 'anchor_contract_valid': valid,
                           'anchor_point_preserved': point_equal, 'added_source_windows': anchor['added_source_windows']})
            continue
        native = validate_native_output(result['native']['response'], case['events'])
        score = score_frozen(case['row'], {'decision': case['decision'], 'trail_full': native}, case['meta'], trail_native=True)
        costs = {arm: {'calls': cost['calls'] + result['native']['calls'],
                      'tokens': cost['tokens'] + result['native']['tokens'],
                      'reserved_tokens': result['native']['reserved_tokens']}
                 for arm, cost in case['original_arm_costs'].items()}
        scores.append({'case_id': result['case_id'], 'anchor_contract_valid': valid, 'anchor_point_preserved': point_equal,
                       'native_metric_each_arm': score['trail_native'], 'logical_costs_after_native_recovery': costs})
    save(out / 'CONTRACT_PROBE_RESULTS.json', scores)
    print('TRAIL_CONTRACT_PROBE_COMPLETE', args.run, flush=True)


if __name__ == '__main__':
    main()
