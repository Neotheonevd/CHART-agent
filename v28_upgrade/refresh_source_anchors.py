"""Freeze an explicit source-tail adapter, then optionally recompare with v28.

The original study is read-only. Every selected case remains in the denominator.
Preparation never loads credentials or instantiates a paid provider. New source
coverage and a new baseline draw are not RSI or historical metric reproduction.
"""
import argparse
import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path

from run_attribution import HERE, load_config, provider, save
from run_frozen_recovery import GuardedProvider
from run_role_study import DeadlineProvider
from v28_rsi.benchmarks import load_public
from v28_rsi.core import V28Checkpoint, digest
from v28_rsi.terminal_sources import add_terminal_sources


MAX_TOKENS = 200000


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def study_path(name):
    path = (HERE / 'studies' / name).resolve()
    if path.parent != (HERE / 'studies').resolve():
        raise ValueError('Use a direct study name inside this project')
    return path


def select_rows(cohort, datasets, n, offset):
    rows = []
    for dataset in datasets:
        chosen = [row for row in cohort['rows'] if row['dataset'] == dataset][offset:offset+n]
        if len(chosen) != n:
            raise ValueError('Requested fixed cohort exceeds the frozen source population')
        rows.extend(copy.deepcopy(chosen))
    return rows


def freeze_copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def prepare_case(row, source, out):
    from audit_source_provenance import validate_source

    src = source / row['dataset'] / row['case_id']
    folder = out / row['dataset'] / row['case_id']
    folder.mkdir(parents=True)
    public, metadata = load_public(row)
    audit = validate_source(row, src, source, public, metadata)
    save(folder / 'provenance.json', audit)
    save(folder / 'public.json', public)
    save(folder / 'metadata.json', metadata)
    for old, new in (('legacy.json','old_legacy.json'), ('checkpoint.json','old_checkpoint.json')):
        if (src / old).is_file():
            freeze_copy(src / old, folder / new)
    if not audit['immutable_source_chain_valid']:
        plan = {'case_id':row['case_id'], 'dataset':row['dataset'],
                'immutable_source_chain_valid':False, 'needs_new_comparison':False,
                'blocked':True, 'reason':'Original immutable source chain failed validation',
                'added_source_windows':[]}
        save(folder / 'refresh_plan.json', plan)
        return plan

    old_request = read(folder / 'old_checkpoint.json')
    old_legacy = read(folder / 'old_legacy.json')
    request, added = add_terminal_sources(copy.deepcopy(old_request), public['history'])
    # This is a NEW checkpoint request. Original cards/windows are never replaced.
    save(folder / 'checkpoint.json', request)
    old_records = old_legacy.get('records', [])
    old_request_matches = bool(old_records and old_records[0].get('request') == request)
    reuse = bool(audit['source_anchor_valid'] and not added and old_request_matches)
    plan = {'case_id':row['case_id'], 'dataset':row['dataset'],
        'immutable_source_chain_valid':True, 'blocked':False,
        'old_source_anchor_valid':bool(audit['source_anchor_valid']),
        'old_checkpoint_sha256':sha(folder / 'old_checkpoint.json'),
        'old_legacy_sha256':sha(folder / 'old_legacy.json'),
        'checkpoint_sha256':sha(folder / 'checkpoint.json'),
        'public_sha256':digest(public), 'metadata_sha256':digest(metadata),
        'old_records_match_new_request':old_request_matches,
        'needs_new_comparison':not reuse, 'added_source_windows':added,
        'reason':'Reuse a strictly anchored unchanged historical comparison' if reuse else
                 'New original-v28 comparison required after source coverage or initial-anchor failure'}
    save(folder / 'refresh_plan.json', plan)
    return plan


def freeze_inputs(out):
    files = [path for path in out.rglob('*') if path.is_file()]
    manifest = {str(path.relative_to(out)):sha(path) for path in files}
    save(out / 'INPUTS_FROZEN.json', manifest)
    return manifest


def verify_inputs(out, manifest):
    for relative, expected in manifest.items():
        path = (out / relative).resolve()
        if not path.is_relative_to(out) or sha(path) != expected:
            raise ValueError('A frozen input changed: '+relative)


def known_unknowns():
    return {receipt['request_hash'] for path in (HERE / 'studies').rglob('api.json')
            for receipt in read(path).get('receipts', [])
            if receipt['status'] in {'UNKNOWN','IN_FLIGHT'}}


def compare_case(row, plan, out, args, unknown):
    folder = out / row['dataset'] / row['case_id']
    old = read(folder / 'old_legacy.json') if (folder / 'old_legacy.json').exists() else {}
    result = {'case_id':row['case_id'], 'mode':'source_anchor_refresh', 'decision':None,
        'raw_decision':None, 'source_anchor_valid':False, 'records':[], 'calls':0,
        'new_calls':0, 'new_tokens':0, 'unknown_reserved_tokens':0,
        'reused_historical_comparison':False, 'old_legacy_sha256':plan.get('old_legacy_sha256'),
        'scope':'New common source-coverage baseline, not an RSI result or a redefinition of historical v28 metrics.'}
    if plan['blocked']:
        result['preparation_error'] = plan['reason']
        save(folder / 'legacy.json', result)
        return result
    request = read(folder / 'checkpoint.json')
    if not plan['needs_new_comparison']:
        # Preserve the real old request/response tape, explicitly by reference.
        result.update(decision=copy.deepcopy(old['decision']), raw_decision=copy.deepcopy(old['decision']),
            source_anchor_valid=True, records=copy.deepcopy(old['records']),
            reused_historical_comparison=True, historical_calls_referenced=old.get('calls'),
            records_scope='Exact historical comparison tape; zero new dispatches')
    else:
        record = {'stage':'original_v28_comparison', 'request':copy.deepcopy(request),
                  'request_hash':digest(request), 'new_comparison':True}
        result['records'].append(record)
        if datetime.now(args.deadline.tzinfo) >= args.deadline:
            record.update(not_dispatched=True, error_type='BatchDeadline')
            result['comparison_error'] = 'BatchDeadline'
        else:
            actual = provider(folder / 'comparison', 1, args.tokens, timeout_seconds=120, max_output_tokens=4096)
            guarded = DeadlineProvider(GuardedProvider(actual, unknown), args.deadline)
            try:
                raw = guarded.generate(request)
                record['response'] = copy.deepcopy(raw)
                result['raw_decision'] = copy.deepcopy(raw)
                try:
                    result['decision'] = V28Checkpoint(row['case_id'], request).validate_decision(raw)
                except (ValueError,KeyError,TypeError) as exc:
                    result['validation_error'] = {'type':type(exc).__name__, 'message':str(exc)[:800]}
                else:
                    result['source_anchor_valid'] = True
            except Exception as exc:
                # Never retry a complete malformed output or an UNKNOWN result.
                record['error_type'] = type(exc).__name__
                record['not_dispatched'] = actual.calls == 0
                result['comparison_error'] = type(exc).__name__
            result.update(calls=actual.calls, new_calls=actual.calls, new_tokens=actual.used_tokens,
                          unknown_reserved_tokens=actual.unknown_reserved_tokens)
    if result['records'][0]['request'] != request:
        raise ValueError('New source legacy tape is not bound to its checkpoint')
    save(folder / 'legacy.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', default='v28_dev_02')
    parser.add_argument('--run', default='source_anchored_34')
    parser.add_argument('--datasets', nargs='+', choices=('who','pro','trail'), default=['who','pro','trail'])
    parser.add_argument('--n', type=int, default=2)
    parser.add_argument('--offset', type=int, default=4)
    parser.add_argument('--deadline', type=datetime.fromisoformat, required=True)
    parser.add_argument('--tokens', type=int, default=MAX_TOKENS)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if (args.deadline.tzinfo is None or args.n < 1 or args.offset < 0
            or not 1 <= args.tokens <= MAX_TOKENS or len(set(args.datasets)) != len(args.datasets)):
        raise ValueError('Use a timezone-aware deadline, distinct datasets, and positive bounded budgets')
    source, out = study_path(args.source), study_path(args.run)
    if not (source / 'PREDICTIONS_FROZEN.json').is_file() or (source / 'INVALID_RUN.json').exists():
        raise ValueError('A valid frozen source prediction set is required')
    cohort = read(source / 'cohort.json')
    rows = select_rows(cohort, args.datasets, args.n, args.offset)
    out.mkdir(exist_ok=False)
    save(out / 'cohort.json', dict(cohort, rows=rows,
        selection='Original frozen source order, dataset slice only; no scores, labels or eventual outcomes used.',
        source_coverage_refresh=True))
    plans = [prepare_case(row, source, out) for row in rows]
    code_files = list((HERE / 'v28_rsi').rglob('*.py')) + [Path(__file__), HERE / 'audit_source_provenance.py',
        HERE / 'run_attribution.py', HERE / 'run_frozen_recovery.py', HERE / 'run_role_study.py',
        HERE.parent / 'upgrade_v2/runtime/http_provider.py']
    code = {}
    for path in code_files:
        relative = path.relative_to(HERE.parent)
        target = out / 'code_snapshot' / relative
        freeze_copy(path, target)
        code[str(relative)] = sha(target)
    save(out / 'protocol.json', {'args':dict(vars(args), deadline=args.deadline.isoformat()), 'code':code,
        'source':str(source), 'source_manifest_sha256':sha(source / 'PREDICTIONS_FROZEN.json'),
        'source_cohort_sha256':sha(source / 'cohort.json'), 'selected_cases':len(rows),
        'budget':{'per_case_calls':1,'per_case_tokens':args.tokens,'total_new_call_ceiling':len(rows)},
        'selection':'All selected cases fixed before any new API; provenance and comparison failures remain in the denominator.',
        'adapter':'Append only actual missing raw-source tails with existing add_terminal_sources on a copy of the old legacy request. Preserve old checkpoint and legacy bytes separately. No old event/card/evidence or old prediction is rewritten.',
        'reuse':'Reuse only when the original immutable chain and strict initial quote are valid, no tail was added, and the historical first request equals the new checkpoint. A historical source_anchor_valid=false always requires a new comparison.',
        'comparison':'At most one paid standard-HTTP comparison under the original v28 policy for each required case. Strict quote validation; invalid raw outputs retained separately with decision=null. No quote repair or automatic retry.',
        'scope':'This is an explicit new source-coverage adapter and shared baseline. Tail additions and new baseline sampling are not RSI, new method utility, or a redefinition/reproduction of historical v28 benchmark metrics.'})
    save(out / 'REFRESH_PREFLIGHT.json', {'cases':plans, 'selected_case_denominator':len(rows),
        'requires_new_comparison':sum(plan['needs_new_comparison'] for plan in plans),
        'blocked_source_chains':sum(plan['blocked'] for plan in plans), 'new_model_calls':0})
    manifest = freeze_inputs(out)
    print('SOURCE_ANCHOR_PREFLIGHT', len(rows), 'cases', sum(p['needs_new_comparison'] for p in plans),
          'new comparisons required', sum(p['blocked'] for p in plans), 'blocked', flush=True)
    if args.prepare_only:
        return
    verify_inputs(out, manifest)
    for relative, expected in code.items():
        if sha(HERE.parent / relative) != expected:
            raise ValueError('Runtime changed after the source adapter was frozen')
    load_config()
    unknown = known_unknowns()
    results = [compare_case(row, plan, out, args, unknown) for row,plan in zip(rows,plans)]
    save(out / 'REFRESH_RESULTS.json', {'selected_case_denominator':len(rows),
        'strictly_anchored':sum(r['source_anchor_valid'] for r in results),
        'reused':sum(r['reused_historical_comparison'] for r in results),
        'new_calls':sum(r['new_calls'] for r in results), 'new_tokens':sum(r['new_tokens'] for r in results),
        'unknown_reserved_tokens':sum(r['unknown_reserved_tokens'] for r in results),
        'rows':[{'dataset':row['dataset'],'case_id':row['case_id'],
                 'strict_anchor_valid':r['source_anchor_valid'],'new_calls':r['new_calls']} for row,r in zip(rows,results)],
        'scope':'Source-interface baseline refresh only. No attribution gold or score file opened; all failures retained.'})
    predictions = {str((out / row['dataset'] / row['case_id'] / 'legacy.json').relative_to(out)):
                   sha(out / row['dataset'] / row['case_id'] / 'legacy.json') for row in rows}
    save(out / 'PREDICTIONS_FROZEN.json', predictions)
    print('SOURCE_ANCHOR_REFRESH_COMPLETE', args.run, flush=True)


if __name__ == '__main__':
    main()
