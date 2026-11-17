"""All184 same-budget proposer source coverage, with immutable cached control."""
import sys
from pathlib import Path
RUN_CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(RUN_CODE.parent / 'who_proposal_context_20261117'))
from execution import *
sys.path.insert(0, str(RUN_CODE.parent / 'who_coverage_route_20261117'))
from study_coverage import parent_cache, install
from continue_full184 import complete_invalid
from v28_rsi.core import canonical
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import time
import traceback

PARENT = ROOT / 'runs/who_state_flow_full184_20261117_02'
PREVIEW = ROOT / 'runs/who_proposer_context_preview184_20261117_01'
INTEGRATION = ROOT / 'reports/WHO_PROPOSER_CONTEXT184_EXECUTION_PREFLIGHT_20261117.json'
ARMS = ('parent', 'context')
STAGES = ('before', 'judge', 'after')


def request_hash(rt, request):
    return digest(rt.HTTPDiagnosisProvider(HTTPConfig(max_output_tokens=2048)).prepare(request)[0])


def dispatch_mode(case, arm, stage, key, manifest):
    assert arm in ARMS and stage in STAGES
    original = manifest['parent_slots'].get(case + '/' + stage)
    if arm == 'parent' or case not in manifest['changed_cases']:
        assert key == original, 'Unchanged request must match frozen parent; no live fallback'
        return 'cache'
    if stage == 'before':
        assert key == manifest['proposal_hashes'][case], 'Proposal input changed after preparation'
    return 'cache' if key in manifest['parent_bank_hashes'] else 'permitted_candidate'


class BoundaryGate:
    def __init__(self, rt, inner, manifest):
        self.rt, self.inner, self.manifest = rt, inner, manifest
        self.seen = {}

    def generate(self, folder, request, output=2048):
        case, arm, stage = folder.parts[-3:]
        assert output == 2048
        key = request_hash(self.rt, request)
        mode = dispatch_mode(case, arm, stage, key, self.manifest)
        scope = case + '/' + arm
        prior = self.seen.setdefault(scope, [])
        assert len(prior) < 3 and stage == STAGES[len(prior)], 'Repeated or reordered source stage'
        prior.append(stage)
        if mode == 'cache':
            assert key in self.inner.bank or key in self.inner.invalid_bank
        return self.inner.generate(folder, request, output=output)

    def accounting(self, folder):
        return self.inner.accounting(folder)


def prepare(out):
    assert out.is_relative_to(ROOT / 'runs')
    preview, integration = load(PREVIEW / 'PREVIEW.json'), load(INTEGRATION)
    assert integration['passed'] and integration['preview_sha256'] == sha(PREVIEW / 'PREVIEW.json')
    for path, pin in {**preview['code'], **integration['code']}.items():
        assert sha(ROOT / path) == pin
    bank, entries, slots = parent_cache()
    rows = load(PARENT / 'COHORT.json')
    assert len(rows) == 184
    changed = [x['case'] for x in preview['cases'] if x['changed']]
    assert changed == integration['changed_candidate_requests'] and len(changed) == 182
    out.mkdir(parents=True, exist_ok=False)
    rt = build()
    manifest = dict(parent_slots=slots, parent_bank_hashes=sorted(bank), parent_entries=entries,
                    changed_cases=changed, proposal_hashes={})
    for row in rows:
        source, target = PARENT / 'cases' / row['case'], out / 'cases' / row['case']
        target.mkdir(parents=True)
        for name, key in (('PUBLIC.json', 'public_sha256'), ('SEED.json', 'seed_sha256')):
            assert sha(source / name) == row[key]
            (target / name).write_bytes((source / name).read_bytes())
        if not row['invalid_frozen_seed']:
            path = PREVIEW / 'requests' / row['case'] / 'REQUEST.json'
            old = next(x for x in preview['cases'] if x['case'] == row['case'])
            assert sha(path) == old['request_sha256']
            manifest['proposal_hashes'][row['case']] = request_hash(rt, load(path))
    save(out / 'COHORT.json', rows)
    save(out / 'CACHE_MANIFEST.json', manifest)
    for name in ('SEED_MANIFEST.json', 'HISTORICAL_UNKNOWN_HASHES.json'):
        (out / name).write_bytes((PARENT / name).read_bytes())
    code = {**load(PARENT / 'PROTOCOL.json')['code'], **preview['code'], **integration['code']}
    code.update({str(path.relative_to(ROOT)): sha(path) for path in RUN_CODE.glob('*.py')})
    # The cache loader and original source dispatcher are part of the inference boundary.
    for name in ('study_coverage.py', 'coverage_route.py'):
        path = RUN_CODE.parent / 'who_coverage_route_20261117' / name
        code[str(path.relative_to(ROOT))] = sha(path)
    scorer = Path(r'F:\projects\asi\datasets\Agents_Failure_Attribution\Automated_FA\evaluate.py')
    seed_p = load(ROOT / 'runs/who_structured_full184_20261116_01/PROTOCOL.json')
    assert sha(scorer) == seed_p['code']['evaluate.py']
    protocol = dict(n=184, arms=list(ARMS), code=code,
                    frozen_files={name: sha(out / name) for name in
                                  ('COHORT.json', 'CACHE_MANIFEST.json', 'SEED_MANIFEST.json', 'HISTORICAL_UNKNOWN_HASHES.json')},
                    parent_audit_sha256=sha(PARENT / 'OFFLINE_AUDIT.json'),
                    parent_prediction_sha256=sha(PARENT / 'PREDICTIONS.json'),
                    preview_sha256=sha(PREVIEW / 'PREVIEW.json'), integration_sha256=sha(INTEGRATION),
                    intervention='Only append prepared exact omitted original windows to proposal input. Original proposer prompt, '
                                 'seed, two-read route, Reader, final semantic/source-binding gates and model settings stay fixed. '
                                 'Downstream candidate-dependent requests are generated by the original algorithm; no label-conditioned selection.',
                    resource_match='Same three post-seed logical call slots, 200000 known-plus-reserved tokens per case-arm, 2048 output per call. '
                                   'Expanded proposal reservation capped at100000; both source code and original fields unchanged. '
                                   'Actual token usage may differ and must be reported, not described as identical compute.',
                    cache='All parent inputs/responses exactly replayed with full logical cost. Candidate requests reuse any exact COMPLETE body, '
                          'including completed invalid output as the same miss. Conditional response sharing, not independent stochastic replication.',
                    model='deepseek-flash', thinking='disabled', temperature=0, max_output_tokens=2048,
                    per_case_arm=dict(logical_slots=3, known_plus_reserved_tokens=200000), workers=4,
                    max_new_calls=len(changed)*3, max_new_tokens=len(changed)*200000,
                    order='Fixed original184 order, parent before context inside each case; batches of4 independent cases, no online learning.',
                    stop='First unknown, rejected, I/O or local error stops new dispatch; let already-sent requests finish. Never restart STARTED. '
                         'Completed unparseable JSON is a case miss, no repair or retry; all184 denominator retained.',
                    scorer=dict(path=str(scorer), sha256=sha(scorer)),
                    decision='Report all184 and every paired win/loss. A positive development net gain only supports retaining a candidate for further validation; '
                             'it does not establish stable SOTA or unseen generalization. No historical79 exact-reproduction or RSI claim.',
                    missing_seed='Original one completed-invalid seed remains unresolved in both arms. No new seed or invented incumbent.',
                    actual_cost_cny=None)
    save(out / 'PROTOCOL.json', protocol)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    save(out / 'PREFLIGHT.json', dict(passed=True, source=str(INTEGRATION), source_sha256=sha(INTEGRATION),
                                    original_executable_controls=183, changed_proposals=182, unchanged_candidate_paths=1, model_calls=0))
    print(json.dumps(dict(prepared=True, n=184, changed=182, max_new_calls=protocol['max_new_calls'], workers=4)))


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    for file, pin in p['code'].items():
        assert sha(ROOT / file) == pin, file
    for name, pin in p['frozen_files'].items():
        assert sha(out / name) == pin
    assert sha(PARENT / 'OFFLINE_AUDIT.json') == p['parent_audit_sha256']
    assert sha(PARENT / 'PREDICTIONS.json') == p['parent_prediction_sha256']
    assert sha(PREVIEW / 'PREVIEW.json') == p['preview_sha256'] and sha(INTEGRATION) == p['integration_sha256']
    assert sha(Path(p['scorer']['path'])) == p['scorer']['sha256']
    bank, entries, slots = parent_cache()
    manifest = load(out / 'CACHE_MANIFEST.json')
    assert entries == manifest['parent_entries'] and slots == manifest['parent_slots']
    assert sorted(bank) == manifest['parent_bank_hashes']
    rows = load(out / 'COHORT.json')
    rt = build()
    for row in rows:
        for name, key in (('PUBLIC.json', 'public_sha256'), ('SEED.json', 'seed_sha256')):
            assert sha(out / 'cases' / row['case'] / name) == row[key]
        if not row['invalid_frozen_seed']:
            assert request_hash(rt, load(PREVIEW / 'requests' / row['case'] / 'REQUEST.json')) == manifest['proposal_hashes'][row['case']]
    return p, rows, bank, manifest


def live(out):
    p, rows, bank, manifest = verify(out)
    assert load(out / 'PREFLIGHT.json')['passed'] and not (out / 'STARTED.json').exists()
    rt = build(load(out / 'HISTORICAL_UNKNOWN_HASHES.json'), max_calls=p['max_new_calls'], max_tokens=p['max_new_tokens'])
    configure()
    os.environ['DEEPSEEK_MODEL'] = 'deepseek-flash'
    with (out / 'STARTED.json').open('x', encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(), start=time.time(), protocol_sha256=sha(out / 'PROTOCOL.json')), stream)
    inner = rt.StrictGate(out)
    install(inner, bank)
    gate = BoundaryGate(rt, inner, manifest)
    predictions, error = {}, None

    def execute(row):
        folder = out / 'cases' / row['case']
        public, seed = load(folder / 'PUBLIC.json'), load(folder / 'SEED.json')
        result = {}
        for arm in ARMS:
            budget = CaseBudget(rt, gate)
            if row['invalid_frozen_seed']:
                value = dict(case=row['case'], decision=None, status='frozen_invalid_seed', valid=True, charges=[])
            else:
                try:
                    value = solve_context(folder / arm, row, public, seed, budget, arm == 'context')
                    value.update(valid=True, charges=budget.charges)
                except Exception as exc:
                    last = budget.charges[-1]['stage'] if budget.charges else None
                    invalid = bool(last and complete_invalid(folder / arm / last))
                    value = dict(case=row['case'], decision=None, status='completed_invalid' if invalid else 'execution_failed',
                                 valid=False, error_type=type(exc).__name__, charges=budget.charges)
                    if not invalid:
                        inner.stop = True
                        save(folder / arm / 'LOCAL_ERROR.json', dict(error=type(exc).__name__, traceback=traceback.format_exc()))
            save(folder / arm / 'PREDICTION.json', value)
            result[arm] = value
            if inner.stop:
                break
        save(folder / 'PREDICTIONS.json', result)
        return result

    try:
        with ThreadPoolExecutor(max_workers=p['workers']) as pool:
            for first in range(0, len(rows), p['workers']):
                if inner.stop:
                    break
                group = rows[first:first+p['workers']]
                futures = [pool.submit(execute, row) for row in group]
                for row, future in zip(group, futures, strict=True):
                    predictions[row['case']] = future.result()
                progress = dict(processed=len(predictions), scheduled=184, new_calls=inner.calls, new_tokens=inner.tokens, stopped=inner.stop)
                save(out / 'PROGRESS.json', progress)
                if len(predictions) % 16 == 0 or len(predictions) == 184:
                    print(json.dumps(progress), flush=True)
    except Exception as exc:
        inner.stop, error = True, type(exc).__name__
        save(out / 'LOCAL_ERROR.json', dict(error=error, traceback=traceback.format_exc()))
    finally:
        save(out / 'PREDICTIONS.json', predictions)
        save(out / 'FROZEN.json', {name: sha(out / name) for name in ('PROTOCOL.json', 'PREDICTIONS.json', 'SEED_MANIFEST.json')})
        summary = dict(processed=len(predictions), scheduled=184, new_calls=inner.calls, new_tokens=inner.tokens,
                       unknown_reserved_tokens=inner.reserved, stopped=inner.stop, error=error, actual_cost_cny=None)
        save(out / 'SUMMARY.json', summary)
        save(out / 'DONE.json', summary)
        print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'live'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else live)(args.out.resolve())
