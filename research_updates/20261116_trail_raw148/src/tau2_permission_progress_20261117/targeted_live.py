"""One predeclared regression case; a targeted repair test, not a cohort score."""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'tau2_permission_live_20261117'))
import study as S
from study import *
sys.path.insert(0, str(CODE))
import progress
from types import SimpleNamespace
import argparse

CODE = Path(__file__).resolve().parent
STOP = ROOT / 'runs/tau2_permission_completeness114_live_20261117_01'


def pins():
    result = S.source_pins()
    result.update({str(path.relative_to(ROOT)): sha(path) for path in CODE.glob('*.py')})
    return result


def prepare(out):
    p, rows = S.verify(STOP)
    proof = load(STOP / 'STOP_AUDIT.json')
    assert proof['passed'] and proof['stopped_case']['exact_budget_stop'] and not proof['unknown_api_requests']
    case = proof['stopped_case']['case']
    row = next(row for row in rows if row['case'] == case)
    assert out.is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True, exist_ok=False)
    plan = {key: p[key] for key in ('role_call_caps', 'role_token_caps', 'max_native_calls', 'max_native_tokens')}
    plan.update(n=1, case=case, index=row['index'], source=pins(), stop_audit_sha256=sha(STOP / 'STOP_AUDIT.json'),
                selection='The one known budget-loop regression. Explicitly targeted, not representative or a full114 score.',
                intervention='Track semantic per-permission state at a question and its answer. Suppress automatic reopening of unchanged partial evidence in both planner and pre-escalation selector; retain all actual facts and source timestamps.',
                comparison='Same original full-learning before-task checkpoint and original native budgets, seed300, deepseek-flash disabled thinking and2048 output. Exact original response prefix only until first source/request divergence.',
                retry=False, limitation='At most one new attempt of this changed algorithm. A success only proves recovery on this development regression; it does not validate the remaining13 tasks, a complete learning stream or component ablations.')
    save(out / 'PROTOCOL.json', plan)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    print(json.dumps(dict(prepared=True, targeted_case=case, max_new_calls=plan['max_native_calls'])))


def live(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256'] and pins() == p['source']
    assert sha(STOP / 'STOP_AUDIT.json') == p['stop_audit_sha256']
    _, rows = S.verify(STOP)
    row = rows[p['index']]
    assert row['case'] == p['case'] and not (out / 'STARTED.json').exists()
    configure_key()
    save(out / 'STARTED.json', dict(pid=os.getpid(), protocol_sha256=sha(out / 'PROTOCOL.json')))
    with patch.object(C, 'correction', SimpleNamespace(active=progress.active)):
        value = C.run_case(out / row['case'], row, p)
        save(out / 'SUMMARY.json', value)
        if value['status'] != 'scored':
            save(out / 'STOPPED.json', dict(error=value['error_type'], no_retry=True))
            print(json.dumps(value))
            return
        audited = C.replay_case(out / row['case'], row)
    report = dict(passed=True, n=1, case=row['case'], reward=value['reward'],
                  new_calls=value['new_calls'], new_tokens=value['new_tokens'], unknown=value['unknown_reserved_tokens'],
                  logical_calls=value['calls'], logical_tokens=value['tokens'],
                  exact_native_replay=audited['passed'], replayed_calls=audited['model_calls_replayed'],
                  summary_sha256=sha(out / 'SUMMARY.json'), protocol_sha256=sha(out / 'PROTOCOL.json'),
                  actual_cost_cny=None, limitation=p['limitation'])
    save(out / 'OFFLINE_AUDIT.json', report)
    save(ROOT / 'reports/TAU2_PERMISSION_PROGRESS_TARGETED_AUDIT_20261117.json', report)
    save(out / 'FROZEN.json', dict(files={str(path.relative_to(out)): sha(path) for path in out.rglob('*')
                                       if path.is_file() and path.name != 'FROZEN.json'}))
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'live'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else live)(args.out.resolve())
