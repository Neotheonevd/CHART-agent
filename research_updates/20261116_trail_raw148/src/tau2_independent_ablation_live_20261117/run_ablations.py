"""All-task independent removals with explicit native-score/cap-stop outcomes."""
import sys
import inspect
from pathlib import Path
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_independent_ablation_20261117'))
import probe_ablations as AB
from probe_ablations import *
sys.path.insert(0, str(Path(__file__).resolve().parent))
from capped_audit import audit_capped

OWN = Path(__file__).resolve().parent
PROBE = ROOT / 'runs/tau2_independent_ablation114_probe_20261117_01'


def live_code():
    files = [OWN / name for name in ('run_ablations.py', 'capped_audit.py')]
    return {**AB.source_pins(), **{str(path.relative_to(ROOT)): sha(path) for path in files}}


def reference_folder(row):
    value = load(AB.PARENT / 'SUMMARY.json')['per_case'][row['index']]
    assert value['case'] == row['case'] and value['status'] == 'scored'
    return ROOT / value['reference']


def runner(variant, bridge=OStudy.ReferenceBridge):
    source = inspect.getsource(C.run_case)
    replacements = {
        "parent = BASE / row['case'] / 'full_learning'": 'parent = reference_folder(row)',
        "parent.parent / 'INFERENCE_TASK.json'": "BASE / row['case'] / 'INFERENCE_TASK.json'",
        "parent.parent / 'EVALUATOR_PRIVATE_TASK.json'": "BASE / row['case'] / 'EVALUATOR_PRIVATE_TASK.json'",
    }
    for before, after in replacements.items():
        assert source.count(before) == 1
        source = source.replace(before, after)
    scope = {**vars(C), 'reference_folder': reference_folder, 'CoupledBridge': bridge,
             'correction': SimpleNamespace(active=lambda: V.active(variant))}
    exec(compile(source, str(Path(__file__).resolve()), 'exec'), scope)
    return scope['run_case']


def replay_case(folder, row, variant):
    with patch.object(C, 'correction', SimpleNamespace(active=lambda: V.active(variant))):
        return C.replay_case(folder, row)


def prepare(out):
    parent, rows, _ = AB.verify(PROBE)
    impact = load(PROBE / 'RESULT.json')
    assert impact['passed'] and load(PROBE / 'DONE.json')['result_sha256'] == sha(PROBE / 'RESULT.json')
    fixture = load(ROOT / 'reports/TAU2_ABLATION_CAP_AUDITOR_PREFLIGHT_20261117.json')
    assert fixture['result']['passed'] and fixture['result']['exact_budget_stop']
    assert fixture['code_sha256'] == sha(OWN / 'capped_audit.py')
    jobs = [dict(index=row['index'], case=row['case'], variant=variant)
            for row in impact['per_case'] for variant in VARIANTS if row['variants'][variant]['needs_live']]
    assert not any(job['variant'] in ('full', 'no_permission_action') for job in jobs)
    assert out.is_relative_to(ROOT / 'runs') and not out.exists()
    p = {key: parent[key] for key in ('role_call_caps', 'role_token_caps', 'max_native_calls', 'max_native_tokens')}
    p.update(n=114, variants=list(VARIANTS), code=live_code(), jobs=jobs, probe_sha256=sha(PROBE / 'RESULT.json'),
             cap_preflight_sha256=sha(ROOT / 'reports/TAU2_ABLATION_CAP_AUDITOR_PREFLIGHT_20261117.json'),
             max_new_calls=len(jobs)*p['max_native_calls'], max_jobs_per_batch=8,
             model='deepseek-flash', thinking='disabled', temperature=0, max_output_tokens=2048,
             seed=300, max_steps=200, max_errors=10, retry=False,
             reference='Latest full114 candidate native path until first different request/action. Prefix logical resource use is subtracted from all caps; no reentry to cache.',
             primary='Completed official native success within the original resource cap, denominator114 for every arm. A verified local resource stop is not completed success.',
             native_scoring='Keep official ALL null for cap-exhausted nonterminal paths; report native-scored coverage and environment-only diagnostic separately. Never fill a fake native score.',
             cap_policy='A role_call_budget or role_token_budget stop with zero unknown requests may end this case and continue the fixed independent next case ONLY after complete native replay reproduces every request/action and the exact local cap. Never restart or retry that case. Any other error or unknown request stops the study.',
             scope=parent['independent_removal'], parser_contract=parent['parser_contract'],
             checkpoint=parent['checkpoint'], limitations=parent['limitations'], distinction=parent['distinction'],
             actual_cost_cny=None)
    out.mkdir(parents=True)
    save(out / 'PROTOCOL.json', p)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    save(out / 'COMPLETED.json', [])
    summarize(out, p, [], None)
    print(json.dumps(dict(prepared=True, jobs=jobs, max_new_calls=p['max_new_calls'])))


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256'] and p['code'] == live_code()
    _, rows, _ = AB.verify(PROBE)
    assert sha(PROBE / 'RESULT.json') == p['probe_sha256'] == load(PROBE / 'DONE.json')['result_sha256']
    assert sha(ROOT / 'reports/TAU2_ABLATION_CAP_AUDITOR_PREFLIGHT_20261117.json') == p['cap_preflight_sha256']
    return p, rows


def preflight(out):
    p, rows = verify(out)
    proof = load(PROBE / 'RESULT.json')['per_case']
    folder = out / 'PREFLIGHT'
    assert not folder.exists()
    save(folder / 'STARTED.json', dict(code=live_code(), new_calls=0))

    def blocked(*args, **kwargs):
        raise AssertionError('No API in native ablation coupling preflight')

    def bridge(*args, **kwargs):
        return OStudy.ReferenceBridge(*args, live_factory=blocked, **kwargs)

    records = []
    with ExitStack() as guard:
        for name in ('connect', 'connect_ex'):
            guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline ablation preflight')))
        for variant in VARIANTS:
            eligible = [row for row in proof if row['variants'][variant]['selected'] is not None
                        and row['variants'][variant]['selected']['reference'] == str(reference_folder(rows[row['index']]).relative_to(ROOT))]
            # First/last by order includes relevant late policy state without using rewards.
            indices = sorted({eligible[0]['index'], eligible[-1]['index']})
            run = runner(variant, bridge)
            for index in indices:
                row, target = rows[index], folder / variant / rows[index]['case']
                value = run(target, row, p)
                assert value['status'] == 'scored' and value['new_calls'] == value['new_tokens'] == 0 and value['prefix_end'] is None
                replayed = replay_case(target, row, variant)
                assert digest(replayed['experience']) == proof[index]['variants'][variant]['selected']['experience_sha256']
                records.append(dict(variant=variant, index=index, exact_replay=True, calls=replayed['model_calls_replayed']))
    save(folder / 'RESULT.json', dict(passed=True, new_calls=0, code=live_code(), cases=records))
    print(json.dumps(dict(preflight_passed=True, n=len(records), new_calls=0)))


def summarize(out, p, done, error):
    lookup = {(x['index'], x['variant']): x for x in done}
    impact = load(PROBE / 'RESULT.json')['per_case']
    groups = {}
    for variant in VARIANTS:
        records = []
        for row in impact:
            selected = row['variants'][variant]['selected']
            value = lookup.get((row['index'], variant))
            if selected:
                status, reward, calls, tokens = 'native_scored', selected['reward'], selected['calls'], selected['tokens']
                reference = selected['reference']
            elif value:
                status, reward, calls, tokens = value['task_outcome'], value['reward'], value['calls'], value['tokens']
                reference = str((out / variant / row['case']).relative_to(ROOT))
            else:
                status, reward, calls, tokens, reference = 'not_attempted', None, None, None, None
            records.append(dict(index=row['index'], case=row['case'], status=status, official_ALL_reward=reward,
                                completed_success=status == 'native_scored' and reward == 1,
                                logical_calls=calls, logical_tokens=tokens, reference=reference, exact_historical=selected is not None))
        known = [x for x in records if x['status'] in ('native_scored', 'budget_exhausted')]
        groups[variant] = dict(n=114, resolved_outcomes=len(known), native_scored=sum(x['status'] == 'native_scored' for x in records),
                               cap_failures=sum(x['status'] == 'budget_exhausted' for x in records),
                               completed_successes=sum(x['completed_success'] for x in records), remaining_unknown=114-len(known),
                               losses_vs_full=[x['case'] for x in known if not x['completed_success']],
                               logical_calls=sum(x['logical_calls'] for x in records if x['logical_calls'] is not None),
                               logical_tokens=sum(x['logical_tokens'] for x in records if x['logical_tokens'] is not None),
                               per_case=records)
    result = dict(n=114, variants=groups, attempted_live=len(done), scheduled_live=len(p['jobs']), error=error,
                  new_calls=sum(x['new_calls'] for x in done), new_tokens=sum(x['new_tokens'] for x in done),
                  unknown_reserved_tokens=sum(x['unknown_reserved_tokens'] for x in done), actual_cost_cny=None,
                  independent_online_stream=False, native_score_caveat=p['native_scoring'])
    save(out / 'SUMMARY.json', result)
    return result


def compact(result):
    return {**{k: v for k, v in result.items() if k != 'variants'},
            'variants': {key: {k: v for k, v in value.items() if k != 'per_case'} for key, value in result['variants'].items()}}


def batch(out, limit):
    p, rows = verify(out)
    assert 0 < limit <= p['max_jobs_per_batch'] and not (out / 'STOPPED.json').exists()
    preflight_result = load(out / 'PREFLIGHT/RESULT.json')
    assert preflight_result['passed'] and preflight_result['new_calls'] == 0 and preflight_result['code'] == live_code()
    for file in out.glob('BATCH_*_STARTED.json'):
        assert file.with_name(file.name.replace('_STARTED', '_DONE')).exists()
    done = load(out / 'COMPLETED.json')
    assert [{k: x[k] for k in ('index', 'case', 'variant')} for x in done] == p['jobs'][:len(done)]
    for value in done:
        sealed(out / value['variant'] / value['case'], 'CASE_FROZEN.json')
    todo = p['jobs'][len(done):len(done)+limit]
    assert todo
    configure_key()
    stem = 'BATCH_' + str(len(list(out.glob('BATCH_*_STARTED.json')))+1).zfill(3)
    with (out / (stem + '_STARTED.json')).open('x', encoding='utf-8') as handle:
        json.dump(dict(pid=os.getpid(), jobs=todo, protocol_sha256=sha(out / 'PROTOCOL.json')), handle)
    error = None
    try:
        for job in todo:
            row, variant = rows[job['index']], job['variant']
            folder = out / variant / row['case']
            value = runner(variant)(folder, row, p)
            value.update(variant=variant, task_outcome='unresolved')
            done.append(value)
            save(out / 'COMPLETED.json', done)
            assert sum(x['new_calls'] for x in done) <= p['max_new_calls']
            if value['status'] == 'scored':
                proof = replay_case(folder, row, variant)
                logical_budget(folder, p)
                save(folder / 'EXACT_REPLAY_AUDIT.json', dict(passed=True, calls=proof['model_calls_replayed'], reward=proof['reward']))
                value['task_outcome'] = 'native_scored'
            elif value['status'] == 'transport_stopped' and value['error_type'] in ('role_call_budget', 'role_token_budget') and not value['unknown_reserved_tokens']:
                proof = audit_capped(folder, row, p, lambda: V.active(variant))
                assert proof['passed'] and proof['exact_budget_stop'] and proof['official_completed_ALL_score'] is None
                save(folder / 'CAPPED_REPLAY_AUDIT.json', proof)
                value['task_outcome'] = 'budget_exhausted'
            else:
                raise StopNativeCase('unresolved_' + str(value['error_type']))
            save(folder / 'ARM_OUTCOME.json', dict(variant=variant, task_outcome=value['task_outcome'],
                 official_ALL_reward=value['reward'], completed_success=value['status'] == 'scored' and value['reward'] == 1))
            save(folder / 'CASE_FROZEN.json', dict(files={str(f.relative_to(folder)): sha(f) for f in folder.rglob('*') if f.is_file()}))
            save(out / 'COMPLETED.json', done)
            print(json.dumps(compact(summarize(out, p, done, None))), flush=True)
    except StopNativeCase as exc:
        error = exc.kind
    except Exception as exc:
        error = type(exc).__name__
        save(out / (stem + '_ERROR.json'), dict(error=error, traceback=traceback.format_exc()))
    finally:
        if error:
            save(out / 'STOPPED.json', dict(error=error, no_retry=True))
        save(out / 'COMPLETED.json', done)
        save(out / (stem + '_DONE.json'), dict(error=error, attempted_live=len(done)))
        print(json.dumps(compact(summarize(out, p, done, error))), flush=True)


def audit(out):
    p, rows = verify(out)
    summary, impact = load(out / 'SUMMARY.json'), load(PROBE / 'RESULT.json')['per_case']
    assert not summary['error'] and not summary['unknown_reserved_tokens']
    assert summary['attempted_live'] == len(p['jobs'])
    assert all(group['resolved_outcomes'] == 114 for group in summary['variants'].values())
    done = {(x['index'], x['variant']): x for x in load(out / 'COMPLETED.json')}
    checks = []
    for row in rows:
        for variant in VARIANTS:
            selected = impact[row['index']]['variants'][variant]['selected']
            reported = summary['variants'][variant]['per_case'][row['index']]
            if selected:
                folder = ROOT / selected['reference']
                proof = AB.replay_reference(folder, row, variant)
                assert digest(proof['experience']) == selected['experience_sha256']
                budget = logical_budget(folder, p)
                reward = proof['reward']
            else:
                folder = out / variant / row['case']
                sealed(folder, 'CASE_FROZEN.json')
                value = done[(row['index'], variant)]
                if value['task_outcome'] == 'native_scored':
                    proof = replay_case(folder, row, variant)
                    budget, reward = logical_budget(folder, p), proof['reward']
                else:
                    proof = audit_capped(folder, row, p, lambda: V.active(variant))
                    assert proof == load(folder / 'CAPPED_REPLAY_AUDIT.json')
                    budget, reward = {key: proof[key] for key in ('calls', 'tokens')}, None
            assert reward == reported['official_ALL_reward']
            assert budget['calls'] == reported['logical_calls'] and budget['tokens'] == reported['logical_tokens']
            checks.append(dict(index=row['index'], case=row['case'], variant=variant, exact_replay=True,
                               status=reported['status'], official_ALL_reward=reward, **budget))
        if (row['index'] + 1) % 16 == 0 or row['index'] == 113:
            print(json.dumps(dict(audited_tasks=row['index']+1, audited_arm_paths=len(checks))), flush=True)
    report = dict(passed=True, n=114, arms=len(VARIANTS), native_paths_or_exact_cap_stops=len(checks),
                  variants={k: {key: value for key, value in group.items() if key != 'per_case'} for k, group in summary['variants'].items()},
                  new_calls=summary['new_calls'], new_tokens=summary['new_tokens'], unknown=0,
                  protocol_sha256=sha(out / 'PROTOCOL.json'), summary_sha256=sha(out / 'SUMMARY.json'),
                  probe_sha256=p['probe_sha256'], per_case=checks, actual_cost_cny=None,
                  independent_online_stream=False, scope=p['scope'], native_score_caveat=p['native_scoring'], distinction=p['distinction'])
    save(out / 'OFFLINE_AUDIT.json', report)
    save(out / 'STUDY_FROZEN.json', dict(files={str(f.relative_to(out)): sha(f) for f in out.rglob('*') if f.is_file()}))
    save(ROOT / 'reports/TAU2_INDEPENDENT_ABLATION114_AUDIT_20261117.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_case'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'preflight', 'batch', 'audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    {'prepare': prepare, 'preflight': preflight, 'batch': lambda out: batch(out, args.limit),
     'audit': audit}[args.phase](args.out.resolve())
