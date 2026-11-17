"""All114 original-checkpoint comparison of permission completeness + follow-up."""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'tau2_unanswered_live_20261117'))
import coupled as C
from coupled import *
sys.path.insert(0, str(CODE.parent / 'tau2_permission_completeness_v2_20261117'))
import integration
import probe as impact_code
from types import SimpleNamespace
from contextlib import contextmanager
import argparse
import study_full as parent_study

CODE = Path(__file__).resolve().parent
IMPACT = ROOT / 'runs/tau2_permission_completeness114_impact_20261117_02'
PREFLIGHT = ROOT / 'runs/tau2_permission_coupling_preflight_20261117_01'
VARIANT = 'permission_and_followup'


@contextmanager
def candidate():
    with patch.object(C, 'correction', SimpleNamespace(active=lambda: integration.active(unanswered=True))):
        yield


def source_pins():
    paths = list(CODE.glob('*.py')) + list((ROOT / 'src/tau2_permission_completeness_v2_20261117').glob('*.py'))
    paths += [ROOT / 'src/tau2_unanswered_live_20261117/coupled.py',
              ROOT / 'src/tau2_unanswered_check_20261117/bounded_followup.py']
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def preflight(out):
    p, rows = parent_study.verify(BASE)
    impact_code.verify(IMPACT)
    impact = load(IMPACT / 'RESULT.json')
    assert impact['passed'] and impact['n'] == 114 and impact['model_calls'] == 0
    same = [x['index'] for x in impact['per_case'] if not x['variants'][VARIANT]['path_changed']]
    selected = sorted({same[0], same[len(same)//2], same[-1]})
    assert out == PREFLIGHT and not out.exists()
    out.mkdir(parents=True)
    save(out / 'PROTOCOL.json', dict(selected_indices=selected, code=source_pins(),
                                    impact_sha256=sha(IMPACT / 'RESULT.json'), new_model_calls=0,
                                    rule='First, middle and last unchanged native path by original order, independent of reward.'))
    original_bridge = C.CoupledBridge

    def no_live(*args, **kwargs):
        raise AssertionError('Preflight cannot dispatch any new request')

    def offline_bridge(*args, **kwargs):
        return original_bridge(*args, live_factory=no_live, **kwargs)

    checks = []
    with candidate(), ExitStack() as guard:
        for name in ('connect', 'connect_ex'):
            guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline preflight')))
        guard.enter_context(patch.object(C, 'CoupledBridge', offline_bridge))
        for index in selected:
            row, folder = rows[index], out / rows[index]['case']
            value = C.run_case(folder, row, p)
            assert value['status'] == 'scored' and value['new_calls'] == value['new_tokens'] == 0
            assert value['prefix_end'] is None and not value['unknown_reserved_tokens']
            proof = C.replay_case(folder, row)
            expected = impact['per_case'][index]['variants'][VARIANT]
            assert digest(proof['experience']) == expected['candidate_experience_sha256']
            checks.append(dict(index=index, case=row['case'], exact_replay=True, calls=value['calls'], reward=value['reward']))
    result = dict(passed=True, new_model_calls=0, cases=checks, code=source_pins(),
                  impact_sha256=sha(IMPACT / 'RESULT.json'), protocol_sha256=sha(out / 'PROTOCOL.json'))
    save(out / 'RESULT.json', result)
    print(json.dumps(result))


def prepare(out):
    original, rows = parent_study.verify(BASE)
    impact_code.verify(IMPACT)
    impact, preflight_result = load(IMPACT / 'RESULT.json'), load(PREFLIGHT / 'RESULT.json')
    assert preflight_result['passed'] and preflight_result['new_model_calls'] == 0
    assert preflight_result['code'] == source_pins()
    assert preflight_result['impact_sha256'] == sha(IMPACT / 'RESULT.json')
    assert out.is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True, exist_ok=False)
    changed = [row['index'] for row in impact['per_case'] if row['variants'][VARIANT]['path_changed']]
    p = dict(n=114, variant=VARIANT, code=source_pins(), changed_indices=changed,
             parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'), parent_pairs_sha256=sha(BASE / 'PAIRS.json'),
             impact_sha256=sha(IMPACT / 'RESULT.json'), preflight_sha256=sha(PREFLIGHT / 'RESULT.json'),
             model='deepseek-flash', thinking='disabled', temperature=0, max_output_tokens=2048, seed=300, max_steps=200, max_errors=10,
             role_call_caps=original['role_call_caps'], role_token_caps=original['role_token_caps'],
             max_native_calls=original['max_native_calls'], max_native_tokens=original['max_native_tokens'],
             max_new_calls=len(changed)*original['max_native_calls'], max_changed_per_batch=8,
             intervention='Same bounded unanswered-check correction plus per-permission observations in facts, revision and linked evidence graph. '
                          'Unknown SMS cannot make SMS+storage clear. No task IDs, hidden attribution or evaluator state in the candidate rule.',
             coupling='Exact original full-learning before-task state for each case. Reuse source model requests, responses and native state only until '
                      'first changed request/action; all later responses are live and cache is never reentered. Prefix logical cost deducted from all role/total caps.',
             selection='All114 fixed official tasks. Every path changed in label-independent offline probe must be evaluated; unchanged paths retain full native outcome/cost.',
             feedback='Candidate rule active for both native rollout and final feedback; no candidate feedback propagated across tasks. Hand-coded correction, not a new online RSI stream.',
             decision='Report all114 and all wins/losses. Positive net gain only retains a development candidate; negative/equal net gain is not an accuracy improvement. '
                      'Any useful combined result still requires component-removal and complete chronological online validation.',
             stop='No automatic retry. Any unknown, budget breach, transport/local/evaluator failure stops batch and preserves attempted case. '
                  'Never rerun a started case or unfinished batch.',
             limitations='Exposed public development cohort with known motivating failures. Conditional shared-prefix comparison, not independent replication '
                         'or unseen generalization. Not comparable to unshared95/95 cohort and not a SOTA claim.', actual_cost_cny=None)
    save(out / 'PROTOCOL.json', p)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    save(out / 'COMPLETED.json', [])
    print(json.dumps(dict(prepared=True, n=114, changed=changed, max_new_calls=p['max_new_calls'])))


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    assert source_pins() == p['code']
    assert sha(BASE / 'OFFLINE_AUDIT.json') == p['parent_audit_sha256'] and sha(BASE / 'PAIRS.json') == p['parent_pairs_sha256']
    assert sha(IMPACT / 'RESULT.json') == p['impact_sha256'] and sha(PREFLIGHT / 'RESULT.json') == p['preflight_sha256']
    impact_code.verify(IMPACT)
    _, rows = parent_study.verify(BASE)
    for row in rows:
        folder = BASE / row['case']
        for file, pin in load(folder / 'PAIR_FROZEN.json')['files'].items():
            assert sha(folder / file) == pin
    return p, rows


def summarize(out, p, rows, done, error):
    completed = {x['index']: x for x in done}
    details = []
    for row in rows:
        old = load(BASE / row['case'] / 'full_learning/CASE_SUMMARY.json')
        changed = row['index'] in p['changed_indices']
        new = completed.get(row['index']) if changed else old
        details.append(dict(index=row['index'], case=row['case'], changed=changed,
                            parent_reward=old['reward'], candidate_reward=new['reward'] if new else None,
                            scored=new is not None and new['status'] == 'scored',
                            calls=new['calls'] if new else None, tokens=new['tokens'] if new else None))
    scored = [x for x in details if x['scored']]
    wins = [x['case'] for x in scored if x['parent_reward'] != 1 and x['candidate_reward'] == 1]
    losses = [x['case'] for x in scored if x['parent_reward'] == 1 and x['candidate_reward'] != 1]
    result = dict(n=114, completed_changed=len(done), scheduled_changed=len(p['changed_indices']), error=error,
                  parent_solved=sum(x['parent_reward'] == 1 for x in details), candidate_solved=sum(x['candidate_reward'] == 1 for x in scored),
                  scored=len(scored), remaining_unknown=114-len(scored), paired=dict(wins=wins, losses=losses, ties=len(scored)-len(wins)-len(losses)),
                  candidate_logical_calls=sum(x['calls'] for x in scored), candidate_logical_tokens=sum(x['tokens'] for x in scored),
                  new_calls=sum(x['new_calls'] for x in done), new_tokens=sum(x['new_tokens'] for x in done),
                  unknown_reserved_tokens=sum(x['unknown_reserved_tokens'] for x in done), per_case=details,
                  actual_cost_cny=None, limitations=p['limitations'])
    save(out / 'SUMMARY.json', result)
    return result


def batch(out, limit):
    p, rows = verify(out)
    assert 0 < limit <= p['max_changed_per_batch'] and not (out / 'STOPPED.json').exists()
    for file in out.glob('BATCH_*_STARTED.json'):
        assert file.with_name(file.name.replace('_STARTED', '_DONE')).exists(), 'Observe existing handle; never restart'
    done = load(out / 'COMPLETED.json')
    assert [x['index'] for x in done] == p['changed_indices'][:len(done)]
    for item in done:
        for file, pin in load(out / item['case'] / 'CASE_FROZEN.json')['files'].items():
            assert sha(out / item['case'] / file) == pin
    todo = p['changed_indices'][len(done):len(done)+limit]
    assert todo
    configure_key()
    stem = 'BATCH_' + str(len(list(out.glob('BATCH_*_STARTED.json')))+1).zfill(3)
    with (out / (stem + '_STARTED.json')).open('x', encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(), indices=todo, protocol_sha256=sha(out / 'PROTOCOL.json')), stream)
    error = None
    try:
        with candidate():
            for index in todo:
                row, folder = rows[index], out / rows[index]['case']
                result = C.run_case(folder, row, p)
                done.append(result)
                save(out / 'COMPLETED.json', done)
                assert sum(x['new_calls'] for x in done) <= p['max_new_calls']
                if result['status'] != 'scored':
                    raise StopNativeCase('unscored_' + str(result['error_type']))
                proof = C.replay_case(folder, row)
                save(folder / 'EXACT_REPLAY_AUDIT.json', dict(passed=True, calls=proof['model_calls_replayed'], reward=proof['reward']))
                save(folder / 'CASE_FROZEN.json', dict(files={str(file.relative_to(folder)): sha(file) for file in folder.rglob('*') if file.is_file()}))
                summary = summarize(out, p, rows, done, None)
                print(json.dumps({key: value for key, value in summary.items() if key != 'per_case'}), flush=True)
    except StopNativeCase as exc:
        error = exc.kind
    except Exception as exc:
        error = type(exc).__name__
        save(out / (stem + '_ERROR.json'), dict(error_type=error, message=str(exc)[:400], traceback=traceback.format_exc()))
    finally:
        if error:
            save(out / 'STOPPED.json', dict(error=error, no_retry=True))
        save(out / 'COMPLETED.json', done)
        summary = summarize(out, p, rows, done, error)
        save(out / (stem + '_DONE.json'), dict(error=error, completed=len(done)))
        print(json.dumps({key: value for key, value in summary.items() if key != 'per_case'}), flush=True)


def audit(out):
    p, rows = verify(out)
    done, summary = load(out / 'COMPLETED.json'), load(out / 'SUMMARY.json')
    assert not summary['error'] and summary['scored'] == 114 and not summary['remaining_unknown'] and not summary['unknown_reserved_tokens']
    assert [x['index'] for x in done] == p['changed_indices']
    impact, proofs = load(IMPACT / 'RESULT.json'), []
    with candidate():
        for row in rows:
            if row['index'] in p['changed_indices']:
                folder = out / row['case']
                for file, pin in load(folder / 'CASE_FROZEN.json')['files'].items():
                    assert sha(folder / file) == pin
                result = C.replay_case(folder, row)
                value = load(folder / 'CASE_SUMMARY.json')
                calls, tokens = {r: 0 for r in p['role_call_caps']}, {r: 0 for r in p['role_call_caps']}
                dry = HTTPDiagnosisProvider(HTTPConfig(response_mode='native_message', max_output_tokens=2048))
                for item in load(folder / 'RESPONSE_SEQUENCE.json'):
                    req = load(ROOT / item['origin'] / 'REQUEST.json')
                    _, reservation = dry.prepare(req)
                    role = item['role']
                    assert tokens[role] + reservation <= p['role_token_caps'][role]
                    assert sum(tokens.values()) + reservation <= p['max_native_tokens']
                    calls[role] += 1
                    tokens[role] += item['tokens']
                    assert calls[role] <= p['role_call_caps'][role]
                assert sum(calls.values()) == value['calls'] <= p['max_native_calls'] and sum(tokens.values()) == value['tokens']
            else:
                folder = BASE / row['case'] / 'full_learning'
                safe = N.Task.model_validate(load(folder.parent / 'INFERENCE_TASK.json'))
                task = N.Task.model_validate(load(folder.parent / 'EVALUATOR_PRIVATE_TASK.json'))
                with integration.active(unanswered=True), ExitStack() as guard:
                    for name in ('connect', 'connect_ex'):
                        guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline audit')))
                    result = A.replay_branch(folder, safe, task, C.starting_stream(row), row['index'], True, policy_probe=True)
                assert digest(result['experience']) == impact['per_case'][row['index']]['variants'][VARIANT]['candidate_experience_sha256']
            assert result['reward'] == summary['per_case'][row['index']]['candidate_reward']
            proofs.append(dict(index=row['index'], case=row['case'], exact_replay=True, reward=result['reward'], calls=result['model_calls_replayed']))
            if len(proofs) % 16 == 0:
                print(json.dumps(dict(audited=len(proofs))), flush=True)
    report = dict(passed=True, n=114, protocol_sha256=sha(out / 'PROTOCOL.json'), summary_sha256=sha(out / 'SUMMARY.json'),
                  parent_audit_sha256=p['parent_audit_sha256'], candidate_paths_replayed=len(proofs), cases=proofs,
                  new_calls=summary['new_calls'], new_tokens=summary['new_tokens'], unknown=0, actual_cost_cny=None, limitations=p['limitations'])
    save(out / 'OFFLINE_AUDIT.json', report)
    save(ROOT / 'reports/TAU2_PERMISSION_COMPLETENESS114_LIVE_AUDIT_20261117.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'cases'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('preflight', 'prepare', 'batch', 'audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.phase == 'batch':
        batch(out, args.limit)
    else:
        {'preflight': preflight, 'prepare': prepare, 'audit': audit}[args.phase](out)
