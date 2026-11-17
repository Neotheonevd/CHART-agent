"""Uniform progress-aware permission policy on every original task checkpoint.

Reference order is fixed before replay and independent of reward. A historical
path is reusable only after the complete candidate native algorithm reproduces
its requests, messages, tool results and official evaluation. New child feedback
is recorded but never silently carried into another parent's checkpoint.
"""
import sys
from pathlib import Path
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_permission_progress_20261117'))
import targeted_live as T
from targeted_live import *
from contextlib import contextmanager
from collections import Counter

OWN = Path(__file__).resolve().parent
BASE = C.BASE
STOP = T.STOP
TARGET = ROOT / 'runs/tau2_permission_progress_regression1_20261117_01'
PROBE = ROOT / 'runs/tau2_progress_full114_probe_20261117_01'


def pins():
    return {**T.pins(), **{str(f.relative_to(ROOT)): sha(f) for f in OWN.glob('*.py')}}


def sealed(folder, name):
    for rel, expected in load(folder / name)['files'].items():
        assert sha(folder / rel) == expected, str(folder / rel)


def references():
    original, rows = S.verify(STOP)
    stopped = load(STOP / 'STOP_AUDIT.json')
    target = load(TARGET / 'OFFLINE_AUDIT.json')
    assert stopped['passed'] and stopped['newly_replayed_completed_paths'] == 19
    assert stopped['known_budget_failures'] == 1 and stopped['never_attempted_changed_cases'] == 13
    assert target['passed'] and target['n'] == 1 and not target['unknown']
    assert T.pins() == load(TARGET / 'PROTOCOL.json')['source']
    sealed(STOP, 'STOP_STUDY_FROZEN.json')
    sealed(TARGET, 'FROZEN.json')
    reference_pins = {str(path.relative_to(ROOT)): sha(path) for path in (
        BASE / 'OFFLINE_AUDIT.json', BASE / 'PAIRS.json', BASE / 'COHORT.json',
        STOP / 'STOP_AUDIT.json', STOP / 'STOP_STUDY_FROZEN.json',
        TARGET / 'OFFLINE_AUDIT.json', TARGET / 'FROZEN.json')}
    options = []
    for row in rows:
        folders = [BASE / row['case'] / 'full_learning']
        optional = STOP / row['case']
        if (optional / 'CASE_FROZEN.json').exists():
            assert load(optional / 'CASE_SUMMARY.json')['status'] == 'scored'
            folders.append(optional)
        optional = TARGET / row['case']
        if (optional / 'CASE_SUMMARY.json').exists():
            assert load(optional / 'CASE_SUMMARY.json')['status'] == 'scored'
            folders.append(optional)
        # Completion is the only eligibility filter; reward is not inspected.
        options.append([str(folder.relative_to(ROOT)) for folder in folders])
    assert len(rows) == 114 and sum(len(x) - 1 for x in options) == 20
    return original, rows, reference_pins, options


class SequenceProbe(C.SequenceReplay):
    """Replay both exact cached prefixes and later live receipts in their order."""
    def generate(self, model, messages, tools=None, tool_choice=None, **kwargs):
        if self.index >= len(self.calls):
            raise A.ReplayMismatch('additional_model_request')
        req = C.request(model, messages, tools, tool_choice, **kwargs)
        if req != load(self.calls[self.index] / 'REQUEST.json'):
            raise A.ReplayMismatch('different_model_request')
        return super().generate(model, messages, tools, tool_choice, **kwargs)


@contextmanager
def candidate():
    with patch.object(C, 'correction', SimpleNamespace(active=progress.active)):
        yield


def replay_reference(folder, row):
    parent = BASE / row['case']
    assert checkpoint(folder)['before'] == checkpoint(parent / 'full_learning')['before']
    safe = N.Task.model_validate(load(parent / 'INFERENCE_TASK.json'))
    task = N.Task.model_validate(load(parent / 'EVALUATOR_PRIVATE_TASK.json'))
    with ExitStack() as guard:
        for name in ('connect', 'connect_ex'):
            guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline candidate replay')))
        guard.enter_context(progress.active())
        if (folder / 'RESPONSE_SEQUENCE.json').exists():
            guard.enter_context(patch.object(A, 'ProbeReplay', SequenceProbe))
        return A.replay_branch(folder, safe, task, C.starting_stream(row), row['index'], True, policy_probe=True)


def logical_budget(folder, p):
    bridge = C.SequenceReplay(folder) if (folder / 'RESPONSE_SEQUENCE.json').exists() else A.FullReplay(folder)
    calls, tokens = Counter(), Counter()
    dry = HTTPDiagnosisProvider(HTTPConfig(response_mode='native_message', max_output_tokens=2048))
    for part in bridge.calls:
        req = load(part / 'REQUEST.json')
        role = req['audit_role']
        _, reservation = dry.prepare(req)
        assert tokens[role] + reservation <= p['role_token_caps'][role]
        assert sum(tokens.values()) + reservation <= p['max_native_tokens']
        calls[role] += 1
        assert calls[role] <= p['role_call_caps'][role]
        tokens[role] += load(part / 'NATIVE_MESSAGE.json')['usage']['total_tokens']
    value = load(folder / 'CASE_SUMMARY.json')
    assert sum(calls.values()) == value['calls'] <= p['max_native_calls']
    assert sum(tokens.values()) == value['tokens']
    return dict(calls=sum(calls.values()), tokens=sum(tokens.values()), roles=dict(calls))


def prepare_probe(out):
    original, rows, ref_pins, options = references()
    assert out == PROBE and not out.exists()
    p = {key: original[key] for key in ('role_call_caps', 'role_token_caps', 'max_native_calls', 'max_native_tokens')}
    p.update(n=114, code=pins(), references=ref_pins, reference_options=options,
             new_model_calls=0, model='deepseek-flash', thinking='disabled', temperature=0,
             native_seed=300, max_steps=200, max_errors=10, max_output_tokens=2048,
             intervention='Frozen per-permission completeness + unanswered follow-up + semantic progress guard in planner and pre-escalation selector.',
             reference_order='Original full-learning path, then completed permission-correction path, then targeted progress path. First wholly identical path only; never select by outcome.',
             path_rule='Complete native path and all model requests/outputs/tool results/evaluator must replay exactly under uniform candidate. Divergence means unknown until live execution. Incomplete/capped old paths are ineligible.',
             feedback='Original full-learning before-task checkpoint for every case; candidate after-state recorded separately, never propagated to the next original checkpoint.',
             limitations='Exposed public development cohort and common-response conditional intervention; not a new chronological online stream, independent replication, unseen test, or comparison to unshared95/95.')
    out.mkdir(parents=True)
    save(out / 'PROTOCOL.json', p)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    print(json.dumps(dict(prepared=True, n=114, historical_extra_paths=20, new_calls=0)))


def verify_probe(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    assert pins() == p['code']
    original, rows, ref_pins, options = references()
    assert p['references'] == ref_pins and p['reference_options'] == options
    return p, rows


def run_probe(out):
    p, rows = verify_probe(out)
    assert not (out / 'STARTED.json').exists()
    save(out / 'STARTED.json', dict(pid=os.getpid(), protocol_sha256=sha(out / 'PROTOCOL.json')))
    records = []
    for row, options in zip(rows, p['reference_options'], strict=True):
        attempts, selected = [], None
        for rel in options:
            folder = ROOT / rel
            try:
                result = replay_reference(folder, row)
            except A.ReplayMismatch as exc:
                attempts.append(dict(reference=rel, mismatch=exc.kind))
                continue
            budget = logical_budget(folder, p)
            actual, old = result['experience'], checkpoint(folder)
            assert actual['before'] == old['before']
            selected = dict(reference=rel, reward=result['reward'], **budget,
                            experience_sha256=digest(actual), feedback_changed=actual['native_feedback'] != old['native_feedback'],
                            after_state_changed=actual['after'] != old['after'], replayed_calls=result['model_calls_replayed'])
            save(out / 'candidate_experience' / (row['case'] + '.json'), actual)
            attempts.append(dict(reference=rel, mismatch=None))
            break
        records.append(dict(index=row['index'], case=row['case'], needs_live=selected is None,
                            attempts=attempts, selected=selected))
        save(out / 'RECORDS_PARTIAL.json', records)
        if len(records) % 16 == 0 or len(records) == 114:
            print(json.dumps(dict(probed=len(records), needs_live=sum(x['needs_live'] for x in records), new_calls=0)), flush=True)
    result = dict(passed=True, n=114, new_calls=0, protocol_sha256=sha(out / 'PROTOCOL.json'),
                  changed_indices=[x['index'] for x in records if x['needs_live']],
                  reusable=Counter(str(Path(x['selected']['reference']).parts[1]) for x in records if x['selected']),
                  per_case=records, limitations=p['limitations'])
    save(out / 'RESULT.json', result)
    save(out / 'DONE.json', dict(passed=True, result_sha256=sha(out / 'RESULT.json')))
    print(json.dumps({k: v for k, v in result.items() if k != 'per_case'}))


def prepare_live(out):
    probe, rows = verify_probe(PROBE)
    impact = load(PROBE / 'RESULT.json')
    assert load(PROBE / 'DONE.json')['result_sha256'] == sha(PROBE / 'RESULT.json') and impact['passed']
    assert out.is_relative_to(ROOT / 'runs') and not out.exists()
    p = {key: probe[key] for key in ('role_call_caps', 'role_token_caps', 'max_native_calls', 'max_native_tokens', 'limitations')}
    p.update(n=114, code=pins(), probe_sha256=sha(PROBE / 'RESULT.json'), changed_indices=impact['changed_indices'],
             model='deepseek-flash', thinking='disabled', temperature=0, max_output_tokens=2048,
             seed=300, max_steps=200, max_errors=10, max_cases_per_batch=8,
             max_new_calls=len(impact['changed_indices'])*probe['max_native_calls'],
             intervention=probe['intervention'], feedback=probe['feedback'], reference_order=probe['reference_order'],
             coupling='For live paths only, reuse exact original full-learning response prefix until first different request/action. Never reenter cache; full cached logical cost deducted from every role and total cap.',
             decision='Complete fixed114 required. Net positive accuracy retains a development candidate only; independent component removal and a full chronological online run remain required.',
             stop='Any unknown, budget, local, evaluator, or transport failure stops the batch. No retry or resuming an unfinished case; preserve every attempt.',
             actual_cost_cny=None)
    out.mkdir(parents=True)
    save(out / 'PROTOCOL.json', p)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    save(out / 'COMPLETED.json', [])
    summarize(out, p, rows, [], None)
    print(json.dumps(dict(prepared=True, n=114, needs_live=p['changed_indices'], max_new_calls=p['max_new_calls'])))


def verify_live(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256'] and p['code'] == pins()
    _, rows = verify_probe(PROBE)
    assert p['probe_sha256'] == sha(PROBE / 'RESULT.json')
    assert load(PROBE / 'DONE.json')['result_sha256'] == p['probe_sha256']
    assert p['changed_indices'] == load(PROBE / 'RESULT.json')['changed_indices']
    return p, rows


def summarize(out, p, rows, done, error):
    completed = {x['index']: x for x in done}
    impact = load(PROBE / 'RESULT.json')['per_case']
    details = []
    for row in rows:
        index = row['index']
        old = load(BASE / row['case'] / 'full_learning/CASE_SUMMARY.json')
        source = impact[index]['selected']
        if source:
            value = dict(reward=source['reward'], calls=source['calls'], tokens=source['tokens'], status='scored')
            reference = source['reference']
        else:
            value = completed.get(index)
            reference = str((out / row['case']).relative_to(ROOT)) if value else None
        details.append(dict(index=index, case=row['case'], parent_reward=old['reward'],
                            candidate_reward=value['reward'] if value else None,
                            status=value['status'] if value else 'not_attempted', reference=reference,
                            historical_exact=bool(source), calls=value['calls'] if value else None,
                            tokens=value['tokens'] if value else None))
    scored = [x for x in details if x['status'] == 'scored']
    wins = [x['case'] for x in scored if x['parent_reward'] != 1 and x['candidate_reward'] == 1]
    losses = [x['case'] for x in scored if x['parent_reward'] == 1 and x['candidate_reward'] != 1]
    result = dict(n=114, parent_solved=sum(x['parent_reward'] == 1 for x in details),
                  candidate_solved=sum(x['candidate_reward'] == 1 for x in scored), scored=len(scored),
                  unknown_outcomes=114-len(scored), attempted_live=len(done), scheduled_live=len(p['changed_indices']),
                  exact_historical_paths=sum(x['historical_exact'] for x in details),
                  paired=dict(wins=wins, losses=losses, ties=len(scored)-len(wins)-len(losses)),
                  candidate_logical_calls=sum(x['calls'] for x in scored), candidate_logical_tokens=sum(x['tokens'] for x in scored),
                  new_calls=sum(x['new_calls'] for x in done), new_tokens=sum(x['new_tokens'] for x in done),
                  unknown_reserved_tokens=sum(x['unknown_reserved_tokens'] for x in done), error=error,
                  per_case=details, actual_cost_cny=None, independent_online_stream=False, limitations=p['limitations'])
    save(out / 'SUMMARY.json', result)
    return result


def batch(out, limit):
    p, rows = verify_live(out)
    assert 0 < limit <= p['max_cases_per_batch'] and not (out / 'STOPPED.json').exists()
    for file in out.glob('BATCH_*_STARTED.json'):
        assert file.with_name(file.name.replace('_STARTED', '_DONE')).exists(), 'Observe live handle, never restart'
    done = load(out / 'COMPLETED.json')
    assert [x['index'] for x in done] == p['changed_indices'][:len(done)]
    for item in done:
        sealed(out / item['case'], 'CASE_FROZEN.json')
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
                logical_budget(folder, p)
                save(folder / 'EXACT_REPLAY_AUDIT.json', dict(passed=True, calls=proof['model_calls_replayed'], reward=proof['reward']))
                save(folder / 'CASE_FROZEN.json', dict(files={str(f.relative_to(folder)): sha(f) for f in folder.rglob('*') if f.is_file()}))
                value = summarize(out, p, rows, done, None)
                print(json.dumps({k: v for k, v in value.items() if k != 'per_case'}), flush=True)
    except StopNativeCase as exc:
        error = exc.kind
    except Exception as exc:
        error = type(exc).__name__
        save(out / (stem + '_ERROR.json'), dict(error_type=error, message=str(exc)[:400], traceback=traceback.format_exc()))
    finally:
        if error:
            save(out / 'STOPPED.json', dict(error=error, no_retry=True))
        save(out / 'COMPLETED.json', done)
        value = summarize(out, p, rows, done, error)
        save(out / (stem + '_DONE.json'), dict(error=error, attempted_live=len(done)))
        print(json.dumps({k: v for k, v in value.items() if k != 'per_case'}), flush=True)


def audit(out):
    p, rows = verify_live(out)
    done, summary = load(out / 'COMPLETED.json'), load(out / 'SUMMARY.json')
    assert not summary['error'] and summary['scored'] == 114 and summary['unknown_reserved_tokens'] == 0
    assert [x['index'] for x in done] == p['changed_indices']
    impact, checks = load(PROBE / 'RESULT.json')['per_case'], []
    with candidate():
        for row in rows:
            selected = impact[row['index']]['selected']
            if selected:
                folder = ROOT / selected['reference']
                result = replay_reference(folder, row)
                assert digest(result['experience']) == selected['experience_sha256']
                assert digest(load(PROBE / 'candidate_experience' / (row['case'] + '.json'))) == selected['experience_sha256']
            else:
                folder = out / row['case']
                sealed(folder, 'CASE_FROZEN.json')
                result = C.replay_case(folder, row)
            budget = logical_budget(folder, p)
            assert result['reward'] == summary['per_case'][row['index']]['candidate_reward']
            checks.append(dict(index=row['index'], case=row['case'], exact_native_replay=True,
                               reward=result['reward'], calls=budget['calls'], tokens=budget['tokens'],
                               reference=str(folder.relative_to(ROOT)), candidate_experience_sha256=digest(result['experience'])))
            if len(checks) % 16 == 0 or len(checks) == 114:
                print(json.dumps(dict(audited=len(checks))), flush=True)
    assert sum(x['calls'] for x in checks) == summary['candidate_logical_calls']
    assert sum(x['tokens'] for x in checks) == summary['candidate_logical_tokens']
    report = dict(passed=True, n=114, parent_solved=summary['parent_solved'], candidate_solved=summary['candidate_solved'],
                  paired=summary['paired'], new_calls=summary['new_calls'], new_tokens=summary['new_tokens'],
                  exact_native_paths=114, logical_calls=summary['candidate_logical_calls'], logical_tokens=summary['candidate_logical_tokens'],
                  unknown=0, protocol_sha256=sha(out / 'PROTOCOL.json'), summary_sha256=sha(out / 'SUMMARY.json'),
                  probe_sha256=p['probe_sha256'], per_case=checks, actual_cost_cny=None,
                  independent_online_stream=False, limitations=p['limitations'])
    save(out / 'OFFLINE_AUDIT.json', report)
    save(out / 'STUDY_FROZEN.json', dict(files={str(f.relative_to(out)): sha(f) for f in out.rglob('*') if f.is_file()}))
    save(ROOT / 'reports/TAU2_PROGRESS_FULL114_AUDIT_20261117.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_case'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare_probe', 'probe', 'prepare_live', 'batch', 'audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    {'prepare_probe': prepare_probe, 'probe': run_probe, 'prepare_live': prepare_live,
     'batch': lambda out: batch(out, args.limit), 'audit': audit}[args.phase](args.out.resolve())
