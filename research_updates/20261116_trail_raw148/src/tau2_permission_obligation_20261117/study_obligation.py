"""All114 action-obligation study, coupled to the uniform progress reference."""
import sys
import inspect
from pathlib import Path
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_progress_full114_20261117'))
import full_study as F
from full_study import *
sys.path.insert(0, str(Path(__file__).resolve().parent))
import obligation as O

OWN = Path(__file__).resolve().parent
PARENT = ROOT / 'runs/tau2_progress_full114_live_20261117_01'


def source_pins():
    return {**F.pins(), **{str(f.relative_to(ROOT)): sha(f) for f in OWN.glob('*.py')}}


def reference_folder(row):
    item = load(PARENT / 'SUMMARY.json')['per_case'][row['index']]
    assert item['case'] == row['case'] and item['status'] == 'scored'
    return ROOT / item['reference']


def replay(folder, row):
    with patch.object(F, 'progress', SimpleNamespace(active=O.active)):
        return F.replay_reference(folder, row)


class ReferenceBridge(C.CoupledBridge):
    def __init__(self, folder, parent, p, **kwargs):
        super().__init__(folder, parent, p, **kwargs)
        if (parent / 'RESPONSE_SEQUENCE.json').exists():
            self.replay = C.SequenceReplay(parent)


def native_runner(bridge=ReferenceBridge):
    # Only adapt source locations/response ordering. All native participants,
    # prompts, simulator, budget subtraction, state checks and evaluator remain.
    source = inspect.getsource(C.run_case)
    changes = {
        "parent = BASE / row['case'] / 'full_learning'": 'parent = reference_folder(row)',
        "parent.parent / 'INFERENCE_TASK.json'": "BASE / row['case'] / 'INFERENCE_TASK.json'",
        "parent.parent / 'EVALUATOR_PRIVATE_TASK.json'": "BASE / row['case'] / 'EVALUATOR_PRIVATE_TASK.json'",
    }
    for old, new in changes.items():
        assert source.count(old) == 1
        source = source.replace(old, new)
    namespace = {**vars(C), 'reference_folder': reference_folder, 'CoupledBridge': bridge,
                 'correction': SimpleNamespace(active=O.active)}
    exec(compile(source, str(Path(__file__).resolve()), 'exec'), namespace)
    return namespace['run_case']


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    assert source_pins() == p['code']
    _, rows = F.verify_live(PARENT)
    assert sha(PARENT / 'OFFLINE_AUDIT.json') == p['parent_audit_sha256']
    assert sha(PARENT / 'SUMMARY.json') == p['parent_summary_sha256']
    sealed(PARENT, 'STUDY_FROZEN.json')
    return p, rows


def prepare(out):
    original, rows = F.verify_live(PARENT)
    audit = load(PARENT / 'OFFLINE_AUDIT.json')
    assert audit['passed'] and audit['n'] == 114 and not audit['unknown']
    sealed(PARENT, 'STUDY_FROZEN.json')
    assert out.is_relative_to(ROOT / 'runs') and not out.exists()
    p = {key: original[key] for key in ('role_call_caps', 'role_token_caps', 'max_native_calls', 'max_native_tokens')}
    p.update(n=114, code=source_pins(), parent_audit_sha256=sha(PARENT / 'OFFLINE_AUDIT.json'),
             parent_summary_sha256=sha(PARENT / 'SUMMARY.json'), model='deepseek-flash', thinking='disabled',
             temperature=0, max_output_tokens=2048, seed=300, max_steps=200, max_errors=10,
             intervention='After unchanged partial permission evidence and no other eligible existing check: one supported user-assisted grant attempt per still-unconfirmed required permission. Preserve unknown facts; never repeat an earlier equivalent grant request; honor explicit transfer/refusal/unavailability.',
             selection='All114 original cases in original order, without labels selecting interventions. Full native replay of the uniform progress reference determines every changed path before live evaluation.',
             coupling='Whole native equality required for reuse. On changed paths, reuse exact uniform-progress model requests/responses and tool states only until first source divergence. Never return to cache. All prefix costs count against role and total caps.',
             checkpoint='Each starts from the original full-learning before-task state, exactly as the parent. No child feedback propagated to the next task. Not a new online stream.',
             decision='No accuracy improvement unless net positive on complete114. Case109 was development evidence, not unseen validation. Any retained candidate still requires independent ablations and chronological learning validation.',
             limits='Same native cap as both parents. Freeze changed list before dispatch; maximum8 changed cases per batch. Unknown/local/evaluator/transport/budget errors stop with no automatic retry.',
             limitations='Exposed public development cohort; conditional common-response comparison, not independent sampling, unseen test, original95/95 comparison, or RSI/SOTA evidence.',
             actual_cost_cny=None)
    out.mkdir(parents=True)
    save(out / 'PROTOCOL.json', p)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    save(out / 'COMPLETED.json', [])
    print(json.dumps(dict(prepared=True, n=114, new_calls=0)))


def probe(out):
    p, rows = verify(out)
    assert not (out / 'PROBE_STARTED.json').exists()
    save(out / 'PROBE_STARTED.json', dict(pid=os.getpid(), protocol_sha256=sha(out / 'PROTOCOL.json')))
    records = []
    for row in rows:
        folder = reference_folder(row)
        try:
            proof = replay(folder, row)
        except A.ReplayMismatch as exc:
            record = dict(index=row['index'], case=row['case'], changed=True, divergence=exc.kind)
        else:
            budget = logical_budget(folder, p)
            record = dict(index=row['index'], case=row['case'], changed=False, reward=proof['reward'], **budget,
                          experience_sha256=digest(proof['experience']),
                          after_state_changed=proof['experience']['after'] != checkpoint(folder)['after'])
        record['reference'] = str(folder.relative_to(ROOT))
        records.append(record)
        save(out / 'PROBE_PARTIAL.json', records)
        if len(records) % 16 == 0 or len(records) == 114:
            print(json.dumps(dict(probed=len(records), changed=sum(x['changed'] for x in records))), flush=True)
    impact = dict(passed=True, n=114, new_calls=0, per_case=records,
                  changed_indices=[x['index'] for x in records if x['changed']], protocol_sha256=sha(out / 'PROTOCOL.json'))
    save(out / 'PROBE_RESULT.json', impact)
    plan = dict(changed_indices=impact['changed_indices'], max_new_calls=len(impact['changed_indices'])*p['max_native_calls'],
                max_cases_per_batch=8, probe_sha256=sha(out / 'PROBE_RESULT.json'), code=source_pins())
    save(out / 'LIVE_PLAN.json', plan)
    save(out / 'LIVE_PLAN_FROZEN.json', dict(sha256=sha(out / 'LIVE_PLAN.json')))
    print(json.dumps({k: v for k, v in impact.items() if k != 'per_case'}))


def live_plan(out):
    plan = load(out / 'LIVE_PLAN.json')
    assert sha(out / 'LIVE_PLAN.json') == load(out / 'LIVE_PLAN_FROZEN.json')['sha256']
    assert plan['code'] == source_pins() and plan['probe_sha256'] == sha(out / 'PROBE_RESULT.json')
    return plan


def preflight(out):
    p, rows = verify(out)
    live_plan(out)
    records = load(out / 'PROBE_RESULT.json')['per_case']
    selected = {}
    for row in records:
        if not row['changed']:
            # One unchanged complete native path from each reference run type.
            selected.setdefault(Path(row['reference']).parts[1], row['index'])
    folder = out / 'PREFLIGHT'
    assert not folder.exists()
    save(folder / 'STARTED.json', dict(indices=list(selected.values()), code=source_pins(), new_calls=0))

    def no_live(*args, **kwargs):
        raise AssertionError('Offline coupling preflight cannot dispatch')

    def bridge(*args, **kwargs):
        return ReferenceBridge(*args, live_factory=no_live, **kwargs)

    proofs = []
    with ExitStack() as guards:
        for name in ('connect', 'connect_ex'):
            guards.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline preflight')))
        guards.enter_context(patch.object(C, 'correction', SimpleNamespace(active=O.active)))
        runner = native_runner(bridge)
        for index in selected.values():
            row = rows[index]
            value = runner(folder / row['case'], row, p)
            assert value['status'] == 'scored' and value['new_calls'] == value['new_tokens'] == 0
            assert value['prefix_end'] is None
            proof = C.replay_case(folder / row['case'], row)
            assert digest(proof['experience']) == records[index]['experience_sha256']
            proofs.append(dict(index=index, case=row['case'], exact_replay=True, calls=proof['model_calls_replayed']))
    save(folder / 'RESULT.json', dict(passed=True, new_calls=0, code=source_pins(), cases=proofs))
    print(json.dumps(dict(preflight_passed=True, n=len(proofs), new_calls=0)))


def summarize(out, rows, done, error):
    completed = {x['index']: x for x in done}
    probe_rows = load(out / 'PROBE_RESULT.json')['per_case']
    parent_rows = load(PARENT / 'SUMMARY.json')['per_case']
    records = []
    for row, cached, parent in zip(rows, probe_rows, parent_rows, strict=True):
        value = completed.get(row['index']) if cached['changed'] else dict(**cached, status='scored')
        original = load(BASE / row['case'] / 'full_learning/CASE_SUMMARY.json')
        records.append(dict(index=row['index'], case=row['case'], original_reward=original['reward'],
                            progress_parent_reward=parent['candidate_reward'],
                            reward=value['reward'] if value else None, status=value['status'] if value else 'not_attempted',
                            calls=value['calls'] if value else None, tokens=value['tokens'] if value else None,
                            reference=str((out / row['case']).relative_to(ROOT)) if cached['changed'] and value else cached['reference'],
                            exact_historical=not cached['changed']))
    scored = [x for x in records if x['status'] == 'scored']
    comparisons = {}
    for parent in ('original', 'progress_parent'):
        wins = [x['case'] for x in scored if x[parent + '_reward'] != 1 and x['reward'] == 1]
        losses = [x['case'] for x in scored if x[parent + '_reward'] == 1 and x['reward'] != 1]
        comparisons[parent] = dict(wins=wins, losses=losses, ties=len(scored)-len(wins)-len(losses))
    value = dict(n=114, scored=len(scored), solved=sum(x['reward'] == 1 for x in scored), unknown_outcomes=114-len(scored),
                 changed=len(load(out / 'LIVE_PLAN.json')['changed_indices']), attempted_live=len(done),
                 paired=comparisons, logical_calls=sum(x['calls'] for x in scored), logical_tokens=sum(x['tokens'] for x in scored),
                 new_calls=sum(x['new_calls'] for x in done), new_tokens=sum(x['new_tokens'] for x in done),
                 unknown_reserved_tokens=sum(x['unknown_reserved_tokens'] for x in done), error=error,
                 actual_cost_cny=None, per_case=records, independent_online_stream=False)
    save(out / 'SUMMARY.json', value)
    return value


def batch(out, limit):
    p, rows = verify(out)
    plan = live_plan(out)
    assert 0 < limit <= plan['max_cases_per_batch'] and not (out / 'STOPPED.json').exists()
    flight = load(out / 'PREFLIGHT/RESULT.json')
    assert flight['passed'] and flight['new_calls'] == 0 and flight['code'] == source_pins()
    for file in out.glob('BATCH_*_STARTED.json'):
        assert file.with_name(file.name.replace('_STARTED', '_DONE')).exists()
    done = load(out / 'COMPLETED.json')
    assert [x['index'] for x in done] == plan['changed_indices'][:len(done)]
    for value in done:
        sealed(out / value['case'], 'CASE_FROZEN.json')
    todo = plan['changed_indices'][len(done):len(done)+limit]
    assert todo
    configure_key()
    stem = 'BATCH_' + str(len(list(out.glob('BATCH_*_STARTED.json')))+1).zfill(3)
    with (out / (stem + '_STARTED.json')).open('x', encoding='utf-8') as handle:
        json.dump(dict(pid=os.getpid(), indices=todo, plan_sha256=sha(out / 'LIVE_PLAN.json')), handle)
    runner, error = native_runner(), None
    try:
        with patch.object(C, 'correction', SimpleNamespace(active=O.active)):
            for index in todo:
                row, folder = rows[index], out / rows[index]['case']
                value = runner(folder, row, p)
                done.append(value)
                save(out / 'COMPLETED.json', done)
                assert sum(x['new_calls'] for x in done) <= plan['max_new_calls']
                if value['status'] != 'scored':
                    raise StopNativeCase('unscored_' + str(value['error_type']))
                proof = C.replay_case(folder, row)
                logical_budget(folder, p)
                save(folder / 'EXACT_REPLAY_AUDIT.json', dict(passed=True, calls=proof['model_calls_replayed'], reward=proof['reward']))
                save(folder / 'CASE_FROZEN.json', dict(files={str(f.relative_to(folder)): sha(f) for f in folder.rglob('*') if f.is_file()}))
                result = summarize(out, rows, done, None)
                print(json.dumps({k: v for k, v in result.items() if k != 'per_case'}), flush=True)
    except StopNativeCase as exc:
        error = exc.kind
    except Exception as exc:
        error = type(exc).__name__
        save(out / (stem + '_ERROR.json'), dict(error=error, traceback=traceback.format_exc()))
    finally:
        if error:
            save(out / 'STOPPED.json', dict(error=error, no_retry=True))
        result = summarize(out, rows, done, error)
        save(out / (stem + '_DONE.json'), dict(error=error, attempted_live=len(done)))
        print(json.dumps({k: v for k, v in result.items() if k != 'per_case'}), flush=True)


def audit(out):
    p, rows = verify(out)
    plan = live_plan(out)
    summary = load(out / 'SUMMARY.json')
    assert summary['scored'] == 114 and not summary['error'] and not summary['unknown_reserved_tokens']
    assert [x['index'] for x in load(out / 'COMPLETED.json')] == plan['changed_indices']
    old = load(out / 'PROBE_RESULT.json')['per_case']
    proofs = []
    with patch.object(C, 'correction', SimpleNamespace(active=O.active)):
        for row in rows:
            if old[row['index']]['changed']:
                folder = out / row['case']
                sealed(folder, 'CASE_FROZEN.json')
                proof = C.replay_case(folder, row)
            else:
                folder = reference_folder(row)
                proof = replay(folder, row)
                assert digest(proof['experience']) == old[row['index']]['experience_sha256']
            budget = logical_budget(folder, p)
            assert proof['reward'] == summary['per_case'][row['index']]['reward']
            proofs.append(dict(case=row['case'], index=row['index'], reward=proof['reward'], **budget,
                               exact_native_replay=True, experience_sha256=digest(proof['experience'])))
            if len(proofs) % 16 == 0 or len(proofs) == 114:
                print(json.dumps(dict(audited=len(proofs))), flush=True)
    assert sum(x['calls'] for x in proofs) == summary['logical_calls']
    assert sum(x['tokens'] for x in proofs) == summary['logical_tokens']
    report = dict(passed=True, n=114, solved=summary['solved'], paired=summary['paired'],
                  new_calls=summary['new_calls'], new_tokens=summary['new_tokens'], unknown=0,
                  logical_calls=summary['logical_calls'], logical_tokens=summary['logical_tokens'],
                  protocol_sha256=sha(out / 'PROTOCOL.json'), summary_sha256=sha(out / 'SUMMARY.json'),
                  probe_sha256=sha(out / 'PROBE_RESULT.json'), live_plan_sha256=sha(out / 'LIVE_PLAN.json'),
                  per_case=proofs, actual_cost_cny=None, independent_online_stream=False, limitations=p['limitations'])
    save(out / 'OFFLINE_AUDIT.json', report)
    save(out / 'STUDY_FROZEN.json', dict(files={str(f.relative_to(out)): sha(f) for f in out.rglob('*') if f.is_file()}))
    save(ROOT / 'reports/TAU2_PERMISSION_OBLIGATION114_AUDIT_20261117.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_case'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'probe', 'preflight', 'batch', 'audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    {'prepare': prepare, 'probe': probe, 'preflight': preflight,
     'batch': lambda out: batch(out, args.limit), 'audit': audit}[args.phase](args.out.resolve())
