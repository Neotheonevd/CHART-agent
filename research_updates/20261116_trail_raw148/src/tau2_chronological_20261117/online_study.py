"""Corrected CERI with independent, genuinely chronological experience streams.

The reference supplies an exact response prefix, never a learning checkpoint.
Both arms begin empty; only their own completed visible feedback can persist.
"""
import sys
import inspect
from pathlib import Path

OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_independent_ablation_live_20261117'))
import run_ablations as R
from run_ablations import *

OWN = Path(__file__).resolve().parent
ARMS = ('full_learning', 'frozen_learning')
ABLATION = ROOT / 'runs/tau2_independent_ablation114_live_20261117_01'


def code_pins():
    return {**R.live_code(), **{str(f.relative_to(ROOT)): sha(f) for f in OWN.glob('*.py')}}


def fresh_stream():
    return PlannerExperience(PROFILE)


def source_reference(row):
    return R.reference_folder(row)


def execute(folder, row, p, stream, learning, reference, bridge=OStudy.ReferenceBridge):
    """Same native runner, with explicit own-stream and feedback destinations."""
    def own_stream(_row):
        assert _row == row
        stream.current_graphs.clear()
        return stream

    source = inspect.getsource(C.run_case)
    replacements = {
        "parent = BASE / row['case'] / 'full_learning'": 'parent = reference',
        "parent.parent / 'INFERENCE_TASK.json'": "BASE / row['case'] / 'INFERENCE_TASK.json'",
        "parent.parent / 'EVALUATOR_PRIVATE_TASK.json'": "BASE / row['case'] / 'EVALUATOR_PRIVATE_TASK.json'",
        'sim.termination_reason.value, True, before, start)': 'sim.termination_reason.value, learning, before, start)',
    }
    for before, after in replacements.items():
        assert source.count(before) == 1
        source = source.replace(before, after)
    scope = {**vars(C), 'reference': reference, 'starting_stream': own_stream,
             'learning': learning, 'CoupledBridge': bridge,
             'correction': SimpleNamespace(active=lambda: V.active('full'))}
    exec(compile(source, str(Path(__file__).resolve()), 'exec'), scope)
    return scope['run_case'](folder, row, p)


def replay(folder, row, stream, learning):
    safe = N.Task.model_validate(load(BASE / row['case'] / 'INFERENCE_TASK.json'))
    task = N.Task.model_validate(load(BASE / row['case'] / 'EVALUATOR_PRIVATE_TASK.json'))
    with ExitStack() as guard:
        for name in ('connect', 'connect_ex'):
            guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline chronological replay')))
        guard.enter_context(V.active('full'))
        guard.enter_context(patch.object(A, 'FullReplay', C.SequenceReplay))
        proof = A.replay_branch(folder, safe, task, stream, row['index'], learning)
    reported = load(folder / 'CASE_SUMMARY.json')
    assert proof['reward'] == reported['reward'] and proof['model_calls_replayed'] == reported['calls']
    if reported['new_calls']:
        network = verify_network(folder / 'network')
        assert len(network['ids']) == reported['new_calls'] and network['tokens'] == reported['new_tokens']
    assert sum(x['tokens'] for x in load(folder / 'RESPONSE_SEQUENCE.json')) == reported['tokens']
    return proof


def advance(stream, cp, index, learning):
    """Reconstruct state from this arm's observed feedback, not imported state."""
    assert cp['index'] == index and cp['learning'] is learning
    assert cp['before'] == snapshot(stream), 'Chronological before-state is not the previous own after-state'
    assert learning or not cp['observed']
    if cp['observed']:
        stream.observe(index, unpack(cp['native_feedback']))
    stream.execution.extend(unpack(cp['native_steps']))
    assert snapshot(stream) == cp['after'], 'Feedback reconstruction differs from saved own state'
    if not learning:
        assert stream.policy_hash == fresh_stream().policy_hash
    stream.current_graphs.clear()
    return stream


def restore(out, rows, pairs, arm):
    stream = fresh_stream()
    for index, pair in enumerate(pairs):
        assert pair['index'] == index and pair['case'] == rows[index]['case']
        folder = out / pair['case']
        assert sha(folder / 'PAIR_FROZEN.json') == pair['pair_sha256']
        sealed(folder, 'PAIR_FROZEN.json')
        advance(stream, checkpoint(folder / arm), index, arm == 'full_learning')
    return stream


def prepare(out):
    parent, rows = R.verify(ABLATION)
    ablation = load(ABLATION / 'OFFLINE_AUDIT.json')
    assert ablation['passed'] and ablation['native_paths_or_exact_cap_stops'] == 570
    sealed(ABLATION, 'STUDY_FROZEN.json')
    assert out.is_relative_to(ROOT / 'runs') and not out.exists()
    out.mkdir(parents=True)
    p = {k: parent[k] for k in ('role_call_caps', 'role_token_caps', 'max_native_calls', 'max_native_tokens')}
    p.update(n=114, arms=list(ARMS), source_code=code_pins(), variant='full',
             cohort_sha256=sha(BASE / 'COHORT.json'), ablation_audit_sha256=sha(ABLATION / 'OFFLINE_AUDIT.json'),
             baseline_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'),
             references=[str(source_reference(row).relative_to(ROOT)) for row in rows],
             model='deepseek-flash', thinking='disabled', temperature=0, output_tokens=2048,
             seed=300, max_steps=200, max_errors=10, max_pairs_per_batch=8,
             max_new_calls=114*2*parent['max_native_calls'], automatic_retry=False,
             starting_state='Two separate empty PlannerExperience streams. Never import the old before-task states.',
             feedback='Full observes its own completed agent-visible trajectory feedback, without evaluator labels or reward. Frozen computes the same feedback but does not observe it. Each arm propagates its own execution history and persistent state to the next official task.',
             policy='Both arms use the same already frozen full candidate. This study tests chronology and learning, not a new ablation-driven policy search. Independent correction removals stay separate evidence.',
             coupling='Full uses the fixed latest conditional reference; frozen uses the same-task newly completed full arm. Exact requests, native actions, tool replies and state hashes required until first divergence; prefix consumes all logical caps. No cache reentry. Reference never supplies learning state.',
             ordering='All114 in original official order, full then frozen for each. Outcomes never select cases, references or parameters.',
             stop='Any unknown, local, transport, evaluator or budget-stop ends the study with no automatic retry. An incomplete task supplies no fabricated feedback; no continuation past it in this chronological protocol.',
             primary='Completed official native ALL successes per114 perarm; incomplete entries remain unknown. Compare same-executor learning removal and paired original full-learning result separately.',
             limitations='Already exposed public development tasks. Chronological but common-response coupled, not independent stochastic replication, hidden-test generalization, or an aligned comparison to collaborator95/95. Engineering corrections do not establish core graph or RSI novelty.',
             actual_cost_cny=None)
    save(out / 'PROTOCOL.json', p)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    save(out / 'PAIRS.json', [])
    summarize(out, rows, [], None)
    print(json.dumps(dict(prepared=True, pairs=114, separate_initially_empty_streams=True)))


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    assert p['source_code'] == code_pins()
    _, rows = R.verify(ABLATION)
    assert sha(BASE / 'COHORT.json') == p['cohort_sha256']
    assert sha(ABLATION / 'OFFLINE_AUDIT.json') == p['ablation_audit_sha256']
    assert sha(BASE / 'OFFLINE_AUDIT.json') == p['baseline_audit_sha256']
    assert p['references'] == [str(source_reference(row).relative_to(ROOT)) for row in rows]
    return p, rows


def preflight(out):
    p, rows = verify(out)
    target = out / 'PREFLIGHT'
    assert not target.exists()
    save(target / 'STARTED.json', dict(new_calls=0, code=code_pins()))

    def blocked(*args, **kwargs):
        raise AssertionError('Preflight cannot dispatch a model request')

    def bridge(*args, **kwargs):
        return OStudy.ReferenceBridge(*args, live_factory=blocked, **kwargs)

    streams = {arm: fresh_stream() for arm in ARMS}
    checks = []
    for row in rows[:12]:
        for arm in ARMS:
            folder = target / row['case'] / arm
            reference = source_reference(row) if arm == 'full_learning' else target / row['case'] / 'full_learning'
            before = deepcopy(streams[arm])
            value = execute(folder, row, p, streams[arm], arm == 'full_learning', reference, bridge)
            assert value['status'] == 'scored' and value['new_calls'] == value['new_tokens'] == 0
            proof = replay(folder, row, deepcopy(before), arm == 'full_learning')
            assert proof['experience']['before'] == snapshot(before)
            rebuilt = advance(before, proof['experience'], row['index'], arm == 'full_learning')
            assert snapshot(rebuilt) == snapshot(streams[arm])
            checks.append(dict(index=row['index'], arm=arm, exact_native=True, new_calls=0,
                               policy_changed=proof['experience']['policy_changed'],
                               before_hash=digest(proof['experience']['before']), after_hash=digest(snapshot(rebuilt))))
    assert any(x['policy_changed'] for x in checks if x['arm'] == 'full_learning')
    assert not any(x['policy_changed'] for x in checks if x['arm'] == 'frozen_learning')
    assert streams['full_learning'].policy_hash != streams['frozen_learning'].policy_hash
    save(target / 'RESULT.json', dict(passed=True, n_pairs=12, paths=24, new_calls=0,
         own_state_chain_verified=True, actual_learning_difference=True, code=code_pins(), checks=checks))
    print(json.dumps(dict(preflight_passed=True, pairs=12, paths=24, new_calls=0, actual_learning_difference=True)))


def summarize(out, rows, pairs, error):
    records = [load(out / x['case'] / 'PAIR_FROZEN.json') for x in pairs]
    groups = {}
    for arm in ARMS:
        values = [record['branches'][arm] for record in records]
        groups[arm] = dict(n=114, scored=len(values), successes=sum(x['reward'] == 1 for x in values),
                          logical_calls=sum(x['calls'] for x in values), logical_tokens=sum(x['tokens'] for x in values),
                          policy_updates=sum(x['policy_changed'] for x in values),
                          before_differs_from_old=sum(x['before_differs_from_old'] for x in values),
                          all_prefix_reused=sum(x['prefix_end'] is None for x in values))
    pairs_score = {x['case']: (x['branches']['full_learning']['reward'], x['branches']['frozen_learning']['reward']) for x in records}
    original = {row['case']: load(BASE / row['case'] / 'full_learning/CASE_SUMMARY.json')['reward'] for row in rows}
    wins = [case for case, (full, frozen) in pairs_score.items() if full > frozen]
    losses = [case for case, (full, frozen) in pairs_score.items() if full < frozen]
    original_wins = [case for case, (full, _) in pairs_score.items() if full > original[case]]
    original_losses = [case for case, (full, _) in pairs_score.items() if full < original[case]]
    # Includes any attempted, nonterminal branch, while excluding zero-API preflight.
    attempted = [load(path) for path in out.glob('task_*/*/CASE_SUMMARY.json')]
    result = dict(scheduled_pairs=114, completed_pairs=len(pairs), remaining_pairs=114-len(pairs), error=error,
                  arms=groups, learning_pair=dict(wins=wins, losses=losses, ties=len(pairs)-len(wins)-len(losses)),
                  original_pair=dict(wins=original_wins, losses=original_losses, ties=len(pairs)-len(original_wins)-len(original_losses)),
                  new_calls=sum(x['new_calls'] for x in attempted), new_tokens=sum(x['new_tokens'] for x in attempted),
                  unknown_reserved_tokens=sum(x['unknown_reserved_tokens'] for x in attempted),
                  chronological_own_state=True, independently_sampled=False, actual_cost_cny=None)
    save(out / 'SUMMARY.json', result)
    return result


def batch(out, limit):
    p, rows = verify(out)
    assert 0 < limit <= p['max_pairs_per_batch'] and not (out / 'STOPPED.json').exists()
    proof = load(out / 'PREFLIGHT/RESULT.json')
    assert proof['passed'] and proof['code'] == code_pins()
    for path in out.glob('BATCH_*_STARTED.json'):
        assert path.with_name(path.name.replace('_STARTED', '_DONE')).exists()
    pairs = load(out / 'PAIRS.json')
    streams = {arm: restore(out, rows, pairs, arm) for arm in ARMS}
    todo = rows[len(pairs):len(pairs)+limit]
    assert todo
    configure_key()
    stem = 'BATCH_' + str(len(list(out.glob('BATCH_*_STARTED.json')))+1).zfill(3)
    with (out / (stem + '_STARTED.json')).open('x', encoding='utf-8') as handle:
        json.dump(dict(pid=os.getpid(), first=len(pairs), n=len(todo), protocol_sha256=sha(out / 'PROTOCOL.json')), handle)
    error = None
    try:
        for row in todo:
            branches = {}
            folder = out / row['case']
            for arm in ARMS:
                target = folder / arm
                reference = source_reference(row) if arm == 'full_learning' else folder / 'full_learning'
                before = deepcopy(streams[arm])
                value = execute(target, row, p, streams[arm], arm == 'full_learning', reference)
                if value['status'] != 'scored':
                    raise StopNativeCase('non_scored_' + arm + '_' + str(value['error_type']))
                assert not value['unknown_reserved_tokens']
                checked = replay(target, row, deepcopy(before), arm == 'full_learning')
                budget = logical_budget(target, p)
                assert budget['calls'] == value['calls'] and budget['tokens'] == value['tokens']
                cp = checked['experience']
                rebuilt = advance(before, cp, row['index'], arm == 'full_learning')
                assert snapshot(rebuilt) == snapshot(streams[arm])
                value.update(policy_changed=cp['policy_changed'],
                             before_differs_from_old=cp['before'] != checkpoint(BASE / row['case'] / 'full_learning')['before'])
                save(target / 'EXACT_REPLAY_AUDIT.json', dict(passed=True, **budget, own_state_chain_verified=True,
                     before_hash=digest(cp['before']), after_hash=digest(cp['after'])))
                branches[arm] = value
            record = dict(index=row['index'], case=row['case'], branches=branches,
                          files={str(f.relative_to(folder)): sha(f) for f in folder.rglob('*') if f.is_file()})
            save(folder / 'PAIR_FROZEN.json', record)
            pairs.append(dict(index=row['index'], case=row['case'], pair_sha256=sha(folder / 'PAIR_FROZEN.json')))
            save(out / 'PAIRS.json', pairs)
            result = summarize(out, rows, pairs, None)
            assert result['new_calls'] <= p['max_new_calls']
            print(json.dumps(result), flush=True)
    except StopNativeCase as exc:
        error = exc.kind
    except Exception as exc:
        error = type(exc).__name__
        save(out / (stem + '_ERROR.json'), dict(error=error, traceback=traceback.format_exc()))
    finally:
        if error:
            save(out / 'STOPPED.json', dict(error=error, no_retry=True))
        save(out / (stem + '_DONE.json'), dict(error=error, completed_pairs=len(pairs)))
        print(json.dumps(summarize(out, rows, pairs, error)), flush=True)


def audit(out):
    p, rows = verify(out)
    pairs = load(out / 'PAIRS.json')
    assert pairs and not (out / 'STOPPED.json').exists()
    streams = {arm: fresh_stream() for arm in ARMS}
    checks = []
    for pair in pairs:
        row, folder = rows[pair['index']], out / pair['case']
        assert sha(folder / 'PAIR_FROZEN.json') == pair['pair_sha256']
        sealed(folder, 'PAIR_FROZEN.json')
        for arm in ARMS:
            target = folder / arm
            before = deepcopy(streams[arm])
            proof = replay(target, row, streams[arm], arm == 'full_learning')
            advance(before, proof['experience'], row['index'], arm == 'full_learning')
            assert snapshot(before) == snapshot(streams[arm])
            checks.append(dict(index=row['index'], arm=arm, reward=proof['reward'],
                               experience_sha256=digest(proof['experience']), **logical_budget(target, p)))
        if (row['index']+1) % 16 == 0 or row['index'] == len(pairs)-1:
            print(json.dumps(dict(audited_pairs=row['index']+1, paths=len(checks))), flush=True)
    summary = summarize(out, rows, pairs, None)
    result = dict(passed=True, complete=len(pairs)==114, own_chronological_chains=True, paths=len(checks),
                  protocol_sha256=sha(out / 'PROTOCOL.json'), pairs_sha256=sha(out / 'PAIRS.json'),
                  summary_sha256=sha(out / 'SUMMARY.json'), summary=summary, per_case=checks)
    save(out / ('AUDIT_' + str(len(pairs)).zfill(3) + '.json'), result)
    if len(pairs) == 114:
        save(out / 'OFFLINE_AUDIT.json', result)
        save(out / 'STUDY_FROZEN.json', dict(files={str(f.relative_to(out)): sha(f) for f in out.rglob('*') if f.is_file()}))
    print(json.dumps({k: v for k, v in result.items() if k != 'per_case'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'preflight', 'batch', 'audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    {'prepare': prepare, 'preflight': preflight, 'batch': lambda out: batch(out, args.limit),
     'audit': audit}[args.phase](args.out.resolve())
