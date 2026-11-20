"""Frozen all114 correction study; run every changed path, retain every case."""
from coupled import *
import argparse
import study_full as parent_study

CODE = Path(__file__).resolve().parent
PREFLIGHT = ROOT / 'runs/tau2_unanswered_coupling_preflight_20261117_02/RESULT.json'


def prepare(out):
    p, rows = parent_study.verify(BASE)
    impact, audit = load(IMPACT / 'RESULT.json'), load(BASE / 'OFFLINE_AUDIT.json')
    assert audit['passed'] and audit['completed_pairs'] == 114 and audit['pairs_sha256'] == sha(BASE / 'PAIRS.json')
    assert impact['passed'] and impact['n'] == 114 and impact['parent_audit_sha256'] == sha(BASE / 'OFFLINE_AUDIT.json')
    assert load(PREFLIGHT)['passed'] and load(PREFLIGHT)['new_model_calls'] == 0
    sys.path.insert(0, str(ROOT / 'src/tau2_unanswered_impact_v2_20261117'))
    from impact_v2 import verify as verify_impact
    verify_impact(IMPACT)
    assert out.is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(n=114, parent=str(BASE), impact=str(IMPACT),
                    parent_protocol_sha256=sha(BASE / 'PROTOCOL.json'),
                    parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'),
                    parent_pairs_sha256=sha(BASE / 'PAIRS.json'),
                    impact_result_sha256=sha(IMPACT / 'RESULT.json'),
                    impact_protocol_sha256=sha(IMPACT / 'PROTOCOL.json'),
                    preflight_sha256=sha(PREFLIGHT),
                    code={str(file.relative_to(ROOT)): sha(file) for file in
                          list(CODE.glob('*.py')) + [correction.OWN / 'bounded_followup.py', ROOT / 'src/tau2_unanswered_impact_v2_20261117/impact_v2.py']},
                    scope='One focused follow-up for a prior unanswered noncanonical check, all114 fixed tasks. '
                          'Same original chronological full-learning before-task checkpoint for parent and child. '
                          'No child feedback propagated across cases; this isolates a hand-coded correction, not a new autonomous RSI run.',
                    selection='Every path changed by the predeclared all114 offline probe; independent of parent reward. '
                              'All unchanged full native paths are exact cached candidate outcomes and retain logical cost.',
                    coupling='Starting at native initial state, exact parent model requests/responses and native states are reused only '
                             'until the first changed native message/action or model request. All later requests are newly generated; '
                             'cache never reentered. Native UUID draws coupled only as opaque identifiers. '
                             'This is conditional common-prefix coupling, not independent stochastic replication.',
                    boundary='Original source/tools/environment/user/evaluator and model settings unchanged except bounded_followup. '
                             'Private evaluator task used only for native setup and sealed-result evaluation, never inference/selection.',
                    changed_indices=[x['index'] for x in impact['per_case'] if x['path_changed']],
                    model='deepseek-flash', thinking='disabled', temperature=0, max_output_tokens=2048,
                    seed=300, max_steps=200, max_errors=10,
                    role_call_caps=p['role_call_caps'], role_token_caps=p['role_token_caps'],
                    max_native_calls=p['max_native_calls'], max_native_tokens=p['max_native_tokens'],
                    max_new_calls=len(impact['changed_cases']) * p['max_native_calls'], max_changed_cases_per_batch=8,
                    accounting='Cached prefix deducted from role and total budgets. Cached logical cost is not free method compute. '
                               'Report new physical calls and tokens separately; actual CNY unknown.',
                    automatic_retry=False,
                    denominator='All114, with scored/success/unknown separate. Every changed path must finish or remain unknown. '
                                'Do not inherit parent success for unrun changed cases.',
                    limitations='Already exposed public development benchmark, including a known motivating failure. '
                                'No unseen/generalization/SOTA claim or independent full-cohort learning-stream claim.')
    save(out / 'PROTOCOL.json', protocol)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    save(out / 'COMPLETED.json', [])
    if not protocol['changed_indices']:
        summarize(out, rows, [], protocol, None)
    print(json.dumps(dict(prepared=True, n=114, changed=protocol['changed_indices'], max_new_calls=protocol['max_new_calls'])))


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    for file, pin in p['code'].items():
        assert sha(ROOT / file) == pin
    for file, pin in ((BASE / 'PROTOCOL.json', p['parent_protocol_sha256']),
                      (BASE / 'OFFLINE_AUDIT.json', p['parent_audit_sha256']),
                      (BASE / 'PAIRS.json', p['parent_pairs_sha256']),
                      (IMPACT / 'RESULT.json', p['impact_result_sha256']),
                      (IMPACT / 'PROTOCOL.json', p['impact_protocol_sha256']),
                      (PREFLIGHT, p['preflight_sha256'])):
        assert sha(file) == pin
    _, rows = parent_study.verify(BASE)
    for record in load(BASE / 'PAIRS.json'):
        folder = BASE / record['case']
        assert sha(folder / 'PAIR_FROZEN.json') == record['pair_sha256']
        for file, pin in load(folder / 'PAIR_FROZEN.json')['files'].items():
            assert sha(folder / file) == pin
    return p, rows


def summarize(out, rows, done, p, error):
    details = []
    done_by_index = {item['index']: item for item in done}
    for row in rows:
        control = load(BASE / row['case'] / 'full_learning/CASE_SUMMARY.json')
        changed = row['index'] in p['changed_indices']
        candidate = done_by_index.get(row['index']) if changed else control
        details.append(dict(index=row['index'], case=row['case'], changed=changed,
                            parent_reward=control['reward'], candidate_reward=candidate['reward'] if candidate else None,
                            scored=candidate is not None and candidate['status'] == 'scored',
                            calls=candidate['calls'] if candidate else None, tokens=candidate['tokens'] if candidate else None))
    scored = [x for x in details if x['scored']]
    wins = [x['case'] for x in scored if x['parent_reward'] != 1 and x['candidate_reward'] == 1]
    losses = [x['case'] for x in scored if x['parent_reward'] == 1 and x['candidate_reward'] != 1]
    result = dict(n=114, completed_changed=len(done), scheduled_changed=len(p['changed_indices']),
                  error=error, parent_solved=sum(x['parent_reward'] == 1 for x in details),
                  candidate_solved=sum(x['candidate_reward'] == 1 for x in scored), scored=len(scored),
                  remaining_unknown=114-len(scored), paired=dict(wins=wins, losses=losses, ties=len(scored)-len(wins)-len(losses)),
                  candidate_logical_calls=sum(x['calls'] for x in scored), candidate_logical_tokens=sum(x['tokens'] for x in scored),
                  new_calls=sum(x['new_calls'] for x in done), new_tokens=sum(x['new_tokens'] for x in done),
                  unknown_reserved_tokens=sum(x['unknown_reserved_tokens'] for x in done),
                  actual_cost_cny=None, per_case=details, limitations=p['limitations'])
    save(out / 'SUMMARY.json', result)
    return result


def batch(out, limit):
    p, rows = verify(out)
    assert 0 < limit <= p['max_changed_cases_per_batch'] and not (out / 'STOPPED.json').exists()
    for marker in out.glob('BATCH_*_STARTED.json'):
        assert marker.with_name(marker.name.replace('_STARTED', '_DONE')).exists(), 'Inspect existing handle, never restart'
    done = load(out / 'COMPLETED.json')
    assert [item['index'] for item in done] == p['changed_indices'][:len(done)]
    for item in done:
        frozen = load(out / item['case'] / 'CASE_FROZEN.json')
        for file, pin in frozen['files'].items():
            assert sha(out / item['case'] / file) == pin
    todo = p['changed_indices'][len(done):len(done)+limit]
    assert todo
    configure_key()
    stem = 'BATCH_' + str(len(list(out.glob('BATCH_*_STARTED.json'))) + 1).zfill(3)
    with (out / (stem + '_STARTED.json')).open('x', encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid(), indices=todo, protocol_sha256=sha(out / 'PROTOCOL.json')), stream)
    error = None
    try:
        for index in todo:
            row = rows[index]
            folder = out / row['case']
            result = run_case(folder, row, p)
            # Retain physical spend even if the following replay audit fails.
            done.append(result)
            save(out / 'COMPLETED.json', done)
            if result['status'] != 'scored':
                raise StopNativeCase('unscored_candidate_' + str(result['error_type']))
            proof = replay_case(folder, row)
            save(folder / 'EXACT_REPLAY_AUDIT.json', dict(passed=True, calls=proof['model_calls_replayed'], reward=proof['reward']))
            save(folder / 'CASE_FROZEN.json', dict(files={str(file.relative_to(folder)): sha(file) for file in folder.rglob('*') if file.is_file()}))
            summary = summarize(out, rows, done, p, None)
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
        summary = summarize(out, rows, done, p, error)
        save(out / (stem + '_DONE.json'), dict(error=error, completed=len(done)))
        print(json.dumps({key: value for key, value in summary.items() if key != 'per_case'}), flush=True)


def audit(out):
    p, rows = verify(out)
    done, summary = load(out / 'COMPLETED.json'), load(out / 'SUMMARY.json')
    assert not summary['error'] and summary['scored'] == 114 and not summary['remaining_unknown']
    assert [item['index'] for item in done] == p['changed_indices']
    proofs = []
    for row in rows:
        if row['index'] in p['changed_indices']:
            folder = out / row['case']
            for file, pin in load(folder / 'CASE_FROZEN.json')['files'].items():
                assert sha(folder / file) == pin
            result = replay_case(folder, row)
            value = load(folder / 'CASE_SUMMARY.json')
            logical = load(folder / 'RESPONSE_SEQUENCE.json')
            caps, tokens = {r: 0 for r in p['role_call_caps']}, {r: 0 for r in p['role_call_caps']}
            dry = HTTPDiagnosisProvider(HTTPConfig(response_mode='native_message', max_output_tokens=2048))
            for item in logical:
                req = load(ROOT / item['origin'] / 'REQUEST.json')
                _, reservation = dry.prepare(req)
                role = item['role']
                assert tokens[role] + reservation <= p['role_token_caps'][role]
                assert sum(tokens.values()) + reservation <= p['max_native_tokens']
                caps[role] += 1
                tokens[role] += item['tokens']
                assert caps[role] <= p['role_call_caps'][role]
            assert sum(caps.values()) == value['calls'] <= p['max_native_calls']
            assert sum(tokens.values()) == value['tokens']
        else:
            folder = BASE / row['case'] / 'full_learning'
            safe = N.Task.model_validate(load(folder.parent / 'INFERENCE_TASK.json'))
            task = N.Task.model_validate(load(folder.parent / 'EVALUATOR_PRIVATE_TASK.json'))
            with ExitStack() as stack:
                for name in ('connect', 'connect_ex'):
                    stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline audit')))
                stack.enter_context(correction.active())
                result = A.replay_branch(folder, safe, task, starting_stream(row), row['index'], True, policy_probe=True)
            expected = load(IMPACT / 'RESULT.json')['per_case'][row['index']]
            assert digest(result['experience']) == expected['candidate_experience_sha256']
        assert result['reward'] == summary['per_case'][row['index']]['candidate_reward']
        proofs.append(dict(index=row['index'], case=row['case'], exact_replay=True, reward=result['reward'], calls=result['model_calls_replayed']))
        if len(proofs) % 16 == 0:
            print(json.dumps(dict(audited=len(proofs))), flush=True)
    report = dict(passed=True, n=114, source_sha256=sha(out / 'PROTOCOL.json'), summary_sha256=sha(out / 'SUMMARY.json'),
                  parent_audit_sha256=p['parent_audit_sha256'], new_calls=summary['new_calls'], new_tokens=summary['new_tokens'],
                  unknown=0, actual_cost_cny=None, candidate_paths_replayed=len(proofs), cases=proofs,
                  limitations=p['limitations'])
    save(out / 'OFFLINE_AUDIT.json', report)
    save(ROOT / 'reports/TAU2_UNANSWERED_CHECK114_LIVE_AUDIT_20261117.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'cases'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'batch', 'audit'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.phase == 'batch':
        batch(out, args.limit)
    else:
        (prepare if args.phase == 'prepare' else audit)(out)
