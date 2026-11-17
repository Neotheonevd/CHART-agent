"""Freeze and probe every fixed native task before any new model dispatch."""
from integration import *
from adapter import *
import argparse
import socket
import study_full as parent

CODE = Path(__file__).resolve().parent
BASE = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'
VARIANTS = ('permission_only', 'permission_and_followup')


def prepare(out):
    _, rows = parent.verify(BASE)
    audit = load(BASE / 'OFFLINE_AUDIT.json')
    assert len(rows) == 114 and audit['passed'] and audit['completed_pairs'] == 114
    assert audit['pairs_sha256'] == sha(BASE / 'PAIRS.json')
    assert out.is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True, exist_ok=False)
    paths = list(CODE.glob('*.py')) + [ROOT / 'src/tau2_unanswered_check_20261117/bounded_followup.py']
    protocol = dict(n=114, variants=list(VARIANTS), source={str(file.relative_to(ROOT)): sha(file) for file in paths},
                    parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'), parent_pairs_sha256=sha(BASE / 'PAIRS.json'),
                    parent_cohort_sha256=sha(BASE / 'COHORT.json'), max_model_calls=0,
                    intervention='Per-permission explicit observation state. Both SMS and storage must be granted to clear; '
                                 'not listed/unconfirmed remains partial; later explicit reports update each permission independently. '
                                 'Second variant additionally permits the previously tested single focused unanswered-check follow-up.',
                    selection='All fixed114 original cases, in original order. Original full-learning before-task state for every variant. '
                              'Replay exact original model responses/native actions only until first divergence; no live fallback or reward-based selection.',
                    feedback='Changed feedback/after-state on an exact native path is recorded separately. No child feedback is propagated across cases.',
                    limitations='No new accuracy. Diverged native paths have unknown candidate scores. Public development data and motivating regressions already exposed. '
                                'Conservative English parser may miss unsupported phrasing; this is a hand-coded prerequisite correction, not RSI.')
    save(out / 'PROTOCOL.json', protocol)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    print(json.dumps(dict(prepared=True, cases=114, variants=list(VARIANTS), model_calls=0)))


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    for path, pin in p['source'].items():
        assert sha(ROOT / path) == pin
    for name in ('audit', 'pairs', 'cohort'):
        file = {'audit': 'OFFLINE_AUDIT.json', 'pairs': 'PAIRS.json', 'cohort': 'COHORT.json'}[name]
        assert sha(BASE / file) == p[f'parent_{name}_sha256']
    _, rows = parent.verify(BASE)
    return p, rows


def run(out):
    p, rows = verify(out)
    assert not (out / 'STARTED.json').exists()
    save(out / 'STARTED.json', dict(n=114, protocol_sha256=sha(out / 'PROTOCOL.json')))
    records = []
    for row in rows:
        branch = BASE / row['case'] / 'full_learning'
        pair = load(branch.parent / 'PAIR_FROZEN.json')
        for name, pin in pair['files'].items():
            assert sha(branch.parent / name) == pin
        cp = checkpoint(branch)
        safe = N.Task.model_validate(load(branch.parent / 'INFERENCE_TASK.json'))
        task = N.Task.model_validate(load(branch.parent / 'EVALUATOR_PRIVATE_TASK.json'))
        item = dict(index=row['index'], case=row['case'], variants={})
        for variant in VARIANTS:
            stream = PlannerExperience(PROFILE)
            vars(stream).update(unpack(cp['before']['state']))
            assert snapshot(stream) == cp['before']
            result, mismatch = None, None
            with ExitStack() as guard:
                for name in ('connect', 'connect_ex'):
                    guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline path probe')))
                guard.enter_context(active(unanswered=variant == 'permission_and_followup'))
                try:
                    result = replay_branch(branch, safe, task, stream, row['index'], True, policy_probe=True)
                except ReplayMismatch as exc:
                    mismatch = exc.kind
            record = dict(path_changed=mismatch is not None, first_divergence_kind=mismatch,
                          candidate_score_known=mismatch is None, exact_cached_reward=result['reward'] if result else None,
                          candidate_experience_sha256=digest(result['experience']) if result else None,
                          after_state_changed_fields=None, feedback_changed=None)
            if result:
                actual = result['experience']
                assert actual['before'] == cp['before']
                left, right = unpack(cp['after']['state']), unpack(actual['after']['state'])
                record['after_state_changed_fields'] = [key for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]
                record['feedback_changed'] = actual['native_feedback'] != cp['native_feedback']
                record['after_policy_equal'] = actual['after']['policy_hash'] == cp['after']['policy_hash']
            item['variants'][variant] = record
        records.append(item)
        save(out / 'RECORDS_PARTIAL.json', records)
        progress = dict(processed=len(records), model_calls=0,
                        changed={name: sum(x['variants'][name]['path_changed'] for x in records) for name in VARIANTS})
        save(out / 'PROGRESS.json', progress)
        if len(records) % 16 == 0 or len(records) == 114:
            print(json.dumps(progress), flush=True)
    variants = {name: dict(changed_cases=[x['case'] for x in records if x['variants'][name]['path_changed']],
                           unchanged=sum(not x['variants'][name]['path_changed'] for x in records),
                           feedback_only_cases=[x['case'] for x in records if not x['variants'][name]['path_changed']
                                                and x['variants'][name]['after_state_changed_fields']]) for name in VARIANTS}
    result = dict(passed=True, n=114, model_calls=0, variants=variants, per_case=records,
                  protocol_sha256=sha(out / 'PROTOCOL.json'), parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'),
                  limitations=p['limitations'])
    save(out / 'RESULT.json', result)
    save(out / 'DONE.json', dict(passed=True, result_sha256=sha(out / 'RESULT.json')))
    save(ROOT / 'reports/TAU2_PERMISSION_COMPLETENESS114_V2_IMPACT_20261117.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'per_case'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'probe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else run)(args.out.resolve())
