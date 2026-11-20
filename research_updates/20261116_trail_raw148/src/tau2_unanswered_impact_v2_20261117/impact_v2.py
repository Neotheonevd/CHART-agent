"""Separate native-path changes from post-task feedback changes, all114."""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'tau2_unanswered_check_20261117'))
from bounded_followup import *
from adapter import *
import argparse
import socket
import study_full as parent

BASE = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'
OLD = ROOT / 'runs/tau2_unanswered_check114_impact_20261117_01'


def prepare(out):
    _, rows = parent.verify(BASE)
    diagnosis = load(ROOT / 'reports/TAU2_UNANSWERED_CHECK_TRACE_ONLY_DIAGNOSIS_20261117.json')
    assert diagnosis['native_path_exactly_replayed'] and diagnosis['changed_persistent_fields'] == ['switch_examples']
    assert out.is_relative_to(ROOT / 'runs') and len(rows) == 114
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(n=114, parent=str(BASE), parent_protocol_sha256=sha(BASE / 'PROTOCOL.json'),
                    parent_amendment_sha256=sha(BASE / 'AUDIT_AMENDMENT.json'), cohort_sha256=sha(BASE / 'COHORT.json'),
                    code={str(file.relative_to(ROOT)): sha(file) for file in
                          (CODE / 'impact_v2.py', CODE / 'diagnose_state.py',
                           ROOT / 'src/tau2_unanswered_check_20261117/bounded_followup.py')},
                    correction='Same frozen bounded_followup guard. No inference source change after first impact study.',
                    amendment='The first offline probe stopped at index113 because identical native trajectories can yield '
                              'different source final_feedback/switch_examples under the changed next_check function. '
                              'Record this as a post-task feedback/state difference, not an unknown task outcome or an unchanged learning stream. '
                              'Keep first source/protocol/partial progress; repeat only offline all114 verification.',
                    prior_probe_protocol_sha256=sha(OLD / 'PROTOCOL.json'), prior_probe_progress_sha256=sha(OLD / 'PROGRESS.json'),
                    state='Each case uses exact original full-learning before-task state; no candidate state is propagated to later cases. '
                          'Candidate rule remains active through both native rollout and final feedback.',
                    effect='Classify native request/action divergence separately from feedback/after-state difference. '
                           'Only fully identical native/model/evaluator paths may reuse scores. Changed paths remain unknown.',
                    max_new_model_calls=0, score_limit='Offline path/feedback impact only; not a new independent learning stream or benchmark accuracy.')
    save(out / 'PROTOCOL.json', protocol)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    print(json.dumps(dict(prepared=True, n=114, new_model_calls=0)))


def verify(out):
    p = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    assert sha(BASE / 'PROTOCOL.json') == p['parent_protocol_sha256']
    assert sha(BASE / 'AUDIT_AMENDMENT.json') == p['parent_amendment_sha256']
    assert sha(BASE / 'COHORT.json') == p['cohort_sha256']
    assert sha(OLD / 'PROTOCOL.json') == p['prior_probe_protocol_sha256']
    assert sha(OLD / 'PROGRESS.json') == p['prior_probe_progress_sha256']
    for file, pin in p['code'].items():
        assert sha(ROOT / file) == pin
    _, rows = parent.verify(BASE)
    return p, rows


def probe(out):
    p, rows = verify(out)
    audit = load(BASE / 'OFFLINE_AUDIT.json')
    assert audit['passed'] and audit['completed_pairs'] == 114 and audit['pairs_sha256'] == sha(BASE / 'PAIRS.json')
    assert not (out / 'STARTED.json').exists()
    save(out / 'STARTED.json', dict(parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'), n=114))
    old_function = original.next_check
    modules = [importlib.import_module(name) for name in BINDINGS]
    assert all(module.next_check is old_function for module in modules)
    records = []
    for row in rows:
        branch = BASE / row['case'] / 'full_learning'
        cp = checkpoint(branch)
        stream = PlannerExperience(PROFILE)
        vars(stream).update(unpack(cp['before']['state']))
        assert snapshot(stream) == cp['before']
        safe = N.Task.model_validate(load(branch.parent / 'INFERENCE_TASK.json'))
        task = N.Task.model_validate(load(branch.parent / 'EVALUATOR_PRIVATE_TASK.json'))
        events = []

        def traced(history, learned_routes=None):
            old, new = old_function(history, learned_routes), next_check(history, learned_routes)
            if old != new:
                events.append(dict(public_messages=len(history), old=old, new=new,
                                   public_history_sha256=digest([m.model_dump(mode='json') for m in history])))
            return new

        mismatch, result = None, None
        with ExitStack() as stack:
            for name in ('connect', 'connect_ex'):
                stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline impact probe')))
            for module in modules:
                stack.enter_context(patch.object(module, 'next_check', traced))
            try:
                result = replay_branch(branch, safe, task, stream, row['index'], True, policy_probe=True)
            except ReplayMismatch as exc:
                mismatch = exc.kind
        assert mismatch is None or events
        record = dict(index=row['index'], case=row['case'], path_changed=mismatch is not None,
                      first_divergence_kind=mismatch, candidate_rule_events=events,
                      candidate_score_known=mismatch is None,
                      exact_cached_parent_reward=result['reward'] if result else None,
                      candidate_experience_sha256=digest(result['experience']) if result else None,
                      feedback_changed=None, after_state_changed_fields=None)
        if result:
            actual = result['experience']
            assert actual['before'] == cp['before']
            left, right = unpack(cp['after']['state']), unpack(actual['after']['state'])
            record['feedback_changed'] = actual['native_feedback'] != cp['native_feedback']
            record['after_state_changed_fields'] = [key for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]
            record['after_policy_equal'] = actual['after']['policy_hash'] == cp['after']['policy_hash']
            assert not record['after_state_changed_fields'] or events
        records.append(record)
        save(out / 'RECORDS_PARTIAL.json', records)
        save(out / 'PROGRESS.json', dict(processed=len(records), changed=sum(x['path_changed'] for x in records)))
        if len(records) % 16 == 0 or len(records) == 114:
            print(json.dumps(load(out / 'PROGRESS.json')), flush=True)
    report = dict(passed=True, n=114, model_calls=0, unchanged=sum(not x['path_changed'] for x in records),
                  changed_cases=[x['case'] for x in records if x['path_changed']],
                  feedback_only_cases=[x['case'] for x in records if not x['path_changed'] and x['after_state_changed_fields']],
                  per_case=records, parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'),
                  protocol_sha256=sha(out / 'PROTOCOL.json'), limit=p['score_limit'], amendment=p['amendment'])
    save(out / 'RESULT.json', report)
    save(out / 'DONE.json', dict(passed=True, n=114, result_sha256=sha(out / 'RESULT.json')))
    save(ROOT / 'reports/TAU2_UNANSWERED_CHECK114_IMPACT_20261117.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'per_case'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'probe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else probe)(args.out.resolve())
