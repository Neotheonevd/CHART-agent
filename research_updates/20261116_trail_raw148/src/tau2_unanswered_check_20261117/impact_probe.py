"""Predeclare all114 same-checkpoint path probes without generating new responses."""
from bounded_followup import *
import argparse
import importlib
import json
import socket
from contextlib import ExitStack
from unittest.mock import patch
import study_full as parent
from adapter import save, digest, checkpoint, unpack, snapshot, PlannerExperience, PROFILE, replay_branch, ReplayMismatch

BASE = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'


def prepare(out):
    assert out.is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True, exist_ok=False)
    _, rows = parent.verify(BASE)
    protocol = dict(n=114, parent=str(BASE), parent_protocol_sha256=sha(BASE / 'PROTOCOL.json'),
                    parent_amendment_sha256=sha(BASE / 'AUDIT_AMENDMENT.json'),
                    cohort_sha256=sha(BASE / 'COHORT.json'),
                    code={str(path.relative_to(ROOT)): sha(path) for path in
                          (OWN / 'bounded_followup.py', OWN / 'test_followup.py', Path(__file__))},
                    intervention='Only allow one canonical focused question when a prior noncanonical question has no observed answer. '
                                 'Retain original partial/pending freshness checks, exact canonical-question loop guard, '
                                 'goal-outcome checks and explicit human-transfer handling.',
                    population='All114 fixed official tasks, no outcome-based eligibility or deletion.',
                    state='Use each chronological original full-learning before-task checkpoint identically; '
                          'this isolates the correction under fixed parent policies and is not a new autonomous learning stream.',
                    effect='Replay native source/environment with exact recorded model responses. '
                           'Report first path divergence as unknown candidate outcome, never inherit the parent score for changed paths.',
                    score_limit='Offline impact screening only. No new accuracy, independent rollout or generalization claim.',
                    max_new_model_calls=0)
    assert len(rows) == 114
    save(out / 'PROTOCOL.json', protocol)
    save(out / 'PROTOCOL_FROZEN.json', dict(sha256=sha(out / 'PROTOCOL.json')))
    print(json.dumps(dict(prepared=True, n=114, max_new_model_calls=0, waits_for='independent full114 parent audit')))


def verify(out):
    protocol = load(out / 'PROTOCOL.json')
    assert sha(out / 'PROTOCOL.json') == load(out / 'PROTOCOL_FROZEN.json')['sha256']
    assert sha(BASE / 'PROTOCOL.json') == protocol['parent_protocol_sha256']
    assert sha(BASE / 'AUDIT_AMENDMENT.json') == protocol['parent_amendment_sha256']
    assert sha(BASE / 'COHORT.json') == protocol['cohort_sha256']
    for path, pin in protocol['code'].items():
        assert sha(ROOT / path) == pin
    _, rows = parent.verify(BASE)
    return protocol, rows


def probe(out):
    protocol, rows = verify(out)
    audit = load(BASE / 'OFFLINE_AUDIT.json')
    assert audit['passed'] and audit['completed_pairs'] == 114 and audit['pairs_sha256'] == sha(BASE / 'PAIRS.json')
    assert not (out / 'STARTED.json').exists()
    save(out / 'STARTED.json', dict(parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'), n=114))
    original_function = original.next_check
    modules = [importlib.import_module(name) for name in BINDINGS]
    assert all(module.next_check is original_function for module in modules)
    records = []
    for row in rows:
        folder = BASE / row['case']
        branch = folder / 'full_learning'
        frozen = checkpoint(branch)
        stream = PlannerExperience(PROFILE)
        vars(stream).update(unpack(frozen['before']['state']))
        assert snapshot(stream) == frozen['before']
        safe = N.Task.model_validate(load(folder / 'INFERENCE_TASK.json'))
        task = N.Task.model_validate(load(folder / 'EVALUATOR_PRIVATE_TASK.json'))
        changes = []

        def traced(history, learned_routes=None):
            old = original_function(history, learned_routes)
            new = next_check(history, learned_routes)
            if old != new:
                changes.append(dict(public_messages=len(history), old=old, new=new,
                                    public_history_sha256=digest([message.model_dump(mode='json') for message in history])))
            return new

        mismatch = None
        with ExitStack() as stack:
            for name in ('connect', 'connect_ex'):
                stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('No network in path impact probe')))
            for module in modules:
                stack.enter_context(patch.object(module, 'next_check', traced))
            try:
                value = replay_branch(branch, safe, task, stream, row['index'], True, policy_probe=True)
            except ReplayMismatch as exc:
                mismatch = exc.kind
            else:
                assert value['experience'] == frozen
        assert mismatch is None or changes, 'A path changed without the candidate rule returning a different check'
        record = dict(index=row['index'], case=row['case'], path_changed=mismatch is not None,
                      first_divergence_kind=mismatch, candidate_rule_events=changes,
                      candidate_score_known=mismatch is None,
                      exact_cached_parent_reward=value['reward'] if mismatch is None else None,
                      parent_checkpoint_sha256=sha(branch / ('EXPERIENCE_TYPED.json' if (branch / 'EXPERIENCE_TYPED.json').exists() else 'EXPERIENCE.json')))
        records.append(record)
        save(out / 'PROGRESS.json', dict(processed=len(records), changed=sum(x['path_changed'] for x in records)))
        if len(records) % 16 == 0 or len(records) == 114:
            print(json.dumps(dict(processed=len(records), changed=sum(x['path_changed'] for x in records))), flush=True)
    report = dict(passed=True, n=114, model_calls=0, unchanged=sum(not x['path_changed'] for x in records),
                  changed_cases=[x['case'] for x in records if x['path_changed']], per_case=records,
                  parent_audit_sha256=sha(BASE / 'OFFLINE_AUDIT.json'), protocol_sha256=sha(out / 'PROTOCOL.json'),
                  limit=protocol['score_limit'])
    save(out / 'RESULT.json', report)
    save(out / 'DONE.json', dict(passed=True, processed=114, result_sha256=sha(out / 'RESULT.json')))
    save(ROOT / 'reports/TAU2_UNANSWERED_CHECK114_IMPACT_20261117.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'per_case'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=('prepare', 'probe'))
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    (prepare if args.phase == 'prepare' else probe)(args.out.resolve())
