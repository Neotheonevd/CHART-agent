"""Inspect the frozen probe's internal-checkpoint mismatch with no network."""
import sys
from pathlib import Path
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_unanswered_check_20261117'))
from bounded_followup import *
from adapter import *
import socket


def main():
    base = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'
    row = load(base / 'COHORT.json')[113]
    branch = base / row['case'] / 'full_learning'
    cp = checkpoint(branch)
    stream = PlannerExperience(PROFILE)
    vars(stream).update(unpack(cp['before']['state']))
    safe = N.Task.model_validate(load(branch.parent / 'INFERENCE_TASK.json'))
    task = N.Task.model_validate(load(branch.parent / 'EVALUATOR_PRIVATE_TASK.json'))
    with ExitStack() as stack:
        for name in ('connect', 'connect_ex'):
            stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('No network')))
        stack.enter_context(active())
        result = replay_branch(branch, safe, task, stream, row['index'], True, policy_probe=True)
    actual = result['experience']
    left, right = unpack(cp['after']['state']), unpack(actual['after']['state'])
    differences = [key for key in sorted(set(left) | set(right)) if left.get(key) != right.get(key)]
    report = dict(case=row['case'], index=row['index'], model_calls=0, native_path_exactly_replayed=True,
                  parent_reward=load(branch / 'CASE_SUMMARY.json')['reward'], candidate_reward=result['reward'],
                  changed_persistent_fields=differences, same_feedback=cp['native_feedback'] == actual['native_feedback'],
                  before_equal=cp['before'] == actual['before'],
                  changed_checkpoint_keys=[key for key in sorted(set(cp) | set(actual)) if cp.get(key) != actual.get(key)],
                  parent_steps=cp['steps'], candidate_steps=actual['steps'])
    save(ROOT / 'reports/TAU2_UNANSWERED_CHECK_TRACE_ONLY_DIAGNOSIS_20261117.json', report)
    print(json.dumps({key: value for key, value in report.items() if key not in ('parent_steps', 'candidate_steps')}))


if __name__ == '__main__':
    main()
