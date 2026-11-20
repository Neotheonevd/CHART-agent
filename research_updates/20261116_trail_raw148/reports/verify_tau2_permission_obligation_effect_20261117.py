"""Post-seal action deletion, with later tool choices held fixed; no model calls."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/tau2_permission_obligation_20261117'))
import study_obligation as S
from delete_realized_actions import run_variant

RUN = ROOT / 'runs/tau2_permission_obligation114_live_20261117_01'


def actions(folder, initial):
    sim = S.SimulationRun.model_validate(S.load(folder / 'EVALUATED_SIMULATION.json'))
    calls, replies = [], []
    for message in sim.messages[len(initial):]:
        if message.role in ('assistant', 'user'):
            for call in message.tool_calls or []:
                calls.append((len(calls), S.deepcopy(call)))
        elif message.role == 'tool':
            replies.append(message)
    assert len(calls) == len(replies)
    return calls, replies


def main(out):
    audit = S.load(RUN / 'OFFLINE_AUDIT.json')
    assert audit['passed'] and audit['n'] == 114
    S.sealed(RUN, 'STUDY_FROZEN.json')
    wins = audit['paired']['progress_parent']['wins']
    assert wins
    protocol = dict(source_audit_sha256=S.sha(RUN / 'OFFLINE_AUDIT.json'), cases=wins,
                    code_sha256=S.sha(Path(__file__)), environment_runner_sha256=S.sha(ROOT / 'src/tau2_native_live_20261116/delete_realized_actions.py'),
                    model_calls=0, selection='All wins versus the immediately preceding progress policy, after scoring was sealed.',
                    intervention='Delete each newly executed SMS/storage grant action absent from the corresponding failed parent. Keep all other realized action choices/order fixed and execute original native tools afresh.',
                    limitation='Environmental dependency in a realized sequence only. Not an adaptive agent counterfactual, unique attribution, independent policy ablation, or a new benchmark score.')
    assert out.is_relative_to(ROOT / 'runs') and not out.exists()
    out.mkdir(parents=True)
    S.save(out / 'PROTOCOL.json', protocol)
    records = []
    rows = S.load(S.BASE / 'COHORT.json')
    with S.ExitStack() as guards:
        for name in ('connect', 'connect_ex'):
            guards.enter_context(S.patch.object(S.socket.socket, name, side_effect=AssertionError('No API in action deletion')))
        for case in wins:
            row = next(row for row in rows if row['case'] == case)
            parent = S.reference_folder(row)
            task = S.N.Task.model_validate(S.load(S.BASE / case / 'EVALUATOR_PRIVATE_TASK.json'))
            safe = S.N.Task.model_validate(S.load(S.BASE / case / 'INFERENCE_TASK.json'))
            initial = safe.initial_state.message_history or [] if safe.initial_state else []
            full_calls, full_replies = actions(RUN / case, initial)
            old_calls, old_replies = actions(parent, initial)
            old_permissions = {call.arguments.get('permission') for _, call in old_calls if call.name == 'grant_app_permission'}
            selected = [(i, call) for i, call in full_calls if call.name == 'grant_app_permission'
                        and call.arguments.get('permission') in ('sms', 'storage')
                        and call.arguments.get('permission') not in old_permissions]
            assert selected
            reference_results = {}
            for label, calls, replies, reward in (('candidate', full_calls, full_replies, 1), ('parent', old_calls, old_replies, 0)):
                result = run_variant(task, initial, calls)
                assert result['environment_reward'] == reward
                assert len(result['steps']) == len(replies)
                for actual, expected in zip(result['steps'], replies, strict=True):
                    assert actual['response']['content'] == expected.content and actual['response'].get('error') == expected.error
                S.save(out / case / (label + '.json'), result)
                reference_results[label] = dict(environment_reward=result['environment_reward'], exact_tool_replies=len(replies))
            drops = []
            for index, call in selected:
                result = run_variant(task, initial, full_calls, drop=(index,))
                S.save(out / case / ('drop_' + str(index) + '.json'), result)
                drops.append(dict(action_index=index, requestor=call.requestor, name=call.name,
                                  arguments=call.arguments, environment_reward=result['environment_reward']))
            records.append(dict(case=case, references=reference_results, deletions=drops))
    result = dict(passed=True, n=len(records), cases=records, model_calls=0,
                  protocol_sha256=S.sha(out / 'PROTOCOL.json'), source_audit_sha256=protocol['source_audit_sha256'],
                  limitation=protocol['limitation'])
    S.save(out / 'RESULT.json', result)
    S.save(out / 'FROZEN.json', dict(files={str(f.relative_to(out)): S.sha(f) for f in out.rglob('*') if f.is_file()}))
    S.save(ROOT / 'reports/TAU2_PERMISSION_OBLIGATION_EFFECT_20261117.json', result)
    print(S.json.dumps(result))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
