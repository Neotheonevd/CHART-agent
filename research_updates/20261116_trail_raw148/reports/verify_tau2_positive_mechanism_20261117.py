"""Post-seal native action-dependency check for the learning-arm win."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/tau2_full_ceri_types_20261117'))
from adapter import *
from delete_realized_actions import run_variant
import socket


def main(out):
    assert out.is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True, exist_ok=False)
    folder = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01/task_6857410b2bbd61cd'
    frozen = load(folder / 'PAIR_FROZEN.json')
    assert frozen['branches']['full_learning']['reward'] == 1 and frozen['branches']['frozen_learning']['reward'] == 0
    for name, pin in frozen['files'].items():
        assert sha(folder / name) == pin
    task = N.Task.model_validate(load(folder / 'EVALUATOR_PRIVATE_TASK.json'))
    safe = N.Task.model_validate(load(folder / 'INFERENCE_TASK.json'))
    initial = safe.initial_state.message_history or [] if safe.initial_state else []
    all_actions, responses = {}, {}
    for arm in ('full_learning', 'frozen_learning'):
        sim = SimulationRun.model_validate(load(folder / arm / 'EVALUATED_SIMULATION.json'))
        actions, replies = [], []
        for message in sim.messages[len(initial):]:
            if message.role in ('assistant', 'user'):
                for call in message.tool_calls or []:
                    actions.append((len(actions), deepcopy(call)))
            elif message.role == 'tool':
                replies.append(message)
        assert len(actions) == len(replies)
        all_actions[arm], responses[arm] = actions, replies
    chosen = [(i, call) for i, call in all_actions['full_learning'] if call.name == 'enable_roaming']
    assert len(chosen) == 1 and not any(c.name == 'enable_roaming' for _, c in all_actions['frozen_learning'])
    index, action = chosen[0]
    protocol = dict(case='task_6857410b2bbd61cd', pair_sha256=sha(folder / 'PAIR_FROZEN.json'),
                    code_sha256=sha(Path(__file__)), action='enable_roaming', action_index=index,
                    scope='Hold completed realized actions fixed, delete observed enable_roaming from successful trajectory '
                          'and append its same native action to unsuccessful trajectory. No model call, adaptive continuation or policy adaptation.',
                    limitation='Environment dependency only; this does not establish that learning uniquely generated the action '
                               'or that a fresh model continuation would perform it. The two original paths were not prefix-coupled.')
    save(out / 'PROTOCOL.json', protocol)
    with ExitStack() as stack:
        for name in ('connect', 'connect_ex'):
            stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('No network in mechanism check')))
        results = {arm: run_variant(task, initial, actions) for arm, actions in all_actions.items()}
        for arm in results:
            assert results[arm]['environment_reward'] == frozen['branches'][arm]['reward']
            for generated, old in zip(results[arm]['steps'], responses[arm]):
                assert generated['response']['content'] == old.content and generated['response'].get('error') == old.error
        results['full_delete_roaming'] = run_variant(task, initial, all_actions['full_learning'], drop=(index,))
        addition = deepcopy(action)
        addition.id = 'postseal_mechanism_enable_roaming'
        results['frozen_add_roaming'] = run_variant(task, initial, all_actions['frozen_learning'] + [(len(all_actions['frozen_learning']), addition)])
    for name, value in results.items():
        save(out / (name + '.json'), value)
    report = dict(passed=True, model_calls=0, rewards={name: value['environment_reward'] for name, value in results.items()},
                  original_tool_responses_exactly_replayed={arm: len(value) for arm, value in responses.items()},
                  protocol_sha256=sha(out / 'PROTOCOL.json'), limitation=protocol['limitation'],
                  files={file.name: sha(file) for file in out.glob('*.json')})
    save(out / 'RESULT.json', report)
    save(ROOT / 'reports/TAU2_POSITIVE_ROAMING_MECHANISM_20261117.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'files'}))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
