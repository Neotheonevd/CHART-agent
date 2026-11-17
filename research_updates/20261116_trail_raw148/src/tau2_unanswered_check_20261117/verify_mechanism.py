"""Offline native dependency test; this is not an adaptive benchmark score."""
from bounded_followup import *
from contextlib import ExitStack
from copy import deepcopy
import argparse
import json
import socket
from unittest.mock import patch
from adapter import SimulationRun, save, digest, NATIVE
from delete_realized_actions import run_variant


def main(out):
    assert out.is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True, exist_ok=False)
    case = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01/task_d9c7ca300a94fcf5'
    source = case / 'full_learning'
    pins = {key.replace('\\', '/'): value for key, value in load(case / 'PAIR_FROZEN.json')['files'].items()}
    for name in ('LIVE_TRAJECTORY.json', 'EVALUATED_SIMULATION.json'):
        assert sha(source / name) == pins['full_learning/' + name]
    public = recorded_public_prefix()
    assert original.next_check(public) is None
    proposal = next_check(public)
    assert proposal['check'] == 'wifi_calling'
    safe = N.Task.model_validate(load(case / 'INFERENCE_TASK.json'))
    task = N.Task.model_validate(load(case / 'EVALUATOR_PRIVATE_TASK.json'))
    simulation = SimulationRun.model_validate(load(source / 'EVALUATED_SIMULATION.json'))
    cut = next(i for i, message in enumerate(simulation.messages)
               if message.role == 'assistant' and any(call.name == 'transfer_to_human_agents'
                                                     for call in message.tool_calls or ()))
    initial = safe.initial_state.message_history or [] if safe.initial_state else []
    continuation = simulation.messages[len(initial):cut]
    actions = []
    recorded_responses = []
    for message in continuation:
        if message.role in ('assistant', 'user') and message.tool_calls:
            actions.extend((len(actions) + j, deepcopy(call)) for j, call in enumerate(message.tool_calls))
        elif message.role == 'tool':
            recorded_responses.append(message)
    assert len(actions) == len(recorded_responses)
    read_index = len(actions)
    read = N.messages.ToolCall(id='mechanism_wifi_read', name='check_wifi_calling_status', arguments={}, requestor='user')
    toggle_index = read_index + 1
    toggle = N.messages.ToolCall(id='mechanism_wifi_toggle', name='toggle_wifi_calling', arguments={}, requestor='user')
    policy = N.get_environment().get_policy()
    assert 'Wi-Fi Calling' in policy or 'Wi-Fi calling' in policy
    protocol = dict(case='task_d9c7ca300a94fcf5', source_simulation_sha256=sha(source / 'EVALUATED_SIMULATION.json'),
                    public_history_sha256=digest([m.model_dump(mode='json') for m in public]),
                    proposal=proposal, policy_sha256=digest(policy), code_sha256=sha(Path(__file__)),
                    candidate_sha256=sha(OWN / 'bounded_followup.py'),
                    scope='One exposed development failure. Source rule proposes read-only wifi_calling check from public history. '
                          'Fresh native user-tool observation then justifies a scripted device-state intervention. '
                          'All prior realized actions are held fixed. No inference sees hidden task assertions or desired actions.',
                    score_limit='Environmental dependency experiment; not an agent-generated continuation, new task accuracy, '
                                'automatic repair performance, or evidence that learning alone caused the original failure.')
    save(out / 'PROTOCOL.json', protocol)
    with ExitStack() as stack:
        for method in ('connect', 'connect_ex'):
            stack.enter_context(patch.object(socket.socket, method, side_effect=AssertionError('No network in mechanism experiment')))
        baseline = run_variant(task, initial, actions)
        assert baseline['environment_reward'] == simulation.reward_info.reward == 0
        for new, old in zip(baseline['steps'], recorded_responses):
            assert new['response']['content'] == old.content
            assert new['response'].get('error') == old.error
        observed = run_variant(task, initial, actions + [(read_index, read)])
        observed_text = observed['steps'][-1]['response']['content']
        assert 'ON' in observed_text and observed['environment_reward'] == 0
        successful_actions = actions + [(read_index, read), (toggle_index, toggle)]
        repaired = run_variant(task, initial, successful_actions)
        assert repaired['environment_reward'] == 1
        back = deepcopy(toggle)
        back.id = 'mechanism_wifi_reverse'
        reversed_again = run_variant(task, initial, successful_actions + [(toggle_index + 1, back)])
        assert reversed_again['environment_reward'] == 0
        toggle_alone = run_variant(task, initial, [(0, deepcopy(toggle))])
        assert toggle_alone['environment_reward'] == 0
        variants = dict(recorded=baseline, read_only=observed, read_and_toggle=repaired,
                        toggle_back_on=reversed_again, toggle_alone_from_initial=toggle_alone)
        material = [step for step in repaired['steps'] if step['state_changed']]
        deletions = []
        for step in material:
            variant = run_variant(task, initial, successful_actions, drop=(step['index'],))
            variants['drop_' + str(step['index'])] = variant
            deletions.append(dict(index=step['index'], name=step['name'], requestor=step['requestor'],
                                  environment_reward=variant['environment_reward']))
    for name, value in variants.items():
        save(out / (name + '.json'), value)
    report = dict(passed=True, model_calls=0, original_environment_reward=baseline['environment_reward'],
                  read_only_environment_reward=observed['environment_reward'], observed_wifi_calling=observed_text,
                  read_and_toggle_environment_reward=repaired['environment_reward'],
                  toggle_back_environment_reward=reversed_again['environment_reward'],
                  toggle_alone_environment_reward=toggle_alone['environment_reward'],
                  original_tool_responses_exactly_replayed=len(recorded_responses),
                  material_action_deletions=deletions, proposal=proposal,
                  protocol_sha256=sha(out / 'PROTOCOL.json'),
                  file_pins={path.name: sha(path) for path in out.glob('*.json')},
                  limit=protocol['score_limit'])
    save(out / 'RESULT.json', report)
    save(ROOT / 'reports/TAU2_UNANSWERED_WIFI_MECHANISM_20261117.json', report)
    print(json.dumps({key: value for key, value in report.items() if key != 'file_pins'}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.out.resolve())
