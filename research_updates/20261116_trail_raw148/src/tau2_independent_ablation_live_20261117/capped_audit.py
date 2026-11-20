"""Verify a known local resource stop without assigning a nonexistent ALL score."""
import sys
from pathlib import Path
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_independent_ablation_20261117'))
import probe_ablations as AB
from probe_ablations import *
from collections import Counter
from tau2.evaluator.evaluator_env import EnvironmentEvaluator


def audit_capped(folder, row, p, active_context):
    value = load(folder / 'CASE_SUMMARY.json')
    assert value['status'] == 'transport_stopped'
    assert value['error_type'] in ('role_call_budget', 'role_token_budget')
    assert value['reward'] is None and not value['unknown_reserved_tokens']
    source = load(folder / 'LAST_TRAJECTORY.json')
    assert source['sha256'] == digest(source['messages'])
    classes = {'assistant': N.messages.AssistantMessage, 'user': N.messages.UserMessage,
               'tool': N.messages.ToolMessage, 'system': N.messages.SystemMessage}
    original = [classes[item['role']].model_validate(item) for item in source['messages']]
    safe = N.Task.model_validate(load(BASE / row['case'] / 'INFERENCE_TASK.json'))
    task = N.Task.model_validate(load(BASE / row['case'] / 'EVALUATOR_PRIVATE_TASK.json'))

    class Capped(C.SequenceReplay):
        def __init__(self, path):
            super().__init__(path)
            self.roles, self.tokens, self.blocked = Counter(), Counter(), False

        def generate(self, model, messages, tools=None, tool_choice=None, **kwargs):
            req = C.request(model, messages, tools, tool_choice, **kwargs)
            role = kwargs['audit_role']
            body, reserve = self.provider.prepare(req)
            if self.index == len(self.calls):
                kind = value['error_type']
                if kind == 'role_call_budget':
                    assert self.roles[role] == p['role_call_caps'][role]
                else:
                    assert self.tokens[role] + reserve > p['role_token_caps'][role]
                self.blocked = True
                self.blocked_role, self.blocked_body_sha256 = role, digest(body)
                raise StopNativeCase(kind)
            assert self.roles[role] < p['role_call_caps'][role]
            assert self.tokens[role] + reserve <= p['role_token_caps'][role]
            assert sum(self.tokens.values()) + reserve <= p['max_native_tokens']
            answer = super().generate(model, messages, tools, tool_choice, **kwargs)
            self.roles[role] += 1
            self.tokens[role] += answer.usage['total_tokens']
            return answer

    bridge = Capped(folder)
    stream, env = C.starting_stream(row), N.get_environment()
    agent, user = participants(safe, env)
    assert dict(agent=agent.system_prompt, user=user.system_prompt) == load(folder / 'INITIAL_PROMPTS.json')

    class Exact(API.Orchestrator):
        def align(self, start):
            assert len(self.trajectory) <= len(original)
            for index in range(start, len(self.trajectory)):
                assert comparable(self.trajectory[index]) == comparable(original[index]), index
                self.trajectory[index].timestamp = original[index].timestamp

        def initialize(self):
            super().initialize()
            self.align(0)

        def step(self):
            start = len(self.trajectory)
            super().step()
            self.align(start)

    orch = Exact(domain='telecom', agent=agent, user=user, environment=env, task=safe,
                 max_steps=200, max_errors=10, seed=300)
    ROUTER.current = bridge
    try:
        with active_context(), ExitStack() as guard:
            for name in ('connect', 'connect_ex'):
                guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline cap audit')))
            with UUIDTape(folder / 'UUID_TAPE.json', replay=True) as tape, stream.dispatch():
                try:
                    orch.run()
                except StopNativeCase as exc:
                    assert exc.kind == value['error_type']
                else:
                    raise AssertionError('Capped path unexpectedly completed')
                assert tape.index == len(tape.values)
            assert bridge.blocked and bridge.index == len(bridge.calls) == value['calls']
            assert len(orch.trajectory) == len(original)
            assert sum(bridge.tokens.values()) == value['tokens']
            env_result = EnvironmentEvaluator.calculate_reward(N.get_environment, task, orch.trajectory, solo_mode=False)
    finally:
        ROUTER.current = None
    if value['new_calls']:
        network = verify_network(folder / 'network')
        assert len(network['ids']) == value['new_calls'] and network['tokens'] == value['new_tokens']
    return dict(passed=True, case=row['case'], exact_budget_stop=True, budget_kind=value['error_type'],
                blocked_role=bridge.blocked_role, blocked_body_sha256=bridge.blocked_body_sha256,
                calls=bridge.index, tokens=sum(bridge.tokens.values()), roles=dict(bridge.roles),
                environment_component_reward=env_result.reward, official_completed_ALL_score=None,
                completed_success_under_budget=False, unknown_api_requests=0,
                interpretation='Known cap reached before another dispatch; no replayed request or token was omitted. '
                               'This is a failure to complete within the frozen resource cap. The environment component '
                               'is diagnostic, not a fabricated complete native ALL score.')
