"""Audit the known budget stop without fabricating the unrun task outcomes."""
import sys
from pathlib import Path
CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE.parent / 'tau2_permission_live_20261117'))
import study as S
from study import *
from collections import Counter
from tau2.evaluator.evaluator_env import EnvironmentEvaluator


def audit_capped(folder, row, p):
    value = load(folder / 'CASE_SUMMARY.json')
    assert value['status'] == 'transport_stopped' and value['error_type'] == 'role_call_budget'
    assert value['roles']['user'] == p['role_call_caps']['user'] == 60 and not value['unknown_reserved_tokens']
    original = load(folder / 'LAST_TRAJECTORY.json')
    assert original['sha256'] == digest(original['messages'])
    classes = {'assistant': N.messages.AssistantMessage, 'user': N.messages.UserMessage, 'tool': N.messages.ToolMessage}
    messages = [classes[item['role']].model_validate(item) for item in original['messages']]
    safe = N.Task.model_validate(load(BASE / row['case'] / 'INFERENCE_TASK.json'))
    task = N.Task.model_validate(load(BASE / row['case'] / 'EVALUATOR_PRIVATE_TASK.json'))

    class Capped(C.SequenceReplay):
        def __init__(self, path):
            super().__init__(path)
            self.roles, self.blocked = Counter(), False

        def generate(self, model, messages, tools=None, tool_choice=None, **kwargs):
            role = kwargs['audit_role']
            if self.index == len(self.calls):
                assert role == 'user' and self.roles[role] == 60
                self.blocked = True
                self.blocked_body_sha256 = digest(self.provider.prepare(C.request(model, messages, tools, tool_choice, **kwargs))[0])
                raise StopNativeCase('role_call_budget')
            answer = super().generate(model, messages, tools, tool_choice, **kwargs)
            self.roles[role] += 1
            return answer

    bridge = Capped(folder)
    stream = C.starting_stream(row)
    env = N.get_environment()
    agent, user = participants(safe, env)
    assert dict(agent=agent.system_prompt, user=user.system_prompt) == load(folder / 'INITIAL_PROMPTS.json')

    class Exact(API.Orchestrator):
        def align(self, start):
            assert len(self.trajectory) <= len(messages)
            for index in range(start, len(self.trajectory)):
                assert comparable(self.trajectory[index]) == comparable(messages[index]), index
                self.trajectory[index].timestamp = messages[index].timestamp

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
        with S.candidate(), S.integration.active(unanswered=True), ExitStack() as guard:
            for name in ('connect', 'connect_ex'):
                guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('Offline capped replay')))
            with UUIDTape(folder / 'UUID_TAPE.json', replay=True) as tape, stream.dispatch():
                try:
                    orch.run()
                except StopNativeCase as exc:
                    assert exc.kind == 'role_call_budget'
                else:
                    raise AssertionError('Capped case unexpectedly completed')
                assert tape.index == len(tape.values)
            assert bridge.blocked and bridge.index == len(bridge.calls) == value['calls']
            assert len(orch.trajectory) == len(messages)
            reward = EnvironmentEvaluator.calculate_reward(N.get_environment, task, orch.trajectory, solo_mode=False)
            assert reward.reward == 0
    finally:
        ROUTER.current = None
    network = verify_network(folder / 'network')
    assert len(network['ids']) == value['new_calls'] and network['tokens'] == value['new_tokens']
    from v28_rsi.tau2_persistent_repair import PERMISSION_CHECK
    public = visible_messages(orch.trajectory)
    checks = [index for index, message in enumerate(public) if message.role == 'assistant' and message.content == PERMISSION_CHECK]
    return dict(passed=True, case=row['case'], replayed_model_calls=bridge.index, new_calls=value['new_calls'],
                new_tokens=value['new_tokens'], roles=dict(bridge.roles), exact_budget_stop=True,
                blocked_body_sha256=bridge.blocked_body_sha256, environment_component_reward=reward.reward,
                repeated_bound_permission_questions=len(checks), question_turns=checks,
                full_official_completed_score=None, unknown_api_requests=0)


def main(out):
    p, rows = S.verify(out)
    summary, done = load(out / 'SUMMARY.json'), load(out / 'COMPLETED.json')
    assert summary['error'] == 'unscored_role_call_budget' and not summary['unknown_reserved_tokens']
    assert len(done) == 20 and [x['index'] for x in done] == p['changed_indices'][:20]
    assert all(x['status'] == 'scored' for x in done[:-1])
    proofs = []
    with S.candidate():
        for item in done[:-1]:
            folder = out / item['case']
            for file, pin in load(folder / 'CASE_FROZEN.json')['files'].items():
                assert sha(folder / file) == pin
            result = C.replay_case(folder, rows[item['index']])
            assert result['reward'] == item['reward']
            proofs.append(dict(case=item['case'], reward=item['reward'], calls=result['model_calls_replayed']))
    stopped = audit_capped(out / done[-1]['case'], rows[done[-1]['index']], p)
    assert sum(item['new_calls'] for item in done) == summary['new_calls'] == 322
    assert sum(item['new_tokens'] for item in done) == summary['new_tokens'] == 2202452
    impact = load(IMPACT / 'RESULT.json')
    unchanged = impact['variants'][VARIANT]['unchanged']
    assert unchanged == 81 and summary['scored'] == unchanged + len(proofs) == 100
    result = dict(passed=True, n=114, completed_successes=summary['candidate_solved'], completed_native_paths=100,
                  newly_replayed_completed_paths=len(proofs), unchanged_paths_verified_in_frozen_impact=unchanged,
                  known_budget_failures=1, never_attempted_changed_cases=13, full_cohort_score=None,
                  success_upper_bound_under_frozen_budget=113, parent_successes=113,
                  new_calls=322, new_tokens=2202452, unknown_api_requests=0, actual_cost_cny=None,
                  stopped_case=stopped, completed_cases=proofs,
                  source_protocol_sha256=sha(out / 'PROTOCOL.json'), summary_sha256=sha(out / 'SUMMARY.json'),
                  impact_sha256=sha(IMPACT / 'RESULT.json'), code_sha256=sha(Path(__file__)),
                  decision='Reject as a complete accuracy improvement: the known budget failure means even13 remaining successes cannot exceed113. '
                           'Preserve all13 unrun outcomes as unknown; never report100/100 or an invented complete113/114.',
                  next='Fix action-identity mismatch: canonical permissions question is rewritten to an app-bound alias, so the exact-text one-check guard misses it. '
                       'Keep unknown permissions unknown; do not conceal the loop by marking unobserved SMS clear or denied.')
    save(out / 'STOP_AUDIT.json', result)
    save(ROOT / 'reports/TAU2_PERMISSION_COMPLETENESS_STOP_AUDIT_20261117.json', result)
    save(out / 'STOP_STUDY_FROZEN.json', dict(files={str(path.relative_to(out)): sha(path) for path in out.rglob('*')
                                                   if path.is_file() and path.name != 'STOP_STUDY_FROZEN.json'}))
    print(json.dumps({key: value for key, value in result.items() if key != 'completed_cases'}))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
