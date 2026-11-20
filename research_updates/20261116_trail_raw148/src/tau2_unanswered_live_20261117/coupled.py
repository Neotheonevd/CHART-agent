"""Run one bounded follow-up correction with an exact common response prefix.

Each case starts from its frozen parent learning state. No child feedback is
carried to another case. This is a conditional intervention, not a fresh RSI
stream or an independent replication of all parent responses.
"""
import sys
from pathlib import Path
OWN = Path(__file__).resolve().parent
sys.path.insert(0, str(OWN.parent / 'tau2_unanswered_check_20261117'))
import bounded_followup as correction
import adapter as A
from adapter import *
import socket

BASE = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'
IMPACT = ROOT / 'runs/tau2_unanswered_check114_impact_20261117_02'


def request(model, messages, tools=None, tool_choice=None, **kwargs):
    assert model == 'deepseek-flash' and kwargs['audit_role'] in ('agent', 'user', 'judge')
    assert not set(kwargs) - {'audit_role', 'temperature', 'seed', 'num_retries'}
    assert kwargs.get('num_retries', 0) in (0, None) and kwargs.get('temperature', 0) == 0
    req = dict(messages=wire_messages(messages), audit_role=kwargs['audit_role'])
    if tools:
        req['tools'] = [deepcopy(tool.openai_schema) for tool in tools]
    if tool_choice is not None:
        req['tool_choice'] = tool_choice
    if kwargs['audit_role'] == 'judge':
        req['response_format'] = {'type': 'json_object'}
    return req


class CoupledBridge:
    def __init__(self, folder, parent, p, live_factory=RoleBudgetBridge):
        self.folder, self.parent, self.p = folder, parent, p
        self.replay = FullReplay(parent)
        self.live_factory, self.live = live_factory, None
        self.dry = HTTPDiagnosisProvider(HTTPConfig(response_mode='native_message', max_output_tokens=2048))
        self.cached_roles = {role: 0 for role in p['role_call_caps']}
        self.cached_tokens = {role: 0 for role in p['role_call_caps']}
        self.sequence, self.divergence = [], None

    def stop_prefix(self, reason):
        if self.divergence is None:
            self.divergence = dict(reason=reason, cached_calls=self.replay.index)
            save(self.folder / 'PREFIX_END.json', self.divergence)

    def generate(self, model, messages, tools=None, tool_choice=None, **kwargs):
        req = request(model, messages, tools, tool_choice, **kwargs)
        role = req['audit_role']
        use_cache = self.divergence is None and self.replay.index < len(self.replay.calls)
        part = self.replay.calls[self.replay.index] if use_cache else None
        if use_cache and req != load(part / 'REQUEST.json'):
            self.stop_prefix('first_different_model_request')
            use_cache = False
        if use_cache:
            _, reservation = self.dry.prepare(req)
            assert self.cached_roles[role] < self.p['role_call_caps'][role]
            assert self.cached_tokens[role] + reservation <= self.p['role_token_caps'][role]
            assert sum(self.cached_tokens.values()) + reservation <= self.p['max_native_tokens']
            answer = self.replay.generate(model, messages, tools, tool_choice, **kwargs)
            tokens = answer.usage['total_tokens']
            self.cached_roles[role] += 1
            self.cached_tokens[role] += tokens
        else:
            self.stop_prefix('parent_response_sequence_exhausted')
            if self.live is None:
                remaining_calls = self.p['max_native_calls'] - sum(self.cached_roles.values())
                remaining_tokens = self.p['max_native_tokens'] - sum(self.cached_tokens.values())
                if min(remaining_calls, remaining_tokens) <= 0:
                    raise StopNativeCase('common_prefix_exhausted_budget')
                self.live = self.live_factory(self.folder / 'network',
                    max_calls=remaining_calls, max_total_tokens=remaining_tokens, max_output_tokens=2048,
                    role_caps={r: n - self.cached_roles[r] for r, n in self.p['role_call_caps'].items()},
                    role_token_caps={r: n - self.cached_tokens[r] for r, n in self.p['role_token_caps'].items()})
            answer = self.live.generate(model, messages, tools, tool_choice, **kwargs)
            part = self.folder / 'network/calls' / ('call_' + str(self.live.provider.calls).zfill(4) + '_' + role)
        self.sequence.append(dict(origin=str(part.relative_to(ROOT)), cached=use_cache, role=role,
                                  request_sha256=sha(part / 'REQUEST.json'),
                                  native_message_sha256=sha(part / 'NATIVE_MESSAGE.json'),
                                  tokens=answer.usage['total_tokens']))
        save(self.folder / 'RESPONSE_SEQUENCE.json', self.sequence)
        return answer

    def accounting(self):
        live = self.live.provider if self.live else None
        return dict(cached_calls=sum(self.cached_roles.values()), cached_tokens=sum(self.cached_tokens.values()),
                    cached_roles=self.cached_roles, cached_role_tokens=self.cached_tokens,
                    new_calls=live.calls if live else 0, new_tokens=live.used_tokens if live else 0,
                    unknown_reserved_tokens=live.unknown_reserved_tokens if live else 0,
                    roles={r: self.cached_roles[r] + (self.live.role_counts[r] if self.live else 0)
                           for r in self.cached_roles}, actual_cost_cny=None)


class CoupledUUID(UUIDTape):
    """Retain only identifier draws by position; never substitute actions."""
    def __init__(self, path, parent):
        super().__init__(path)
        self.old_values = load(parent / 'UUID_TAPE.json')['values']

    def generate(self):
        value = uuid.UUID(self.old_values[self.index]) if self.index < len(self.old_values) else uuid.uuid4()
        self.values.append(str(value))
        self.index += 1
        save(self.path, dict(values=self.values, meaning='Coupled identifiers by draw position only; all actions generated by candidate source.'))
        return value


class SequenceReplay(ReplayBridge):
    def __init__(self, folder):
        super().__init__(folder)
        self.calls = []
        for item in load(folder / 'RESPONSE_SEQUENCE.json'):
            part = ROOT / item['origin']
            assert sha(part / 'REQUEST.json') == item['request_sha256']
            assert sha(part / 'NATIVE_MESSAGE.json') == item['native_message_sha256']
            self.calls.append(part)


def starting_stream(row):
    original = checkpoint(BASE / row['case'] / 'full_learning')['before']
    stream = PlannerExperience(PROFILE)
    vars(stream).update(unpack(original['state']))
    assert snapshot(stream) == original
    return stream


def run_case(folder, row, p):
    assert not folder.exists(), 'Never restart an attempted intervention'
    parent = BASE / row['case'] / 'full_learning'
    safe = N.Task.model_validate(load(parent.parent / 'INFERENCE_TASK.json'))
    task = N.Task.model_validate(load(parent.parent / 'EVALUATOR_PRIVATE_TASK.json'))
    env = N.get_environment()
    agent, user = participants(safe, env)
    prompts = dict(agent=agent.system_prompt, user=user.system_prompt)
    assert prompts == load(parent / 'INITIAL_PROMPTS.json')
    save(folder / 'INITIAL_PROMPTS.json', prompts)
    bridge = CoupledBridge(folder, parent, p)
    stream = starting_stream(row)
    before = dict(snapshot=snapshot(stream), persistent_without_execution=snapshot(stream, execution=False))
    start = len(stream.execution)
    save(folder / 'EXPERIENCE_BEFORE.json', before)
    parent_messages = load(parent / 'LAST_TRAJECTORY.json')['messages']
    classes = {'assistant': N.messages.AssistantMessage, 'user': N.messages.UserMessage, 'tool': N.messages.ToolMessage}
    original = [classes[item['role']].model_validate(item) for item in parent_messages]
    transitions = [json.loads(line) for line in (parent / 'STATE_TRANSITIONS.jsonl').read_text(encoding='utf-8').splitlines()]
    transition_by_step = {item['step']: item for item in transitions}

    class CoupledOrchestrator(ObservedOrchestrator):
        def align(self, start):
            if bridge.divergence is not None:
                return
            for i in range(start, len(self.trajectory)):
                if i >= len(original) or comparable(self.trajectory[i]) != comparable(original[i]):
                    bridge.stop_prefix('first_different_native_message_or_action_at_' + str(i))
                    return
                self.trajectory[i].timestamp = original[i].timestamp

        def initialize(self):
            super().initialize()
            self.align(0)

        def step(self):
            start = len(self.trajectory)
            super().step()
            self.align(start)
            if bridge.divergence is None:
                old = transition_by_step[self.step_count]
                assert self.environment.get_db_hash() == old['agent_db_hash']
                assert self.environment.get_user_db_hash() == old['user_db_hash']

    orch = CoupledOrchestrator(domain='telecom', agent=agent, user=user, environment=env, task=safe,
                              max_steps=200, max_errors=10, seed=300)
    orch.folder = folder
    ROUTER.current = bridge
    sim, cp, error, status = None, None, None, 'not_started'
    try:
        with correction.active(), CoupledUUID(folder / 'UUID_TAPE.json', parent), stream.dispatch():
            sim = orch.run()
        raw = sim.model_dump(mode='json')
        save(folder / 'TRAJECTORY_FROZEN.json', dict(sha256=digest(raw), simulation=raw))
        sim.reward_info = API.evaluate_simulation(simulation=sim, task=task,
            evaluation_type=API.EvaluationType.ALL, solo_mode=False, domain='telecom')
        save(folder / 'EVALUATED_SIMULATION.json', sim.model_dump(mode='json'))
        with correction.active():
            cp = finish_experience(stream, row['index'], sim.messages, sim.termination_reason.value, True, before, start)
        save(folder / 'EXPERIENCE.json', cp)
        status = 'scored'
    except StopNativeCase as exc:
        error, status = exc.kind, 'transport_stopped'
    except Exception as exc:
        error, status = type(exc).__name__, 'local_or_evaluator_error'
        save(folder / 'LOCAL_ERROR.json', dict(error_type=error, message=str(exc)[:400], traceback=traceback.format_exc()))
    finally:
        rows = [message.model_dump(mode='json') for message in orch.trajectory]
        save(folder / 'LAST_TRAJECTORY.json', dict(messages=rows, sha256=digest(rows), status=status))
        accounting = bridge.accounting()
        save(folder / 'ACCOUNTING.json', accounting)
        ROUTER.current = None
    result = dict(index=row['index'], case=row['case'], status=status, error_type=error,
                  reward=sim.reward_info.reward if sim and sim.reward_info else None,
                  termination=sim.termination_reason.value if sim else None,
                  calls=accounting['cached_calls'] + accounting['new_calls'],
                  tokens=accounting['cached_tokens'] + accounting['new_tokens'],
                  **accounting, prefix_end=bridge.divergence)
    save(folder / 'CASE_SUMMARY.json', result)
    return result


def replay_case(folder, row):
    safe = N.Task.model_validate(load(BASE / row['case'] / 'INFERENCE_TASK.json'))
    task = N.Task.model_validate(load(BASE / row['case'] / 'EVALUATOR_PRIVATE_TASK.json'))
    stream = starting_stream(row)
    with ExitStack() as stack:
        for name in ('connect', 'connect_ex'):
            stack.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('No network in candidate replay')))
        stack.enter_context(correction.active())
        stack.enter_context(patch.object(A, 'FullReplay', SequenceReplay))
        result = A.replay_branch(folder, safe, task, stream, row['index'], True)
    summary = load(folder / 'CASE_SUMMARY.json')
    assert result['reward'] == summary['reward'] and result['model_calls_replayed'] == summary['calls']
    if summary['new_calls']:
        network = verify_network(folder / 'network')
        assert len(network['ids']) == summary['new_calls'] and network['tokens'] == summary['new_tokens']
    assert sum(item['tokens'] for item in load(folder / 'RESPONSE_SEQUENCE.json')) == summary['tokens']
    return result
