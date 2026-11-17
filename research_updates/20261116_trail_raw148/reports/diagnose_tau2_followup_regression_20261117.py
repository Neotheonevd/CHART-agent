"""Audit the new failure and test its missing action in the native environment."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/tau2_full_ceri_types_20261117'))
from adapter import *
from delete_realized_actions import run_variant
from v28_rsi import tau2_pre_escalation_check as check
import socket


def main(out):
    assert out.is_relative_to(ROOT / 'runs')
    out.mkdir(parents=True, exist_ok=False)
    case = 'task_97ff8a8c6c8b577d'
    base = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01' / case
    child = ROOT / 'runs/tau2_unanswered_check114_live_20261117_01' / case
    paths = dict(parent=base / 'full_learning', candidate=child)
    for name, pin in load(child / 'CASE_FROZEN.json')['files'].items():
        assert sha(child / name) == pin
    task = N.Task.model_validate(load(base / 'EVALUATOR_PRIVATE_TASK.json'))
    safe = N.Task.model_validate(load(base / 'INFERENCE_TASK.json'))
    initial = safe.initial_state.message_history or [] if safe.initial_state else []
    sims = {name: SimulationRun.model_validate(load(path / 'EVALUATED_SIMULATION.json')) for name, path in paths.items()}
    assert sims['parent'].reward_info.reward == 1 and sims['candidate'].reward_info.reward == 0
    public = visible_messages(sims['candidate'].messages)
    reports = [(i, m.content) for i, m in enumerate(public) if m.role == 'user' and m.content]
    revision = check.revision_for(public, 'mms')
    graphs = check.linked_graphs(revision, reports)
    permission_reports = [(i, text) for i, text in reports if 'permission' in text.lower() or 'sms' in text.lower()]
    action_sets, replies = {}, {}
    for name, sim in sims.items():
        actions, responses = [], []
        for message in sim.messages[len(initial):]:
            if message.role in ('assistant', 'user'):
                actions.extend((len(actions) + i, deepcopy(call)) for i, call in enumerate(message.tool_calls or []))
            elif message.role == 'tool':
                responses.append(message)
        assert len(actions) == len(responses)
        # Re-index after collection; generator-based list extension can observe
        # a growing list length when a model issues several calls at once.
        actions = [(i, call) for i, (_, call) in enumerate(actions)]
        action_sets[name], replies[name] = actions, responses
    grants = [(i, call) for i, call in action_sets['parent'] if call.name == 'grant_app_permission' and call.arguments.get('permission') == 'sms']
    assert len(grants) == 1 and not any(c.name == 'grant_app_permission' for _, c in action_sets['candidate'])
    index, action = grants[0]
    protocol = dict(case=case, code_sha256=sha(Path(__file__)),
                    child_seal_sha256=sha(child / 'CASE_FROZEN.json'),
                    intervention='Fixed realized native actions; delete parent SMS grant or append same grant to candidate. No model calls.',
                    limitation='Post-seal action dependency, not an adaptive repair score. Missing SMS mention is incomplete evidence, '
                               'not runtime permission to assume denial or grant without checking.')
    save(out / 'PROTOCOL.json', protocol)
    with ExitStack() as guard:
        for name in ('connect', 'connect_ex'):
            guard.enter_context(patch.object(socket.socket, name, side_effect=AssertionError('No network')))
        variants = {name: run_variant(task, initial, actions) for name, actions in action_sets.items()}
        for name, value in variants.items():
            assert value['environment_reward'] == sims[name].reward_info.reward
            for generated, old in zip(value['steps'], replies[name]):
                assert generated['response']['content'] == old.content and generated['response'].get('error') == old.error
        variants['parent_delete_sms_grant'] = run_variant(task, initial, action_sets['parent'], drop=(index,))
        extra = deepcopy(action)
        extra.id = 'postseal_mechanism_sms_grant'
        variants['candidate_add_sms_grant'] = run_variant(task, initial, action_sets['candidate'] + [(len(action_sets['candidate']), extra)])
    for name, value in variants.items():
        save(out / (name + '.json'), value)
    report = dict(passed=True, case=case, model_calls=0, public_permission_reports=permission_reports,
                  original_permission_evidence=check.permission_evidence(reports),
                  revision_permission_fact=revision.facts.get('permissions'),
                  effective_permission_fact=graphs['attribution'].get('permissions'),
                  prefix=load(child / 'PREFIX_END.json'),
                  original_tools_replayed={name: len(values) for name, values in replies.items()},
                  rewards={name: value['environment_reward'] for name, value in variants.items()},
                  protocol_sha256=sha(out / 'PROTOCOL.json'),
                  decision='Reject general unanswered-check candidate: one win and one loss over114. '
                           'Next source hypothesis is per-permission completeness: storage/phone granted with SMS unobserved must remain partial, '
                           'not all permissions clear. Do not rescue only the known Wi-Fi case with a case-ID or result-based whitelist.',
                  limitation=protocol['limitation'])
    save(out / 'RESULT.json', report)
    save(ROOT / 'reports/TAU2_FOLLOWUP_REGRESSION_DIAGNOSIS_20261117.json', report)
    print(json.dumps(report))


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve())
