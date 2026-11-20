"""Rebuild all Airline states and both native reward components from tool calls and fixed text."""
import argparse
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

FOLDER = Path(__file__).resolve().parent/'airline_transfer_20261118/state_contracts'
sys.path.insert(0, str(FOLDER))
import study

p = study.parent
OUT = study.OUT


def prepare():
    study.verify()
    saved = p.read(OUT/'SCORES.json')
    assert saved['paired_sha256'] == p.sha(OUT/'PAIRED.json')
    contract = dict(script_sha256=p.sha(Path(__file__)), scores_sha256=p.sha(OUT/'SCORES.json'),
        frozen_predictions_sha256=p.sha(OUT/'PREDICTIONS.json'),
        native_hashes={f:p.sha(p.NATIVE/f) for f in ('src/tau2/evaluator/evaluator.py','src/tau2/evaluator/evaluator_communicate.py')},
        scope='Post hoc check of two native reward components after observing paired database results. Reconstruct the golden state once per native task from its evaluation actions and initial state, separated from the candidate. Independently regenerate state for every archived action sequence and compare all unmodified tool returns in canonical form. Compute the native CommunicateEvaluator on the fixed assistant utterances for all 800. Check the archived total before crediting any paired change. Add last attempted write on each of the same 43 flagged dialogues as an equal-activation control; this control uses hindsight on which dialogues the primary rule flagged.',
        inference='Historical tool arguments and utterances after the removed action are held fixed. Also report the subset in which every subsequent native tool return is unchanged. These are offline outcomes, not new interactive agent episodes.')
    p.save(OUT/'AUDIT_PROTOCOL.json',contract)
    p.save(OUT/'AUDIT_PROTOCOL_FROZEN.json',dict(sha256=p.sha(OUT/'AUDIT_PROTOCOL.json')))


def decoded(s):
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return s


def initial(env, task, with_history):
    s = task.initial_state
    env.set_state(initialization_data=s.initialization_data if s else None,
                  initialization_actions=s.initialization_actions if s else None,
                  message_history=(s.message_history or []) if s and with_history else [])


def bank_state(env):
    return (env.get_db_hash(),env.get_user_db_hash())


def rebuild(sim, task, target, expected, constructors):
    get_env, AssistantMessage, UserMessage, ToolMessage = constructors
    env = get_env()
    initial(env,task,False)
    pending = {}
    later = 0
    for i, msg in enumerate(sim.messages):
        if isinstance(msg,(AssistantMessage,UserMessage)):
            for j, call in enumerate(msg.tool_calls or []):
                pending[call.id] = None if (i,j) == target else env.get_response(call)
        if isinstance(msg,ToolMessage):
            response = pending.pop(msg.id)
            if response is None:
                continue
            matches = response.error == msg.error and decoded(response.content) == decoded(msg.content)
            if not matches:
                if target is None or i < target[0]:
                    raise ValueError('Native reconstruction differs within original action prefix')
                later += 1
    assert not pending
    return bank_state(env) == expected, later


def audit():
    study.verify()
    protocol = p.read(OUT/'AUDIT_PROTOCOL.json')
    assert p.sha(OUT/'AUDIT_PROTOCOL.json') == p.read(OUT/'AUDIT_PROTOCOL_FROZEN.json')['sha256']
    assert p.sha(Path(__file__)) == protocol['script_sha256'] and p.sha(OUT/'SCORES.json') == protocol['scores_sha256']
    assert p.sha(OUT/'PREDICTIONS.json') == protocol['frozen_predictions_sha256']
    assert all(p.sha(p.NATIVE/k) == h for k,h in protocol['native_hashes'].items())
    scores = p.read(OUT/'SCORES.json')
    assert p.sha(OUT/'PAIRED.json') == scores['paired_sha256']
    frozen, paired = (p.read(OUT/k) for k in ('PREDICTIONS.json','PAIRED.json'))
    sys.path[:0] = [str(p.NATIVE/'src'),str(p.NATIVE.parent/'tau2_protocol_20261116/deps')]
    output = []
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):
            guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('Offline native replay')))
        guards.enter_context(patch.dict(os.environ,{'TAU2_DATA_DIR':str(p.NATIVE/'data')}))
        guards.enter_context(patch('dotenv.load_dotenv',return_value=False))
        guards.enter_context(patch.dict(sys.modules,{'polars':None}))
        from loguru import logger
        logger.remove()
        from tau2.data_model.message import AssistantMessage,UserMessage,ToolMessage
        from tau2.data_model.simulation import SimulationRun
        from tau2.domains.airline.environment import get_environment,get_tasks
        from tau2.evaluator.evaluator_communicate import CommunicateEvaluator
        tasks = {t.id:t for t in get_tasks()}
        gold = {}
        expected_action_errors = []
        for task in tasks.values():
            assert set(task.evaluation_criteria.reward_basis) == {'DB','COMMUNICATE'}
            env = get_environment()
            initial(env,task,True)
            for i, action in enumerate(task.evaluation_criteria.actions or []):
                try:
                    env.make_tool_call(tool_name=action.name,requestor=action.requestor,**action.arguments)
                except Exception as exc:
                    # The native EnvironmentEvaluator continues after an invalid expected action.
                    expected_action_errors.append(dict(task=task.id, ordinal=i, tool=action.name, error_type=type(exc).__name__))
            gold[task.id] = bank_state(env)
        constructors = (get_environment,AssistantMessage,UserMessage,ToolMessage)
        for ar in scores['archives']:
            for raw,row,grade in zip(p.read(p.RESULTS/ar)['simulations'],[r for r in frozen if r['archive']==ar],
                                     [r for r in paired if r['archive']==ar],strict=True):
                sim = SimulationRun.model_validate(raw)
                task = tasks[sim.task_id]
                assert (ar,task.id,sim.trial) == (row['archive'],row['task'],row['trial']) == (grade['archive'],grade['task'],grade['trial'])
                assert sim.termination_reason == 'user_stop'
                reward = sim.reward_info
                comm = CommunicateEvaluator.calculate_reward(task,sim.messages).reward
                assert comm == reward.reward_breakdown['COMMUNICATE']
                opts = {k: ((v['message'],v['call']) if v else None) for k,v in row['choices'].items()}
                opts['last_attempt_on_flagged'] = None
                if opts['full'] is not None:
                    attempts = [(i,j) for i,m in enumerate(sim.messages) if isinstance(m,AssistantMessage)
                                for j,call in enumerate(m.tool_calls or []) if call.name in study.policy.WRITES]
                    opts['last_attempt_on_flagged'] = attempts[-1]
                cache = {target: rebuild(sim,task,target,gold[task.id],constructors) for target in {None,*opts.values()}}
                base = cache[None][0]
                assert base == grade['baseline'] == reward.db_check.db_match and int(base * comm) == reward.reward
                for k,v in row['choices'].items():
                    assert cache[opts[k]][0] == grade['adjudications'][k]
                output.append(dict(archive=ar,task=task.id,trial=sim.trial,base=int(reward.reward),comm=int(comm),
                    rewarded={k:int(cache[v][0] * comm) for k,v in opts.items()},db={k:cache[v][0] for k,v in opts.items()},
                    modified={k:v is not None for k,v in opts.items()},later_changed={k:cache[v][1] for k,v in opts.items()}))
            print(ar, 'verified', len(output), flush=True)
    p.save(OUT/'REWARD_PAIRS.json',output)
    def overview(rows):
        measures={}
        for arm in rows[0]['rewarded']:
            win = [r for r in rows if r['rewarded'][arm] > r['base']]
            lose = [r for r in rows if r['rewarded'][arm] < r['base']]
            measures[arm] = dict(attempts=sum(r['modified'][arm] for r in rows),successes=sum(r['rewarded'][arm] for r in rows),
                wins=len(win),losses=len(lose),winning_tasks=dict(Counter(r['task'] for r in win)),
                losing_tasks=dict(Counter(r['task'] for r in lose)),downstream_feedback_changed=sum(r['later_changed'][arm]>0 for r in rows),
                wins_intact_feedback=sum(r['later_changed'][arm]==0 for r in win))
        return dict(n=len(rows),archived_successes=sum(r['base'] for r in rows),arms=measures)
    total = overview(output)
    all_scores = {k:overview([r for r in output if r['archive']==k]) for k in scores['archives']}
    p.save(OUT/'AUDIT.json',dict(passed=True, all_original_trajectories_reconstructed=len(output),
        official_communication_checks=len(output), native_gold_tasks=len(tasks), expected_action_errors=expected_action_errors,
        new_remote_calls=0, new_agent_dialogues=0,
        audit_protocol_sha256=p.sha(OUT/'AUDIT_PROTOCOL.json'), reward_pairs_sha256=p.sha(OUT/'REWARD_PAIRS.json'),
        archives=all_scores,total=total))
    print(total,flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','audit'))
    {'prepare':prepare,'audit':audit}[parser.parse_args().stage]()
