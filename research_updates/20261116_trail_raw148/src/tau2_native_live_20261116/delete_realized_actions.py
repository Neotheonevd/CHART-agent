"""Native open-loop deletion of actions produced by the actual repair agent.

Later actions are held fixed, fresh tool responses are generated. This tests
realized environmental dependencies, NOT an adaptive agent counterfactual.
"""
from copy import deepcopy
from contextlib import ExitStack
import socket

from run_repair import *
from tau2.evaluator.evaluator_env import EnvironmentEvaluator


def run_variant(task,history,actions,*,drop=(),reverse=False):
    env=N.get_environment();initial=task.initial_state
    env.set_state(initialization_data=initial.initialization_data if initial else None,
        initialization_actions=initial.initialization_actions if initial else None,message_history=deepcopy(history))
    trajectory=deepcopy(history);ledger=[];ordered=list(reversed(actions)) if reverse else actions
    for index,call in ordered:
        if index in drop:continue
        before=(env.get_db_hash(),env.get_user_db_hash());response=env.get_response(call)
        after=(env.get_db_hash(),env.get_user_db_hash())
        klass=N.messages.AssistantMessage if call.requestor=='assistant' else N.messages.UserMessage
        trajectory.extend([klass(role=call.requestor,tool_calls=[deepcopy(call)]),response])
        assertions=[env.run_env_assertion(assertion,raise_assertion_error=False) for assertion in (task.evaluation_criteria.env_assertions or [])]
        ledger.append(dict(index=index,requestor=call.requestor,name=call.name,arguments=call.arguments,response=response.model_dump(mode='json'),
            state_changed=before!=after,before_hashes=before,after_hashes=after,local_assertions=assertions))
    reward=EnvironmentEvaluator.calculate_reward(N.get_environment,task,trajectory,solo_mode=False)
    return dict(environment_reward=reward.reward,reward_info=reward.model_dump(mode='json'),steps=ledger,
        provenance='Fixed realized continuation actions with fresh native tool responses; no regenerated agent/user policy or LLM judge.')


def analyze(out):
    protocol=load(out/'PROTOCOL.json');rows=load(out/'COHORT.json');sealed=load(out/'BRANCHES_FROZEN.json')
    assert digest(sealed['branches'])==sealed['sha256'] and len(sealed['branches'])==4
    records=[]
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No model calls in action deletion')))
        for row in rows:
            folder=out/row['case'];task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
            safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));history=safe.initial_state.message_history
            for arm in ARMS:
                branch=folder/arm;sim=SimulationRun.model_validate(load(branch/'EVALUATED_SIMULATION.json'))
                continuation=sim.messages[row['prefix_messages']:];actions=[]
                for msg in continuation:
                    if isinstance(msg,(N.messages.AssistantMessage,N.messages.UserMessage)) and msg.is_tool_call():
                        actions.extend((len(actions),deepcopy(call)) for call in msg.tool_calls)
                full=run_variant(task,history,actions);none=run_variant(task,history,[])
                reference=EnvironmentEvaluator.calculate_reward(N.get_environment,task,sim.messages,solo_mode=False)
                assert full['environment_reward']==reference.reward,'Open-loop baseline does not match realized environment outcome'
                material=[step['index'] for step in full['steps'] if step['state_changed']]
                variants={'all':full,'none':none,'reverse':run_variant(task,history,actions,reverse=True)}
                for index in material[:8]:variants['drop_'+str(index)]=run_variant(task,history,actions,drop=(index,))
                target=branch/'ACTION_DELETION'
                if target.exists():raise ValueError('Preserve existing deletion result')
                for name,value in variants.items():save(target/(name+'.json'),value)
                probe=load(branch/'PLAN.json').get('probe')
                record=dict(case=row['case'],arm=arm,full_native_reward=sim.reward_info.reward,
                    full_environment_reward=full['environment_reward'],prefix_environment_reward=none['environment_reward'],
                    realized_actions=[dict(index=index,name=call.name,requestor=call.requestor) for index,call in actions],
                    material_action_indices=material,material_actions=[dict(index=step['index'],name=step['name'],requestor=step['requestor'],
                        error=step['response'].get('error'),local_assertions=step['local_assertions']) for step in full['steps'] if step['state_changed']],
                    independent_deletions={name:value['environment_reward'] for name,value in variants.items() if name.startswith('drop_')},
                    reversed_environment_reward=variants['reverse']['environment_reward'],material_deletion_coverage=min(len(material),8),
                    planned_probe=probe,full_action_errors=sum(bool(step['response'].get('error')) for step in full['steps']))
                records.append(record)
    report=dict(scope='Actual model-produced repair actions replayed in native environment, independent state-changing action deletion and reverse order. Not oracle proposed actions or a new native benchmark score.',
        model_calls=0,graph_extra_gain_proved=False,cases=records,
        limit='Open-loop environmental counterfactual: later action choices held fixed while tool responses are freshly executed. No claim about how an adaptive agent/user would react. Only up to8 observed state-changing actions per branch are independently removed; no individual-sufficiency claim for joint conditions.')
    save(ROOT/'reports/TAU2_REALIZED_REPAIR_ACTION_DELETION_20261116.json',report);print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();analyze(args.out)
