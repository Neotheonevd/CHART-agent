"""Exact native/wire replay, paired outcome and actual-action diagnostics."""
from collections import Counter
from contextlib import ExitStack
import socket
from probe_repair import *
from audit_native import ReplayBridge
from audit_repair import verify_network
from delete_realized_actions import run_variant
from tau2.evaluator.evaluator_env import EnvironmentEvaluator


def replay(folder,safe,task,arm,sim):
    raw=load(folder/'LAST_TRAJECTORY.json');assert digest(raw['messages'])==raw['sha256']
    original=[N.messages.__dict__[{'assistant':'AssistantMessage','user':'UserMessage','tool':'ToolMessage'}[m['role']]].model_validate(m) for m in raw['messages']]
    bridge=ReplayBridge(folder);ROUTER.current=bridge
    class Exact(API.Orchestrator):
        def align(self,start):
            for index in range(start,len(self.trajectory)):
                assert comparable(self.trajectory[index])==comparable(original[index]),'Native messages differ at '+str(index)
                self.trajectory[index].timestamp=original[index].timestamp
        def initialize(self):super().initialize();self.align(0)
        def step(self):
            start=len(self.trajectory);super().step();self.align(start)
    env=N.get_environment();agent,user=participants_for(safe,env,arm)
    prompts=load(folder/'INITIAL_PROMPTS.json');assert prompts==dict(agent=agent.system_prompt,user=user.system_prompt)
    orch=Exact(domain='telecom',agent=agent,user=user,environment=env,task=safe,max_steps=200,max_errors=10,seed=300)
    try:
        result=orch.run();assert [comparable(m) for m in result.messages]==[comparable(m) for m in sim.messages]
        reward=API.evaluate_simulation(simulation=result,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        assert reward.model_dump(mode='json')==sim.reward_info.model_dump(mode='json') and bridge.index==len(bridge.calls)
        return dict(exact_native_replay=True,reward=reward.reward,calls=bridge.index)
    finally:ROUTER.current=None


def action_check(folder,task,history,sim):
    actions=[deepcopy(tc) for m in sim.messages[len(history):] if isinstance(m,(N.messages.AssistantMessage,N.messages.UserMessage)) and m.is_tool_call() for tc in m.tool_calls]
    indexed=list(enumerate(actions));full=run_variant(task,history,indexed)
    reference=EnvironmentEvaluator.calculate_reward(N.get_environment,task,sim.messages,solo_mode=False)
    assert full['environment_reward']==reference.reward
    none=run_variant(task,history,[]);material=[s['index'] for s in full['steps'] if s['state_changed']]
    variants=dict(all=full,no_new_actions=none)
    for index in material[:12]:variants['drop_'+str(index)]=run_variant(task,history,indexed,drop=(index,))
    for name,value in variants.items():save(folder/'ACTION_DELETIONS'/(name+'.json'),value)
    necessary=[i for i in material[:12] if full['environment_reward']==1 and variants['drop_'+str(i)]['environment_reward']==0]
    return dict(continuation_actions=[dict(index=i,name=tc.name,requestor=tc.requestor) for i,tc in indexed],
        environment_reward=full['environment_reward'],prefix_only_environment_reward=none['environment_reward'],
        state_changing_actions=len(material),independent_deletions=min(12,len(material)),
        individually_necessary_in_fixed_future=[dict(index=i,name=actions[i].name,requestor=actions[i].requestor) for i in necessary],
        deletion_rewards={k:v['environment_reward'] for k,v in variants.items() if k.startswith('drop_')},
        fresh_probe_executed=any(tc.name=='check_network_status' and tc.requestor=='user' for tc in actions),
        full_tool_errors=sum(bool(s['response'].get('error')) for s in full['steps']))


def audit(out):
    p,rows=verify(out);summary=load(out/'SUMMARY.json');sealed=load(out/'BRANCHES_FROZEN.json')
    assert sealed['sha256']==digest(sealed['branches']) and sealed['branches']==summary['branches']
    assert summary['scored']==summary['scheduled']==8 and summary['error'] is None
    old=load(PARENT/'SUMMARY.json');assert {r['case'] for r in rows}=={r['case'] for r in old['cases'] if r['reward']==0}
    ids=[];tokens=0;roles=Counter();details=[]
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network in audit')))
        for row in rows:
            base=out/row['case'];task=N.Task.model_validate(load(base/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(base/'INFERENCE_TASK.json'))
            assert safe.evaluation_criteria is None and safe.description is None and safe.ticket is None
            expected=inference_task(task);expected.initial_state.message_history=safe.initial_state.message_history
            assert safe==expected
            history=safe.initial_state.message_history
            for arm in ARMS:
                folder=base/arm;network=verify_network(folder/'network');ids.extend(network['ids']);tokens+=network['tokens'];roles.update(network['roles'])
                for part in (folder/'network/calls').glob('call_*'):
                    request=load(part/'REQUEST.json');assert task.id not in canonical(request['messages'])
                frozen=load(folder/'TRAJECTORY_FROZEN.json');assert digest(frozen['simulation'])==frozen['sha256']
                sim=SimulationRun.model_validate(load(folder/'EVALUATED_SIMULATION.json'));before=sim.model_dump(mode='json');before['reward_info']=None
                assert before==frozen['simulation'] and sim.messages[row['prefix_messages']].content==OPENERS[arm]
                assert [comparable(m) for m in sim.messages[:row['prefix_messages']]]==[comparable(m) for m in history]
                replayed=replay(folder,safe.model_copy(deep=True),task,arm,sim)
                actions=action_check(folder,task,history,sim)
                details.append(dict(case=row['case'],arm=arm,**replayed,**actions))
                print(json.dumps(dict(case=row['case'],arm=arm,reward=replayed['reward'],replayed=True)),flush=True)
    assert len(ids)==len(set(ids))==summary['physical_calls'] and tokens==summary['known_tokens'] and not summary['unknown_reserved_tokens']
    lookup={(r['case'],r['arm']):r for r in details}
    wins=[r['case'] for r in rows if lookup[(r['case'],'network_probe')]['reward']==1 and lookup[(r['case'],'status_recap')]['reward']!=1]
    losses=[r['case'] for r in rows if lookup[(r['case'],'network_probe')]['reward']!=1 and lookup[(r['case'],'status_recap')]['reward']==1]
    report=dict(passed=True,scope=p['scope'],scheduled=8,scored=8,arms=summary['arms'],paired=dict(wins=wins,losses=losses,ties=4-len(wins)-len(losses)),
        physical_calls=len(ids),known_tokens=tokens,unknown=0,actual_cost_cny=None,roles=dict(roles),cases=details,
        no_rejected_skill_deployed=True,original_native_replay_all=True,protocol_sha256=sha(out/'PROTOCOL.json'),branches_sha256=sha(out/'BRANCHES_FROZEN.json'),
        costs_by_arm={arm:dict(calls=sum(b['physical_calls'] for b in summary['branches'] if b['arm']==arm),tokens=sum(b['known_tokens'] for b in summary['branches'] if b['arm']==arm)) for arm in ARMS},
        limitations=['Four exposed selected failures; one continuation per arm. No first-pass score, SOTA, independent generalization or learned RSI gain.',
            'Matched resource caps are not identical realized consumption. Both arms have additional continuation budget beyond their frozen failed prefix.',
            'Action deletions rerun original native tools with later action choices fixed, up to12 state-changing actions. They do not establish adaptive counterfactuals, minimal sets or unique blame.',
            'Probe execution and temporal order are observed; one paired trial cannot establish the observation as the unique cause of policy change.'])
    save(out/'OFFLINE_AUDIT.json',report);save(ROOT/'reports/TAU2_PROBE_REPAIR4_AUDIT_20261117.json',report)
    print(json.dumps({k:v for k,v in report.items() if k!='cases'}))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
