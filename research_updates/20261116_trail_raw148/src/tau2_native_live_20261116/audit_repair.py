"""Verify plan/source identity and replay both native branches without calls."""
from collections import Counter
from contextlib import ExitStack
import socket

from run_repair import *
from audit_native import ReplayBridge,comparable


def verify_network(folder,planning=False):
    ledger=load(folder/'api.json');parts=sorted((folder/'calls').glob('call_*'))
    assert len(parts)==ledger['calls']==len(ledger['receipts']) and ledger['unknown_reserved_tokens']==0
    models=set();roles=Counter();finishes=Counter();ids=[];tokens=0
    provider=(PlanningProvider if planning else HTTPDiagnosisProvider)(HTTPConfig(response_mode='native_message',
        max_output_tokens=4096 if folder.name=='reader' else 2048))
    for part,receipt in zip(parts,ledger['receipts'],strict=True):
        req=load(part/'REQUEST.json');body,reservation=provider.prepare(req)
        assert digest(body)==receipt['request_hash'] and receipt['status']=='COMPLETE' and reservation==receipt['reserved_tokens']
        wire=folder/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256']
        envelope=load(wire);assert envelope['id']==receipt['response_id'] and envelope['model']==receipt['response_model']=='deepseek-flash'
        assert envelope['usage']==receipt['usage'] and receipt['audit_role']==req['audit_role']
        raw=load(part/'RESULT.json');assert raw==envelope['choices'][0]['message'] and digest(raw)==receipt['parsed_response_hash']
        models.add(envelope['model']);roles[receipt['audit_role']]+=1;finishes[receipt['finish_reason']]+=1
        ids.append(envelope['id']);tokens+=receipt['usage']['total_tokens']
    return dict(ids=ids,tokens=tokens,roles=roles,finishes=finishes)


def replay_branch(folder,safe,task,plan,simulation):
    source=load(folder/'LAST_TRAJECTORY.json');assert source['sha256']==digest(source['messages'])
    original=[N.messages.__dict__[{'assistant':'AssistantMessage','user':'UserMessage','tool':'ToolMessage'}[m['role']]].model_validate(m) for m in source['messages']]
    bridge=ReplayBridge(folder);ROUTER.current=bridge
    class ExactOrchestrator(API.Orchestrator):
        def align(self,start):
            for index in range(start,len(self.trajectory)):
                assert comparable(self.trajectory[index])==comparable(original[index]),'Native prefix/continuation differs'
                self.trajectory[index].timestamp=original[index].timestamp
        def initialize(self):super().initialize();self.align(0)
        def step(self):
            start=len(self.trajectory);super().step();self.align(start)
    env=N.get_environment();agent=GuidedAgent(tools=env.get_tools(),domain_policy=env.get_policy(),guidance=plan,llm='deepseek-flash',
        llm_args=dict(audit_role='agent',temperature=0,num_retries=0))
    user=API.UserSimulator(tools=env.get_user_tools(),instructions=str(safe.user_scenario),llm='deepseek-flash',
        llm_args=dict(audit_role='user',temperature=0,num_retries=0))
    orch=ExactOrchestrator(domain='telecom',agent=agent,user=user,environment=env,task=safe,max_steps=200,max_errors=10,seed=300)
    try:
        value=orch.run();assert [comparable(m) for m in value.messages]==[comparable(m) for m in simulation.messages]
        reward=API.evaluate_simulation(simulation=value,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        assert reward.model_dump(mode='json')==simulation.reward_info.model_dump(mode='json') and bridge.index==len(bridge.calls)
        return dict(exact_native_input_and_state_replay=True,reward=reward.reward,model_calls_replayed=bridge.index)
    finally:ROUTER.current=None


def audit(out):
    protocol=load(out/'PROTOCOL.json');rows=load(out/'COHORT.json');summary=load(out/'SUMMARY.json')
    assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256'] and sha(out/'COHORT.json')==protocol['cohort_sha256']
    for name,pin in protocol['code'].items():assert sha(out/'code_snapshot'/name)==pin
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    plans=load(out/'PLANS_FROZEN.json');assert plans['sha256']==digest(plans['plans'])
    branches=load(out/'BRANCHES_FROZEN.json');assert branches['sha256']==digest(branches['branches'])
    ids=[];tokens=0;roles=Counter();finishes=Counter();details=[]
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('Audit never sends requests')))
        for row in rows:
            folder=out/row['case'];task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'))
            assert safe.evaluation_criteria is None and safe.description is None and safe.ticket is None
            packet=load(folder/'PACKET.json');prefix_messages=safe.initial_state.message_history
            source_catalog,execution=sources_for(prefix_messages,N.get_environment().get_policy())
            assert packet['sources']==source_catalog and packet['native_execution_links']==execution
            raw=json.loads(load(folder/'reader/calls/call_0001_reader/RESULT.json')['content'])
            flat,graph=verify_read(raw,source_catalog,execution,packet['permitted_tools'])
            assert flat==load(folder/'FLAT_FACTS.json') and graph==load(folder/'EVIDENCE_GRAPH.json')
            expected_reader=dict(messages=wire_messages([N.messages.SystemMessage(role='system',content=READ),N.messages.UserMessage(role='user',content=canonical(packet))]),audit_role='reader')
            assert expected_reader==load(folder/'reader/calls/call_0001_reader/REQUEST.json')
            for network in (folder/'reader',folder/'planning',*(folder/arm/'network' for arm in ARMS)):
                report=verify_network(network,planning=network.name!='network');ids.extend(report['ids']);tokens+=report['tokens'];roles.update(report['roles']);finishes.update(report['finishes'])
                for part in (network/'calls').glob('call_*'):assert task.id not in canonical(load(part/'REQUEST.json')['messages'])
            order=ARMS if int(digest(row['case'])[:8],16)%2==0 else ARMS[::-1]
            planned_bodies={}
            for index,arm in enumerate(order,1):
                part=folder/'planning/calls'/('call_'+str(index).zfill(4)+'_planner')
                raw=json.loads(load(part/'RESULT.json')['content']);plan=validate_plan(raw,flat,packet['permitted_tools'])
                assert plan==load(folder/arm/'PLAN.json')==plans['plans'][row['case']+':'+arm]
                payload=plan_payload(packet,flat,graph,arm);planned_bodies[arm]=payload
                expected=dict(messages=wire_messages([N.messages.SystemMessage(role='system',content=PLAN+'\n'+(GRAPH_NOTE if arm=='graph_guided' else FLAT_NOTE)),
                    N.messages.UserMessage(role='user',content=canonical(payload))]),audit_role='planner')
                assert expected==load(part/'REQUEST.json')
                frozen=load(folder/arm/'TRAJECTORY_FROZEN.json');assert frozen['sha256']==digest(frozen['simulation'])
                sim=SimulationRun.model_validate(load(folder/arm/'EVALUATED_SIMULATION.json'));before=deepcopy(sim.model_dump(mode='json'));before['reward_info']=None
                assert before==frozen['simulation']
                matched=replay_branch(folder/arm,safe.model_copy(deep=True),task,plan,sim)
                continuation=sim.messages[row['prefix_messages']:];actual_calls=[tc for msg in continuation if isinstance(msg,(N.messages.UserMessage,N.messages.AssistantMessage)) and msg.is_tool_call() for tc in msg.tool_calls]
                probe=plan.get('probe');executed=bool(probe and any(tc.name==probe['tool'] and tc.requestor==('assistant' if probe['actor']=='agent' else 'user') for tc in actual_calls))
                details.append(dict(case=row['case'],arm=arm,plan_references=plan['used_claims'],planned_probe=probe,exact_named_probe_executed=executed,
                    continuation_tools=[dict(name=tc.name,requestor=tc.requestor) for tc in actual_calls],**matched))
            del planned_bodies['graph_guided']['evidence_graph'];assert planned_bodies['graph_guided']==planned_bodies['flat_recheck']
    assert len(ids)==len(set(ids))==summary['physical_calls'] and tokens==summary['known_tokens'] and summary['unknown_reserved_tokens']==0
    # All four plans are completed before the first continuation dispatch.
    plan_end=max(r['finished_unix'] for row in rows for stage in ('reader','planning') for r in load(out/row['case']/stage/'api.json')['receipts'])
    branch_start=min(r['started_unix'] for row in rows for arm in ARMS for r in load(out/row['case']/arm/'network/api.json')['receipts'])
    assert plan_end<=branch_start
    result=dict(scope=protocol['scope'],arms=summary['arms'],physical_calls=len(ids),known_tokens=tokens,unknown_reserved_tokens=0,
        roles=dict(roles),finish_reasons=dict(finishes),all_plan_calls_before_branches=True,flat_arm_inputs_equal=True,
        native_source_unchanged=True,actual_cost_cny=None,cases=details,
        limit='Two development failure prefixes, extra continuation compute; no SOTA, first-pass accuracy, stable graph gain or RSI claim. Probe execution match alone is not proof the conditional branch was followed correctly.')
    save(ROOT/'reports/TAU2_NATIVE_REPAIR_PAIR2_AUDIT_20261116.json',result);print(json.dumps(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();audit(args.out)
