"""Audit native pilot wires and replay the exact interaction without new calls."""
from contextlib import ExitStack
from copy import deepcopy
from collections import Counter
import socket

from run_native import *


class ReplayBridge:
    def __init__(self,folder):
        self.folder=folder;self.calls=sorted((folder/'network/calls').glob('call_*'));self.index=0
        self.provider=HTTPDiagnosisProvider(HTTPConfig(response_mode='native_message',max_output_tokens=2048))
    def generate(self,model,messages,tools=None,tool_choice=None,**kwargs):
        if self.index>=len(self.calls):raise AssertionError('Replay requested an additional model call')
        part=self.calls[self.index];self.index+=1;role=kwargs['audit_role']
        req=dict(messages=wire_messages(messages),audit_role=role)
        if tools:req['tools']=[deepcopy(tool.openai_schema) for tool in tools]
        if tool_choice is not None:req['tool_choice']=tool_choice
        if role=='judge':req['response_format']={'type':'json_object'}
        assert model=='deepseek-flash' and req==load(part/'REQUEST.json'),'Replayed native input differs'
        return N.messages.AssistantMessage.model_validate(load(part/'NATIVE_MESSAGE.json'))


def comparable(message):
    # Time is copied separately. Native UserSimulator creates a fresh timestamp
    # after receiving its model response, which is irrelevant to action semantics.
    row=message.model_dump(mode='json');row.pop('timestamp',None);row.pop('turn_idx',None);return row


def replay(folder,task,simulation):
    original=[N.messages.__dict__[{'assistant':'AssistantMessage','user':'UserMessage','tool':'ToolMessage','system':'SystemMessage'}[r['role']]].model_validate(r)
        for r in load(folder/'LAST_TRAJECTORY.json')['messages']]
    bridge=ReplayBridge(folder);ROUTER.current=bridge
    class ReplayOrchestrator(API.Orchestrator):
        def align(self,start):
            assert len(self.trajectory)<=len(original)
            for index in range(start,len(self.trajectory)):
                assert comparable(self.trajectory[index])==comparable(original[index]),'Native replay message/result differs at '+str(index)
                self.trajectory[index].timestamp=original[index].timestamp
        def initialize(self):super().initialize();self.align(0)
        def step(self):
            start=len(self.trajectory);super().step();self.align(start)
    sanitized=inference_task(task);env=N.get_environment();agent,user=participants(sanitized,env)
    orch=ReplayOrchestrator(domain='telecom',agent=agent,user=user,environment=env,task=sanitized,max_steps=200,max_errors=10,seed=300)
    try:
        replayed=orch.run()
        assert [comparable(m) for m in replayed.messages]==[comparable(m) for m in simulation.messages]
        reward=API.evaluate_simulation(simulation=replayed,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        assert reward.model_dump(mode='json')==simulation.reward_info.model_dump(mode='json')
        assert bridge.index==len(bridge.calls)
        return dict(native_replay_matches=True,replayed_model_results=bridge.index,reward=reward.reward,
            evaluator='Original deterministic components rerun; any LLM judge result is exact frozen response replay, not a new opinion.')
    finally:ROUTER.current=None


def audit(out):
    protocol=load(out/'PROTOCOL.json');rows=load(out/'COHORT.json');summary=load(out/'SUMMARY.json');seal=load(out/'PILOT_FROZEN.json')
    assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256'] and sha(out/'COHORT.json')==protocol['cohort_sha256']
    assert digest(seal['cases'])==seal['sha256'] and len(rows)==summary['scheduled']==2
    for name,pin in protocol['code'].items():assert sha(out/'code_snapshot'/name)==pin
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    ids=set();roles=Counter();finishes=Counter();tokens=0;details=[]
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network during audit')))
        for row in rows:
            folder=out/row['case'];task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
            assert sha(folder/'EVALUATOR_PRIVATE_TASK.json')==row['task_sha256'] and sha(folder/'INFERENCE_TASK.json')==row['inference_sha256']
            safe=load(folder/'INFERENCE_TASK.json');assert all(safe[k] is None for k in ('description','ticket','evaluation_criteria'))
            assert N.Task.model_validate(safe)==inference_task(task)
            ledger=load(folder/'network/api.json');assert ledger['unknown_reserved_tokens']==0 and not ledger['blocked_unknown']
            calls=sorted((folder/'network/calls').glob('call_*'));assert len(calls)==ledger['calls']==len(ledger['receipts'])
            for part,receipt in zip(calls,ledger['receipts'],strict=True):
                req=load(part/'REQUEST.json');body,reservation=HTTPDiagnosisProvider(HTTPConfig(response_mode='native_message',max_output_tokens=2048)).prepare(req)
                assert receipt['status']=='COMPLETE' and digest(body)==receipt['request_hash'] and reservation==receipt['reserved_tokens']
                wire=folder/'network'/receipt['wire_response_file'];assert sha(wire)==receipt['response_sha256']
                envelope=load(wire);assert envelope['id']==receipt['response_id'] and envelope['model']==receipt['response_model']=='deepseek-flash'
                assert envelope['usage']==receipt['usage'] and envelope['id'] not in ids;ids.add(envelope['id'])
                raw=load(part/'RESULT.json');assert raw==envelope['choices'][0]['message'] and digest(raw)==receipt['parsed_response_hash']
                assert receipt['audit_role']==req['audit_role'];roles[receipt['audit_role']]+=1
                finishes[receipt['finish_reason']]+=1;tokens+=receipt['usage']['total_tokens']
                assert body['thinking']=={'type':'disabled'} and 'seed' not in body
                if req['audit_role'] in ('agent','user'):
                    assert task.id not in canonical(req['messages'])
            frozen=load(folder/'TRAJECTORY_FROZEN.json');assert digest(frozen['simulation'])==frozen['sha256']
            from tau2.data_model.simulation import SimulationRun
            simulation=SimulationRun.model_validate(load(folder/'EVALUATED_SIMULATION.json'))
            before=deepcopy(simulation.model_dump(mode='json'));before['reward_info']=None
            assert before==frozen['simulation'],'Scoring changed the sealed trajectory'
            matched=replay(folder,task,simulation)
            tool_errors=sum(bool(m.error) for m in simulation.messages if isinstance(m,N.messages.ToolMessage))
            details.append(dict(case=row['case'],original_reward=simulation.reward_info.reward,termination=simulation.termination_reason.value,
                physical_calls=ledger['calls'],tool_errors=tool_errors,native_steps=load(folder/'CASE_SUMMARY.json')['native_steps'],**matched))
    assert len(ids)==summary['physical_calls'] and tokens==summary['known_tokens'] and summary['unknown_reserved_tokens']==0
    report=dict(scope=protocol['scope'],scheduled=2,scored=summary['scored'],solved=summary['solved'],unscored=summary['unscored'],
        all_wire_responses_verified=len(ids),known_tokens=tokens,unknown_reserved_tokens=0,role_calls=dict(roles),finish_reasons=dict(finishes),
        cases=details,actual_cost_cny=None,native_source_unchanged=True,source_access_verified_by_exact_native_replay=True,
        comparison=protocol['comparison'],no_repair_rsi_or_sota_claim=True)
    save(ROOT/'reports/TAU2_NATIVE_PILOT2_AUDIT_20261116.json',report);print(json.dumps(report))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();audit(args.out)
