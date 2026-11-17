"""Replay complete original native paths; preserve fresh denominators and costs."""
from study_online import *
from audit_native import ReplayBridge
from audit_repair import verify_network
from contextlib import ExitStack
from unittest.mock import patch
import socket


def replay(folder,safe,task,enabled,simulation):
    source=load(folder/'LAST_TRAJECTORY.json');assert source['sha256']==digest(source['messages'])
    original=[N.messages.__dict__[{'assistant':'AssistantMessage','user':'UserMessage','tool':'ToolMessage'}[m['role']]].model_validate(m) for m in source['messages']]
    bridge=ReplayBridge(folder);ROUTER.current=bridge;checks=[]
    class Exact(API.Orchestrator):
        def align(self,start):
            for index in range(start,len(self.trajectory)):
                assert comparable(self.trajectory[index])==comparable(original[index]),'Native messages differ at '+str(index)
                self.trajectory[index].timestamp=original[index].timestamp
        def initialize(self):super().initialize();self.align(0)
        def step(self):
            start=len(self.trajectory);before=(self.environment.get_db_hash(),self.environment.get_user_db_hash())
            previous=self.message
            scripted=bool(isinstance(previous,N.messages.AssistantMessage) and previous.is_tool_call() and all(c.id.startswith('entity_read_') for c in previous.tool_calls))
            super().step();self.align(start)
            if scripted:
                assert all(c.name in READ_TOOLS for c in previous.tool_calls)
                after=(self.environment.get_db_hash(),self.environment.get_user_db_hash());assert before==after
                checks.extend(dict(name=c.name,arguments=c.arguments,state_unchanged=True) for c in previous.tool_calls)
    env=N.get_environment();agent,user=participants_online(safe,env,enabled)
    assert load(folder/'INITIAL_PROMPTS.json')==dict(agent=agent.system_prompt,user=user.system_prompt)
    orch=Exact(domain='telecom',agent=agent,user=user,environment=env,task=safe,max_steps=200,max_errors=10,seed=300)
    try:
        sim=orch.run();assert [comparable(m) for m in sim.messages]==[comparable(m) for m in simulation.messages]
        reward=API.evaluate_simulation(simulation=sim,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        assert reward.model_dump(mode='json')==simulation.reward_info.model_dump(mode='json') and bridge.index==len(bridge.calls)
        record=agent.audit_record() if enabled else None
        if enabled:assert record==load(folder/'RESOLVER_RECORD.json') and len(checks)==record['scripted_native_reads']
        return dict(exact_native_replay=True,reward=reward.reward,calls=bridge.index,resolver_record=record,read_state_checks=checks)
    finally:ROUTER.current=None


def audit(out):
    p,rows=verify(out);s=load(out/'SUMMARY.json');seal=load(out/'BRANCHES_FROZEN.json')
    assert s['error'] is None and s['scheduled']==s['scored']==s['processed']==2*p['n']
    assert seal['sha256']==digest(seal['branches']) and seal['branches']==s['branches']
    manifest=load(out/'EXPOSURE_MANIFEST.json');official={t.id:t for t in N.get_tasks()}
    selected=sorted((t for t in official.values() if t.id not in set(manifest['excluded'])),key=lambda t:hashlib.sha256((SELECTOR+t.id).encode()).hexdigest())[:p['n']]
    assert [t.id for t in selected]==manifest['selected']
    for rel,pin in manifest['files'].items():assert sha(ROOT/rel)==pin
    details=[];ids=[];tokens=0;roles=Counter();counts=Counter()
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network during audit')))
        for row in rows:
            folder=out/row['case'];safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
            assert task==official[task.id] and safe==inference_task(task) and task.id in manifest['selected'] and task.id not in manifest['excluded']
            expected_prompts=load(folder/'INITIAL_PROMPTS.json')
            for arm in ARMS:
                branch=folder/arm;enabled=arm=='online_resolver';net=verify_network(branch/'network');ids.extend(net['ids']);tokens+=net['tokens'];roles.update(net['roles'])
                assert load(branch/'INITIAL_PROMPTS.json')==expected_prompts
                ledger=load(branch/'network/api.json');assert not any(r.get('budget_overrun') for r in ledger['receipts'])
                for part in (branch/'network/calls').glob('call_*'):assert task.id not in canonical(load(part/'REQUEST.json')['messages'])
                frozen=load(branch/'TRAJECTORY_FROZEN.json');assert frozen['sha256']==digest(frozen['simulation'])
                sim=SimulationRun.model_validate(load(branch/'EVALUATED_SIMULATION.json'));raw=sim.model_dump(mode='json');raw['reward_info']=None;assert raw==frozen['simulation']
                exact=replay(branch,safe.model_copy(deep=True),task,enabled,sim);rec=exact['resolver_record'];summary=load(branch/'CASE_SUMMARY.json')
                assert len(net['ids'])==summary['calls'] and net['tokens']==summary['tokens'] and exact['reward']==summary['reward']
                calls=[tc for m in sim.messages if isinstance(m,(N.messages.AssistantMessage,N.messages.UserMessage)) and m.is_tool_call() for tc in m.tool_calls]
                subject=[dict(name=c.name,requestor=c.requestor,arguments=c.arguments,scripted=c.id.startswith('entity_read_')) for c in calls if 'line_id' in c.arguments or c.name=='get_details_by_id']
                details.append(dict(case=row['case'],arm=arm,**exact,activated=summary['activated'],scripted_native_reads=summary['scripted_native_reads'],
                    tokens=net['tokens'],roles=dict(net['roles']),native_tool_calls=len(calls),tool_errors=sum(isinstance(m,N.messages.ToolMessage) and m.error for m in sim.messages),subject_calls=subject))
                print(json.dumps(dict(case=row['case'],arm=arm,reward=exact['reward'],activated=summary['activated'],exact_native_replay=True)),flush=True)
    assert len(ids)==len(set(ids))==s['physical_calls'] and tokens==s['known_tokens'] and not s['unknown_reserved_tokens']
    lookup={(r['case'],r['arm']):r for r in details}
    wins=[r['case'] for r in rows if lookup[(r['case'],'online_resolver')]['reward']==1 and lookup[(r['case'],'native_reference')]['reward']!=1]
    losses=[r['case'] for r in rows if lookup[(r['case'],'native_reference')]['reward']==1 and lookup[(r['case'],'online_resolver')]['reward']!=1]
    costs={a:dict(calls=sum(d['calls'] for d in details if d['arm']==a),tokens=sum(d['tokens'] for d in details if d['arm']==a),
        native_tool_calls=sum(d['native_tool_calls'] for d in details if d['arm']==a),scripted_reads=sum(d['scripted_native_reads'] for d in details if d['arm']==a),
        activated=sum(d['activated'] for d in details if d['arm']==a)) for a in ARMS}
    result=dict(passed=True,scope=p['scope'],scheduled=s['scheduled'],scored=s['scored'],arms=s['arms'],paired=dict(wins=wins,losses=losses,ties=p['n']-len(wins)-len(losses)),
        physical_calls=len(ids),known_tokens=tokens,unknown=0,actual_cost_cny=None,roles=dict(roles),costs_by_arm=costs,
        all_native_paths_replayed=True,all_scripted_reads_verified_no_state_change=True,all_initial_prompts_equal=True,
        source_and_code_frozen=True,cohort_fixed_before_calls=True,no_local_prior_native_tasks=True,
        protocol_sha256=sha(out/'PROTOCOL.json'),branches_sha256=sha(out/'BRANCHES_FROZEN.json'),cases=details,
        limitations=['Eight same-benchmark official tasks, one fresh native path per arm; not certified hidden testing or stable generalization.',
            'No diagnostic planner/failure prefix in either arm. Engineered acquisition policy, not learned RSI; extra actual reads and identity notice change together.',
            'DeepSeek model substitution and native caps declared; no direct official leaderboard/SOTA or collaborator90 repair-score comparison.',
            'Same resource caps, different realized calls/tokens. No actual currency billing records.'])
    save(out/'OFFLINE_AUDIT.json',result);save(ROOT/'reports/TAU2_ONLINE_RESOLVER8_AUDIT_20261117.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
