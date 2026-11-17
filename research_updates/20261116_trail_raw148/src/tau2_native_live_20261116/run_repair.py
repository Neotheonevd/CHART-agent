"""Paired native continuation from the same sealed failed prefix.

All Reader/arm plans are frozen before either continuation. The optional graph
is a soft aid; both arms have identical source facts and native role permissions.
"""
import argparse
from copy import deepcopy

from repair_view import *
from run_native import ObservedOrchestrator
from tau2.data_model.simulation import SimulationRun

BASELINE=ROOT/'runs/tau2_native_deepseek_pilot2_20261116_01'


def files():
    return [HERE/'native_transport.py',HERE/'native_bridge.py',HERE/'run_native.py',HERE/'repair_view.py',Path(__file__),HERE/'test_repair.py']


def prepare(out):
    out=out.resolve()
    if not out.is_relative_to(ROOT/'runs'):raise ValueError('Outside research runs')
    out.mkdir(parents=True,exist_ok=False);baseline=load(BASELINE/'SUMMARY.json')
    assert baseline['scored']==2 and baseline['solved']==0
    rows=[]
    for row in load(BASELINE/'COHORT.json'):
        origin=BASELINE/row['case'];folder=out/row['case'];task=N.Task.model_validate(load(origin/'EVALUATOR_PRIVATE_TASK.json'))
        sim=SimulationRun.model_validate(load(origin/'EVALUATED_SIMULATION.json'));assert sim.reward_info.reward==0
        original=load(origin/'TRAJECTORY_FROZEN.json');assert original['sha256']==digest(original['simulation'])
        history,cut=prefix(sim.messages);safe=inference_task(task)
        if safe.initial_state is None:safe.initial_state=InitialState(message_history=history)
        else:safe.initial_state.message_history=history
        env=N.get_environment();policy=env.get_policy();sources,native_edges=sources_for(history,policy)
        allowed=dict(agent=[t.name for t in env.get_tools()],user=[t.name for t in env.get_user_tools()])
        packet=dict(policy=policy,sources=sources,native_execution_links=native_edges,permitted_tools=allowed,
            feedback='The completed prior trial failed the native evaluator; no specific hidden assertion or solution is disclosed.')
        save(folder/'EVALUATOR_PRIVATE_TASK.json',task.model_dump(mode='json'));save(folder/'INFERENCE_TASK.json',safe.model_dump(mode='json'))
        save(folder/'PREFIX.json',[m.model_dump(mode='json') for m in history]);save(folder/'PACKET.json',packet)
        rows.append(dict(case=row['case'],origin=str(origin),source_trajectory_sha256=sha(origin/'TRAJECTORY_FROZEN.json'),
            prefix_messages=cut,task_sha256=sha(folder/'EVALUATOR_PRIVATE_TASK.json'),inference_sha256=sha(folder/'INFERENCE_TASK.json'),
            prefix_sha256=sha(folder/'PREFIX.json'),packet_sha256=sha(folder/'PACKET.json')))
    save(out/'COHORT.json',rows);pins={}
    for file in files():
        pins[file.name]=sha(file);dest=out/'code_snapshot'/file.name;dest.parent.mkdir(exist_ok=True);dest.write_bytes(file.read_bytes())
    save(out/'NATIVE_SOURCE_PINS.json',load(BASELINE/'NATIVE_SOURCE_PINS.json'))
    protocol=dict(scope='Two exposed engineering failure prefixes; matched graph-soft-guidance versus flat recheck native continuation. Controlled repair, NOT first-pass native benchmark, SOTA or generalization.',
        n=2,arms=list(ARMS),cohort_sha256=sha(out/'COHORT.json'),code=pins,native_pins_sha256=sha(out/'NATIVE_SOURCE_PINS.json'),
        native_commit='40f46d3540dc95aca145ddecb0464fdd9a1e8c15',baseline=str(BASELINE),
        cut='Last ordinary non-stop user message, complete native tool pairs. Both branches replay the identical original failed prefix using native initialization; no hidden state injected.',
        source_access='Policy plus original agent-visible prefix. User-device tool internals and task IDs, reference repair actions, initial corruption details, evaluator assertions and solution notes excluded from Reader/planner/agent inputs. Native UserSimulator alone retains its original authorized user scenario.',
        graph='Host-registered exact source handles; observed/reported/claimed provenance fixed from original roles. Native agent tool-call/result edges bound by actual tool IDs. Proposed causal/dependency edges remain hypotheses. No hard path gate.',
        intervention='Both plans receive identical flat claims/relations/test/sources; graph arm additionally receives explicit provenance/dependency adjacency. Both can revise and freely use the same native allowed tools. Not a local-competition or RSI removal.',
        freeze='Shared Reader and BOTH plans for BOTH cases frozen before any branch continuation. No branch result fed into another plan.',
        model_agent='deepseek-flash',model_user='deepseek-flash',model_reader_planner_judge='deepseek-flash',thinking='disabled',temperature=0,
        allocations_per_arm=dict(shared_reader_calls=1,planner_calls=1,native_calls_at_most=130,reader_output_cap=4096,planner_output_cap=2048,native_output_cap=2048),
        max_steps=200,max_errors=10,seed=300,max_native_calls=130,max_native_role_calls=dict(agent=64,user=64,judge=2),
        max_native_tokens=1500000,max_reader_tokens=500000,max_planner_tokens=500000,max_new_physical_calls=526,
        accounting='Two shared Reader requests charged logically to each branch, physically once. Original prefix responses reused as fixed history, not charged as new calls.',
        outcome='Original native EvaluationType.ALL on full realized branch trajectory, after trajectory seal; original private evaluator task stays out of inference.',
        stop='Any UNKNOWN, malformed planning/output or fatal native failure stops study; reservations retained; no auto resend or account switch.',
        actual_cost_cny=None,rsi=False,automatic_retry=False)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(json.dumps(dict(prepared=str(out),cases=len(rows),max_new_calls=526,model_calls=0)))


def planned_call(folder,prompt,payload,role,max_calls,cap,token_cap,bridge=None):
    bridge=bridge or NativeBridge(folder,max_calls=max_calls,max_total_tokens=token_cap,max_output_tokens=cap,
        role_caps={role:max_calls},provider_class=PlanningProvider)
    message=bridge.generate('deepseek-flash',[N.messages.SystemMessage(role='system',content=prompt),
        N.messages.UserMessage(role='user',content=canonical(payload))],audit_role=role,temperature=0,num_retries=0)
    raw=json.loads(message.content)
    if not isinstance(raw,dict):raise ValueError('Planning output is not a JSON object')
    return raw,bridge


def run_branch(folder,safe,task,plan,protocol):
    env=N.get_environment()
    agent=GuidedAgent(tools=env.get_tools(),domain_policy=env.get_policy(),guidance=plan,llm='deepseek-flash',
        llm_args=dict(audit_role='agent',temperature=0,num_retries=0))
    user=API.UserSimulator(tools=env.get_user_tools(),instructions=str(safe.user_scenario),llm='deepseek-flash',
        llm_args=dict(audit_role='user',temperature=0,num_retries=0))
    save(folder/'INITIAL_PROMPTS.json',dict(agent=agent.system_prompt,user=user.system_prompt))
    bridge=NativeBridge(folder/'network',max_calls=protocol['max_native_calls'],max_total_tokens=protocol['max_native_tokens'],
        max_output_tokens=2048,role_caps=protocol['max_native_role_calls'])
    ROUTER.current=bridge
    orch=ObservedOrchestrator(domain='telecom',agent=agent,user=user,environment=env,task=safe,
        max_steps=protocol['max_steps'],max_errors=protocol['max_errors'],seed=protocol['seed'],solo_mode=False)
    orch.folder=folder;status='not_started';simulation=None;error=None
    try:
        simulation=orch.run();status='trajectory_complete'
        raw=simulation.model_dump(mode='json');save(folder/'TRAJECTORY_FROZEN.json',dict(sha256=digest(raw),simulation=raw))
        reward=API.evaluate_simulation(simulation=simulation,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        simulation.reward_info=reward;save(folder/'EVALUATED_SIMULATION.json',simulation.model_dump(mode='json'));status='scored'
    except StopNativeCase as exc:error=exc.kind;status='transport_stopped'
    except Exception as exc:error=type(exc).__name__;status='local_or_evaluator_error'
    finally:
        raw=[m.model_dump(mode='json') for m in orch.trajectory]
        save(folder/'LAST_TRAJECTORY.json',dict(messages=raw,sha256=digest(raw),status=status))
        save(folder/'ACCOUNTING.json',bridge.provider.accounting());ROUTER.current=None
    result=dict(status=status,error_type=error,reward=simulation.reward_info.reward if simulation and simulation.reward_info else None,
        native_steps=orch.step_count,messages=len(orch.trajectory),physical_calls=bridge.provider.calls,known_tokens=bridge.provider.used_tokens,
        unknown_reserved_tokens=bridge.provider.unknown_reserved_tokens,role_counts=bridge.role_counts,actual_cost_cny=None)
    save(folder/'CASE_SUMMARY.json',result);return result


def live(out):
    if not sys.flags.utf8_mode:raise ValueError('Launch with PYTHONUTF8=1')
    protocol=load(out/'PROTOCOL.json');rows=load(out/'COHORT.json')
    if (out/'STARTED.json').exists():raise ValueError('Already attempted; never restart')
    assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256'] and sha(out/'COHORT.json')==protocol['cohort_sha256']
    for file in files():assert sha(file)==protocol['code'][file.name]
    assert sha(out/'NATIVE_SOURCE_PINS.json')==protocol['native_pins_sha256']
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    for row in rows:
        folder=out/row['case']
        for filename,key in [('EVALUATOR_PRIVATE_TASK.json','task_sha256'),('INFERENCE_TASK.json','inference_sha256'),('PREFIX.json','prefix_sha256'),('PACKET.json','packet_sha256')]:assert sha(folder/filename)==row[key]
        assert sha(Path(row['origin'])/'TRAJECTORY_FROZEN.json')==row['source_trajectory_sha256']
    configure_key()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),protocol=digest(protocol)),stream)
    planning=[];plans={};branches=[];error=None
    try:
        for row in rows:
            folder=out/row['case'];packet=load(folder/'PACKET.json')
            raw,reader=planned_call(folder/'reader',READ,packet,'reader',1,4096,protocol['max_reader_tokens']);planning.append(reader)
            flat,graph=verify_read(raw,packet['sources'],packet['native_execution_links'],packet['permitted_tools'])
            save(folder/'FLAT_FACTS.json',flat);save(folder/'EVIDENCE_GRAPH.json',graph)
            planner=NativeBridge(folder/'planning',max_calls=2,max_total_tokens=protocol['max_planner_tokens'],max_output_tokens=2048,
                role_caps=dict(planner=2),provider_class=PlanningProvider);planning.append(planner)
            order=ARMS if int(digest(row['case'])[:8],16)%2==0 else ARMS[::-1]
            for arm in order:
                raw,_=planned_call(folder/'planning',PLAN+'\n'+(GRAPH_NOTE if arm=='graph_guided' else FLAT_NOTE),
                    plan_payload(packet,flat,graph,arm),'planner',2,2048,protocol['max_planner_tokens'],bridge=planner)
                plan=validate_plan(raw,flat,packet['permitted_tools']);save(folder/arm/'PLAN.json',plan)
                plans[row['case']+':'+arm]=plan
        save(out/'PLANS_FROZEN.json',dict(sha256=digest(plans),plans=plans))
        for row in rows:
            folder=out/row['case'];safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
            order=ARMS if int(digest(row['case'])[:8],16)%2==0 else ARMS[::-1]
            for arm in order:
                result=run_branch(folder/arm,safe.model_copy(deep=True),task,plans[row['case']+':'+arm],protocol)
                branches.append(dict(case=row['case'],arm=arm,**result));save(out/'PROGRESS.json',dict(completed_branches=len(branches),total_branches=4,latest=branches[-1]))
                print(json.dumps(branches[-1]),flush=True)
                if result['status']!='scored':raise StopNativeCase('branch_stopped')
    except StopNativeCase as exc:error=exc.kind
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'BRANCHES_FROZEN.json',dict(sha256=digest(branches),branches=branches))
        if error:save(out/'STOPPED.json',dict(error_type=error,retry=False))
        # A Reader can fail before planned_call returns its bridge. Durable
        # journals, not the returned in-memory handles, are authoritative.
        totals=durable_usage(out)
        summary=dict(scope=protocol['scope'],scheduled_branches=4,attempted=len(branches),scored=sum(b['status']=='scored' for b in branches),
            arms={arm:dict(scheduled=2,scored=sum(b['status']=='scored' and b['arm']==arm for b in branches),
                solved=sum(b['arm']==arm and b['reward']==1 for b in branches)) for arm in ARMS},
            error=error,**totals,actual_cost_cny=None,branches=branches)
        save(out/'SUMMARY.json',summary);print(json.dumps(summary))


def durable_usage(out):
    ledgers=[load(file) for file in Path(out).rglob('api.json')]
    return dict(physical_calls=sum(p['calls'] for p in ledgers),known_tokens=sum(p['used_tokens'] for p in ledgers),
        unknown_reserved_tokens=sum(p['unknown_reserved_tokens'] for p in ledgers))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    try:
        if args.phase=='prepare':prepare(args.out)
        else:live(args.out)
    except Exception as exc:print(json.dumps(dict(error_type=type(exc).__name__)));sys.exit(1)
