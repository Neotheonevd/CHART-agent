"""Frozen two-task native DeepSeek pilot with no gold in agent/user inputs."""
import argparse
from copy import deepcopy
import time

from native_bridge import *

ROUTER=BridgeRouter();API=install_boundary(ROUTER)
TASK_FILE=NATIVE/'data/tau2/domains/telecom/tasks.json'


def inference_task(task):
    # Native Task is only orchestration/state scaffolding here. Full private
    # evaluator fields are held separately until the trajectory has been sealed.
    value=task.model_dump(mode='json');value.update(description=None,ticket=None,evaluation_criteria=None)
    return N.Task.model_validate(value)


def participants(task,env):
    agent=API.LLMAgent(tools=env.get_tools(),domain_policy=env.get_policy(),llm='deepseek-flash',
        llm_args=dict(audit_role='agent',temperature=0,num_retries=0))
    user=API.UserSimulator(tools=env.get_user_tools(),instructions=str(task.user_scenario),llm='deepseek-flash',
        llm_args=dict(audit_role='user',temperature=0,num_retries=0))
    return agent,user


def source_files():
    return [Path(__file__),HERE/'native_bridge.py',HERE/'native_transport.py',HERE/'test_native.py']


def prepare(out):
    out=out.resolve()
    if not out.is_relative_to(ROOT/'runs'):raise ValueError('Outside research runs')
    out.mkdir(parents=True,exist_ok=False)
    source=load(ROOT/'reports/TAU2_V012_SOURCE_AUDIT_20261116.json')
    for rel,pin in source['source_file_sha256'].items():assert sha(NATIVE/rel)==pin
    prior=load(ROOT/'runs/tau2_native_offline_v012_20261116_06/ORACLE_MECHANISM_PROTOCOL.json')
    excluded=set(prior['selected']);tasks=sorted((task for task in N.get_tasks() if task.id not in excluded),key=lambda task:digest(task.id))[:2]
    rows=[]
    for task in tasks:
        case='task_'+__import__('hashlib').sha256(task.id.encode()).hexdigest()[:16];folder=out/case
        sanitized=inference_task(task);env=N.get_environment();agent,user=participants(sanitized,env)
        save(folder/'EVALUATOR_PRIVATE_TASK.json',task.model_dump(mode='json'))
        save(folder/'INFERENCE_TASK.json',sanitized.model_dump(mode='json'))
        save(folder/'INITIAL_PROMPTS.json',dict(agent=agent.system_prompt,user=user.system_prompt,
            agent_tools=[t.openai_schema for t in env.get_tools()],user_tools=[t.openai_schema for t in env.get_user_tools()]))
        assert sanitized.evaluation_criteria is None and sanitized.description is None and sanitized.ticket is None
        assert task.id not in agent.system_prompt and task.id not in user.system_prompt
        rows.append(dict(case=case,task_id=task.id,task_sha256=sha(folder/'EVALUATOR_PRIVATE_TASK.json'),
            inference_sha256=sha(folder/'INFERENCE_TASK.json'),prompts_sha256=sha(folder/'INITIAL_PROMPTS.json')))
    assert len(rows)==2;save(out/'COHORT.json',rows);pins={}
    for file in source_files():
        pins[file.name]=sha(file);dest=out/'code_snapshot'/file.name;dest.parent.mkdir(exist_ok=True);dest.write_bytes(file.read_bytes())
    save(out/'NATIVE_SOURCE_PINS.json',source['source_file_sha256'])
    protocol=dict(scope='Two fixed telecom native interaction trials, all DeepSeek model substitution. Connectivity/trajectory/evaluator pilot, not repair accuracy, SOTA or unseen generalization.',
        n=2,cohort_sha256=sha(out/'COHORT.json'),code=pins,native_pins_sha256=sha(out/'NATIVE_SOURCE_PINS.json'),
        native_commit='40f46d3540dc95aca145ddecb0464fdd9a1e8c15',domain='telecom (manual policy)',
        selection='First two digest(task_id)-ordered official tasks excluding the four prior oracle engineering tasks; no outcome-based selection.',
        seed=300,seed_limit='Native environment seed retained; undocumented model seed omitted, no identical-weights/reproducibility guarantee.',
        model_agent='deepseek-flash',model_user='deepseek-flash',model_nl_judge='deepseek-flash',endpoint='https://api.deepseek.com',
        requested_temperature=0,thinking='disabled',max_steps=200,max_errors=10,num_trials=1,max_output_tokens=2048,
        max_calls_per_case=130,max_calls_by_role=dict(agent=64,user=64,judge=2),max_total_tokens_per_case=1500000,
        max_total_physical_calls=260,transport_timeout_seconds=120,automatic_retry=False,
        network_boundary='Replace only native llm_utils.generate with audited HTTP; compile native pure role/cost helpers unchanged. No SDK auto-retries or pricing guesses. Native tools/orchestrator/evaluator source unchanged.',
        message_normalization='Only remove redundant tool_call.name and null tool_calls fields. Preserve native tool IDs/arguments, role flipping, tool/result ordering and user-versus-agent permissions.',
        inference_access='Regular LLMAgent (never GT/solo), policy and actual interactions. User simulator gets only native user scenario and its authorized tools. Task solution notes/evaluation criteria/ticket stripped from orchestration Task; original full Task stays evaluator-side.',
        judgment='Native EvaluationType.ALL after each trajectory seal. NL assertions, if any, route to the same audited DeepSeek provider as judge. No OpenAI API calls.',
        stop='Any native transport/output fatal stops batch; UNKNOWN retained and never resent or bypassed with a new provider. Pre-dispatch cap is a stopped case, not official success.',
        denominator='All two scheduled cases; report completed/scored/unscored and known solved over scheduled separately.',
        comparison='Original defaults gpt-4.1 agent/user and gpt-4o-mini NL judge differ. DeepSeek substitution/call caps are declared; no direct official leaderboard comparison.',
        docs=['https://api-docs.deepseek.com/api/create-chat-completion/','https://github.com/sierra-research/tau2-bench/tree/40f46d3540dc95aca145ddecb0464fdd9a1e8c15'],
        actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(json.dumps(dict(prepared=str(out),n=2,max_new_calls=260,model_calls=0)))


class ObservedOrchestrator(API.Orchestrator):
    folder=None
    def step(self):
        super().step()
        if self.folder:
            save(self.folder/'LIVE_TRAJECTORY.json',[msg.model_dump(mode='json') for msg in self.trajectory])
            record=dict(step=self.step_count,from_role=self.from_role.value,to_role=self.to_role.value,
                agent_db_hash=self.environment.get_db_hash(),user_db_hash=self.environment.get_user_db_hash(),messages=len(self.trajectory))
            path=self.folder/'STATE_TRANSITIONS.jsonl'
            with path.open('a',encoding='utf-8') as stream:stream.write(json.dumps(record)+'\n');stream.flush();os.fsync(stream.fileno())


def run_one(folder,task,protocol,*,bridge_factory=NativeBridge):
    sanitized=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));env=N.get_environment();agent,user=participants(sanitized,env)
    expected=load(folder/'INITIAL_PROMPTS.json');assert expected['agent']==agent.system_prompt and expected['user']==user.system_prompt
    bridge=bridge_factory(folder/'network',max_calls=protocol['max_calls_per_case'],max_total_tokens=protocol['max_total_tokens_per_case'],
        max_output_tokens=protocol['max_output_tokens'],role_caps=protocol['max_calls_by_role'])
    ROUTER.current=bridge
    orch=ObservedOrchestrator(domain='telecom',agent=agent,user=user,environment=env,task=sanitized,
        max_steps=protocol['max_steps'],max_errors=protocol['max_errors'],seed=protocol['seed'],solo_mode=False)
    orch.folder=folder;status='not_started';simulation=None;error=None
    try:
        simulation=orch.run();status='trajectory_complete'
        raw=simulation.model_dump(mode='json');save(folder/'TRAJECTORY_FROZEN.json',dict(sha256=digest(raw),simulation=raw))
        # This is the first use of the full task's evaluator fields. Neither
        # the agent nor the user receives the evaluator result as feedback.
        reward=API.evaluate_simulation(simulation=simulation,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        simulation.reward_info=reward;save(folder/'EVALUATED_SIMULATION.json',simulation.model_dump(mode='json'));status='scored'
    except StopNativeCase as exc:
        error=exc.kind;status='transport_stopped';save(folder/'STOPPED.json',dict(kind=error,retry=False))
    except Exception as exc:
        error=type(exc).__name__;status='local_or_evaluator_error';save(folder/'ERROR.json',dict(error_type=error,retry=False))
    finally:
        partial=[msg.model_dump(mode='json') for msg in orch.trajectory]
        save(folder/'LAST_TRAJECTORY.json',dict(messages=partial,sha256=digest(partial),status=status))
        save(folder/'ACCOUNTING.json',bridge.provider.accounting());ROUTER.current=None
    record=dict(status=status,error_type=error,native_steps=orch.step_count,messages=len(orch.trajectory),
        termination_reason=simulation.termination_reason.value if simulation else None,
        reward=simulation.reward_info.reward if simulation and simulation.reward_info else None,
        role_counts=bridge.role_counts,physical_calls=bridge.provider.calls,known_tokens=bridge.provider.used_tokens,
        unknown_reserved_tokens=bridge.provider.unknown_reserved_tokens,actual_cost_cny=None)
    save(folder/'CASE_SUMMARY.json',record);return record


def live(out):
    if not sys.flags.utf8_mode:raise ValueError('Launch with PYTHONUTF8=1')
    protocol=load(out/'PROTOCOL.json');rows=load(out/'COHORT.json')
    if (out/'STARTED.json').exists():raise ValueError('Already attempted; never restart')
    assert digest(protocol)==load(out/'PROTOCOL_FROZEN.json')['sha256'] and sha(out/'COHORT.json')==protocol['cohort_sha256']
    assert sha(out/'NATIVE_SOURCE_PINS.json')==protocol['native_pins_sha256']
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    for file in source_files():assert sha(file)==protocol['code'][file.name]
    for row in rows:
        folder=out/row['case']
        assert sha(folder/'EVALUATOR_PRIVATE_TASK.json')==row['task_sha256'] and sha(folder/'INFERENCE_TASK.json')==row['inference_sha256']
        assert sha(folder/'INITIAL_PROMPTS.json')==row['prompts_sha256']
    configure_key()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),protocol=digest(protocol),time=time.time()),stream)
    cases=[]
    for row in rows:
        folder=out/row['case'];task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
        case=run_one(folder,task,protocol);cases.append(dict(case=row['case'],**case))
        save(out/'PROGRESS.json',dict(attempted=len(cases),scheduled=len(rows),latest=cases[-1]));print(json.dumps(cases[-1]),flush=True)
        if case['status']!='scored':break
    save(out/'PILOT_FROZEN.json',dict(sha256=digest(cases),cases=cases))
    summary=dict(scope=protocol['scope'],scheduled=len(rows),attempted=len(cases),scored=sum(c['status']=='scored' for c in cases),
        solved=sum(c['reward']==1 for c in cases),unscored=len(rows)-sum(c['status']=='scored' for c in cases),
        known_solved_over_scheduled=sum(c['reward']==1 for c in cases)/len(rows),
        physical_calls=sum(c['physical_calls'] for c in cases),known_tokens=sum(c['known_tokens'] for c in cases),
        unknown_reserved_tokens=sum(c['unknown_reserved_tokens'] for c in cases),actual_cost_cny=None,cases=cases)
    save(out/'SUMMARY.json',summary);print(json.dumps(summary))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['prepare','live']);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args()
    try:
        if args.phase=='prepare':prepare(args.out)
        else:live(args.out)
    except Exception as exc:print(json.dumps(dict(error_type=type(exc).__name__)));sys.exit(1)
