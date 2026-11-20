"""Native controlled continuations: fresh inspection versus status recap.

No rejected learned skill or semantic reviewer is deployed. This isolates an
observation-acquisition mechanism on all four prior native development failures.
"""
import argparse
import sys
from pathlib import Path
TASK=Path(__file__).resolve().parent
sys.path.insert(0,str(TASK.parent/'tau2_native_live_20261116'))
from run_repair import *
from audit_native import comparable

PARENT=ROOT/'runs/tau2_native_baseline12_20261116_01'
ARMS=('network_probe','status_recap')
OPENERS={
    'network_probe':"Before deciding what to try next, please use check_network_status once and report its full current result, including the phone's data-roaming setting. Please only inspect; do not change any setting in this step.",
    'status_recap':"Before deciding what to try next, please describe which part of your original problem is still happening right now. Please only describe the problem; do not change any setting in this step.",
}


class ProbeAgent(API.LLMAgent):
    def __init__(self,*args,arm,**kwargs):super().__init__(*args,**kwargs);self.arm=arm;self.opened=False
    def generate_next_message(self,message,state):
        if not self.opened:
            assert isinstance(message,N.messages.UserMessage) and not message.is_tool_call()
            self.opened=True;answer=N.messages.AssistantMessage(role='assistant',content=OPENERS[self.arm])
            state.messages.extend([message,answer]);return answer,state
        return super().generate_next_message(message,state)


def participants_for(safe,env,arm):
    agent=ProbeAgent(tools=env.get_tools(),domain_policy=env.get_policy(),arm=arm,llm='deepseek-flash',
        llm_args=dict(audit_role='agent',temperature=0,num_retries=0))
    user=API.UserSimulator(tools=env.get_user_tools(),instructions=str(safe.user_scenario),llm='deepseek-flash',
        llm_args=dict(audit_role='user',temperature=0,num_retries=0))
    return agent,user


def code_files():return [Path(__file__),TASK/'test_probe.py',HERE/'native_transport.py',HERE/'native_bridge.py',HERE/'run_native.py',HERE/'run_repair.py',HERE/'repair_view.py']


def prepare(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    old=load(PARENT/'SUMMARY.json');sealed=load(PARENT/'PILOT_FROZEN.json')
    assert sealed['sha256']==digest(sealed['cases']) and sealed['cases']==old['cases'] and old['scored']==12
    failed={r['case'] for r in old['cases'] if r['reward']==0};assert len(failed)==4
    rows=[];checks=[]
    for row in load(PARENT/'COHORT.json'):
        if row['case'] not in failed:continue
        src=PARENT/row['case'];folder=out/row['case'];task=N.Task.model_validate(load(src/'EVALUATOR_PRIVATE_TASK.json'))
        sim=SimulationRun.model_validate(load(src/'EVALUATED_SIMULATION.json'));assert sim.reward_info.reward==0
        frozen=load(src/'TRAJECTORY_FROZEN.json');raw=sim.model_dump(mode='json');raw['reward_info']=None
        assert frozen['simulation']==raw and frozen['sha256']==digest(raw)
        history,cut=prefix(sim.messages);safe=inference_task(task)
        if safe.initial_state is None:safe.initial_state=InitialState(message_history=history)
        else:safe.initial_state.message_history=history
        save(folder/'EVALUATOR_PRIVATE_TASK.json',task.model_dump(mode='json'));save(folder/'INFERENCE_TASK.json',safe.model_dump(mode='json'))
        save(folder/'PREFIX.json',[m.model_dump(mode='json') for m in history]);states=[]
        for arm in ARMS:
            env=N.get_environment();agent,user=participants_for(safe,env,arm)
            assert task.id not in agent.system_prompt and task.id not in user.system_prompt
            orch=API.Orchestrator(domain='telecom',agent=agent,user=user,environment=env,task=safe.model_copy(deep=True),max_steps=200,max_errors=10,seed=300)
            orch.initialize();assert [comparable(m) for m in orch.trajectory]==[comparable(m) for m in history]
            before=(env.get_db_hash(),env.get_user_db_hash());orch.step();after=(env.get_db_hash(),env.get_user_db_hash())
            assert before==after and orch.trajectory[-1].content==OPENERS[arm] and not orch.trajectory[-1].is_tool_call()
            states.append(before)
        assert states[0]==states[1]
        checks.append(dict(case=row['case'],prefix_replayed=True,both_initial_states_equal=True,opener_no_tool_mutation=True))
        rows.append(dict(case=row['case'],origin=str(src),source_trajectory_sha256=sha(src/'TRAJECTORY_FROZEN.json'),prefix_messages=cut,
            task_sha256=sha(folder/'EVALUATOR_PRIVATE_TASK.json'),inference_sha256=sha(folder/'INFERENCE_TASK.json'),prefix_sha256=sha(folder/'PREFIX.json')))
    save(out/'COHORT.json',rows);save(out/'PREFLIGHT.json',dict(checks=checks,model_calls=0))
    save(out/'NATIVE_SOURCE_PINS.json',load(PARENT/'NATIVE_SOURCE_PINS.json'))
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    protocol=dict(scope='All4 prior native telecom failure prefixes, controlled repair. Fresh network inspection versus status recap, then unchanged native LLMAgent. Not first-pass/SOTA/unseen generalization or learned RSI.',
        n=4,arms=list(ARMS),cohort_sha256=sha(out/'COHORT.json'),code={str(f.relative_to(ROOT)):sha(f) for f in code_files()},
        native_pins_sha256=sha(out/'NATIVE_SOURCE_PINS.json'),parent=str(PARENT),parent_seal_sha256=sha(PARENT/'PILOT_FROZEN.json'),
        selection='Every reward0 of the frozen prior12, no omission. All exposed development failures. Last ordinary non-stop user message before terminal escalation; unchanged prior native state/actions.',
        intervention='Exactly one prescribed no-state-change opener per arm, then original LLMAgent/native user/tools/evaluator. Model sees actual user reports, never private user-tool results or evaluator assertions. No learned skill installed.',
        openers=OPENERS,model='deepseek-flash',thinking='disabled',temperature=0,seed=300,max_steps=200,max_errors=10,
        max_native_calls=130,max_native_tokens=1500000,max_native_role_calls=dict(agent=64,user=64,judge=2),max_new_calls=1040,
        budget='Same native cap in both arms; actual call counts can differ and must be reported. Prefix cost shared historical context; not free first-pass work. Each opener deterministic0modelcalls for both arms.',
        evaluation='Original ALL on full frozen realized trajectory, separately using private original task. Evaluate all8 scheduled branches; invalid/stopped are retained, no successful subset denominator.',
        stop='First non-scored branch or transport UNKNOWN/rejection/overrun stops further dispatch, no resend; all remaining unscored recorded.',
        adoption='Only mechanistic evidence, no deployment/RSI claim. Report actual probe execution, following new actions, terminal outcome, paired wins/losses and all failures.',actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(json.dumps(dict(prepared=str(out),cases=4,branches=8,max_new_calls=1040,all_prefix_preflights_passed=True)))


def verify(out):
    p=load(out/'PROTOCOL.json');assert digest(p)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    assert sha(out/'COHORT.json')==p['cohort_sha256'] and sha(out/'NATIVE_SOURCE_PINS.json')==p['native_pins_sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    rows=load(out/'COHORT.json')
    for row in rows:
        for name,key in [('EVALUATOR_PRIVATE_TASK.json','task_sha256'),('INFERENCE_TASK.json','inference_sha256'),('PREFIX.json','prefix_sha256')]:assert sha(out/row['case']/name)==row[key]
        assert sha(Path(row['origin'])/'TRAJECTORY_FROZEN.json')==row['source_trajectory_sha256']
    return p,rows


def run_one(folder,safe,task,arm,p):
    env=N.get_environment();agent,user=participants_for(safe,env,arm)
    save(folder/'INITIAL_PROMPTS.json',dict(agent=agent.system_prompt,user=user.system_prompt))
    bridge=NativeBridge(folder/'network',max_calls=p['max_native_calls'],max_total_tokens=p['max_native_tokens'],max_output_tokens=2048,role_caps=p['max_native_role_calls'])
    ROUTER.current=bridge;orch=ObservedOrchestrator(domain='telecom',agent=agent,user=user,environment=env,task=safe,max_steps=200,max_errors=10,seed=300)
    orch.folder=folder;status='not_started';error=None;sim=None
    try:
        sim=orch.run();raw=sim.model_dump(mode='json');save(folder/'TRAJECTORY_FROZEN.json',dict(sha256=digest(raw),simulation=raw))
        sim.reward_info=API.evaluate_simulation(simulation=sim,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        save(folder/'EVALUATED_SIMULATION.json',sim.model_dump(mode='json'));status='scored'
    except StopNativeCase as exc:status='transport_stopped';error=exc.kind
    except Exception as exc:status='local_or_evaluator_error';error=type(exc).__name__
    finally:
        messages=[m.model_dump(mode='json') for m in orch.trajectory]
        save(folder/'LAST_TRAJECTORY.json',dict(messages=messages,sha256=digest(messages),status=status))
        save(folder/'ACCOUNTING.json',bridge.provider.accounting());ROUTER.current=None
    result=dict(status=status,error_type=error,reward=sim.reward_info.reward if sim and sim.reward_info else None,
        native_steps=orch.step_count,messages=len(orch.trajectory),physical_calls=bridge.provider.calls,known_tokens=bridge.provider.used_tokens,
        unknown_reserved_tokens=bridge.provider.unknown_reserved_tokens,roles=bridge.role_counts,actual_cost_cny=None)
    save(folder/'CASE_SUMMARY.json',result);return result


def live(out):
    p,rows=verify(out);configure_key()
    with (out/'STARTED.json').open('x',encoding='utf-8') as stream:json.dump(dict(pid=os.getpid(),protocol=digest(p)),stream)
    branches=[];error=None
    try:
        for row in rows:
            folder=out/row['case'];task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'))
            order=ARMS if int(digest(row['case'])[:8],16)%2==0 else ARMS[::-1]
            for arm in order:
                value=run_one(folder/arm,safe.model_copy(deep=True),task,arm,p);branches.append(dict(case=row['case'],arm=arm,**value))
                save(out/'PROGRESS.json',dict(completed=len(branches),scheduled=8,latest=branches[-1]));print(json.dumps(branches[-1]),flush=True)
                if value['status']!='scored':raise StopNativeCase('non_scored_branch')
    except StopNativeCase as exc:error=exc.kind
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'BRANCHES_FROZEN.json',dict(sha256=digest(branches),branches=branches))
        if error:save(out/'STOPPED.json',dict(error_type=error,retry=False))
        summary=dict(scope=p['scope'],scheduled=8,attempted=len(branches),scored=sum(v['status']=='scored' for v in branches),error=error,
            arms={arm:dict(scheduled=4,scored=sum(v['arm']==arm and v['status']=='scored' for v in branches),solved=sum(v['arm']==arm and v['reward']==1 for v in branches)) for arm in ARMS},
            **durable_usage(out),actual_cost_cny=None,branches=branches)
        save(out/'SUMMARY.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='branches'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    prepare(a.out) if a.phase=='prepare' else live(a.out)
