"""Source-preserving full CERI adapter and audited scripted UUID boundary."""
import sys
import uuid
import dataclasses
import hashlib
import traceback
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
OWN=Path(__file__).resolve().parent
sys.path.insert(0,str(OWN.parent/'tau2_native_live_20261116'))
from run_repair import *
from audit_native import ReplayBridge,comparable
from audit_repair import verify_network
from text_agent_compat import install_text_proposal_hook

TEXT_INTERFACE_COMPAT=install_text_proposal_hook(API.LLMAgent)

UPSTREAM=ROOT/'src/ceri_upstream_clean_3166604_20261117'
sys.path.insert(0,str(UPSTREAM/'v28_upgrade'))
from v28_rsi.tau2_carrier_execution import CarrierExecutionAgent
from v28_rsi.tau2_graph_gap_rsi import PlannerExperience,final_feedback
from v28_rsi.tau2_evidence_graph import ACTIVE
from v28_rsi.tau2_dialogue_planner_feedback import visible_messages

PROFILE='ceri_graph_abc'
NO_FEEDBACK={'infrastructure_error','unexpected_error','agent_error','user_error'}
PREFIX_SOURCE=ROOT/'runs/tau2_full_ceri114_20261117_06/task_5dd2c48310354345/full_learning'


def prefix_manifest():
    """The single complete user reply before the known local interface error."""
    report=verify_network(PREFIX_SOURCE/'network')
    assert len(report['ids'])==1 and report['tokens']==3660 and dict(report['roles'])=={'user':1}
    assert load(PREFIX_SOURCE/'LOCAL_ERROR.json')['message']=="'super' object has no attribute '_generate_next_message'"
    assert load(PREFIX_SOURCE/'UUID_TAPE.json')['values']==[]
    paths=list((PREFIX_SOURCE/'network').rglob('*.json'))+[PREFIX_SOURCE/'LOCAL_ERROR.json',PREFIX_SOURCE/'UUID_TAPE.json']
    return dict(origin=str(PREFIX_SOURCE),calls=1,tokens=3660,roles={'user':1},role_tokens={'user':3660},
                files={str(p.relative_to(ROOT)):sha(p) for p in paths},
                reason='Exact complete first user response before local version-interface failure. No failed or unknown response is retried; same model input is required before using this paid prefix.')


def checked_prefix(folder):
    path=folder/'PREFIX_CACHE.json'
    if not path.exists():return None
    value=load(path)
    for rel,pin in value['files'].items():assert sha(ROOT/rel)==pin
    assert value==prefix_manifest()
    return value


def replay_call_dirs(folder):
    prefix=checked_prefix(folder)
    return (sorted((Path(prefix['origin'])/'network/calls').glob('call_*')) if prefix else [])+sorted((folder/'network/calls').glob('call_*'))


class FullReplay(ReplayBridge):
    def __init__(self,folder):
        super().__init__(folder);self.calls=replay_call_dirs(folder)


def pack(value):
    if dataclasses.is_dataclass(value):
        return {'dataclass':type(value).__qualname__,'fields':{f.name:pack(getattr(value,f.name)) for f in dataclasses.fields(value)}}
    if isinstance(value,dict):return {'dict':sorted([[pack(k),pack(v)] for k,v in value.items()],key=lambda x:canonical(x[0]))}
    if isinstance(value,(tuple,set,list)):
        rows=[pack(x) for x in value]
        return {type(value).__name__:sorted(rows,key=canonical) if isinstance(value,set) else rows}
    if value is None or isinstance(value,(str,int,float,bool)):return value
    raise TypeError('Unsupported experience value '+type(value).__name__)


def unpack(value):
    if not isinstance(value,dict):return value
    assert len(value)==1, 'Only tagged checkpoint containers may be decoded'
    kind,items=next(iter(value.items()))
    if kind=='dict':return {unpack(k):unpack(v) for k,v in items}
    if kind in ('list','tuple','set'):
        return {'list':list,'tuple':tuple,'set':set}[kind](unpack(x) for x in items)
    raise ValueError('Unsupported checkpoint container '+kind)


def checkpoint(folder):
    typed=folder/'EXPERIENCE_TYPED.json'
    return load(typed if typed.exists() else folder/'EXPERIENCE.json')


def snapshot(stream,*,execution=True):
    # Current graphs are ephemeral, explicitly cleared by the upstream runner
    # before each task. All persistent fields, including non-policy evidence
    # and seen-task guards, are represented rather than just policy_hash.
    fields={k:v for k,v in vars(stream).items() if k!='current_graphs' and (execution or k!='execution')}
    return dict(policy_hash=stream.policy_hash,state=pack(fields))


class ReplayMismatch(Exception):
    def __init__(self,kind):self.kind=kind;super().__init__(kind)


class UUIDTape:
    def __init__(self,path,*,replay=False,policy_probe=False):
        self.path=Path(path);self.replay=replay;self.policy_probe=policy_probe;self.index=0
        self.values=load(path)['values'] if replay else []
        if not replay and self.path.exists():raise ValueError('UUID tape already exists')
        self.stack=ExitStack()
    def generate(self):
        if self.replay:
            if self.index>=len(self.values):
                if self.policy_probe:raise ReplayMismatch('different_scripted_uuid_demand')
                raise AssertionError('Unexpected extra source UUID')
            value=uuid.UUID(self.values[self.index]);self.index+=1;return value
        value=uuid.uuid4();self.values.append(str(value));self.index+=1
        save(self.path,dict(values=self.values,meaning='Original random UUIDs returned to unchanged source; replay only restores tool identifiers. No action/argument/output replacement.'))
        return value
    def __enter__(self):
        modules=[m for name,m in list(sys.modules.items()) if name.startswith('v28_rsi.') and hasattr(m,'uuid4')]
        self.modules=[m.__name__ for m in modules]
        assert modules
        for module in modules:self.stack.enter_context(patch.object(module,'uuid4',self.generate))
        if not self.replay:save(self.path,dict(values=[],meaning='Recorded only as source requests a UUID; no scripted action selection.'))
        return self
    def __exit__(self,*args):return self.stack.__exit__(*args)


class RoleBudgetBridge(NativeBridge):
    def __init__(self,*args,role_token_caps,**kwargs):
        super().__init__(*args,**kwargs);self.role_token_caps=role_token_caps
    def generate(self,model,messages,tools=None,tool_choice=None,**kwargs):
        role=kwargs['audit_role'];req=dict(messages=wire_messages(messages),audit_role=role)
        if tools:req['tools']=[deepcopy(t.openai_schema) for t in tools]
        if tool_choice is not None:req['tool_choice']=tool_choice
        if role=='judge':req['response_format']={'type':'json_object'}
        _,reservation=self.provider.prepare(req)
        used=sum(r.get('usage',{}).get('total_tokens',0) for r in self.provider.receipts if r.get('audit_role')==role)
        if used+reservation>self.role_token_caps[role]:raise StopNativeCase('role_token_budget')
        return super().generate(model,messages,tools=tools,tool_choice=tool_choice,**kwargs)


class ProbeReplay(FullReplay):
    def generate(self,model,messages,tools=None,tool_choice=None,**kwargs):
        if self.index>=len(self.calls):raise ReplayMismatch('additional_model_request')
        req=dict(messages=wire_messages(messages),audit_role=kwargs['audit_role'])
        if tools:req['tools']=[deepcopy(t.openai_schema) for t in tools]
        if tool_choice is not None:req['tool_choice']=tool_choice
        if kwargs['audit_role']=='judge':req['response_format']={'type':'json_object'}
        assert model=='deepseek-flash'
        if req!=load(self.calls[self.index]/'REQUEST.json'):raise ReplayMismatch('different_model_request')
        return super().generate(model,messages,tools=tools,tool_choice=tool_choice,**kwargs)


class PrefixBudgetBridge(RoleBudgetBridge):
    def __init__(self,folder,*,prefix,**kwargs):
        self.cached=prefix
        if prefix:
            kwargs['max_calls']-=prefix['calls'];kwargs['max_total_tokens']-=prefix['tokens']
            kwargs['role_token_caps']={k:v-prefix['role_tokens'].get(k,0) for k,v in kwargs['role_token_caps'].items()}
        super().__init__(folder,**kwargs)
        self.prefix_replay=ReplayBridge(Path(prefix['origin'])) if prefix else None
        if prefix:
            for role,count in prefix['roles'].items():self.role_counts[role]=count
    def generate(self,*args,**kwargs):
        if self.prefix_replay and self.prefix_replay.index<len(self.prefix_replay.calls):
            return self.prefix_replay.generate(*args,**kwargs)
        return super().generate(*args,**kwargs)


def participants(safe,env):
    agent=CarrierExecutionAgent(tools=env.get_tools(),domain_policy=env.get_policy(),profile=PROFILE,llm='deepseek-flash',
        llm_args=dict(audit_role='agent',temperature=0,num_retries=0))
    user=API.UserSimulator(tools=env.get_user_tools(),instructions=str(safe.user_scenario),llm='deepseek-flash',
        llm_args=dict(audit_role='user',temperature=0,num_retries=0))
    return agent,user


def finish_experience(stream,index,messages,termination,learning,before,start):
    assert snapshot(stream,execution=False)==before['persistent_without_execution'], 'Source modified persistent learning state within current rollout'
    feedback=final_feedback(messages)
    # The source feedback extractor itself enforces agent-visible history.
    assert feedback==final_feedback(visible_messages(messages))
    observed=learning and termination not in NO_FEEDBACK
    if observed:stream.observe(index,feedback)
    value=dict(index=index,learning=learning,observed=observed,feedback=feedback,
        before=before['snapshot'],after=snapshot(stream),steps=deepcopy(stream.execution[start:]),
        native_feedback=pack(feedback),native_steps=pack(deepcopy(stream.execution[start:])),
        policy_changed=before['snapshot']['policy_hash']!=stream.policy_hash,
        learning_input='Completed agent-visible trajectory only; not evaluator reward, hidden task fields or current/future-task labels.')
    return json.loads(canonical(value))


def replay_branch(folder,safe,task,stream,index,learning,*,policy_probe=False):
    source=load(folder/'LAST_TRAJECTORY.json');assert source['sha256']==digest(source['messages'])
    sim=SimulationRun.model_validate(load(folder/'EVALUATED_SIMULATION.json'))
    original=[N.messages.__dict__[{'assistant':'AssistantMessage','user':'UserMessage','tool':'ToolMessage'}[m['role']]].model_validate(m) for m in source['messages']]
    bridge=(ProbeReplay if policy_probe else FullReplay)(folder);ROUTER.current=bridge
    stream.current_graphs.clear();before=dict(snapshot=snapshot(stream),persistent_without_execution=snapshot(stream,execution=False));start=len(stream.execution)
    class Exact(API.Orchestrator):
        def align(self,start):
            for i in range(start,len(self.trajectory)):
                if i>=len(original) or comparable(self.trajectory[i])!=comparable(original[i]):
                    if policy_probe:raise ReplayMismatch('different_native_message_or_action')
                    raise AssertionError('Native replay differs at '+str(i))
                self.trajectory[i].timestamp=original[i].timestamp
        def initialize(self):super().initialize();self.align(0)
        def step(self):
            start=len(self.trajectory);super().step();self.align(start)
    env=N.get_environment();agent,user=participants(safe,env)
    assert load(folder/'INITIAL_PROMPTS.json')==dict(agent=agent.system_prompt,user=user.system_prompt)
    orch=Exact(domain='telecom',agent=agent,user=user,environment=env,task=safe,max_steps=200,max_errors=10,seed=300)
    try:
        with UUIDTape(folder/'UUID_TAPE.json',replay=True,policy_probe=policy_probe) as tape,stream.dispatch():
            result=orch.run()
        if tape.index!=len(tape.values):
            if policy_probe:raise ReplayMismatch('fewer_scripted_identifiers')
            raise AssertionError('Incomplete UUID consumption')
        # Judge requests, if any, are consumed by the evaluator below.
        if len(result.messages)!=len(sim.messages):
            if policy_probe:raise ReplayMismatch('different_terminal_path')
            raise AssertionError('Incomplete replay')
        reward=API.evaluate_simulation(simulation=result,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        assert reward.model_dump(mode='json')==sim.reward_info.model_dump(mode='json') and bridge.index==len(bridge.calls)
        cp=finish_experience(stream,index,result.messages,result.termination_reason.value,learning,before,start)
        if not policy_probe:assert cp==checkpoint(folder)
        return dict(passed=True,reward=reward.reward,model_calls_replayed=bridge.index,source_uuid_values=tape.index,experience=cp)
    finally:ROUTER.current=None


def run_branch(folder,safe,task,stream,index,learning,p):
    if folder.exists():raise ValueError('Never overwrite an attempted native branch')
    env=N.get_environment();agent,user=participants(safe,env)
    save(folder/'INITIAL_PROMPTS.json',dict(agent=agent.system_prompt,user=user.system_prompt))
    prefix=p['known_first_response_prefix'] if index==0 else None
    if prefix:
        assert prefix==prefix_manifest();save(folder/'PREFIX_CACHE.json',prefix)
    bridge=PrefixBudgetBridge(folder/'network',prefix=prefix,max_calls=p['max_native_calls'],max_total_tokens=p['max_native_tokens'],
        max_output_tokens=2048,role_caps=p['role_call_caps'],role_token_caps=p['role_token_caps'])
    stream.current_graphs.clear();before=dict(snapshot=snapshot(stream),persistent_without_execution=snapshot(stream,execution=False));start=len(stream.execution)
    save(folder/'EXPERIENCE_BEFORE.json',before);ROUTER.current=bridge
    orch=ObservedOrchestrator(domain='telecom',agent=agent,user=user,environment=env,task=safe,max_steps=200,max_errors=10,seed=300);orch.folder=folder
    sim=None;status='not_started';error=None;checkpoint=None
    try:
        with UUIDTape(folder/'UUID_TAPE.json') as tape,stream.dispatch():sim=orch.run()
        raw=sim.model_dump(mode='json');save(folder/'TRAJECTORY_FROZEN.json',dict(sha256=digest(raw),simulation=raw))
        sim.reward_info=API.evaluate_simulation(simulation=sim,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        save(folder/'EVALUATED_SIMULATION.json',sim.model_dump(mode='json'))
        checkpoint=finish_experience(stream,index,sim.messages,sim.termination_reason.value,learning,before,start)
        save(folder/'EXPERIENCE.json',checkpoint);status='scored'
    except StopNativeCase as exc:error=exc.kind;status='transport_stopped'
    except Exception as exc:
        error=type(exc).__name__;status='local_or_evaluator_error'
        save(folder/'LOCAL_ERROR.json',dict(error_type=error,message=str(exc)[:400],traceback=traceback.format_exc()))
    finally:
        messages=[m.model_dump(mode='json') for m in orch.trajectory]
        save(folder/'LAST_TRAJECTORY.json',dict(messages=messages,sha256=digest(messages),status=status))
        save(folder/'ACCOUNTING.json',bridge.provider.accounting());ROUTER.current=None
    value=dict(status=status,error_type=error,reward=sim.reward_info.reward if sim and sim.reward_info else None,
        termination=sim.termination_reason.value if sim else None,calls=bridge.provider.calls+(prefix['calls'] if prefix else 0),tokens=bridge.provider.used_tokens+(prefix['tokens'] if prefix else 0),
        roles=bridge.role_counts,unknown_reserved_tokens=bridge.provider.unknown_reserved_tokens,actual_cost_cny=None,
        policy_before=before['snapshot']['policy_hash'],policy_after=stream.policy_hash,
        policy_changed=checkpoint['policy_changed'] if checkpoint else None,new_calls=bridge.provider.calls,new_tokens=bridge.provider.used_tokens)
    save(folder/'CASE_SUMMARY.json',value);return value
