"""Frozen all-four development continuation with exact no-op cache reuse."""
from resolver_native import *
from audit_native import ReplayBridge, comparable
from audit_repair import verify_network
from unittest.mock import patch
from contextlib import ExitStack
import socket

PARENT = ROOT/'runs/tau2_entity_graph4_20261117_04'
ARMS = ('line_resolver', 'flat_reference')


class ModelBoundary(Exception):
    pass


class Capture:
    request = None
    def generate(self, model, messages, tools=None, tool_choice=None, **kwargs):
        assert model == 'deepseek-flash' and kwargs['audit_role'] == 'agent'
        self.request = dict(messages=wire_messages(messages), audit_role='agent')
        if tools:self.request['tools'] = [deepcopy(t.openai_schema) for t in tools]
        if tool_choice is not None:self.request['tool_choice'] = tool_choice
        raise ModelBoundary()


def preflight(safe, plan):
    env=N.get_environment();agent,user=participants(safe,env,plan,True)
    orch=API.Orchestrator(domain='telecom',agent=agent,user=user,environment=env,task=safe.model_copy(deep=True),max_steps=200,max_errors=10,seed=300)
    capture=Capture();ROUTER.current=capture
    try:
        orch.initialize();before=(env.get_db_hash(),env.get_user_db_hash());cut=len(orch.trajectory)
        try:
            for _ in range(22):orch.step()
            raise AssertionError('Resolver exceeded preflight steps')
        except ModelBoundary:pass
        assert capture.request is not None and before==(env.get_db_hash(),env.get_user_db_hash())
        record=agent.audit_record()
        calls=[tc for m in orch.trajectory[cut:] if isinstance(m,N.messages.AssistantMessage) and m.is_tool_call() for tc in m.tool_calls]
        assert len(calls)==record['scripted_native_reads'] and all(c.name in READ_TOOLS for c in calls)
        return dict(**record,environment_unchanged=True,first_native_request_sha256=digest(capture.request),
                    acquired_messages=[m.model_dump(mode='json') for m in orch.trajectory[cut:]],first_native_request=capture.request)
    finally:ROUTER.current=None


def replay(folder,safe,task,plan,enabled,simulation):
    source=load(folder/'LAST_TRAJECTORY.json');assert source['sha256']==digest(source['messages'])
    original=[N.messages.__dict__[{'assistant':'AssistantMessage','user':'UserMessage','tool':'ToolMessage'}[m['role']]].model_validate(m) for m in source['messages']]
    bridge=ReplayBridge(folder);ROUTER.current=bridge
    class Exact(API.Orchestrator):
        def align(self,start):
            for index in range(start,len(self.trajectory)):
                assert comparable(self.trajectory[index])==comparable(original[index]),'Native messages differ at '+str(index)
                self.trajectory[index].timestamp=original[index].timestamp
        def initialize(self):super().initialize();self.align(0)
        def step(self):
            start=len(self.trajectory);super().step();self.align(start)
    env=N.get_environment();agent,user=participants(safe,env,plan,enabled)
    assert load(folder/'INITIAL_PROMPTS.json')==dict(agent=agent.system_prompt,user=user.system_prompt)
    orch=Exact(domain='telecom',agent=agent,user=user,environment=env,task=safe,max_steps=200,max_errors=10,seed=300)
    try:
        result=orch.run();assert [comparable(m) for m in result.messages]==[comparable(m) for m in simulation.messages]
        reward=API.evaluate_simulation(simulation=result,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        assert reward.model_dump(mode='json')==simulation.reward_info.model_dump(mode='json') and bridge.index==len(bridge.calls)
        record=agent.audit_record() if enabled else None
        if enabled and record['initial']['trigger']:assert record==load(folder/'RESOLVER_RECORD.json')
        return dict(exact_native_replay=True,reward=reward.reward,calls=bridge.index,resolver_record=record)
    finally:ROUTER.current=None


def prepare(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    prior=load(PARENT/'OFFLINE_AUDIT.json');assert prior['passed'] and prior['arms']['flat_facts']['solved']==3
    provenance=load(ROOT/'reports/TAU2_PUBLIC_SIMULATION_PROVENANCE_20261117.json');assert provenance['passed']
    for rel,data in provenance['source_files'].items():assert sha(NATIVE/rel)==data['sha256']
    official={t.id:t for t in N.get_tasks()};rows=[];checks=[];caches=[]
    with ExitStack() as guards:
        for name in ('connect','connect_ex'):guards.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network in preparation')))
        for original in load(PARENT/'COHORT.json'):
            case=original['case'];folder=out/case;source=PARENT/case;origin=source/'flat_facts'
            for name in ('EVALUATOR_PRIVATE_TASK.json','INFERENCE_TASK.json','PREFIX.json'):
                target=folder/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((source/name).read_bytes())
            task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));assert task==official[task.id]
            safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));plan=load(origin/'PLAN.json');save(folder/'PLAN.json',plan)
            pf=preflight(safe,plan);assert task.id not in canonical(pf['first_native_request'])
            save(folder/'READ_ONLY_PREFLIGHT.json',pf)
            trigger=pf['initial']['trigger']
            if not trigger:
                sim=SimulationRun.model_validate(load(origin/'EVALUATED_SIMULATION.json'))
                proof=replay(origin,safe.model_copy(deep=True),task,plan,True,sim)
                assert proof['resolver_record']['scripted_native_reads']==0
                first=load(sorted((origin/'network/calls').glob('call_*'))[0]/'REQUEST.json')
                assert pf['first_native_request']==first
            else:proof=None
            cache=dict(case=case,origin=str(origin),files={str(f.relative_to(origin)):sha(f) for f in origin.rglob('*') if f.is_file() and f.suffix in ('.json','.jsonl')})
            caches.append(cache)
            rows.append(dict(case=case,activated=trigger,prefix_messages=original['prefix_messages'],files={name:sha(folder/name) for name in ('EVALUATOR_PRIVATE_TASK.json','INFERENCE_TASK.json','PREFIX.json','PLAN.json','READ_ONLY_PREFLIGHT.json')}))
            checks.append(dict(case=case,activated=trigger,scripted_reads=pf['scripted_native_reads'],environment_unchanged=pf['environment_unchanged'],resolution=pf['resolution'],unchanged_branch_exact_replay=proof))
    assert len(rows)==4
    save(out/'COHORT.json',rows);save(out/'PREFLIGHT.json',checks);save(out/'CACHE_MANIFEST.json',caches)
    for name in ('PREFIX_COSTS.json','NATIVE_SOURCE_PINS.json','PLANNING_DISPOSITIONS.json'):(out/name).write_bytes((PARENT/name).read_bytes())
    protocol=dict(scope='Bounded read-only identity acquisition on all4 exposed native failure prefixes; unchanged flat plan and original native continuation. Controlled development repair, not first-pass/SOTA/learned RSI.',
        hypothesis='Plans identify mismatched lines but free execution neglects acquisition. A bounded actual customer/line read policy may close this gap without changing repair permissions.',
        parent=str(PARENT),parent_audit_sha256=sha(PARENT/'OFFLINE_AUDIT.json'),n=4,arms=list(ARMS),
        selection='Same all4 previously fixed failures; activation solely agent-visible unresolved identity, never reward/task ID. All scheduled cases retained.',
        intervention='Only if one reported phone has a completed customer lookup but not a complete unique observed line match: fresh get_customer_by_phone, then get_details_by_id for every fresh listed line, max8. Exact same role/tools/native environment. No guessed IDs, scripted mutations or rewriting model tool calls. Ambiguous/incomplete stays unresolved. Native agent receives new actual receipts and a deterministic source-binding record.',
        control='Exact previously frozen flat-facts plan and native agent. Control inputs unchanged, so reuse all4 completed cached native branches. Candidate nonactivation must reproduce every original request/tool result/reward exactly; reuse only those proven unchanged paths.',
        evidence_difference='Same initial history, model, access rights and caps. Candidate may acquire extra native read evidence; this is an acquisition-policy removal, not a same-observation representation ablation. Added query results and source-binding notice change together.',
        model='deepseek-flash',thinking='disabled',temperature=0,new_planner_calls=0,max_native_calls=130,max_native_tokens=1500000,
        max_native_role_calls=dict(agent=64,user=64,judge=2),max_steps=200,max_errors=10,seed=300,max_scripted_reads_per_case=9,
        max_new_calls=130*sum(r['activated'] for r in rows),
        cohort_sha256=sha(out/'COHORT.json'),cache_manifest_sha256=sha(out/'CACHE_MANIFEST.json'),
        frozen_files={name:sha(out/name) for name in ('PREFLIGHT.json','PREFIX_COSTS.json','NATIVE_SOURCE_PINS.json','PLANNING_DISPOSITIONS.json')},
        code={str(f.relative_to(ROOT)):sha(f) for f in list(TASK.glob('*.py'))+[HERE/n for n in ('native_bridge.py','native_transport.py','run_native.py','run_repair.py','repair_view.py','audit_native.py','audit_repair.py')]},
        provenance_sha256=sha(ROOT/'reports/TAU2_PUBLIC_SIMULATION_PROVENANCE_20261117.json'),
        privacy='Only official public synthetic tau2 fixtures and generated benchmark messages. Public Git hashes and all4 original tasks verified; no real customer records or unrelated user files.',
        freeze='Implementation, all4 cases, prior plans, trigger/preflight and exact no-op proofs frozen before new model responses. No plan regeneration, no outcome-dependent activation.',
        accounting='All new responses physically once. Shared prefix/planner and cached unchanged native responses charged logically per arm; additional deterministic native reads reported separately. No CNY estimate.',
        evaluation='Original native ALL after full trajectory seal, original private evaluator task withheld from inference.',
        stop='Any non-scored branch/UNKNOWN/rejection/overrun/local failure stops new dispatch; reservations retained and no automatic retry.',
        next='Report all4 and dynamic subject/actual actions. Regardless of this small exposed cohort, return to prospectively selected different official tasks before generalization or RSI claims.',
        actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(json.dumps(dict(prepared=str(out),scheduled=8,activated=sum(r['activated'] for r in rows),max_new_calls=protocol['max_new_calls'],checks=[{k:v for k,v in c.items() if k not in ('resolution','unchanged_branch_exact_replay')} for c in checks])))


def verify(out):
    p=load(out/'PROTOCOL.json');assert digest(p)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    assert sha(PARENT/'OFFLINE_AUDIT.json')==p['parent_audit_sha256']
    assert sha(ROOT/'reports/TAU2_PUBLIC_SIMULATION_PROVENANCE_20261117.json')==p['provenance_sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin,rel
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    for name,key in (('COHORT.json','cohort_sha256'),('CACHE_MANIFEST.json','cache_manifest_sha256')):assert sha(out/name)==p[key]
    for name,pin in p['frozen_files'].items():assert sha(out/name)==pin
    rows=load(out/'COHORT.json')
    for row in rows:
        for name,pin in row['files'].items():assert sha(out/row['case']/name)==pin
    for cache in load(out/'CACHE_MANIFEST.json'):
        for name,pin in cache['files'].items():assert sha(Path(cache['origin'])/name)==pin
    return p,rows


def run_single(folder,safe,task,plan,p):
    env=N.get_environment();agent,user=participants(safe,env,plan,True)
    save(folder/'INITIAL_PROMPTS.json',dict(agent=agent.system_prompt,user=user.system_prompt))
    bridge=NativeBridge(folder/'network',max_calls=p['max_native_calls'],max_total_tokens=p['max_native_tokens'],max_output_tokens=2048,role_caps=p['max_native_role_calls'])
    ROUTER.current=bridge
    orch=ObservedOrchestrator(domain='telecom',agent=agent,user=user,environment=env,task=safe,max_steps=p['max_steps'],max_errors=p['max_errors'],seed=p['seed'])
    orch.folder=folder;simulation=None;status='not_started';error=None
    try:
        simulation=orch.run();status='trajectory_complete';raw=simulation.model_dump(mode='json')
        save(folder/'TRAJECTORY_FROZEN.json',dict(sha256=digest(raw),simulation=raw))
        reward=API.evaluate_simulation(simulation=simulation,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        simulation.reward_info=reward;save(folder/'EVALUATED_SIMULATION.json',simulation.model_dump(mode='json'));status='scored'
    except StopNativeCase as exc:error=exc.kind;status='transport_stopped'
    except Exception as exc:error=type(exc).__name__;status='local_or_evaluator_error'
    finally:
        messages=[m.model_dump(mode='json') for m in orch.trajectory]
        save(folder/'LAST_TRAJECTORY.json',dict(messages=messages,sha256=digest(messages),status=status))
        save(folder/'ACCOUNTING.json',bridge.provider.accounting());save(folder/'RESOLVER_RECORD.json',agent.audit_record());ROUTER.current=None
    value=dict(status=status,error_type=error,reward=simulation.reward_info.reward if simulation and simulation.reward_info else None,
        physical_calls=bridge.provider.calls,known_tokens=bridge.provider.used_tokens,unknown_reserved_tokens=bridge.provider.unknown_reserved_tokens,
        role_counts=bridge.role_counts,scripted_native_reads=agent.serial,actual_cost_cny=None)
    save(folder/'CASE_SUMMARY.json',value);return value


def live(out):
    p,rows=verify(out);configure_key()
    with (out/'STARTED.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),protocol=digest(p)),f)
    branches=[];error=None
    try:
        for row in rows:
            folder=out/row['case'];plan=load(folder/'PLAN.json')
            for arm in ARMS:
                target=folder/arm
                if arm=='flat_reference' or not row['activated']:
                    origin=PARENT/row['case']/'flat_facts';value=load(origin/'CASE_SUMMARY.json')
                    value=dict(**value,reused_from=str(origin),new_calls=0,new_tokens=0,scripted_native_reads=0)
                    save(target/'CACHE.json',dict(origin=str(origin),exact_input_preserving=True));save(target/'CASE_SUMMARY.json',value)
                else:
                    safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
                    value=run_single(target,safe,task,plan,p);value=dict(**value,new_calls=value['physical_calls'],new_tokens=value['known_tokens'])
                branches.append(dict(case=row['case'],arm=arm,**value));save(out/'PROGRESS.json',dict(completed=len(branches),scheduled=8,latest=branches[-1]))
                print(json.dumps(branches[-1]),flush=True)
                if value['status']!='scored':raise StopNativeCase('non_scored_branch')
    except StopNativeCase as exc:error=exc.kind
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'BRANCHES_FROZEN.json',dict(sha256=digest(branches),branches=branches))
        if error:save(out/'STOPPED.json',dict(error_type=error,no_retry=True))
        result=dict(scope=p['scope'],scheduled=8,processed=len(branches),scored=sum(b['status']=='scored' for b in branches),error=error,
            arms={a:dict(scheduled=4,scored=sum(b['arm']==a and b['status']=='scored' for b in branches),solved=sum(b['arm']==a and b['reward']==1 for b in branches)) for a in ARMS},
            **durable_usage(out),actual_cost_cny=None,branches=branches)
        save(out/'SUMMARY.json',result);print(json.dumps({k:v for k,v in result.items() if k!='branches'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    prepare(a.out) if a.phase=='prepare' else live(a.out)
