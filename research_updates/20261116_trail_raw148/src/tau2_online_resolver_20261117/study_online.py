"""Prospectively fixed different-task original first-pass native comparison."""
from online_agent import *
from audit_native import comparable
import hashlib
from collections import Counter

ARMS=('native_reference','online_resolver')
N_CASES=8
SELECTOR='online-resolver-prospective-v1|'


def prepare(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    official=N.get_tasks();task_ids={t.id for t in official};exposed=set();exposure_files={}
    for path in sorted((ROOT/'runs').glob('tau2_*/**/EVALUATOR_PRIVATE_TASK.json')):
        value=load(path).get('id')
        if value in task_ids:exposed.add(value);exposure_files[str(path.relative_to(ROOT))]=sha(path)
    prior=ROOT/'runs/tau2_native_offline_v012_20261116_06/ORACLE_MECHANISM_PROTOCOL.json'
    exposed.update(load(prior)['selected']);exposure_files[str(prior.relative_to(ROOT))]=sha(prior)
    selected=sorted((t for t in official if t.id not in exposed),key=lambda t:hashlib.sha256((SELECTOR+t.id).encode()).hexdigest())[:N_CASES]
    assert len(selected)==N_CASES
    provenance=load(ROOT/'reports/TAU2_PUBLIC_SIMULATION_PROVENANCE_20261117.json');assert provenance['passed']
    for rel,item in provenance['source_files'].items():assert sha(NATIVE/rel)==item['sha256']
    rows=[]
    for task in selected:
        case='task_'+hashlib.sha256(task.id.encode()).hexdigest()[:16];folder=out/case;safe=inference_task(task);env=N.get_environment()
        agents=[participants_online(safe,env,a=='online_resolver') for a in ARMS]
        assert agents[0][0].system_prompt==agents[1][0].system_prompt and agents[0][1].system_prompt==agents[1][1].system_prompt
        prompts=dict(agent=agents[0][0].system_prompt,user=agents[0][1].system_prompt)
        assert task.id not in canonical(prompts) and safe.evaluation_criteria is None and safe.description is None and safe.ticket is None
        save(folder/'EVALUATOR_PRIVATE_TASK.json',task.model_dump(mode='json'));save(folder/'INFERENCE_TASK.json',safe.model_dump(mode='json'));save(folder/'INITIAL_PROMPTS.json',prompts)
        rows.append(dict(case=case,files={n:sha(folder/n) for n in ('EVALUATOR_PRIVATE_TASK.json','INFERENCE_TASK.json','INITIAL_PROMPTS.json')}))
    save(out/'COHORT.json',rows);save(out/'EXPOSURE_MANIFEST.json',dict(excluded=sorted(exposed),files=exposure_files,selection_seed=SELECTOR,selected=[t.id for t in selected]))
    pins=load(ROOT/'runs/tau2_line_resolver4_20261117_01/NATIVE_SOURCE_PINS.json');save(out/'NATIVE_SOURCE_PINS.json',pins)
    dependencies=[OWN.parent/'tau2_line_resolver_20261117'/n for n in ('line_resolver.py','resolver_native.py','test_resolver.py')]
    code=list(OWN.glob('*.py'))+dependencies+[HERE/n for n in ('native_bridge.py','native_transport.py','run_native.py','run_repair.py','repair_view.py','audit_native.py','audit_repair.py')]
    protocol=dict(scope='Prospectively selected8 different official telecom tasks, original first-pass native interaction. Original LLMAgent versus online bounded read-only entity acquisition. No repair prefix or evaluator feedback, not learned RSI or an official leaderboard submission.',
        n=N_CASES,arms=list(ARMS),selection=SELECTOR+'SHA256 ordering of official task IDs excluding all prior local native/private-task inputs and4 earlier oracle engineering tasks; no score-based selection.',
        cohort_sha256=sha(out/'COHORT.json'),exposure_sha256=sha(out/'EXPOSURE_MANIFEST.json'),official_task_file_sha256=sha(NATIVE/'data/tau2/domains/telecom/tasks.json'),
        source_provenance_sha256=sha(ROOT/'reports/TAU2_PUBLIC_SIMULATION_PROVENANCE_20261117.json'),native_pins_sha256=sha(out/'NATIVE_SOURCE_PINS.json'),
        code={str(f.relative_to(ROOT)):sha(f) for f in code},
        input_access='Both agents start from original task initialization and ordinary policy. All evaluation/description/ticket fields removed from inference. Original user simulator only receives its native user scenario. Resolver reads only live agent-visible history, never task ID, latent state, reward or a reference solution.',
        intervention='Original native agent until a completed lookup yields unresolved unique-line identity for one user-reported phone. Once per trial only: same bounded fresh customer and up to8 returned line-detail read actions, then a source-bound identity notice. Original native agent chooses repairs, all policy and consent preserved. Never rewrite model-selected tool arguments.',
        matched='Same DeepSeek model/temperature/output caps, original native environment/user/tools/evaluator, initial prompts, task/seed and per-role model caps. Same data-access permissions; candidate may acquire extra actual native reads. No planner or failure feedback in either arm.',
        model='deepseek-flash',thinking='disabled',temperature=0,seed=300,max_steps=200,max_errors=10,
        max_calls_per_case=130,max_calls_by_role=dict(agent=64,user=64,judge=2),max_total_tokens_per_case=1500000,max_output_tokens=2048,
        max_new_calls=16*130,max_scripted_reads_per_case=9,new_planner_calls=0,automatic_retry=False,
        ordering='Fixed cohort order. Alternate arm order by SHA256(case); sequential independent branches, no cross-arm feedback.',
        freeze='All8 tasks, method and resources fixed before the first new response. No outcome-selected expansion or mid-batch candidate updates.',
        evaluation='Original ALL after each full trajectory seal. All8 per arm retained; non-scored and unsent remain visible. Stop new dispatch on first transport or local fatal.',
        accounting='All16 branches are fresh calls with durable request/response usage; no earlier prefix/plan cache or original wrong-attempt budget. Extra scripted native reads reported separately. Actual CNY unknown.',
        decision='Report paired wins/losses, success over all8, actual activation/actions and consumption. A small positive result supports further prospective checks; any regressions analyzed without retroactively altering this cohort. No SOTA or guaranteed module value claim.',
        limitations='Official public tasks from the same telecom benchmark and shared task families, not a certified hidden test set. DeepSeek substitutes official paper models and explicit native caps may differ. No direct comparison with collaborator90 controlled repairs.',actual_cost_cny=None)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)))
    print(json.dumps(dict(prepared=str(out),tasks=len(rows),excluded=len(exposed),new_native_branches=16,max_new_calls=protocol['max_new_calls'],initial_prompts_equal=True)))


def verify(out):
    p=load(out/'PROTOCOL.json');assert digest(p)==load(out/'PROTOCOL_FROZEN.json')['sha256']
    for name,key in (('COHORT.json','cohort_sha256'),('EXPOSURE_MANIFEST.json','exposure_sha256'),('NATIVE_SOURCE_PINS.json','native_pins_sha256')):assert sha(out/name)==p[key]
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin,rel
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    assert sha(ROOT/'reports/TAU2_PUBLIC_SIMULATION_PROVENANCE_20261117.json')==p['source_provenance_sha256']
    assert sha(NATIVE/'data/tau2/domains/telecom/tasks.json')==p['official_task_file_sha256']
    rows=load(out/'COHORT.json')
    for row in rows:
        for name,pin in row['files'].items():assert sha(out/row['case']/name)==pin
    return p,rows


def run_branch(folder,safe,task,enabled,p):
    env=N.get_environment();agent,user=participants_online(safe,env,enabled)
    save(folder/'INITIAL_PROMPTS.json',dict(agent=agent.system_prompt,user=user.system_prompt))
    bridge=NativeBridge(folder/'network',max_calls=p['max_calls_per_case'],max_total_tokens=p['max_total_tokens_per_case'],
        max_output_tokens=p['max_output_tokens'],role_caps=p['max_calls_by_role'])
    ROUTER.current=bridge;orch=ObservedOrchestrator(domain='telecom',agent=agent,user=user,environment=env,task=safe,
        max_steps=p['max_steps'],max_errors=p['max_errors'],seed=p['seed']);orch.folder=folder
    simulation=None;status='not_started';error=None
    try:
        simulation=orch.run();status='trajectory_complete';raw=simulation.model_dump(mode='json');save(folder/'TRAJECTORY_FROZEN.json',dict(sha256=digest(raw),simulation=raw))
        simulation.reward_info=API.evaluate_simulation(simulation=simulation,task=task,evaluation_type=API.EvaluationType.ALL,solo_mode=False,domain='telecom')
        save(folder/'EVALUATED_SIMULATION.json',simulation.model_dump(mode='json'));status='scored'
    except StopNativeCase as exc:error=exc.kind;status='transport_stopped'
    except Exception as exc:error=type(exc).__name__;status='local_or_evaluator_error'
    finally:
        messages=[m.model_dump(mode='json') for m in orch.trajectory];save(folder/'LAST_TRAJECTORY.json',dict(messages=messages,sha256=digest(messages),status=status))
        save(folder/'ACCOUNTING.json',bridge.provider.accounting());ROUTER.current=None
        if enabled:save(folder/'RESOLVER_RECORD.json',agent.audit_record())
    result=dict(status=status,error_type=error,reward=simulation.reward_info.reward if simulation and simulation.reward_info else None,
        calls=bridge.provider.calls,tokens=bridge.provider.used_tokens,unknown_reserved_tokens=bridge.provider.unknown_reserved_tokens,
        roles=bridge.role_counts,activated=bool(agent.resolver) if enabled else False,scripted_native_reads=agent.serial if enabled else 0,actual_cost_cny=None)
    save(folder/'CASE_SUMMARY.json',result);return result


def order(case):return ARMS if int(digest(case)[:8],16)%2==0 else ARMS[::-1]


def live(out):
    p,rows=verify(out);configure_key()
    with (out/'STARTED.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),protocol=digest(p)),f)
    branches=[];error=None
    try:
        for row in rows:
            folder=out/row['case'];safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
            for arm in order(row['case']):
                value=run_branch(folder/arm,safe.model_copy(deep=True),task,arm=='online_resolver',p)
                branches.append(dict(case=row['case'],arm=arm,**value));save(out/'PROGRESS.json',dict(completed=len(branches),scheduled=2*p['n'],latest=branches[-1]));print(json.dumps(branches[-1]),flush=True)
                if value['status']!='scored':raise StopNativeCase('non_scored_native_branch')
    except StopNativeCase as exc:error=exc.kind
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'BRANCHES_FROZEN.json',dict(sha256=digest(branches),branches=branches))
        if error:save(out/'STOPPED.json',dict(error_type=error,no_retry=True))
        result=dict(scope=p['scope'],scheduled=2*p['n'],processed=len(branches),scored=sum(b['status']=='scored' for b in branches),error=error,
            arms={a:dict(scheduled=p['n'],scored=sum(b['arm']==a and b['status']=='scored' for b in branches),solved=sum(b['arm']==a and b['reward']==1 for b in branches)) for a in ARMS},
            **durable_usage(out),actual_cost_cny=None,branches=branches)
        save(out/'SUMMARY.json',result);print(json.dumps({k:v for k,v in result.items() if k!='branches'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    prepare(a.out) if a.phase=='prepare' else live(a.out)
