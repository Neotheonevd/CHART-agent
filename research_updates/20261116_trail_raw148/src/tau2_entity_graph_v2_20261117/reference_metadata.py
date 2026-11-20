"""Treat optional graph citations as diagnostics, not execution authority.

Frozen planner text/fields are retained byte-for-value. Fact/source binding,
step kind, role/tool validity and native execution permissions remain enforced.
"""
from continue_graph import *

PARENT_DONE=ROOT/'runs/tau2_entity_graph4_20261117_03'


def validate_operational(raw,packet,arm):
    refs=raw.get('used_link_ids') if isinstance(raw,dict) else None
    if not isinstance(refs,list) or any(not isinstance(x,str) for x in refs):raise ValueError('Invalid citation field shape')
    candidate=deepcopy(raw);candidate['used_link_ids']=[]
    plan=validate_plan(candidate,packet,arm);plan['used_link_ids']=list(refs)
    allowed={e['id'] for e in packet['entity_graph']['edges']} if arm=='entity_graph' else set()
    return plan,dict(valid=[r for r in refs if r in allowed],invalid=[r for r in refs if r not in allowed],
        interpretation='Optional adjacency citations are audit metadata. They never authorize a tool or establish a fact; original plan text remains fallible.')


def prepare_metadata(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    p,rows=verify(PARENT_DONE);audit=load(PARENT_DONE/'OFFLINE_AUDIT.json');assert audit['passed'] and audit['scored']==4 and audit['invalid_plan']==4
    assert audit['branches_sha256']==sha(PARENT_DONE/'BRANCHES_FROZEN.json')
    for name in ('COHORT.json','PREFLIGHT.json','PREFIX_COSTS.json','NATIVE_SOURCE_PINS.json'):(out/name).write_bytes((PARENT_DONE/name).read_bytes())
    ds=load(PARENT_DONE/'PLANNING_DISPOSITIONS.json');plans={};metadata={};reuses=[]
    for row in rows:
        for name in row['files']:
            target=out/row['case']/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((PARENT_DONE/row['case']/name).read_bytes())
    for d in ds:
        row=next(r for r in rows if r['case']==d['case']);arm=d['arm'];packet=load(out/row['case']/'PACKET.json');part=Path(d['origin'])
        assert load(part/'REQUEST.json')==expected_request(packet,arm)
        record=inspect_complete(part,Path(d['network']),d['receipt_index']);assert all(record[k]==d[k] for k in record)
        raw=json.loads(load(part/'RESULT.json')['content']);plan,diagnostic=validate_operational(raw,packet,arm)
        # No guidance, next step or reference string is rewritten to improve a
        # result. The only change is whether optional citation audit failure
        # blocks execution. Plans were generated before all parent rollouts.
        for name in ('guidance','used_fact_ids','used_source_ids','used_link_ids','challenged_claim','probe','branches','uncertainty'):assert plan[name]==raw.get(name)
        plans[row['case']+':'+arm]=plan;metadata[row['case']+':'+arm]=diagnostic;save(out/row['case']/arm/'PLAN.json',plan)
        if arm=='entity_graph':
            origin=PARENT_DONE/row['case']/arm;assert plan==load(origin/'PLAN.json')
            reuses.append(dict(case=row['case'],arm=arm,origin=str(origin),files={name:sha(origin/name) for name in ('PLAN.json','TRAJECTORY_FROZEN.json','EVALUATED_SIMULATION.json','LAST_TRAJECTORY.json','CASE_SUMMARY.json','network/api.json')}))
    save(out/'PLANNING_DISPOSITIONS.json',ds);save(out/'PLANS_FROZEN.json',dict(sha256=digest(plans),plans=plans));save(out/'CITATION_DIAGNOSTICS.json',metadata);save(out/'REUSED_GRAPH_MANIFEST.json',reuses)
    p.update(scope='Diagnostic follow-up of optional-citation hard gate, same previously sealed graph/flat plans and observations. Same native permissions and factual reference validation; graph results reused exactly. Exposed4-case repair, not independent graph validation.',
        metadata_policy_code={str(Path(__file__).relative_to(ROOT)):sha(Path(__file__)),str(TASK/'test_metadata.py'):sha(TASK/'test_metadata.py')},
        parent_completed=str(PARENT_DONE),parent_audit_sha256=sha(PARENT_DONE/'OFFLINE_AUDIT.json'),
        prepared_files={name:sha(out/name) for name in ('PLANNING_DISPOSITIONS.json','PLANS_FROZEN.json','CITATION_DIAGNOSTICS.json','REUSED_GRAPH_MANIFEST.json')},
        citation_policy='A list of optional adjacency citations is preserved as fallible plan metadata; invalid graph citation IDs are reported but do not veto a plan. Source IDs/fact IDs, instruction schema, role/tool permissions and native policy/consent remain enforced. Neither planner nor host executes a suggested tool.',
        reuse='Same8 raw plans generated before parent branch outcomes. All4 graph PLAN values and native requests are identical, so their previously audited completed native branches are reused. Execute only4 never-run flat branches. No new planner request or model-output editing.',
        prospective_limit='This admission-policy correction was chosen after seeing graph outcomes; classify as diagnostic continuation, not a prospectively registered generalization test. Same frozen plans prevent result-driven plan selection.',
        max_new_calls=520,new_planning_calls=0,new_native_branches=4,headline='All4perarm scored after removing metadata-only veto, separately retain earlier invalid-plan experiment. Do not cite prior3vs0 as graph efficacy.')
    save(out/'PROTOCOL.json',p);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(p)))
    print(json.dumps(dict(prepared=str(out),frozen_original_plans=8,reused_graph_branches=4,new_flat_branches=4,invalid_citation_fields=sum(bool(v['invalid']) for v in metadata.values()),new_planner_calls=0)))


def verify_metadata(out):
    p,rows=verify(out)
    for rel,pin in p['metadata_policy_code'].items():assert sha(ROOT/rel)==pin
    assert sha(PARENT_DONE/'OFFLINE_AUDIT.json')==p['parent_audit_sha256']
    for name,pin in p['prepared_files'].items():assert sha(out/name)==pin
    for row in load(out/'REUSED_GRAPH_MANIFEST.json'):
        for name,pin in row['files'].items():assert sha(Path(row['origin'])/name)==pin
    return p,rows


def live_metadata(out):
    p,rows=verify_metadata(out);configure_key()
    with (out/'STARTED.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),protocol=digest(p)),f)
    plans=load(out/'PLANS_FROZEN.json');assert plans['sha256']==digest(plans['plans']);branches=[];error=None
    try:
        for row,arm in order_rows(rows):
            folder=out/row['case']
            if arm=='entity_graph':
                source=PARENT_DONE/row['case']/arm;value=load(source/'CASE_SUMMARY.json')
                value=dict(**value,reused_from=str(source),new_physical_calls=0,new_known_tokens=0)
                save(folder/arm/'CASE_SUMMARY.json',value);save(folder/arm/'CACHE.json',dict(origin=str(source),scope='Exact unchanged plan and native arguments; original physical usage charged logically'))
            else:
                task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'))
                value=run_branch(folder/arm,safe,task,plans['plans'][row['case']+':'+arm],p)
                value=dict(**value,new_physical_calls=value['physical_calls'],new_known_tokens=value['known_tokens'])
            branches.append(dict(case=row['case'],arm=arm,**value));save(out/'PROGRESS.json',dict(completed=len(branches),scheduled=8,latest=branches[-1]));print(json.dumps(branches[-1]),flush=True)
            if value['status']!='scored':raise StopNativeCase('non_scored_native_branch')
    except StopNativeCase as exc:error=exc.kind
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'BRANCHES_FROZEN.json',dict(sha256=digest(branches),branches=branches))
        if error:save(out/'STOPPED.json',dict(error_type=error,no_retry=True))
        s=dict(scope=p['scope'],scheduled=8,processed=len(branches),scored=sum(b['status']=='scored' for b in branches),error=error,
            arms={a:dict(scheduled=4,scored=sum(b['arm']==a and b['status']=='scored' for b in branches),solved=sum(b['arm']==a and b['reward']==1 for b in branches)) for a in ARMS},
            **durable_usage(out),actual_cost_cny=None,branches=branches)
        save(out/'SUMMARY.json',s);print(json.dumps({k:v for k,v in s.items() if k!='branches'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    prepare_metadata(a.out) if a.phase=='prepare' else live_metadata(a.out)
