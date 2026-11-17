"""Keep COMPLETE invalid plans as failures; continue never-sent work only.

The frozen v2 graph, prompts, role validation and native methods are unchanged.
No repair of invalid references and no retry of the two completed responses.
"""
from study_graph import *

PRIOR=ROOT/'runs/tau2_entity_graph4_20261117_02'


def expected_request(packet,arm):
    return dict(messages=wire_messages([N.messages.SystemMessage(role='system',content=PROMPT),N.messages.UserMessage(role='user',content=canonical(plan_payload(packet,arm)))]),audit_role='planner')


def order_rows(rows):
    for row in rows:
        order=ARMS if int(digest(row['case'])[:8],16)%2==0 else ARMS[::-1]
        for arm in order:yield row,arm


def inspect_complete(part,network,index):
    ledger=load(network/'api.json');r=ledger['receipts'][index]
    request=load(part/'REQUEST.json');body,reservation=PlanningProvider(HTTPConfig(response_mode='native_message',max_output_tokens=4096)).prepare(request)
    assert r['status']=='COMPLETE' and not r.get('budget_overrun') and r['request_hash']==digest(body) and r['reserved_tokens']==reservation
    wire=network/r['wire_response_file'];assert sha(wire)==r['response_sha256']
    envelope=load(wire);raw=load(part/'RESULT.json');assert raw==envelope['choices'][0]['message'] and digest(raw)==r['parsed_response_hash']
    assert envelope['usage']==r['usage'] and envelope['id']==r['response_id']
    return dict(origin=str(part),network=str(network),receipt_index=index,request_sha256=sha(part/'REQUEST.json'),response_sha256=sha(part/'RESULT.json'),
        wire=str(wire),wire_sha256=sha(wire),request_hash=digest(body),tokens=r['usage']['total_tokens'])


def prepare_continuation(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    p,rows=verify(PRIOR);old=load(PRIOR/'SUMMARY.json');assert old['attempted']==0 and old['physical_calls']==2 and old['unknown_reserved_tokens']==0
    for name in ('COHORT.json','PREFLIGHT.json','PREFIX_COSTS.json','NATIVE_SOURCE_PINS.json'):(out/name).write_bytes((PRIOR/name).read_bytes())
    for row in rows:
        for name in row['files']:
            target=out/row['case']/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((PRIOR/row['case']/name).read_bytes())
    parts=sorted((PRIOR/'planning/calls').glob('call_*'));assert len(parts)==2
    manifest=[]
    for i,((row,arm),part) in enumerate(zip(order_rows(rows),parts)):
        req=expected_request(load(out/row['case']/'PACKET.json'),arm);assert load(part/'REQUEST.json')==req
        record=inspect_complete(part,PRIOR/'planning',i);record.update(case=row['case'],arm=arm)
        try:plan=validate_plan(json.loads(load(part/'RESULT.json')['content']),load(out/row['case']/'PACKET.json'),arm);admitted=True;error=None
        except (ValueError,json.JSONDecodeError) as exc:admitted=False;error=str(exc)
        record.update(admitted=admitted,error_type=error);manifest.append(record)
    assert manifest[0]['admitted'] and not manifest[1]['admitted']
    save(out/'CACHED_PLANNING_MANIFEST.json',manifest)
    p.update(continuation_of=str(PRIOR),continuation_code={str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))},
        cached_planning_manifest_sha256=sha(out/'CACHED_PLANNING_MANIFEST.json'),new_planning_calls=6,
        completed_invalid='A COMPLETE planner response with invalid JSON/source refs/step schema is a failed case-arm, retained in denominator with no native rollout. Keep its exact response, do not fix or regenerate it. Continue other never-sent plans. UNKNOWN/rejection/budget/I/O/native fatal still stops new dispatch.',
        freeze='All8 plan dispositions (including invalid) are sealed before any native continuation. Same v2 methods/prompt/validator; only batch failure handling differs.',
        max_new_calls=1046,prior_v2_calls_reused=2,prior_v2_tokens_reused=old['known_tokens'],
        warning='Any graph-vs-flat difference driven by an invalid-link output is an end-to-end reliability effect, not evidence of better semantic reasoning. Report it separately.')
    save(out/'PROTOCOL.json',p);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(p)))
    print(json.dumps(dict(prepared=str(out),cached_responses=2,invalid_plan_retained=1,new_plan_calls_at_most=6,no_model_calls=True)))


def live_continuation(out):
    p,rows=verify(out)
    for rel,pin in p['continuation_code'].items():assert sha(ROOT/rel)==pin
    assert sha(out/'CACHED_PLANNING_MANIFEST.json')==p['cached_planning_manifest_sha256']
    cached=load(out/'CACHED_PLANNING_MANIFEST.json')
    for r in cached:assert inspect_complete(Path(r['origin']),Path(r['network']),r['receipt_index'])=={k:v for k,v in r.items() if k not in ('case','arm','admitted','error_type')}
    configure_key()
    with (out/'STARTED.json').open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),protocol=digest(p)),f)
    planner=NativeBridge(out/'planning',max_calls=6,max_total_tokens=p['planner_total_tokens'],max_output_tokens=4096,role_caps=dict(planner=6),provider_class=PlanningProvider)
    plans={};dispositions=[];branches=[];error=None
    try:
        for i,(row,arm) in enumerate(order_rows(rows)):
            packet=load(out/row['case']/'PACKET.json');parse_error=None;raw=None
            if i<2:
                r=cached[i];part=Path(r['origin']);assert r['case']==row['case'] and r['arm']==arm and load(part/'REQUEST.json')==expected_request(packet,arm)
                try:raw=json.loads(load(part/'RESULT.json')['content'])
                except json.JSONDecodeError as exc:parse_error=type(exc).__name__
                record={k:v for k,v in r.items() if k not in ('admitted','error_type')};record['reused']=True
            else:
                index=planner.provider.calls
                try:raw,_=planned_call(out/'planning',PROMPT,plan_payload(packet,arm),'planner',6,4096,p['planner_total_tokens'],bridge=planner)
                except json.JSONDecodeError as exc:parse_error=type(exc).__name__
                part=out/'planning/calls'/('call_'+str(index+1).zfill(4)+'_planner')
                record=dict(**inspect_complete(part,out/'planning',index),case=row['case'],arm=arm,reused=False)
            try:
                if parse_error:raise ValueError(parse_error)
                plan=validate_plan(raw,packet,arm);entry=dict(status='admitted',plan=plan)
                save(out/row['case']/arm/'PLAN.json',plan)
            except ValueError as exc:
                entry=dict(status='completed_invalid_plan',plan=None,error_type=str(exc))
                save(out/row['case']/arm/'PLANNING_FAILURE.json',entry)
            plans[row['case']+':'+arm]=entry;record['status']=entry['status'];dispositions.append(record)
            save(out/'PLANNING_DISPOSITIONS.json',dispositions);print(json.dumps(dict(case=row['case'],arm=arm,status=entry['status'],reused=record['reused'])),flush=True)
        save(out/'PLANS_FROZEN.json',dict(sha256=digest(plans),plans=plans))
        for row,arm in order_rows(rows):
            folder=out/row['case'];entry=plans[row['case']+':'+arm]
            if entry['status']!='admitted':
                value=dict(status='completed_invalid_plan',error_type=entry['error_type'],reward=None,native_steps=0,messages=0,physical_calls=0,known_tokens=0,unknown_reserved_tokens=0,role_counts={},actual_cost_cny=None)
                save(folder/arm/'CASE_SUMMARY.json',value)
            else:
                task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'))
                value=run_branch(folder/arm,safe,task,entry['plan'],p)
            branches.append(dict(case=row['case'],arm=arm,**value));save(out/'PROGRESS.json',dict(completed=len(branches),scheduled=8,latest=branches[-1]));print(json.dumps(branches[-1]),flush=True)
            if value['status'] not in ('scored','completed_invalid_plan'):raise StopNativeCase('non_scored_native_branch')
    except StopNativeCase as exc:error=exc.kind
    except Exception as exc:error=type(exc).__name__
    finally:
        save(out/'BRANCHES_FROZEN.json',dict(sha256=digest(branches),branches=branches))
        if error:save(out/'STOPPED.json',dict(error_type=error,no_retry=True))
        summary=dict(scope=p['scope'],scheduled=8,processed=len(branches),scored=sum(b['status']=='scored' for b in branches),error=error,
            invalid_plan=sum(b['status']=='completed_invalid_plan' for b in branches),
            arms={arm:dict(scheduled=4,scored=sum(b['arm']==arm and b['status']=='scored' for b in branches),invalid=sum(b['arm']==arm and b['status']=='completed_invalid_plan' for b in branches),solved=sum(b['arm']==arm and b['reward']==1 for b in branches)) for arm in ARMS},
            **durable_usage(out),actual_cost_cny=None,branches=branches)
        save(out/'SUMMARY.json',summary);print(json.dumps({k:v for k,v in summary.items() if k!='branches'}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','live']);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    prepare_continuation(a.out) if a.phase=='prepare' else live_continuation(a.out)
