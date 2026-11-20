"""All114 official tasks, full original CERI vs removed cross-task learning.

Execution is bounded in contiguous batches; the fixed target remains114 pairs.
Only complete, exactly reproducible old paths can be cached. Any unresolved
paid attempt prevents new dispatch; continuation never means resending it.
"""
from adapter import *
import socket

ARMS=('full_learning','frozen_learning')
COHORT_SIZE=114


def source_pins():
    tree=load(ROOT/'reports/COLLABORATOR_SOURCE_TREE_20261117.json');assert tree['sha']=='3166604ac0eaee0b6456e4a378c4aa02a7987c62' and not tree.get('truncated')
    expected={row['path']:row['sha'] for row in tree['tree'] if row['type']=='blob'}
    # Enumerate the pinned Git tree, including vendored imports; a local glob
    # could silently omit a dependency missing from the clean source copy.
    paths=[UPSTREAM/rel for rel in expected if rel.startswith('v28_upgrade/v28_rsi/') and rel.endswith('.py')]+[UPSTREAM/'v28_upgrade'/name for name in ('run_tau2_carrier_full.py','run_tau2_feedback_comparison.py','run_tau2_residual_trial.py','run_tau2_graph_live.py')]
    pins={}
    for path in paths:
        rel=path.relative_to(UPSTREAM).as_posix();body=path.read_bytes()
        # Clean copies match exact Git blob bytes. One upstream file contains
        # an intentional CRLF byte sequence, so blanket normalization is wrong.
        blob=hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest()
        assert blob==expected[rel],rel
        pins[str(path.relative_to(ROOT))]=dict(sha256=sha(path),git_blob=blob,crlf_count=body.count(b'\r\n'))
    return pins


def prepare(out):
    out=out.resolve();assert out.is_relative_to(ROOT/'runs');out.mkdir(parents=True,exist_ok=False)
    tasks=N.get_tasks();assert len(tasks)==COHORT_SIZE and len({t.id for t in tasks})==COHORT_SIZE
    pins=source_pins();save(out/'UPSTREAM_SOURCE_PINS.json',pins)
    prefix=prefix_manifest();save(out/'KNOWN_PREFIX.json',prefix);save(out/'TEXT_INTERFACE_COMPAT.json',TEXT_INTERFACE_COMPAT)
    native=load(ROOT/'reports/TAU2_V012_SOURCE_AUDIT_20261116.json')['source_file_sha256'];save(out/'NATIVE_SOURCE_PINS.json',native)
    provenance=load(ROOT/'reports/TAU2_PUBLIC_SIMULATION_PROVENANCE_20261117.json');assert provenance['passed']
    for rel,data in provenance['source_files'].items():assert sha(NATIVE/rel)==data['sha256']
    exposed=set()
    for path in (ROOT/'runs').glob('tau2_*/**/EVALUATOR_PRIVATE_TASK.json'):
        if not path.is_relative_to(out) and any(path.parent.glob('**/network/api.json')):
            # A prepared task file alone is not evidence of a past rollout.
            exposed.add(load(path).get('id'))
    rows=[]
    for index,task in enumerate(tasks):
        case='task_'+hashlib.sha256(task.id.encode()).hexdigest()[:16];folder=out/case;safe=inference_task(task)
        env=N.get_environment();agent,user=participants(safe,env)
        prompts=dict(agent=agent.system_prompt,user=user.system_prompt)
        assert task.id not in canonical(prompts) and safe.evaluation_criteria is None and safe.description is None and safe.ticket is None
        save(folder/'EVALUATOR_PRIVATE_TASK.json',task.model_dump(mode='json'));save(folder/'INFERENCE_TASK.json',safe.model_dump(mode='json'));save(folder/'INITIAL_PROMPTS.json',prompts)
        rows.append(dict(index=index,case=case,previous_local_native_exposure=task.id in exposed,files={name:sha(folder/name) for name in ('EVALUATOR_PRIVATE_TASK.json','INFERENCE_TASK.json','INITIAL_PROMPTS.json')}))
    save(out/'COHORT.json',rows)
    code=list(OWN.glob('*.py'))+[HERE/name for name in ('native_bridge.py','native_transport.py','run_native.py','run_repair.py','repair_view.py','audit_native.py','audit_repair.py')]
    protocol=dict(scope='All114 official Telecom tasks in official file order: unmodified current collaborator CarrierExecutionAgent and PlannerExperience, online public-trajectory cross-task learning versus identical source with cross-task observe disabled. New native full-cohort run, not exact reproduction of unshared historical logs.',
        n=COHORT_SIZE,scheduled_branches=228,arms=list(ARMS),profile=PROFILE,upstream_commit='3166604ac0eaee0b6456e4a378c4aa02a7987c62',native_commit='40f46d3540dc95aca145ddecb0464fdd9a1e8c15',
        cohort_sha256=sha(out/'COHORT.json'),official_tasks_sha256=sha(NATIVE/'data/tau2/domains/telecom/tasks.json'),
        frozen_files={name:sha(out/name) for name in ('UPSTREAM_SOURCE_PINS.json','NATIVE_SOURCE_PINS.json','KNOWN_PREFIX.json','TEXT_INTERFACE_COMPAT.json')},code={str(path.relative_to(ROOT)):sha(path) for path in code},
        native_interface_adapter='CERI expects the newer proposal-only LLMAgent._generate_next_message hook, absent in v0.1.2. Both arms expose the original v0.1.2 generate_next_message body minus its final response append, returning the proposal alone. The collaborator then validates/revises and appends once. No prompts/tools/user/environment/evaluator source or CERI algorithm changed. Exact AST derivation and fallback regression saved. This is an explicit compatibility port, not an exact historical runtime reproduction.',
        known_first_response_prefix=prefix,
        source_boundary='All 93 collaborator Python files, including vendored imports, match exact GitHub blob bytes. No source edits. Only imported source uuid4 generators are scoped to an append-only random-ID tape; exact IDs are replayed for audit, not actions or model outputs. Native tools/environment/user/evaluator source remains unchanged.',
        learning='Separate initially empty streams, same profile and capabilities. Per task current_graphs cleared. Full arm observes only finished visible-trajectory feedback after trajectory seal and before the next task; frozen arm computes but does not observe feedback. Original source excludes private user tools, task IDs and rewards. Full persistent evidence/seen-task guards, policy hashes, events and lineage saved and exactly reconstructed.',
        cache='For every frozen arm, attempt an offline full replay under its own frozen experience using the full-arm complete requests/responses and UUID tape. Reuse only if every model input, actual native message/tool result, terminal score and ID consumption matches. If policy changes any input/action, run a new frozen branch from its original task start. This is exact conditional shared-response reuse, not independent stochastic replication or outcome-selected sampling. Cache comparison uses no network and never fabricates a response.',
        ordering='Official task file order. Full then frozen for each task, fixed before calls; per-arm streams are independent. Outcomes do not tune parameters or select cases.',
        model='deepseek-flash',thinking='disabled',temperature=0,seed=300,max_steps=200,max_errors=10,max_output_tokens=2048,
        role_call_caps=dict(agent=60,user=60,judge=2),role_token_caps=dict(agent=1200000,user=1200000,judge=100000),max_native_calls=122,max_native_tokens=2500000,
        max_new_model_calls=228*122,max_cases_per_batch=8,
        budget_match='Agent/user caps60calls and1.2Mtokens each follow current collaborator graph runner. Same caps botharms. Explicit extra judge cap2/100k; source-only model seed is not forwarded to undocumented API. Both initial prompts identical. Historical exact sample/seed/raw responses not shared, so this is a new transparent run.',
        denominator='All114 scheduled perarm. Report completed/scored/success and remaining separately; cache retains cases, stopped/invalid/unsent not silently dropped. Do not convert paired-complete subset to full114 accuracy.',
        batch='Contiguous at most8 new task pairs per invocation. Only terminal audited pairs can rebuild state. Any unfinished batch marker, unresolved source attempt, stopped API or local error prevents new dispatch. No automatic resend. Next batch continues next never-attempted task; does not restart a prior command.',
        evaluation='Original ALL after trajectory seal; evaluator task separate from stripped inference. Feedback never uses score. Source exclusion list for feedback preserved.',
        decision='Measure actual cross-task policy updates, later consumption and same-source learning removal. If all relevant paths reproduce without learning, do not claim RSI gains merely because policy hashes changed. Use full-source failures/efficiency evidence to develop one later candidate.',
        limitations=f"Public benchmark includes at least {sum(r['previous_local_native_exposure'] for r in rows)} previously used local native tasks identified by existing saved task files, plus shared task families and prior collaborator benchmark use. This count is a local-record lower bound, not proof of non-exposure for other tasks. No hidden-test or fresh-task-only claim. Full/frozen source is the collaborator method, not our new invention. Earlier8 resolver results use a different capped protocol and remain historical references, not matched proof over CERI.",
        actual_cost_cny=None,automatic_retry=False)
    save(out/'PROTOCOL.json',protocol);save(out/'PROTOCOL_FROZEN.json',dict(sha256=digest(protocol)));save(out/'PAIRS.json',[])
    summary(out,rows,[],None)
    print(json.dumps(dict(prepared=str(out),scheduled_pairs=len(rows),source_files=len(pins),prior_exposed=sum(r['previous_local_native_exposure'] for r in rows),max_cases_per_batch=8)))


def verify(out):
    p=load(out/'PROTOCOL.json');assert digest(p)==load(out/'PROTOCOL_FROZEN.json')['sha256'] and sha(out/'COHORT.json')==p['cohort_sha256']
    for rel,pin in p['code'].items():assert sha(ROOT/rel)==pin,rel
    for name,pin in p['frozen_files'].items():assert sha(out/name)==pin
    for rel,value in load(out/'UPSTREAM_SOURCE_PINS.json').items():assert sha(ROOT/rel)==value['sha256']
    for rel,pin in load(out/'NATIVE_SOURCE_PINS.json').items():assert sha(NATIVE/rel)==pin
    assert sha(NATIVE/'data/tau2/domains/telecom/tasks.json')==p['official_tasks_sha256']
    assert p['known_first_response_prefix']==prefix_manifest() and load(out/'TEXT_INTERFACE_COMPAT.json')==TEXT_INTERFACE_COMPAT
    rows=load(out/'COHORT.json')
    for row in rows:
        for name,pin in row['files'].items():assert sha(out/row['case']/name)==pin
    amendment=load(out/'AUDIT_AMENDMENT.json')
    assert amendment['original_protocol_sha256']==sha(out/'PROTOCOL.json')
    for rel,pin in amendment['code'].items():assert sha(ROOT/rel)==pin,rel
    return p,rows


def resolved_stop(out):
    if (out/'STOPPED_AFTER_AMENDMENT.json').exists():return False
    proof=out/'CHECKPOINT_RECOVERY.json'
    return proof.exists() and load(proof)['resolved_stop_sha256']==sha(out/'STOPPED.json') and load(proof)['passed'] is True


def restore(out,rows,pairs,arm):
    stream=PlannerExperience(PROFILE)
    for index,pair in enumerate(pairs):
        assert pair['index']==index and pair['case']==rows[index]['case']
        path=out/pair['case']/'PAIR_FROZEN.json';assert sha(path)==pair['pair_sha256'];record=load(path)
        for rel,pin in record['files'].items():assert sha(out/pair['case']/rel)==pin
        cp=checkpoint(out/pair['case']/arm);assert cp['before']==snapshot(stream)
        if cp['observed']:stream.observe(index,unpack(cp['native_feedback']))
        stream.execution.extend(unpack(cp['native_steps']));assert cp['after']==snapshot(stream)
    stream.current_graphs.clear();return stream


def network_check(folder,p):
    prefix=checked_prefix(folder);networks=([Path(prefix['origin'])/'network'] if prefix else [])+[folder/'network']
    usage={role:0 for role in p['role_token_caps']};counts={role:0 for role in p['role_call_caps']}
    for network in networks:
        verify_network(network)
        for receipt in load(network/'api.json')['receipts']:
            role=receipt['audit_role'];assert usage[role]+receipt['reserved_tokens']<=p['role_token_caps'][role]
            assert not receipt.get('budget_overrun');usage[role]+=receipt['usage']['total_tokens'];counts[role]+=1
            assert counts[role]<=p['role_call_caps'][role]
    assert sum(counts.values())<=p['max_native_calls'] and sum(usage.values())<=p['max_native_tokens']
    return dict(calls=sum(counts.values()),tokens=sum(usage.values()),roles=counts,role_tokens=usage)


def summary(out,rows,pairs,error):
    records=[load(out/p['case']/'PAIR_FROZEN.json') for p in pairs]
    values={arm:[r['branches'][arm] for r in records] for arm in ARMS}
    costs=durable_usage(out);lookup={p['case']:r for p,r in zip(pairs,records)}
    wins=[case for case,r in lookup.items() if r['branches']['full_learning']['reward']==1 and r['branches']['frozen_learning']['reward']!=1]
    losses=[case for case,r in lookup.items() if r['branches']['frozen_learning']['reward']==1 and r['branches']['full_learning']['reward']!=1]
    result=dict(scope='Full114 original-source CERI cross-task learning removal; running denominator stays114 perarm',scheduled_pairs=len(rows),completed_pairs=len(pairs),remaining_pairs=len(rows)-len(pairs),error=error,
        arms={a:dict(scheduled=len(rows),scored=len(values[a]),solved=sum(v['reward']==1 for v in values[a]),logical_calls=sum(v['calls'] for v in values[a]),logical_tokens=sum(v['tokens'] for v in values[a])) for a in ARMS},
        paired_complete=dict(wins=wins,losses=losses,ties=len(pairs)-len(wins)-len(losses)),cache_equivalent_frozen_paths=sum(bool(v.get('cache')) for v in values['frozen_learning']),
        source_policy_updates=sum(bool(v['policy_changed']) for v in values['full_learning']),**costs,
        inherited_completed_prefix=dict(calls=1,known_tokens=3660,prior_run='tau2_full_ceri114_20261117_06',unscored_local_interface_error=True),
        total_paid_calls_including_prefix=costs['physical_calls']+1,total_known_tokens_including_prefix=costs['known_tokens']+3660,actual_cost_cny=None)
    save(out/'SUMMARY.json',result);return result


def batch(out,limit):
    p,rows=verify(out);assert 0<limit<=p['max_cases_per_batch']
    if (out/'STOPPED.json').exists() and not resolved_stop(out):raise ValueError('Stopped study requires review; no automatic continuation')
    for marker in out.glob('BATCH_*_STARTED.json'):
        if not marker.with_name(marker.name.replace('_STARTED','_DONE')).exists():raise ValueError('Prior batch is not terminal; inspect its existing handle, never restart')
    pairs=load(out/'PAIRS.json');streams={a:restore(out,rows,pairs,a) for a in ARMS}
    if len(pairs)==len(rows):raise ValueError('All pairs already complete')
    configure_key();number=len(list(out.glob('BATCH_*_STARTED.json')))+1;stem='BATCH_'+str(number).zfill(3)
    marker=out/(stem+'_STARTED.json')
    with marker.open('x',encoding='utf-8') as f:json.dump(dict(pid=os.getpid(),protocol=digest(p),next_index=len(pairs),limit=limit),f)
    error=None;attempted=0
    try:
        for row in rows[len(pairs):len(pairs)+limit]:
            attempted+=1;folder=out/row['case'];safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));index=row['index']
            full=folder/'full_learning';before=deepcopy(streams['full_learning'])
            a=run_branch(full,safe.model_copy(deep=True),task,streams['full_learning'],index,True,p)
            if a['status']!='scored':raise StopNativeCase('non_scored_full_'+str(a['error_type']))
            with ExitStack() as guard:
                for name in ('connect','connect_ex'):guard.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network in replay')))
                checked=replay_branch(full,safe.model_copy(deep=True),task,before,index,True)
                assert snapshot(before)==snapshot(streams['full_learning'])
                net=network_check(full,p);assert net['calls']==a['calls'] and net['tokens']==a['tokens']
            save(full/'EXACT_REPLAY_AUDIT.json',dict(passed=True,**net,policy_after=streams['full_learning'].policy_hash,uuid_values=checked['source_uuid_values']))
            print(json.dumps(dict(index=index,case=row['case'],arm='full_learning',**a)),flush=True)
            frozen=folder/'frozen_learning';probe=deepcopy(streams['frozen_learning']);miss=None
            try:
                with ExitStack() as guard:
                    for name in ('connect','connect_ex'):guard.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network in cache probe')))
                    replayed=replay_branch(full,safe.model_copy(deep=True),task,probe,index,False,policy_probe=True)
            except ReplayMismatch as exc:miss=exc.kind
            if miss is None:
                streams['frozen_learning']=probe
                b={**a,'policy_before':replayed['experience']['before']['policy_hash'],'policy_after':probe.policy_hash,'policy_changed':False,'new_calls':0,'new_tokens':0,'cache':True}
                save(frozen/'CACHE.json',dict(origin=str(full),reason='All native/model inputs/actions/terminal evaluation exactly replay under frozen experience',source_audit_sha256=sha(full/'EXACT_REPLAY_AUDIT.json')))
                save(frozen/'EXPERIENCE.json',replayed['experience']);save(frozen/'CASE_SUMMARY.json',b)
            else:
                before=deepcopy(streams['frozen_learning'])
                b=run_branch(frozen,safe.model_copy(deep=True),task,streams['frozen_learning'],index,False,p)
                if b['status']!='scored':raise StopNativeCase('non_scored_frozen_'+str(b['error_type']))
                with ExitStack() as guard:
                    for name in ('connect','connect_ex'):guard.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network in replay')))
                    checked=replay_branch(frozen,safe.model_copy(deep=True),task,before,index,False)
                    assert snapshot(before)==snapshot(streams['frozen_learning']);net=network_check(frozen,p)
                    assert net['calls']==b['calls'] and net['tokens']==b['tokens']
                b={**b,'cache':False};save(frozen/'EXACT_REPLAY_AUDIT.json',dict(passed=True,**net,policy_after=before.policy_hash,uuid_values=checked['source_uuid_values']))
                save(frozen/'CACHE_MISS.json',dict(reason=miss,no_network_during_probe=True));save(frozen/'CASE_SUMMARY.json',b)
            assert b['policy_before']==b['policy_after']==PlannerExperience(PROFILE).policy_hash
            print(json.dumps(dict(index=index,case=row['case'],arm='frozen_learning',**b)),flush=True)
            filepins={str(path.relative_to(folder)):sha(path) for arm in ARMS for path in (folder/arm).rglob('*') if path.is_file() and path.suffix in ('.json','.jsonl')}
            record=dict(index=index,case=row['case'],branches=dict(full_learning=a,frozen_learning=b),files=filepins)
            save(folder/'PAIR_FROZEN.json',record);pairs.append(dict(index=index,case=row['case'],pair_sha256=sha(folder/'PAIR_FROZEN.json')));save(out/'PAIRS.json',pairs)
            s=summary(out,rows,pairs,None);save(out/'PROGRESS.json',dict(completed_pairs=len(pairs),scheduled_pairs=len(rows),latest_index=index,physical_calls=s['physical_calls'],known_tokens=s['known_tokens']))
            for arm in ARMS:assert snapshot(restore(out,rows,pairs,arm))==snapshot(streams[arm])
    except StopNativeCase as exc:error=exc.kind
    except Exception as exc:error=type(exc).__name__;save(out/(stem+'_ERROR.json'),dict(error_type=error,message=str(exc)[:300],traceback=traceback.format_exc()))
    finally:
        if error:save(out/'STOPPED_AFTER_AMENDMENT.json',dict(error_type=error,no_retry=True,batch=number,completed_pairs=len(pairs)))
        s=summary(out,rows,pairs,error);save(out/(stem+'_DONE.json'),dict(error=error,attempted_pairs=attempted,completed_pairs=len(pairs),remaining_pairs=len(rows)-len(pairs),protocol_sha256=sha(out/'PROTOCOL.json')))
        print(json.dumps(s),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('phase',choices=['prepare','batch']);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--limit',type=int,default=8);args=ap.parse_args()
    prepare(args.out) if args.phase=='prepare' else batch(args.out,args.limit)
