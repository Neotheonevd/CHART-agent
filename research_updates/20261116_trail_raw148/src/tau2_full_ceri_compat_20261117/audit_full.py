"""Audit every completed pair, replaying chronological source learning anew."""
from study_full import *
from collections import Counter


def audit(out):
    p,rows=verify(out);pairs=load(out/'PAIRS.json');s=load(out/'SUMMARY.json')
    assert s['error'] is None and not (out/'STOPPED.json').exists()
    for started in out.glob('BATCH_*_STARTED.json'):assert started.with_name(started.name.replace('_STARTED','_DONE')).exists()
    streams={a:PlannerExperience(PROFILE) for a in ARMS};details=[];ids=[];tokens=0;roles=Counter();empty=PlannerExperience(PROFILE).policy_hash
    official=N.get_tasks();assert len(official)==p['n']
    with ExitStack() as guard:
        for name in ('connect','connect_ex'):guard.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('No network during full-source audit')))
        for index,pair in enumerate(pairs):
            assert pair['index']==index;folder=out/pair['case'];record=load(folder/'PAIR_FROZEN.json');assert sha(folder/'PAIR_FROZEN.json')==pair['pair_sha256']
            for rel,pin in record['files'].items():assert sha(folder/rel)==pin
            task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'))
            assert task==official[index] and safe==inference_task(task)
            for arm in ARMS:
                target=folder/arm;value=record['branches'][arm];cached=value.get('cache',False);origin=folder/'full_learning' if cached else target
                before=snapshot(streams[arm]);expected_cp=load(target/'EXPERIENCE.json');assert before==expected_cp['before']
                net=network_check(origin,p)
                if not cached:
                    report=verify_network(origin/'network');ids.extend(report['ids']);tokens+=report['tokens'];roles.update(report['roles'])
                assert net['calls']==value['calls'] and net['tokens']==value['tokens']
                for call in replay_call_dirs(origin):assert task.id not in canonical(load(call/'REQUEST.json')['messages'])
                frozen=load(origin/'TRAJECTORY_FROZEN.json');assert frozen['sha256']==digest(frozen['simulation'])
                sim=load(origin/'EVALUATED_SIMULATION.json');sim['reward_info']=None;assert sim==frozen['simulation']
                proof=replay_branch(origin,safe.model_copy(deep=True),task,streams[arm],index,arm=='full_learning',policy_probe=cached)
                assert proof['experience']==expected_cp and proof['reward']==value['reward'] and snapshot(streams[arm])==expected_cp['after']
                if arm=='frozen_learning':assert streams[arm].policy_hash==empty and not expected_cp['observed']
                for step in expected_cp['steps']:
                    if step.get('witness_tasks'):assert all(t<index for t in step['witness_tasks'])
                details.append(dict(index=index,case=pair['case'],arm=arm,cached=cached,reward=value['reward'],calls=value['calls'],tokens=value['tokens'],
                    policy_before=value['policy_before'],policy_after=value['policy_after'],policy_changed=value['policy_changed'],
                    began_with_updated_policy=value['policy_before']!=empty,source_events=expected_cp['steps'],source_lineage=streams[arm].lineage,
                    exact_native_and_learning_replay=True,uuid_values=proof['source_uuid_values']))
            print(json.dumps(dict(index=index,case=pair['case'],full=record['branches']['full_learning']['reward'],frozen=record['branches']['frozen_learning']['reward'],cached=record['branches']['frozen_learning'].get('cache',False),replayed=True)),flush=True)
    assert len(ids)==len(set(ids))==s['physical_calls'] and tokens==s['known_tokens'] and not s['unknown_reserved_tokens']
    for arm in ARMS:assert snapshot(restore(out,rows,pairs,arm))==snapshot(streams[arm])
    result=dict(passed=True,scope=p['scope'],scheduled_pairs=114,completed_pairs=len(pairs),remaining_pairs=114-len(pairs),
        arms=s['arms'],paired_complete=s['paired_complete'],physical_calls=len(ids),known_tokens=tokens,unknown=0,actual_cost_cny=None,
        roles=dict(roles),cache_equivalent_frozen_paths=s['cache_equivalent_frozen_paths'],source_policy_updates=s['source_policy_updates'],
        exact_counterfactual_changed_paths=len(pairs)-s['cache_equivalent_frozen_paths'],all_native_and_chronological_learning_replayed=True,
        source_unchanged=True,learning_excludes_private_tools_and_rewards=True,uuid_replay_changes_identifiers_only=True,
        native_interface_adapter=p['native_interface_adapter'],inherited_completed_prefix=s['inherited_completed_prefix'],
        total_paid_calls_including_prefix=s['total_paid_calls_including_prefix'],total_known_tokens_including_prefix=s['total_known_tokens_including_prefix'],
        protocol_sha256=sha(out/'PROTOCOL.json'),pairs_sha256=sha(out/'PAIRS.json'),cases=details,
        limits=['Full114 target remains; completed prefix is not the full benchmark. Remaining cases cannot be silently dropped.',
            'Cache-equivalent controls are exact shared-response counterfactual paths, not fresh independent replications. All cached logical usage counted perarm.',
            'Original collaborator code and its update algorithm, not a new RSI method. Historical paper raw protocol not reproduced; explicit local seed/caps/order.',
            'Public tasks include previous local development exposure. No unseen/SOTA or collaborator-superiority claim.'])
    save(out/'OFFLINE_AUDIT.json',result);save(ROOT/'reports/TAU2_FULL_CERI114_LATEST_AUDIT_20261117.json',result)
    print(json.dumps({k:v for k,v in result.items() if k!='cases'}))


if __name__=='__main__':audit(Path(sys.argv[1]).resolve())
