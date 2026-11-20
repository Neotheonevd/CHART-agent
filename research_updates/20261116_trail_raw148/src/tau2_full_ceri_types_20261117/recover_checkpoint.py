"""Offline-only recovery of an audited completed trajectory; never resend it."""
from study_full import *


def recover(out):
    assert not (out/'CHECKPOINT_RECOVERY.json').exists()
    p,rows=verify(out);assert load(out/'PAIRS.json')==[]
    assert load(out/'STOPPED.json')['error_type']=='AssertionError'
    assert all(m.with_name(m.name.replace('_STARTED','_DONE')).exists() for m in out.glob('BATCH_*_STARTED.json'))
    row=rows[0];folder=out/row['case'];full=folder/'full_learning';frozen=folder/'frozen_learning'
    assert not frozen.exists()
    a=load(full/'CASE_SUMMARY.json');assert a['status']=='scored' and not a['unknown_reserved_tokens']
    safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'));task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'))
    with ExitStack() as guard:
        for name in ('connect','connect_ex'):guard.enter_context(patch.object(socket.socket,name,side_effect=AssertionError('Offline recovery forbids network')))
        full_stream=PlannerExperience(PROFILE)
        replayed=replay_branch(full,safe.model_copy(deep=True),task,full_stream,0,True,policy_probe=True)
        cp=replayed['experience'];legacy={k:v for k,v in cp.items() if k not in ('native_feedback','native_steps')}
        assert canonical(legacy)==canonical(load(full/'EXPERIENCE.json')), 'Audit amendment changed more than type representation'
        assert unpack(cp['native_feedback'])==final_feedback(SimulationRun.model_validate(load(full/'EVALUATED_SIMULATION.json')).messages)
        save(full/'EXPERIENCE_TYPED.json',cp)
        checked=replay_branch(full,safe.model_copy(deep=True),task,PlannerExperience(PROFILE),0,True)
        net=network_check(full,p);assert net['calls']==a['calls'] and net['tokens']==a['tokens']
        save(full/'EXACT_REPLAY_AUDIT.json',dict(passed=True,**net,policy_after=full_stream.policy_hash,uuid_values=checked['source_uuid_values'],audit_amendment_sha256=sha(out/'AUDIT_AMENDMENT.json')))
        frozen_stream=PlannerExperience(PROFILE)
        counterpart=replay_branch(full,safe.model_copy(deep=True),task,frozen_stream,0,False,policy_probe=True)
        b={**a,'policy_before':counterpart['experience']['before']['policy_hash'],'policy_after':frozen_stream.policy_hash,'policy_changed':False,'new_calls':0,'new_tokens':0,'cache':True}
        assert b['policy_before']==b['policy_after']
        save(frozen/'CACHE.json',dict(origin=str(full),reason='Exact whole native path under independent frozen-learning state',source_audit_sha256=sha(full/'EXACT_REPLAY_AUDIT.json')))
        save(frozen/'EXPERIENCE.json',counterpart['experience']);save(frozen/'CASE_SUMMARY.json',b)
        filepins={str(path.relative_to(folder)):sha(path) for arm in ARMS for path in (folder/arm).rglob('*') if path.is_file() and path.suffix in ('.json','.jsonl')}
        record=dict(index=0,case=row['case'],branches=dict(full_learning=a,frozen_learning=b),files=filepins)
        save(folder/'PAIR_FROZEN.json',record);pairs=[dict(index=0,case=row['case'],pair_sha256=sha(folder/'PAIR_FROZEN.json'))]
        for arm,stream in [('full_learning',full_stream),('frozen_learning',frozen_stream)]:
            assert snapshot(restore(out,rows,pairs,arm))==snapshot(stream)
        save(out/'CHECKPOINT_RECOVERY_ORIGINAL_SUMMARY.json',load(out/'SUMMARY.json'))
        save(out/'PAIRS.json',pairs);summary(out,rows,pairs,None)
        report=dict(passed=True,resolved_stop_sha256=sha(out/'STOPPED.json'),original_protocol_sha256=sha(out/'PROTOCOL.json'),
            amendment_sha256=sha(out/'AUDIT_AMENDMENT.json'),new_calls=0,existing_calls_replayed=18,existing_known_tokens=102247,
            change='Serialize native tuple/list distinctions explicitly; compare JSON-visible legacy checkpoint exactly. Live model/tool/environment/learning decisions unchanged. Original checkpoint and stop retained.',
            native_paths_replayed=3,first_pair=dict(full=1,frozen=1),next_never_attempted_index=1)
        save(out/'CHECKPOINT_RECOVERY.json',report);print(json.dumps(report))


if __name__=='__main__':recover(Path(sys.argv[1]).resolve())
