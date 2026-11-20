"""Post-result action deletion diagnostics; never modifies frozen inference."""
from study_online import *
sys.path.insert(0,str(OWN.parent/'tau2_probe_repair_20261117'))
from audit_probe import action_check


def diagnose(out):
    a=load(out/'OFFLINE_AUDIT.json');assert a['passed'];items=[]
    for case in a['paired']['wins']:
        folder=out/case;task=N.Task.model_validate(load(folder/'EVALUATOR_PRIVATE_TASK.json'));safe=N.Task.model_validate(load(folder/'INFERENCE_TASK.json'))
        # Native first-pass tasks may contain a short original initialization
        # history; none of the new rollout choices are put into the prefix.
        history=safe.initial_state.message_history if safe.initial_state and safe.initial_state.message_history else []
        for arm in ARMS:
            sim=SimulationRun.model_validate(load(folder/arm/'EVALUATED_SIMULATION.json'))
            value=action_check(folder/arm,task,history,sim)
            items.append(dict(case=case,arm=arm,**value))
    result=dict(passed=True,scope='Post-hoc diagnostics of the two first-pass paired wins only; full8-case score remains unchanged. Original tools rerun, no model calls.',
        audit_sha256=sha(out/'OFFLINE_AUDIT.json'),cases=items,model_calls=0,
        interpretation='Deleting one realized state-changing action with all later action choices fixed tests necessity in that realized sequence; not adaptive counterfactual, minimal set, unique blame, or proof the identity mechanism alone caused every gain.')
    save(out/'WIN_ACTION_DIAGNOSTICS.json',result);save(ROOT/'reports/TAU2_ONLINE_RESOLVER_WINS_20261117.json',result)
    print(json.dumps(dict(passed=True,cases=[{k:r[k] for k in ('case','arm','environment_reward','full_tool_errors','individually_necessary_in_fixed_future')} for r in items])))


if __name__=='__main__':diagnose(Path(sys.argv[1]).resolve())
