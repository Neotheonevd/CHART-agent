"""Post-hoc search-space audit using recorded public proposals, zero model API.

This deliberately larger local replay budget measures whether existing plans
contain a recoverable combination. It is NOT a model/RSI benchmark result and
must never supply winning plans as future inference input.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
from run_attribution import HERE,save
from run_repair import TAU,Tau2Recovery
from v28_rsi.core import digest


def audit(name,arm,max_plans,max_evaluations):
    root=HERE/'studies'/name
    frozen=json.loads((root/'PREDICTIONS_FROZEN.json').read_text(encoding='utf-8'))
    rows=json.loads((root/'cohort.json').read_text(encoding='utf-8'))['rows']
    results=[]
    for row in rows:
        if row['dataset']!='repair':continue
        path=root/'repair'/row['case_id']/(arm+'.json')
        rel=str(path.relative_to(root))
        if hashlib.sha256(path.read_bytes()).hexdigest()!=frozen[rel]:raise ValueError('Frozen prediction changed')
        data=json.loads(path.read_text(encoding='utf-8'))
        if data['best']['outcome'].get('success'):
            results.append({'case':row['case_id'],'already_solved_by_model':True,'new_local_tests':0})
            continue
        plans=[];known=set()
        for t in data.get('trials',[]):
            plan=(t.get('proposal') or {}).get('changes')
            if isinstance(plan,list) and plan:
                known.add(digest(plan))
                if plan not in plans and len(plans)<max_plans:plans.append(copy.deepcopy(plan))
        candidates=[];seen=set(known)
        for i,a in enumerate(plans):
            for j,b in enumerate(plans):
                if i==j:continue
                merged=list(a)
                for action in b:
                    if action not in merged:merged.append(action)
                for proposal in (a+b,merged):
                    key=digest(proposal)
                    if len(proposal)<=10 and key not in seen:
                        seen.add(key);candidates.append(proposal)
        env=Tau2Recovery(TAU,row['task_id'],max_replays=max_evaluations+2,
                        actors=('user','assistant'),max_changes=10)
        records=[];found=None
        for proposal in candidates[:max_evaluations]:
            try:
                outcome=env.execute(proposal)
                row_result={'proposal_hash':digest(proposal),'success':outcome['success'],
                    'absolute_error':outcome['absolute_error'],
                    'assertion_deficit':outcome['absolute_error']-len(outcome.get('errors',[])),
                    'tool_errors':len(outcome.get('errors',[]))}
            except (ValueError,KeyError,TypeError) as exc:
                row_result={'proposal_hash':digest(proposal),'success':False,'contract_error_type':type(exc).__name__}
            records.append(row_result)
            if row_result['success']:
                found={'proposal_hash':digest(proposal),'local_test_index':len(records)}
                break
        results.append({'case':row['case_id'],'already_solved_by_model':False,
            'recorded_unique_plans_used':len(plans),'new_pair_combinations':len(candidates),
            'new_local_tests':len(records),'bounded_combination_solution':found,
            'scope_exhausted':len(records)==len(candidates),'records':records,
            'environment_stats':env.stats})
    result={'source_run':name,'source_arm':arm,'model_API_calls':0,
        'selection':'Every source case retained. Plan pool is the first chronological unique recorded plans, without outcome selection.',
        'limits':{'max_plans':max_plans,'max_extra_local_evaluations_per_failed_case':max_evaluations,'max_actions':10},
        'cases':results,'interpretation':'A found combination diagnoses a search-allocation opportunity. Absence under this bounded operator family does not prove the action space cannot solve the task. These higher-budget local oracle tests are never model/RSI scores or new inference examples.'}
    save(root/(arm+'_SEARCH_SPACE_AUDIT.json'),result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--arm',default='strong_fixed')
    p.add_argument('--max-plans',type=int,default=16);p.add_argument('--max-evaluations',type=int,default=256);args=p.parse_args()
    result=audit(args.run,args.arm,args.max_plans,args.max_evaluations)
    print(json.dumps({'model_API_calls':0,'cases':[{k:v for k,v in r.items() if k not in ['records','environment_stats']} for r in result['cases']]},ensure_ascii=False),flush=True)
    os._exit(0)
