"""Exercise the one-action feedback on real frozen failures, without an API."""
import hashlib
import json
import os

from run_attribution import HERE, save
from run_repair import environment
from v28_rsi.discriminating_feedback import clean_plan
from v28_rsi.evidence_program_seed import evidence_program
from v28_rsi.program_agent import InvocationAPI, ProgramAgent


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def audit():
    results=[]
    for name in ('role_repair_09','role_grounded_frontier_18'):
        root=HERE/'studies'/name
        frozen=read(root/'PREDICTIONS_FROZEN.json')
        for row in read(root/'cohort.json')['rows']:
            path=root/'repair'/row['case_id']/'strong_fixed.json'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=frozen[str(path.relative_to(root))]:
                raise ValueError('Frozen prediction mismatch')
            best=read(path)['best']
            if best['outcome']['success']:
                continue
            plan=clean_plan(best)
            if not plan:
                results.append({'case':row['case_id'],'run':name,'reason':'No clean nonempty incumbent','tests':[]})
                continue
            env=environment(row['task_id'])
            agent=ProgramAgent(object(),phase='repair',env=env,max_calls=0,max_replays=4,evidence_feedback=True)
            rerun=env.execute(plan)
            if rerun!=best['outcome']:
                raise ValueError(f'Frozen incumbent no longer replays: {row["case_id"]}')
            agent.incumbent=best
            agent.trials=[best]
            program=evidence_program()
            indices=[i for i in reversed(range(len(plan))) if rerun['tool_results'][i]['mutating']
                     and plan.count(plan[i])==1][:4]
            tests=[]
            for index in indices:
                api=InvocationAPI(agent,program,'offline_action_contrast',context=agent.context())
                receipt=api.test_action(plan,index)
                tests.append({'action_name':plan[index]['name'],'index':index,
                              'goal_deficit_reduction':receipt.get('goal_deficit_reduction'),
                              'changed_public_sensors':receipt.get('changed_public_sensors'),
                              'verified': 'goal_deficit_reduction' in receipt})
            results.append({'case':row['case_id'],'run':name,'incumbent_reproduced':True,
                            'replay_cost':agent.replays,'tests':tests})
    report={'cases':results,'new_api_calls':0,
            'scope':'All failed strong-fixed incumbents in two frozen development batches. One-action exclusions use the original evaluator. The reported marginal effect is local; no winning audit plan is available to later inference.'}
    save(HERE/'ACTION_FEEDBACK_AUDIT.json',report)
    return report


if __name__=='__main__':
    report=audit()
    tests=[t for r in report['cases'] for t in r['tests']]
    print(json.dumps({'cases':len(report['cases']),'replays':len(tests),
        'positive':sum((r['goal_deficit_reduction'] or 0)>0 for r in tests),
        'negative':sum((r['goal_deficit_reduction'] or 0)<0 for r in tests),
        'equal':sum(r['goal_deficit_reduction']==0 for r in tests),
        'inconclusive':sum(not r['verified'] for r in tests)},ensure_ascii=False),flush=True)
    os._exit(0)
