"""Freeze unmodified public environment snapshots, without model calls.

These are actual initial observations, not invented failure trajectories or
completed self-revisions. Hidden task IDs stay outside inference contexts.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from run_attribution import HERE,save
from run_repair import TAU,environment
from v28_rsi.core import digest
from v28_rsi.program_agent import ProgramAgent


class NoModel:
    calls=0
    used_tokens=0
    def generate(self,request):raise RuntimeError('Snapshot freezing cannot call a model')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True)
    p.add_argument('--n',type=int,default=8);p.add_argument('--offset',type=int,default=6)
    p.add_argument('--min-faults',type=int,default=2)
    p.add_argument('--exclude-cohort',action='append',default=[])
    p.add_argument('--stratum',action='append',default=[],metavar='CATEGORY=COUNT')
    args=p.parse_args()
    out=HERE/'studies'/args.run
    task_file=TAU/'data/tau2/domains/telecom/tasks.json'
    tasks=json.loads(task_file.read_text(encoding='utf-8'))
    excluded=set()
    for source in args.exclude_cohort:
        prior=json.loads((HERE/'studies'/source/'cohort.json').read_text(encoding='utf-8'))['rows']
        excluded.update(r['task_id'] for r in prior if 'task_id' in r)
    tasks=[t for t in tasks if '[PERSONA:Hard]' in t['id'] and t['id'] not in excluded
           and t['id'].split('[PERSONA:',1)[0].count('|')+1>=args.min_faults]
    tasks.sort(key=lambda t:digest({'task':t['id'],'seed':'v28-rsi-repair-20261103'}))
    strata={}
    for specification in args.stratum:
        name,count=specification.split('=',1)
        if not name or name in strata or int(count)<=0:raise ValueError('Invalid repair stratum')
        strata[name]=int(count)
    def stratum(task):
        return task['id'].split(']',1)[0][1:].split(':',1)[0]
    if strata:
        if sum(strata.values())!=args.n:raise ValueError('Stratum counts must sum to the frozen cohort size')
        selected=[]
        for name,count in strata.items():
            candidates=[task for task in tasks if stratum(task)==name]
            selected.extend(candidates[args.offset:args.offset+count])
    else:
        selected=tasks[args.offset:args.offset+args.n]
    if len(selected)!=args.n:raise ValueError('Insufficient fresh population')
    out.mkdir(exist_ok=False)
    rows=[]
    for task in selected:
        row={'dataset':'repair','task_id':task['id'],'case_id':'tau2-'+digest(task['id'])[:16]}
        if strata:row['evaluation_stratum']=stratum(task)
        rows.append(row)
        env=environment(row['task_id'])
        agent=ProgramAgent(NoModel(),phase='repair',env=env)
        context=agent.context()
        if context['trials'] or context['trajectory']:raise ValueError('A fresh snapshot has no performed attempts')
        save(out/'repair'/row['case_id']/'INITIAL_CONTEXT.json',context)
    save(out/'cohort.json',{'rows':rows,'selection':'Fixed task-metadata/hash order; no performance filtering.',
        'offset':args.offset,'minimum_injected_faults_metadata_only':args.min_faults,'excluded_prior_cohorts':args.exclude_cohort,
        'stratum_counts':strata,
        'not_unseen_test':True})
    save(out/'protocol.json',{'args':vars(args),'kind':'Fresh unmodified controlled-recovery snapshots, zero model calls; not a self-revision event.',
        'task_file_sha256':hashlib.sha256(task_file.read_bytes()).hexdigest(),
        'inference_information':'Only public requirements, tool schemas and actual initial diagnostics; no encoded fault task_id, initialization or assertion text.',
        'scope':'New development instances; not official tau dialogue leaderboard or independent final test.'})
    save(out/'SNAPSHOTS_FROZEN.json',{str(f.relative_to(out)):hashlib.sha256(f.read_bytes()).hexdigest() for f in out.rglob('INITIAL_CONTEXT.json')})
    print('FRESH_SNAPSHOTS_FROZEN',len(rows),'model_calls',0,flush=True)


if __name__=='__main__':
    main()
    # No model requests exist and every snapshot is closed/atomically saved.
    # Avoid retaining tau2's imported background workers after this CLI ends.
    os._exit(0)
