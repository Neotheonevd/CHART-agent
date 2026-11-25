"""Frozen public-task selection; real tools; no hidden assertion text in calls."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import sys
import traceback

from run_attribution import HERE,save,load_config,provider
from v28_rsi.core import digest
from v28_rsi.frontend import Frontend
from v28_rsi.evolution import V28EvolutionSession
from v28_rsi.repair import RepairSession
sys.path.insert(0,str(HERE.parent/'implementation'))
from corex_rsi.tau2_adapter import Tau2Recovery

TAU=HERE.parent.parent/'初步实验/tau2-bench'


def environment(task):
    return Tau2Recovery(TAU,task,max_replays=80,actors=('user','assistant'),max_changes=10)


def run_case(row,out,calls,recursive=False):
    folder=out/row['case_id'];folder.mkdir(parents=True)
    env=environment(row['task_id'])
    p=provider(folder/'initial',5,800000)
    seed=RepairSession(p,env,mode='fixed_u',max_calls=4,rounds=1)
    seed_result=seed.run();initial=seed_result['best'];save(folder/'initial.json',seed_result)
    diagnosis=None
    if not initial['outcome']['success']:
        # A failed model intervention now exists. Its source-grounded diagnosis
        # uses the original CoREx preparation and comparison, shared by arms.
        history=[{'name':'User','content':json.dumps(env.public_instructions,ensure_ascii=False)},
                 {'name':'Tool','content':json.dumps(env.execute()['public_diagnostics'],ensure_ascii=False)}]
        for rec in seed_result['feedback']:
            trial=rec.get('trial')
            if trial:
                history+=[{'name':'RepairAgent','content':json.dumps({'procedure':trial['procedure'],'proposed_changes':trial['changes']},ensure_ascii=False)},
                          {'name':'Tool','content':json.dumps(trial['outcome'],ensure_ascii=False)}]
        public={'question':'Diagnose the concrete failure of the observed RepairAgent intervention to meet the public user requirements. Tool outcomes are observations. Do not blame the user for an initial environmental fault.','history':history}
        fp=provider(folder/'v28_diagnosis',20,1800000)
        front=Frontend(fp,row['case_id'],public)
        try:
            checkpoint,receipt=front.run();diagnosis=V28EvolutionSession(checkpoint,fp,mode='legacy').run()['decision']
            save(folder/'v28_diagnosis.json',{'decision':diagnosis,**receipt,'original_core_unmodified':True})
        except Exception as exc:
            save(folder/'v28_diagnosis.json',{'decision':None,'records':front.records,'error_type':type(exc).__name__,'traceback':traceback.format_exc()})
            diagnosis={'diagnosis_unavailable':True,'observed_failure_feedback_only':True}
    for arm in ('fixed_u','rsi'):
        # Fresh per-arm objects: both replays and diagnostic budgets are equal.
        ap=provider(folder/arm,calls,2600000)
        session_type=RepairSession
        if recursive:
            from v28_rsi.recursive import RecursiveRepairSession
            session_type=RecursiveRepairSession
        session=session_type(ap,environment(row['task_id']),mode=arm,max_calls=calls,rounds=8,diagnosis=diagnosis,initial=initial,initial_feedback=seed_result['feedback'])
        try:result=session.run()
        except Exception as exc:result=session.result();result['execution_error']={'type':type(exc).__name__,'traceback':traceback.format_exc()}
        result['v28_diagnosis_available']=bool(diagnosis and not diagnosis.get('diagnosis_unavailable'))
        save(folder/(arm+'.json'),result)
        print('REPAIR_DONE',row['case_id'],arm,result['best']['outcome']['success'],ap.calls,result['u_version'],flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--n',type=int,default=2)
    parser.add_argument('--calls',type=int,default=24);parser.add_argument('--workers',type=int,default=2);parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--recursive',action='store_true',help='Enable editable future self-revision procedure; effectiveness unproven.')
    args=parser.parse_args();out=HERE/'studies'/args.run;out.mkdir(parents=True,exist_ok=False)
    tasks=json.loads((TAU/'data/tau2/domains/telecom/tasks.json').read_text(encoding='utf-8'))
    # Fault-family metadata controls cohort selection only. It is never sent to
    # the planner; neither hidden initializations nor assertion schemas are sent.
    candidates=[t for t in tasks if '[PERSONA:Hard]' in t['id'] and '|' in t['id']]
    candidates.sort(key=lambda t:digest({'task':t['id'],'seed':'v28-rsi-repair-20261103'}))
    rows=[{'task_id':t['id'],'case_id':'tau2-'+digest(t['id'])[:16]} for t in candidates[:args.n]]
    save(out/'cohort.json',{'rows':rows,'development_only':True,'selection':'Hash order, multi-fault Hard metadata, no action solution or assertion used'})
    import hashlib
    save(out/'protocol.json',{'args':vars(args),'total_call_cap':args.n*(5+20+2*args.calls),
        'task_file_sha256':hashlib.sha256((TAU/'data/tau2/domains/telecom/tasks.json').read_bytes()).hexdigest(),
        'code_sha256':{str(p.relative_to(HERE)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),HERE/'v28_rsi/repair.py']},
        'scope':'Controlled tau2 recovery with public tools; NOT official full dialogue score','shared_initial_cost_counted':True,
        'U_acceptance':'Positive task effect, strict old/new isolated execution improvement, changed descendant, later live use'})
    print('REPAIR_FROZEN',len(rows),flush=True)
    if args.prepare_only:return
    load_config()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run_case,r,out,args.calls,args.recursive) for r in rows]):f.result()
    scores=[]
    for r in rows:
        folder=out/r['case_id']
        for arm in ('initial','fixed_u','rsi'):
            d=json.loads((folder/(arm+'.json')).read_text(encoding='utf-8'))
            scores.append({'case_id':r['case_id'],'arm':arm,'success':d['best']['outcome']['success'],
                'absolute_error':d['best']['outcome']['absolute_error'],'u_version':d['u_version'],
                'u_used_later':d['u_used_later'],'execution_error':bool(d.get('execution_error')),
                'v28_diagnosis_available':d.get('v28_diagnosis_available')})
    save(out/'scores.json',scores);print('REPAIR_COMPLETE',out,flush=True)


if __name__=='__main__':main()
