"""Executable-U extension; reuse controls only after exact replay verification."""
import argparse
import concurrent.futures
import copy
import hashlib
import json
from pathlib import Path
import shutil
import traceback

from run_repair import HERE,environment,save,load_config,provider
from v28_rsi.repair import RepairSession


class RecordedControl:
    def __init__(self,records):
        self.records=[r for r in records if r['stage'] in {'repair_operator','repair_proposal'}]
        self.index=0

    def generate(self,request):
        expected=self.records[self.index]
        if request!=expected['request']:raise AssertionError('Frozen fixed-U request differs at '+str(self.index))
        self.index+=1
        return copy.deepcopy(expected['response'])


def run_one(row,source,out,calls):
    src=source/row['case_id'];folder=out/row['case_id'];folder.mkdir()
    initial=json.loads((src/'initial.json').read_text(encoding='utf-8'))
    control=json.loads((src/'fixed_u.json').read_text(encoding='utf-8'))
    diagnosis=None
    if (src/'v28_diagnosis.json').exists():
        raw=json.loads((src/'v28_diagnosis.json').read_text(encoding='utf-8'));diagnosis=raw.get('decision')
        if diagnosis is None:diagnosis={'diagnosis_unavailable':True,'observed_failure_feedback_only':True}
        shutil.copyfile(src/'v28_diagnosis.json',folder/'v28_diagnosis.json')
    # Replay already-paid model outputs through current code and real tools.
    # Equality of EVERY request verifies the fixed-U path was not weakened.
    replay=RecordedControl(control['records'])
    check=RepairSession(replay,environment(row['task_id']),mode='fixed_u',max_calls=calls,rounds=8,
        diagnosis=diagnosis,initial=initial['best'],initial_feedback=initial['feedback']).run()
    if replay.index!=len(replay.records) or check['best']['outcome']!=control['best']['outcome']:
        raise AssertionError('Fixed-U executable result differs from recorded control')
    shutil.copyfile(src/'initial.json',folder/'initial.json');shutil.copyfile(src/'fixed_u.json',folder/'fixed_u.json')
    save(folder/'CONTROL_REPLAY.json',{'all_model_requests_exact':True,'requests_checked':replay.index,
        'actual_tool_outcome_exact':True,'new_model_calls':0,'control_source':str(src/'fixed_u.json'),
        'control_sha256':hashlib.sha256((src/'fixed_u.json').read_bytes()).hexdigest()})
    print('CONTROL_REPLAY_VERIFIED',row['case_id'],replay.index,flush=True)
    ap=provider(folder/'rsi',calls,3000000)
    session=RepairSession(ap,environment(row['task_id']),mode='rsi',max_calls=calls,rounds=8,
        diagnosis=diagnosis,initial=initial['best'],initial_feedback=initial['feedback'])
    try:result=session.run()
    except Exception as exc:result=session.result();result['execution_error']={'type':type(exc).__name__,'traceback':traceback.format_exc()}
    result['v28_diagnosis_available']=bool(diagnosis and not diagnosis.get('diagnosis_unavailable'))
    save(folder/'rsi.json',result)
    print('PROGRAM_RSI_DONE',row['case_id'],result['best']['outcome']['success'],result['u_version'],result['u_program']['proposal_mode'],flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--run',required=True)
    p.add_argument('--workers',type=int,default=2);args=p.parse_args()
    source=HERE/'studies'/args.source
    if not (source/'scores.json').exists():raise ValueError('Source run must be fully complete')
    out=HERE/'studies'/args.run;out.mkdir(exist_ok=False)
    cohort=json.loads((source/'cohort.json').read_text(encoding='utf-8'));calls=json.loads((source/'protocol.json').read_text())['args']['calls']
    save(out/'cohort.json',cohort)
    files=list((HERE/'v28_rsi').rglob('*.py'))+[Path(__file__)]
    code={str(f.relative_to(HERE)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    save(out/'protocol.json',{'source_run':str(source),'all_cases_retained':True,'fixed_control':'Exact request-by-request offline replay required before reuse.',
         'scope':'Development iteration with reusable executable U grammar, not unseen validation.',
         'code':code,'calls_per_rsi_case':calls,'max_new_calls':len(cohort['rows'])*calls,
         'accounting':'New API journals contain RSI marginal cost only. Shared preparation and fixed-U costs are referenced from source run, not free.'})
    for f in files:
        q=out/'code_snapshot'/f.relative_to(HERE);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,q)
    load_config()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for f in concurrent.futures.as_completed([pool.submit(run_one,r,source,out,calls) for r in cohort['rows']]):f.result()
    scores=[]
    for r in cohort['rows']:
        for arm in ('initial','fixed_u','rsi'):
            d=json.loads((out/r['case_id']/(arm+'.json')).read_text(encoding='utf-8'))
            scores.append({'case_id':r['case_id'],'arm':arm,'success':d['best']['outcome']['success'],
                'absolute_error':d['best']['outcome']['absolute_error'],'u_version':d['u_version'],'u_used_later':d['u_used_later'],
                'execution_error':bool(d.get('execution_error')),'v28_diagnosis_available':d.get('v28_diagnosis_available')})
    save(out/'scores.json',scores);print('PROGRAM_STUDY_COMPLETE',out,flush=True)


if __name__=='__main__':main()
