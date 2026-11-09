"""Independent offline replay of saved task-method utility calculations."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


HERE=Path(__file__).resolve().parent


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True);args=p.parse_args()
    root=(HERE/'studies').resolve();out=(root/args.run).resolve()
    if out.parent!=root:raise ValueError('Invalid study path')
    protocol=read(out/'protocol.json');errors=[]
    for name,value in read(out/'PREDICTIONS_FROZEN.json').items():
        target=(out/name.replace('\\','/')).resolve()
        if not target.is_relative_to(out) or sha(target)!=value:errors.append('Frozen file differs: '+name)
    for name,value in protocol['code'].items():
        target=out/'code_snapshot'/name
        if sha(target)!=value:errors.append('Startup code differs: '+name)
    sys.path.insert(0,str(out/'code_snapshot/v28_upgrade'))
    from v28_rsi.capability_agent import CapabilityBundle,compare_reports
    from v28_rsi.core import digest
    from v28_rsi.meta_utility import goal_deficit
    parent=CapabilityBundle(**read(out/'SEED_BUNDLE.json'))
    child=CapabilityBundle(**read(out/'CANDIDATE.json')['candidate'])
    members=[('local',out/'LOCAL_TRIAL.json',out/'local')]
    members.extend((phase,t,t.parent) for phase in ('validation','future')
                   for t in sorted((out/phase).glob('*/TRIAL.json')))
    rows=[]
    for phase,path,folder in members:
        if not path.exists():continue
        old,new=read(folder/'old/REPORT.json'),read(folder/'new/REPORT.json')
        saved=read(path);actual=compare_reports(old,new,parent,child)
        matched=digest(saved)==digest(actual)
        if not matched:errors.append('Paired calculation differs: '+str(path.relative_to(out)))
        for label,report in (('old',old),('new',new)):
            receipts=[r['receipt'] for r in report['records'] if r.get('stage')=='actual_evaluation']
            losses=[goal_deficit(r) for r in receipts]
            losses=[v for v in losses if v is not None]
            if report['initial_quality']['loss'] is not None:losses.append(report['initial_quality']['loss'])
            observed_success=report['initial_quality']['success'] or any(
                not r.get('error') and r.get('outcome',{}).get('success') for r in receipts)
            if (min(losses,default=None)!=report['quality']['loss']
                    or bool(observed_success)!=report['quality']['success']):
                errors.append(phase+'/'+label+': quality not supported by actual receipts')
        rows.append({'phase':phase,'task_key':actual['task_key'],'reproduced':matched,
            'old_quality':actual['old_quality'],'new_quality':actual['new_quality'],
            'changed_executed_roles':actual['changed_executed_roles'],
            'behavior_changed':actual['behavior_changed'],'accepted':actual['accepted']})
    result={'integrity_valid':not errors,'errors':errors,'rows':rows,'new_api_requests':0,
        'conclusion':'Executed role changes and utility are distinct. No gained utility if all paired goals tie.',
        'scope':protocol['scope']}
    target=out/'POSTFREEZE_TRANSFER_AUDIT.json'
    if target.exists():raise ValueError('Do not overwrite an independent frozen audit')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
