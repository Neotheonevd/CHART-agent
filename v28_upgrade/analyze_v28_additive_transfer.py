"""Read-only frozen-transfer analysis; never runs models or changes policies."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import time

from v28_rsi.core import digest


def analyze(name,wait=False):
    root=Path(__file__).resolve().parent/'studies';out=(root/name).resolve()
    if out.parent!=root:raise ValueError('Study must remain inside project')
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    if wait:
        with (out/'TRANSFER_ANALYZER_STARTED.json').open('x',encoding='utf-8') as f:
            json.dump({'pid':os.getpid(),'no_models':True,'no_restart':True},f)
        deadline=time.monotonic()+8*3600
        while not (out/'FINAL_READOUT.json').exists() and time.monotonic()<deadline:
            time.sleep(20)
    if not (out/'FINAL_READOUT.json').exists():raise RuntimeError('Final collection not available; no score claim')
    prediction_file='COMPLETE_180_PREDICTIONS.json' if (out/'COMPLETE_180_PREDICTIONS.json').exists() else 'PREDICTIONS.json'
    required=[prediction_file,'FROZEN_MEMORY.json']
    missing=[n for n in required if not (out/n).exists()]
    if missing:
        summary={'run':name,'status':'incomplete','missing_artifacts':missing,
                 'verdict':'执行未完成；不计算或宣称完整冻结验证收益。'}
        (out/'TRANSFER_ANALYSIS.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        print(summary);return
    final=read(out/'FINAL_READOUT.json');rows=read(out/prediction_file)
    held=[r for r in rows if r['split']=='test']
    state=read(out/'FROZEN_MEMORY.json')['skills']
    successors={digest(r['skill']) for r in state['active']}
    executed=[];solved=[];unique_base=[];unique_experience=[]
    for row in held:
        evidence=[f for f in row['v28_rsi'].get('actual_skill_feedback',[])
                  if f['skill_hash'] in successors and f.get('actual_evaluations')]
        if evidence:executed.append({'ordinal':row['ordinal'],'feedback':evidence})
        if any(e.get('success') is True for f in evidence for e in f['actual_evaluations']):
            solved.append(row['ordinal'])
            if not row['v28_base'].get('success'):unique_base.append(row['ordinal'])
            if not row['v28_experience'].get('success'):unique_experience.append(row['ordinal'])
    cp=sorted((out/'CHECKPOINTS').glob('*/STATE.json'),key=lambda p:int(p.parent.name))
    updates=read(cp[-1]).get('updates',[]) if cp else []
    coverage=final.get('coverage',{})
    full_coverage=all(coverage.get(a,{}).get('processed')==len(rows)
                      for a in ('v28_base','v28_experience','v28_rsi'))
    scores=final['scores']['test'];base=scores['v28_base']['success']
    deltas={a:scores[a]['success']-base for a in ('v28_experience','v28_rsi')}
    summary={'run':name,'frozen_n':len(held),'full_native_coverage':full_coverage,
        'frozen_scores':scores,'paired_frozen':final['paired_frozen'],'delta_over_base':deltas,
        'active_new_skills':len(successors),'main_flow_new_skill_execution_tasks':len(executed),
        'main_flow_new_skill_native_success_tasks':solved,
        'new_skill_native_success_unique_over_base':unique_base,
        'new_skill_native_success_unique_over_experience':unique_experience,
        'actual_inheritance_evidence':executed,
        'update_errors':dict(Counter(u.get('stage','')+': '+str(u['error']) for u in updates if u.get('error'))),
        'rejected_candidate_decisions':[r['decision'] for r in state.get('archive',[]) if not r['decision']['active']],
        'scope':'Controlled repeated development recovery; no Who&When claim or SOTA. Shadow probes excluded.',
        'causal_limit':'A native-success receipt directly supports skill execution, not causal identification of the whole score difference. Inspect paired frozen outcomes and cost.'}
    if not full_coverage:verdict='预算或执行边界造成覆盖不完整，不能把未完成任务当作完整90条效果结论。'
    elif deltas['v28_rsi']<=0:verdict='技能进化版在冻结验证上没有超过底座；应分析配对退化与实际技能使用，不能以训练分数或更新次数替代收益。'
    elif not unique_base:verdict='技能分支冻结分数高于底座，但没有新技能直接修好底座失败任务的原生记录，尚不能归因于技能进化。'
    else:verdict='观察到冻结分数净增及新技能原生修复底座失败任务；仍需核对经验版差异、预算与复现实验。'
    summary['verdict']=verdict
    (out/'TRANSFER_ANALYSIS.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    text='\n'.join([name,verdict,'冻结成功数：'+str(scores),'相对底座净增：'+str(deltas),
        '新技能主流程执行任务数：'+str(len(executed)),'新技能修好且底座失败的任务：'+str(unique_base),
        '新技能修好且经验版失败的任务：'+str(unique_experience),'更新错误：'+str(summary['update_errors']),summary['scope']])
    (out/'TRANSFER_ANALYSIS.txt').write_text(text+'\n',encoding='utf-8');print(text)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--wait',action='store_true')
    args=parser.parse_args();analyze(args.run,args.wait)
