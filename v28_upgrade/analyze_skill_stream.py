"""Read only immutable completed-block snapshots of a live Windows queue.

All interim comparisons are descriptive; paired inference is enabled only after
all180 predictions are sealed and every arm actually processed every task.
"""
import argparse
import ctypes
from ctypes import wintypes
import json
import math
from pathlib import Path
import os
import copy

from run_capability_pilot import study,sha
from run_attribution import HERE,save
from run_skill_stream import ARMS,aggregate


def shared_read(path):
    if os.name!='nt':return json.loads(Path(path).read_text(encoding='utf-8'))
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    kernel.CreateFileW.restype=wintypes.HANDLE
    kernel.GetFileSizeEx.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_longlong)]
    kernel.ReadFile.argtypes=[wintypes.HANDLE,wintypes.LPVOID,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD),wintypes.LPVOID]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    # FILE_SHARE_DELETE keeps os.replace valid while this snapshot is read.
    handle=kernel.CreateFileW(str(Path(path).resolve()),0x80000000,7,None,3,128,None)
    if handle==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
    try:
        size=ctypes.c_longlong()
        if not kernel.GetFileSizeEx(handle,ctypes.byref(size)):raise ctypes.WinError(ctypes.get_last_error())
        if size.value>256000000:raise ValueError('Analysis snapshot exceeds256MB')
        buf=ctypes.create_string_buffer(size.value);read_count=wintypes.DWORD()
        if not kernel.ReadFile(handle,buf,size.value,ctypes.byref(read_count),None):raise ctypes.WinError(ctypes.get_last_error())
        return json.loads(buf.raw[:read_count.value].decode('utf-8'))
    finally:kernel.CloseHandle(handle)


def discordances(rows,left,right,inference=False):
    wins=sum(bool(r[right].get('success')) and not bool(r[left].get('success')) for r in rows)
    losses=sum(bool(r[left].get('success')) and not bool(r[right].get('success')) for r in rows)
    n=wins+losses
    p=min(1.0,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n) if inference and n else (1.0 if inference else None)
    return {'n':len(rows),'right_wins':wins,'right_losses':losses,'net_repairs':wins-losses,'paired_exact_p':p,
        'interpretation':'Final paired test' if inference else 'Descriptive only; not final statistical evidence'}


def before_learning_success(result):
    """Separate a later same-block candidate test from inherited task solving."""
    retrieved=set(result.get('retrieved_skill_hashes',[]));success=bool(result.get('initial_satisfied'))
    for event in result.get('records',[]):
        if event.get('stage')=='skill_execution' and event.get('skill_hash') not in retrieved:break
        if event.get('stage')=='actual_evaluation' and event.get('receipt',{}).get('outcome',{}).get('success'):success=True
    return success


def analyze(name):
    out=study(name)
    final=(out/'PREDICTIONS_FROZEN.json').exists()
    if final:
        assert sha(out/'PREDICTIONS.json')==shared_read(out/'PREDICTIONS_FROZEN.json')['sha256']
        predictions=shared_read(out/'PREDICTIONS.json')
        result=shared_read(out/'RESULTS.json')
        ledger=result['ledger'];updates=result['updates']
        status={'stage':'complete','completed_tasks':len(predictions),'n':180,'paid_queue_running':False}
    else:
        checkpoints=sorted(out.glob('BLOCKS/*/CHECKPOINT.json'),key=lambda p:int(p.parent.name))
        checkpoint=shared_read(checkpoints[-1]) if checkpoints else {'completed':0,'updates':[]}
        completed=checkpoint['completed'];updates=checkpoint['updates']
        predictions=[];journals=[]
        for row in shared_read(out/'COHORT.json')[:completed]:
            item={'ordinal':row['ordinal'],'split':row['stream_split'],'family':row['family']}
            for arm in ARMS:
                folder=out/'tasks'/str(row['ordinal'])/arm
                item[arm]=shared_read(folder/'RESULT.json') if (folder/'RESULT.json').exists() else {'success':False}
                journals.extend(shared_read(p) for p in folder.glob('model/call_*/api.json'))
            predictions.append(item)
        bootstrap=shared_read(out/'BOOTSTRAP_RESULT.json') if (out/'BOOTSTRAP_RESULT.json').exists() else {}
        prefix=bootstrap.get('ledger',{})
        ledger={'physical_calls':sum(j['calls'] for j in journals)+prefix.get('physical_calls',0),
            'known_tokens':sum(j['used_tokens'] for j in journals)+prefix.get('known_tokens',0),
            'reserved_or_inflight_tokens':sum(j.get('unknown_reserved_tokens',0) for j in journals)+prefix.get('reserved_or_inflight_tokens',0),
            'scope':'Immutable completed blocks only; active block cost is intentionally not read'}
        status={'stage':'in_progress_or_interrupted','completed_tasks':completed,'n':180,'paid_queue_running':None,
            'process_liveness_not_checked':True}
    scores=aggregate(predictions)
    primary=[]
    for row in predictions:
        item={k:row[k] for k in ('ordinal','split','family')}
        for arm in ARMS:
            item[arm]={k:v for k,v in row[arm].items() if k not in ('records','best')}
            item[arm]['success']=before_learning_success(row[arm])
        primary.append(item)
    processed={a:sum('initial_satisfied' in r[a] for r in predictions) for a in ARMS}
    complete=final and len(predictions)==180 and all(n==180 for n in processed.values())
    curves=[]
    for split in ('train','test'):
        phase=[r for r in predictions if r['split']==split]
        for start in range(0,len(phase),8):
            segment=phase[start:start+8]
            curves.append({'split':split,'phase_start':start,'n':len(segment),'scores':aggregate(segment),
                'paired_vs_fixed':discordances(segment,'fixed_skills','evolving_skills')})
    accepted=[{k:v for k,v in u.items() if k not in ('candidate','pairs')} for u in updates if u.get('accepted') and u['arm']=='evolving_skills']
    errors=[shared_read(p) for p in out.glob('learning/**/FAILED.json') if final or int(p.parent.parent.name)<len(checkpoints)]
    bootstrap=shared_read(out/'BOOTSTRAP_RESULT.json') if (out/'BOOTSTRAP_RESULT.json').exists() else None
    scope=shared_read(out/'PROTOCOL.json')['scope']
    report={'run':name,'status':status,'ledger':ledger,'scored_completed_blocks_tasks':len(predictions),
        'actually_processed_by_arm':processed,'final_complete':complete,'scores':scores,
        'scores_before_same_block_candidate_validation':aggregate(primary),'curves_8':curves,
        'test_pair_vs_fixed':discordances([r for r in predictions if r['split']=='test'],'fixed_skills','evolving_skills',complete),
        'test_pair_vs_experience':discordances([r for r in predictions if r['split']=='test'],'experience_memory','evolving_skills',complete),
        'verified_skill_admissions':accepted,'learning_errors':errors,'bootstrap':bootstrap,'scope':scope,
        'caution':'Interim success, skill count and successful compilation are not evidence of an RSI accuracy gain. All failures stay denominator; initially satisfied states are reported separately. Initial closed skill is2/3, not3/3conformant.',
        'monitor_io':'Read immutable completed-block checkpoints/results/journals only, never writer-owned STATUS, GLOBAL_LEDGER or PREDICTIONS_PARTIAL. One previously observed journal replacement collision is retained in source logs/costs, not a model error or network retry.'}
    save(out/'STREAM_ANALYSIS.json',report)
    labels={'fixed_skills':'固定技能','experience_memory':'经验积累','evolving_skills':'技能持续进化'}
    lines=[f'CoREx长任务流：{name}',f"状态：{status['stage']}；已完成任务 {status.get('completed_tasks',0)}/180；已完成批次评分 {len(predictions)}条。",
        '样本：96MMS、72移动数据、12无服务；90学习、90冻结迁移。历史开发来源的受控恢复实验，不是官方完整对话成绩。',
        '初始同一闭合技能：原生复现2/3历史成功，剩余条件错误明确保留；三组起点相同。',
        '每组每题最多4次模型调用，学习和原生候选验证计入原额度；模型/工具/评估器一致。','']
    for a in ARMS:
        s=scores['all'][a];t=scores['test'][a]
        pre=aggregate(primary)['all'][a]
        lines.append(f"{labels[a]}：{s['success']}/{s['n']}（当批候选验证前 {pre['success']}/{pre['n']}）；其中原始失败修复 {s['recovered_initial_failures']}，初始已满足 {s['initial_satisfied']}；冻结迁移 {t['success']}/{t['n']}")
    lines+=['',f'已通过原生成功验证的技能更新 {len(accepted)}次（不等于提分）；学习错误 {len(errors)}条。',
        f"已完成批次的物理请求 {ledger['physical_calls']}，已知token {ledger['known_tokens']}，未决预留 {ledger['reserved_or_inflight_tokens']}；活动批次另计。",
        '任务队列未结束前只报告描述性进度；不根据途中测试分数修改代码、样本或冻结方法。',
        '完整账本、技能继承、分段/分类曲线、最终配对比较见本目录STREAM_ANALYSIS.json。']
    (HERE/'SKILL_STREAM_81_PROGRESS.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':status,'scores':scores['all'],'admissions':accepted,'final_complete':complete},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',default='skill_stream_81');args=p.parse_args();analyze(args.run)
