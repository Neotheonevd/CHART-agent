"""Audit sealed native results, budget accounting and cross-task inheritance."""
import json
from collections import Counter
import run_executable_skill_trial as trial


def audit(name='executable_skills_76'):
    out=trial.study(name);trial.verify(out)
    assert trial.sha(out/'PREDICTIONS.json')==trial.read(out/'PREDICTIONS_FROZEN.json')['sha256']
    assert trial.sha(out/'SEED_LIBRARY.json')==trial.read(out/'SEED_FROZEN.json')['sha256']
    rows=trial.read(out/'PREDICTIONS.json');frozen=trial.read(out/'LIBRARIES_BEFORE_TRANSFER.json')
    updates=[]
    for row in rows:
        for arm in trial.ARMS:
            r=row[arm]
            assert r['calls']<=trial.CAP['calls'] and r['tokens']<=trial.CAP['tokens']
            assert r['queries']<=trial.CAP['queries'] and r['replays']<=trial.CAP['replays']
            if row['split']=='test':
                assert r['update'] is None and r['library_start']==frozen[arm]['hash']
            elif r.get('update'):
                updates.append({'ordinal':row['ordinal'],'arm':arm,**r['update']})
    continual=[r['continual_skills'] for r in rows if r['split']=='train']
    assert continual[1]['library_start']==continual[0]['library_next']
    assert frozen['continual_skills']['hash']==continual[-1]['library_next']
    journals=[trial.read(p) for p in out.rglob('api.json') if 'code_snapshot' not in p.parts]
    ledger=trial.read(out/'GLOBAL_LEDGER.json')
    assert sum(j['calls'] for j in journals)==ledger['physical_calls']
    assert sum(j['used_tokens'] for j in journals)==ledger['known_tokens']
    assert ledger['physical_calls']<=150 and ledger['known_tokens']+ledger['reserved_or_inflight_tokens']<=2000000
    prior_names=['executable_skills_'+str(i) for i in range(72,77)]
    ledgers={n:trial.read(trial.study(n)/'GLOBAL_LEDGER.json') for n in prior_names}
    cost={k:sum(v[k] for v in ledgers.values()) for k in ('physical_calls','known_tokens','reserved_or_inflight_tokens')}
    result=trial.read(out/'RESULTS.json')
    report={'audit_passed':True,'primary_run':name,'scores':result['scores'],
        'training_reconstruction':trial.read(out/'SEED_READY.json')['positive_reconstruction'],
        'skill_counts_before_transfer':{a:len(v['library']['skills']) for a,v in frozen.items()},
        'actual_updates':updates,'new_physical_cost_final_replication':ledger,
        'physical_cost_all_implementation_and_experiments_this_turn':cost,'batch_ledgers':ledgers,
        'verification':'Frozen inputs/code/source/predictions; original budgets; no held-out updates; actual parent inheritance; physical journals match ledger.',
        'scope':'Four historically observed development MMS tasks, two learning and two frozen transfer. Shared COMPLETE response coupling; these runs are not independent replications or official/SOTA evaluation.',
        'method_scope':'Fixed learning procedure with cross-task executable skill accumulation; no demonstrated recursive improvement of the learning procedure itself.',
        'conclusion':'No observed repair-score gain. Two continual skill deltas executed and inherited, both failed native development goal and remained provisional. Failed-to-failed validation is not evidence of utility or nonregression.',
        'bottlenecks':['All three positive sources target mobile-data recovery; current four tasks all target MMS. Compiled seed reconstructs only one of the three positive training tasks.',
            'Learned MMS skills mostly reorganize already observed prerequisite fixes; no verified successful complete MMS procedure was acquired.',
            'Structured observation feedback fixed repeated lookup behavior, but legal execution and accumulation still did not establish better repair capability.'],
        'next_gate':'First require complete historical positive reconstruction and a witnessed improvement in a reusable subprocedure; then test disjoint matched-goal transfer with equal budgets. Do not expand the current unsuccessful queue.',
        'no_active_paid_queue':True,
        'v28_sha256':trial.sha(trial.HERE/'v28_rsi/_vendor/candidate_v28.py')}
    assert report['v28_sha256']=='6cbd44d65c56c752404a33aca1a2b8472648c57cba3974aee5687a1f28d69014'
    trial.save(out/'AUDIT.json',report)
    trial.save(trial.HERE/'EXECUTABLE_REPAIR_SKILLS_2026-11-05.json',report)
    lines=['可执行修复技能：本轮结论','',
        '已实现：真实工具取证、目标实体匹配、参数绑定、条件化修复步骤、原生验证、跨任务继承、冻结迁移评估。',
        '三条成功轨迹和两条开发失败用于共同初始学习；仅复现1/3历史成功，不能当作新任务增益。','',
        '最终小规模对照（每组每题最多8调用/40万token/16查询/16重放，学习和候选验证包含在内）：']
    labels={'advice_memory':'经验文本','fixed_skills':'固定可执行技能','reset_skills':'从初始技能重新学习','continual_skills':'持续继承技能'}
    for a in trial.ARMS:
        all_score=result['scores']['all'][a];test=result['scores']['test'][a]
        lines.append(f"{labels[a]}：全量 {all_score['success']}/{all_score['n']}；冻结迁移 {test['success']}/{test['n']}；逻辑调用 {all_score['calls']}；token {all_score['tokens']}")
    lines+=['','持续组完成两次不同技能更新、执行和继承，技能库2→3→4；原有技能保留。候选均未达到原生任务目标，只能标为待验证，不能称为有效经验。',
        '这轮没有提分，也没有证据证明持续积累优于固定技能。小样本全失败无法支持一般性的RSI有效/无效结论。',
        '主要限制：成功经验集中在移动数据恢复，四道评估全为MMS；历史成功提炼也不完整。合法程序和更多技能没有转成更强修复方法。',
        '后续准入应先补齐3/3历史复现，并要求子过程有真实可验证收益，再测目标相近但不重合的新任务；本轮不再扩量。','',
        f"最终复核新增API请求 {ledger['physical_calls']} 次，已知token {ledger['known_tokens']}；复用旧COMPLETE响应按完整逻辑成本计费。",
        f"本次实施含接口调试、失败批次、对照与复核，累计新增真实请求 {cost['physical_calls']} 次，已知token {cost['known_tokens']}，UNKNOWN预留 {cost['reserved_or_inflight_tokens']}。",
        '全部失败保留在分母；测试题不更新技能；预测已冻结。未读取归因金标或按故障ID生成答案，原v28哈希保持不变。',
        '范围：历史开发任务的小规模机制实验，非官方全量成绩或SOTA；当前无运行中的付费队列。']
    (trial.HERE/'EXECUTABLE_REPAIR_SKILLS_2026-11-05.txt').write_text('\n'.join(lines),encoding='utf-8')
    session=trial.read(trial.HERE/'RESEARCH_SESSION_2026-11-05.json')
    session['completed_batches']=list(dict.fromkeys(session['completed_batches']+prior_names))
    session.update(no_active_paid_queue=True,score_gain_established=False,
        latest_repair_entrypoint='EXECUTABLE_REPAIR_SKILLS_2026-11-05.json')
    trial.save(trial.HERE/'RESEARCH_SESSION_2026-11-05.json',session)
    print(json.dumps({'audit_passed':True,'scores':result['scores']['all'],'new_cost':ledger,'all_cost':cost},ensure_ascii=False),flush=True)


if __name__=='__main__':audit()
