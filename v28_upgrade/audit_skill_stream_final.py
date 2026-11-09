"""Final frozen-budget/lineage audit and Chinese research conclusion."""
from collections import Counter
import statistics
from pathlib import Path
from run_attribution import HERE,save
from run_capability_pilot import study,read,sha
import run_skill_stream as stream


def audit():
    out=study('skill_stream_81');stream.verify(out)
    rows=read(out/'COHORT.json');pred=read(out/'PREDICTIONS.json');analysis=read(out/'STREAM_ANALYSIS.json')
    assert len(rows)==len(pred)==180 and len({r['public_signature'] for r in rows})==180
    assert sha(out/'PREDICTIONS.json')==read(out/'PREDICTIONS_FROZEN.json')['sha256']
    frozen=read(out/'FROZEN_TRANSFER_MEMORY.json')
    assert frozen['hash']==stream.digest({'books':frozen['books'],'notes':frozen['notes']})
    for row,result in zip(rows,pred):
        assert row['ordinal']==result['ordinal'] and row['stream_split']==result['split']
        for arm in stream.ARMS:
            r=result[arm]
            assert 'initial_satisfied' in r and r['calls']<=4 and r['tokens']<=400000 and r['queries']<=16 and r['replays']<=16
            if row['stream_split']=='test':
                assert r['library_hash']==stream.digest(frozen['books'][arm])
                assert r['notes_hash']==stream.digest(frozen['notes'][arm])
                assert not any(e.get('stage') in ('stream_skill_learning','stream_note_learning') for e in r['records'])
    journals=[read(p) for p in out.rglob('api.json') if 'code_snapshot' not in p.parts]
    ledger=read(out/'GLOBAL_LEDGER.json')
    assert sum(j['calls'] for j in journals)==ledger['physical_calls']
    assert sum(j['used_tokens'] for j in journals)==ledger['known_tokens']
    receipts=[r for j in journals for r in j['receipts']]
    assert all(r['status']=='COMPLETE' and r.get('automatic_retry') is False for r in receipts)
    assert ledger['physical_calls']<=2400 and ledger['known_tokens']+ledger['reserved_or_inflight_tokens']<=12000000
    assert sha(HERE/'v28_rsi/_vendor/candidate_v28.py')=='6cbd44d65c56c752404a33aca1a2b8472648c57cba3974aee5687a1f28d69014'
    probe=study('skill_retrieval_82')
    assert sha(probe/'PREDICTIONS.json')==read(probe/'PREDICTIONS_FROZEN.json')['sha256']
    q=read(probe/'RESULTS.json');assert q['model_calls']==0
    for row in read(probe/'PREDICTIONS.json'):
        for a in ('fixed_only','latest_two','latest_with_anchor'):
            assert row[a]['model_calls']==0 and row[a]['queries']<=16 and row[a]['replays']<=16
    source_costs={str(i):read(study('skill_stream_'+str(i))/'GLOBAL_LEDGER.json') for i in range(77,82)}
    total={key:sum(v[key] for v in source_costs.values()) for key in ('physical_calls','known_tokens','reserved_or_inflight_tokens')}
    admissions=analysis['verified_skill_admissions']
    first_replay={};no_replay={};initial_probes={}
    for family in ('mms','data','service'):
        before=[];missing=0;probes=[]
        for r in pred:
            if r['family']!=family:continue
            records=r['fixed_skills']['records'];cut=next((i for i,e in enumerate(records) if e.get('stage')=='actual_evaluation'),None)
            if cut is None and not r['fixed_skills']['initial_satisfied']:missing+=1
            if cut is not None:before.append(sum(e.get('stage')=='stream_task_planner' for e in records[:cut]))
            lm=next((i for i,e in enumerate(records) if e.get('stage')=='stream_task_planner'),len(records))
            probes.append(sum(e.get('stage')=='read_only_tool_observation' for e in records[:lm]))
        first_replay[family]=statistics.mean(before) if before else None
        no_replay[family]=missing;initial_probes[family]=statistics.mean(probes)
    failures=[]
    for p in out.glob('learning/*/evolving_skills/RAW_*.json'):
        for s in read(p).get('skills',[]):
            if isinstance(s.get('rules'),list) and len(s['rules'])>10:failures.append({'path':str(p.relative_to(out)),'guarded_options':len(s['rules'])})
    report={'audit_passed':True,'primary':analysis['scores'],'paired_test':analysis['test_pair_vs_fixed'],
        'paired_vs_experience':analysis['test_pair_vs_experience'],'zero_model_transfer_probe':q,
        'successful_skill_admissions':len(admissions),'admitted_development_new_recoveries':sum(a['repair_gains'] for a in admissions),
        'fixed_planner_calls_before_first_replay_mean':first_replay,'fixed_cases_without_any_repair_replay':no_replay,
        'fixed_readonly_queries_before_first_planner_mean':initial_probes,'overrestricted_guarded_options':failures,
        'cost_total_this_turn_including_bootstrap':total,'batch_costs':source_costs,
        'scope':read(out/'PROTOCOL.json')['scope'],
        'findings':['Larger stream did not produce a functional skill-evolution advantage: frozen90scores38/41/37for fixed/experience/evolving.',
            'Seven promoted updates all successful_compilation, with zero native development new-recovery gains. Zero-model learned/fixed/anchor retrieval all36/90; current learned procedures had identical native transfer success sets.',
            'Initial closed seed had2/3historical reconstruction, including an unresolved wrong condition linking different entities/settings. Valid source facts and conditional-rule growth did not guarantee correcting that defect.',
            'The simplified action-rule compiler freezes information acquisition; required evidence outside identity/usage cannot be learned as a new probe. Guarded-template count10was also confused with maximum executed plan10.',
            'An isolated Windows ledger-replacement collision consumed an original learning slot; recorded and counted. No network retry or UNKNOWN. A later monitor reads immutable completed blocks only.'],
        'next_code_ready_not_live_evaluated':{'module':'v28_rsi/skill_delta.py','features':[
            'Optional learned readonly probes with protected grounding and budgets',
            'Hash-bound minimal predicate edits preserving old methods/actions/arguments',
            'Up to24guarded alternatives subject to total28graphsteps; actual executed plan still10',
            'Successful compilation remains archive-only until at least one old failure is genuinely repaired, at least2native successes, and no lost parent successes'],
            'limitation':'Offline compiler/runtime tests only; NOT used in reported180task paid experiment. No new paid queue started.'},
        'interpretation':'Experience notes show a small+3frozen-task signal, not statistically established general improvement. Executable evolution failed this test; does not prove all RSI ineffective.',
        'no_active_paid_queue':True}
    save(out/'FINAL_AUDIT.json',report);save(HERE/'SKILL_STREAM_FINAL_2026-11-05.json',report)
    labels={'fixed_skills':'固定可执行技能','experience_memory':'经验积累','evolving_skills':'可执行技能持续进化'}
    lines=['CoREx长任务流：最终结论','',
        '180条公开输入去重后的任务：96MMS、72移动数据、12无服务；前90学习，后90冻结迁移。',
        '三组起点/模型/工具/原生评估器相同；每题最多4次模型调用，学习与候选验证计入同一额度。','']
    for a in stream.ARMS:
        s=analysis['scores']['all'][a];t=analysis['scores']['test'][a]
        lines.append(f"{labels[a]}：全180成功{s['success']}；冻结90成功{t['success']}；其中全量初始失败修复{s['recovered_initial_failures']}/172。")
    lines+=['','三组均含相同8条初始已满足任务（冻结部分6条）；它们不是新修复。',
        '持续组1→8个技能，7次通过成功复现准入，但所有更新的新增开发修复收益均为0。',
        '零模型90条迁移对照：固定、最新两个、保留原始锚点兜底，均36/90，成功集合完全相同；因此这次没有观察到检索遮蔽收益。',
        '结论：本轮经验文本有+3题的正向信号；持续技能进化没有提分，冻结段比固定少1题，不能据此认定一般性的RSI有效或无效。','',
        '问题定位：',
        '1. 更新目标偏向重述/编译已经能成功的方法，准入允许零新增修复；技能数量增长没有成为能力增长。',
        '2. 初始技能仍存在错误条件，将不同对象的同类状态混用；更新没有稳定纠正这个反例。',
        '3. 简化后的技能只能更新动作规则，取证前缀固定；MMS需要的额外取证无法随经验演化。',
        '4. 守卫规则的可选数量被不必要地限制为10，混淆了规则库容量与原生每次实际执行最多10个动作的边界。','',
        '已实现但尚未真实评估的下一版底层接口：学习只读取证查询、按父版本哈希最小修正条件、严格要求新增修复再激活、保留原始技能，并继续执行原生预算。',
        '这不改变已经冻结的本轮预测；没有为下一版启动新的付费队列。','',
        f"本轮合计（含启动前技能教学失败）：{total['physical_calls']}次新增真实请求，{total['known_tokens']}token，未决预留{total['reserved_or_inflight_tokens']}。",
        '原v28哈希未变；全部失败保留分母；冻结迁移阶段没有更新方法。',
        '受控τ2状态修复实验，非官方完整对话成绩、非全2285条官方评分、非SOTA。队列已结束。']
    (HERE/'SKILL_STREAM_FINAL_2026-11-05.txt').write_text('\n'.join(lines),encoding='utf-8')
    session=read(HERE/'RESEARCH_SESSION_2026-11-05.json')
    session.update(no_active_paid_queue=True,active_paid_run=None,active_zero_model_run=None,
        latest_repair_entrypoint='SKILL_STREAM_FINAL_2026-11-05.json',score_gain_established=False,
        small_experience_signal='3/90more frozen successes; not statistical confirmation')
    session['completed_batches']=list(dict.fromkeys(session['completed_batches']+['skill_stream_'+str(i) for i in range(77,82)]+['skill_retrieval_82']))
    save(HERE/'RESEARCH_SESSION_2026-11-05.json',session)
    print({'audit_passed':True,'frozen_scores':{a:analysis['scores']['test'][a]['success'] for a in stream.ARMS},'admissions':len(admissions),'new_recoveries':0,'cost':total},flush=True)


if __name__=='__main__':audit()
