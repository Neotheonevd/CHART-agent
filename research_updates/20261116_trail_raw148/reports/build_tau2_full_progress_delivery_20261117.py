"""Package an audited completed prefix, never raw model requests or credentials."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/tau2_full_ceri114_compat_20261117_01'
REPORTS=ROOT/'reports'
STAGE=REPORTS/'github_updates'
PREFIX='research_updates/20261116_trail_raw148/'

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def build():
    a=load(OUT/'OFFLINE_AUDIT.json');s=load(OUT/'SUMMARY.json')
    assert a['passed'] and a['completed_pairs']==s['completed_pairs'] and a['scheduled_pairs']==114
    assert s['error'] is None and not s['unknown_reserved_tokens']
    assert all(p.with_name(p.name.replace('_STARTED','_DONE')).exists() for p in OUT.glob('BATCH_*_STARTED.json'))
    n=a['completed_pairs'];f=a['arms']['full_learning']['solved'];b=a['arms']['frozen_learning']['solved']
    prior=load(OUT/'AUDIT_PREFIX016.json')
    delta={'compared_to_completed_pairs':16,'new_pairs':n-16,
           'new_calls':a['total_paid_calls_including_prefix']-prior['total_paid_calls_including_prefix'],
           'known_tokens':a['total_known_tokens_including_prefix']-prior['total_known_tokens_including_prefix'],
           'unknown':0,'actual_cost_cny':None}
    public={k:v for k,v in a.items() if k!='cases'}
    public['full_local_audit_sha256']=sha(OUT/'OFFLINE_AUDIT.json')
    public['delta_since_published16']=delta
    public['cases']=[]
    for row in a['cases']:
        r={k:v for k,v in row.items() if k not in ('source_events','source_lineage')}
        r['source_decision_counts']=dict(Counter(x.get('decision','unspecified') for x in row['source_events']))
        r['events_with_prior_witnesses']=sum(bool(x.get('witness_tasks') or x.get('policy_evidence')) for x in row['source_events'])
        r['source_events_sha256']=hashlib.sha256(json.dumps(row['source_events'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        public['cases'].append(r)
    save(REPORTS/'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json',public)
    cohort=load(OUT/'COHORT.json');activations=[]
    for pair in load(OUT/'PAIRS.json'):
        folder=OUT/pair['case']/'full_learning'
        cp=load(folder/('EXPERIENCE_TYPED.json' if (folder/'EXPERIENCE_TYPED.json').exists() else 'EXPERIENCE.json'))
        before=dict(cp['before']['state']['dict']);after=dict(cp['after']['state']['dict'])
        if before.get('carrier_validated') is False and after.get('carrier_validated') is True:
            witnesses=[task for task,_ in after['carrier_witnesses']['dict']]
            assert len(witnesses)>=2 and all(task<=pair['index'] for task in witnesses)
            activations.append(dict(completed_task_index=pair['index'],case=pair['case'],route='resolve_carrier_roaming_scope',
                distinct_completed_witnesses=[dict(index=t,case=cohort[t]['case']) for t in witnesses],
                eligible_only_from_next_task_index=pair['index']+1,source_checkpoint_sha256=sha(folder/'EXPERIENCE.json')))
    learning=dict(activations=activations,completed_pairs=n,changed_native_paths=a['exact_counterfactual_changed_paths'],
        meaning='Activation from distinct completed public witnesses is verified, but it alone is not a demonstrated change in later action or score.',
        matched_native_actions_and_learning_replayed=a['all_native_and_chronological_learning_replayed'])
    save(REPORTS/'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json',learning)
    copies={'PROTOCOL.json':'PROTOCOL','PROTOCOL_FROZEN.json':'PROTOCOL_FROZEN','AUDIT_AMENDMENT.json':'AUDIT_AMENDMENT',
            'CHECKPOINT_RECOVERY.json':'CHECKPOINT_RECOVERY','COHORT.json':'COHORT','SUMMARY.json':'SUMMARY',
            'TEXT_INTERFACE_COMPAT.json':'TEXT_INTERFACE_COMPAT','UPSTREAM_SOURCE_PINS.json':'UPSTREAM_SOURCE_PINS'}
    for old,name in copies.items():save(REPORTS/('TAU2_FULL_CERI114_'+name+'_20261117.json'),load(OUT/old))
    interfaces=dict(upstream_commit='3166604ac0eaee0b6456e4a378c4aa02a7987c62',source_files=93,
        source_pins_sha256=sha(OUT/'UPSTREAM_SOURCE_PINS.json'),all_source_bytes_match_pinned_git_blobs=True,
        official_current_agent_source='https://github.com/sierra-research/tau2-bench/blob/main/src/tau2/agent/llm_agent.py',
        fetched_source_git_blob='554c8e5899f4a2d043c733fbb5adfb7c009f566a',fetched_source_sha256=sha(REPORTS/'TAU2_CURRENT_AGENT_SOURCE_20261117.py'),
        interface_change=load(OUT/'PROTOCOL.json')['native_interface_adapter'],
        preflight_correction='The TRAIL file did not have a local semantic edit: its official Git blob contains a retained CRLF sequence. Blind newline normalization caused a false mismatch. All clean-source bytes are checked directly, including all seven vendored imports.',
        prior_exposure_correction='At least22 distinct prior local native tasks before this study, not26: earlier repair cases overlapped. The single initial compatibility-error task adds one recorded exposure, so the final frozen protocol lists23. No fresh/hidden-test claim.',
        initial_local_interface_failure=dict(complete_calls=1,known_tokens=3660,unknown=0,reused_as_exact_prefix=True),
        checkpoint_recovery=load(OUT/'CHECKPOINT_RECOVERY.json'),actual_cost_cny=None)
    save(REPORTS/'TAU2_FULL_CERI_SOURCE_AND_INTERFACE_20261117.json',interfaces)
    report=f'''τ² 完整合作版与移除跨任务更新：固定114条的阶段结果

目前没有证明我们的迭代优于合作版。此轮的价值是把比较对象换成合作者的完整实现，并建立实际跨任务学习的对照。首批/当前已完成 {n}/114 个任务对，完整组 {f}/{n}，关闭跨任务更新组 {b}/{n}；尚余 {114-n} 对。分母114保持不变，不能把已完成部分写成全量成功率。

两组都直接使用 main 3166604 的 CarrierExecutionAgent、原始图/裁决/执行逻辑和 PlannerExperience，profile=ceri_graph_abc。唯一方法变量是：任务结束后，完整组从代理可见轨迹接收 observe 反馈；移除组不接收。两组各自从空经验开始，按官方任务文件顺序执行，模型均为 DeepSeek flash、关闭思考、temperature=0，原生环境seed=300。每任务每角色上限60调用/120万tokens；评分额外上限2调用/10万tokens；最多200步。此为明确参数的新运行，未声称重现未交接的历史seed与账本。

已经核验的机制证据：{a['source_policy_updates']} 次任务后策略变化；{a['cache_equivalent_frozen_paths']} 条移除组路径与完整组的每个模型输入、原生动作、工具结果及评分完全相同，因而整条复用。只有输入或动作确实改变时才新跑移除组。这些复用是条件相同的共享响应对照，不能称两组各自独立采样；各组逻辑调用和tokens均完整计入。对照胜/负分别为 {len(a['paired_complete']['wins'])}/{len(a['paired_complete']['losses'])}。

已核验 {len(activations)} 次漫游策略启用，具体先前任务证据及允许生效的下一任务索引见 LEARNING_ACTIVATION 文件。启用确实来自不同已完成任务，不能把启用标志或策略哈希变化本身当作提分。若后续路径仍与移除组相同，就仍无实际行为增益证据。

全部 {2*n} 条已完成组内路径与任务间经验演进经过断网重放，并验证恢复后的完整持久状态。模型请求不含私有评分字段或task ID；反馈不使用评分，也不读取用户模拟器的私有工具回执。下一任务不能访问当前或未来任务的标签。

接入过程中修正了两个运行问题。第一，合作代码期望新版τ²的“生成候选但尚不写入最终回答”接口，而本机v0.1.2没有这个方法。两组共同使用由原v0.1.2方法直接拆出的兼容接口，提示、工具、环境和评分未改变；模型输入与消息只写一次的回归检查通过。第一次已有1次成功回复，保留并精确复用，未重发。第二，经验记录中的tuple经过普通JSON变成list，阻止严格重放；新增带类型的保存/恢复，原记录、停止原因和冻结协议保留，通过独立审计补充文件说明。第一条已完成交互零新增请求恢复，不换结果、不重跑。

Who&When的独立离线进展：已实现已有窗口内的精确引用多处出现索引。它只指出同一句被绑定到多个步骤，不推断责任。全184条两套父版各触发15条，合并16份不同新请求，触发规则和协议已冻结，尚无新API调用或提分结论；下一步需完整执行/回放适配，不能直接只改预测。

本研究累计实际付费请求 {a['total_paid_calls_including_prefix']} 次、已知tokens {a['total_known_tokens_including_prefix']:,}（含最早接口中断前1次/3,660 tokens）。本主目录新增 {a['physical_calls']} 次/{a['known_tokens']:,} tokens。未知请求0；人民币实际扣费未知，不能把token估算写成实际账单。

相对上次已发布16对，本轮新增{delta['new_pairs']}对、{delta['new_calls']}次真实调用、{delta['known_tokens']:,}已知tokens。Who引用索引仍是零新增模型调用的准备工作，不能与τ²实测混记。

所有93份合作源码按固定Git blob逐字节一致，包含7份底层依赖。早先TRAIL源码差异判断更正为原文件内保留回车字节，并非业务修改。此前本地任务暴露数量也更正：旧修复案例与原生案例重叠，唯一任务至少22个，不是简单相加的26；加入本次首次接口尝试后，冻结清单标为23。整个公开基准及任务族已有开发/合作方暴露，不宣称未见测试泛化。

比较边界：Who&When本地72/184低于合作方报告79/184，历史条件未全对齐；TRAIL同协议关系字段修正22.1763%→22.3900%，只有1条改善，不能据此声称稳定超过合作方论文22.33%；此前τ²在线只读取证8/8对基础代理6/8并非对完整合作版。本轮是合作方法的基线/学习消融，不包装成新的RSI算法或超过SOTA。

接续：从第 {n+1} 条从未执行的任务继续固定114条；每批最多8对，不重跑本批。先完成全量学习是否真正改变行为、成功率和成本的检验，再基于完整合作版的真实失败提出一个可验证的新改动。三数据集长期目标保持active，未完成。

代码与原始证据：F:/projects/asi/ceri-research。运行目录 runs/tau2_full_ceri114_compat_20261117_01；当前入口 src/tau2_full_ceri_types_20261117/study_full.py。原始模型请求/响应、任务和工具轨迹保留在本机，GitHub交付源码、协议、逐例摘要、哈希及核验结论，不包含环境密钥。要逐字复放历史API输出，仍需本机原始目录；仓库摘要不能替代原响应。
'''
    textpath=REPORTS/'TAU2_完整合作版跨任务学习对照_20261117.txt';textpath.write_text(report,encoding='utf-8')
    state=dict(status='Full collaborator-source learning removal: audited fixed-cohort prefix',goal_active=True,no_live_job=True,
        terminal_sessions_do_not_restart=[59212,22025,27483,35135,2464,86974,22840],
        current_run=str(OUT.relative_to(ROOT)),completed_pairs=n,scheduled_pairs=114,remaining_pairs=114-n,
        source='93 exact Git-blob collaborator files; explicit same-both-arm native text API compatibility',
        first_pair_offline_checkpoint_recovery=load(OUT/'CHECKPOINT_RECOVERY.json'),
        current_code='src/tau2_full_ceri_types_20261117',immutable_previous_code=['src/tau2_full_ceri_20261117','src/tau2_full_ceri_compat_20261117'],
        next_command='E:/Anaconda/envs/common_env/python.exe src/tau2_full_ceri_types_20261117/study_full.py batch --out runs/tau2_full_ceri114_compat_20261117_01 --limit 8',
        next_audit='E:/Anaconda/envs/common_env/python.exe src/tau2_full_ceri_types_20261117/audit_full.py runs/tau2_full_ceri114_compat_20261117_01',
        who_next={'prepared':'runs/who_quote_occurrence_preflight184_20261117_01','source':'src/who_quote_occurrences_20261117','unique_new_requests':16,'new_calls':0,'status':'Label-free all184 trigger frozen. Exact source execution/replay adapter required before any new paid call; no accuracy result yet.'},
        next='Continue the next never-attempted contiguous task; all114 remain fixed. Use current typed checkpoint entrypoint, not original compatibility script. Prior stopped markers are retained and resolved by pinned offline recovery. Any new STOPPED_AFTER_AMENDMENT or unfinished batch forbids new dispatch until review. Do not restart terminal sessions.',
        arms=a['arms'],source_policy_updates=a['source_policy_updates'],cache_equivalent_paths=a['cache_equivalent_frozen_paths'],
        total_paid_calls=a['total_paid_calls_including_prefix'],known_tokens=a['total_known_tokens_including_prefix'],unknown=0,actual_cost_cny=None,
        delta_since_published16=delta,
        claim='No established advantage over full collaborator baseline. This is its learning-removal study, not a new method or fresh hidden test.',
        exposure_correction=interfaces['prior_exposure_correction'],publication={'parent':'7c1abead7fe7d3ea8ebb30d52f4252e60fac5bbf','pr':'https://github.com/Neotheonevd/corex-rsi/pull/1','main_last_checked':'3166604ac0eaee0b6456e4a378c4aa02a7987c62'})
    save(REPORTS/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json',state)
    files=[textpath,REPORTS/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json',REPORTS/'TAU2_FULL_CERI_SOURCE_AND_INTERFACE_20261117.json']
    files+=list(REPORTS.glob('TAU2_FULL_CERI114_*_20261117.json'))
    # The unsanitized full audit stays local; the public copy contains only
    # per-case metrics, event counts and digests, not messages or task fields.
    files=[p for p in files if p.name!='TAU2_FULL_CERI114_LATEST_AUDIT_20261117.json']
    for dirname in ('tau2_full_ceri_20261117','tau2_full_ceri_compat_20261117','tau2_full_ceri_types_20261117'):
        files+=list((ROOT/'src'/dirname).glob('*.py'))
    files+=list((ROOT/'src/who_quote_occurrences_20261117').glob('*.py'))
    files += [REPORTS/'WHO_QUOTE_OCCURRENCES_PREVIEW_20261117.json',REPORTS/'WHO_QUOTE_OCCURRENCES_PREPARED_20261117.json',REPORTS/'WHO_多处引用与责任转移_候选说明_20261117.txt']
    files.append(Path(__file__))
    updates={PREFIX+str(p.relative_to(ROOT)).replace('\\','/'):p.read_text(encoding='utf-8') for p in files}
    updates[PREFIX+'NEXT_EXPERIMENT.json']=json.dumps(state,ensure_ascii=False,indent=2)+'\n'
    import sys
    sys.path.insert(0,str(ROOT/'src/tau2_protocol_20261116/deps'))
    from dotenv import dotenv_values
    key=dotenv_values(r'F:\projects\asi\corex-rsi\.env',encoding='utf-8-sig').get('DEEPSEEK_API_KEY')
    assert key and all(key not in body for body in updates.values())
    parent=load(STAGE/'TAU2_FULL_CERI_COMMIT_20261117.json')
    old={x['path']:x for x in load(STAGE/'TRAIL_FINAL_TREE_PAYLOAD_20261116.json')['tree']}
    entries=[dict(path=path,mode='100644',type='blob',content=body) for path,body in sorted(updates.items())]
    for entry in entries:old[entry['path']]=entry
    save(STAGE/'TAU2_FULL_CERI_PROGRESS2_TREE_PAYLOAD_20261117.json',dict(base_tree=parent['tree']['sha'],tree=entries))
    save(STAGE/'TAU2_FULL_CERI_PROGRESS2_EXPECTED_TREE_20261117.json',dict(tree=list(old.values())))
    save(STAGE/'TAU2_FULL_CERI_PROGRESS2_PACKAGE_AUDIT_20261117.json',dict(updated_files=len(entries),all_expected_files=len(old),credential_scan_passed=True,no_raw_requests=True,completed_pairs=n,full_local_audit_sha256=sha(OUT/'OFFLINE_AUDIT.json')))
    body=f'''研究目标是验证完整合作实现上的增量效果。此更新接入 main 3166604 的完整 CarrierExecutionAgent + PlannerExperience，在固定114条官方τ²任务上比较跨任务更新开启/关闭。

当前核验完成 {n}/114 对：完整组 {f}/{n}、移除组 {b}/{n}，{a['source_policy_updates']} 次策略变化。尚余 {114-n} 对；没有证明超越合作版或RSI收益。全部 {2*n} 路径及任务间状态已断网精确重放。{a['cache_equivalent_frozen_paths']} 条控制路径完全相同后整条复用，并计入逻辑成本，不称独立采样。

累计 {a['total_paid_calls_including_prefix']} 次真实调用、{a['total_known_tokens_including_prefix']:,} 已知tokens，0未知；实际人民币费用未知。包含接口中断前已完成且精确复用的1次请求。修正旧版τ²接口与经验tuple/list保存问题，保留冻结协议/原记录/停止状态，以审计补充文件说明，无结果重跑。

另交付Who&When引用多处出现候选：只分析已给窗口，不读取归因标签；全184条两套父版各触发15条，16份唯一新请求已冻结。尚未调用模型，无提分结论。

交付当前及历史适配源码、固定114条清单、协议、审计修正、逐例去敏摘要和中文报告。原始响应留在本机，哈希可核对。下一步继续固定顺序至114；三数据集目标未完成。此前弱基础代理8/8对6/8不作为超过合作版的证据。
'''
    (STAGE/'TAU2_FULL_CERI_PROGRESS2_PR_BODY_20261117.txt').write_text(body,encoding='utf-8')
    print(json.dumps({'completed_pairs':n,'updated_files':len(entries),'expected_files':len(old),'credential_scan_passed':True}))

if __name__=='__main__':build()
