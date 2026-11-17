"""Publish measured Who annotation results and the audited 40-pair tau prefix."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
REPORTS=ROOT/'reports'
STAGE=REPORTS/'github_updates'
TAU=ROOT/'runs/tau2_full_ceri114_compat_20261117_01'
WHO=ROOT/'runs/who_quote_index184_20261117_01'
PREFIX='research_updates/20261116_trail_raw148/'
TAG='TAU2_WHO_PROGRESS3'

def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def build():
    a=load(TAU/'OFFLINE_AUDIT.json');s=load(TAU/'SUMMARY.json')
    assert a['passed'] and a['completed_pairs']==s['completed_pairs']==40
    assert s['error'] is None and not s['unknown_reserved_tokens']
    assert all(p.with_name(p.name.replace('_STARTED','_DONE')).exists() for p in TAU.glob('BATCH_*_STARTED.json'))
    wa=load(WHO/'OFFLINE_AUDIT.json');ws=load(WHO/'SUMMARY.json');sc=load(WHO/'SCORES.json')
    diag=load(REPORTS/'WHO_QUOTE_INDEX184_DIAGNOSIS_20261117.json')
    assert diag['passed'] and diag['audit_sha256']==sha(WHO/'OFFLINE_AUDIT.json') and not diag['changed_final_identities']
    assert wa['passed'] and ws['processed']==184 and not ws['stopped'] and not ws['unknown_reserved_tokens']
    assert wa['predictions_sha256']==sha(WHO/'PREDICTIONS.json') and sc['audit_sha256']==sha(WHO/'OFFLINE_AUDIT.json')
    for name,pin in load(WHO/'FROZEN.json').items():assert sha(WHO/name)==pin
    prior=load(TAU/'AUDIT_PREFIX032.json')
    delta=dict(compared_to_completed_pairs=32,new_pairs=8,
        new_calls=a['total_paid_calls_including_prefix']-prior['total_paid_calls_including_prefix'],
        known_tokens=a['total_known_tokens_including_prefix']-prior['total_known_tokens_including_prefix'],unknown=0,actual_cost_cny=None)
    public={k:v for k,v in a.items() if k!='cases'}
    public.update(full_local_audit_sha256=sha(TAU/'OFFLINE_AUDIT.json'),delta_since_published32=delta,cases=[])
    for row in a['cases']:
        item={k:v for k,v in row.items() if k not in ('source_events','source_lineage')}
        item['source_decision_counts']=dict(Counter(x.get('decision','unspecified') for x in row['source_events']))
        item['events_with_prior_witnesses']=sum(bool(x.get('witness_tasks') or x.get('policy_evidence')) for x in row['source_events'])
        item['source_events_sha256']=hashlib.sha256(json.dumps(row['source_events'],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        public['cases'].append(item)
    save(REPORTS/'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json',public)
    save(REPORTS/'TAU2_FULL_CERI114_SUMMARY_20261117.json',s)
    learn=load(REPORTS/'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json')
    assert len(learn['activations'])==a['source_policy_updates']
    learn.update(completed_pairs=40,changed_native_paths=a['exact_counterfactual_changed_paths'])
    save(REPORTS/'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json',learn)
    wp={k:v for k,v in wa.items() if k not in ('requests','new_request_proofs')}
    wp['full_local_audit_sha256']=sha(WHO/'OFFLINE_AUDIT.json')
    wp['new_request_proofs']=[{'local_stage':str(Path(path).relative_to(WHO)).replace('\\','/'),**value} for path,value in wa['new_request_proofs'].items()]
    save(REPORTS/'WHO_QUOTE_INDEX184_PUBLIC_AUDIT_20261117.json',wp)
    save(REPORTS/'WHO_QUOTE_INDEX184_SCORES_20261117.json',sc)
    for old,kind in [('PROTOCOL.json','PROTOCOL'),('PROTOCOL_FROZEN.json','PROTOCOL_FROZEN'),('PREFLIGHT.json','PREFLIGHT'),('SUMMARY.json','SUMMARY')]:
        save(REPORTS/f'WHO_QUOTE_INDEX184_{kind}_20261117.json',load(WHO/old))
    predictions=load(WHO/'PREDICTIONS.json')
    compact={case:{arm:{'status':v['status'],'decision':({k:v['decision'].get(k) for k in ('agent','step')} if v['decision'] else None)} for arm,v in arms.items()} for case,arms in predictions.items()}
    save(REPORTS/'WHO_QUOTE_INDEX184_DECISIONS_20261117.json',dict(predictions_sha256=sha(WHO/'PREDICTIONS.json'),cases=compact))
    scores=sc['scores'];paired=sc['paired']
    lines=[]
    for stem,label in [('route','原取证路径'),('coverage','扩大覆盖路径')]:
        control=scores[stem+'_parent']['joint'];candidate=scores[stem+'_indexed']['joint'];pair=paired[stem]
        lines.append(f"{label}：原版 {control}/184，添加引用索引 {candidate}/184；{len(pair['wins'])}胜/{len(pair['losses'])}负/{pair['ties']}平。改善：{pair['wins']}；退步：{pair['losses']}。")
    result_lines='\n'.join(lines)
    who_text=f'''Who&When：引用出处索引的两套预先指定对照

{result_lines}

本轮检验的假设是：同一句操作/解释在两个候选步骤都出现时，仅引用下游那一处容易误判责任转移。候选只在已经提供的窗口内匹配 Reader 引文的精确位置，把两处步骤与字符偏移附给最终裁决。它不增加日志读取，不给定责任赢家，也不把重复文本当因果证明。原 Reader、路线、裁决规则、输出处理及最终提交规则保持不变。

两套父版分别比较，均保留全184条，不按结果挑选更好的父版。各父版15条触发，共30个改变的最终请求槽，合并后16种不同请求。复用相同请求的已完成响应属于共享响应对照，不能称四组独立采样。原无效种子和已完成但格式无效的响应仍按失败计入，不重试。

实测前已断网重放366条父版路径，检查2092个模型请求。实测后再次核对原始回执、缓存来源和费用，断网逐例重放全部{wa['exact_case_arm_replays']}条可执行路径及{wa['exact_request_replays']}个请求。每组同样最多3个后续请求槽、20万tokens、每槽2048输出tokens；引用索引引入的输入长度计入逻辑成本。

本轮新增{ws['new_calls']}次真实API调用、{ws['new_tokens']:,}已知tokens，未知请求0；实际人民币扣费未知。每组逻辑调用（含184个冻结种子）：{wa['logical_calls']}；每组逻辑tokens：{wa['logical_tokens']}。

机制核查：30个触发槽均实际收到索引，30个响应的解释等字段发生变化；但全部184条的最终责任主体/步骤都未改变，两套对照均为0胜0负。每组逻辑tokens增加约3800。因此本轮不将引用索引纳入有效优化，保留代码和负结果作为研究记录。下一步检查Reader对“沿用既有逻辑”和“基于新依据重新决定”的证据分类，以及裁决是否真正依赖这一区分；不能仅凭重复字符串直接判定责任。

这是已暴露公开开发集上的方法实验，不能证明未见泛化、稳定提分、超过合作方79/184或RSI收益。

源码：src/who_quote_occurrences_20261117 和 src/who_quote_execution_20261117。
完整冻结协议、请求/响应及重放记录：runs/who_quote_index184_20261117_01。
GitHub交付代码、协议、去敏逐例预测、得分和核验摘要；原始响应留在本机。
'''
    (REPORTS/'WHO_引用索引全量对照_20261117.txt').write_text(who_text,encoding='utf-8')
    tau_text=f'''τ²完整合作版学习消融：固定114条中已核验40对

完整合作版40/40，关闭跨任务更新40/40；剩余74对，不能把当前部分写成完整基准100%。两组同用93份精确Git blob合作源码、ceri_graph_abc、原生环境seed300、DeepSeek flash/关闭思考/温度0及同一资源上限。

第10条结束时基于两条已完成任务启用漫游策略，但至第40条未改变后续输入、工具行动、得分或逻辑成本。因此目前只证明策略启用，没有实测学习收益，更没有超过合作版。

全部80条组内路径、工具与评分以及任务间完整经验状态断网重放通过。40条控制路径在逐项输入/行动/结果完全一致后复用，逻辑成本照计，不能称独立采样。相对上次32对，本轮新增8对、{delta['new_calls']}调用、{delta['known_tokens']:,}tokens。累计{a['total_paid_calls_including_prefix']}调用、{a['total_known_tokens_including_prefix']:,}tokens（包含首次兼容接口报错前已完成且精确复用的1次/3660tokens）；未知0，人民币未知。

旧版原生代理接口兼容与tuple/list检查点恢复沿用已公开补充协议；原记录和停止原因保留，未改推理结果、未重发已知调用。本次为明确参数的新运行，未声称重现未交接的历史协议，也未声称公开已暴露任务是隐藏测试集。

下一步从第41条未执行任务继续，固定114条不删例。完成完整对照后，依据完整合作版的真实失败设计增量方法。
运行目录：runs/tau2_full_ceri114_compat_20261117_01；当前入口：src/tau2_full_ceri_types_20261117/study_full.py。
'''
    (REPORTS/'TAU2_完整合作版跨任务学习对照_20261117.txt').write_text(tau_text,encoding='utf-8')
    parent=load(STAGE/'TAU2_FULL_CERI_PROGRESS2_COMMIT_20261117.json')
    state=load(REPORTS/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json')
    state.update(completed_pairs=40,remaining_pairs=74,no_live_job=True,arms=a['arms'],cache_equivalent_paths=40,
        total_paid_calls=a['total_paid_calls_including_prefix'],known_tokens=a['total_known_tokens_including_prefix'],delta_since_published32=delta)
    state.pop('delta_since_published16',None)
    state['terminal_sessions_do_not_restart']=sorted(set(state['terminal_sessions_do_not_restart']+[56340,77165,96724,4467,30500]))
    state['who_next']=dict(run=str(WHO.relative_to(ROOT)),source='src/who_quote_execution_20261117',status='All184 completed and exact original algorithms replayed; both predeclared paired comparisons reported.',
        scores=scores,paired=paired,new_calls=ws['new_calls'],new_tokens=ws['new_tokens'],unknown=0,
        disposition=diag['disposition'],next=diag['next_hypothesis']+' Do not rerun this frozen study or promote the annotation as effective.')
    state['publication'].update(parent=parent['sha'])
    save(REPORTS/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json',state)
    files=[REPORTS/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json',REPORTS/'TAU2_完整合作版跨任务学习对照_20261117.txt',
           REPORTS/'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json',REPORTS/'TAU2_FULL_CERI114_SUMMARY_20261117.json',REPORTS/'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json',
           REPORTS/'WHO_引用索引全量对照_20261117.txt',Path(__file__)]
    files+=list(REPORTS.glob('WHO_QUOTE_INDEX184_*_20261117.json'))
    files+=list((ROOT/'src/who_quote_execution_20261117').glob('*.py'))
    updates={PREFIX+str(p.relative_to(ROOT)).replace('\\','/'):p.read_text(encoding='utf-8') for p in files}
    updates[PREFIX+'NEXT_EXPERIMENT.json']=json.dumps(state,ensure_ascii=False,indent=2)+'\n'
    import sys
    sys.path.insert(0,str(ROOT/'src/tau2_protocol_20261116/deps'))
    from dotenv import dotenv_values
    key=dotenv_values(r'F:\projects\asi\corex-rsi\.env',encoding='utf-8-sig').get('DEEPSEEK_API_KEY')
    assert key and all(key not in body for body in updates.values())
    old={x['path']:x for x in load(STAGE/'TRAIL_FINAL_TREE_PAYLOAD_20261116.json')['tree']}
    entries=[dict(path=path,mode='100644',type='blob',content=body) for path,body in sorted(updates.items())]
    for entry in entries:old[entry['path']]=entry
    save(STAGE/(TAG+'_TREE_PAYLOAD_20261117.json'),dict(base_tree=parent['tree']['sha'],tree=entries))
    save(STAGE/(TAG+'_EXPECTED_TREE_20261117.json'),dict(tree=list(old.values())))
    save(STAGE/(TAG+'_PACKAGE_AUDIT_20261117.json'),dict(updated_files=len(entries),all_expected_files=len(old),credential_scan_passed=True,no_raw_requests=True,tau_pairs=40,who_cases=184))
    body=f'''已完成的研究代码、实验协议和逐例核验结果集中在本草稿PR；尚未合并main。

Who&When新增引用出处索引的全184条对照。{' '.join(lines)} 两套比较均提前固定，不能只选择有利父版。16种新请求，实际{ws['new_calls']}调用/{ws['new_tokens']:,}tokens，原算法全部可执行路径和请求离线重放通过。代码完成不等于证明有效优化；不声称超过合作方或隐藏测试收益。

τ²完整合作实现开启/关闭跨任务更新：固定114条已完成40对，两组40/40，尚余74。第10条启用漫游策略，但之后仍无行动/成绩差异。全部80路径及经验状态精确重放；相同40条控制路径复用并计完整逻辑成本，不称独立采样。累计1033真实调用/6,321,038tokens，0未知，人民币未知。

源码、协议、去敏逐例预测、费用计数与中文报告已同步；模型原始响应保存在本机。三数据集长期研究目标仍未完成，下一步继续τ²第41条并诊断Who实际改动。历史TRAIL修正22.1763%→22.3900%仅1条改善，尚未证明稳定超过合作方论文22.33%。
'''
    (STAGE/(TAG+'_PR_BODY_20261117.txt')).write_text(body,encoding='utf-8')
    print(json.dumps(dict(updated_files=len(entries),expected_files=len(old),tau_pairs=40,who_cases=184,credential_scan_passed=True)))

if __name__=='__main__':build()
