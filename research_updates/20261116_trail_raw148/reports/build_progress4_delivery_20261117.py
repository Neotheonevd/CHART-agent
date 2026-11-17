"""Deliver negative graph evidence and the latest fully audited native prefix."""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1];REPORTS=ROOT/'reports';STAGE=REPORTS/'github_updates'
TAU=ROOT/'runs/tau2_full_ceri114_compat_20261117_01';WHO=ROOT/'runs/who_basis_graph184_20261117_01'
PREP=ROOT/'runs/who_basis_graph_preflight184_20261117_01';PREFIX='research_updates/20261116_trail_raw148/';TAG='TAU2_WHO_GRAPH_PROGRESS4'
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def build():
    a=load(TAU/'OFFLINE_AUDIT.json');s=load(TAU/'SUMMARY.json');w=load(WHO/'OFFLINE_AUDIT.json');ws=load(WHO/'SUMMARY.json');sc=load(WHO/'SCORES.json')
    diag=load(REPORTS/'WHO_BASIS_GRAPH184_DIAGNOSIS_20261117.json')
    assert a['passed'] and a['completed_pairs']==s['completed_pairs']==56 and not s['error'] and not s['unknown_reserved_tokens']
    assert all(p.with_name(p.name.replace('_STARTED','_DONE')).exists() for p in TAU.glob('BATCH_*_STARTED.json'))
    assert w['passed'] and ws['processed']==184 and not ws['stopped'] and not ws['unknown_reserved_tokens']
    assert w['predictions_sha256']==sha(WHO/'PREDICTIONS.json') and sc['audit_sha256']==diag['audit_sha256']==sha(WHO/'OFFLINE_AUDIT.json')
    for name,pin in load(WHO/'FROZEN.json').items():assert sha(WHO/name)==pin
    assert sc['scores']['route_graph']['joint']==68 and sc['scores']['coverage_graph']['joint']==69
    prior=load(TAU/'AUDIT_PREFIX040.json');delta=dict(compared_to_completed_pairs=40,new_pairs=16,
        new_calls=a['total_paid_calls_including_prefix']-prior['total_paid_calls_including_prefix'],known_tokens=a['total_known_tokens_including_prefix']-prior['total_known_tokens_including_prefix'],unknown=0,actual_cost_cny=None)
    public={k:v for k,v in a.items() if k!='cases'};public.update(full_local_audit_sha256=sha(TAU/'OFFLINE_AUDIT.json'),delta_since_published40=delta,cases=[])
    for row in a['cases']:
        item={k:v for k,v in row.items() if k not in ('source_events','source_lineage')}
        item['source_decision_counts']=dict(Counter(x.get('decision','unspecified') for x in row['source_events']))
        item['events_with_prior_witnesses']=sum(bool(x.get('witness_tasks') or x.get('policy_evidence')) for x in row['source_events'])
        item['source_events_sha256']=hashlib.sha256(json.dumps(row['source_events'],sort_keys=True,ensure_ascii=False).encode()).hexdigest();public['cases'].append(item)
    save(REPORTS/'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json',public);save(REPORTS/'TAU2_FULL_CERI114_SUMMARY_20261117.json',s)
    learning=load(REPORTS/'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json');assert len(learning['activations'])==a['source_policy_updates']
    learning.update(completed_pairs=56,changed_native_paths=a['exact_counterfactual_changed_paths']);save(REPORTS/'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json',learning)
    wp={k:v for k,v in w.items() if k not in ('requests','new_request_proofs')};wp['full_local_audit_sha256']=sha(WHO/'OFFLINE_AUDIT.json')
    wp['new_request_proofs']=[{'local_stage':str(Path(path).relative_to(WHO)).replace('\\','/'),**value} for path,value in w['new_request_proofs'].items()]
    save(REPORTS/'WHO_BASIS_GRAPH184_PUBLIC_AUDIT_20261117.json',wp)
    for old,kind in [('PROTOCOL.json','PROTOCOL'),('PROTOCOL_FROZEN.json','PROTOCOL_FROZEN'),('PREFLIGHT.json','PREFLIGHT'),('SUMMARY.json','SUMMARY')]:save(REPORTS/f'WHO_BASIS_GRAPH184_{kind}_20261117.json',load(WHO/old))
    save(REPORTS/'WHO_BASIS_GRAPH184_SOURCE_PROTOCOL_20261117.json',load(PREP/'PROTOCOL.json'))
    pred=load(WHO/'PREDICTIONS.json')
    compact={case:{arm:{'status':v['status'],'decision':({k:v['decision'].get(k) for k in ('agent','step')} if v['decision'] else None)} for arm,v in arms.items()} for case,arms in pred.items()}
    save(REPORTS/'WHO_BASIS_GRAPH184_DECISIONS_20261117.json',dict(predictions_sha256=sha(WHO/'PREDICTIONS.json'),cases=compact))
    report=f'''Who&When 决策依据图：全184条负结果及失败定位

结果：原取证路径72/184→68/184，1胜5负；扩大覆盖路径72/184→69/184，2胜5负。两套对照都未达到原版，本轮候选不晋级，继续保留原72/184方案。不能只挑修好的第103例宣称有效。

候选将上游约束、下游选择、实际使用和改变依据分别绑定到原始出处，由相容的图节点/边推导责任交接状态，并将图交给原最终裁决。只处理原提案中备选步骤晚于原判定步骤的情形；208个组内路径触发、109种不同Reader请求，其余每组80条完全保持原行为。原种子、提案、两个读取窗口、模型及3槽/20万tokens/2048输出限制保持相同。11项检查验证来源/顺序/类型、图实际接入提交规则和调用边界；它们不证明图的语义结论正确。

实测新增209调用、841,847已知tokens，0未知；全部732条可执行组内路径、2078个逻辑请求、原始响应与缓存出处重放通过。每组逻辑调用（含184种子）：{w['logical_calls']}；逻辑tokens：{w['logical_tokens']}。候选逻辑调用较少来自格式失败后少走了最终阶段，不能算效率提升。人民币实际扣费未知。

具体变化：两组共同改善Hand-Crafted-12，覆盖组还恢复Algorithm-Generated-103。两组共同损失Algorithm-Generated-10、87、98、117和Hand-Crafted-43。第98例受新增Reader格式失败影响；其余损失需要继续检查实际语义判断和来源绑定。完整逐例变化见DIAGNOSIS，不能省略退步。

9个新Reader响应均正常finish=stop且输出只有336—482tokens，不是输出上限截断；它们包含完整JSON对象后又多出结尾右花括号。原严格解码将其计为失败，本轮未静默修补、未重发。双方并集排除格式失败后仅作敏感性核对：同173条，原版71，候选68/69；主结果仍用184分母。这说明退步不只来自格式。

图来源失败的具体线索：57个组内图被标为invalid，均包含至少一处节点引文不能在指定步骤的允许窗口内找到。按失败节点计，prior43、choice37、use4（单图可有多个，不能相加当案例数）。仅有精确引文声明/更多图字段不保证真实定位，不能通过放宽到其它步骤来掩盖失败。候选亦有56个preserved、10个reselected、14个neutral_proposal和4个unresolved组内图，图确实运行过；这些统计包含两套父版，并非独立案例数。

评分后组件诊断：按官方原解析器，70个冻结种子正确，另有28个错误种子案例已提出正确备选（18个较晚、10个较早）。标签提供的理想选择上限是98/184，仅为不允许实际使用的诊断oracle，绝非模型成绩。原对照遗漏了其中25个正确备选：最终裁决保留原判14个、责任交接未验证7个、Reader不支持2个、原约束仍保留2个。不能据此直接改判；下一步核查这些类的真实证据及反例，设计不读取标签的有方向竞争。另有1个种子原字段看似匹配却被官方文本解析器计错；该解析口径保留，诊断亦使用官方解析后的70，不能改成71来提升分数。

后续：优先逐例检查正确备选未采纳与本轮新退步的关系类型、源窗口和最终必要前提，再冻结下一种可证伪修改。不得使用oracle挑答案、按本轮标签筛有利测试子集，或把公开已暴露184条写成未见泛化。原79/184合作结果缺少历史原始启动条件，本轮不声称复现或超过它。此图版本未证明RSI收益。

代码：src/who_basis_graph_20261117、src/who_basis_execution_20261117。
完整本机冻结输入/响应/核验：runs/who_basis_graph184_20261117_01。GitHub同步代码、协议、去敏逐例输出和审计摘要，不传原始响应或环境密钥。
'''
    (REPORTS/'WHO_决策依据图全量对照与失败诊断_20261117.txt').write_text(report,encoding='utf-8')
    tau_report=f'''τ²完整合作版跨任务学习对照：已核验56/114对

完整组56/56，移除跨任务更新56/56，剩58对。全部112组内路径及跨任务经验状态已断网精确重放，56条控制在输入、行动、回执、评分一致后复用，逻辑成本完整计入，不是独立采样。第10条启用漫游策略，但之后到56条尚无行动/成功率/逻辑成本差异；未证明学习收益或优于完整合作版。

与上次40对相比，新完成16对，新增{delta['new_calls']}调用、{delta['known_tokens']:,}已知tokens。累计1427调用、8,975,036tokens，0未知，人民币未知。两组都用固定的93份合作源码、相同接口兼容、原生环境seed300与调用边界；包括最初接口中断前已知1次/3660tokens精确复用。旧源码、协议和已解决停止记录保留。

这是官方114任务上的明确新原生交互运行，未声称复现未交接的历史启动条件；更不等同于90条故障前缀修复。公开任务已有开发暴露。下一步从第57条继续固定顺序，剩余任务不删、不换分母。三数据集、原协议可比性、有效组件消融和RSI长期目标仍未完成。

本机运行：runs/tau2_full_ceri114_compat_20261117_01；唯一继续入口：src/tau2_full_ceri_types_20261117/study_full.py。
'''
    (REPORTS/'TAU2_完整合作版跨任务学习对照_20261117.txt').write_text(tau_report,encoding='utf-8')
    parent=load(STAGE/'TAU2_WHO_PROGRESS3_COMMIT_20261117.json');state=load(REPORTS/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json')
    state.update(no_live_job=True,completed_pairs=56,latest_audited_pairs=56,remaining_pairs=58,live_handles=[],arms=a['arms'],cache_equivalent_paths=56,
        total_paid_calls=a['total_paid_calls_including_prefix'],known_tokens=a['total_known_tokens_including_prefix'],delta_since_published40=delta)
    for key in ('delta_since_published16','delta_since_published32'):state.pop(key,None)
    state['terminal_sessions_do_not_restart']=sorted(set(state['terminal_sessions_do_not_restart']+[45704,47021,17228,80498,27517,28674,38424]))
    state['who_next']=dict(status='Full184 audited, graph rejected; original72 retained',run=str(WHO.relative_to(ROOT)),scores=sc['scores'],paired=sc['paired'],new_calls=209,new_tokens=841847,unknown=0,
        diagnostic='reports/WHO_BASIS_GRAPH184_DIAGNOSIS_20261117.json',next='Inspect the25 missed correct proposed alternatives and four non-format regressions only as posthoc development evidence. Do not use labels as runtime gates or prefer earlier steps by default. Keep both parent comparisons. Prior graph and quote-index versions are not promoted. Syntax failures remain failures in primary scores; no silent repair/retry.')
    state['publication'].update(parent=parent['sha'],commit=parent['sha']);save(REPORTS/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json',state)
    files=[REPORTS/'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json',REPORTS/'TAU2_完整合作版跨任务学习对照_20261117.txt',REPORTS/'WHO_决策依据图全量对照与失败诊断_20261117.txt',
           REPORTS/'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json',REPORTS/'TAU2_FULL_CERI114_SUMMARY_20261117.json',REPORTS/'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json',Path(__file__)]
    files+=list(REPORTS.glob('WHO_BASIS_GRAPH184_*_20261117.json'))
    for folder in ('who_basis_graph_20261117','who_basis_execution_20261117'):files+=list((ROOT/'src'/folder).glob('*.py'))
    updates={PREFIX+str(p.relative_to(ROOT)).replace('\\','/'):p.read_text(encoding='utf-8') for p in files};updates[PREFIX+'NEXT_EXPERIMENT.json']=json.dumps(state,ensure_ascii=False,indent=2)+'\n'
    import sys
    sys.path.insert(0,str(ROOT/'src/tau2_protocol_20261116/deps'))
    from dotenv import dotenv_values
    key=dotenv_values(r'F:\projects\asi\corex-rsi\.env',encoding='utf-8-sig').get('DEEPSEEK_API_KEY');assert key and all(key not in value for value in updates.values())
    old={x['path']:x for x in load(STAGE/'TRAIL_FINAL_TREE_PAYLOAD_20261116.json')['tree']};entries=[dict(path=k,mode='100644',type='blob',content=v) for k,v in sorted(updates.items())]
    for entry in entries:old[entry['path']]=entry
    save(STAGE/(TAG+'_TREE_PAYLOAD_20261117.json'),dict(base_tree=parent['tree']['sha'],tree=entries));save(STAGE/(TAG+'_EXPECTED_TREE_20261117.json'),dict(tree=list(old.values())))
    save(STAGE/(TAG+'_PACKAGE_AUDIT_20261117.json'),dict(updated_files=len(entries),all_expected_files=len(old),credential_scan_passed=True,no_raw_requests=True,tau_pairs=56,who_cases=184))
    body=f'''此PR交付三数据集持续研究的代码、固定协议、去敏逐例结果和中文说明，尚未合并main。

最新Who决策依据图全184条对照为72→68、72→69；均不晋级，保留原72参考。实际209新调用/841,847tokens，0未知，732条路径及2078请求重放通过。9个新Reader输出有多余结尾括号，但同173条排除格式影响后仍71→68/69，不能只归咎格式。图能修正103却引入5个退步，完整正负结果均交付。标签仅用于封存后诊断，不能把98/184的理想选择oracle当模型分数。

τ²完整合作版开启/关闭跨任务更新已核验56/114对，两组56/56；58对尚未完成。一次策略激活至今没有改变行动、成功率或逻辑成本。全部112路径和经验状态重放通过；56条控制精确共享响应并计完整逻辑成本，不是独立采样。累计1427调用/8,975,036tokens，人民币未知。

本轮相对40对新增16对及Who全量候选，共603调用/3,495,845tokens，0未知。下一步继续τ²第57条，并检查Who正确备选未采纳的证据类型和本轮语义退步。没有证明超过合作方、隐藏测试收益或新的RSI收益，长期三数据集目标仍未完成。
'''
    (STAGE/(TAG+'_PR_BODY_20261117.txt')).write_text(body,encoding='utf-8');print(json.dumps(dict(updated_files=len(entries),expected_files=len(old),tau_pairs=56,who_cases=184,credential_scan_passed=True)))

if __name__=='__main__':build()
