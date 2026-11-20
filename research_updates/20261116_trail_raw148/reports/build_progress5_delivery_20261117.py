"""Publish audited origin-transfer failure and the next native learning prefix."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
STAGE = REPORTS / 'github_updates'
TAU = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'
WHO = ROOT / 'runs/who_origin_transfer184_20261117_01'
PREFIX = 'research_updates/20261116_trail_raw148/'
TAG = 'TAU2_WHO_ORIGIN_PROGRESS5'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def build(n, terminal_sessions):
    a, summary = load(TAU / 'OFFLINE_AUDIT.json'), load(TAU / 'SUMMARY.json')
    w, ws, score = (load(WHO / name) for name in ('OFFLINE_AUDIT.json', 'SUMMARY.json', 'SCORES.json'))
    diag = load(REPORTS / 'WHO_ORIGIN_TRANSFER184_DIAGNOSIS_20261117.json')
    assert a['passed'] and a['completed_pairs'] == summary['completed_pairs'] == n
    assert not summary['error'] and not summary['unknown_reserved_tokens']
    assert all(path.with_name(path.name.replace('_STARTED', '_DONE')).exists()
               for path in TAU.glob('BATCH_*_STARTED.json'))
    assert w['passed'] and ws['processed'] == 184 and not ws['stopped'] and not ws['unknown_reserved_tokens']
    assert w['predictions_sha256'] == sha(WHO / 'PREDICTIONS.json')
    assert score['audit_sha256'] == diag['audit_sha256'] == sha(WHO / 'OFFLINE_AUDIT.json')
    for name, pin in load(WHO / 'FROZEN.json').items():
        assert sha(WHO / name) == pin
    assert score['scores']['route_origin']['joint'] == score['scores']['coverage_origin']['joint'] == 68
    assert not diag['malformed_new_responses']
    prior = load(TAU / 'AUDIT_PREFIX056.json')
    delta = dict(compared_to_completed_pairs=56, new_pairs=n - 56,
                 new_calls=a['total_paid_calls_including_prefix'] - prior['total_paid_calls_including_prefix'],
                 known_tokens=a['total_known_tokens_including_prefix'] - prior['total_known_tokens_including_prefix'],
                 unknown=0, actual_cost_cny=None)
    public = {key: value for key, value in a.items() if key != 'cases'}
    public.update(full_local_audit_sha256=sha(TAU / 'OFFLINE_AUDIT.json'), delta_since_published56=delta, cases=[])
    for row in a['cases']:
        item = {key: value for key, value in row.items() if key not in ('source_events', 'source_lineage')}
        item['source_decision_counts'] = dict(Counter(event.get('decision', 'unspecified') for event in row['source_events']))
        item['events_with_prior_witnesses'] = sum(bool(event.get('witness_tasks') or event.get('policy_evidence')) for event in row['source_events'])
        item['source_events_sha256'] = hashlib.sha256(json.dumps(row['source_events'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        public['cases'].append(item)
    save(REPORTS / 'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json', public)
    save(REPORTS / 'TAU2_FULL_CERI114_SUMMARY_20261117.json', summary)
    learning_path = REPORTS / 'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json'
    learning = load(learning_path)
    assert len(learning['activations']) == a['source_policy_updates']
    learning.update(completed_pairs=n, changed_native_paths=a['exact_counterfactual_changed_paths'])
    save(learning_path, learning)
    wp = {key: value for key, value in w.items() if key not in ('requests', 'new_request_proofs')}
    wp['full_local_audit_sha256'] = sha(WHO / 'OFFLINE_AUDIT.json')
    wp['new_request_proofs'] = [dict(local_stage=str(Path(path).relative_to(WHO)).replace('\\', '/'), **value)
                                for path, value in w['new_request_proofs'].items()]
    save(REPORTS / 'WHO_ORIGIN_TRANSFER184_PUBLIC_AUDIT_20261117.json', wp)
    for name in ('PROTOCOL', 'PROTOCOL_FROZEN', 'PREFLIGHT', 'SUMMARY'):
        save(REPORTS / f'WHO_ORIGIN_TRANSFER184_{name}_20261117.json', load(WHO / (name + '.json')))
    predictions = load(WHO / 'PREDICTIONS.json')
    compact = {case: {arm: dict(status=value['status'], decision=(
        {key: value['decision'].get(key) for key in ('agent', 'step')} if value['decision'] else None))
        for arm, value in arms.items()} for case, arms in predictions.items()}
    save(REPORTS / 'WHO_ORIGIN_TRANSFER184_DECISIONS_20261117.json', dict(
        predictions_sha256=sha(WHO / 'PREDICTIONS.json'), cases=compact))
    who_report = '''Who&When 责任来源转移：全184条对照与负结果

结论：两套预先确定的父版对照均72/184→68/184，各3胜7负、174条正确性相同。候选不晋级，保留原72参考。找回最初诊断的3例，不能掩盖新增7个错误。两条父版路径高度相关，结果相同不算两次独立复现。

假设来自具体方向不对称：原规则把“输入保持”统一当作保护当前责任人，却没有区分当前判定是输入生产者还是下游使用者。候选只处理Reader已核验的较早备选→当前步骤直接changed_input关系，生产、消费引文均在各自允许窗口精确绑定；最终裁决新增“责任来源沿用”判断，并要求当前步骤的正面沿用证据。保留原种子、候选提名、Reader、读取窗口、路线、来源注册与最终提交检查。没有使用案例ID、标签或一律选最早的规则。

7项检查通过；预检回放366个父版路径、314个完整不变候选路径。每套候选24条触发、160条保持原行为；48个组内触发仅24种不同请求，实际24次DeepSeek调用、129,330已知tokens。没有未知请求或新增格式失败。模型实际回执deepseek-flash，thinking disabled、temperature 0、单次输出2048。完整732条可执行组内路径、2092个逻辑请求及原始响应/缓存出处断网重放通过。每组连同种子707个逻辑请求；新组各比父版多8,496 tokens，不能把缓存节省当方法提效。人民币实际扣费未知。

两组共同改善：Algorithm-Generated-52、92、119。
两组共同退步：Algorithm-Generated-28、34、41、72、115、125、Hand-Crafted-6。
每套触发24条中，模型22次判断observed_propagation，2次判断independent_choice；最终19次提交较早备选，3次因当前步骤使用引文未绑定而保留，2次由裁决保留。19次预测变化还包含9次错→错。配对不一致10例、3胜7负的双侧精确p=0.34375，仅描述这一已暴露开发集，不作为泛化证据。

失败分析：能证实输入来自上游，不等于下游没有独立责任。第115例下游承担价格核验并据此计算，第125例额外声称已核实课程表，Hand-Crafted-6把商业楼宇售价接受为公寓答案；候选仍把这些判断视为纯沿用。第34、41、72例也显示“较早制定依据”与基准的“关键错误步骤”并非同一概念。此处没有证据据此宣布基准标注错误。第52、92、119例的修复表明方向问题值得保留为研究线索，但统一向上游移交会过度追溯。

后续应从原72版本重新出发：把“错误信息来源”与“违反当前任务约束、核验或接受责任的关键决策”分别建模，要求直接证明当前具体指控不成立或关键错误已在上游完成。不能仅凭相同输入、角色名称或更早出现就免责。用本轮全部正反例检验机制，并在固定184条上报告所有变化；不能按已知标签挑出3个改善例保留。重复开发已暴露，因此任何后续分数仍不宣称未见泛化、稳定超越合作79或RSI收益。

代码：src/who_origin_transfer_20261117。完整冻结输入、原始请求响应、逐例预测及重放审计保存在本机runs/who_origin_transfer184_20261117_01。GitHub包含代码、协议、去敏逐例输出、完整正负变化与审计摘要；不包含密钥和原始请求响应。
'''
    who_report_path = REPORTS / 'WHO_责任来源转移全量对照与失败诊断_20261117.txt'
    who_report_path.write_text(who_report, encoding='utf-8')
    full, frozen = a['arms']['full_learning'], a['arms']['frozen_learning']
    tau_report = f'''τ²完整合作版跨任务学习对照：已核验{n}/114对

完整组{full['solved']}/{full['scored']}，移除跨任务更新组{frozen['solved']}/{frozen['scored']}，剩余{114-n}对。全部{2*n}组内原生路径及经验状态已断网精确重放；{a['cache_equivalent_frozen_paths']}条控制在输入、行动、回执和评分完全匹配后复用，并计入完整逻辑成本，不是独立采样。源码策略更新{a['source_policy_updates']}次，精确对照改变路径{a['exact_counterfactual_changed_paths']}条。本轮仍没有证明跨任务学习收益或优于完整合作版。

相对上次发布56对，本轮新增{n-56}对、{delta['new_calls']}次调用、{delta['known_tokens']:,}已知tokens；累计{a['total_paid_calls_including_prefix']}次调用、{a['total_known_tokens_including_prefix']:,}tokens，0未知，人民币未知。相同93份合作源码、相同显式接口兼容、原生seed300、相同调用边界和顺序；最初已知1次/3660tokens前缀精确复用且计入累计。已解决的原始停止记录及各阶段审核均保留。

这是固定官方114任务上的新原生交互运行，不等同于旧90条故障前缀修复，也不是未交接历史运行的精确复现；公开任务已有开发暴露。下一步从第{n+1}条继续，不删任务、不换分母。

本机运行runs/tau2_full_ceri114_compat_20261117_01；唯一继续入口src/tau2_full_ceri_types_20261117/study_full.py。三数据集、可比原协议、有效消融和RSI长期目标保持active，尚未完成。
'''
    tau_report_path = REPORTS / 'TAU2_完整合作版跨任务学习对照_20261117.txt'
    tau_report_path.write_text(tau_report, encoding='utf-8')
    parent = load(STAGE / 'TAU2_WHO_GRAPH_PROGRESS4_COMMIT_20261117.json')
    state_path = REPORTS / 'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'
    state = load(state_path)
    state.update(status='Audited native prefix and rejected full184 origin-transfer candidate',
                 no_live_job=True, completed_pairs=n, latest_audited_pairs=n, remaining_pairs=114-n,
                 live_handles=[], arms=a['arms'], cache_equivalent_paths=a['cache_equivalent_frozen_paths'],
                 total_paid_calls=a['total_paid_calls_including_prefix'], known_tokens=a['total_known_tokens_including_prefix'],
                 delta_since_published56=delta)
    state.pop('delta_since_published40', None)
    state['terminal_sessions_do_not_restart'] = sorted(set(state['terminal_sessions_do_not_restart'] + terminal_sessions))
    state['who_next'] = dict(status='Full184 origin transfer audited, rejected; original72 retained',
                            run=str(WHO.relative_to(ROOT)), scores=score['scores'], paired=score['paired'],
                            new_calls=w['new_calls'], new_tokens=w['new_tokens'], unknown=0,
                            diagnostic='reports/WHO_ORIGIN_TRANSFER184_DIAGNOSIS_20261117.json',
                            next='Separate factual origin from consequential verification/acceptance duty using direct trajectory evidence. '
                                 'Retain all positive and negative cases. Restart research from72 parent, not rejected68. '
                                 'No earliest-step rule, gold-conditioned eligibility or selection of only three wins.')
    state['publication'] = dict(prepared_from_commit=parent['sha'],
                                pr='https://github.com/Neotheonevd/corex-rsi/pull/1',
                                main_last_checked='3166604ac0eaee0b6456e4a378c4aa02a7987c62',
                                revision_note='The GitHub commit containing this file identifies this package. '
                                              'A separate local post-upload verification records its resulting SHA.')
    save(state_path, state)
    files = [state_path, who_report_path, tau_report_path, Path(__file__), learning_path,
             REPORTS / 'verify_progress5_upload_20261117.py',
             REPORTS / 'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json', REPORTS / 'TAU2_FULL_CERI114_SUMMARY_20261117.json']
    files += list(REPORTS.glob('WHO_ORIGIN_TRANSFER184_*_20261117.json'))
    files += list((ROOT / 'src/who_origin_transfer_20261117').glob('*.py'))
    updates = {PREFIX + str(path.relative_to(ROOT)).replace('\\', '/'): path.read_text(encoding='utf-8') for path in files}
    updates[PREFIX + 'NEXT_EXPERIMENT.json'] = json.dumps(state, ensure_ascii=False, indent=2) + '\n'
    updates[PREFIX + 'LATEST_STATUS.zh-CN.txt'] = f'''截至本提交：研究材料已上传独立分支，PR #1仍为草稿，未合并main。

Who&When：保留参考72/184。最新责任来源转移候选两组均68/184，3胜7负，不晋级。此前决策依据图68/69以及引用索引72也未获得晋级依据。代码保留用于复核失败，不意味着建议部署。
τ²：完整合作版与关闭跨任务更新已审核{n}/114对，{full['solved']}/{full['scored']}与{frozen['solved']}/{frozen['scored']}，剩{114-n}对；还没有测出学习带来的行动或成功率差异。
TRAIL-GAIA：此前关系字段修正的本地同协议117条联合22.1763%→22.3900%，1条改善、116条相同；不能据此声称稳定超过合作论文22.33%。本轮未新增TRAIL调用。

本轮详细结果：
reports/WHO_责任来源转移全量对照与失败诊断_20261117.txt
reports/WHO_ORIGIN_TRANSFER184_SCORES_20261117.json
reports/WHO_ORIGIN_TRANSFER184_DIAGNOSIS_20261117.json
reports/TAU2_完整合作版跨任务学习对照_20261117.txt
NEXT_EXPERIMENT.json

所有正负结果共同保留。当前没有证明整体优于合作版；公开数据已经开发暴露，不称未见测试。原始请求响应留在本机冻结目录，代码、协议、去敏逐例输出和审计摘要在此分支。长期三数据集研究目标尚未完成。
'''
    import sys
    sys.path.insert(0, str(ROOT / 'src/tau2_protocol_20261116/deps'))
    from dotenv import dotenv_values
    key = dotenv_values(r'F:\projects\asi\corex-rsi\.env', encoding='utf-8-sig').get('DEEPSEEK_API_KEY')
    assert key and all(key not in value for value in updates.values())
    old = {entry['path']: entry for entry in load(STAGE / 'TRAIL_FINAL_TREE_PAYLOAD_20261116.json')['tree']}
    entries = [dict(path=path, mode='100644', type='blob', content=value) for path, value in sorted(updates.items())]
    for entry in entries:
        old[entry['path']] = entry
    save(STAGE / (TAG + '_TREE_PAYLOAD_20261117.json'), dict(base_tree=parent['tree']['sha'], tree=entries))
    save(STAGE / (TAG + '_EXPECTED_TREE_20261117.json'), dict(tree=list(old.values())))
    save(STAGE / (TAG + '_PACKAGE_AUDIT_20261117.json'), dict(updated_files=len(entries), all_expected_files=len(old),
         credential_scan_passed=True, no_raw_requests=True, tau_pairs=n, who_cases=184))
    body = f'''交付三数据集持续研究的代码、冻结协议、去敏逐例结果和中文报告；研究分支，尚未合并main。

最新Who责任来源转移在两套预定对照上均72→68（3胜7负）。修好52/92/119但新增7个错误，候选不晋级，保留原72。24新请求、129,330tokens，0未知且无新增格式错误；732条可执行路径、2092请求重放通过。输入沿用不等于下游免责，完整反例和失败诊断均交付。此前决策依据图72→68/69及无收益的引用索引也继续保留为负结果。

τ²完整合作版开启/关闭跨任务更新已核验{n}/114对，分别{full['solved']}/{full['scored']}、{frozen['solved']}/{frozen['scored']}；剩{114-n}对。{a['source_policy_updates']}次策略更新、{a['exact_counterfactual_changed_paths']}条行动路径变化，未证明学习收益。控制路径精确共享响应并计完整逻辑成本，不是独立采样。累计{a['total_paid_calls_including_prefix']}调用/{a['total_known_tokens_including_prefix']:,}tokens。

相对上次56对发布，本轮τ²及Who共{delta['new_calls'] + w['new_calls']}新调用/{delta['known_tokens'] + w['new_tokens']:,}已知tokens，0未知，人民币实际费用未知。下一步继续τ²第{n+1}条，并从原72父版研究任务约束、核验和接受责任与纯传播的区别。

没有证明稳定超过合作版、隐藏测试收益或新的RSI收益；公开基准已经开发暴露，长期三数据集目标仍在推进。
'''
    (STAGE / (TAG + '_PR_BODY_20261117.txt')).write_text(body, encoding='utf-8')
    print(json.dumps(dict(updated_files=len(entries), expected_files=len(old), tau_pairs=n, who_cases=184,
                          delta=delta, credential_scan_passed=True)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--tau-pairs', required=True, type=int)
    parser.add_argument('--terminal-sessions', nargs='+', required=True, type=int)
    args = parser.parse_args()
    build(args.tau_pairs, args.terminal_sessions)
