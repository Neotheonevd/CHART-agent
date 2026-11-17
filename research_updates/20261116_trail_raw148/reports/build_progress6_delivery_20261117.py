"""Package full114 learning ablation, bounded follow-up, and Who negative result."""
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
STAGE = REPORTS / 'github_updates'
TAU = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'
WHO = ROOT / 'runs/who_direct_choice184_20261117_01'
CHILD = ROOT / 'runs/tau2_unanswered_check114_live_20261117_01'
PREFIX = 'research_updates/20261116_trail_raw148/'
TAG = 'TAU2_FULL114_FOLLOWUP_PROGRESS6'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    a, summary = load(TAU / 'OFFLINE_AUDIT.json'), load(TAU / 'SUMMARY.json')
    w, ws = load(WHO / 'OFFLINE_AUDIT.json'), load(WHO / 'SUMMARY.json')
    ca, cs = load(CHILD / 'OFFLINE_AUDIT.json'), load(CHILD / 'SUMMARY.json')
    score = load(REPORTS / 'WHO_DIRECT_CHOICE184_SCORES_20261117.json')
    diag = load(REPORTS / 'WHO_DIRECT_CHOICE184_DIAGNOSIS_20261117.json')
    impact = load(REPORTS / 'TAU2_UNANSWERED_CHECK114_IMPACT_20261117.json')
    mechanism = load(REPORTS / 'TAU2_UNANSWERED_WIFI_MECHANISM_20261117.json')
    assert a['passed'] and a['completed_pairs'] == 114 and a['pairs_sha256'] == sha(TAU / 'PAIRS.json')
    assert not summary['error'] and not summary['unknown_reserved_tokens']
    assert ca['passed'] and ca['candidate_paths_replayed'] == 114 and ca['summary_sha256'] == sha(CHILD / 'SUMMARY.json')
    assert cs['scored'] == 114 and not cs['error'] and not cs['remaining_unknown'] and not cs['unknown_reserved_tokens']
    assert w['passed'] and ws['processed'] == 184 and not ws['stopped'] and not ws['unknown_reserved_tokens']
    assert w['predictions_sha256'] == sha(WHO / 'PREDICTIONS.json')
    assert score['audit_sha256'] == diag['audit_sha256'] == sha(WHO / 'OFFLINE_AUDIT.json')
    assert impact['passed'] and mechanism['passed']
    impact_run = ROOT / 'runs/tau2_unanswered_check114_impact_20261117_02'
    for name in ('PROTOCOL', 'PROTOCOL_FROZEN'):
        save(REPORTS / f'TAU2_UNANSWERED_CHECK114_IMPACT_{name}_20261117.json', load(impact_run / (name + '.json')))
    save(REPORTS / 'TAU2_UNANSWERED_CHECK114_IMPACT_FIRST_STOP_20261117.json',
         load(ROOT / 'runs/tau2_unanswered_check114_impact_20261117_01/STOPPED.json'))
    feedback_diag = load(REPORTS / 'TAU2_UNANSWERED_CHECK_TRACE_ONLY_DIAGNOSIS_20261117.json')
    save(REPORTS / 'TAU2_UNANSWERED_CHECK_FEEDBACK_DIAGNOSIS_PUBLIC_20261117.json',
         {k: v for k, v in feedback_diag.items() if k not in ('parent_steps', 'candidate_steps')})
    for name, pin in load(WHO / 'FROZEN.json').items():
        assert sha(WHO / name) == pin
    prior = load(TAU / 'AUDIT_PREFIX072.json')
    delta = dict(compared_to_completed_pairs=72, new_pairs=42,
                 new_calls=a['total_paid_calls_including_prefix'] - prior['total_paid_calls_including_prefix'],
                 known_tokens=a['total_known_tokens_including_prefix'] - prior['total_known_tokens_including_prefix'],
                 unknown=0, actual_cost_cny=None)
    public = {k: v for k, v in a.items() if k != 'cases'}
    public.update(full_local_audit_sha256=sha(TAU / 'OFFLINE_AUDIT.json'), delta_since_published72=delta, cases=[])
    for row in a['cases']:
        item = {k: v for k, v in row.items() if k not in ('source_events', 'source_lineage')}
        item['source_decision_counts'] = dict(Counter(event.get('decision', 'unspecified') for event in row['source_events']))
        item['events_with_prior_witnesses'] = sum(bool(x.get('witness_tasks') or x.get('policy_evidence')) for x in row['source_events'])
        item['source_events_sha256'] = hashlib.sha256(json.dumps(row['source_events'], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        public['cases'].append(item)
    save(REPORTS / 'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json', public)
    save(REPORTS / 'TAU2_FULL_CERI114_SUMMARY_20261117.json', summary)
    for name in ('PROTOCOL', 'PROTOCOL_FROZEN', 'SUMMARY', 'OFFLINE_AUDIT'):
        save(REPORTS / f'TAU2_UNANSWERED_CHECK114_LIVE_{name}_20261117.json', load(CHILD / (name + '.json')))
    wp = {k: v for k, v in w.items() if k not in ('requests', 'new_request_proofs')}
    wp['full_local_audit_sha256'] = sha(WHO / 'OFFLINE_AUDIT.json')
    wp['new_request_proofs'] = [dict(local_stage=str(Path(path).relative_to(WHO)).replace('\\', '/'), **value)
                               for path, value in w['new_request_proofs'].items()]
    save(REPORTS / 'WHO_DIRECT_CHOICE184_PUBLIC_AUDIT_20261117.json', wp)
    for name in ('PROTOCOL', 'PROTOCOL_FROZEN', 'PREFLIGHT', 'SUMMARY'):
        save(REPORTS / f'WHO_DIRECT_CHOICE184_{name}_20261117.json', load(WHO / (name + '.json')))
    predictions = load(WHO / 'PREDICTIONS.json')
    decisions = {case: {arm: dict(status=value['status'], decision=(
        {key: value['decision'].get(key) for key in ('agent', 'step')} if value['decision'] else None))
        for arm, value in arms.items()} for case, arms in predictions.items()}
    save(REPORTS / 'WHO_DIRECT_CHOICE184_DECISIONS_20261117.json', dict(n=184, predictions_sha256=sha(WHO / 'PREDICTIONS.json'), cases=decisions))
    full, frozen = a['arms']['full_learning'], a['arms']['frozen_learning']
    total_new_calls = delta['new_calls'] + w['new_calls'] + cs['new_calls']
    total_new_tokens = delta['known_tokens'] + w['new_tokens'] + cs['new_tokens']
    tau_text = f'''τ²完整114任务：学习消融与未回答检查修正

固定官方114条全部完成：合作完整学习组{full['solved']}/114，关闭跨任务更新组{frozen['solved']}/114。全部228条组内路径、工具回执、原生评分和跨任务经验状态精确重放。{a['cache_equivalent_frozen_paths']}条控制完全共享响应；{a['exact_counterfactual_changed_paths']}条因策略输入/行动变化另起原生控制路径。共{a['source_policy_updates']}个任务结束后改变策略。更新已经实际影响后续行为，但未证明学习提分。

完整组{full['logical_calls']}逻辑调用、{full['logical_tokens']:,}tokens；关闭学习{frozen['logical_calls']}调用、{frozen['logical_tokens']:,}tokens。累计实际{a['total_paid_calls_including_prefix']}调用、{a['total_known_tokens_including_prefix']:,}已知tokens，包含最初已知1次/3660tokens前缀；0未知，人民币实际扣费未知。不同控制路径从任务起点重新采样，所以个案差异不能单独归因于学习。

唯一已定位退步task_d9c7ca300a94fcf5：完整组早先一次问多项检查，用户只愿逐项回答。Wi-Fi Calling没有观测结果，但原代码把“问过”当作阻止再次检查的理由，最终转人工。冻结控制检查并关闭Wi-Fi Calling而成功。两组早在学习动作触发前已有模型路径差异，不能宣称RSI独自导致失败。

相反的优势案例task_6857410b2bbd61cd也保留：完整组为正确线路开启账户漫游，冻结控制做完其他设备修复后仍遗漏账户漫游并转人工。原生环境28/30次工具回执分别精确重放；删除完整组的enable_roaming使1→0，向冻结组固定动作序列补同一动作使0→1。这证明实际漫游动作的终局作用，但两条原始路径未共享首次分歧前的随机响应，不能直接认定是学习机制单独带来的分数收益。

最小修正只允许：先前非标准/合并提问未得到任何回答时，补一次原有标准单项问题。保留已知状态处理、成功后停止、用户明确转人工以及标准问题不重复的守卫。8项行为检查、5项预算/缓存边界测试，以及成功/失败3条原生整路径耦合测试通过。没有新增工具能力或读取评测答案。

原生环境机制验证（0模型调用）：保留原22次工具回执，检查Wi-Fi Calling只取证时0分；检查确认ON再关闭为1分；重新打开回0分；只关闭这一项而没有此前修复仍0分。在固定成功动作序列中分别删除APN重置、重启、补流量、SMS权限或关闭Wi-Fi Calling，都回0分。这证明该固定序列中多项动作相互依赖，不等于自适应代理成功、唯一责任解释或新榜单分数。

修正效果按预先冻结的全部114条检查：{impact['unchanged']}条原生全路径未变化，{len(impact['changed_cases'])}条变化全部真实续跑。另有{len(impact['feedback_only_cases'])}条对外路径相同但任务后反馈/经验状态变化，单独保留，不称完整学习状态不变。首版纯离线检查因此停止，原记录保留，新版本显式区分行为差异与反馈差异后重新离线核验，未重发API。每条使用父版本相同的任务前学习状态，子状态不传到下一任务；变化前模型请求、回复和环境状态必须一致，首次变化后所有请求重新调用且不再回到缓存。单题原调用/token额度扣除已用前缀，未加预算。最终修正版{cs['candidate_solved']}/114，对父完整组{cs['parent_solved']}/114；{len(cs['paired']['wins'])}胜、{len(cs['paired']['losses'])}负。新增{cs['new_calls']}调用、{cs['new_tokens']:,}tokens，0未知；114条候选路径已再次断网核验。

这是同父状态下手工检查守卫修正，不是新独立在线学习流，也不是RSI已经有效的证明。公开数据已开发暴露；合作者最新95/95是用户转述，尚无这一更新的完整任务ID/协议，不能据不同分母宣布超过。若双方同样达到100%，应比较同题预算、稳定性与消融，而非追求超过100%的成功率。

修正版完整114条的逻辑用量为{cs['candidate_logical_calls']}调用、{cs['candidate_logical_tokens']:,}tokens；父完整组为{full['logical_calls']}调用、{full['logical_tokens']:,}tokens。缓存仅减少本次新增实际支出，不能把这些共享调用从方法成本中扣掉。

本轮候选不晋级：最后一条受影响任务task_97ff8a8c6c8b577d由成功变失败，抵消了Wi-Fi Calling胜例。严格共享50个模型请求及原生前缀后，候选补问出国状态，后续未落实SMS权限。公开原话是“storage and phone permissions granted; I don’t see SMS permission listed”，原代码却将permissions标成clear；细粒度抽取返回None，没有覆盖这一错误合并事实。父轨迹31次、候选27次工具回执均可精确重放；删父版SMS grant令1→0，向候选固定动作序列补同一grant令0→1。这个动作依赖核验仍不是新自动修复成绩。下一步研究每项权限是否都有证据，缺少SMS时应为partial/unknown并取证；不按本次结果把规则缩成只保留Wi-Fi胜例的白名单。

原始数据留在runs/tau2_full_ceri114_compat_20261117_01及runs/tau2_unanswered_check114_live_20261117_01；源码分别位于src/tau2_full_ceri_types_20261117、src/tau2_unanswered_check_20261117、src/tau2_unanswered_live_20261117。原冻结源码/协议/轨迹不覆盖。
'''
    tau_report = REPORTS / 'TAU2_完整114学习消融与未回答检查修正_20261117.txt'
    tau_report.write_text(tau_text, encoding='utf-8')
    who_text = f'''Who&When：直接裁决消融未通过，研究前移到候选证据覆盖

固定184条、两套父版各72/184。去掉最终语义状态/责任交接规则，保留两个候选的精确引文和原始主体注册：原路线版68/184，6胜10负；覆盖版69/184，6胜9负。保留1条无效种子及2条原Reader格式失败，所有分母不变。本轮174次新调用、856,541已知tokens，0未知、无新增格式失败。732个可执行组内路径和2092个逻辑请求精确重放；候选不晋级，继续保留72。

每组共707逻辑调用（含184种子）；直接裁决比两父版分别少17,762和17,715tokens，但准确率下降。六条共同改善AG52/67/78/93、HC12/34；共同退步AG10/23/28/64/72/86/87/106、HC54，原路线另退步AG103。所有正负结果交付，不只展示改善。

这说明放宽最终语义约束不足以解决问题；精确来源绑定本身也不证明因果责任。下一轮研究备选步骤是否在足够的证据上产生。标签不参与的输入覆盖核查发现：183有效输入中182条遗漏原文，51条完全看不到部分步骤正文；5,166,802原始字符中可见1,413,600，约27.36%。这只是输入覆盖测量，未证明遗漏文本就是误判原因。

下一候选已准备：只在提出备选时加入精确原文窗口，优先覆盖完全不可见步骤，再在步骤间轮流补充；不改原提示词、既有证据、Reader、最终语义守卫。单次输入预留上限100,000，之后仍须遵守每题3槽/200,000总预算。全部184条离线准备、4项功能检查通过，182条输入变化，补2,505,262字符、让2,150个完全不可见步骤中的2,137个获得正文。原StateFlowCase接入也已验证：183可执行父路径、526原请求槽精确回放，182个候选首请求匹配准备文件，1条候选全路径不变，1无效种子保留。尚无新模型调用或准确率；下一步冻结付费执行和评分协议再实测，不作为优化成果。

本轮原始请求/响应runs/who_direct_choice184_20261117_01；新候选输入runs/who_proposer_context_preview184_20261117_01；代码src/who_direct_choice_20261117及src/who_proposal_context_20261117。合作摘要79/184的历史原始种子/运行目录仍未共享，当前72不是79的精确复现。公开数据已用于开发，不宣称未见泛化。
'''
    who_report = REPORTS / 'WHO_直接裁决消融与候选证据覆盖_20261117.txt'
    who_report.write_text(who_text, encoding='utf-8')
    state_path = REPORTS / 'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'
    state = load(state_path)
    parent = load(STAGE / 'TAU2_WHO_ORIGIN_PROGRESS5_COMMIT_20261117.json')
    state.update(status='Full114 audited113/113; follow-up113 with1win1loss rejected; Who direct negative; next full184 proposal-context execution',
                 no_live_job=True, live_handles=[], completed_pairs=114, latest_audited_pairs=114, remaining_pairs=0,
                 arms=a['arms'], source_policy_updates=a['source_policy_updates'], cache_equivalent_paths=a['cache_equivalent_frozen_paths'],
                 total_paid_calls=a['total_paid_calls_including_prefix'], known_tokens=a['total_known_tokens_including_prefix'],
                 delta_since_published72=delta)
    state.pop('delta_since_published56', None)
    state['next_command'] = 'Do not rerun full114 or completed interventions. Who proposal-context integration preflight passed. Freeze all184 paid control/candidate execution and scoring, then evaluate.'
    state['next'] = 'Who proposal source coverage is the next accuracy hypothesis. Tau2 learning has no established success benefit; compare actual compute/robustness and pursue independent RSI acceptance, not more score-only prompt variants.'
    state['tau2_remaining_ablation'] = 'Before attributing corrected full-system performance to learning, apply the identical follow-up correction to the no-learning arm. Freeze all114 path probes and common-prefix coupled comparisons, retaining all changed cases and matched budgets. The current same-parent patch study is not this learning ablation.'
    state['tau2_remaining_online_run'] = 'A new complete chronological run must propagate the corrected child feedback/state from task to task before claiming a full online method benchmark score. The current 114-case intervention uses original parent before-task checkpoints; do not relabel it as a fresh autonomous 114/114 run.'
    state['who_next'] = dict(status='Direct choice rejected; original72 retained; context preview only',
                            run='runs/who_direct_choice184_20261117_01', scores=score['scores'],
                            new_calls=w['new_calls'], new_tokens=w['new_tokens'], unknown=0,
                            preview='runs/who_proposer_context_preview184_20261117_01',
                            code='src/who_proposal_context_20261117',
                            execution_preflight='reports/WHO_PROPOSER_CONTEXT184_EXECUTION_PREFLIGHT_20261117.json',
                            next='Integration preflight passed. Freeze original/candidate all184 three-slot execution before paid calls; preserve prepared source pins. No claim of gain yet.')
    state['tau2_followup'] = dict(run=str(CHILD.relative_to(ROOT)), scored=114, solved=cs['candidate_solved'],
                                parent_solved=cs['parent_solved'], paired=cs['paired'], changed=len(impact['changed_cases']),
                                new_calls=cs['new_calls'], new_tokens=cs['new_tokens'], audit_sha256=sha(CHILD / 'OFFLINE_AUDIT.json'),
                                independent_learning_stream=False, adopted=False,
                                decision='One win and one loss; preserve original reference. Diagnose per-permission evidence completeness before another candidate.',
                                regression='reports/TAU2_FOLLOWUP_REGRESSION_DIAGNOSIS_20261117.json')
    state['publication'] = dict(prepared_from_commit=parent['sha'], pr='https://github.com/Neotheonevd/corex-rsi/pull/1',
                               main_last_checked='3166604ac0eaee0b6456e4a378c4aa02a7987c62',
                               revision_note='Containing commit is canonical; local post-upload verifier records resulting SHA.')
    save(state_path, state)
    paths = [state_path, tau_report, who_report, Path(__file__), REPORTS / 'verify_progress6_upload_20261117.py',
             REPORTS / 'analyze_tau2_full114_20261117.py', REPORTS / 'analyze_who_proposal_coverage_20261117.py',
             REPORTS / 'TAU2_FULL_CERI114_PUBLIC_AUDIT_20261117.json', REPORTS / 'TAU2_FULL_CERI114_SUMMARY_20261117.json',
             REPORTS / 'TAU2_FULL_CERI114_DIAGNOSIS_20261117.json', REPORTS / 'TAU2_FULL_CERI114_LEARNING_ACTIVATION_20261117.json',
             REPORTS / 'verify_tau2_positive_mechanism_20261117.py', REPORTS / 'TAU2_POSITIVE_ROAMING_MECHANISM_20261117.json',
             REPORTS / 'diagnose_tau2_followup_regression_20261117.py', REPORTS / 'TAU2_FOLLOWUP_REGRESSION_DIAGNOSIS_20261117.json',
             REPORTS / 'COLLABORATOR_TAU2_95OF95_UPDATE_20261117.json', REPORTS / 'WHO_PROPOSER_INPUT_COVERAGE_20261117.json',
             REPORTS / 'WHO_PROPOSER_CONTEXT184_PREFLIGHT_20261117.json',
             REPORTS / 'WHO_PROPOSER_CONTEXT184_EXECUTION_PREFLIGHT_20261117.json']
    paths += list(REPORTS.glob('WHO_DIRECT_CHOICE184_*_20261117.json')) + [path for path in REPORTS.glob('TAU2_UNANSWERED_*_20261117.json') if path.name != 'TAU2_UNANSWERED_CHECK_TRACE_ONLY_DIAGNOSIS_20261117.json']
    for name in ('who_direct_choice_20261117', 'tau2_unanswered_check_20261117', 'tau2_unanswered_impact_v2_20261117', 'tau2_unanswered_live_20261117', 'who_proposal_context_20261117'):
        paths += list((ROOT / 'src' / name).glob('*.py'))
    updates = {PREFIX + str(path.relative_to(ROOT)).replace('\\', '/'): path.read_text(encoding='utf-8-sig') for path in paths}
    updates[PREFIX + 'NEXT_EXPERIMENT.json'] = json.dumps(state, ensure_ascii=False, indent=2) + '\n'
    latest = f'''本提交已完成：τ²固定114任务、学习移除对照和未回答检查修正；Who直接裁决全184负结果。研究分支/草稿PR，未合并main。

τ²：完整学习{full['solved']}/114，关闭学习{frozen['solved']}/114；{a['source_policy_updates']}次策略变化、{a['exact_counterfactual_changed_paths']}条后续路径变化。未证明学习提分。未回答检查候选在相同父任务前状态与严格共享前缀下{cs['candidate_solved']}/114（{len(cs['paired']['wins'])}胜{len(cs['paired']['losses'])}负），不晋级。新增失败暴露SMS未观测却把权限整体记成clear的问题，代码和反例供下一轮修正。该对照不是独立在线RSI流；不拿114与合作者转述95/95直接宣称超过。
Who&When：保留72/184。直接裁决消融68/69，未晋级；候选生成原文覆盖改进已离线准备，0新调用，尚无成绩。合作摘要79/184仍高于本地参考。
TRAIL-GAIA：本地117条关系字段修正22.1763%→22.3900%，仅1条改善；尚未证明稳定优于合作论文22.33%，本轮未新增调用。

相对上次72对发布，本轮合计{total_new_calls}真实新调用、{total_new_tokens:,}已知tokens；0未知，人民币实际费用未知。全部正负结果、协议和去敏逐例证据同时交付；原始请求响应留本机。长期三数据集目标保持active，尚未证明整体超过合作版。

详见reports/TAU2_完整114学习消融与未回答检查修正_20261117.txt、reports/WHO_直接裁决消融与候选证据覆盖_20261117.txt及NEXT_EXPERIMENT.json。
'''
    updates[PREFIX + 'LATEST_STATUS.zh-CN.txt'] = latest
    sys.path.insert(0, str(ROOT / 'src/tau2_protocol_20261116/deps'))
    from dotenv import dotenv_values
    key = dotenv_values(r'F:\projects\asi\corex-rsi\.env', encoding='utf-8-sig').get('DEEPSEEK_API_KEY')
    assert key and all(key not in content for content in updates.values())
    previous = {entry['path']: entry for entry in load(STAGE / 'TRAIL_FINAL_TREE_PAYLOAD_20261116.json')['tree']}
    entries = [dict(path=path, mode='100644', type='blob', content=content) for path, content in sorted(updates.items())]
    for entry in entries:
        previous[entry['path']] = entry
    save(STAGE / (TAG + '_TREE_PAYLOAD_20261117.json'), dict(base_tree=parent['tree']['sha'], tree=entries))
    save(STAGE / (TAG + '_EXPECTED_TREE_20261117.json'), dict(tree=list(previous.values())))
    save(STAGE / (TAG + '_PACKAGE_AUDIT_20261117.json'), dict(updated_files=len(entries), all_expected_files=len(previous),
         credential_scan_passed=True, no_raw_requests=True, total_new_calls=total_new_calls, total_new_tokens=total_new_tokens,
         tau_pairs=114, who_cases=184, candidate_paths_replayed=114))
    (STAGE / (TAG + '_PR_BODY_20261117.txt')).write_text(latest, encoding='utf-8')
    print(json.dumps(dict(updated_files=len(entries), expected_files=len(previous), new_calls=total_new_calls,
                          known_tokens=total_new_tokens, credential_scan_passed=True)))


if __name__ == '__main__':
    main()
