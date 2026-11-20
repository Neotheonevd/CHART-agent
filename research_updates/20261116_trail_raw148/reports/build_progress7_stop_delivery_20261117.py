"""Publish full Who negative result, capped tau2 study and targeted loop repair."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
REPORTS, STAGE = ROOT / 'reports', ROOT / 'reports/github_updates'
WHO = ROOT / 'runs/who_proposer_context184_20261117_01'
TAU = ROOT / 'runs/tau2_permission_completeness114_live_20261117_01'
FIX = ROOT / 'runs/tau2_permission_progress_regression1_20261117_01'
PREFIX = 'research_updates/20261116_trail_raw148/'
TAG = 'WHO_CONTEXT_TAU2_PERMISSION_PROGRESS7'


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    a, score = load(WHO / 'OFFLINE_AUDIT.json'), load(WHO / 'SCORES.json')
    diagnosis = load(REPORTS / 'WHO_PROPOSER_CONTEXT184_DIAGNOSIS_20261117.json')
    stop, target = load(TAU / 'STOP_AUDIT.json'), load(FIX / 'OFFLINE_AUDIT.json')
    loop = load(REPORTS / 'TAU2_PERMISSION_LOOP_CONTROLLER_DIAGNOSIS_20261117.json')
    assert a['passed'] and a['predictions_sha256'] == sha(WHO / 'PREDICTIONS.json')
    assert score['audit_sha256'] == diagnosis['audit_sha256'] == sha(WHO / 'OFFLINE_AUDIT.json')
    assert stop['passed'] and stop['completed_successes'] == 100 and stop['never_attempted_changed_cases'] == 13
    assert stop['known_budget_failures'] == 1 and not stop['unknown_api_requests']
    assert stop['summary_sha256'] == sha(TAU / 'SUMMARY.json')
    assert target['passed'] and target['exact_native_replay'] and target['summary_sha256'] == sha(FIX / 'SUMMARY.json')
    assert loop['passed'] and loop['source_stop_audit_sha256'] == sha(TAU / 'STOP_AUDIT.json')
    for folder, file in ((TAU, 'STOP_STUDY_FROZEN.json'), (FIX, 'FROZEN.json')):
        for name, pin in load(folder / file)['files'].items():
            assert sha(folder / name) == pin
    for name, pin in load(WHO / 'FROZEN.json').items():
        assert sha(WHO / name) == pin
    parent = load(STAGE / 'TAU2_FULL114_FOLLOWUP_PROGRESS6_COMMIT_20261117.json')
    public = {key: value for key, value in a.items() if key not in ('requests', 'new_request_proofs')}
    public['full_local_audit_sha256'] = sha(WHO / 'OFFLINE_AUDIT.json')
    public['new_request_proofs'] = [dict(local_stage=str(Path(path).relative_to(WHO)).replace('\\', '/'), **value)
                                  for path, value in a['new_request_proofs'].items()]
    save(REPORTS / 'WHO_PROPOSER_CONTEXT184_PUBLIC_AUDIT_20261117.json', public)
    for name in ('PROTOCOL', 'PROTOCOL_FROZEN', 'SUMMARY', 'PREFLIGHT', 'AUDIT_AMENDMENT'):
        save(REPORTS / f'WHO_PROPOSER_CONTEXT184_{name}_20261117.json', load(WHO / (name + '.json')))
    decisions = {case: {arm: dict(status=value['status'], decision=(
        {key: value['decision'].get(key) for key in ('agent', 'step')} if value['decision'] else None))
        for arm, value in arms.items()} for case, arms in load(WHO / 'PREDICTIONS.json').items()}
    save(REPORTS / 'WHO_PROPOSER_CONTEXT184_DECISIONS_20261117.json', dict(n=184, predictions_sha256=sha(WHO / 'PREDICTIONS.json'), cases=decisions))
    for name in ('PROTOCOL', 'PROTOCOL_FROZEN', 'SUMMARY', 'STOPPED'):
        save(REPORTS / f'TAU2_PERMISSION_PARTIAL114_{name}_20261117.json', load(TAU / (name + '.json')))
    for name in ('PROTOCOL', 'PROTOCOL_FROZEN', 'SUMMARY', 'OFFLINE_AUDIT'):
        save(REPORTS / f'TAU2_PERMISSION_PROGRESS_TARGETED_{name}_20261117.json', load(FIX / (name + '.json')))
    for stem, folder in (('V1', ROOT / 'runs/tau2_permission_completeness114_impact_20261117_01'),
                         ('V2', ROOT / 'runs/tau2_permission_completeness114_impact_20261117_02')):
        for name in ('PROTOCOL', 'PROTOCOL_FROZEN'):
            save(REPORTS / f'TAU2_PERMISSION_COMPLETENESS114_{stem}_{name}_20261117.json', load(folder / (name + '.json')))
    save(REPORTS / 'TAU2_PERMISSION_COUPLING_PREFLIGHT_20261117.json', load(ROOT / 'runs/tau2_permission_coupling_preflight_20261117_01/RESULT.json'))
    rejection = dict(status='rejected_hypothesis_not_the_loop_fix', tests_passed=5, tests_failed=1,
                     source_sha256=sha(ROOT / 'src/tau2_permission_action_identity_20261117/guard.py'),
                     test_sha256=sha(ROOT / 'src/tau2_permission_action_identity_20261117/test_guard.py'),
                     evidence='reports/TAU2_PERMISSION_LOOP_CONTROLLER_DIAGNOSIS_20261117.json',
                     usage='guard.py is retained for the sealed stopped-history fixture used by the accepted progress tests. Do not activate its alias-only policy as a validated fix.')
    save(ROOT / 'src/tau2_permission_action_identity_20261117/REJECTED.json', rejection)
    wreport = REPORTS / 'WHO_原文补充全量对照_20261117.txt'
    wreport.write_text(f'''Who&When 原文补充：固定184条真实对照

原版本72/184，补充原文版72/184，4胜4负176平，不晋级。主体正确111→110，步骤正确77→75。本地参考仍72，没有超过合作摘要79/184。

唯一干预是向第一步备选提议追加原先遗漏的原始轨迹窗口。原提示词和字段、种子归因、两次定向取证、Reader、裁决及主机核验规则保持。182条输入改变，1条可执行路径完全不变；另1条历史坏格式种子继续计入184分母。两组每题最多3次后续调用、200000已知加预留tokens、每次最多2048输出。

原组含种子{a['logical_calls']['parent']}逻辑调用/{a['logical_tokens']['parent']:,}tokens；候选{a['logical_calls']['context']}调用/{a['logical_tokens']['context']:,}tokens，tokens增加{diagnosis['logical_token_delta']:,}（{diagnosis['logical_token_delta']/a['logical_tokens']['parent']:.2%}）。预算相同不等于实际计算相同。真实新增530调用/2,939,599tokens，0未知、新回复无坏格式；人民币扣费未知。

366可执行组内路径、1056请求槽及原始API回执精确重放。旧Hand-Crafted-46的同一坏格式回复在缓存里报ValueError、原请求报JSONDecodeError；两者原始响应、失败状态和空预测相同。审计修订只允许该错误类型包装差异，原代码、协议和预测未修改，未重发失败。

胜：{', '.join(score['paired']['wins'])}。
负：{', '.join(score['paired']['losses'])}。
8个得分变化中7个备选步骤未变，后续取证或裁决发生变化，不能简单归因于新发现错误位置。

评分封存后诊断：种子错误时的正确备选29→33，但候选33个正确备选中30个未成为最终答案（裁决保留18、交接未通过8、旧约束保留3、Reader不支持1）。种子加备选的标签oracle99→103是事后上界，不是算法得分，不得用于推理选答案；早期98的诊断没计入后来坏格式结束但已提出正确备选的一个案例。

不继续扩大输入作为改进。后续隔离验证同一候选对的证据与初始归因理由、裁决稳定性，保留所有正反例。公开开发集和条件共享响应比较，不构成未见泛化、稳定SOTA或RSI收益证明。
''', encoding='utf-8')
    treport = REPORTS / 'TAU2_权限证据预算停止与循环修复_20261117.txt'
    treport.write_text(f'''τ²：权限证据修正的预算停止与循环修复

不能把本轮写成完整114成绩。第一候选在固定114中确认100条成功（81条完整原生路径精确复用、19条变化路径真实完成），另1条用尽user角色60调用且环境目标仍为0，13条变化路径尚未执行。该版在原预算内的成功上限为113/114，不能超过父参考113；按预先约定的预算停止规则终止，不继续花费给出已不可能成立的准确率提升结论。原SUMMARY的未评分14包含1条已确认预算失败与13条未执行，不能改为100/100或凭空填成113/114。

证据修正按SMS、storage分别保存明确观察：两者均确认才clear，缺项或未观测为partial，明确拒绝为blocked，后续报告逐项更新。原代码可把部分权限当全部正常、把now中的no误作否定、让末尾询问下一步抹掉前面的已完成观察。首版13行为测试后，公开完整对话检查发现正常permission for/引号等表达覆盖不足，因此保留V1离线实验，未付费；V2修订后18项检查通过。仅权限修正31条原生路径变化，权限加聚焦追问33条变化。没有按原奖励选题。

所有变化案例使用原完整组相同任务前学习状态；精确复用首次请求/动作/状态分歧之前的响应，此后新生成，前缀成本照常扣除原角色和总预算。固定deepseek-flash、关闭thinking、temperature=0、2048输出、原生seed300/200步/10错误。同一模型标识不能证明后台权重完全相同。

第一候选新增322调用/2,202,452tokens，0未知API状态。19条已完成新路径再次原生重放；停止案例71个模型回复及所有原生动作重放，严格再次在user=60处被预算拦住，环境评分组件仍0。没有悄悄扩额或重发；原始协议、预测、停止和账本已封存。

循环案例{target['case']}：自动权限问句重复21次。最初“问句别名导致去重失败”的解释未通过真实历史单测（5过1失败），不采用；STOP_AUDIT里仅建议下一步的文字已被单独诊断文件纠正，原数值/回放证明保持。实际更前面的propose_probe把每条时间更新的partial报告当成新取证理由，反复选择同一权限检查；此时另一层next_check其实请求的是MMS重测。故问题是没有区分新消息和新信息。

新候选比较最近提问时与当前的逐项权限状态。若partial仍相同，不再自动重复该检查；事实和出处时间保持，新增信息仍可继续查。这个规则同时进入规划器和后续检查选择器。8项行为与真实前缀检查通过。

新规则仅对上述已知回归做1条真实定点验证：原预算耗尽且环境0→完整原生得分{target['reward']}，{target['logical_calls']}逻辑调用/{target['logical_tokens']:,}tokens；新增{target['new_calls']}调用/{target['new_tokens']:,}tokens。全{target['replayed_calls']}请求及原生动作/评分/最终反馈精确重放。该样本是已知失败，不是独立全量成绩；不能与未执行13条拼成114/114，也不能称超过合作95/95。

下一步把同一个进度判据版本放回固定114，先离线验证哪些已知完整路径能精确复用，再完成所有真正变化路径；保留停止旧版及其未知结果。之后分别移除权限证据、追问、进度判据，并做相同修正下的关闭学习组及完整顺序学习流。当前仍是手工代码修正，不是RSI已提分的证明。
''', encoding='utf-8')
    state_path = REPORTS / 'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'
    state = load(state_path)
    state.update(status='Who72vs72 rejected; tau2 old candidate capped100success1failure13unrun; semantic-progress targeted regression1 solved; next uniform114',
                 no_live_job=True, live_handles=[], goal_active=True)
    state['terminal_sessions_do_not_restart'] = sorted(set(state['terminal_sessions_do_not_restart'] + [65160, 76317, 82460, 62503, 18730, 13782, 6449, 56713, 78446, 30854]))
    state['who_next'] = dict(status='Rejected72vs72,4wins4losses; retain original72', run=str(WHO.relative_to(ROOT)),
        code='src/who_proposal_context_run_20261117', scores=score['scores'], paired=score['paired'],
        new_calls=530, new_tokens=2939599, next='Stop expanding input alone; isolate evidence and incumbent-claim decision behavior, with all wins/losses and no label-conditioned inference.')
    state['tau2_permission_candidate'] = dict(status='rejected_budget_loop_incomplete_cohort', run=str(TAU.relative_to(ROOT)),
        code='src/tau2_permission_live_20261117', completed_successes=100, known_budget_failures=1, never_attempted=13,
        full_cohort_score=None, success_upper_bound=113, parent_solved=113, new_calls=322, new_tokens=2202452,
        unknown_api_requests=0, independent_online_stream=False, stopped_audit=str((TAU / 'STOP_AUDIT.json').relative_to(ROOT)))
    state['tau2_progress_candidate'] = dict(status='targeted_regression_passed_only', run=str(FIX.relative_to(ROOT)),
        code='src/tau2_permission_progress_20261117', targeted_n=1, reward=target['reward'], new_calls=target['new_calls'],
        new_tokens=target['new_tokens'], actual_correction='No information gain from repeated partial observation; same facts retained.',
        rejected_alternative='Alias-only hypothesis failed to change the active planner. Do not use it.',
        next='Freeze uniform all114 progress-candidate path probe. Audit exact compatibility of81original+19completed corrected paths; no unrun/capped cases inherited as success. Then real runs for every changed path under same caps. The single targeted pass cannot fill old13 unknowns.')
    state['next_command'] = state['tau2_progress_candidate']['next']
    state['next_audit'] = 'Old partial study and targeted1 are terminal/audited; never restart STOPPED. New full-cohort source/protocol and explicit cache proofs required.'
    state['tau2_remaining_ablation'] = 'After uniform full114 progress version completes, remove each active correction independently; compare identical correction in full and no-learning arms. Current targeted1 is not an ablation.'
    state['next'] = 'Preserve three-dataset objective. Who/TRAIL accuracy gaps remain; telecom ceiling requires matched cohort, cost, genuine component evidence and chronological learning validation.'
    state['publication'] = dict(prepared_from_commit=parent['sha'], pr='https://github.com/Neotheonevd/corex-rsi/pull/1',
        main_last_checked='3166604ac0eaee0b6456e4a378c4aa02a7987c62', revision_note='Containing remote commit is canonical; verifier records its SHA after publication.')
    save(state_path, state)
    total_calls = a['new_calls'] + stop['new_calls'] + target['new_calls']
    total_tokens = a['new_tokens'] + stop['new_tokens'] + target['new_tokens']
    latest = f'''本提交：Who原文补充184条负结果，τ²权限候选的预算停止与真实循环修复。研究分支/草稿PR，未合并main。

Who：72→72，4胜4负，tokens增加26.76%，不晋级；366路径/1056请求核验。更多正确备选仍未被裁决采纳。保留本地72，未超过合作摘要79。
τ²：旧候选100条成功、1条已确认预算失败、13条未执行，不能写完整成绩。预算失败在原生回放中重现：同一权限检查21次，user60次，环境目标0；0未知请求。新语义进度判据保留未知事实，仅阻止同一partial信息重复触发检查；针对该失败1条真实验证恢复完整成功，45逻辑调用，新增13/86,794tokens。这个1条不是完整114，更不是超过95/95；下一轮统一版本全量验证。
TRAIL：仍保留本地117条22.389958%，仅1条改善，未证明稳定超过合作论文22.33%，本轮无新增调用。

本轮新增{total_calls}调用/{total_tokens:,}已知tokens，0未知，人民币扣费未知。失败的问句别名解释、预算停止和所有负结果一并保留，原始回复留本机。三数据集长期目标active，仍未证明全面超过合作版。

详见reports/WHO_原文补充全量对照_20261117.txt、reports/TAU2_权限证据预算停止与循环修复_20261117.txt与NEXT_EXPERIMENT.json。
'''
    paths = [Path(__file__), REPORTS / 'verify_progress7_upload_20261117.py', state_path, wreport, treport,
        REPORTS / 'diagnose_who_proposer_context_20261117.py', REPORTS / 'analyze_tau2_permission_loop_20261117.py',
        REPORTS / 'TAU2_PERMISSION_LOOP_CONTROLLER_DIAGNOSIS_20261117.json',
        REPORTS / 'TAU2_PERMISSION_COMPLETENESS_STOP_AUDIT_20261117.json',
        REPORTS / 'TAU2_PERMISSION_COMPLETENESS114_IMPACT_20261117.json',
        REPORTS / 'TAU2_PERMISSION_COMPLETENESS114_V2_IMPACT_20261117.json',
        REPORTS / 'TAU2_PERMISSION_COUPLING_PREFLIGHT_20261117.json',
        ROOT / 'src/tau2_permission_action_identity_20261117/guard.py',
        ROOT / 'src/tau2_permission_action_identity_20261117/REJECTED.json']
    for pattern in ('WHO_PROPOSER_CONTEXT184_*_20261117.json', 'TAU2_PERMISSION_PARTIAL114_*_20261117.json',
                    'TAU2_PERMISSION_PROGRESS_TARGETED_*_20261117.json', 'TAU2_PERMISSION_COMPLETENESS114_V?_PROTOCOL*_20261117.json'):
        paths += list(REPORTS.glob(pattern))
    for folder in ('who_proposal_context_run_20261117', 'who_proposal_context_audit_v2_20261117',
                   'tau2_permission_completeness_20261117', 'tau2_permission_completeness_v2_20261117',
                   'tau2_permission_live_20261117', 'tau2_permission_stop_audit_20261117', 'tau2_permission_progress_20261117'):
        paths += list((ROOT / 'src' / folder).glob('*.py'))
    updates = {PREFIX + str(path.relative_to(ROOT)).replace('\\', '/'): path.read_text(encoding='utf-8-sig') for path in paths}
    updates[PREFIX + 'NEXT_EXPERIMENT.json'] = json.dumps(state, ensure_ascii=False, indent=2) + '\n'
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
        credential_scan_passed=True, no_raw_requests=True, new_calls=total_calls, new_tokens=total_tokens,
        who_cases=184, tau_complete_native=100, tau_budget_failed=1, tau_unrun=13, targeted_regression=1))
    (STAGE / (TAG + '_PR_BODY_20261117.txt')).write_text(latest, encoding='utf-8')
    print(json.dumps(dict(updated_files=len(entries), expected_files=len(previous), new_calls=total_calls,
                          known_tokens=total_tokens, credential_scan_passed=True)))


if __name__ == '__main__':
    main()
