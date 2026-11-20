"""Package both complete tau2 studies and the post-seal Who diagnosis."""
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
REPORTS, STAGE = ROOT / 'reports', ROOT / 'reports/github_updates'
PROGRESS = ROOT / 'runs/tau2_progress_full114_live_20261117_01'
OBLIGATION = ROOT / 'runs/tau2_permission_obligation114_live_20261117_01'
PROBE = ROOT / 'runs/tau2_progress_full114_probe_20261117_01'
BASE = ROOT / 'runs/tau2_full_ceri114_compat_20261117_01'
PREFIX = 'research_updates/20261116_trail_raw148/'
TAG = 'TAU2_PROGRESS_OBLIGATION_PROGRESS8'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    audits = [load(folder / 'OFFLINE_AUDIT.json') for folder in (PROGRESS, OBLIGATION)]
    for folder, audit in zip((PROGRESS, OBLIGATION), audits, strict=True):
        assert audit['passed'] and audit['n'] == 114 and not audit['unknown']
        assert audit['summary_sha256'] == sha(folder / 'SUMMARY.json')
        for file, pin in load(folder / 'STUDY_FROZEN.json')['files'].items():
            assert sha(folder / file) == pin
    first, final = audits
    assert first['candidate_solved'] == first['parent_solved'] == 113 and final['solved'] == 114
    assert len(final['paired']['original']['wins']) == len(final['paired']['progress_parent']['wins']) == 1
    assert not final['paired']['original']['losses'] and not final['paired']['progress_parent']['losses']
    mechanism = load(REPORTS / 'TAU2_PERMISSION_OBLIGATION_EFFECT_20261117.json')
    assert mechanism['passed'] and mechanism['source_audit_sha256'] == sha(OBLIGATION / 'OFFLINE_AUDIT.json')
    assert mechanism['cases'][0]['deletions'][0]['environment_reward'] == 0
    diagnosis = load(REPORTS / 'TAU2_PROGRESS_FULL114_DIAGNOSIS_20261117.json')
    assert diagnosis['passed'] and diagnosis['source_audit_sha256'] == sha(PROGRESS / 'OFFLINE_AUDIT.json')
    prior = load(STAGE / 'WHO_CONTEXT_TAU2_PERMISSION_PROGRESS7_COMMIT_20261117.json')
    base_cases = [load(BASE / row['case'] / 'full_learning/CASE_SUMMARY.json') for row in load(BASE / 'COHORT.json')]
    base_calls, base_tokens = sum(x['calls'] for x in base_cases), sum(x['tokens'] for x in base_cases)
    assert sum(x['reward'] == 1 for x in base_cases) == 113
    total_calls, total_tokens = sum(a['new_calls'] for a in audits), sum(a['new_tokens'] for a in audits)
    copied = []
    for stem, folder, names in (
        ('TAU2_PROGRESS_FULL114', PROGRESS, ('PROTOCOL', 'PROTOCOL_FROZEN', 'SUMMARY', 'OFFLINE_AUDIT', 'STUDY_FROZEN')),
        ('TAU2_PROGRESS_FULL114_PROBE', PROBE, ('PROTOCOL', 'PROTOCOL_FROZEN', 'RESULT')),
        ('TAU2_PERMISSION_OBLIGATION114', OBLIGATION, ('PROTOCOL', 'PROTOCOL_FROZEN', 'PROBE_RESULT', 'LIVE_PLAN', 'LIVE_PLAN_FROZEN', 'SUMMARY', 'OFFLINE_AUDIT', 'STUDY_FROZEN')),
    ):
        for name in names:
            target = REPORTS / f'{stem}_{name}_20261117.json'
            save(target, load(folder / (name + '.json')))
            copied.append(target)
    flight = REPORTS / 'TAU2_PERMISSION_OBLIGATION114_PREFLIGHT_20261117.json'
    save(flight, load(OBLIGATION / 'PREFLIGHT/RESULT.json'))
    report = REPORTS / 'TAU2_全114对照与必要权限行动_20261117.txt'
    report.write_text(f'''τ²：全114条件对照与必要权限行动

当前候选114/114，原合作源码复现113/114：1胜0负113平。相比上一版进度判据113/114也是1胜0负，但胜的是另一条。仅保留为公开开发候选；没有证明稳定超过合作95/95或新的SOTA。

严格口径：每条从原完整学习组该题开始前的冻结状态出发；同一候选应用于全部114条。候选反馈没有继续传到下一题，历史相同请求/响应有共享，因此这是条件干预对照，不是全新独立采样或连续在线RSI成绩。不能把114/114与未共享名单的95/95直接相减。只有1个净胜例，不能据此声称稳定优势。

版本与完整逻辑成本（缓存也照常计入单题预算）：
原完整源码：113/114，{base_calls}调用，{base_tokens:,}tokens。
权限证据＋聚焦追问＋无信息重复检查抑制：113/114，{first['logical_calls']}调用，{first['logical_tokens']:,}tokens，1胜1负，不晋级为准确率改进。
上述版本＋必要权限行动：114/114，{final['logical_calls']}调用，{final['logical_tokens']:,}tokens；比原完整组多{final['logical_calls']-base_calls}调用、tokens差{final['logical_tokens']-base_tokens:+,}，没有可靠成本优势声明。

第一轮全114先重放：81条原始路径＋17条旧权限路径＋1条已完成定点路径完全相同；其余15条均真实评测。新增302调用/2,198,656tokens。它修复原失败task_d9c7ca300a94fcf5，但使task_97ff8a8c6c8b577d失败，最终仍113。失败时公开事实正确保留SMS未知、storage已授权；两次相同权限报告后停止重复检查，两个选择器却都没有下一步提示，模型声称前置条件齐全并转人工。原生评分显示SMS授权动作未发生、MMS仍失败。

第二轮仅增加一个有边界的动作选择：已有可用检查优先；失败目标下，必要权限仍未确认且重复检查无新信息时，只请求一次对应权限的用户操作。如果之前已提出同等授权请求，或用户明确转人工、拒绝、报告功能不可用，则不重复。未知证据始终保持未知，不因希望成功而改写为已授权或已拒绝。这个请求可能改变用户端状态，不能称为纯只读取证。

9项行为测试通过。全部114原生路径预检发现4条变化（83、107、108、109），其余110完全相同。4种历史记录来源分别做零API完整执行预检，均通过；4条变化全部真实评测，不只重跑唯一失败。新增47调用/350,806tokens。新的请求/动作从第一次差异开始真实生成，之前的全部逻辑成本扣除原预算；不在分歧之后返回缓存。

两个114研究均完成完整原生算法重放：请求、工具执行、官方ALL评分、最终可见反馈及逻辑预算核验。统一deepseek-flash、thinking关闭、temperature0、输出2048，原生seed300、200步、10错误；角色调用上限agent60/user60/judge2及角色token上限保持。没有未知请求、静默重发、预算扩张或删除失败。人民币实际扣费仍未知。本轮两研究合计新增{total_calls}调用/{total_tokens:,}tokens。

新增权限行动有整组移除对照：去掉这一项回到完整113/114进度版本。另对新增胜例做事后原生工具删除：新旧各28个工具回复精确复现；从成功轨迹仅删掉用户grant_app_permission(messaging,sms)，保持后续动作选择不变，环境得分1→0。这证明该动作在已实现序列中的环境作用，不能冒充自适应策略反事实、唯一责任或整套方法消融。

尚未完成：其他修正的独立移除、解释图/局部竞争各层消融、相同修正下的学习开启/关闭对照、传播新反馈的完整连续运行。当前改善是手工实现的行动规则，不能称RSI已自动学会。Who&When仍72/184；TRAIL本地117条22.389958%仍未形成对合作论文22.33%的可靠超越证据。

后续先独立移除各实际组件，核对其运行覆盖与回归；无增益者如实删除或仅保留为工程保障。随后验证统一执行器下的连续学习，不把原检查点拼接成新在线成绩。三数据集长期目标继续，未完成。
''', encoding='utf-8')
    who_report = REPORTS / 'WHO_裁决时序诊断_20261117.txt'
    who_report.write_text('''Who&When：裁决时序的否定性诊断

官方定义先评估更正某步是否能恢复任务，再在决定性错误中选最早者；不能把所有较早的相关动作都当成根因。来源：https://arxiv.org/html/2505.00212v1#S2

当前实现要求原归因被推翻或责任已转移才允许切换，未把“两个错误都仍然实质相关时，哪个更早且真正决定结果”单独处理。这是一个待检验的目标对齐疑点，不等于放宽门槛必然有益。

对已封存184条做事后全量诊断：原组未采纳的26个正确备选中，10个更早、16个更晚。特别是同时满足“更早、Reader支持、两方都被Judger认定material”的6个案例，正确备选0个、正确原答案3个。因此拒绝简单的“较早且material就覆盖”规则，不花API验证已被这些证据否定的直接改法。原文补充组同一分层有6个，正确备选1个、正确原答案2个，也不支持直接放宽。

这些标签只用于预测封存后的诊断，不进入推理规则，不形成新准确率。对称的可修复性评估是另一个尚未验证的假设，需固定候选对、证据权限和全部样本重新检验；不能把这个分析包装成方法提升。当前Who参考仍72/184。
''', encoding='utf-8')
    state_path = REPORTS / 'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'
    state = load(state_path)
    state.update(status='Audited conditional114/114 permission-action candidate vs original113; no matched95/95 or independent online/SOTA claim',
                 no_live_job=True, live_handles=[], goal_active=True)
    state['terminal_sessions_do_not_restart'] = sorted(set(state['terminal_sessions_do_not_restart'] + [18309,52726,34447,83943,6439,26434,89239,87062,52721,85529,53812]))
    state['tau2_progress_full'] = dict(status='audited_rejected_accuracy_tie', run=str(PROGRESS.relative_to(ROOT)),
        n=114, score=113, parent_score=113, paired=first['paired'], new_calls=first['new_calls'], new_tokens=first['new_tokens'],
        audit_sha256=sha(PROGRESS / 'OFFLINE_AUDIT.json'), independent_online_stream=False)
    state['tau2_obligation_candidate'] = dict(status='retain_development_candidate_for_independent_ablation_and_online_validation',
        run=str(OBLIGATION.relative_to(ROOT)), code='src/tau2_permission_obligation_20261117', n=114, score=114,
        original_score=113, progress_parent_score=113, paired=final['paired'], new_calls=final['new_calls'], new_tokens=final['new_tokens'],
        audit_sha256=sha(OBLIGATION / 'OFFLINE_AUDIT.json'), tests_passed=9, cached_paths=110, changed_paths=4,
        independent_online_stream=False, core_rsi_success=False, comparable_to_collaborator95=False)
    state['next_command'] = 'Freeze independent component-removal probes for all114 using the new obligation candidate. Preserve shared parser infrastructure and remove exactly one active decision mechanism per arm. No label-conditioned routing. Start with no-obligation already-complete113 control; test no-unanswered, no-progress, and no-permission-fact-correction before live changed paths. Do not resume or overwrite any old run.'
    state['next_audit'] = 'All114 new candidate and parent complete and audited. Candidate itself is not an online stream: every start came from original checkpoints. Future full/no-learning chronological arms must propagate their own child state; retain source/call caps and unknown-stop behavior.'
    state['tau2_remaining_ablation'] = 'Only permission_action removal has complete114 paired evidence114vs113. Other corrections and core graph/competition/RSI independent removals remain; no positive ablation requirement may override evidence.'
    state['who_next'] = dict(status='Retain72/184; no new Who calls or accuracy', diagnosis='reports/WHO_TEMPORAL_GATE_DIAGNOSIS_20261117.json',
                            next='Reject simple earlier-material override. Investigate symmetric decisive recoverability on fixed source-bound candidate pairs, including existing correct seeds; do not import diagnostic labels.')
    state['next'] = 'Continue three-dataset objective. Tau2 near ceiling needs independent components, cost/stability and chronological learning evidence; Who/TRAIL still not established above collaborator. Never call whole objective complete from one conditional114/114 result.'
    state['publication'] = dict(prepared_from_commit=prior['sha'], pr='https://github.com/Neotheonevd/corex-rsi/pull/1',
        main_last_checked='3166604ac0eaee0b6456e4a378c4aa02a7987c62', revision_note='Containing remote commit is canonical; verifier records final SHA locally.')
    save(state_path, state)
    latest = f'''本提交：τ²必要权限行动在固定114条件对照中114/114，原完整源码113/114，1胜0负；仍未证明三数据集全面超过合作版。

先完成并拒绝113→113的进度判据版本：15条变化全测，302新调用。它保留了SMS未知证据，却没有在重复检查停止后解决这个必要条件，出现1胜1负。

新版本仅增加一次有边界的用户权限操作，未知事实不改写，拒绝/转人工/不可用/已经尝试时不重复。全114离线探测、9行为测试、4种历史来源完整零API预检通过；110条整条一致，4条变化全部新测47调用，最终114/114。两个完整114研究的请求、工具、ALL评分和预算重放通过。新增模块移除回到113；胜例删除实际SMS授权动作，环境1→0，属于固定后续动作的环境依赖诊断。

相同原始任务前检查点、共享相同历史响应的条件干预，不是独立采样或连续在线RSI。仅1个净胜例；未对齐合作者95/95名单，不能写超过。新候选3756逻辑调用/23,850,347tokens；本轮实际新增{total_calls}调用/{total_tokens:,}已知tokens，0未知，人民币费用未知。

Who仍72/184；已否定简单“更早且material就覆盖”改法。TRAIL仍22.389958%，未证明可靠超过合作论文22.33%。核心消融、其他修正独立移除与完整学习流仍待完成。三数据集长期目标active；本批真实任务全部结束。

报告：reports/TAU2_全114对照与必要权限行动_20261117.txt；逐例及接续见NEXT_EXPERIMENT.json。研究分支/草稿PR，未合并main。
'''
    paths = copied + [flight, report, who_report, state_path, Path(__file__), REPORTS / 'verify_progress8_upload_20261117.py',
        REPORTS / 'diagnose_tau2_progress_full114_20261117.py', REPORTS / 'TAU2_PROGRESS_FULL114_DIAGNOSIS_20261117.json',
        REPORTS / 'verify_tau2_permission_obligation_effect_20261117.py', REPORTS / 'TAU2_PERMISSION_OBLIGATION_EFFECT_20261117.json',
        REPORTS / 'diagnose_who_temporal_gate_20261117.py', REPORTS / 'WHO_TEMPORAL_GATE_DIAGNOSIS_20261117.json']
    for folder in ('tau2_progress_full114_20261117', 'tau2_permission_obligation_20261117'):
        paths += list((ROOT / 'src' / folder).glob('*.py'))
    updates = {PREFIX + str(path.relative_to(ROOT)).replace('\\', '/'): path.read_text(encoding='utf-8-sig') for path in paths}
    updates[PREFIX + 'NEXT_EXPERIMENT.json'] = json.dumps(state, ensure_ascii=False, indent=2) + '\n'
    updates[PREFIX + 'LATEST_STATUS.zh-CN.txt'] = latest
    sys.path.insert(0, str(ROOT / 'src/tau2_protocol_20261116/deps'))
    from dotenv import dotenv_values
    key = dotenv_values(r'F:\projects\asi\corex-rsi\.env', encoding='utf-8-sig').get('DEEPSEEK_API_KEY')
    assert key and all(key not in text for text in updates.values())
    previous = {x['path']: x for x in load(STAGE / 'TRAIL_FINAL_TREE_PAYLOAD_20261116.json')['tree']}
    entries = [dict(path=path, mode='100644', type='blob', content=text) for path, text in sorted(updates.items())]
    for entry in entries:
        previous[entry['path']] = entry
    save(STAGE / (TAG + '_TREE_PAYLOAD_20261117.json'), dict(base_tree=prior['tree']['sha'], tree=entries))
    save(STAGE / (TAG + '_EXPECTED_TREE_20261117.json'), dict(tree=list(previous.values())))
    save(STAGE / (TAG + '_PACKAGE_AUDIT_20261117.json'), dict(updated_files=len(entries), expected_files=len(previous),
        credential_scan_passed=True, no_raw_requests=True, new_calls=total_calls, new_tokens=total_tokens, unknown=0))
    (STAGE / (TAG + '_PR_BODY_20261117.txt')).write_text(latest, encoding='utf-8')
    print(json.dumps(dict(updated_files=len(entries), expected_files=len(previous), new_calls=total_calls,
                          new_tokens=total_tokens, credential_scan_passed=True)))


if __name__ == '__main__':
    main()
