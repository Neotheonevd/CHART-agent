"""Verify all published research blobs, then record the exact remote revision."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
STAGE = REPORTS / 'github_updates'
TAG = 'TAU2_FULL114_FOLLOWUP_PROGRESS6'


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    expected_path = STAGE / (TAG + '_EXPECTED_TREE_20261117.json')
    expected = load(expected_path)
    commit = load(STAGE / (TAG + '_COMMIT_20261117.json'))
    remote = load(STAGE / (TAG + '_REMOTE_TREE_20261117.json'))
    pr = load(STAGE / (TAG + '_PR_SNAPSHOT_20261117.json'))
    parent = load(STAGE / 'TAU2_WHO_ORIGIN_PROGRESS5_COMMIT_20261117.json')
    assert [x['sha'] for x in commit['parents']] == [parent['sha']]
    assert remote['sha'] == commit['tree']['sha'] and not remote.get('truncated')
    assert pr['headRefOid'] == commit['sha'] and pr['isDraft'] and pr['state'] == 'OPEN'
    assert pr['headRefName'] == 'codex/trail-raw148-research-20261116' and pr['baseRefName'] == 'main'
    actual = {item['path']: item for item in remote['tree']}
    verified = {}
    for entry in expected['tree']:
        assert entry['path'].startswith('research_updates/20261116_trail_raw148/') and entry['path'] not in verified
        content = entry['content'].encode('utf-8')
        digest = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        found = actual[entry['path']]
        assert found['sha'] == digest and found['type'] == 'blob' and found['mode'] == '100644', entry['path']
        verified[entry['path']] = digest
    proof_path = STAGE / (TAG + '_UPLOAD_VERIFIED_20261117.json')
    save(proof_path, dict(passed=True, commit=commit['sha'], tree=remote['sha'], verified_files=len(verified), files=verified))
    (STAGE / 'TRAIL_FINAL_TREE_PAYLOAD_20261116.json').write_bytes(expected_path.read_bytes())
    state_path = REPORTS / 'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'
    state = load(state_path)
    assert state['no_live_job'] and not state['live_handles'] and state['completed_pairs'] == 114
    state['publication'].update(commit=commit['sha'], verified_commit=commit['sha'], verified_files=len(verified),
                                verification=str(proof_path.relative_to(ROOT)).replace('\\', '/'))
    save(state_path, state)
    save(REPORTS / 'LIVE_RESEARCH_PROGRESS6_20261117.json', dict(status='published_and_verified', goal_active=True,
         no_live_job=True, tau2_audited_pairs=114, tau2_followup=state['tau2_followup'], who=state['who_next'],
         commit=commit['sha'], verified_files=len(verified), updated_utc=datetime.now(timezone.utc).isoformat()))
    objective = ROOT / 'OBJECTIVE.md'
    text = objective.read_text(encoding='utf-8')
    if commit['sha'] not in text:
        arms, child = state['arms'], state['tau2_followup']
        paragraph = (f"\n\nτ²固定114全部完成并审核：完整学习{arms['full_learning']['solved']}/114，关闭跨任务更新"
            f"{arms['frozen_learning']['solved']}/114；228组内路径与经验精确重放。{state['source_policy_updates']}次策略变化，"
            f"{114-state['cache_equivalent_paths']}条非缓存控制路径，仍未证明学习提分。累计{state['total_paid_calls']}实际调用/"
            f"{state['known_tokens']:,}已知tokens，0未知。已找到未回答合并提问被当作问完的守卫问题，8行为测试通过；"
            "原生环境验证检查后关闭Wi-Fi Calling可完成原固定修复序列，单项删除APN/重启/补流量/权限/关闭Wi-Fi Calling均失败，"
            "但该机制证明不是自动代理分数。全部114离线检查后对所有变化路径真实续跑，严格共享变化前请求/回复/环境且扣除前缀预算；"
            f"修正版{child['solved']}/114对父完整{child['parent_solved']}/114，{len(child['paired']['wins'])}胜{len(child['paired']['losses'])}负，"
            f"新增{child['new_calls']}调用/{child['new_tokens']:,}tokens，114候选路径再次重放通过。候选1胜1负不晋级；新增失败证明SMS权限未观测被错误合并成整体clear，下一步修事实完整性而不是只挑Wi-Fi胜例。此为相同父任务前状态的手工修正，"
            "不冒充独立在线RSI流或超过用户转述95/95。Who直接语义裁决消融全184为72→68/69，6胜10/9负，174调用/856,541tokens，"
            "732可执行路径/2092请求核验，拒绝晋级保留72。新无标签输入审计发现51案例备选阶段看不到部分步骤正文；"
            "补充原文候选4测试、全184输入预检以及原流程183可执行父路径/526请求槽回放通过，182变化，0API，尚无准确率。下一步冻结184付费同预算对照与评分后实测。"
            "不要重跑已完成114/直接裁决；所有旧运行结束，接续reports/NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json。"
            f"代码、去敏结果及中文报告上传commit{commit['sha']}，{len(verified)}文件远端哈希核验，PR#1仍草稿未合并。"
            "TRAIL仍保留22.389958%，本轮无新调用；三数据集长期目标active未完成，人民币实际费用未知。\n")
        objective.write_text(text + paragraph, encoding='utf-8')
    print(json.dumps(dict(passed=True, commit=commit['sha'], verified_files=len(verified), pr=pr['url'])))


if __name__ == '__main__':
    main()
