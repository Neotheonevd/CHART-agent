"""Verify each expected remote blob and record exact publication state."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
REPORTS, STAGE = ROOT / 'reports', ROOT / 'reports/github_updates'
TAG = 'WHO_CONTEXT_TAU2_PERMISSION_PROGRESS7'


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
    parent = load(STAGE / 'TAU2_FULL114_FOLLOWUP_PROGRESS6_COMMIT_20261117.json')
    assert [value['sha'] for value in commit['parents']] == [parent['sha']]
    assert remote['sha'] == commit['tree']['sha'] and not remote.get('truncated')
    assert pr['headRefOid'] == commit['sha'] and pr['isDraft'] and pr['state'] == 'OPEN'
    assert pr['headRefName'] == 'codex/trail-raw148-research-20261116' and pr['baseRefName'] == 'main'
    actual, verified = {entry['path']: entry for entry in remote['tree']}, {}
    for entry in expected['tree']:
        assert entry['path'].startswith('research_updates/20261116_trail_raw148/') and entry['path'] not in verified
        content = entry['content'].encode('utf-8')
        digest = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        found = actual[entry['path']]
        assert found['sha'] == digest and found['type'] == 'blob' and found['mode'] == '100644', entry['path']
        verified[entry['path']] = digest
    proof = STAGE / (TAG + '_UPLOAD_VERIFIED_20261117.json')
    save(proof, dict(passed=True, commit=commit['sha'], tree=remote['sha'], verified_files=len(verified), files=verified))
    (STAGE / 'TRAIL_FINAL_TREE_PAYLOAD_20261116.json').write_bytes(expected_path.read_bytes())
    state_path = REPORTS / 'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'
    state = load(state_path)
    assert state['no_live_job'] and not state['live_handles']
    candidate = state['tau2_permission_candidate']
    assert candidate['completed_successes'] == 100 and candidate['known_budget_failures'] == 1 and candidate['never_attempted'] == 13
    target = state['tau2_progress_candidate']
    assert target['targeted_n'] == 1
    state['publication'].update(commit=commit['sha'], verified_commit=commit['sha'], verified_files=len(verified),
                                verification=str(proof.relative_to(ROOT)).replace('\\', '/'))
    save(state_path, state)
    save(REPORTS / 'LIVE_RESEARCH_PROGRESS7_20261117.json', dict(status='published_and_verified', goal_active=True,
         no_live_job=True, tau2=candidate, tau2_targeted=target, who=state['who_next'], commit=commit['sha'], verified_files=len(verified),
         updated_utc=datetime.now(timezone.utc).isoformat()))
    objective = ROOT / 'OBJECTIVE.md'
    text = objective.read_text(encoding='utf-8')
    if commit['sha'] not in text:
        paragraph = (f"\n\nWho原文补充全184完成72→72、4胜4负，530调用/2,939,599tokens，0未知；366路径/1056请求原样重放。"
            "审计仅允许同一历史坏格式回复的ValueError/JSONDecodeError包装差异，原始失败未改。实际逻辑tokens增加26.76%，不晋级。"
            "种子错误下正确备选29→33，但30个正确备选仍未被采纳；标签oracle99→103是事后诊断不是算法得分。保留本地72。"
            "τ²逐项权限证据加未回答聚焦追问仅完成部分：100成功（81精确旧路径、19真实变化路径）、1预算失败、13未执行，不能填完整114成绩；"
            "旧版在预算内最高也只能113/114，拒绝作为提分版本。19新完成路径与失败71请求原生重放通过，user60预算边界准确、环境组件0，"
            f"新增{candidate['new_calls']}调用/{candidate['new_tokens']:,}tokens，0未知。18行为测试、3零调用完整路径预检通过。"
            "原代码把部分权限当全部正常、now误读no、末尾提问抹去已完成观察；V1未覆盖正常表达而未付费，V2修订后才实测。"
            "循环21次的问句别名假说未过回归，已撤回；实际更前面的propose_probe将同一partial信息的新时间当作重新检查理由。"
            "新语义进度判据保留事实，仅阻止无信息变化的重复取证，8测试通过。"
            f"已知回归单条恢复完整原生成功，45逻辑调用，新{target['new_calls']}调用/{target['new_tokens']:,}tokens，完整重放；"
            "仅定点验证，不能用来补旧13未知或宣称114/114。下一步统一新版本全114，再独立移除各修正及关闭学习、验证完整顺序学习流。"
            "所有现阶段修正仍非RSI成功证明；95/95名单未对齐。"
            f"代码、去敏逐例结果和中文报告上传commit{commit['sha']}，{len(verified)}远端文件哈希核验；PR#1仍草稿未合并main。"
            "所有本轮真实与审核任务结束，不重启旧会话；接续reports/NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json。"
            "TRAIL保留22.389958%，本轮未新增调用。长期三数据集目标active未完成，尚未证明全面超过合作版；人民币实际费用未知。\n")
        objective.write_text(text + paragraph, encoding='utf-8')
    print(json.dumps(dict(passed=True, commit=commit['sha'], verified_files=len(verified), pr=pr['url'])))


if __name__ == '__main__':
    main()
