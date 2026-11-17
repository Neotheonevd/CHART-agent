"""Check every expected research blob against the current remote PR commit."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'
STAGE = REPORTS / 'github_updates'
TAG = 'TAU2_WHO_ORIGIN_PROGRESS5'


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
    parent = load(STAGE / 'TAU2_WHO_GRAPH_PROGRESS4_COMMIT_20261117.json')
    assert [item['sha'] for item in commit['parents']] == [parent['sha']]
    assert remote['sha'] == commit['tree']['sha'] and not remote.get('truncated')
    assert pr['headRefOid'] == commit['sha'] and pr['isDraft'] and pr['state'] == 'OPEN'
    assert pr['headRefName'] == 'codex/trail-raw148-research-20261116' and pr['baseRefName'] == 'main'
    actual = {item['path']: item for item in remote['tree']}
    verified = {}
    for entry in expected['tree']:
        assert entry['path'].startswith('research_updates/20261116_trail_raw148/')
        assert entry['path'] not in verified
        content = entry['content'].encode('utf-8')
        digest = hashlib.sha1(b'blob ' + str(len(content)).encode() + b'\0' + content).hexdigest()
        found = actual[entry['path']]
        assert found['sha'] == digest and found['type'] == 'blob' and found['mode'] == '100644', entry['path']
        verified[entry['path']] = digest
    verification = dict(passed=True, commit=commit['sha'], tree=remote['sha'], verified_files=len(verified), files=verified)
    verification_path = STAGE / (TAG + '_UPLOAD_VERIFIED_20261117.json')
    save(verification_path, verification)
    (STAGE / 'TRAIL_FINAL_TREE_PAYLOAD_20261116.json').write_bytes(expected_path.read_bytes())
    state_path = REPORTS / 'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'
    state = load(state_path)
    assert state['no_live_job'] and not state['live_handles']
    state['publication'].update(commit=commit['sha'], verified_commit=commit['sha'], verified_files=len(verified),
                                verification=str(verification_path.relative_to(ROOT)).replace('\\', '/'))
    save(state_path, state)
    save(REPORTS / 'LIVE_RESEARCH_PROGRESS5_20261117.json', dict(
        status='published_and_verified', no_live_job=True, goal_active=True,
        tau2_run=state['current_run'], tau2_completed_pairs=state['completed_pairs'],
        tau2_audited_pairs=state['latest_audited_pairs'], who_run=state['who_next']['run'],
        commit=commit['sha'], verified_files=len(verified), updated_utc=datetime.now(timezone.utc).isoformat()))
    objective = ROOT / 'OBJECTIVE.md'
    text = objective.read_text(encoding='utf-8')
    if commit['sha'] not in text:
        delta = state['delta_since_published56']
        paragraph = (
            f"\n\nτ²固定114已完成并审核{state['completed_pairs']}对，两组均{state['completed_pairs']}/{state['completed_pairs']}，"
            f"剩{state['remaining_pairs']}；全部{2*state['completed_pairs']}路径及经验状态重放通过。一次策略更新仍无行动/成绩/逻辑成本差异。"
            f"相对已发布56对新增{delta['new_calls']}调用/{delta['known_tokens']:,}tokens，累计{state['total_paid_calls']}调用/{state['known_tokens']:,}tokens。"
            "Who责任来源转移已完成184：两套父版均72→68，各3胜7负，候选拒绝晋级。24新调用/129,330tokens，无新增格式失败或未知请求；"
            "732可执行路径/2092请求重放通过。改善52/92/119，但退步28/34/41/72/115/125/HC6；"
            "模型在24个符合条件案例中22次认为纯传播，19次提交较早备选，暴露输入来源被混同为免责理由。"
            "下一步从原72父版研究当前任务约束、核验/接受责任与直接传播的区别，保留全部正反例，不按标签挑选改善。"
            f"本轮代码、报告和去敏逐例结果已上传commit{commit['sha']}，{len(verified)}远端Git blob核验通过，PR#1仍草稿未合并。"
            "所有本轮运行/审核会话已结束，无后台模型任务；接续状态reports/NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json，"
            f"τ²下一条为第{state['completed_pairs']+1}条，唯一入口src/tau2_full_ceri_types_20261117/study_full.py。"
            "文件均在F:/projects/asi/ceri-research；人民币实际扣费未知。三数据集长期目标仍active，尚未证明整体超过合作版。\n"
        )
        objective.write_text(text + paragraph, encoding='utf-8')
    print(json.dumps(dict(passed=True, commit=commit['sha'], verified_files=len(verified), pr=pr['url'])))


if __name__ == '__main__':
    main()
