"""Verify the whole expected research tree against the newly published commit."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parents[1]
REPORTS, STAGE = ROOT / 'reports', ROOT / 'reports/github_updates'
TAG = 'TAU2_PROGRESS_OBLIGATION_PROGRESS8'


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
    parent = load(STAGE / 'WHO_CONTEXT_TAU2_PERMISSION_PROGRESS7_COMMIT_20261117.json')
    assert [item['sha'] for item in commit['parents']] == [parent['sha']]
    assert remote['sha'] == commit['tree']['sha'] and not remote.get('truncated')
    assert pr['headRefOid'] == commit['sha'] and pr['isDraft'] and pr['state'] == 'OPEN'
    assert pr['headRefName'] == 'codex/trail-raw148-research-20261116' and pr['baseRefName'] == 'main'
    actual, verified = {entry['path']: entry for entry in remote['tree']}, {}
    for entry in expected['tree']:
        assert entry['path'].startswith('research_updates/20261116_trail_raw148/') and entry['path'] not in verified
        data = entry['content'].encode('utf-8')
        digest = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        found = actual[entry['path']]
        assert found['sha'] == digest and found['type'] == 'blob' and found['mode'] == '100644', entry['path']
        verified[entry['path']] = digest
    proof = STAGE / (TAG + '_UPLOAD_VERIFIED_20261117.json')
    save(proof, dict(passed=True, commit=commit['sha'], tree=remote['sha'], verified_files=len(verified), files=verified))
    (STAGE / 'TRAIL_FINAL_TREE_PAYLOAD_20261116.json').write_bytes(expected_path.read_bytes())
    state_path = REPORTS / 'NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json'
    state = load(state_path)
    assert state['no_live_job'] and not state['live_handles'] and state['tau2_obligation_candidate']['score'] == 114
    state['publication'].update(commit=commit['sha'], verified_commit=commit['sha'], verified_files=len(verified),
                                verification=str(proof.relative_to(ROOT)).replace('\\', '/'))
    save(state_path, state)
    save(REPORTS / 'LIVE_RESEARCH_PROGRESS8_20261117.json', dict(status='published_and_verified', goal_active=True,
        no_live_job=True, live_handles=[], tau2_progress=state['tau2_progress_full'], tau2_obligation=state['tau2_obligation_candidate'],
        who=state['who_next'], commit=commit['sha'], verified_files=len(verified), updated_utc=datetime.now(timezone.utc).isoformat()))
    objective = ROOT / 'OBJECTIVE.md'
    body = objective.read_text(encoding='utf-8')
    if commit['sha'] not in body:
        body += (f'\n\nτ²统一进度候选全114已完成并核验：113→113、1胜1负，99完整旧路径复用、15变化真实评测，302调用/2,198,656tokens。'
                 '停止重复检查后，SMS未知事实未进入下一步行动，109号案例错误转人工，拒绝作为准确率改进。'
                 '新增有边界的必要权限行动：9行为测试、4种来源零API完整预检、全114探测；110路径完全相同、4变化全测47调用/350,806tokens，最终114/114，'
                 '对原版113及进度版113各1胜0负。所有114原生路径/请求/工具/官方评分/反馈/预算完整核验，0未知。'
                 '新增模块整组移除回113；新增胜例两条轨迹各28个工具回复精确重放，删除实际SMS授权、固定后续动作时环境1→0，非自适应反事实。'
                 '仍是原题前学习检查点的条件干预与历史响应共享，未传播新反馈，不是新的连续在线RSI、独立采样或稳定SOTA。'
                 '候选3756逻辑调用/23,850,347tokens；本批349新调用/2,549,462tokens，人民币未知。'
                 'Who无新调用，保留72；简单更早material覆盖被事后全量诊断否定，不能当作提升。TRAIL仍22.389958。'
                 '95/95名单未对齐；尚未证明全面超过合作版。下一轮独立移除其他修正、相同执行器下学习对照与完整连续运行，同时继续Who/TRAIL。'
                 f'报告及代码上传commit{commit["sha"]}，{len(verified)}远端文件逐一哈希核验；PR#1仍草稿，main未合并。'
                 '所有本批API和审核任务结束；三数据集长期目标active未完成，接续reports/NEXT_RESEARCH_TASK_ACTIVE_20261117_TAU2_FULL.json。\n')
        objective.write_text(body, encoding='utf-8')
    print(json.dumps(dict(passed=True, commit=commit['sha'], verified_files=len(verified), pr=pr['url'])))


if __name__ == '__main__':
    main()
