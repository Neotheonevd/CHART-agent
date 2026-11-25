"""Render the morning handoff from durable CoREx experiment receipts."""
import argparse
from datetime import datetime
import json

from audit_overnight import audit as audit_costs
from audit_overnight_artifacts import audit as audit_artifacts
from audit_rsi_lineage import audit as audit_lineage
from audit_sealed_replication import audit as audit_sealed
from run_attribution import HERE


def read(relative):
    return json.loads((HERE / relative).read_text(encoding='utf-8'))


def render():
    costs = audit_costs()
    artifacts = audit_artifacts()
    lineage = audit_lineage()['findings']
    sealed = audit_sealed()
    totals = costs['new_overnight_totals']
    arms = sealed['arms']
    history = read('HISTORICAL_COMPARISON.json')
    v28 = next(row for row in history['rows'] if row['method'] == 'CoREx-v28')
    originals = read('COMPATIBILITY_AUDIT.json')
    blind = read('studies/attribution_blind_witness_22/WITNESS_PROBE_RESULTS.json')
    compared = [r for r in history['rows'] if r['method'] != 'CoREx-v28']
    strongest_agent = max(compared, key=lambda row: row['counts']['agent_exact'])
    strongest_step = max(compared, key=lambda row: row['counts']['step_exact'])
    strongest_joint = max(compared, key=lambda row: row['counts']['joint_exact'])
    valid = sum(r['child_returned_valid_receipt'] for r in lineage)
    executed = sum(r['generation_and_execution_verified'] for r in lineage)
    positives = sum(r['recorded_measured_gain'] for r in lineage)
    labels = {'frontier_off':'固定方法，关闭工具覆盖', 'strong_fixed':'强固定方法，开启工具覆盖',
              'fixed_meta':'固定改进器，允许修改任务方法', 'recursive':'递归自改进'}
    blocks = [
        'CoREx RSI 晨间结论　2026-11-04',
        '目前没有验证出程序级 RSI 同时改善归因和修复。代码已能执行修改后的改进器及其后继，但最后一批独立修复对照中，递归组的成功数低于两个强对照。三套归因开发数据上的得分也没有提高。',
        '最后一批修复使用 8 条事先冻结的新轨迹，MMS 和移动数据各 4 条。每组独立调用模型，采用同样的调用、token、回放和查询上限。环境成功指受控状态恢复；这些是同域新实例，没有据此选择方法或声称官方 τ² 完整对话成绩。',
        *[f'{labels[arm]}　{row["success"]}/{row["n"]}；MMS {row["by_stratum"]["mms_issue"]}/4，移动数据 {row["by_stratum"]["mobile_data_issue"]}/4；逻辑调用 {row["logical_calls"]}，回放 {row["replays"]}。'
          for arm,row in arms.items()],
        f'固定改进器的 {arms["fixed_meta"]["success"]} 条成功中，{arms["fixed_meta"]["origin_counts"].get("neutral_task_only_variant",0)} 条首次成功来自已实际运行的任务程序变体。该组没有改变改进器本身，且四组的响应独立采样，所以结果不足以确认代码改动的独立因果贡献。递归组没有获准的改进器更新或可验证的后继收益。',
        f'血缘审计覆盖 {len(lineage)} 次配对后继探针。其中 {executed} 次确认改过的改进器生成并执行了新后继，{valid} 次返回有效回执。{positives} 次曾被记录为探针收益；role_repair_09 的响应磁带交叉回放将其解释为模型输出的采样差异。后继执行证据和任务提分分别报告。',
        '工具覆盖曾在四条开发轨迹上把固定方法从 2/4 提到 3/4，并直接找到一条新方案。这一差距没有在最后一批复现。配对干预后取证在两条停滞轨迹上的成功数为 1/2，关闭取证为 2/2。片段组合在离线搜索中修复过一条历史失败轨迹，随后同预算对照四组均为 3/3，组合没有直接产生该批的成功方案。',
        '归因方面，候选池定向取证没有改变六条开发轨迹的最终判断。遮住旧判断后，'
        f'{sum(r["targeted"] for r in blind)} 条可测轨迹中有 {sum(r["proposal_submitted"] for r in blind)} 条提交池外假设，'
        f'{sum(r["comparison_valid"] for r in blind)} 条通过校验进入正式比较，'
        f'{sum(r["point_changed"] for r in blind)} 条改变最终归因点。TRAIL 补齐同一事件末尾的真实原文后，'
        '两条诊断复测通过原精确引用校验，agent 和 step 保持一致。这个成果支持修复取证接口，尚无归因准确率收益。',
        f'保留的原始 v28 有 {originals["passed_counts"]["rebuilt_request_exact"]}/{originals["case_count"]} 条精确请求回归通过。历史自有 API 的 Who&When 184 条结果为 Agent {v28["counts"]["agent_exact"]}/184（{v28["percent"]["agent_exact"]:.2f}%），Step {v28["counts"]["step_exact"]}/184（{v28["percent"]["step_exact"]:.2f}%），Joint {v28["counts"]["joint_exact"]}/184（{v28["percent"]["joint_exact"]:.2f}%）。同批复现基线的最高 Agent 来自 {strongest_agent["method"]}（{strongest_agent["counts"]["agent_exact"]}/184），最高 Step 和 Joint 分别来自 {strongest_step["method"]}（{strongest_step["counts"]["step_exact"]}/184）和 {strongest_joint["method"]}（{strongest_joint["counts"]["joint_exact"]}/184）。',
        '原始 Who&When 口径允许参考任务答案，历史记录也有开发暴露。Who&When Pro 仅有文本开发子集，TRAIL 使用脱敏公开轨迹和原生定位、分类口径的小样本。三套数据均缺少同信息权限、同模型和完整评估分母的最强基线对照，因此没有建立 SOTA。',
        f'本夜监督队列共记录 {totals["calls"]:,} 次实际 API 请求、{totals["known_tokens"]:,} 个已知 token。{totals["unknown"]} 个 UNKNOWN 请求保留 {totals["unknown_reserved_tokens"]:,} 个 token 的额度，未原样重发。生成报告时有 {totals["in_flight"]} 个请求在途。此账本范围为当夜队列，不含先前的项目实验。',
        f'归档审计逐份核对了 {len(artifacts["runs"])} 批、{sum(r["code_files"] for r in artifacts["runs"])} 份代码快照、{sum(r["frozen_predictions"] for r in artifacts["runs"])} 份冻结预测和 {sum(r["ledgers"] for r in artifacts["runs"])} 份 API 账本，发现 {len(artifacts["issues"])} 项异常。截止时间和未知请求的后续重发也按账本检查。',
        '下一轮先保留原 v28 及验证过的局部工具。修复侧将固定改进器的任务变体作为更强对照，在新轨迹上检验真正改变后继生成规则的改进器能否增加成功数。归因侧在扩大样本前，先确认新增原始证据能让盲评可靠区分错误归因与可接受的替代解释。',
        '复核入口　OVERNIGHT_PROGRESS.json（批次、账本）；OVERNIGHT_ARTIFACT_AUDIT.json（归档完整性和调用边界）；RSI_LINEAGE_AUDIT.json（后继血缘）；SEALED_REPAIR_AUDIT.json（最后一批逐条回放来源）；HISTORICAL_COMPARISON.json（历史自有 API）；BENCHMARK_TARGETS.json（比较口径）。',
    ]
    return '\n\n'.join(blocks) + '\n'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    if args.write:
        deadline = datetime.fromisoformat(read('OVERNIGHT_QUEUE.json')['stop_new_experiments_at'])
        if datetime.now(deadline.tzinfo) < deadline:
            raise SystemExit('Morning report finalization requires the overnight deadline to pass')
    report = render()
    if args.write:
        path = HERE / '晨间结论_2026-11-04.txt'
        temporary = path.with_suffix('.txt.pending')
        temporary.write_text(report, encoding='utf-8')
        temporary.replace(path)
        print(path.name)
    else:
        print(report, end='')


if __name__ == '__main__':
    main()
