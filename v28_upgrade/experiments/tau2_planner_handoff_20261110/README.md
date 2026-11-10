# CoREx τ2 修复交接

这版从 v28 修复链继续，保留解释对比、可执行技能和顶层规划。顶层规划使用本条轨迹的工具回执，选择修复起点，合成有依据的动作，再用 τ2 原生回放验证。

## 当前结果

| 后 90 条受控修复 | 成功 |
|---|---:|
| 原修复收尾，同批真实 API 重跑 | 54/90 |
| 加固定组合收尾 | 54/90 |
| 加顶层规划的冻结完整版 | 55/90 |
| 保留规划，用直接归因替代解释对比 | 53/90 |
| 保留规划和技能，移除跨任务经验提示 | 58/90 |

顶层规划在同批对照中独自修好第 152 条。原生回放确认，同时补齐应用权限和关闭 Wi‑Fi Calling 才能成功。

后两组从组件介入前的公共检查点重跑，与上一轮冻结的 55/90 比较。53/90 的去对比组有三条完整组成功的样本遭遇状态不明的 API 请求。对齐排除双方受此影响的样本后，仅作敏感性分析，完整组 52/81，去对比组 53/81。68 次直接归因有 65 次选中相同责任主体和步骤。

58/90 版保留解释对比、技能库和顶层规划。它只关闭底层经验文本，逐题少修 2 条、多修 5 条。五条新增成功都需要在同一次回放里组合多个动作。完整版给 MMS 任务反复注入相同的经验，其中逐个验证动作的指导容易在从原状态重置的回放中把互补动作拆开。该结果保留为修复候选。两批模型调用时间不同，当前证据不足以判定底层经验普遍有害。

这些分数来自已有开发样本的 τ2 电信受控修复。逐题成败、敏感性分析和冻结哈希在 [RESULTS.json](RESULTS.json)。

## 代码和复现

- `v28_upgrade/run_repair_comparison.py` 中的 `fallback_from_archive`、`verified_permission_continuation` 和 `plan_permission_anchor` 是 55/90 版的修复入口与规划路径。
- `v28_upgrade/run_tau2_planner_component_ablation.py` 中的 `direct_request` 和 `AblationModel` 分别控制两个消融。经验开关保留技能、当前任务的工具证据与修复验证。
- 单题上限为 49 次模型调用、200 万 token、32 次查证、32 次回放，每次回放最多 10 个动作。状态不明的请求记在原分母里，预算预留不释放，原文不重发。

精确复现依赖本地的 τ2 环境和冻结检查点。τ2 路径默认是仓库同级的 `初步实验/tau2-bench`，由 `v28_upgrade/run_repair.py` 解析。代码哈希按文件字节计算，克隆时用 `git clone -c core.autocrlf=false` 保留仓库中的行尾。当前仓库包含可共享的代码和摘要，冻结检查点及原始请求账本随本地实验材料另行交接。

1. 将 `tau2_original_fallback_planner_live90_20261110` 放在 `v28_upgrade/studies/` 下。需要其协议、样本清单、冻结预测、状态及消融审计。协议的 `case_files` 指向早期 v28 分支记录。保留这些记录、同批的 `FROZEN_MEMORY.json` 和 `shared_v28` 对应调用回执的相对路径。
2. 从 `v28_upgrade/` 运行 `python -X utf8 -B run_tau2_planner_component_ablation.py prepare`。这一步只校验和冻结输入。已有同名输出时，先给脚本中的 `RUN` 设置新名称。
3. 真正运行时，用本机环境变量提供 DeepSeek 配置。确认预算后执行 `python -X utf8 -B run_tau2_planner_component_ablation.py execute`。执行前需要本地会话状态文件 `RESEARCH_SESSION_2026-11-05.json`，其中当前付费队列应为空。
