# CHART-agent

[Paper (PDF)](https://neotheonevd.github.io/papers/CHART.pdf) · [Academic homepage](https://neotheonevd.github.io/)

**Graph-Guided Contrastive Reasoning for Agent Failure Attribution, Repair, and Cross-Task Adaptation**

CHART 从智能体的执行轨迹中定位错误、修复任务，并从验证过的修复经验中学习。给定一条失败轨迹，CHART 先追查错误是从哪一步传下来的，再用任务复测判断修复是否解决了问题。完成验证后，系统记录证据在哪些条件下还有效，供后续任务使用。

## 从归因到修复的完整流程

### 图 1 · 研究动机

同一次预订失败，可能是上游交接时传错了编号，也可能是下游改写了正确编号。查阅原始交接记录可以区分这两种解释。修正编号后，复测又暴露出尚未完成的确认步骤。这些结果也能帮助后续任务判断，哪些记录可以沿用，哪些需要重查。

![图 1：从解释失败到验证修复和复用证据](assets/motivation.png)

### 图 2 · 方法总览

1. **归因。** Judger 比较可能改变结论的解释，Reader 回查原始记录。系统据此补充或修订证据图上的关系。
2. **修复。** 以彩信发送失败为例，启用运营商漫游后，系统确认了该操作已生效。复测仍失败时，修复图保留待查的短信权限。
3. **跨任务更新。** 系统在后续轨迹中验证已有记录能否复用。状态变化时重新查证，验证失败则反馈给下一次修订。

![图 2：CHART 的证据图、修复图与跨任务更新流程](assets/method.png)

### 图 3 · Judger 的局部竞争案例

在 Who&When 第 52 条轨迹中，初判将责任归到第 4 步。原始记录显示，第 0 步和第 4 步使用了相同编号，第 2 步也明确要求重跑上游计算。这些证据支持「第 4 步沿用了上游输入」，最终归因回到第 0 步。该例验证了输入被沿用，归档裁决对算术错误的解释仍有偏差。

![图 3：根据 Who&When 第 52 条轨迹原文审计 Judger 的改判](assets/local-competition.png)

## 实验结果

| 基准 | 评估任务 | CHART | 对照 |
| --- | --- | --- | --- |
| Who&When | 责任智能体与错误步骤同时正确 | **83/184（45.11%）** | All-at-once、AgentRx 文本适配均为 66/184 |
| τ²-Bench Telecom | 原生双控环境中的任务修复 | **95/95** 有效评分，114 个计划任务 | 四法共同评分的 82 题上，CHART / ReAct / 原生代理 / Reflexion 为 **82 / 66 / 65 / 57** |
| TRAIL-GAIA | 错误位置与类别联合匹配 | **22.33%**，定位 57.01%，类别加权 F1 44.47% | Continual Search 适配为 20.77%、52.85%、51.61% |

Who&When 的 83/184 来自固定回复的完整回放和官方文本评分，结构化精确匹配为 84/184。Telecom 的 95/95 以成功取得原生评分的题目为分母。TRAIL-GAIA 联合分采用 117 条轨迹的宏平均。

[逐题结果、消融和复跑口径](results/README.md) · [数据及复现说明](data/README.md)

<details>
<summary>补充图 · Who&When 的复跑波动</summary>

左侧比较共同 179 条轨迹上的初判与终判分数。右侧显示固定同一批初判后，三轮复跑中那些最终判决不同的题最早在哪个阶段出现差异。

![补充图：同批轨迹的归因成绩和复跑分歧阶段](assets/attribution-variability.png)

</details>

## 快速验证

用 Python 3.12 复核仓库内的三项主结果，无需 API Key。

```bash
python -I -S -B scripts/verify_results.py
```

脚本用官方文本解析器重新计算 Who&When 分数，从逐题原生奖励重算 Telecom 覆盖与成功数，并使用冻结评分函数汇总 TRAIL-GAIA 的逐轨迹指标。

## 文件结构

```text
CHART-agent/
├── assets/                  # 方法图、动机图、归因案例和复跑图
├── configs/                 # 基准入口、结果文件和预期评分
├── data/                    # 上游数据来源及输入准备
├── scripts/                 # 公开输入准备与离线结果复核
├── src/
│   ├── who_when/            # 83/184 对应的冻结推理和评分代码
│   ├── v28_upgrade/         # Telecom 和 TRAIL-GAIA 的实验入口与算法
│   ├── upgrade_v2/          # 历史实验入口使用的共享运行模块
│   └── implementation/      # 原生任务修复适配器
├── results/                 # 逐题结果、消融、补充对照和版本指纹
└── archive/2026-11/         # 早期 CoREx/CERI 版本及 Retail 40/40 记录
```

论文结果对应的代码入口在 [基准配置](configs/benchmarks.json) 中。运行完整实验所需的输入、环境和检查点见 [数据及复现说明](data/README.md)。
