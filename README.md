# CHART-agent

**Graph-Guided Contrastive Reasoning for Agent Failure Attribution, Repair, and Cross-Task Adaptation**

CHART 从智能体的执行轨迹中定位错误、验证修复并复用仍然有效的证据。证据图记录错误如何从一个步骤传到另一个步骤。局部竞争比较可能改变归因的解释，并回查原始记录。修复图跟踪已确认的阻塞、执行动作和任务复测结果。跨任务更新据此判断何时可以复用已有读数、何时必须重新验证。

## 方法图

![CHART 方法总览](assets/method.png)

<details>
<summary>研究动机、局部竞争案例与复跑波动</summary>

![研究动机](assets/motivation.png)

![局部竞争案例](assets/local-competition.png)

![归因复跑波动](assets/attribution-variability.png)

</details>

## 实验结果

| 基准 | 评估任务 | CHART | 对照 |
| --- | --- | --- | --- |
| Who&When | 责任智能体与错误步骤同时正确 | **83/184（45.11%）** | All-at-once、AgentRx 文本适配均为 66/184 |
| τ²-Bench Telecom | 原生双控环境中的任务修复 | **95/95** 有效评分，114 个计划任务 | 四法共同评分的 82 题上，CHART / ReAct / 原生代理 / Reflexion 为 **82 / 66 / 65 / 57** |
| TRAIL-GAIA | 错误位置与类别联合匹配 | **22.33%**，定位 57.01%，类别加权 F1 44.47% | Continual Search 适配为 20.77%、52.85%、51.61% |

Who&When 的 83/184 来自固定回复的完整回放和官方文本评分，结构化精确匹配为 84/184。Telecom 的 95/95 以成功取得原生评分的题目为分母。TRAIL-GAIA 联合分采用 117 条轨迹的宏平均。

[逐题结果、消融和复跑口径](results/README.md) · [数据及复现说明](data/README.md)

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
